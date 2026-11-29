"""Multi-camera session pairing, cross-device audio synchronization, angle director, and montage export."""

from __future__ import annotations

import csv
import json
import logging
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt

from .config import HighlightSegment, PairChangeEvent, TrackerConfig, VideoMetadata
from .framing import compute_smooth_crop_trajectory, crop_and_resize_frame
from .highlights import HighlightAnalysis
from .state import DiscoveredVideo
from .tracker import StepRecord, TrackAnalysisResult, build_active_union_boxes
from .video_io import (
    FFmpegFrameReader,
    FFmpegVideoWriter,
    build_multicam_audio_track,
    compute_even_dimensions,
    extract_audio_envelope,
    extract_mono_audio,
    probe_video,
)

logger = logging.getLogger("clavel")

# Thresholds for accepting automatic audio sync peaks across mismatched devices/mics
_AUDIO_COARSE_MIN_Z = 7.5
_AUDIO_COARSE_STRONG_Z = 9.0  # Required when metadata was ambiguous (TZ shift / clock reset / mtime)
_AUDIO_COARSE_MIN_PSR = 1.45
_AUDIO_COARSE_MIN_CORR = 0.06
_AUDIO_FINE_MIN_Z = 6.0
_MAX_PLAUSIBLE_DRIFT = 0.0006  # 600 ppm (~2.1s/hour); rejects bad linear fits


@dataclass
class CameraSyncInfo:
    """Timeline mapping from one camera's local clock to the global session clock.

    Global session timeline satisfies:
        t_global = offset_sec + t_local * (1.0 + drift_rate)
    """

    offset_sec: float = 0.0
    drift_rate: float = 0.0
    method: str = "reference"  # 'reference', 'audio_gcc_phat', 'audio_envelope', 'metadata', 'manual'
    confidence: float = 1.0
    raw_metadata_offset: Optional[float] = None

    def local_to_global(self, t_local: float) -> float:
        return self.offset_sec + float(t_local) * (1.0 + self.drift_rate)

    def global_to_local(self, t_global: float) -> float:
        return (float(t_global) - self.offset_sec) / (1.0 + self.drift_rate)

    @property
    def drift_ppm(self) -> float:
        return self.drift_rate * 1e6

    def to_dict(self) -> dict:
        return {
            "offset_sec": round(self.offset_sec, 4),
            "drift_ppm": round(self.drift_ppm, 2),
            "method": self.method,
            "confidence": round(self.confidence, 2),
            "raw_metadata_offset_sec": (
                round(self.raw_metadata_offset, 3) if self.raw_metadata_offset is not None else None
            ),
        }


@dataclass
class SyncedCamera:
    """One camera stream aligned onto a shared multi-camera session timeline."""

    index: int
    label: str
    video: DiscoveredVideo
    metadata: VideoMetadata
    sync: CameraSyncInfo

    @property
    def global_start(self) -> float:
        return self.sync.offset_sec

    @property
    def global_end(self) -> float:
        return self.sync.local_to_global(self.metadata.duration)

    def covers(self, t_global: float, margin: float = 0.02) -> bool:
        return (self.global_start - margin) <= t_global <= (self.global_end + margin)


@dataclass
class CandidateSession:
    """Fast metadata-level grouping of videos before full audio verification."""

    videos: list[DiscoveredVideo]
    metadatas: list[VideoMetadata]
    confidence: str  # 'single', 'high', 'possible', 'forced'
    reason: str = ""

    @property
    def is_multicam(self) -> bool:
        return len(self.videos) >= 2


@dataclass
class MultiCamSession:
    """Fully synchronized multi-camera sparring session ready for analysis and montage."""

    session_name: str
    cameras: list[SyncedCamera]
    ref_cam_idx: int
    audio_cam_idx: int
    target_fps: float
    duration: float
    overlap_start: float
    overlap_end: float

    @property
    def overlap_duration(self) -> float:
        return max(0.0, self.overlap_end - self.overlap_start)


@dataclass
class CameraShot:
    """One contiguous shot assigned to a specific camera on the global session timeline."""

    cam_idx: int
    start: float
    end: float
    reason: str = "best_angle"
    mean_quality: float = 0.0

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        return {
            "camera_index": self.cam_idx + 1,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "reason": self.reason,
            "mean_quality": round(self.mean_quality, 4),
        }


@dataclass
class MultiCamDirectorPlan:
    """Quality curves and scheduled camera cuts on the global session timeline."""

    bin_times: np.ndarray  # [M] global timestamps
    bin_size: float
    quality_matrix: np.ndarray  # [N_cam, M] smoothed angle quality [0..1]
    avail_matrix: np.ndarray  # [N_cam, M] bool camera coverage mask
    active_cam_per_bin: np.ndarray  # [M] int chosen camera index per bin
    shots: list[CameraShot]

    def camera_at(self, t_global: float) -> int:
        if not self.shots:
            return 0
        # Binary search over sorted shots
        lo, hi = 0, len(self.shots) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            s = self.shots[mid]
            if t_global < s.start:
                hi = mid - 1
            elif t_global >= s.end:
                lo = mid + 1
            else:
                return s.cam_idx
        return self.shots[-1].cam_idx if t_global >= self.shots[-1].start else self.shots[0].cam_idx


@dataclass
class AudioSyncResult:
    """Result of pairwise audio cross-correlation and optional drift estimation."""

    ok: bool
    offset_sec: float = 0.0  # t_ref = offset_sec + t_cam * (1 + drift_rate)
    drift_rate: float = 0.0
    method: str = "failed"
    z_score: float = 0.0
    corr_peak: float = 0.0
    psr: float = 1.0
    windows_used: int = 0


# ---------------------------------------------------------------------------
# 1. Cross-Device Metadata Pairing
# ---------------------------------------------------------------------------


def _interval_overlap(s1: float, e1: float, s2: float, e2: float) -> float:
    return max(0.0, min(e1, e2) - max(s1, s2))


def _evaluate_metadata_pair(
    meta_a: VideoMetadata,
    meta_b: VideoMetadata,
) -> tuple[str, float, Optional[float], str]:
    """Check whether two videos plausibly overlap in time across mixed devices.

    Returns (match_kind, overlap_sec, predicted_offset_b_in_a, reason) where match_kind is:
      - 'direct': clear container timestamp overlap (start-start or end-end)
      - 'convention': start-time vs end-time convention mismatch (e.g. iPhone start vs Android end)
      - 'tz_shift': GoPro / camera local-time-as-UTC offset (±30m..±14h); requires audio confirm
      - 'clock_reset': one camera has an unset/reset year (< 2020) or mtime-only; requires audio confirm
      - 'none': unrelated sessions
    """
    ct_a, ct_b = meta_a.creation_time, meta_b.creation_time
    dur_a, dur_b = max(meta_a.duration, 1.0), max(meta_b.duration, 1.0)
    min_ov = min(10.0, 0.25 * min(dur_a, dur_b))

    if ct_a is None or ct_b is None:
        return "none", 0.0, None, ""

    is_mtime_only = (
        meta_a.creation_time_source == "mtime" or meta_b.creation_time_source == "mtime"
    )

    # Evaluate all 4 start/end metadata conventions:
    #   ss: both start times        -> offset = ct_b - ct_a
    #   ee: both end times          -> offset = (ct_b - dur_b) - (ct_a - dur_a)
    #   es: A is end, B is start    -> offset = ct_b - (ct_a - dur_a)
    #   se: A is start, B is end    -> offset = (ct_b - dur_b) - ct_a
    ov_ss = _interval_overlap(ct_a, ct_a + dur_a, ct_b, ct_b + dur_b)
    ov_ee = _interval_overlap(ct_a - dur_a, ct_a, ct_b - dur_b, ct_b)
    ov_es = _interval_overlap(ct_a - dur_a, ct_a, ct_b, ct_b + dur_b)
    ov_se = _interval_overlap(ct_a, ct_a + dur_a, ct_b - dur_b, ct_b)

    # Slight clock skew tolerance (up to 90s gap between short clips)
    best_direct_ov = max(ov_ss, ov_ee)
    if best_direct_ov >= min_ov:
        # Prefer Apple QuickTime start convention if present; otherwise highest overlap
        if ov_ss >= ov_ee:
            pred_off = ct_b - ct_a
        else:
            pred_off = (ct_b - dur_b) - (ct_a - dur_a)
        if is_mtime_only:
            return "clock_reset", best_direct_ov, pred_off, "mtime proximity (audio-verified)"
        return "direct", best_direct_ov, pred_off, f"metadata overlap ({int(best_direct_ov)}s)"

    # Start-vs-end convention mismatch (very common between iPhone QuickTime and Android MP4)
    best_conv_ov = max(ov_es, ov_se)
    if best_conv_ov >= min_ov:
        if ov_es >= ov_se:
            pred_off = ct_b - (ct_a - dur_a)
        else:
            pred_off = (ct_b - dur_b) - ct_a
        if is_mtime_only:
            return "clock_reset", best_conv_ov, pred_off, "mtime proximity (audio-verified)"
        return (
            "convention",
            best_conv_ov,
            pred_off,
            f"start/end timestamp match ({int(best_conv_ov)}s)",
        )

    # Timezone shift check (GoPro and some cameras write local wall-clock time labeled 'Z')
    # Check ±30 min increments up to ±14 hours, prioritizing local machine UTC offset.
    can_tz_shift = (
        (not meta_a.creation_time_tz_aware)
        or (not meta_b.creation_time_tz_aware)
        or meta_a.device_hint == "gopro"
        or meta_b.device_hint == "gopro"
    )
    if can_tz_shift and abs(ct_a - ct_b) <= 15 * 3600.0 + max(dur_a, dur_b):
        local_utc_offset = datetime.now().astimezone().utcoffset()
        local_off_sec = local_utc_offset.total_seconds() if local_utc_offset else 0.0

        # Candidate TZ shifts in half-hour steps (excluding 0)
        shift_candidates: list[float] = []
        if abs(local_off_sec) >= 1800:
            shift_candidates.extend([local_off_sec, -local_off_sec])
        for k in range(1, 29):
            for sgn in (1.0, -1.0):
                val = sgn * k * 1800.0
                if val not in shift_candidates:
                    shift_candidates.append(val)

        best_tz_ov = 0.0
        best_tz_off: Optional[float] = None
        best_tz_shift = 0.0
        for shift in shift_candidates:
            ct_b_adj = ct_b + shift
            cands = [
                (_interval_overlap(ct_a, ct_a + dur_a, ct_b_adj, ct_b_adj + dur_b), ct_b_adj - ct_a),
                (
                    _interval_overlap(ct_a - dur_a, ct_a, ct_b_adj - dur_b, ct_b_adj),
                    (ct_b_adj - dur_b) - (ct_a - dur_a),
                ),
                (_interval_overlap(ct_a - dur_a, ct_a, ct_b_adj, ct_b_adj + dur_b), ct_b_adj - (ct_a - dur_a)),
                (_interval_overlap(ct_a, ct_a + dur_a, ct_b_adj - dur_b, ct_b_adj), (ct_b_adj - dur_b) - ct_a),
            ]
            ov, off = max(cands, key=lambda x: x[0])
            if ov > best_tz_ov:
                best_tz_ov = ov
                best_tz_off = off
                best_tz_shift = shift
            if best_tz_ov >= 0.7 * min(dur_a, dur_b) and abs(shift) == abs(local_off_sec):
                break

        if best_tz_ov >= min_ov:
            hrs = best_tz_shift / 3600.0
            return (
                "tz_shift",
                best_tz_ov,
                best_tz_off,
                f"possible TZ offset ({hrs:+.1f}h, audio-verified)",
            )

    # Dead-battery action camera clock reset (e.g., GoPro stuck in 2016) with recent file mtime
    year_a = datetime.fromtimestamp(ct_a, tz=timezone.utc).year
    year_b = datetime.fromtimestamp(ct_b, tz=timezone.utc).year
    if (year_a < 2020) != (year_b < 2020):
        try:
            mt_a = meta_a.path.stat().st_mtime
            mt_b = meta_b.path.stat().st_mtime
            if abs(mt_a - mt_b) <= 24 * 3600.0:
                return (
                    "clock_reset",
                    0.0,
                    None,
                    "possible unset camera clock (audio-verified)",
                )
        except OSError:
            pass

    return "none", 0.0, None, ""


def _build_session_name(metadatas: list[VideoMetadata]) -> str:
    """Create a clean, deterministic folder name for a multi-camera session."""
    stems = [re.sub(r"[^A-Za-z0-9._-]+", "_", m.stem).strip("_") for m in metadatas]
    joined = "__".join(stems)
    if len(joined) <= 64:
        return joined
    per = max(10, (60 - 2 * (len(stems) - 1)) // max(1, len(stems)))
    short = "__".join(s[:per].rstrip("_-") for s in stems)
    return short or "multicam_session"


def group_candidate_sessions(
    videos: list[DiscoveredVideo],
    multicam_mode: str = "auto",
    metadatas_cache: Optional[dict[Path, VideoMetadata]] = None,
) -> list[CandidateSession]:
    """Group discovered videos into fast metadata-level single/multi-cam candidate sessions.

    Does NOT decode audio — fast enough for `clavel status`. Ambiguous cross-device
    candidates ('tz_shift', 'clock_reset') are verified via audio during `clavel run`.
    """
    if not videos:
        return []

    metas: list[VideoMetadata] = []
    for v in videos:
        if metadatas_cache is not None and v.path in metadatas_cache:
            metas.append(metadatas_cache[v.path])
        else:
            m = probe_video(v.path)
            if metadatas_cache is not None:
                metadatas_cache[v.path] = m
            metas.append(m)

    if multicam_mode == "off" or len(videos) < 2:
        return [
            CandidateSession(videos=[v], metadatas=[m], confidence="single")
            for v, m in zip(videos, metas)
        ]

    if multicam_mode == "on":
        return [
            CandidateSession(
                videos=list(videos),
                metadatas=list(metas),
                confidence="forced",
                reason="forced via --multicam on",
            )
        ]

    # Union-Find over pairwise metadata candidates
    n = len(videos)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    edge_kinds: dict[tuple[int, int], tuple[str, str]] = {}
    for i in range(n):
        for j in range(i + 1, n):
            kind, _ov, _off, reason = _evaluate_metadata_pair(metas[i], metas[j])
            if kind != "none":
                union(i, j)
                edge_kinds[(i, j)] = (kind, reason)

    groups: dict[int, list[int]] = {}
    for idx in range(n):
        groups.setdefault(find(idx), []).append(idx)

    sessions: list[CandidateSession] = []
    for idxs in groups.values():
        idxs.sort()
        grp_videos = [videos[i] for i in idxs]
        grp_metas = [metas[i] for i in idxs]
        if len(idxs) == 1:
            sessions.append(
                CandidateSession(videos=grp_videos, metadatas=grp_metas, confidence="single")
            )
            continue

        # Determine overall group confidence
        kinds = [
            edge_kinds[(a, b)][0]
            for pos, a in enumerate(idxs)
            for b in idxs[pos + 1 :]
            if (a, b) in edge_kinds
        ]
        reasons = [
            edge_kinds[(a, b)][1]
            for pos, a in enumerate(idxs)
            for b in idxs[pos + 1 :]
            if (a, b) in edge_kinds
        ]
        if any(k == "direct" for k in kinds) and all(k in {"direct", "convention"} for k in kinds):
            conf = "high"
        elif all(k in {"direct", "convention"} for k in kinds):
            conf = "high"
        else:
            conf = "possible"
        sessions.append(
            CandidateSession(
                videos=grp_videos,
                metadatas=grp_metas,
                confidence=conf,
                reason=reasons[0] if reasons else "metadata match",
            )
        )

    return sessions


# ---------------------------------------------------------------------------
# 2. Two-Stage Automatic Audio Fine-Sync & Clock Drift Measurement
# ---------------------------------------------------------------------------


def _parabolic_peak_offset(arr: np.ndarray, idx: int) -> float:
    """Quadratic interpolation around discrete maximum index for sub-sample precision."""
    if idx <= 0 or idx >= len(arr) - 1:
        return 0.0
    y_l = float(arr[idx - 1])
    y_c = float(arr[idx])
    y_r = float(arr[idx + 1])
    denom = y_l - 2.0 * y_c + y_r
    if abs(denom) < 1e-12:
        return 0.0
    delta = 0.5 * (y_l - y_r) / denom
    return float(np.clip(delta, -0.5, 0.5))


def _correlate_envelopes_global(
    env_ref: np.ndarray,
    env_cam: np.ndarray,
    env_fps: float,
    min_overlap_sec: float = 10.0,
    search_center_sec: Optional[float] = None,
    search_radius_sec: Optional[float] = None,
) -> tuple[float, float, float, float]:
    """Normalized FFT cross-correlation over all valid lags.

    Sign convention: t_ref = offset_sec + t_cam.
    Returns (offset_sec, z_score, corr_peak, psr).
    """
    na = len(env_ref)
    nb = len(env_cam)
    min_ov = max(10, int(round(min(min_overlap_sec, 0.25 * min(na, nb) / env_fps) * env_fps)))
    if na < min_ov or nb < min_ov:
        return 0.0, 0.0, 0.0, 1.0

    a = env_ref.astype(np.float64)
    b = env_cam.astype(np.float64)
    n_fft = next_fast_len(na + nb - 1)
    cc = irfft(rfft(a, n=n_fft) * np.conj(rfft(b, n=n_fft)), n=n_fft)

    # Valid lag range: lag = n_a - n_b = offset_sec * env_fps
    lag_min = -(nb - min_ov)
    lag_max = na - min_ov
    if search_center_sec is not None and search_radius_sec is not None:
        c_lag = int(round(search_center_sec * env_fps))
        r_lag = max(10, int(round(search_radius_sec * env_fps)))
        lag_min = max(lag_min, c_lag - r_lag)
        lag_max = min(lag_max, c_lag + r_lag)
    if lag_min > lag_max:
        return 0.0, 0.0, 0.0, 1.0

    lags = np.arange(lag_min, lag_max + 1, dtype=np.int64)
    n_start = np.maximum(0, lags)
    n_end = np.minimum(na, lags + nb)
    ov_len = np.maximum(1, n_end - n_start).astype(np.float64)

    cs_a2 = np.concatenate(([0.0], np.cumsum(a * a)))
    cs_b2 = np.concatenate(([0.0], np.cumsum(b * b)))
    ea = cs_a2[n_end] - cs_a2[n_start]
    eb = cs_b2[n_end - lags] - cs_b2[n_start - lags]

    raw_cc = cc[lags]
    norm_cc = raw_cc / np.sqrt(np.maximum(ea * eb, 1e-12))

    # Scale by sqrt(overlap) so random noise floor has uniform variance across short & long lags
    max_ov = float(np.max(ov_len))
    stat_score = norm_cc * np.sqrt(ov_len / max(max_ov, 1.0))

    best_i = int(np.argmax(stat_score))
    peak_stat = float(stat_score[best_i])
    peak_corr = float(norm_cc[best_i])

    # Compute robust background noise (excluding ±2s around the peak)
    excl = max(5, int(round(2.0 * env_fps)))
    mask = np.ones(len(stat_score), dtype=bool)
    mask[max(0, best_i - excl) : min(len(stat_score), best_i + excl + 1)] = False
    bg = stat_score[mask]

    if len(bg) >= 20:
        bg_med = float(np.median(bg))
        mad = float(np.median(np.abs(bg - bg_med)))
        bg_std = max(1.4826 * mad, float(np.std(bg)) * 0.5, 1e-6)
        z_score = (peak_stat - bg_med) / bg_std
        second_peak = float(np.max(bg))
        psr = (peak_stat - bg_med) / max(second_peak - bg_med, 1e-6)
    else:
        z_score = 0.0
        psr = 1.0

    sub = _parabolic_peak_offset(stat_score, best_i)
    best_lag = float(lags[best_i]) + sub
    offset_sec = best_lag / float(env_fps)
    return offset_sec, float(z_score), float(peak_corr), float(psr)


def _gcc_phat_window(
    sig_a: np.ndarray,
    sig_b: np.ndarray,
    sr: int,
    expected_lag_sec: float,
    search_radius_sec: float = 0.85,
) -> tuple[float, float]:
    """Sub-millisecond GCC-PHAT lag estimation within a tight window around coarse offset.

    Returns (lag_sec, z_score) where lag_sec = u_a - u_b.
    """
    na, nb = len(sig_a), len(sig_b)
    if na < sr or nb < sr:
        return expected_lag_sec, 0.0

    # Bandpass 250-3200 Hz (shared mid-band across iPhone, Android, GoPro mics)
    hi_hz = min(3200.0, 0.45 * sr)
    sos = butter(4, [250.0, hi_hz], btype="bandpass", fs=sr, output="sos")
    a = sosfiltfilt(sos, sig_a.astype(np.float64))
    b = sosfiltfilt(sos, sig_b.astype(np.float64))

    a -= np.mean(a)
    b -= np.mean(b)
    if np.std(a) < 1e-6 or np.std(b) < 1e-6:
        return expected_lag_sec, 0.0

    # Hann taper to suppress window-edge ringing
    a *= np.hanning(na)
    b *= np.hanning(nb)

    n_fft = next_fast_len(na + nb - 1)
    fa = rfft(a, n=n_fft)
    fb = rfft(b, n=n_fft)
    cross = fa * np.conj(fb)
    mag = np.abs(cross)
    # Regularized PHAT weighting: preserves crisp phase impulse without amplifying dead bins
    reg = float(np.median(mag)) * 0.15 + 1e-12
    cc = irfft(cross / (mag + reg), n=n_fft)

    c_lag = int(round(expected_lag_sec * sr))
    r_lag = max(16, int(round(search_radius_sec * sr)))
    lag_lo = max(-(nb - 1), c_lag - r_lag)
    lag_hi = min(na - 1, c_lag + r_lag)
    if lag_lo >= lag_hi:
        return expected_lag_sec, 0.0

    lags = np.arange(lag_lo, lag_hi + 1, dtype=np.int64)
    vals = cc[lags]

    best_i = int(np.argmax(vals))
    peak = float(vals[best_i])

    # Exclude ±35ms around peak (room echo + speed-of-sound sidelobes)
    excl = max(10, int(round(0.035 * sr)))
    mask = np.ones(len(vals), dtype=bool)
    mask[max(0, best_i - excl) : min(len(vals), best_i + excl + 1)] = False
    bg = vals[mask]
    if len(bg) < 50:
        return expected_lag_sec, 0.0

    bg_med = float(np.median(bg))
    bg_std = max(1.4826 * float(np.median(np.abs(bg - bg_med))), float(np.std(bg)) * 0.5, 1e-9)
    z_score = (peak - bg_med) / bg_std

    sub = _parabolic_peak_offset(vals, best_i)
    lag_sec = (float(lags[best_i]) + sub) / float(sr)
    return lag_sec, float(z_score)


def _fine_envelope_window(
    sig_a: np.ndarray,
    sig_b: np.ndarray,
    sr: int,
    expected_lag_sec: float,
    search_radius_sec: float = 0.85,
    env_fps: float = 1000.0,
) -> tuple[float, float]:
    """1ms-resolution bandpass RMS envelope correlation fallback for very reverberant gyms."""
    hop = max(1, int(round(sr / env_fps)))
    actual_fps = sr / float(hop)
    na = len(sig_a) // hop
    nb = len(sig_b) // hop
    if na < int(actual_fps) or nb < int(actual_fps):
        return expected_lag_sec, 0.0

    hi_hz = min(2800.0, 0.45 * sr)
    sos = butter(4, [250.0, hi_hz], btype="bandpass", fs=sr, output="sos")
    fa = sosfiltfilt(sos, sig_a[: na * hop].astype(np.float64)).reshape((na, hop))
    fb = sosfiltfilt(sos, sig_b[: nb * hop].astype(np.float64)).reshape((nb, hop))

    ea = np.log1p(np.sqrt(np.mean(fa * fa, axis=1) + 1e-12) / max(float(np.median(np.abs(fa))), 1e-6))
    eb = np.log1p(np.sqrt(np.mean(fb * fb, axis=1) + 1e-12) / max(float(np.median(np.abs(fb))), 1e-6))
    ea -= np.mean(ea)
    eb -= np.mean(eb)

    off, z, _corr, _psr = _correlate_envelopes_global(
        ea.astype(np.float32),
        eb.astype(np.float32),
        env_fps=actual_fps,
        min_overlap_sec=max(3.0, min(na, nb) / actual_fps * 0.5),
        search_center_sec=expected_lag_sec,
        search_radius_sec=search_radius_sec,
    )
    return off, z


def sync_camera_pair_audio(
    ref_meta: VideoMetadata,
    cam_meta: VideoMetadata,
    ref_env: Optional[np.ndarray] = None,
    cam_env: Optional[np.ndarray] = None,
    env_fps: float = 200.0,
    strict_threshold: bool = False,
) -> AudioSyncResult:
    """Synchronize `cam_meta` onto `ref_meta` using 2-stage ambient audio correlation.

    Stage 1: Full-duration AGC-invariant 200Hz bandpass envelope correlation (5ms accuracy,
             handles arbitrary start/end/timezone offsets and mismatched phone/GoPro mics).
    Stage 2: Multi-window 8kHz GCC-PHAT (+ 1kHz envelope fallback) across the overlap to
             reach ~1ms precision and measure linear quartz clock drift (ppm).
    """
    if not ref_meta.has_audio or not cam_meta.has_audio:
        return AudioSyncResult(ok=False, method="no_audio")

    if ref_env is None:
        ref_env = extract_audio_envelope(ref_meta.path, sample_rate=4000, env_fps=env_fps)
    if cam_env is None:
        cam_env = extract_audio_envelope(cam_meta.path, sample_rate=4000, env_fps=env_fps)
    if ref_env is None or cam_env is None:
        return AudioSyncResult(ok=False, method="audio_decode_failed")

    # Stage 1: Global coarse envelope sync
    min_ov = min(10.0, 0.25 * min(ref_meta.duration, cam_meta.duration))
    coarse_off, z_coarse, corr_peak, psr = _correlate_envelopes_global(
        ref_env, cam_env, env_fps=env_fps, min_overlap_sec=min_ov
    )
    min_z = _AUDIO_COARSE_STRONG_Z if strict_threshold else _AUDIO_COARSE_MIN_Z
    logger.debug(
        "Audio Stage-1 (%s -> %s): offset=%.3fs, z=%.2f, corr=%.3f, psr=%.2f (req z>=%.1f)",
        cam_meta.path.name,
        ref_meta.path.name,
        coarse_off,
        z_coarse,
        corr_peak,
        psr,
        min_z,
    )
    if z_coarse < min_z or psr < _AUDIO_COARSE_MIN_PSR or corr_peak < _AUDIO_COARSE_MIN_CORR:
        return AudioSyncResult(
            ok=False,
            offset_sec=coarse_off,
            method="low_confidence",
            z_score=z_coarse,
            corr_peak=corr_peak,
            psr=psr,
        )

    # Determine overlap interval on reference timeline
    ov_start = max(0.0, coarse_off)
    ov_end = min(ref_meta.duration, coarse_off + cam_meta.duration)
    ov_dur = ov_end - ov_start
    if ov_dur < 4.0:
        return AudioSyncResult(
            ok=True,
            offset_sec=coarse_off,
            drift_rate=0.0,
            method="audio_envelope",
            z_score=z_coarse,
            corr_peak=corr_peak,
            psr=psr,
        )

    # Stage 2: Multi-window fine GCC-PHAT + drift regression
    win_dur = min(24.0, max(6.0, ov_dur * 0.25))
    if ov_dur >= 180.0:
        n_win = 5
    elif ov_dur >= 60.0:
        n_win = 3
    elif ov_dur >= 20.0:
        n_win = 2
    else:
        n_win = 1

    margin = min(0.5 * win_dur + 1.5, ov_dur * 0.45)
    if n_win == 1 or (ov_end - margin) <= (ov_start + margin):
        centers = [0.5 * (ov_start + ov_end)]
    else:
        centers = list(np.linspace(ov_start + margin, ov_end - margin, n_win))

    sr_fine = 8000
    pad = 1.0
    gcc_pts: list[tuple[float, float, float]] = []  # (t_cam, t_ref, weight)
    env_pts: list[tuple[float, float, float]] = []

    for tc in centers:
        sa = max(0.0, tc - 0.5 * win_dur)
        ea = min(ref_meta.duration, sa + win_dur)
        actual_w = ea - sa
        if actual_w < 3.0:
            continue

        tb_exp = tc - coarse_off
        sb = max(0.0, tb_exp - 0.5 * actual_w - pad)
        eb = min(cam_meta.duration, tb_exp + 0.5 * actual_w + pad)
        if (eb - sb) < actual_w * 0.8:
            continue

        sig_a = extract_mono_audio(ref_meta.path, sample_rate=sr_fine, start_sec=sa, duration_sec=actual_w)
        sig_b = extract_mono_audio(cam_meta.path, sample_rate=sr_fine, start_sec=sb, duration_sec=eb - sb)
        if sig_a is None or sig_b is None:
            continue

        exp_lag = coarse_off - (sa - sb)
        lag_gcc, z_gcc = _gcc_phat_window(sig_a, sig_b, sr=sr_fine, expected_lag_sec=exp_lag, search_radius_sec=0.85)
        off_gcc = lag_gcc + sa - sb
        if z_gcc >= _AUDIO_FINE_MIN_Z and abs(off_gcc - coarse_off) <= 0.85:
            t_ref_m = tc
            t_cam_m = t_ref_m - off_gcc
            gcc_pts.append((t_cam_m, t_ref_m, z_gcc))

        # Also collect 1kHz fine envelope measurement as reverb-proof fallback
        lag_fe, z_fe = _fine_envelope_window(
            sig_a, sig_b, sr=sr_fine, expected_lag_sec=exp_lag, search_radius_sec=0.85
        )
        off_fe = lag_fe + sa - sb
        if z_fe >= _AUDIO_FINE_MIN_Z and abs(off_fe - coarse_off) <= 0.85:
            t_ref_m = tc
            t_cam_m = t_ref_m - off_fe
            env_pts.append((t_cam_m, t_ref_m, z_fe))

    # Prefer GCC-PHAT when we got reliable measurements; otherwise fine 1kHz envelope; otherwise Stage-1
    if len(gcc_pts) >= max(1, min(2, n_win)):
        pts = gcc_pts
        fine_method = "audio_gcc_phat"
    elif len(env_pts) >= max(1, min(2, n_win)):
        pts = env_pts
        fine_method = "audio_envelope"
    else:
        return AudioSyncResult(
            ok=True,
            offset_sec=coarse_off,
            drift_rate=0.0,
            method="audio_envelope",
            z_score=z_coarse,
            corr_peak=corr_peak,
            psr=psr,
            windows_used=0,
        )

    # Outlier rejection against median offset
    offs = np.array([tr - tc for tc, tr, _ in pts], dtype=np.float64)
    med_off = float(np.median(offs))
    inliers = [p for p, o in zip(pts, offs) if abs(o - med_off) <= 0.06]
    if not inliers:
        inliers = pts

    t_cams = np.array([p[0] for p in inliers], dtype=np.float64)
    t_refs = np.array([p[1] for p in inliers], dtype=np.float64)
    weights = np.array([max(1.0, p[2]) for p in inliers], dtype=np.float64)
    mean_z = float(np.mean(weights))

    span = float(np.max(t_cams) - np.min(t_cams)) if len(inliers) >= 2 else 0.0
    if len(inliers) >= 2 and span >= 60.0:
        # Weighted linear regression: t_ref = offset_0 + (1 + drift) * t_cam
        w_sum = float(np.sum(weights))
        x_bar = float(np.sum(weights * t_cams) / w_sum)
        y_bar = float(np.sum(weights * t_refs) / w_sum)
        dx = t_cams - x_bar
        dy = t_refs - y_bar
        var_x = float(np.sum(weights * dx * dx))
        if var_x > 1e-6:
            slope = float(np.sum(weights * dx * dy) / var_x)
            drift = slope - 1.0
            intercept = y_bar - slope * x_bar
            if abs(drift) <= _MAX_PLAUSIBLE_DRIFT:
                return AudioSyncResult(
                    ok=True,
                    offset_sec=float(intercept),
                    drift_rate=float(drift),
                    method=fine_method,
                    z_score=max(z_coarse, mean_z),
                    corr_peak=corr_peak,
                    psr=psr,
                    windows_used=len(inliers),
                )

    # Fallback to weighted mean offset with zero drift
    final_off = float(np.sum(weights * (t_refs - t_cams)) / np.sum(weights))
    return AudioSyncResult(
        ok=True,
        offset_sec=final_off,
        drift_rate=0.0,
        method=fine_method,
        z_score=max(z_coarse, mean_z),
        corr_peak=corr_peak,
        psr=psr,
        windows_used=len(inliers),
    )


def _select_reference_camera(metadatas: list[VideoMetadata], audio_cam_opt: Optional[int]) -> int:
    """Choose the reference clock camera (prefer user --audio-cam, else longest with audio)."""
    if audio_cam_opt is not None and 1 <= audio_cam_opt <= len(metadatas):
        return audio_cam_opt - 1
    # Prefer cameras with audio, non-GoPro (typically cleaner mic), and longest duration
    scored: list[tuple[int, int, float, int]] = []
    for i, m in enumerate(metadatas):
        has_a = 1 if m.has_audio else 0
        non_gopro = 0 if m.device_hint == "gopro" else 1
        scored.append((has_a, non_gopro, m.duration, -i))
    return int(max(range(len(metadatas)), key=lambda i: scored[i]))


def resolve_multicam_sessions(
    candidates: list[CandidateSession],
    config: TrackerConfig,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> list[MultiCamSession | DiscoveredVideo]:
    """Verify candidate multi-cam sessions via audio/metadata sync and emit finalized work items.

    Ambiguous candidates whose audio does not match are split cleanly back into standalone
    videos so unrelated recordings are never falsely merged.
    """
    resolved: list[MultiCamSession | DiscoveredVideo] = []

    for cand in candidates:
        if not cand.is_multicam:
            resolved.append(cand.videos[0])
            continue

        videos = cand.videos
        metas = cand.metadatas
        n = len(videos)

        # Manual --sync-offset shortcut for 2 cameras
        if config.sync_offset is not None and n == 2:
            syncs = [
                CameraSyncInfo(offset_sec=0.0, drift_rate=0.0, method="reference", confidence=1.0),
                CameraSyncInfo(
                    offset_sec=float(config.sync_offset),
                    drift_rate=0.0,
                    method="manual",
                    confidence=1.0,
                ),
            ]
            session = _finalize_session(videos, metas, syncs, ref_idx=0, config=config)
            resolved.append(session)
            continue

        ref_idx = _select_reference_camera(metas, config.audio_cam)
        ref_meta = metas[ref_idx]

        # Precompute reference audio envelope once if audio sync is enabled
        use_audio = config.sync_mode in {"auto", "audio"}
        ref_env: Optional[np.ndarray] = None
        if use_audio and ref_meta.has_audio:
            if progress_cb:
                progress_cb(f"Syncing audio against {ref_meta.path.name}...")
            ref_env = extract_audio_envelope(ref_meta.path, sample_rate=4000, env_fps=200.0)

        synced_indices: list[int] = [ref_idx]
        sync_map: dict[int, CameraSyncInfo] = {
            ref_idx: CameraSyncInfo(offset_sec=0.0, drift_rate=0.0, method="reference", confidence=1.0)
        }
        rejected_indices: list[int] = []

        for idx in range(n):
            if idx == ref_idx:
                continue
            cam_meta = metas[idx]
            kind, _ov, meta_off, _reason = _evaluate_metadata_pair(ref_meta, cam_meta)
            needs_audio_confirm = (cand.confidence == "possible") or (kind in {"tz_shift", "clock_reset", "none"})

            audio_res = AudioSyncResult(ok=False)
            if use_audio and ref_env is not None and cam_meta.has_audio:
                audio_res = sync_camera_pair_audio(
                    ref_meta=ref_meta,
                    cam_meta=cam_meta,
                    ref_env=ref_env,
                    strict_threshold=needs_audio_confirm and cand.confidence != "forced",
                )

            if audio_res.ok:
                sync_map[idx] = CameraSyncInfo(
                    offset_sec=audio_res.offset_sec,
                    drift_rate=audio_res.drift_rate,
                    method=audio_res.method,
                    confidence=audio_res.z_score,
                    raw_metadata_offset=meta_off,
                )
                synced_indices.append(idx)
                logger.info(
                    "Audio synced '%s' -> '%s': offset=%+.3fs, drift=%+.1f ppm (%s, z=%.1f, %d windows)",
                    cam_meta.path.name,
                    ref_meta.path.name,
                    audio_res.offset_sec,
                    audio_res.drift_rate * 1e6,
                    audio_res.method,
                    audio_res.z_score,
                    audio_res.windows_used,
                )
            elif config.sync_mode == "audio":
                logger.warning(
                    "Audio sync failed for '%s' vs '%s' (z=%.1f) and --sync audio was requested; keeping standalone.",
                    cam_meta.path.name,
                    ref_meta.path.name,
                    audio_res.z_score,
                )
                rejected_indices.append(idx)
            elif (not needs_audio_confirm or cand.confidence == "forced") and meta_off is not None:
                logger.warning(
                    "Audio sync unavailable/low-confidence for '%s' (z=%.1f); falling back to metadata offset (%+.2fs).",
                    cam_meta.path.name,
                    audio_res.z_score,
                    meta_off,
                )
                sync_map[idx] = CameraSyncInfo(
                    offset_sec=meta_off,
                    drift_rate=0.0,
                    method="metadata",
                    confidence=0.5,
                    raw_metadata_offset=meta_off,
                )
                synced_indices.append(idx)
            elif cand.confidence == "forced":
                logger.warning(
                    "No audio match or valid metadata offset for '%s' in --multicam on mode; aligning at 0.0s.",
                    cam_meta.path.name,
                )
                sync_map[idx] = CameraSyncInfo(
                    offset_sec=0.0,
                    drift_rate=0.0,
                    method="metadata",
                    confidence=0.1,
                    raw_metadata_offset=meta_off,
                )
                synced_indices.append(idx)
            else:
                logger.info(
                    "Candidate pair '%s' vs '%s' did not pass audio verification (z=%.1f); processing separately.",
                    cam_meta.path.name,
                    ref_meta.path.name,
                    audio_res.z_score,
                )
                rejected_indices.append(idx)

        if len(synced_indices) >= 2:
            # Order cameras chronologically by start time (stable on filename)
            synced_indices.sort(key=lambda i: (sync_map[i].offset_sec, videos[i].path.name.lower()))
            grp_videos = [videos[i] for i in synced_indices]
            grp_metas = [metas[i] for i in synced_indices]
            grp_syncs = [sync_map[i] for i in synced_indices]
            new_ref = synced_indices.index(ref_idx)
            resolved.append(_finalize_session(grp_videos, grp_metas, grp_syncs, ref_idx=new_ref, config=config))
        else:
            resolved.append(videos[ref_idx])

        # If 2+ videos were rejected from this candidate cluster (e.g. a separate same-day
        # multi-cam session pulled in by a ±TZ hypothesis), recursively pair them cleanly.
        if len(rejected_indices) >= 2:
            sub_videos = [videos[r_idx] for r_idx in rejected_indices]
            sub_cache = {videos[r_idx].path: metas[r_idx] for r_idx in rejected_indices}
            sub_cands = group_candidate_sessions(
                sub_videos,
                multicam_mode="auto" if config.multicam_mode != "off" else "off",
                metadatas_cache=sub_cache,
            )
            resolved.extend(resolve_multicam_sessions(sub_cands, config, progress_cb=progress_cb))
        else:
            for r_idx in rejected_indices:
                resolved.append(videos[r_idx])

    return resolved


def _finalize_session(
    videos: list[DiscoveredVideo],
    metas: list[VideoMetadata],
    syncs: list[CameraSyncInfo],
    ref_idx: int,
    config: TrackerConfig,
) -> MultiCamSession:
    """Shift offsets so global session timeline begins at 0.0 and compute overlap bounds."""
    min_start = min(s.offset_sec for s in syncs)
    cameras: list[SyncedCamera] = []
    for idx, (v, m, s) in enumerate(zip(videos, metas, syncs)):
        shifted = CameraSyncInfo(
            offset_sec=s.offset_sec - min_start,
            drift_rate=s.drift_rate,
            method=s.method,
            confidence=s.confidence,
            raw_metadata_offset=s.raw_metadata_offset,
        )
        dev_tag = f" ({m.device_hint})" if m.device_hint else ""
        cameras.append(
            SyncedCamera(
                index=idx,
                label=f"Cam {idx + 1}{dev_tag}",
                video=v,
                metadata=m,
                sync=shifted,
            )
        )

    duration = max(c.global_end for c in cameras)
    # Overlap region where at least 2 cameras cover the session
    starts_sorted = sorted(c.global_start for c in cameras)
    ends_sorted = sorted((c.global_end for c in cameras), reverse=True)
    ov_start = starts_sorted[1] if len(cameras) >= 2 else 0.0
    ov_end = ends_sorted[1] if len(cameras) >= 2 else duration
    if ov_end < ov_start:
        ov_start = ov_end = 0.0

    # Audio master camera: explicit --audio-cam, else ref camera if it has audio, else longest audio cam
    if config.audio_cam is not None and 1 <= config.audio_cam <= len(cameras):
        audio_idx = config.audio_cam - 1
    elif cameras[ref_idx].metadata.has_audio:
        audio_idx = ref_idx
    else:
        with_a = [c.index for c in cameras if c.metadata.has_audio]
        audio_idx = max(with_a, key=lambda i: cameras[i].metadata.duration) if with_a else ref_idx

    # Unified CFR output FPS: reference camera's clean snapped FPS (capped at 60)
    target_fps = float(cameras[ref_idx].metadata.fps)
    if target_fps <= 0.0:
        target_fps = 30.0

    return MultiCamSession(
        session_name=_build_session_name(metas),
        cameras=cameras,
        ref_cam_idx=ref_idx,
        audio_cam_idx=audio_idx,
        target_fps=target_fps,
        duration=duration,
        overlap_start=ov_start,
        overlap_end=ov_end,
    )


# ---------------------------------------------------------------------------
# 3. Angle Quality Scoring, Auto-Director Switching & Multi-Cam Highlights
# ---------------------------------------------------------------------------


def _bbox_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    ix1 = max(float(box_a[0]), float(box_b[0]))
    iy1 = max(float(box_a[1]), float(box_b[1]))
    ix2 = min(float(box_a[2]), float(box_b[2]))
    iy2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, float(box_a[2] - box_a[0]) * float(box_a[3] - box_a[1]))
    area_b = max(1.0, float(box_b[2] - box_b[0]) * float(box_b[3] - box_b[1]))
    return inter / max(area_a + area_b - inter, 1.0)


def _score_step_angle_quality(step: StepRecord, frame_height: int) -> float:
    """Rate how clearly this camera angle frames the two active sparring fighters [0..1].

    Rewards:
      - Both active boxers cleanly detected simultaneously
      - Low mutual bbox overlap / strong horizontal separation (neither blocking the other!)
      - High pose clarity (visible wrists, detected facing vectors)
      - Comfortable fighter size and margin away from frame borders
    """
    pair = step.active_pair
    if pair is None:
        return 0.0

    oa = step.observations.get(pair[0])
    ob = step.observations.get(pair[1])
    if oa is None and ob is None:
        return 0.0

    h_frame = max(float(frame_height), 1.0)
    if oa is None or ob is None:
        # Single boxer visible (occluded behind opponent or out of frame) -> strongly prefer other cam
        vis = oa if oa is not None else ob
        assert vis is not None
        scale = float(np.clip((vis.height / h_frame) / 0.35, 0.2, 1.0))
        edge = float(np.clip(vis.edge_dist / 0.12, 0.2, 1.0))
        return 0.22 * (0.5 * scale + 0.5 * edge)

    # Both active boxers detected!
    h_avg = max(0.5 * (oa.height + ob.height), 1.0)

    # 1. Anti-occlusion / separation score (the #1 value of a second camera angle)
    iou = _bbox_iou(oa.bbox, ob.bbox)
    h_sep = abs(float(oa.torso[0] - ob.torso[0])) / h_avg
    anti_occ = max(0.0, 1.0 - min(1.0, iou * 1.45))
    sep_factor = 0.45 + 0.55 * float(np.clip(h_sep / 0.65, 0.0, 1.0))
    sep_score = anti_occ * sep_factor

    # 2. Pose clarity (wrists + facing)
    n_wrists = sum(1 for w in getattr(oa, "wrists", (None, None)) if w is not None) + sum(
        1 for w in getattr(ob, "wrists", (None, None)) if w is not None
    )
    n_facing = int(oa.facing is not None) + int(ob.facing is not None)
    pose_score = 0.65 * (n_wrists / 4.0) + 0.35 * (n_facing / 2.0)

    # 3. Fighter scale (sweet spot 18%..65% of frame height; penalized if tiny or clipped)
    rel_h = h_avg / h_frame
    if rel_h < 0.25:
        scale_score = float(np.clip((rel_h - 0.05) / 0.20, 0.15, 1.0))
    elif rel_h <= 0.72:
        scale_score = 1.0
    else:
        scale_score = float(np.clip(1.0 - (rel_h - 0.72) / 0.35, 0.35, 1.0))

    # 4. Frame margin (both fighters comfortably inside frame)
    min_edge = min(float(oa.edge_dist), float(ob.edge_dist))
    edge_score = float(np.clip(min_edge / 0.14, 0.15, 1.0))

    # 5. Activity confidence tie-breaker
    act_bonus = float(np.clip(step.active_score / 1.5, 0.0, 1.0))

    q = (
        0.42 * sep_score
        + 0.24 * pose_score
        + 0.16 * scale_score
        + 0.12 * edge_score
        + 0.06 * act_bonus
    )
    return float(np.clip(q, 0.0, 1.0))


def build_director_plan(
    session: MultiCamSession,
    analyses: list[TrackAnalysisResult],
    config: TrackerConfig,
    fused_intensity: Optional[np.ndarray] = None,
    intensity_bin_size: float = 0.5,
    bin_size: float = 0.25,
) -> MultiCamDirectorPlan:
    """Compute per-camera smoothed angle quality curves and schedule broadcast-style camera cuts."""
    n_cam = len(session.cameras)
    n_bins = max(1, int(np.ceil(session.duration / bin_size)))
    bin_times = np.arange(n_bins, dtype=np.float64) * bin_size

    raw_q = np.zeros((n_cam, n_bins), dtype=np.float32)
    counts = np.zeros((n_cam, n_bins), dtype=np.int32)
    avail = np.zeros((n_cam, n_bins), dtype=bool)

    for c_idx, (cam, an) in enumerate(zip(session.cameras, analyses)):
        avail[c_idx] = (bin_times >= cam.global_start - 0.05) & (bin_times <= cam.global_end + 0.05)
        for step in an.steps:
            t_g = cam.sync.local_to_global(step.timestamp)
            b = int(np.floor(t_g / bin_size))
            if 0 <= b < n_bins:
                q = _score_step_angle_quality(step, cam.metadata.height)
                raw_q[c_idx, b] += q
                counts[c_idx, b] += 1

        valid = counts[c_idx] > 0
        raw_q[c_idx, valid] /= counts[c_idx, valid]

        # Fill isolated missing analysis bins inside coverage via nearest-neighbor interpolation
        if np.any(valid) and np.any(avail[c_idx] & ~valid):
            v_idx = np.flatnonzero(valid)
            missing = np.flatnonzero(avail[c_idx] & ~valid)
            raw_q[c_idx, missing] = np.interp(missing, v_idx, raw_q[c_idx, v_idx])

        # Smooth quality curve (~0.9s sigma) so single-frame detector flicker never causes rapid cuts
        if n_bins >= 3:
            smooth = gaussian_filter1d(raw_q[c_idx].astype(np.float64), sigma=0.9 / bin_size)
            raw_q[c_idx] = np.where(avail[c_idx], np.clip(smooth, 0.0, 1.0), 0.0).astype(np.float32)

    # Schedule camera cuts with hysteresis, occlusion rescue, and optional rhythm cuts
    min_shot = max(1.0, float(config.min_shot_duration))
    max_shot = max(0.0, float(config.max_shot_duration))
    sustain_bins = max(1, int(round(0.75 / bin_size)))
    rescue_bins = max(1, int(round(0.75 / bin_size)))

    active_cam = np.zeros(n_bins, dtype=np.int32)
    cut_reasons: dict[int, str] = {}

    # Pick best initial available camera
    init_avail = np.flatnonzero(avail[:, 0])
    cur_cam = int(init_avail[int(np.argmax(raw_q[init_avail, 0]))]) if len(init_avail) > 0 else 0
    shot_start_bin = 0
    cut_reasons[0] = "opening"

    challenger_cam = -1
    challenger_streak = 0
    rescue_streak = 0

    for b in range(n_bins):
        t_g = float(bin_times[b])
        avail_cams = [c for c in range(n_cam) if avail[c, b]]

        # 1. Current camera unavailable -> mandatory cut to best available
        if not avail[cur_cam, b]:
            if avail_cams:
                cur_cam = max(avail_cams, key=lambda c: float(raw_q[c, b]))
                shot_start_bin = b
                cut_reasons[b] = "solo" if len(avail_cams) == 1 else "coverage_switch"
                challenger_cam = -1
                challenger_streak = 0
                rescue_streak = 0
            active_cam[b] = cur_cam
            continue

        if len(avail_cams) <= 1:
            active_cam[b] = cur_cam
            challenger_cam = -1
            challenger_streak = 0
            rescue_streak = 0
            continue

        shot_elapsed = (b - shot_start_bin) * bin_size
        q_cur = float(raw_q[cur_cam, b])
        others = [c for c in avail_cams if c != cur_cam]
        best_alt = max(others, key=lambda c: float(raw_q[c, b]))
        q_alt = float(raw_q[best_alt, b])

        # Check if we're in the dead-middle of an intense punch peak (avoid unnecessary rhythm cuts)
        in_peak_flurry = False
        if fused_intensity is not None and len(fused_intensity) > 0:
            ib = int(np.clip(np.floor(t_g / max(intensity_bin_size, 0.1)), 0, len(fused_intensity) - 1))
            in_peak_flurry = float(fused_intensity[ib]) >= config.highlight_threshold

        # 2. Emergency occlusion/lost-fighters rescue (allowed even before min_shot_duration)
        if q_cur < 0.18 and q_alt >= 0.42:
            rescue_streak += 1
        else:
            rescue_streak = 0

        if rescue_streak >= rescue_bins and shot_elapsed >= 1.25:
            cur_cam = best_alt
            shot_start_bin = b
            cut_reasons[b] = "occlusion_rescue"
            challenger_cam = -1
            challenger_streak = 0
            rescue_streak = 0
            active_cam[b] = cur_cam
            continue

        # 3. Quality-driven angle upgrade (after min_shot_duration, with hysteresis)
        meaningfully_better = (q_alt >= q_cur + 0.09) or (q_cur > 0.05 and q_alt >= q_cur * 1.18 and q_alt >= 0.35)
        if shot_elapsed >= min_shot and meaningfully_better:
            if challenger_cam == best_alt:
                challenger_streak += 1
            else:
                challenger_cam = best_alt
                challenger_streak = 1
            if challenger_streak >= sustain_bins:
                cur_cam = best_alt
                shot_start_bin = b
                cut_reasons[b] = "better_angle"
                challenger_cam = -1
                challenger_streak = 0
                active_cam[b] = cur_cam
                continue
        else:
            challenger_cam = -1
            challenger_streak = 0

        # 4. Rhythm / variety cut after max_shot_duration if another camera has a clear view
        if max_shot > 0.0 and shot_elapsed >= max_shot:
            # Prefer waiting slightly past a punch peak (up to +3s) so we cut on a natural beat
            allow_rhythm = (not in_peak_flurry) or (shot_elapsed >= max_shot + 3.0)
            if allow_rhythm and q_alt >= max(0.32, q_cur * 0.78):
                cur_cam = best_alt
                shot_start_bin = b
                cut_reasons[b] = "rhythm"
                challenger_cam = -1
                challenger_streak = 0
                active_cam[b] = cur_cam
                continue

        active_cam[b] = cur_cam

    # Compress bin array into clean contiguous CameraShot objects
    shots: list[CameraShot] = []
    if n_bins > 0:
        seg_start_b = 0
        seg_cam = int(active_cam[0])
        for b in range(1, n_bins + 1):
            if b == n_bins or int(active_cam[b]) != seg_cam:
                s_t = float(bin_times[seg_start_b])
                e_t = float(min(session.duration, b * bin_size))
                mean_q = float(np.mean(raw_q[seg_cam, seg_start_b:b])) if b > seg_start_b else 0.0
                shots.append(
                    CameraShot(
                        cam_idx=seg_cam,
                        start=s_t,
                        end=e_t,
                        reason=cut_reasons.get(seg_start_b, "switch"),
                        mean_quality=mean_q,
                    )
                )
                if b < n_bins:
                    seg_start_b = b
                    seg_cam = int(active_cam[b])

    return MultiCamDirectorPlan(
        bin_times=bin_times,
        bin_size=bin_size,
        quality_matrix=raw_q,
        avail_matrix=avail,
        active_cam_per_bin=active_cam,
        shots=shots,
    )


def fuse_multicam_highlights(
    session: MultiCamSession,
    cam_highlights: list[HighlightAnalysis],
    config: TrackerConfig,
) -> HighlightAnalysis:
    """Fuse per-camera highlight curves and warmup detections onto the global session timeline."""
    bin_size = max(0.25, float(config.highlight_bin_sec))
    n_bins = max(1, int(np.ceil(session.duration / bin_size)))
    bin_times = np.arange(n_bins, dtype=np.float32) * bin_size

    fused_int = np.zeros(n_bins, dtype=np.float32)
    fused_prox = np.zeros(n_bins, dtype=np.float32)
    fused_mot = np.zeros(n_bins, dtype=np.float32)
    fused_audio = np.zeros(n_bins, dtype=np.float32)
    has_any_audio = False

    # Sample each camera's curves onto global timeline
    cam_int_rows: list[np.ndarray] = []
    cam_cov_rows: list[np.ndarray] = []
    warmup_candidates: list[float] = []
    merged_pair_changes: list[PairChangeEvent] = []

    for cam, hl in zip(session.cameras, cam_highlights):
        row_i = np.zeros(n_bins, dtype=np.float32)
        row_cov = np.zeros(n_bins, dtype=bool)
        if len(hl.timestamps) > 0:
            t_local_bins = (bin_times.astype(np.float64) - cam.sync.offset_sec) / (1.0 + cam.sync.drift_rate)
            valid = (t_local_bins >= float(hl.timestamps[0]) - 0.1) & (
                t_local_bins <= float(hl.timestamps[-1]) + hl.bin_size
            )
            idx_local = np.clip(
                np.floor((t_local_bins - float(hl.timestamps[0])) / max(hl.bin_size, 1e-3)).astype(np.int64),
                0,
                len(hl.intensity) - 1,
            )
            row_i[valid] = hl.intensity[idx_local[valid]]
            row_cov[valid] = True
            fused_prox[valid] = np.maximum(fused_prox[valid], hl.proximity[idx_local[valid]])
            fused_mot[valid] = np.maximum(fused_mot[valid], hl.motion[idx_local[valid]])
            if hl.audio is not None:
                has_any_audio = True
                fused_audio[valid] = np.maximum(fused_audio[valid], hl.audio[idx_local[valid]])

        cam_int_rows.append(row_i)
        cam_cov_rows.append(row_cov)

        # Track confirmed sparring start in global coordinates
        if hl.warmup_end_sec < cam.metadata.duration - 1.0:
            warmup_candidates.append(max(0.0, cam.sync.local_to_global(hl.warmup_end_sec)))

        for evt in hl.pair_changes:
            t_g = cam.sync.local_to_global(evt.timestamp)
            if 0.0 <= t_g <= session.duration:
                merged_pair_changes.append(
                    PairChangeEvent(
                        timestamp=t_g,
                        frame_idx=int(round(t_g * session.target_fps)),
                        previous_pair=evt.previous_pair,
                        new_pair=evt.new_pair,
                        previous_score=evt.previous_score,
                        new_score=evt.new_score,
                        is_rotation=evt.is_rotation,
                        reason=f"{cam.label}: {evt.reason}",
                    )
                )

    merged_pair_changes.sort(key=lambda e: e.timestamp)

    # Combine per-camera intensities: 0.78 * max + 0.22 * mean across covering cameras
    # so exchanges hidden from one angle still trigger cleanly via the clear angle.
    int_stack = np.stack(cam_int_rows, axis=0)
    cov_stack = np.stack(cam_cov_rows, axis=0)
    cov_count = np.sum(cov_stack, axis=0)
    max_int = np.max(int_stack, axis=0)
    mean_int = np.divide(
        np.sum(int_stack * cov_stack, axis=0),
        np.maximum(cov_count, 1),
        dtype=np.float32,
    )
    fused_int = np.where(cov_count >= 2, 0.78 * max_int + 0.22 * mean_int, max_int).astype(np.float32)

    # Warmup end: earliest confirmed sparring across cameras
    warmup_mask = np.zeros(n_bins, dtype=bool)
    if config.skip_warmup:
        if warmup_candidates:
            warmup_end_sec = min(warmup_candidates)
            if warmup_end_sec > 12.0:
                cut_b = int(np.clip(np.floor(warmup_end_sec / bin_size), 0, n_bins))
                warmup_mask[:cut_b] = True
                fused_int[:cut_b] = 0.0
            else:
                warmup_end_sec = 0.0
        else:
            warmup_end_sec = session.duration
            warmup_mask[:] = True
            fused_int[:] = 0.0
    else:
        warmup_end_sec = 0.0

    # Dual-threshold hysteresis seed & grow (identical to single-camera clavel)
    trigger_thr = float(config.highlight_threshold)
    sustain_thr = (
        float(config.highlight_sustain_threshold)
        if config.highlight_sustain_threshold is not None
        else float(np.clip(trigger_thr * 0.70, 0.15, trigger_thr))
    )
    min_core_bins = max(1, int(round(config.highlight_min_duration / bin_size)))

    above_trigger = fused_int >= trigger_thr
    raw_intervals: list[tuple[float, float]] = []
    idx = 0
    while idx < n_bins:
        if not above_trigger[idx]:
            idx += 1
            continue
        seed_start = idx
        while idx < n_bins and above_trigger[idx]:
            idx += 1
        seed_end = idx
        if (seed_end - seed_start) < min_core_bins:
            continue

        exp_start = seed_start
        dips = 0
        while exp_start > 0:
            pv = float(fused_int[exp_start - 1])
            if pv >= sustain_thr:
                exp_start -= 1
                dips = 0
            elif dips == 0 and pv >= sustain_thr * 0.85 and exp_start - 2 >= 0 and float(fused_int[exp_start - 2]) >= sustain_thr:
                exp_start -= 1
                dips += 1
            else:
                break

        exp_end = seed_end
        dips = 0
        while exp_end < n_bins:
            nv = float(fused_int[exp_end])
            if nv >= sustain_thr:
                exp_end += 1
                dips = 0
            elif dips == 0 and nv >= sustain_thr * 0.85 and exp_end + 1 < n_bins and float(fused_int[exp_end + 1]) >= sustain_thr:
                exp_end += 1
                dips += 1
            else:
                break

        seg_s = max(0.0, exp_start * bin_size - config.highlight_buffer)
        seg_e = min(session.duration, exp_end * bin_size + config.highlight_buffer)
        raw_intervals.append((seg_s, seg_e))

    merged: list[tuple[float, float]] = []
    for s, e in raw_intervals:
        if not merged:
            merged.append((s, e))
        else:
            ps, pe = merged[-1]
            if s <= pe + config.highlight_merge_gap:
                merged[-1] = (ps, max(pe, e))
            else:
                merged.append((s, e))

    segments: list[HighlightSegment] = []
    for seg_idx, (s, e) in enumerate(merged, start=1):
        b0 = max(0, int(np.floor(s / bin_size)))
        b1 = min(n_bins, int(np.ceil(e / bin_size)))
        win = fused_int[b0:b1]
        if len(win) == 0:
            continue
        lp = int(np.argmax(win))
        segments.append(
            HighlightSegment(
                index=seg_idx,
                start=s,
                end=e,
                peak_time=float(b0 + lp) * bin_size,
                peak_score=float(win[lp]),
                mean_score=float(np.mean(win)),
                active_pair=None,
            )
        )

    return HighlightAnalysis(
        timestamps=bin_times,
        intensity=fused_int,
        proximity=fused_prox,
        motion=fused_mot,
        audio=fused_audio if has_any_audio else None,
        rotation_mask=np.zeros(n_bins, dtype=bool),
        segments=segments,
        pair_changes=merged_pair_changes,
        bin_size=bin_size,
        warmup_end_sec=warmup_end_sec,
        warmup_mask=warmup_mask,
    )


def export_multicam_reports(
    session: MultiCamSession,
    director: MultiCamDirectorPlan,
    highlights: HighlightAnalysis,
    out_dir: Path,
    config: TrackerConfig,
) -> tuple[Path, Path]:
    """Export unified multi-cam timestamps.json and timestamps.csv (sync + cuts + highlights)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "timestamps.json"
    csv_path = out_dir / "timestamps.csv"

    # Per-camera screen-time breakdown
    total_shot_dur = max(sum(s.duration for s in director.shots), 1e-6)
    cam_share: list[dict] = []
    for cam in session.cameras:
        dur_c = sum(s.duration for s in director.shots if s.cam_idx == cam.index)
        cam_share.append(
            {
                "camera_index": cam.index + 1,
                "label": cam.label,
                "file": cam.video.path.name,
                "device_hint": cam.metadata.device_hint or "generic",
                "resolution": f"{cam.metadata.width}x{cam.metadata.height}",
                "fps": round(cam.metadata.fps, 3),
                "duration_sec": round(cam.metadata.duration, 3),
                "applied_rotation_cw": int(cam.metadata.extra_rotation_cw),
                "global_start_sec": round(cam.global_start, 3),
                "global_end_sec": round(cam.global_end, 3),
                "screen_time_sec": round(dur_c, 2),
                "screen_time_pct": round(100.0 * dur_c / total_shot_dur, 1),
                "is_reference_clock": cam.index == session.ref_cam_idx,
                "is_master_audio": cam.index == session.audio_cam_idx,
                "sync": cam.sync.to_dict(),
            }
        )

    sustain_eff = (
        config.highlight_sustain_threshold
        if config.highlight_sustain_threshold is not None
        else round(config.highlight_threshold * 0.70, 4)
    )
    payload = {
        "session": session.session_name,
        "duration_sec": round(session.duration, 3),
        "overlap_sec": [round(session.overlap_start, 3), round(session.overlap_end, 3)],
        "target_fps": round(session.target_fps, 3),
        "settings": {
            "montage": config.montage_style,
            "sync_mode": config.sync_mode,
            "min_shot_duration_sec": config.min_shot_duration,
            "max_shot_duration_sec": config.max_shot_duration,
            "model": config.model_name,
            "threshold": config.highlight_threshold,
            "sustain_threshold": sustain_eff,
            "buffer_sec": config.highlight_buffer,
            "merge_gap_sec": config.highlight_merge_gap,
            "skip_warmup": config.skip_warmup,
        },
        "cameras": cam_share,
        "summary": {
            "warmup_end_sec": round(float(highlights.warmup_end_sec), 3),
            "highlight_count": len(highlights.segments),
            "highlights_total_duration_sec": round(sum(s.duration for s in highlights.segments), 3),
            "camera_shot_count": len(director.shots),
        },
        "camera_shots": [s.to_dict() for s in director.shots],
        "highlights": [seg.to_dict() for seg in highlights.segments],
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    rows: list[dict] = []
    for seg in highlights.segments:
        rows.append(
            {
                "event_type": "highlight",
                "start_sec": f"{seg.start:.3f}",
                "end_sec": f"{seg.end:.3f}",
                "duration_sec": f"{seg.duration:.3f}",
                "score": f"{seg.peak_score:.4f}",
                "camera": f"cam_{director.camera_at(seg.peak_time) + 1}",
                "details": f"clip_{seg.index:03d} (mean={seg.mean_score:.3f}, peak_t={seg.peak_time:.1f}s)",
            }
        )
    for shot in director.shots:
        cam_name = session.cameras[shot.cam_idx].video.path.name
        rows.append(
            {
                "event_type": "camera_shot",
                "start_sec": f"{shot.start:.3f}",
                "end_sec": f"{shot.end:.3f}",
                "duration_sec": f"{shot.duration:.3f}",
                "score": f"{shot.mean_quality:.4f}",
                "camera": f"cam_{shot.cam_idx + 1}",
                "details": f"{cam_name} ({shot.reason})",
            }
        )
    rows.sort(key=lambda r: (float(r["start_sec"]), r["event_type"]))

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["event_type", "start_sec", "end_sec", "duration_sec", "score", "camera", "details"],
        )
        writer.writeheader()
        writer.writerows(rows)

    return json_path, csv_path


# ---------------------------------------------------------------------------
# 4. Multi-Camera Crop Trajectory & Streaming Montage Renderer
# ---------------------------------------------------------------------------


def panel_aspect_for_montage(n_cams: int, out_w: int, out_h: int, style: str) -> float:
    """Return the aspect ratio of each camera's frame panel for the chosen montage style."""
    if style == "split" and n_cams == 2:
        divider = 2
        cell_w = max(2, (out_w - divider) // 2)
        return float(cell_w) / float(max(1, out_h))
    return float(out_w) / float(max(1, out_h))


def compute_multicam_crops(
    session: MultiCamSession,
    analyses: list[TrackAnalysisResult],
    config: TrackerConfig,
    panel_aspect_ratio: Optional[float] = None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Compute per-camera smoothed crop trajectories matching the target panel aspect ratio."""
    eff_cfg = config
    if panel_aspect_ratio is not None and abs(panel_aspect_ratio - config.aspect_ratio) > 1e-4:
        # Clone minimal framing config with panel aspect ratio (e.g. half-width panel for split-screen)
        from dataclasses import replace

        eff_cfg = replace(config, aspect_ratio_str=f"{panel_aspect_ratio:.6f}")

    all_crops: list[np.ndarray] = []
    all_ts: list[np.ndarray] = []
    for cam, an in zip(session.cameras, analyses):
        span_start = an.start_sec
        span_end = max(an.end_sec, span_start + 1.0 / max(cam.metadata.fps, 1.0))
        n_native = max(1, int(np.ceil((span_end - span_start) * cam.metadata.fps)) + 1)
        crop_ts = span_start + np.arange(n_native, dtype=np.float64) / cam.metadata.fps
        union_boxes, _ = build_active_union_boxes(an, crop_ts, eff_cfg)
        crops = compute_smooth_crop_trajectory(
            union_boxes=union_boxes,
            frame_width=cam.metadata.width,
            frame_height=cam.metadata.height,
            fps=cam.metadata.fps,
            config=eff_cfg,
        )
        all_crops.append(crops)
        all_ts.append(crop_ts)
    return all_crops, all_ts


def _plan_master_audio_segments(
    session: MultiCamSession,
    seg_start: float,
    seg_end: float,
) -> list[tuple[Optional[Path], float, float, float]]:
    """Plan continuous audio segments covering [seg_start, seg_end] using master audio camera first."""
    master = session.cameras[session.audio_cam_idx]
    audio_cams = [c for c in session.cameras if c.metadata.has_audio]
    if not audio_cams:
        return []

    def _make_seg(cam: SyncedCamera, g_s: float, g_e: float) -> tuple[Optional[Path], float, float, float]:
        loc_s = max(0.0, cam.sync.global_to_local(g_s))
        dur = max(0.0, g_e - g_s)
        # speed_ratio = local_rate / global_rate = 1 / (1 + drift_rate)
        speed = 1.0 / (1.0 + cam.sync.drift_rate)
        return (cam.metadata.path, loc_s, dur, speed)

    segments: list[tuple[Optional[Path], float, float, float]] = []
    t = seg_start

    # Prefer master audio whenever it covers t; fill head/tail solo regions with fallback audio camera
    if master.metadata.has_audio:
        m_s = max(seg_start, master.global_start)
        m_e = min(seg_end, master.global_end)
    else:
        m_s = m_e = seg_start

    def _fill_gap(g_a: float, g_b: float) -> None:
        cur = g_a
        while cur < g_b - 0.05:
            covering = [c for c in audio_cams if c.global_start <= cur + 0.05 and c.global_end > cur + 0.05]
            if covering:
                best = max(covering, key=lambda c: min(g_b, c.global_end))
                nxt = min(g_b, best.global_end)
                segments.append(_make_seg(best, cur, nxt))
                cur = nxt
            else:
                future = [c.global_start for c in audio_cams if c.global_start > cur]
                nxt = min(g_b, min(future)) if future else g_b
                segments.append((None, 0.0, nxt - cur, 1.0))
                cur = nxt

    if m_e > m_s + 0.05:
        if m_s > t + 0.05:
            _fill_gap(t, m_s)
        segments.append(_make_seg(master, m_s, m_e))
        if seg_end > m_e + 0.05:
            _fill_gap(m_e, seg_end)
    else:
        _fill_gap(seg_start, seg_end)

    return segments


class _CameraStreamSlot:
    """Lazy synchronized streaming decoder for one camera on the global session timeline."""

    def __init__(
        self,
        cam: SyncedCamera,
        crops: np.ndarray,
        crop_timestamps: np.ndarray,
        target_fps: float,
        max_decode_w: int,
        hwaccel: bool,
    ) -> None:
        self.cam = cam
        self.crops = crops
        self.crop_timestamps = crop_timestamps
        # Decode at out_fps * (1 + drift_rate) so every emitted frame locks 1-to-1 to global frames!
        self.decode_fps = float(target_fps) * (1.0 + cam.sync.drift_rate)
        self.read_w, self.read_h = compute_even_dimensions(
            cam.metadata.width, cam.metadata.height, max_width=max_decode_w
        )
        self.scale_x = self.read_w / float(cam.metadata.width)
        self.scale_y = self.read_h / float(cam.metadata.height)
        self.hwaccel = hwaccel

        self._reader: Optional[FFmpegFrameReader] = None
        self._iter = None
        self._finished = False
        self._last_frame: Optional[np.ndarray] = None
        self._last_local_ts: float = 0.0

    def _open_at(self, local_start: float, local_dur: float) -> None:
        self._reader = FFmpegFrameReader(
            video_path=self.cam.metadata.path,
            out_width=self.read_w,
            out_height=self.read_h,
            target_fps=self.decode_fps,
            start_sec=max(0.0, local_start),
            duration_sec=max(0.1, local_dur),
            hwaccel=self.hwaccel,
            codec_name=self.cam.metadata.codec_name,
            rotation=self.cam.metadata.rotation,
            extra_rotation_cw=self.cam.metadata.extra_rotation_cw,
        )
        self._reader.__enter__()
        self._iter = iter(self._reader)

    def next_frame_at(self, t_global: float, seg_end_global: float) -> Optional[tuple[np.ndarray, float]]:
        """Advance stream if camera covers `t_global`, returning (raw_frame, local_ts) or None."""
        if self._finished:
            return None

        local_t = self.cam.sync.global_to_local(t_global)
        if local_t < -0.5 / max(self.decode_fps, 1.0):
            return None
        if local_t > self.cam.metadata.duration + 0.05:
            self.close()
            self._finished = True
            return None

        if self._reader is None:
            rem_global = max(0.1, min(seg_end_global, self.cam.global_end) - t_global)
            rem_local = rem_global / (1.0 + self.cam.sync.drift_rate) + 0.5
            self._open_at(max(0.0, local_t), rem_local)

        assert self._iter is not None
        try:
            _fidx, ts, frame = next(self._iter)
            self._last_frame = frame
            self._last_local_ts = ts
            return frame, ts
        except StopIteration:
            self.close()
            self._finished = True
            return None

    def crop_frame(self, frame: np.ndarray, local_ts: float, out_w: int, out_h: int) -> np.ndarray:
        if len(self.crops) == 0:
            interp = cv2.INTER_AREA if frame.shape[1] >= out_w else cv2.INTER_LINEAR
            return cv2.resize(frame, (out_w, out_h), interpolation=interp)
        cidx = int(np.clip(np.searchsorted(self.crop_timestamps, local_ts), 0, len(self.crops) - 1))
        cbox = self.crops[cidx]
        if self.read_w != self.cam.metadata.width or self.read_h != self.cam.metadata.height:
            cbox = np.array(
                [
                    cbox[0] * self.scale_x,
                    cbox[1] * self.scale_y,
                    cbox[2] * self.scale_x,
                    cbox[3] * self.scale_y,
                ],
                dtype=np.float32,
            )
        return crop_and_resize_frame(frame, cbox, out_w, out_h)

    def close(self) -> None:
        if self._reader is not None:
            self._reader.close()
            self._reader = None
            self._iter = None


def _compose_split_frame(
    frames: list[Optional[np.ndarray]],
    slots: list[_CameraStreamSlot],
    local_ts_list: list[float],
    out_w: int,
    out_h: int,
    labels: list[str],
    draw_labels: bool = False,
) -> np.ndarray:
    """Compose N synchronized cameras into a clean side-by-side or 2x2 split-screen frame."""
    canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    n = len(frames)
    divider = 2

    if n == 2:
        cols, rows = 2, 1
    else:
        cols = 2
        rows = int(np.ceil(n / 2.0))

    cell_w = (out_w - divider * (cols - 1)) // cols
    cell_h = (out_h - divider * (rows - 1)) // rows
    # Ensure >= 2px
    cell_w = max(2, cell_w)
    cell_h = max(2, cell_h)

    for idx in range(n):
        r = idx // cols
        c = idx % cols
        x0 = c * (cell_w + divider)
        y0 = r * (cell_h + divider)
        w_here = (out_w - x0) if c == cols - 1 else cell_w
        h_here = (out_h - y0) if r == rows - 1 else cell_h

        fr = frames[idx]
        if fr is not None:
            panel = slots[idx].crop_frame(fr, local_ts_list[idx], w_here, h_here)
            canvas[y0 : y0 + h_here, x0 : x0 + w_here] = panel
            if draw_labels:
                cv2.putText(
                    canvas,
                    labels[idx],
                    (x0 + 12, y0 + 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
        else:
            canvas[y0 : y0 + h_here, x0 : x0 + w_here] = (18, 18, 22)
            txt = f"{labels[idx]} — waiting"
            cv2.putText(
                canvas,
                txt,
                (x0 + 18, y0 + h_here // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (120, 120, 130),
                1,
                cv2.LINE_AA,
            )
    return canvas


def _compose_pip_frame(
    main_idx: int,
    frames: list[Optional[np.ndarray]],
    slots: list[_CameraStreamSlot],
    local_ts_list: list[float],
    out_w: int,
    out_h: int,
) -> np.ndarray:
    """Compose active camera full-screen with secondary angle as a crisp bottom-right PiP inset."""
    # Main canvas
    if frames[main_idx] is not None:
        canvas = slots[main_idx].crop_frame(frames[main_idx], local_ts_list[main_idx], out_w, out_h)
    else:
        # Fallback to first available camera
        avail_idx = next((i for i, f in enumerate(frames) if f is not None), None)
        if avail_idx is None:
            return np.zeros((out_h, out_w, 3), dtype=np.uint8)
        canvas = slots[avail_idx].crop_frame(frames[avail_idx], local_ts_list[avail_idx], out_w, out_h)
        main_idx = avail_idx

    # Secondary PiP inset (first other active camera)
    pip_idx = next((i for i, f in enumerate(frames) if i != main_idx and f is not None), None)
    if pip_idx is not None:
        pip_w = max(120, int(round(out_w * 0.28)))
        pip_w -= pip_w % 2
        pip_h = max(68, int(round(pip_w * (out_h / float(out_w)))))
        pip_h -= pip_h % 2
        margin = max(12, int(round(out_w * 0.015)))
        border = 2

        x1 = out_w - margin - pip_w
        y1 = out_h - margin - pip_h
        if x1 >= border and y1 >= border:
            inset = slots[pip_idx].crop_frame(frames[pip_idx], local_ts_list[pip_idx], pip_w, pip_h)
            canvas[y1 - border : y1 + pip_h + border, x1 - border : x1 + pip_w + border] = (235, 235, 235)
            canvas[y1 : y1 + pip_h, x1 : x1 + pip_w] = inset
    return canvas


def export_multicam_segment(
    session: MultiCamSession,
    director: MultiCamDirectorPlan,
    crops_list: list[np.ndarray],
    crop_ts_list: list[np.ndarray],
    start_sec: float,
    duration_sec: float,
    output_path: Path,
    out_w: int,
    out_h: int,
    config: TrackerConfig,
    encoder: str,
    montage_style: Optional[str] = None,
    debug_overlay: bool = False,
    highlights: Optional[HighlightAnalysis] = None,
    log_progress: bool = False,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> Path:
    """Stream synchronized frames from all cameras, compose montage, and encode with continuous audio."""
    style = montage_style or config.montage_style
    seg_start = max(0.0, float(start_sec))
    seg_end = min(session.duration, seg_start + max(0.1, float(duration_sec)))
    eff_dur = max(0.1, seg_end - seg_start)
    fps = session.target_fps
    total_frames = max(1, int(round(eff_dur * fps)))
    log_every = max(1, total_frames // 10)

    if config.fast_mode:
        max_decode_w = 1280
    elif out_h <= 720:
        max_decode_w = 1600
    elif out_h <= 1080:
        max_decode_w = 2240
    else:
        max_decode_w = 3840

    # Prepare master continuous audio track
    audio_segs = _plan_master_audio_segments(session, seg_start, seg_end)
    temp_audio_dir: Optional[Path] = None
    audio_src: Optional[Path] = None
    audio_start = 0.0
    audio_dur: Optional[float] = None

    if len(audio_segs) == 1 and audio_segs[0][0] is not None and abs(audio_segs[0][3] - 1.0) <= 1e-5:
        # Fast direct path: master audio covers entire segment at native speed
        audio_src = audio_segs[0][0]
        audio_start = audio_segs[0][1]
        audio_dur = eff_dur
    elif audio_segs:
        temp_audio_dir = Path(tempfile.mkdtemp(prefix="clavel_mc_audio_"))
        stitched = build_multicam_audio_track(
            audio_segs,
            temp_audio_dir / "master_audio.m4a",
        )
        if stitched is not None:
            audio_src = stitched
            audio_start = 0.0
            audio_dur = eff_dur

    slots = [
        _CameraStreamSlot(
            cam=cam,
            crops=crops_list[i],
            crop_timestamps=crop_ts_list[i],
            target_fps=fps,
            max_decode_w=max_decode_w,
            hwaccel=encoder.endswith("_nvenc"),
        )
        for i, cam in enumerate(session.cameras)
    ]
    labels = [c.label for c in session.cameras]

    try:
        with FFmpegVideoWriter(
            output_path=output_path,
            width=out_w,
            height=out_h,
            fps=fps,
            encoder=encoder,
            crf=config.crf,
            max_bitrate=config.max_bitrate,
            fast_preset=config.fast_mode,
            audio_source=audio_src,
            audio_start=audio_start,
            audio_duration=audio_dur,
            reencode_audio=True,
        ) as writer:
            last_composed: Optional[np.ndarray] = None
            for f_idx in range(total_frames):
                t_g = seg_start + f_idx / fps

                frames: list[Optional[np.ndarray]] = []
                local_ts: list[float] = []
                for slot in slots:
                    res = slot.next_frame_at(t_g, seg_end)
                    if res is None:
                        frames.append(None)
                        local_ts.append(0.0)
                    else:
                        frames.append(res[0])
                        local_ts.append(res[1])

                active_idx = director.camera_at(t_g)

                if debug_overlay:
                    out_frame = _compose_split_frame(
                        frames, slots, local_ts, out_w, out_h, labels, draw_labels=True
                    )
                    _draw_multicam_debug_hud(
                        out_frame, session, director, t_g, active_idx, highlights
                    )
                elif style == "split":
                    out_frame = _compose_split_frame(
                        frames, slots, local_ts, out_w, out_h, labels, draw_labels=False
                    )
                elif style == "pip":
                    out_frame = _compose_pip_frame(
                        active_idx, frames, slots, local_ts, out_w, out_h
                    )
                else:
                    # Default 'switch' auto-director mode
                    chosen = active_idx if frames[active_idx] is not None else next(
                        (i for i, fr in enumerate(frames) if fr is not None),
                        None,
                    )
                    if chosen is not None and frames[chosen] is not None:
                        out_frame = slots[chosen].crop_frame(frames[chosen], local_ts[chosen], out_w, out_h)
                    elif last_composed is not None:
                        out_frame = last_composed
                    else:
                        out_frame = np.zeros((out_h, out_w, 3), dtype=np.uint8)

                last_composed = out_frame
                writer.write(out_frame)

                if progress_cb is not None:
                    progress_cb(min(1.0, (f_idx + 1) / total_frames))
                if log_progress and ((f_idx + 1) % log_every == 0 or f_idx == 0):
                    pct = min(100.0, 100.0 * (f_idx + 1) / total_frames)
                    logger.info(
                        "Encoding %s: %5.1f%% (%d / ~%d frames)",
                        output_path.name,
                        pct,
                        f_idx + 1,
                        total_frames,
                    )
    finally:
        for slot in slots:
            slot.close()
        if temp_audio_dir is not None and temp_audio_dir.exists():
            shutil.rmtree(temp_audio_dir, ignore_errors=True)

    return output_path


def _draw_multicam_debug_hud(
    frame: np.ndarray,
    session: MultiCamSession,
    director: MultiCamDirectorPlan,
    t_global: float,
    active_idx: int,
    highlights: Optional[HighlightAnalysis],
) -> None:
    """Draw diagnostic multi-cam HUD on split debug clip (live camera selection, quality bars, sync)."""
    h, w = frame.shape[:2]
    b = int(np.clip(np.floor(t_global / max(director.bin_size, 0.05)), 0, len(director.bin_times) - 1))

    # Highlight active camera border on 2-cam split view
    if len(session.cameras) == 2:
        half_w = w // 2
        x0 = 0 if active_idx == 0 else half_w
        x1 = half_w - 2 if active_idx == 0 else w - 2
        cv2.rectangle(frame, (x0 + 2, 2), (x1, h - 2), (40, 230, 80), 4)

    # Compact top-center HUD pill
    hud_h = 34 + 20 * len(session.cameras)
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, h - hud_h - 10), (min(w - 10, 560), h - 10), (15, 15, 20), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0.0, frame)

    y = h - hud_h + 12
    hl_txt = f" | INT={highlights.score_at(t_global):.2f}" if highlights is not None else ""
    header = f"t={t_global:6.2f}s | ACTIVE: {session.cameras[active_idx].label}{hl_txt}"
    cv2.putText(frame, header, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 255, 120), 2, cv2.LINE_AA)
    y += 22

    for cam in session.cameras:
        q = float(director.quality_matrix[cam.index, b])
        mark = "*" if cam.index == active_idx else " "
        sync_tag = f"{cam.sync.method} {cam.sync.offset_sec:+.2f}s"
        line = f"{mark} {cam.label}: Q={q:.2f} ({sync_tag})"
        col = (90, 255, 120) if cam.index == active_idx else (210, 210, 215)
        cv2.putText(frame, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
        y += 20
