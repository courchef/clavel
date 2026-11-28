"""Per-second sparring intensity scoring, highlight extraction, and JSON/CSV export."""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .config import HighlightSegment, PairChangeEvent, TrackerConfig
from .tracker import TrackAnalysisResult
from .video_io import extract_audio_impact_scores

logger = logging.getLogger("clavel")


@dataclass
class HighlightAnalysis:
    """Complete sub-second intensity curves and detected highlight segments."""

    timestamps: np.ndarray  # bin start timestamps
    intensity: np.ndarray  # final smoothed intensity score [0..1]
    proximity: np.ndarray
    motion: np.ndarray
    audio: Optional[np.ndarray]
    rotation_mask: np.ndarray  # True where rotation dead-time suppressed scoring
    segments: list[HighlightSegment]
    pair_changes: list[PairChangeEvent]
    bin_size: float = 0.5
    warmup_end_sec: float = 0.0
    warmup_mask: Optional[np.ndarray] = None

    def score_at(self, timestamp: float) -> float:
        """Return live intensity score at any timestamp (for debug HUD)."""
        if len(self.timestamps) == 0:
            return 0.0
        idx = int(
            np.clip(
                np.floor((timestamp - float(self.timestamps[0])) / max(self.bin_size, 1e-3)),
                0,
                len(self.intensity) - 1,
            )
        )
        return float(self.intensity[idx])

    def is_highlight_at(self, timestamp: float) -> bool:
        return any(seg.start <= timestamp <= seg.end for seg in self.segments)

    def is_warmup_at(self, timestamp: float) -> bool:
        return timestamp < self.warmup_end_sec


def _point_to_upper_box_dist(px: float, py: float, bbox: np.ndarray) -> float:
    """Euclidean distance from point (px, py) to opponent's upper-body box (head + torso)."""
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    upper_y2 = y1 + 0.68 * max(y2 - y1, 1.0)
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - upper_y2)
    return float(np.hypot(dx, dy))


def compute_highlights(
    analysis: TrackAnalysisResult,
    config: TrackerConfig,
) -> HighlightAnalysis:
    """Compute sub-second active-pair intensity scores, skip initial warmup/shadowboxing, and extract highlights."""
    start_sec = float(analysis.start_sec)
    total_dur = max(1.0, float(analysis.end_sec - start_sec))
    bin_size = max(0.25, float(config.highlight_bin_sec))
    n_bins = max(1, int(np.ceil(total_dur / bin_size)))
    bin_times = start_sec + np.arange(n_bins, dtype=np.float32) * bin_size

    prox_bins: list[list[float]] = [[] for _ in range(n_bins)]
    arm_bins: list[list[float]] = [[] for _ in range(n_bins)]
    body_bins: list[list[float]] = [[] for _ in range(n_bins)]
    depth_bins: list[list[float]] = [[] for _ in range(n_bins)]
    face_bins: list[list[float]] = [[] for _ in range(n_bins)]
    reach_bins: list[list[float]] = [[] for _ in range(n_bins)]
    guard_bins: list[list[float]] = [[] for _ in range(n_bins)]
    group_sb_bins: list[list[float]] = [[] for _ in range(n_bins)]
    pair_bins: list[list[tuple[int, int]]] = [[] for _ in range(n_bins)]

    for step in analysis.steps:
        b = int(np.clip(np.floor((step.timestamp - start_sec) / bin_size), 0, n_bins - 1))
        pair = step.active_pair
        if pair is None:
            continue
        oa = step.observations.get(pair[0])
        ob = step.observations.get(pair[1])
        pair_bins[b].append(pair)

        if oa is not None and ob is not None:
            dx = ob.torso[0] - oa.torso[0]
            dy = ob.torso[1] - oa.torso[1]
            dist = float(np.hypot(dx, dy))
            h_avg = max(0.5 * (oa.height + ob.height), 1.0)
            d_norm = dist / h_avg
            # Exchange closeness score: peaks during close/mid-range exchanges (< 1.1 body heights)
            prox = float(np.exp(-((max(0.0, d_norm - 0.75)) / 1.35) ** 2))
            prox_bins[b].append(prox)

            arm_val = 0.65 * max(oa.arm_activity, ob.arm_activity) + 0.35 * 0.5 * (
                oa.arm_activity + ob.arm_activity
            )
            body_val = 0.5 * (oa.body_speed + ob.body_speed)
            arm_bins[b].append(arm_val)
            body_bins[b].append(body_val)

            # 1. Same-depth-plane check: separates real sparring from foreground/background shadowboxing
            h_ratio = min(oa.height, ob.height) / max(oa.height, ob.height, 1.0)
            foot_diff = abs(float(oa.bbox[3] - ob.bbox[3])) / h_avg
            depth_match = float(
                np.clip((h_ratio - 0.50) / 0.28, 0.0, 1.0)
                * np.exp(-((max(0.0, foot_diff - 0.22)) / 0.35) ** 2)
            )
            depth_bins[b].append(depth_match)

            # 2. Mutual face-to-face alignment
            if dist > 1e-3:
                ux, uy = dx / dist, dy / dist
                has_a = oa.facing is not None
                has_b = ob.facing is not None
                align_a = 0.5 * (oa.facing[0] * ux + oa.facing[1] * uy + 1.0) if has_a else 0.5
                align_b = 0.5 * (ob.facing[0] * (-ux) + ob.facing[1] * (-uy) + 1.0) if has_b else 0.5
                if has_a and has_b:
                    m_face = 0.45 * min(align_a, align_b) + 0.55 * (0.5 * (align_a + align_b))
                else:
                    m_face = 0.5 * (align_a + align_b)
            else:
                m_face = 0.85  # Clinch overlap
            face_bins[b].append(float(m_face))

            # 3. Wrist-to-opponent upper-body strike proximity (punch reach into opponent's space)
            wrists_a = getattr(oa, "wrists", (None, None))
            wrists_b = getattr(ob, "wrists", (None, None))
            reach_dists: list[float] = []
            for wpt in wrists_a:
                if wpt is not None:
                    reach_dists.append(_point_to_upper_box_dist(wpt[0], wpt[1], ob.bbox) / h_avg)
            for wpt in wrists_b:
                if wpt is not None:
                    reach_dists.append(_point_to_upper_box_dist(wpt[0], wpt[1], oa.bbox) / h_avg)
            if reach_dists:
                min_reach = min(reach_dists)
                reach = float(np.exp(-((max(0.0, min_reach - 0.18)) / 0.52) ** 2))
            else:
                reach = prox
            reach_bins[b].append(reach)

            # 4. Guard posture ratio
            g_a = float(getattr(oa, "guard_ratio", 0.5))
            g_b = float(getattr(ob, "guard_ratio", 0.5))
            guard_bins[b].append(0.5 * (g_a + g_b))

            # 5. Group shadowboxing detector: 3+ people moving arms intensely with low opponent contact
            other_arms = [
                o.arm_activity
                for tid, o in step.observations.items()
                if o.in_roi and tid not in pair
            ]
            max_other_arm = max(other_arms) if other_arms else 0.0
            pair_min_arm = min(oa.arm_activity, ob.arm_activity)
            is_group_sb = (
                max_other_arm >= 0.85
                and max_other_arm >= 0.70 * max(pair_min_arm, 0.5)
                and reach < 0.55
            )
            group_sb_bins[b].append(1.0 if is_group_sb else 0.0)
        elif oa is not None or ob is not None:
            vis = oa if oa is not None else ob
            assert vis is not None
            # Single visible boxer during clinch -> moderate closeness + observed arm motion
            prox_bins[b].append(0.75)
            arm_bins[b].append(vis.arm_activity)
            body_bins[b].append(vis.body_speed)
            depth_bins[b].append(0.80)
            face_bins[b].append(0.65)
            reach_bins[b].append(0.70)
            guard_bins[b].append(float(getattr(vis, "guard_ratio", 0.5)))
            group_sb_bins[b].append(0.0)

    prox_arr = np.zeros(n_bins, dtype=np.float32)
    motion_arr = np.zeros(n_bins, dtype=np.float32)
    depth_arr = np.zeros(n_bins, dtype=np.float32)
    face_arr = np.zeros(n_bins, dtype=np.float32)
    reach_arr = np.zeros(n_bins, dtype=np.float32)
    guard_arr = np.zeros(n_bins, dtype=np.float32)
    group_sb_arr = np.zeros(n_bins, dtype=np.float32)

    for b in range(n_bins):
        if prox_bins[b]:
            prox_arr[b] = float(np.percentile(prox_bins[b], 75))
            depth_arr[b] = float(np.percentile(depth_bins[b], 75))
            face_arr[b] = float(np.percentile(face_bins[b], 75))
            reach_arr[b] = float(np.percentile(reach_bins[b], 85))
            guard_arr[b] = float(np.percentile(guard_bins[b], 75))
            group_sb_arr[b] = float(np.mean(group_sb_bins[b]))
        if arm_bins[b]:
            arm_peak = float(np.percentile(arm_bins[b], 85))
            body_peak = float(np.percentile(body_bins[b], 85))
            arm_norm = float(1.0 - np.exp(-arm_peak / 1.30))
            body_norm = float(1.0 - np.exp(-body_peak / 0.85))
            motion_arr[b] = 0.75 * arm_norm + 0.25 * body_norm

    # Optional FFmpeg + scipy audio impact peaks (at matching sub-second bin resolution)
    audio_arr: Optional[np.ndarray] = None
    if config.use_audio_peaks and analysis.metadata.has_audio:
        logger.info("Extracting audio impact peaks (glove hits) via FFmpeg/SciPy...")
        slice_arr = extract_audio_impact_scores(
            analysis.metadata.path,
            duration=total_dur,
            start_sec=start_sec,
            bin_size=bin_size,
        )
        if slice_arr is not None:
            if len(slice_arr) < n_bins:
                slice_arr = np.pad(slice_arr, (0, n_bins - len(slice_arr)), mode="constant")
            else:
                slice_arr = slice_arr[:n_bins]
            audio_arr = slice_arr.astype(np.float32)
        else:
            logger.warning("Audio extraction failed; computing intensity from video only.")

    # Combine visual + audio cleanly:
    # Proximity modulates boxing motion so standing close while resting stays low (~0.20-0.25),
    # active probing/buildup sits in the sustain band (~0.40-0.52), and flurries peak >= 0.55.
    visual_intensity = motion_arr * (0.25 + 0.75 * prox_arr) + 0.12 * prox_arr * np.clip(
        motion_arr / 0.40, 0.0, 1.0
    )
    if audio_arr is not None:
        # Audio boosts only when real upper-body/boxing motion is happening (ignores cheers/bells at rest)
        audio_motion_gate = np.clip((motion_arr - 0.25) / 0.35, 0.0, 1.0)
        raw_intensity = np.clip(
            0.85 * visual_intensity + 0.20 * audio_arr * audio_motion_gate,
            0.0,
            1.0,
        )
    else:
        raw_intensity = np.clip(0.92 * visual_intensity, 0.0, 1.0)

    # Anti-shadowboxing & engagement gate:
    # Suppresses solo/group shadowboxing (spaced apart, mismatched depth, no reach into opponent,
    # not facing each other) while leaving real close-range sparring unattenuated.
    engagement_gate = 0.35 + 0.65 * np.clip(prox_arr / 0.45, 0.0, 1.0)
    if config.skip_warmup:
        contact_factor = 0.20 + 0.80 * np.clip(reach_arr / 0.50, 0.0, 1.0)
        depth_factor = 0.25 + 0.75 * np.clip(depth_arr / 0.60, 0.0, 1.0)
        face_factor = 0.55 + 0.45 * np.clip((face_arr - 0.25) / 0.35, 0.0, 1.0)
        group_factor = 1.0 - 0.65 * np.clip(group_sb_arr, 0.0, 1.0)
        sparring_gate = contact_factor * depth_factor * face_factor * group_factor
    else:
        sparring_gate = np.ones(n_bins, dtype=np.float32)

    raw_intensity = (raw_intensity * engagement_gate * sparring_gate).astype(np.float32)

    # Smooth BEFORE applying dead-time masks so zeroed transition bins never bleed into active combat
    sigma_bins = 0.65 / bin_size  # ~0.65s Gaussian kernel
    if n_bins >= 3:
        smooth_intensity = gaussian_filter1d(raw_intensity.astype(np.float64), sigma=sigma_bins)
        smooth_intensity = np.clip(smooth_intensity, 0.0, 1.0).astype(np.float32)
    else:
        smooth_intensity = np.clip(raw_intensity, 0.0, 1.0).astype(np.float32)

    # Automatic initial warmup / shadowboxing phase skip:
    # Only runs when analyzing from near the start of the video (start_sec <= 60s),
    # since --start excerpts deep in a session are already past the initial warmup.
    # (The per-bin anti-shadowboxing `sparring_gate` above still protects all excerpts.)
    warmup_mask = np.zeros(n_bins, dtype=bool)
    warmup_end_sec = start_sec
    if config.skip_warmup and n_bins > 0 and start_sec <= 60.0:
        true_sparring = (
            (depth_arr >= 0.55)
            & (prox_arr >= 0.65)
            & (reach_arr >= 0.45)
            & (face_arr >= 0.45)
            & (motion_arr >= 0.35)
            & (group_sb_arr < 0.40)
            & (guard_arr >= 0.35)
        )
        strong_combat = true_sparring & (smooth_intensity >= config.highlight_threshold)

        win_sec = min(30.0, total_dur)
        win_bins = max(1, int(round(win_sec / bin_size)))
        min_spar_bins = max(2, int(round(min(5.0, win_sec * 0.20) / bin_size)))
        min_peak_bins = max(1, int(round(min(2.0, win_sec * 0.07) / bin_size)))

        spar_csum = np.concatenate(([0], np.cumsum(true_sparring.astype(np.int32))))
        peak_csum = np.concatenate(([0], np.cumsum(strong_combat.astype(np.int32))))

        confirmed_bin: Optional[int] = None
        max_w = max(1, n_bins - win_bins + 1)
        for w in range(max_w):
            hi = min(n_bins, w + win_bins)
            if (spar_csum[hi] - spar_csum[w]) >= min_spar_bins and (
                peak_csum[hi] - peak_csum[w]
            ) >= min_peak_bins:
                # Anchor at the first true sparring bin in this confirmed window
                rel = np.flatnonzero(true_sparring[w:hi])
                confirmed_bin = w + int(rel[0]) if len(rel) > 0 else w
                break

        if confirmed_bin is None:
            # No sustained 2-person sparring detected anywhere in this clip (pure warmup/shadowboxing)
            warmup_end_sec = start_sec + total_dur
            warmup_mask[:] = True
            logger.info(
                "No sustained sparring detected (warmup/shadowboxing only over %.1fs -> %.1fs).",
                start_sec,
                warmup_end_sec,
            )
        else:
            candidate_start = max(start_sec, start_sec + confirmed_bin * bin_size - 3.0)
            if candidate_start > start_sec + 12.0:
                warmup_end_sec = candidate_start
                cut_bin = int(np.clip(np.floor((warmup_end_sec - start_sec) / bin_size), 0, n_bins))
                warmup_mask[:cut_bin] = True
                logger.info(
                    "Initial warmup/shadowboxing detected: %.1fs -> %.1fs (automatically skipped).",
                    start_sec,
                    warmup_end_sec,
                )
            else:
                warmup_end_sec = start_sec

    # Mask genuine rotation dead-times without ever erasing active close-range sparring
    rotation_mask = np.zeros(n_bins, dtype=bool)
    for evt in analysis.pair_changes:
        if not evt.is_rotation:
            continue
        lo = max(0, int(np.floor(((evt.timestamp - config.rotation_deadzone) - start_sec) / bin_size)))
        hi = min(n_bins, int(np.ceil(((evt.timestamp + config.rotation_deadzone) - start_sec) / bin_size)))
        for b in range(lo, hi):
            # Only suppress dead-time / low-to-moderate transition bins, never active exchanges
            is_active_exchange = (prox_arr[b] >= 0.70 and motion_arr[b] >= 0.50) or (
                raw_intensity[b] >= config.highlight_threshold
            )
            if not is_active_exchange:
                rotation_mask[b] = True

    # Also mask bins where no active pair was present at all
    for b in range(n_bins):
        if not pair_bins[b]:
            rotation_mask[b] = True

    smooth_intensity[rotation_mask | warmup_mask] = 0.0

    # Dual-threshold hysteresis (Seed & Grow):
    #   1. Trigger threshold (`--threshold`): peak core must exceed this to qualify as a highlight.
    #   2. Sustain threshold (`--sustain-threshold`, default 70% of threshold): expand backward
    #      into the opening buildup and forward through the follow-through so clips aren't cut short.
    trigger_thr = float(config.highlight_threshold)
    sustain_thr = (
        float(config.highlight_sustain_threshold)
        if config.highlight_sustain_threshold is not None
        else float(np.clip(trigger_thr * 0.70, 0.15, trigger_thr))
    )
    min_core_bins = max(1, int(round(config.highlight_min_duration / bin_size)))

    above_trigger = smooth_intensity >= trigger_thr
    raw_intervals: list[tuple[float, float]] = []
    idx = 0
    while idx < n_bins:
        if not above_trigger[idx]:
            idx += 1
            continue
        seed_start = idx
        while idx < n_bins and above_trigger[idx]:
            idx += 1
        seed_end = idx  # exclusive

        if (seed_end - seed_start) < min_core_bins:
            continue

        # Expand backward through active buildup (tolerates a single 0.5s micro-dip during slips/feints)
        exp_start = seed_start
        dips = 0
        while exp_start > 0:
            prev_val = float(smooth_intensity[exp_start - 1])
            if prev_val >= sustain_thr:
                exp_start -= 1
                dips = 0
            elif dips == 0 and prev_val >= sustain_thr * 0.85 and (exp_start - 2 >= 0 and float(smooth_intensity[exp_start - 2]) >= sustain_thr):
                exp_start -= 1
                dips += 1
            else:
                break

        # Expand forward through continuation / counter-exchange
        exp_end = seed_end
        dips = 0
        while exp_end < n_bins:
            next_val = float(smooth_intensity[exp_end])
            if next_val >= sustain_thr:
                exp_end += 1
                dips = 0
            elif dips == 0 and next_val >= sustain_thr * 0.85 and (exp_end + 1 < n_bins and float(smooth_intensity[exp_end + 1]) >= sustain_thr):
                exp_end += 1
                dips += 1
            else:
                break

        seg_start = max(start_sec, start_sec + exp_start * bin_size - config.highlight_buffer)
        seg_end = min(
            start_sec + total_dur,
            start_sec + exp_end * bin_size + config.highlight_buffer,
        )
        raw_intervals.append((seg_start, seg_end))

    # Merge overlapping or closely adjacent buffered highlight segments
    merged: list[tuple[float, float]] = []
    for s, e in raw_intervals:
        if not merged:
            merged.append((s, e))
        else:
            prev_s, prev_e = merged[-1]
            if s <= prev_e + config.highlight_merge_gap:
                merged[-1] = (prev_s, max(prev_e, e))
            else:
                merged.append((s, e))

    # Build rich HighlightSegment objects
    segments: list[HighlightSegment] = []
    for seg_idx, (s, e) in enumerate(merged, start=1):
        b0 = max(0, int(np.floor((s - start_sec) / bin_size)))
        b1 = min(n_bins, int(np.ceil((e - start_sec) / bin_size)))
        window_scores = smooth_intensity[b0:b1]
        if len(window_scores) == 0:
            continue
        local_peak = int(np.argmax(window_scores))
        peak_score = float(window_scores[local_peak])
        peak_time = start_sec + float(b0 + local_peak) * bin_size
        mean_score = float(np.mean(window_scores))

        # Most frequent active pair during this highlight
        pair_counts: dict[tuple[int, int], int] = {}
        for b in range(b0, b1):
            for p in pair_bins[b]:
                pair_counts[p] = pair_counts.get(p, 0) + 1
        dominant_pair = (
            max(pair_counts.items(), key=lambda kv: kv[1])[0] if pair_counts else None
        )

        segments.append(
            HighlightSegment(
                index=seg_idx,
                start=s,
                end=e,
                peak_time=peak_time,
                peak_score=peak_score,
                mean_score=mean_score,
                active_pair=dominant_pair,
            )
        )

    total_hl_dur = sum(seg.duration for seg in segments)
    logger.info(
        "Highlights detected: %d segments (total %.1fs of %.1fs, trigger=%.2f, sustain=%.2f).",
        len(segments),
        total_hl_dur,
        total_dur,
        trigger_thr,
        sustain_thr,
    )

    return HighlightAnalysis(
        timestamps=bin_times,
        intensity=smooth_intensity,
        proximity=prox_arr,
        motion=motion_arr,
        audio=audio_arr,
        rotation_mask=rotation_mask,
        segments=segments,
        pair_changes=analysis.pair_changes,
        bin_size=bin_size,
        warmup_end_sec=warmup_end_sec,
        warmup_mask=warmup_mask,
    )


def export_analysis_reports(
    video_name: str,
    metadata_duration: float,
    highlights: HighlightAnalysis,
    out_dir: Path,
    config: TrackerConfig,
) -> tuple[Path, Path]:
    """Export JSON report (highlights + pair changes + timeline) and CSV timestamp summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "timestamps.json"
    csv_path = out_dir / "timestamps.csv"

    sustain_eff = (
        config.highlight_sustain_threshold
        if config.highlight_sustain_threshold is not None
        else round(config.highlight_threshold * 0.70, 4)
    )
    payload = {
        "video": video_name,
        "duration_sec": round(float(metadata_duration), 3),
        "settings": {
            "model": config.model_name,
            "threshold": config.highlight_threshold,
            "sustain_threshold": sustain_eff,
            "buffer_sec": config.highlight_buffer,
            "merge_gap_sec": config.highlight_merge_gap,
            "bin_size_sec": highlights.bin_size,
            "skip_warmup": config.skip_warmup,
            "pair_window_sec": config.pair_window,
            "switch_duration_sec": config.switch_duration,
            "audio_peaks_enabled": highlights.audio is not None,
        },
        "summary": {
            "warmup_end_sec": round(float(highlights.warmup_end_sec), 3),
            "highlight_count": len(highlights.segments),
            "highlights_total_duration_sec": round(sum(s.duration for s in highlights.segments), 3),
            "pair_change_count": len(highlights.pair_changes),
            "rotation_count": sum(1 for e in highlights.pair_changes if e.is_rotation),
            "applied_rotation_cw": int(getattr(config, "_applied_rotation_cw", 0)),
        },
        "highlights": [seg.to_dict() for seg in highlights.segments],
        "pair_changes": [evt.to_dict() for evt in highlights.pair_changes],
    }

    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Unified CSV containing both highlights and pair_change events chronologically
    rows: list[dict] = []
    for seg in highlights.segments:
        rows.append(
            {
                "event_type": "highlight",
                "start_sec": f"{seg.start:.3f}",
                "end_sec": f"{seg.end:.3f}",
                "duration_sec": f"{seg.duration:.3f}",
                "score": f"{seg.peak_score:.4f}",
                "active_pair": f"{seg.active_pair[0]}-{seg.active_pair[1]}" if seg.active_pair else "",
                "details": f"clip_{seg.index:03d} (mean={seg.mean_score:.3f}, peak_t={seg.peak_time:.1f}s)",
            }
        )
    for evt in highlights.pair_changes:
        prev_str = f"{evt.previous_pair[0]}-{evt.previous_pair[1]}" if evt.previous_pair else "none"
        new_str = f"{evt.new_pair[0]}-{evt.new_pair[1]}"
        rows.append(
            {
                "event_type": "rotation" if evt.is_rotation else "pair_change",
                "start_sec": f"{evt.timestamp:.3f}",
                "end_sec": f"{evt.timestamp:.3f}",
                "duration_sec": "0.000",
                "score": f"{evt.new_score:.4f}",
                "active_pair": new_str,
                "details": f"{prev_str} -> {new_str} ({evt.reason})",
            }
        )

    rows.sort(key=lambda r: float(r["start_sec"]))

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "event_type",
                "start_sec",
                "end_sec",
                "duration_sec",
                "score",
                "active_pair",
                "details",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    return json_path, csv_path
