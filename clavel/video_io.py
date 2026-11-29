"""FFmpeg and ffprobe video/audio I/O utilities with VFR-safe CFR synchronization."""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from .config import VideoMetadata

logger = logging.getLogger("clavel")


def check_ffmpeg_available() -> tuple[str, str]:
    """Verify ffmpeg and ffprobe are installed and return their paths."""
    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    if not ffmpeg_path:
        raise RuntimeError("ffmpeg not found in PATH. Please install ffmpeg.")
    if not ffprobe_path:
        raise RuntimeError("ffprobe not found in PATH. Please install ffmpeg.")
    return ffmpeg_path, ffprobe_path


def _parse_fps(rate_str: Optional[str]) -> float:
    if not rate_str or rate_str in {"0/0", "N/A"}:
        return 0.0
    try:
        val = float(Fraction(rate_str))
        return val if 1.0 <= val <= 240.0 else 0.0
    except (ValueError, ZeroDivisionError):
        return 0.0


def _snap_cfr_fps(fps: float) -> float:
    """Snap near-standard frame rates to clean CFR values for reliable A/V sync."""
    if fps <= 0.0:
        return 30.0
    standard = [
        (24000.0 / 1001.0, 0.03),
        (24.0, 0.04),
        (25.0, 0.04),
        (30000.0 / 1001.0, 0.03),
        (30.0, 0.05),
        (50.0, 0.08),
        (60000.0 / 1001.0, 0.06),
        (60.0, 0.10),
    ]
    for target, tol in standard:
        if abs(fps - target) <= tol:
            return target
    return round(fps, 3)


_MIN_VALID_UNIX_TS = 946684800.0  # 2000-01-01T00:00:00Z (rejects 1904/1970 unset clocks)


def _parse_iso_timestamp(raw: Optional[str]) -> Optional[tuple[float, bool]]:
    """Parse container ISO-8601 timestamp into (unix_utc_seconds, has_explicit_tz_offset).

    Handles Apple QuickTime offsets like '+0200' / '-0500', standard 'Z' UTC strings,
    fractional seconds, and space-separated timestamps. Returns None on unset/invalid dates.
    """
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None

    # Normalize space separator -> 'T'
    if len(s) >= 19 and s[10] == " ":
        s = s[:10] + "T" + s[11:]

    # Distinguish explicit numeric TZ offset (e.g. -0500 / +02:00) from bare 'Z'
    # (GoPro and some cameras write local wall-clock time labeled with 'Z').
    has_explicit_offset = False
    if s.endswith(("Z", "z")):
        s_norm = s[:-1] + "+00:00"
    else:
        m_tz = re.search(r"([+-])(\d{2}):?(\d{2})$", s)
        if m_tz:
            has_explicit_offset = True
            s_norm = s[: m_tz.start()] + f"{m_tz.group(1)}{m_tz.group(2)}:{m_tz.group(3)}"
        else:
            s_norm = s

    # Truncate >6 fractional second digits (nanoseconds) so fromisoformat succeeds on Python 3.10+
    s_norm = re.sub(r"(\.\d{6})\d+", r"\1", s_norm)

    try:
        dt = datetime.fromisoformat(s_norm)
    except ValueError:
        return None

    if dt.tzinfo is None:
        # Treat naive container tags as UTC (consistent with MP4 mvhd); cross-device matcher
        # handles local-time-as-UTC offsets via audio verification.
        dt = dt.replace(tzinfo=timezone.utc)

    ts = dt.timestamp()
    if ts < _MIN_VALID_UNIX_TS:
        return None
    return ts, has_explicit_offset


def _parse_filename_timestamp(video_path: Path) -> Optional[tuple[float, bool]]:
    """Extract fallback timestamp from common phone/camera naming conventions."""
    stem = video_path.stem
    # Google Pixel: PXL_YYYYMMDD_HHMMSS[mmm] (always UTC)
    m_pxl = re.search(r"(?:^|_)PXL_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})(\d{3})?", stem, re.IGNORECASE)
    if m_pxl:
        try:
            ms = int(m_pxl.group(7) or 0)
            dt = datetime(
                int(m_pxl.group(1)),
                int(m_pxl.group(2)),
                int(m_pxl.group(3)),
                int(m_pxl.group(4)),
                int(m_pxl.group(5)),
                int(m_pxl.group(6)),
                ms * 1000,
                tzinfo=timezone.utc,
            )
            ts = dt.timestamp()
            if ts >= _MIN_VALID_UNIX_TS:
                return ts, True
        except ValueError:
            pass

    # Generic Android / DJI / camera: VID_YYYYMMDD_HHMMSS or YYYYMMDD_HHMMSS (local time)
    m_gen = re.search(r"(?:^|[_-])(\d{4})(\d{2})(\d{2})[_-](\d{2})(\d{2})(\d{2})(?:$|[_.-])", stem)
    if m_gen:
        try:
            local_tz = datetime.now().astimezone().tzinfo or timezone.utc
            dt = datetime(
                int(m_gen.group(1)),
                int(m_gen.group(2)),
                int(m_gen.group(3)),
                int(m_gen.group(4)),
                int(m_gen.group(5)),
                int(m_gen.group(6)),
                tzinfo=local_tz,
            )
            ts = dt.timestamp()
            if ts >= _MIN_VALID_UNIX_TS:
                return ts, False
        except ValueError:
            pass

    return None


def _infer_device_hint(
    video_path: Path,
    fmt_tags: dict,
    streams: list[dict],
) -> str:
    """Best-effort camera/phone family hint ('apple', 'android', 'gopro', or '')."""
    lower_fmt = {str(k).lower(): str(v).lower() for k, v in (fmt_tags or {}).items()}
    handlers = " ".join(
        str((s.get("tags") or {}).get("handler_name", "")).lower() for s in streams
    )
    all_text = " ".join(list(lower_fmt.keys()) + list(lower_fmt.values()) + [handlers])
    stem_u = video_path.stem.upper()

    if "gopro" in all_text or re.match(r"^(GX|GH|GP|GOPR)\d{4,}", stem_u):
        return "gopro"
    if (
        "com.apple.quicktime" in all_text
        or "apple" in lower_fmt.get("com.apple.quicktime.make", "")
        or "core media" in handlers
        or (video_path.suffix.lower() == ".mov" and re.match(r"^IMG_\d{4}", stem_u))
    ):
        return "apple"
    if (
        "com.android" in all_text
        or "android" in all_text
        or "google" in all_text
        or "samsung" in all_text
        or stem_u.startswith(("PXL_", "VID_"))
        or "videohandle" in handlers
    ):
        return "android"
    return ""


def probe_video(video_path: Path) -> VideoMetadata:
    """Extract technical video, audio, and creation-time metadata using ffprobe."""
    check_ffmpeg_available()
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        (
            "format=duration:format_tags:"
            "stream=index,codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,"
            "nb_frames,sample_rate,channels,duration:stream_side_data=rotation:stream_tags"
        ),
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed on '{video_path.name}': {proc.stderr.strip()}"
        )

    info = json.loads(proc.stdout)
    streams = info.get("streams", [])
    fmt = info.get("format", {})
    fmt_tags = fmt.get("tags") or {}

    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if vstream is None:
        raise RuntimeError(f"No video stream found in '{video_path.name}'.")

    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    width = int(vstream["width"])
    height = int(vstream["height"])

    # Handle displaymatrix rotation metadata (FFmpeg autorotates on decode)
    rotation = 0
    tags = vstream.get("tags") or {}
    if "rotate" in tags:
        try:
            rotation = int(float(tags["rotate"]))
        except ValueError:
            rotation = 0
    for sd in vstream.get("side_data_list") or []:
        if "rotation" in sd:
            try:
                rotation = int(float(sd["rotation"]))
            except ValueError:
                pass
    if abs(rotation) % 180 == 90:
        width, height = height, width

    avg_fps = _parse_fps(vstream.get("avg_frame_rate"))
    r_fps = _parse_fps(vstream.get("r_frame_rate"))
    raw_fps = avg_fps if avg_fps > 0.0 else (r_fps if r_fps > 0.0 else 30.0)
    fps = _snap_cfr_fps(raw_fps)

    duration = 0.0
    for cand in (fmt.get("duration"), vstream.get("duration")):
        if cand and cand != "N/A":
            try:
                duration = float(cand)
                if duration > 0.0:
                    break
            except ValueError:
                pass

    nb_frames_raw = vstream.get("nb_frames")
    if nb_frames_raw and str(nb_frames_raw).isdigit():
        nb_frames = int(nb_frames_raw)
    else:
        nb_frames = max(1, int(round(duration * fps)))

    if duration <= 0.0 and nb_frames > 0:
        duration = nb_frames / fps

    has_audio = astream is not None
    audio_sr = int(astream.get("sample_rate", 48000)) if has_audio else 48000
    audio_ch = int(astream.get("channels", 2)) if has_audio else 2

    # Parse creation timestamp (prefer timezone-aware Apple QuickTime tag -> container creation_time
    # -> video stream creation_time -> filename timestamp -> filesystem mtime).
    fmt_tags_lower = {str(k).lower(): v for k, v in fmt_tags.items()}
    vtags_lower = {str(k).lower(): v for k, v in tags.items()}
    creation_time: Optional[float] = None
    creation_source = ""
    creation_tz_aware = False

    tag_candidates = [
        ("apple_quicktime", fmt_tags_lower.get("com.apple.quicktime.creationdate")),
        ("format_tag", fmt_tags_lower.get("creation_time")),
        ("stream_tag", vtags_lower.get("creation_time")),
    ]
    for src_name, raw_val in tag_candidates:
        parsed = _parse_iso_timestamp(raw_val)
        if parsed is not None:
            creation_time, creation_tz_aware = parsed
            creation_source = src_name
            break

    if creation_time is None:
        parsed_fn = _parse_filename_timestamp(video_path)
        if parsed_fn is not None:
            creation_time, creation_tz_aware = parsed_fn
            creation_source = "filename"

    if creation_time is None:
        try:
            mtime = float(video_path.stat().st_mtime)
            if mtime >= _MIN_VALID_UNIX_TS:
                creation_time = mtime
                creation_source = "mtime"
                creation_tz_aware = True
        except OSError:
            pass

    device_hint = _infer_device_hint(video_path, fmt_tags, streams)

    return VideoMetadata(
        path=video_path.resolve(),
        width=width,
        height=height,
        fps=fps,
        duration=duration,
        nb_frames=nb_frames,
        has_audio=has_audio,
        audio_sample_rate=audio_sr,
        audio_channels=audio_ch,
        codec_name=str(vstream.get("codec_name", "")),
        rotation=rotation,
        creation_time=creation_time,
        creation_time_source=creation_source,
        creation_time_tz_aware=creation_tz_aware,
        device_hint=device_hint,
    )


def compute_even_dimensions(width: int, height: int, max_width: Optional[int] = None) -> tuple[int, int]:
    """Compute even (width, height) scaled down to max_width while preserving aspect ratio."""
    w, h = int(width), int(height)
    if max_width and w > max_width:
        scale = max_width / float(w)
        w = max_width
        h = int(round(h * scale))
    w = max(2, w - (w % 2))
    h = max(2, h - (h % 2))
    return w, h


def compute_output_dimensions(
    aspect_ratio: float,
    target_height: int,
    src_width: int,
    src_height: int,
) -> tuple[int, int]:
    """Compute clean even (out_w, out_h) for the desired aspect ratio and target height."""
    # Cap height cleanly to avoid extreme upscaling unless portrait on landscape
    max_h = max(src_height, target_height) if aspect_ratio < 1.0 else min(src_height, target_height)
    out_h = min(target_height, max_h)
    out_w = int(round(out_h * aspect_ratio))
    out_w = max(16, out_w - (out_w % 2))
    out_h = max(16, out_h - (out_h % 2))
    return out_w, out_h


def detect_video_encoder(requested: str, has_cuda: bool) -> str:
    """Resolve the best working FFmpeg H.264 encoder ('h264_nvenc' or 'libx264')."""
    if requested != "auto":
        return requested
    if has_cuda:
        test_cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:s=256x256:d=0.05",
            "-frames:v",
            "1",
            "-c:v",
            "h264_nvenc",
            "-f",
            "null",
            "-",
        ]
        res = subprocess.run(test_cmd, capture_output=True, check=False)
        if res.returncode == 0:
            logger.info("FFmpeg hardware encoder detected: h264_nvenc (NVENC)")
            return "h264_nvenc"
    return "libx264"


CUVID_DECODERS = {
    "hevc": "hevc_cuvid",
    "h264": "h264_cuvid",
    "vp9": "vp9_cuvid",
    "av1": "av1_cuvid",
}

CV2_ROTATE_CW = {
    0: None,
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def rotate_frame_cw(frame: np.ndarray, cw_degrees: int) -> np.ndarray:
    """Rotate a BGR frame clockwise by 0, 90, 180, or 270 degrees."""
    code = CV2_ROTATE_CW.get(int(cw_degrees) % 360)
    return frame if code is None else cv2.rotate(frame, code)


class FFmpegFrameReader:
    """Streaming VFR-safe CFR video decoder backed by FFmpeg rawvideo pipe.

    Uses NVIDIA NVDEC CUVID hardware decoding + built-in hardware resizer when
    available (8-10x faster on 4K 10-bit HEVC), respects MP4 displaymatrix
    autorotation, and applies any extra visual CW rotation transparently.
    Falls back automatically to software decoding on frame 0 if CUVID fails.
    """

    def __init__(
        self,
        video_path: Path,
        out_width: int,
        out_height: int,
        target_fps: float,
        start_sec: float = 0.0,
        duration_sec: Optional[float] = None,
        hwaccel: bool = False,
        codec_name: str = "",
        rotation: int = 0,
        extra_rotation_cw: int = 0,
    ) -> None:
        self.video_path = video_path
        self.out_width = int(out_width)
        self.out_height = int(out_height)
        self.target_fps = float(target_fps)
        self.start_sec = max(0.0, float(start_sec))
        self.duration_sec = duration_sec
        self.hwaccel = hwaccel
        self.codec_name = (codec_name or "").strip().lower()
        self.rotation = int(rotation) % 360
        self.extra_rotation_cw = int(extra_rotation_cw) % 360
        # Dimensions emitted by FFmpeg BEFORE optional cv2.rotate(extra_rotation_cw)
        if self.extra_rotation_cw in (90, 270):
            self._pre_w = self.out_height
            self._pre_h = self.out_width
        else:
            self._pre_w = self.out_width
            self._pre_h = self.out_height
        self._proc: Optional[subprocess.Popen] = None
        self._stderr_file = None

    def _build_cmd(self, use_hwaccel: bool) -> list[str]:
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]
        cuvid_dec = CUVID_DECODERS.get(self.codec_name) if use_hwaccel else None

        if cuvid_dec:
            # FFmpeg autorotates AFTER cuvid -resize, so pass coded dimensions when metadata rotation is 90/270
            if self.rotation % 180 == 90:
                cuvid_w, cuvid_h = self._pre_h, self._pre_w
            else:
                cuvid_w, cuvid_h = self._pre_w, self._pre_h
            cmd += [
                "-hwaccel",
                "cuda",
                "-c:v",
                cuvid_dec,
                "-resize",
                f"{cuvid_w}x{cuvid_h}",
            ]
        elif use_hwaccel:
            cmd += ["-hwaccel", "auto"]

        if self.start_sec > 0.0:
            cmd += ["-ss", f"{self.start_sec:.6f}"]
        cmd += ["-i", str(self.video_path)]
        if self.duration_sec is not None:
            cmd += ["-t", f"{self.duration_sec:.6f}"]

        cmd += ["-an", "-sn", "-dn"]
        if not cuvid_dec:
            cmd += ["-vf", f"scale={self._pre_w}:{self._pre_h}:flags=fast_bilinear"]
        cmd += [
            "-fps_mode",
            "cfr",
            "-r",
            f"{self.target_fps:.6f}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]
        return cmd

    def _start(self, use_hwaccel: bool) -> None:
        self._stderr_file = tempfile.TemporaryFile(mode="w+b")
        cmd = self._build_cmd(use_hwaccel)
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=self._stderr_file,
            bufsize=self._pre_w * self._pre_h * 3 * 2,
        )

    def __enter__(self) -> "FFmpegFrameReader":
        self._start(self.hwaccel)
        return self

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        if self._proc is None or self._proc.stdout is None:
            raise RuntimeError("FFmpegFrameReader must be used inside a 'with' block.")

        frame_bytes = self._pre_w * self._pre_h * 3
        frame_idx = 0

        # If hwaccel fails on the very first frame, transparently retry on software decode
        first_chunk = self._read_exact(self._proc.stdout, frame_bytes)
        if len(first_chunk) < frame_bytes and self.hwaccel:
            self.close()
            logger.debug("Hardware decoding unavailable; falling back to FFmpeg software decode.")
            self.hwaccel = False
            self._start(False)
            assert self._proc is not None and self._proc.stdout is not None
            first_chunk = self._read_exact(self._proc.stdout, frame_bytes)

        if len(first_chunk) == frame_bytes:
            frame = np.frombuffer(first_chunk, dtype=np.uint8).reshape(
                (self._pre_h, self._pre_w, 3)
            )
            frame = rotate_frame_cw(frame, self.extra_rotation_cw)
            yield frame_idx, self.start_sec + frame_idx / self.target_fps, frame
            frame_idx += 1

            while True:
                raw = self._read_exact(self._proc.stdout, frame_bytes)
                if len(raw) < frame_bytes:
                    break
                frame = np.frombuffer(raw, dtype=np.uint8).reshape(
                    (self._pre_h, self._pre_w, 3)
                )
                frame = rotate_frame_cw(frame, self.extra_rotation_cw)
                yield frame_idx, self.start_sec + frame_idx / self.target_fps, frame
                frame_idx += 1

    @staticmethod
    def _read_exact(stream, num_bytes: int) -> bytes:
        chunks = []
        remaining = num_bytes
        while remaining > 0:
            chunk = stream.read(remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdout:
                    self._proc.stdout.close()
                if self._proc.poll() is None:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
                        self._proc.wait(timeout=5)
            finally:
                self._proc = None
        if self._stderr_file is not None:
            self._stderr_file.close()
            self._stderr_file = None

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def read_sample_frames(
    metadata: VideoMetadata,
    timestamps: list[float],
    max_width: int = 640,
    hwaccel: bool = False,
) -> list[np.ndarray]:
    """Quickly decode a handful of single BGR frames (after MP4 autorotate) for orientation detection."""
    out_w, out_h = compute_even_dimensions(metadata.width, metadata.height, max_width=max_width)
    cuvid_dec = CUVID_DECODERS.get(metadata.codec_name.lower()) if hwaccel else None
    if metadata.rotation % 180 == 90:
        cuvid_w, cuvid_h = out_h, out_w
    else:
        cuvid_w, cuvid_h = out_w, out_h

    frame_bytes = out_w * out_h * 3
    frames: list[np.ndarray] = []

    for ts in timestamps:
        raw = b""
        for try_hw in ([True, False] if cuvid_dec else [False]):
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]
            if try_hw and cuvid_dec:
                cmd += ["-hwaccel", "cuda", "-c:v", cuvid_dec, "-resize", f"{cuvid_w}x{cuvid_h}"]
            if ts > 0.0:
                cmd += ["-ss", f"{ts:.3f}"]
            cmd += ["-i", str(metadata.path), "-frames:v", "1", "-an", "-sn", "-dn"]
            if not (try_hw and cuvid_dec):
                cmd += ["-vf", f"scale={out_w}:{out_h}:flags=fast_bilinear"]
            cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
            res = subprocess.run(cmd, capture_output=True, check=False)
            if res.returncode == 0 and len(res.stdout) >= frame_bytes:
                raw = res.stdout[:frame_bytes]
                break
        if len(raw) == frame_bytes:
            frames.append(np.frombuffer(raw, dtype=np.uint8).reshape((out_h, out_w, 3)).copy())
    return frames


def _default_quality_for_encoder(encoder: str) -> int:
    """Return balanced 1080p quality factor (CQ for NVENC, CRF for x264/x265)."""
    return {
        "h264_nvenc": 27,
        "hevc_nvenc": 28,
        "libx264": 23,
        "libx265": 26,
    }.get(encoder, 23)


def _double_bitrate(rate_str: str) -> Optional[str]:
    """Return 2x buffer size string for FFmpeg -bufsize (e.g. '6M' -> '12M')."""
    s = rate_str.strip()
    if not s or s in {"0", "none", "off"}:
        return None
    suffix = s[-1] if s[-1].lower() in {"k", "m", "g"} else ""
    num_part = s[:-1] if suffix else s
    try:
        val = float(num_part)
        if val <= 0.0:
            return None
        doubled = val * 2.0
        num_fmt = f"{int(doubled)}" if doubled.is_integer() else f"{doubled:.1f}"
        return f"{num_fmt}{suffix}"
    except ValueError:
        return s


class FFmpegVideoWriter:
    """Writes processed BGR24 frames via FFmpeg while muxing synced original audio."""

    def __init__(
        self,
        output_path: Path,
        width: int,
        height: int,
        fps: float,
        encoder: str = "libx264",
        crf: Optional[int] = None,
        max_bitrate: str = "6M",
        fast_preset: bool = False,
        audio_source: Optional[Path] = None,
        audio_start: float = 0.0,
        audio_duration: Optional[float] = None,
        reencode_audio: bool = False,
    ) -> None:
        self.output_path = output_path
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.encoder = encoder
        self.crf = int(crf) if crf is not None else _default_quality_for_encoder(encoder)
        self.max_bitrate = (max_bitrate or "").strip()
        self.fast_preset = bool(fast_preset)
        self.audio_source = audio_source
        self.audio_start = max(0.0, float(audio_start))
        self.audio_duration = audio_duration
        self.reencode_audio = reencode_audio
        self._proc: Optional[subprocess.Popen] = None
        self._stderr_file = None
        self.frames_written = 0

    def __enter__(self) -> "FFmpegVideoWriter":
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._stderr_file = tempfile.TemporaryFile(mode="w+b")

        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            f"{self.fps:.6f}",
            "-i",
            "pipe:0",
        ]

        if self.audio_source is not None:
            if self.audio_start > 0.0:
                cmd += ["-ss", f"{self.audio_start:.6f}"]
            if self.audio_duration is not None:
                cmd += ["-t", f"{self.audio_duration:.6f}"]
            cmd += ["-i", str(self.audio_source)]
            cmd += ["-map", "0:v:0", "-map", "1:a:0?"]
        else:
            cmd += ["-map", "0:v:0"]

        bufsize = _double_bitrate(self.max_bitrate)

        if self.encoder in {"h264_nvenc", "hevc_nvenc"}:
            cmd += [
                "-c:v",
                self.encoder,
                "-preset",
                "p1" if self.fast_preset else "p5",
                "-rc",
                "vbr",
                "-cq",
                str(self.crf),
                "-b:v",
                "0",
            ]
            if not self.fast_preset:
                cmd += ["-spatial-aq", "1", "-temporal-aq", "1"]
            if bufsize:
                cmd += ["-maxrate", self.max_bitrate, "-bufsize", bufsize]
            if self.encoder == "hevc_nvenc":
                cmd += ["-tag:v", "hvc1"]
        elif self.encoder == "libx265":
            cmd += [
                "-c:v",
                "libx265",
                "-preset",
                "ultrafast" if self.fast_preset else "medium",
                "-crf",
                str(self.crf),
                "-tag:v",
                "hvc1",
            ]
            if bufsize:
                cmd += ["-maxrate", self.max_bitrate, "-bufsize", bufsize]
        else:
            cmd += [
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast" if self.fast_preset else "medium",
                "-crf",
                str(self.crf),
            ]
            if bufsize:
                cmd += ["-maxrate", self.max_bitrate, "-bufsize", bufsize]

        cmd += ["-pix_fmt", "yuv420p"]

        if self.audio_source is not None:
            if self.reencode_audio or self.audio_start > 0.0 or self.audio_duration is not None:
                cmd += ["-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2"]
            else:
                cmd += ["-c:a", "copy"]
            cmd += ["-shortest"]

        cmd += ["-movflags", "+faststart", str(self.output_path)]

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=self._stderr_file,
        )
        return self

    def write(self, frame: np.ndarray) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("FFmpegVideoWriter n'est pas ouvert.")
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        if not frame.flags["C_CONTIGUOUS"]:
            frame = np.ascontiguousarray(frame)
        try:
            self._proc.stdin.write(frame.tobytes())
        except BrokenPipeError as exc:
            err = self._read_stderr()
            raise RuntimeError(f"FFmpeg interrupted encoding ({self.output_path.name}): {err}") from exc
        self.frames_written += 1

    def _read_stderr(self) -> str:
        if self._stderr_file is None:
            return ""
        self._stderr_file.seek(0)
        return self._stderr_file.read().decode("utf-8", errors="replace").strip()

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin and not self._proc.stdin.closed:
                self._proc.stdin.close()
            ret = self._proc.wait()
            if ret != 0:
                err = self._read_stderr()
                raise RuntimeError(
                    f"FFmpeg failed (exit code {ret}) while exporting '{self.output_path.name}': {err}"
                )
        finally:
            self._proc = None
            if self._stderr_file is not None:
                self._stderr_file.close()
                self._stderr_file = None

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is not None:
            # Clean up without raising a secondary error masking the original exception
            if self._proc is not None:
                try:
                    if self._proc.stdin and not self._proc.stdin.closed:
                        self._proc.stdin.close()
                    self._proc.terminate()
                    self._proc.wait(timeout=5)
                except Exception:
                    pass
                self._proc = None
            if self._stderr_file is not None:
                self._stderr_file.close()
                self._stderr_file = None
            return
        self.close()


def stream_copy_cut_clip(
    input_path: Path,
    start_sec: float,
    duration_sec: float,
    output_path: Path,
    extra_rotation_cw: int = 0,
    metadata_rotation: int = 0,
) -> Path:
    """Extract a clip without re-encoding via FFmpeg stream copy (-c copy)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
    ]
    extra_cw = int(extra_rotation_cw) % 360
    if extra_cw != 0:
        # FFmpeg display_rotation uses counter-clockwise degrees (e.g. -90 == 90 CW)
        total_ccw = (int(metadata_rotation) - extra_cw) % 360
        if total_ccw > 180:
            total_ccw -= 360
        cmd += ["-display_rotation", str(total_ccw)]
    cmd += [
        "-ss",
        f"{max(0.0, float(start_sec)):.6f}",
        "-i",
        str(input_path),
        "-t",
        f"{max(0.1, float(duration_sec)):.6f}",
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-c",
        "copy",
        "-avoid_negative_ts",
        "make_zero",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    res = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"FFmpeg stream-copy failed for '{output_path.name}': {res.stderr.strip()}"
        )
    return output_path


def concat_video_clips(clip_paths: list[Path], output_path: Path) -> None:
    """Losslessly concatenate encoded highlight clips with exact A/V sync via FFmpeg concat."""
    if not clip_paths:
        raise ValueError("No clips to concatenate.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if len(clip_paths) == 1:
        shutil.copy2(clip_paths[0], output_path)
        return

    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", encoding="utf-8", delete=False) as fh:
        list_path = Path(fh.name)
        for clip in clip_paths:
            escaped = clip.resolve().as_posix().replace("'", "'\\''")
            fh.write(f"file '{escaped}'\n")

    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_path),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        res = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"FFmpeg concat failed for '{output_path.name}': {res.stderr.strip()}"
            )
    finally:
        if list_path.exists():
            list_path.unlink()


def extract_audio_impact_scores(
    video_path: Path,
    duration: float,
    sample_rate: int = 16000,
    start_sec: float = 0.0,
    bin_size: float = 0.5,
) -> Optional[np.ndarray]:
    """Stream mono audio via FFmpeg and compute normalized per-bin glove impact scores [0..1].

    Uses a 150-3500 Hz Butterworth bandpass filter, short-time RMS onset energy, and
    log-compressed dynamic range so loud shouts/bells do not squash crisp glove impacts.
    """
    bin_size = max(0.1, float(bin_size))
    n_bins = max(1, int(np.ceil(duration / bin_size)))
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
    ]
    if start_sec > 0.0:
        cmd += ["-ss", f"{start_sec:.6f}"]
    cmd += ["-i", str(video_path)]
    if duration > 0.0:
        cmd += ["-t", f"{duration:.6f}"]
    cmd += [
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    stderr_file = tempfile.TemporaryFile(mode="w+b")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=stderr_file)

    sos = butter(4, [150.0, 3500.0], btype="bandpass", fs=sample_rate, output="sos")
    zi = sosfilt_zi(sos) * 0.0

    chunk_samples = max(1, int(round(sample_rate * bin_size)))
    chunk_bytes = chunk_samples * 4
    win_samples = max(1, int(sample_rate * 0.02))  # 20 ms sub-frames for impact transients

    raw_scores: list[float] = []
    prev_rms = 0.0

    try:
        assert proc.stdout is not None
        while True:
            raw = FFmpegFrameReader._read_exact(proc.stdout, chunk_bytes)
            if not raw:
                break
            valid_len = (len(raw) // 4) * 4
            if valid_len == 0:
                break
            samples = np.frombuffer(raw[:valid_len], dtype=np.float32)
            filtered, zi = sosfilt(sos, samples, zi=zi)

            # Reshape into 20ms blocks for percussive transient analysis
            n_win = len(filtered) // win_samples
            if n_win == 0:
                raw_scores.append(0.0)
                continue
            blocks = filtered[: n_win * win_samples].reshape((n_win, win_samples))
            rms = np.sqrt(np.mean(blocks * blocks, axis=1) + 1e-12)

            # Positive onset flux captures sudden slap/thud impacts rather than continuous noise
            shifted = np.concatenate(([prev_rms], rms[:-1]))
            onset = np.maximum(0.0, rms - shifted)
            prev_rms = float(rms[-1])

            # Score combines top transient spikes (impacts) + high-energy peaks
            impact_val = 0.70 * float(np.percentile(onset, 95)) + 0.30 * float(np.percentile(rms, 92))
            raw_scores.append(impact_val)

        proc.wait()
        if proc.returncode != 0 or not raw_scores:
            return None
    finally:
        if proc.stdout:
            proc.stdout.close()
        stderr_file.close()

    arr = np.array(raw_scores, dtype=np.float32)
    if len(arr) < n_bins:
        arr = np.pad(arr, (0, n_bins - len(arr)), mode="edge")
    else:
        arr = arr[:n_bins]

    # Log-compress dynamic range so isolated loud bells/shouts don't squash glove impacts to 0
    ref_scale = max(float(np.percentile(arr, 50)), 1e-5)
    log_arr = np.log1p(arr / ref_scale)
    floor = float(np.percentile(log_arr, 35))
    ceil = float(np.percentile(log_arr, 97))
    denom = max(ceil - floor, 1e-6)
    norm = np.clip((log_arr - floor) / denom, 0.0, 1.0)
    return norm.astype(np.float32)


def extract_mono_audio(
    video_path: Path,
    sample_rate: int = 8000,
    start_sec: float = 0.0,
    duration_sec: Optional[float] = None,
) -> Optional[np.ndarray]:
    """Decode a sample-accurate mono float32 audio slice via FFmpeg hybrid seeking."""
    start_sec = max(0.0, float(start_sec))
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]

    # Hybrid seek: fast seek 2s before target, then sample-accurate output seek
    fast_ss = max(0.0, start_sec - 2.0)
    fine_ss = start_sec - fast_ss
    if fast_ss > 0.0:
        cmd += ["-ss", f"{fast_ss:.6f}"]
    cmd += ["-i", str(video_path)]
    if fine_ss > 1e-6:
        cmd += ["-ss", f"{fine_ss:.6f}"]
    if duration_sec is not None:
        cmd += ["-t", f"{max(0.05, float(duration_sec)):.6f}"]
    cmd += [
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        str(int(sample_rate)),
        "-f",
        "f32le",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0 or len(res.stdout) < 4:
        return None
    valid_len = (len(res.stdout) // 4) * 4
    arr = np.frombuffer(res.stdout[:valid_len], dtype=np.float32).copy()
    return arr if len(arr) > 0 else None


def extract_audio_envelope(
    video_path: Path,
    sample_rate: int = 4000,
    env_fps: float = 200.0,
    start_sec: float = 0.0,
    duration_sec: Optional[float] = None,
) -> Optional[np.ndarray]:
    """Stream mono audio into a compact AGC-invariant bandpass log-RMS envelope.

    Bandpass 250-1800 Hz + 2s local-mean removal makes this invariant to mic EQ,
    waterproof GoPro cases, phone AGC pumping, and gym reverberation phase.
    """
    sample_rate = int(sample_rate)
    hop_samples = max(1, int(round(sample_rate / float(env_fps))))
    actual_env_fps = sample_rate / float(hop_samples)

    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]
    start_sec = max(0.0, float(start_sec))
    if start_sec > 0.0:
        fast_ss = max(0.0, start_sec - 2.0)
        fine_ss = start_sec - fast_ss
        if fast_ss > 0.0:
            cmd += ["-ss", f"{fast_ss:.6f}"]
        cmd += ["-i", str(video_path)]
        if fine_ss > 1e-6:
            cmd += ["-ss", f"{fine_ss:.6f}"]
    else:
        cmd += ["-i", str(video_path)]
    if duration_sec is not None:
        cmd += ["-t", f"{max(0.1, float(duration_sec)):.6f}"]
    cmd += [
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]

    stderr_file = tempfile.TemporaryFile(mode="w+b")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=stderr_file)

    hi_hz = min(1800.0, 0.45 * sample_rate)
    lo_hz = min(250.0, 0.25 * hi_hz)
    sos = butter(4, [lo_hz, hi_hz], btype="bandpass", fs=sample_rate, output="sos")
    zi = sosfilt_zi(sos) * 0.0

    # Read 5-second blocks (exact multiple of hop_samples)
    blocks_per_chunk = max(1, int(round(5.0 * actual_env_fps)))
    chunk_samples = blocks_per_chunk * hop_samples
    chunk_bytes = chunk_samples * 4
    rms_chunks: list[np.ndarray] = []

    try:
        assert proc.stdout is not None
        while True:
            raw = FFmpegFrameReader._read_exact(proc.stdout, chunk_bytes)
            if not raw:
                break
            valid_samples = len(raw) // 4
            n_blocks = valid_samples // hop_samples
            if n_blocks == 0:
                break
            samples = np.frombuffer(raw[: n_blocks * hop_samples * 4], dtype=np.float32)
            filtered, zi = sosfilt(sos, samples, zi=zi)
            framed = filtered.reshape((n_blocks, hop_samples))
            rms = np.sqrt(np.mean(framed * framed, axis=1) + 1e-12).astype(np.float32)
            rms_chunks.append(rms)
        proc.wait()
        if proc.returncode != 0 or not rms_chunks:
            return None
    finally:
        if proc.stdout:
            proc.stdout.close()
        stderr_file.close()

    rms_all = np.concatenate(rms_chunks).astype(np.float64)
    if len(rms_all) < 10:
        return None

    # Log compression handles wide dynamic range between soft talking and bell/glove hits
    med = max(float(np.median(rms_all)), 1e-6)
    log_env = np.log1p(rms_all / med)

    # Subtract 2-second local moving average to eliminate phone AGC pumping & room floor drift
    win = max(5, int(round(2.0 * actual_env_fps)))
    if len(log_env) > win:
        kernel = np.ones(win, dtype=np.float64) / float(win)
        pad_l = win // 2
        pad_r = win - 1 - pad_l
        padded = np.pad(log_env, (pad_l, pad_r), mode="edge")
        local_mean = np.convolve(padded, kernel, mode="valid")
        detrended = log_env - local_mean
    else:
        detrended = log_env - float(np.mean(log_env))

    std = float(np.std(detrended))
    if std < 1e-6:
        return None
    norm = np.clip(detrended / std, -5.0, 5.0)
    return norm.astype(np.float32)


def build_multicam_audio_track(
    segments: list[tuple[Optional[Path], float, float, float]],
    output_path: Path,
    sample_rate: int = 48000,
    channels: int = 2,
    crossfade_sec: float = 0.25,
) -> Optional[Path]:
    """Assemble a continuous stereo AAC track from one or more camera audio spans.

    Each segment is (audio_path_or_None, local_start_sec, duration_sec, speed_ratio),
    where speed_ratio = local_rate / global_rate (1.0 for the reference clock).
    """
    valid_segs = [s for s in segments if s[2] > 0.02]
    if not valid_segs:
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostdin"]
    filter_parts: list[str] = []
    input_idx = 0

    for idx, (src_path, local_start, dur, speed_ratio) in enumerate(valid_segs):
        label = f"a{idx}"
        if src_path is None:
            ch_layout = "stereo" if channels == 2 else "mono"
            filter_parts.append(
                f"anullsrc=r={sample_rate}:cl={ch_layout},"
                f"atrim=duration={dur:.6f},asetpts=PTS-STARTPTS[{label}]"
            )
            continue

        local_start = max(0.0, float(local_start))
        # Read slightly extra when crossfading or adjusting tempo
        src_dur = max(0.05, float(dur) * max(0.95, min(1.05, float(speed_ratio))))
        fast_ss = max(0.0, local_start - 2.0)
        fine_ss = local_start - fast_ss
        if fast_ss > 0.0:
            cmd += ["-ss", f"{fast_ss:.6f}"]
        cmd += ["-i", str(src_path)]

        chain = [f"[{input_idx}:a:0]"]
        filters = [
            f"atrim=start={fine_ss:.6f}:duration={src_dur + 0.15:.6f}",
            "asetpts=PTS-STARTPTS",
            f"aresample={sample_rate}:async=1",
            f"aformat=channel_layouts={'stereo' if channels == 2 else 'mono'}",
        ]
        if abs(speed_ratio - 1.0) > 1e-5:
            clamped = max(0.5, min(2.0, float(speed_ratio)))
            filters.append(f"atempo={clamped:.8f}")
        filters.append(f"atrim=duration={dur:.6f}")
        filters.append("asetpts=PTS-STARTPTS")
        filter_parts.append(chain[0] + ",".join(filters) + f"[{label}]")
        input_idx += 1

    if len(valid_segs) == 1:
        out_label = "[a0]"
    else:
        # Concatenate with gentle short fades at segment boundaries to avoid clicks
        faded_labels: list[str] = []
        for idx, (_, _, dur, _) in enumerate(valid_segs):
            fade_d = min(crossfade_sec, max(0.01, dur * 0.2))
            fl = f"af{idx}"
            f_ops: list[str] = []
            if idx > 0:
                f_ops.append(f"afade=t=in:st=0:d={fade_d:.4f}")
            if idx < len(valid_segs) - 1:
                f_ops.append(f"afade=t=out:st={max(0.0, dur - fade_d):.4f}:d={fade_d:.4f}")
            if f_ops:
                filter_parts.append(f"[a{idx}]{','.join(f_ops)}[{fl}]")
                faded_labels.append(f"[{fl}]")
            else:
                faded_labels.append(f"[a{idx}]")
        filter_parts.append(
            "".join(faded_labels) + f"concat=n={len(valid_segs)}:v=0:a=1[aout]"
        )
        out_label = "[aout]"

    cmd += [
        "-filter_complex",
        ";".join(filter_parts),
        "-map",
        out_label,
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        str(output_path),
    ]
    res = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
    )
    if res.returncode != 0:
        logger.warning("Failed to build stitched multicam audio track: %s", res.stderr.strip())
        return None
    return output_path
