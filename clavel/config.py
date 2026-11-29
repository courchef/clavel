"""Configuration dataclasses and parsing helpers for clavel."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


@dataclass
class VideoMetadata:
    """Technical metadata for a video file extracted via ffprobe."""

    path: Path
    width: int
    height: int
    fps: float
    duration: float
    nb_frames: int
    has_audio: bool
    audio_sample_rate: int = 48000
    audio_channels: int = 2
    codec_name: str = ""
    rotation: int = 0
    extra_rotation_cw: int = 0  # Auto-detected or manual visual CW correction (0, 90, 180, 270)
    creation_time: Optional[float] = None  # Unix timestamp (UTC seconds) when available
    creation_time_source: str = ""  # 'apple_quicktime', 'format_tag', 'stream_tag', 'filename', 'mtime'
    creation_time_tz_aware: bool = False  # True if explicit TZ offset (not bare 'Z') was recorded
    device_hint: str = ""  # 'apple', 'android', 'gopro', or ''

    @property
    def stem(self) -> str:
        return self.path.stem


@dataclass
class ROIConfig:
    """Region of Interest defining the boxing ring area inside the frame.

    Supports axis-aligned rectangles or arbitrary convex/concave polygons,
    specified either in normalized [0..1] coordinates or absolute pixel coordinates.
    """

    points: np.ndarray  # shape (K, 2), float32
    normalized: bool
    is_polygon: bool

    def to_pixel_polygon(self, width: int, height: int) -> np.ndarray:
        """Return ROI vertices in pixel coordinates as shape (K, 2) float32."""
        pts = self.points.astype(np.float32).copy()
        if self.normalized:
            pts[:, 0] *= float(width)
            pts[:, 1] *= float(height)
        return pts

    def bounding_rect(self, width: int, height: int) -> tuple[float, float, float, float]:
        """Return axis-aligned bounding box (x1, y1, x2, y2) in pixel coordinates."""
        pts = self.to_pixel_polygon(width, height)
        x1 = float(np.clip(np.min(pts[:, 0]), 0.0, width))
        y1 = float(np.clip(np.min(pts[:, 1]), 0.0, height))
        x2 = float(np.clip(np.max(pts[:, 0]), 0.0, width))
        y2 = float(np.clip(np.max(pts[:, 1]), 0.0, height))
        return x1, y1, x2, y2

    def contains_point(self, x: float, y: float, width: int, height: int) -> bool:
        """Return True if pixel coordinate (x, y) lies inside or on the ROI boundary."""
        poly = self.to_pixel_polygon(width, height)
        return cv2.pointPolygonTest(poly.reshape((-1, 1, 2)), (float(x), float(y)), False) >= 0.0

    def normalized_edge_distance(self, x: float, y: float, width: int, height: int) -> float:
        """Return normalized distance [0.0 .. 0.5] from point (x, y) to nearest ROI border."""
        x1, y1, x2, y2 = self.bounding_rect(width, height)
        rw = max(x2 - x1, 1.0)
        rh = max(y2 - y1, 1.0)
        rx = float(np.clip((x - x1) / rw, 0.0, 1.0))
        ry = float(np.clip((y - y1) / rh, 0.0, 1.0))
        return min(rx, 1.0 - rx, ry, 1.0 - ry)


def parse_roi(roi_str: Optional[str]) -> Optional[ROIConfig]:
    """Parse --roi CLI value into an ROIConfig.

    Accepted formats:
      - Rectangle (4 numbers): 'x1,y1,x2,y2'
      - Polygon (even >= 6 numbers): 'x1,y1,x2,y2,x3,y3,...'

    Values are treated as normalized [0..1] if all numbers are <= 1.0,
    otherwise as pixel coordinates.
    """
    if not roi_str or roi_str.strip().lower() in {"none", "full", "auto"}:
        return None

    try:
        vals = [float(v.strip()) for v in roi_str.split(",") if v.strip() != ""]
    except ValueError as exc:
        raise ValueError(
            f"Invalid --roi format '{roi_str}'. Expected 'x1,y1,x2,y2' or polygon 'x1,y1,x2,y2,x3,y3,...'."
        ) from exc

    if len(vals) < 4 or len(vals) % 2 != 0:
        raise ValueError(
            f"--roi requires 4 values (rectangle) or an even count >= 6 (polygon), got {len(vals)}."
        )
    if any(v < 0.0 for v in vals):
        raise ValueError("--roi cannot contain negative coordinates.")

    normalized = all(v <= 1.0 for v in vals)

    if len(vals) == 4:
        x1, y1, x2, y2 = vals
        if x2 <= x1 or y2 <= y1:
            raise ValueError(
                f"Invalid --roi rectangle ({roi_str}): x2 must be > x1 and y2 > y1."
            )
        pts = np.array(
            [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
            dtype=np.float32,
        )
        return ROIConfig(points=pts, normalized=normalized, is_polygon=False)

    pts = np.array(vals, dtype=np.float32).reshape((-1, 2))
    return ROIConfig(points=pts, normalized=normalized, is_polygon=True)


def parse_aspect_ratio(ratio_str: str) -> tuple[float, int, int]:
    """Parse aspect ratio string like '16:9' or '9:16' into (float_ratio, rw, rh)."""
    cleaned = ratio_str.strip()
    if ":" in cleaned:
        parts = cleaned.split(":")
        if len(parts) != 2:
            raise ValueError(f"Invalid aspect ratio '{ratio_str}'. Expected format like '16:9'.")
        rw, rh = int(parts[0]), int(parts[1])
        if rw <= 0 or rh <= 0:
            raise ValueError(f"Aspect ratio must be positive: '{ratio_str}'.")
        return float(rw) / float(rh), rw, rh
    val = float(cleaned)
    if val <= 0:
        raise ValueError(f"Aspect ratio must be positive: '{ratio_str}'.")
    return val, int(round(val * 1000)), 1000


@dataclass
class PairChangeEvent:
    """Recorded transition when the actively tracked boxer pair changes."""

    timestamp: float
    frame_idx: int
    previous_pair: Optional[tuple[int, int]]
    new_pair: tuple[int, int]
    previous_score: float
    new_score: float
    is_rotation: bool = True
    reason: str = "score_switch"

    def to_dict(self) -> dict:
        return {
            "timestamp": round(self.timestamp, 3),
            "frame_idx": int(self.frame_idx),
            "previous_pair": list(self.previous_pair) if self.previous_pair else None,
            "new_pair": list(self.new_pair),
            "previous_score": round(self.previous_score, 4),
            "new_score": round(self.new_score, 4),
            "is_rotation": bool(self.is_rotation),
            "reason": self.reason,
        }


@dataclass
class HighlightSegment:
    """A detected high-intensity sparring exchange segment."""

    index: int
    start: float
    end: float
    peak_time: float
    peak_score: float
    mean_score: float
    active_pair: Optional[tuple[int, int]] = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "peak_time": round(self.peak_time, 3),
            "peak_score": round(self.peak_score, 4),
            "mean_score": round(self.mean_score, 4),
            "active_pair": list(self.active_pair) if self.active_pair else None,
        }


@dataclass
class TrackerConfig:
    """Complete runtime configuration for the boxing video analysis pipeline."""

    # Model & inference
    model_name: str = "yolo11n-pose.pt"
    device: str = "auto"
    imgsz: int = 640
    conf_threshold: float = 0.35
    kpt_conf_threshold: float = 0.25
    analysis_fps: float = 15.0
    analysis_max_width: int = 960
    rotate_mode: str = "auto"  # 'auto', '0', '90', '180', '270' (visual CW correction on top of metadata)

    # Ring & pair selection
    roi: Optional[ROIConfig] = None
    pair_window: float = 2.5
    switch_duration: float = 1.5
    switch_margin: float = 1.25
    switch_min_delta: float = 0.08
    max_interp_gap: float = 2.5

    # Dynamic framing
    padding: float = 0.25
    aspect_ratio_str: str = "16:9"
    output_height: int = 1080
    smooth_method: str = "savgol"  # 'savgol' or 'ema'
    smooth_window: float = 1.5
    max_pan_speed: float = 0.35  # fraction of source frame width per second
    max_zoom_speed: float = 0.25  # fraction of source frame height per second
    min_crop_fraction: float = 0.28  # min crop height as fraction of source height

    # Highlights
    highlight_threshold: float = 0.55
    highlight_sustain_threshold: Optional[float] = None  # None -> 0.70 * highlight_threshold
    highlight_buffer: float = 2.0
    highlight_min_duration: float = 1.0
    highlight_merge_gap: float = 1.5
    highlight_bin_sec: float = 0.5
    rotation_deadzone: float = 2.0
    skip_warmup: bool = True
    use_audio_peaks: bool = True

    # Exports & encoding
    output_dir: Path = field(default_factory=lambda: Path("output"))
    start_sec: float = 0.0
    duration_sec: Optional[float] = None
    export_full: bool = True
    export_highlights: bool = False
    export_clips: bool = False
    no_crop: bool = False
    use_cache: bool = False
    from_timestamps: Optional[Path] = None
    extra_before: float = 0.0
    extra_after: float = 0.0
    clip_offset: Optional[float] = None
    debug_mode: bool = False
    encoder: str = "auto"  # 'auto', 'h264_nvenc', 'hevc_nvenc', 'libx264', 'libx265'
    crf: Optional[int] = None  # None -> auto (27 h264_nvenc, 28 hevc_nvenc, 23 libx264, 26 libx265)
    max_bitrate: str = "6M"  # VBV maxrate cap ('0' or '' to disable)
    fast_mode: bool = False  # Low-res/fast-encode preview mode (<5 min on 35-min 4K video)

    # Multi-camera montage
    multicam_mode: str = "auto"  # 'auto', 'on', 'off'
    montage_style: str = "switch"  # 'switch', 'split', 'pip'
    sync_mode: str = "auto"  # 'auto', 'audio', 'metadata'
    sync_offset: Optional[float] = None  # Manual offset (s) for cam 2 relative to cam 1
    min_shot_duration: float = 4.0  # Min seconds before auto-switching angles
    max_shot_duration: float = 18.0  # Max seconds before rhythm cut (0 disables)
    audio_cam: Optional[int] = None  # 1-based camera index for master audio (None = auto)

    @property
    def aspect_ratio(self) -> float:
        val, _, _ = parse_aspect_ratio(self.aspect_ratio_str)
        return val
