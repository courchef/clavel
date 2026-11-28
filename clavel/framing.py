"""Smooth dynamic cropping trajectory (padding, fixed aspect ratio, Savitzky-Golay/EMA & speed caps)."""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from .config import TrackerConfig


def _rate_limit_signal(signal: np.ndarray, max_delta_per_frame: float) -> np.ndarray:
    """Enforce maximum per-frame slew rate so pans/zooms glide smoothly across rotations."""
    if len(signal) <= 1 or max_delta_per_frame <= 0.0:
        return signal.copy()

    out = np.empty_like(signal, dtype=np.float64)
    out[0] = float(signal[0])
    step = float(max_delta_per_frame)
    for i in range(1, len(signal)):
        diff = float(signal[i]) - out[i - 1]
        if diff > step:
            out[i] = out[i - 1] + step
        elif diff < -step:
            out[i] = out[i - 1] - step
        else:
            out[i] = float(signal[i])
    return out


def _bidirectional_ema(signal: np.ndarray, alpha: float) -> np.ndarray:
    """Zero-phase exponential moving average (forward + backward pass)."""
    if len(signal) <= 1:
        return signal.copy()
    alpha = float(np.clip(alpha, 0.005, 1.0))

    fwd = np.empty_like(signal, dtype=np.float64)
    fwd[0] = float(signal[0])
    for i in range(1, len(signal)):
        fwd[i] = alpha * float(signal[i]) + (1.0 - alpha) * fwd[i - 1]

    bwd = np.empty_like(fwd, dtype=np.float64)
    bwd[-1] = fwd[-1]
    for i in range(len(signal) - 2, -1, -1):
        bwd[i] = alpha * fwd[i] + (1.0 - alpha) * bwd[i + 1]
    return bwd


def _smooth_1d(
    signal: np.ndarray,
    fps: float,
    method: str,
    window_sec: float,
    max_speed_px_per_sec: float,
) -> np.ndarray:
    """Apply Savitzky-Golay or EMA smoothing followed by strict slew-rate limiting."""
    n = len(signal)
    if n <= 3:
        return signal.astype(np.float64).copy()

    sig = signal.astype(np.float64)
    win_frames = max(5, int(round(window_sec * fps)))
    if win_frames % 2 == 0:
        win_frames += 1

    # 1. Pre-clamp extreme instantaneous jumps (e.g., boxer rotation across ring)
    #    so Savitzky-Golay never rings/overshoots around step transitions.
    max_step = max_speed_px_per_sec / max(fps, 1.0)
    limited = _rate_limit_signal(sig, max_step)

    # 2. Temporal smoothing
    if method == "ema":
        alpha = 2.0 / (win_frames + 1.0)
        smoothed = _bidirectional_ema(limited, alpha)
    else:
        eff_win = min(win_frames, n if n % 2 == 1 else n - 1)
        if eff_win >= 5:
            smoothed = savgol_filter(limited, window_length=eff_win, polyorder=2, mode="interp")
        else:
            smoothed = limited

    # 3. Final light rate-limit + short polish to strictly honor speed ceiling
    polished = _rate_limit_signal(smoothed, max_step * 1.05)
    polish_alpha = min(1.0, 2.0 / (max(3, int(round(0.25 * fps))) + 1.0))
    return _bidirectional_ema(polished, polish_alpha)


def compute_smooth_crop_trajectory(
    union_boxes: np.ndarray,
    frame_width: int,
    frame_height: int,
    fps: float,
    config: TrackerConfig,
) -> np.ndarray:
    """Compute smooth per-frame crop rectangles [N, 4] (x1, y1, x2, y2) with fixed aspect ratio.

    Steps:
      1. Expand active-pair union boxes with configurable safety margin (`--padding`).
      2. Enforce exact fixed aspect ratio (`--ratio`) within source frame limits.
      3. Smooth center (cx, cy) and zoom size (crop_h) via Savitzky-Golay or EMA
         with strict maximum pan and zoom speed limits.
      4. Clamp cleanly inside [0, W] x [0, H] while keeping exact aspect ratio.
    """
    n = len(union_boxes)
    if n == 0:
        return np.empty((0, 4), dtype=np.float32)

    w_src = float(frame_width)
    h_src = float(frame_height)
    ratio = config.aspect_ratio

    # Largest rectangle with exact aspect ratio fitting inside source frame
    if w_src / h_src >= ratio:
        max_crop_h = h_src
        max_crop_w = h_src * ratio
    else:
        max_crop_w = w_src
        max_crop_h = w_src / ratio

    min_crop_h = min(max_crop_h, max(64.0, h_src * config.min_crop_fraction))

    raw_cx = np.empty(n, dtype=np.float64)
    raw_cy = np.empty(n, dtype=np.float64)
    raw_ch = np.empty(n, dtype=np.float64)

    pad_factor = 1.0 + 2.0 * max(0.0, config.padding)

    for i in range(n):
        x1, y1, x2, y2 = union_boxes[i]
        bw = max(float(x2 - x1), 1.0)
        bh = max(float(y2 - y1), 1.0)
        cx = 0.5 * float(x1 + x2)
        cy = 0.5 * float(y1 + y2)

        pw = bw * pad_factor
        ph = bh * pad_factor

        # Expand smaller dimension to match target aspect ratio
        if pw / ph < ratio:
            pw = ph * ratio
        else:
            ph = pw / ratio

        # Clamp zoom range
        ch = float(np.clip(ph, min_crop_h, max_crop_h))
        cw = ch * ratio

        # Pre-clamp center so smoothing works on reachable positions
        cx = float(np.clip(cx, 0.5 * cw, w_src - 0.5 * cw))
        cy = float(np.clip(cy, 0.5 * ch, h_src - 0.5 * ch))

        raw_cx[i] = cx
        raw_cy[i] = cy
        raw_ch[i] = ch

    # Temporal smoothing with pan/zoom speed limits
    max_pan_x = config.max_pan_speed * w_src
    max_pan_y = config.max_pan_speed * h_src
    max_zoom_h = config.max_zoom_speed * h_src

    smooth_cx = _smooth_1d(raw_cx, fps, config.smooth_method, config.smooth_window, max_pan_x)
    smooth_cy = _smooth_1d(raw_cy, fps, config.smooth_method, config.smooth_window, max_pan_y)
    smooth_ch = _smooth_1d(raw_ch, fps, config.smooth_method, config.smooth_window, max_zoom_h)

    crops = np.empty((n, 4), dtype=np.float32)
    for i in range(n):
        ch = float(np.clip(smooth_ch[i], min_crop_h, max_crop_h))
        cw = min(ch * ratio, max_crop_w)
        ch = cw / ratio

        cx = float(np.clip(smooth_cx[i], 0.5 * cw, w_src - 0.5 * cw))
        cy = float(np.clip(smooth_cy[i], 0.5 * ch, h_src - 0.5 * ch))

        crops[i, 0] = cx - 0.5 * cw
        crops[i, 1] = cy - 0.5 * ch
        crops[i, 2] = cx + 0.5 * cw
        crops[i, 3] = cy + 0.5 * ch

    return crops


def crop_and_resize_frame(
    frame: np.ndarray,
    crop_box: np.ndarray,
    out_width: int,
    out_height: int,
) -> np.ndarray:
    """Crop frame to integer coordinates of crop_box and resize cleanly to output size."""
    import cv2

    h_src, w_src = frame.shape[:2]
    x1 = int(np.clip(round(float(crop_box[0])), 0, w_src - 2))
    y1 = int(np.clip(round(float(crop_box[1])), 0, h_src - 2))
    x2 = int(np.clip(round(float(crop_box[2])), x1 + 2, w_src))
    y2 = int(np.clip(round(float(crop_box[3])), y1 + 2, h_src))

    cropped = frame[y1:y2, x1:x2]
    interp = cv2.INTER_AREA if (cropped.shape[1] >= out_width) else cv2.INTER_LINEAR
    return cv2.resize(cropped, (out_width, out_height), interpolation=interp)
