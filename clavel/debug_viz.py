"""Diagnostic --debug overlay video exporter (all people, active pair skeletons, crop & intensity HUD)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from .config import TrackerConfig
from .highlights import HighlightAnalysis
from .tracker import TrackAnalysisResult
from .video_io import FFmpegFrameReader, FFmpegVideoWriter, compute_even_dimensions

logger = logging.getLogger("clavel")

# Standard COCO-17 skeleton connections for active boxers
COCO_SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

COLOR_IGNORED = (155, 155, 155)  # Grey for ignored / coach / waiting people
COLOR_OUTSIDE_ROI = (95, 95, 115)  # Darker grey for people outside ROI
COLOR_ACTIVE = (60, 235, 80)  # Bright green for active sparring pair
COLOR_SKELETON = (80, 255, 120)
COLOR_WRIST = (0, 220, 255)  # Highlight active boxer wrists
COLOR_CROP = (0, 230, 255)  # Yellow-cyan dynamic crop rectangle
COLOR_ROI = (255, 170, 40)  # Blue-orange ring ROI boundary
COLOR_HIGHLIGHT = (40, 80, 255)  # Red-orange highlight badge


def _draw_skeleton(
    canvas: np.ndarray,
    kpts: np.ndarray,
    scale_x: float,
    scale_y: float,
    kpt_conf: float,
) -> None:
    """Draw COCO pose skeleton and highlighted wrists for an active boxer."""
    pts: dict[int, tuple[int, int]] = {}
    for idx in range(len(kpts)):
        if kpts[idx, 2] >= kpt_conf:
            pts[idx] = (int(round(kpts[idx, 0] * scale_x)), int(round(kpts[idx, 1] * scale_y)))

    for a, b in COCO_SKELETON:
        if a in pts and b in pts:
            cv2.line(canvas, pts[a], pts[b], COLOR_SKELETON, 2, cv2.LINE_AA)

    for idx, pt in pts.items():
        if idx in (9, 10):  # wrists
            cv2.circle(canvas, pt, 5, COLOR_WRIST, -1, cv2.LINE_AA)
        else:
            cv2.circle(canvas, pt, 3, COLOR_ACTIVE, -1, cv2.LINE_AA)


def _draw_hud(
    canvas: np.ndarray,
    timestamp: float,
    active_pair,
    pair_score: float,
    intensity: float,
    threshold: float,
    sustain_threshold: float,
    is_highlight: bool,
    is_warmup: bool,
    recent_scores: list[float],
    n_roi: int,
    n_total: int,
) -> None:
    """Render translucent real-time status & intensity sparkline HUD in top-left corner."""
    h, w = canvas.shape[:2]
    panel_w = min(430, w - 20)
    panel_h = 148
    x0, y0 = 14, 14

    overlay = canvas.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (18, 18, 22), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0.0, canvas)
    cv2.rectangle(canvas, (x0, y0), (x0 + panel_w, y0 + panel_h), (80, 80, 90), 1)

    pair_txt = f"ID {active_pair[0]} vs ID {active_pair[1]}" if active_pair else "None"
    cv2.putText(
        canvas,
        f"t={timestamp:6.1f}s | Active pair: {pair_txt}",
        (x0 + 12, y0 + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Ring: {n_roi}/{n_total} people | Pair score: {pair_score:.2f}",
        (x0 + 12, y0 + 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (190, 220, 190),
        1,
        cv2.LINE_AA,
    )

    # Intensity progress bar
    bar_x = x0 + 12
    bar_y = y0 + 62
    bar_w = panel_w - 24
    bar_h = 16
    cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (55, 55, 65), -1)
    fill_w = int(round(bar_w * float(np.clip(intensity, 0.0, 1.0))))
    bar_color = COLOR_HIGHLIGHT if intensity >= threshold else (70, 200, 120)
    if fill_w > 0:
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_color, -1)

    # Threshold marker lines (sustain in yellow-grey, trigger in white)
    sus_x = bar_x + int(round(bar_w * float(np.clip(sustain_threshold, 0.0, 1.0))))
    cv2.line(canvas, (sus_x, bar_y), (sus_x, bar_y + bar_h), (150, 200, 220), 1)
    thr_x = bar_x + int(round(bar_w * float(np.clip(threshold, 0.0, 1.0))))
    cv2.line(canvas, (thr_x, bar_y - 2), (thr_x, bar_y + bar_h + 2), (255, 255, 255), 2)

    cv2.putText(
        canvas,
        f"Intensity: {intensity:.2f} (peak {threshold:.2f} / sustain {sustain_threshold:.2f})",
        (bar_x, bar_y + 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )

    # Mini scrolling sparkline of recent intensity scores
    sp_x = bar_x
    sp_y = y0 + 102
    sp_w = bar_w
    sp_h = 36
    cv2.rectangle(canvas, (sp_x, sp_y), (sp_x + sp_w, sp_y + sp_h), (35, 35, 42), -1)
    sus_y = sp_y + sp_h - int(round(sp_h * float(np.clip(sustain_threshold, 0.0, 1.0))))
    cv2.line(canvas, (sp_x, sus_y), (sp_x + sp_w, sus_y), (85, 110, 120), 1)
    thr_y = sp_y + sp_h - int(round(sp_h * float(np.clip(threshold, 0.0, 1.0))))
    cv2.line(canvas, (sp_x, thr_y), (sp_x + sp_w, thr_y), (140, 140, 160), 1)

    if len(recent_scores) >= 2:
        pts = []
        n_pts = len(recent_scores)
        for i, sc in enumerate(recent_scores):
            px = sp_x + int(round(i * (sp_w - 1) / max(1, n_pts - 1)))
            py = sp_y + sp_h - int(round(sp_h * float(np.clip(sc, 0.0, 1.0))))
            pts.append((px, py))
        cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, (90, 230, 255), 2, cv2.LINE_AA)

    if is_highlight:
        badge_w = 135
        bx = w - badge_w - 18
        by = 16
        cv2.rectangle(canvas, (bx, by), (bx + badge_w, by + 34), COLOR_HIGHLIGHT, -1)
        cv2.putText(
            canvas,
            "HIGHLIGHT",
            (bx + 16, by + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    elif is_warmup:
        badge_w = 130
        bx = w - badge_w - 18
        by = 16
        cv2.rectangle(canvas, (bx, by), (bx + badge_w, by + 34), (95, 95, 110), -1)
        cv2.putText(
            canvas,
            "WARMUP",
            (bx + 18, by + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )


def export_debug_video(
    analysis: TrackAnalysisResult,
    highlights: HighlightAnalysis,
    crops: np.ndarray,
    crop_timestamps: np.ndarray,
    output_path: Path,
    config: TrackerConfig,
    encoder: str,
    start_sec: float,
    duration_sec: float,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> Path:
    """Render a diagnostic debug clip with all tracks, active skeletons, crop box, and intensity HUD."""
    meta = analysis.metadata
    # Render debug at max 1280px wide for snappy encoding and sharp legible overlays
    dbg_w, dbg_h = compute_even_dimensions(meta.width, meta.height, max_width=1280)
    sx = dbg_w / float(meta.width)
    sy = dbg_h / float(meta.height)

    step_times = np.array([s.timestamp for s in analysis.steps], dtype=np.float64)
    eff_dur = min(duration_sec, max(0.5, meta.duration - start_sec))

    roi_poly_dbg = None
    if config.roi is not None:
        poly = config.roi.to_pixel_polygon(meta.width, meta.height)
        poly[:, 0] *= sx
        poly[:, 1] *= sy
        roi_poly_dbg = poly.astype(np.int32).reshape((-1, 1, 2))

    logger.info(
        "Exporting --debug video (%.1fs -> %.1fs, %dx%d): %s",
        start_sec,
        start_sec + eff_dur,
        dbg_w,
        dbg_h,
        output_path,
    )

    recent_scores: list[float] = []
    max_spark_len = max(30, int(round(meta.fps * 8.0)))

    expected_frames = max(1, int(round(eff_dur * meta.fps)))
    with (
        FFmpegFrameReader(
            video_path=meta.path,
            out_width=dbg_w,
            out_height=dbg_h,
            target_fps=meta.fps,
            start_sec=start_sec,
            duration_sec=eff_dur,
            hwaccel=encoder.endswith("_nvenc"),
            codec_name=meta.codec_name,
            rotation=meta.rotation,
            extra_rotation_cw=meta.extra_rotation_cw,
        ) as reader,
        FFmpegVideoWriter(
            output_path=output_path,
            width=dbg_w,
            height=dbg_h,
            fps=meta.fps,
            encoder=encoder,
            crf=config.crf,
            max_bitrate=config.max_bitrate,
            fast_preset=config.fast_mode,
            audio_source=meta.path if meta.has_audio else None,
            audio_start=start_sec,
            audio_duration=eff_dur,
            reencode_audio=True,
        ) as writer,
    ):
        for f_idx, ts, frame in reader:
            canvas = frame.copy()

            # Draw ROI ring zone
            if roi_poly_dbg is not None:
                cv2.polylines(canvas, [roi_poly_dbg], True, COLOR_ROI, 2, cv2.LINE_AA)

            # Nearest analysis step
            step = None
            if len(step_times) > 0:
                pos = int(np.searchsorted(step_times, ts))
                if pos <= 0:
                    step = analysis.steps[0]
                elif pos >= len(analysis.steps):
                    step = analysis.steps[-1]
                else:
                    step = (
                        analysis.steps[pos - 1]
                        if (ts - step_times[pos - 1]) <= (step_times[pos] - ts)
                        else analysis.steps[pos]
                    )

            active_pair = step.active_pair if step else None
            active_set = set(active_pair) if active_pair else set()
            n_roi = 0
            n_total = len(step.observations) if step else 0

            # Draw all detected people (ignored/coach/waiting in grey, active pair in green + skeletons)
            if step is not None:
                # Draw ignored first so active boxers render cleanly on top
                ordered = sorted(
                    step.observations.values(),
                    key=lambda o: 1 if o.track_id in active_set else 0,
                )
                for obs in ordered:
                    if obs.in_roi:
                        n_roi += 1
                    x1 = int(round(obs.bbox[0] * sx))
                    y1 = int(round(obs.bbox[1] * sy))
                    x2 = int(round(obs.bbox[2] * sx))
                    y2 = int(round(obs.bbox[3] * sy))

                    is_active = obs.track_id in active_set
                    if is_active:
                        color = COLOR_ACTIVE
                        thickness = 3
                        label = f"ACTIVE #{obs.track_id} (arm={obs.arm_activity:.1f})"
                    elif obs.in_roi:
                        color = COLOR_IGNORED
                        thickness = 2
                        label = f"IGNORED #{obs.track_id} (arm={obs.arm_activity:.1f})"
                    else:
                        color = COLOR_OUTSIDE_ROI
                        thickness = 1
                        label = f"OUTSIDE ROI #{obs.track_id}"

                    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
                    cv2.putText(
                        canvas,
                        label,
                        (x1, max(16, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        color,
                        1 if not is_active else 2,
                        cv2.LINE_AA,
                    )
                    if is_active and obs.keypoints is not None:
                        _draw_skeleton(canvas, obs.keypoints, sx, sy, config.kpt_conf_threshold)

            # Draw dynamic framing crop box
            if len(crop_timestamps) > 0:
                cidx = int(np.clip(np.searchsorted(crop_timestamps, ts), 0, len(crops) - 1))
                cbox = crops[cidx]
                cx1 = int(round(float(cbox[0]) * sx))
                cy1 = int(round(float(cbox[1]) * sy))
                cx2 = int(round(float(cbox[2]) * sx))
                cy2 = int(round(float(cbox[3]) * sy))
                cv2.rectangle(canvas, (cx1, cy1), (cx2, cy2), COLOR_CROP, 3)
                cv2.putText(
                    canvas,
                    f"CROP {config.aspect_ratio_str}",
                    (cx1 + 6, max(20, cy1 + 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    COLOR_CROP,
                    2,
                    cv2.LINE_AA,
                )

            live_intensity = highlights.score_at(ts)
            recent_scores.append(live_intensity)
            if len(recent_scores) > max_spark_len:
                recent_scores.pop(0)

            sustain_thr = (
                config.highlight_sustain_threshold
                if config.highlight_sustain_threshold is not None
                else float(np.clip(config.highlight_threshold * 0.70, 0.15, config.highlight_threshold))
            )
            _draw_hud(
                canvas=canvas,
                timestamp=ts,
                active_pair=active_pair,
                pair_score=step.active_score if step else 0.0,
                intensity=live_intensity,
                threshold=config.highlight_threshold,
                sustain_threshold=sustain_thr,
                is_highlight=highlights.is_highlight_at(ts),
                is_warmup=highlights.is_warmup_at(ts),
                recent_scores=recent_scores,
                n_roi=n_roi,
                n_total=n_total,
            )

            writer.write(canvas)
            if progress_cb is not None:
                progress_cb(min(1.0, (f_idx + 1) / expected_frames))

    return output_path
