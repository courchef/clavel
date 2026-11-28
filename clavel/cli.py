#!/usr/bin/env python3
"""clavel CLI — boxing sparring auto-tracking, dynamic cropping, and highlight extraction."""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .config import (
    HighlightSegment,
    TrackerConfig,
    VideoMetadata,
    parse_aspect_ratio,
    parse_roi,
)
from .console import ConsoleUI, format_duration, format_elapsed, rel_path
from .debug_viz import export_debug_video
from .framing import compute_smooth_crop_trajectory, crop_and_resize_frame
from .highlights import HighlightAnalysis, compute_highlights, export_analysis_reports
from .state import DiscoveredVideo, ProcessedStateManager, discover_videos
from .tracker import (
    TrackAnalysisResult,
    analyze_video_tracks,
    build_active_union_boxes,
    detect_video_rotation,
    format_device_label,
    load_analysis_cache,
    resolve_device,
    save_analysis_cache,
)
from .video_io import (
    FFmpegFrameReader,
    FFmpegVideoWriter,
    check_ffmpeg_available,
    compute_even_dimensions,
    compute_output_dimensions,
    concat_video_clips,
    detect_video_encoder,
    probe_video,
    stream_copy_cut_clip,
)

logger = logging.getLogger("clavel")
DEFAULT_DEBUG_DURATION = 30.0


class _BoxingHelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Help formatter preserving line breaks and showing only meaningful defaults."""

    def _get_help_string(self, action: argparse.Action) -> Optional[str]:
        text = action.help
        if not text or "%(default)" in text:
            return text
        if action.option_strings and action.default not in (argparse.SUPPRESS, None, False):
            return f"{text} (default: %(default)s)"
        return text


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clavel",
        usage="%(prog)s [run | status] [videos ...] [options]",
        description=(
            "Automatically tracks the two active boxers on a ring (ignoring coaches and\n"
            "waiting fighters), outputs a smoothly cropped video, and optionally extracts highlights."
        ),
        epilog=(
            "Examples:\n"
            "  %(prog)s                                   List video status in the current directory\n"
            "  %(prog)s status --dir ./sessions           Inspect another directory\n"
            "  %(prog)s run                               Process pending videos (full cropped, warmup skipped)\n"
            "  %(prog)s run --fast                        Fast 540p preview of the full session\n"
            "  %(prog)s run --highlights                  Export highlights compilation only\n"
            "  %(prog)s run --full --highlights           Export both full video and highlights\n"
            "  %(prog)s run sparring.mp4 --start 120 --duration 30 --fast\n"
        ),
        formatter_class=_BoxingHelpFormatter,
    )

    # Commands and optional video targets
    cmd_grp = parser.add_argument_group("Commands")
    cmd_grp.add_argument(
        "targets",
        nargs="*",
        metavar="[run|status] [videos ...]",
        help=(
            "'run' starts processing; 'status' (or no arguments) only displays directory status. "
            "Optionally followed by specific video file(s)."
        ),
    )

    # 1. Basic boxing options
    basic_grp = parser.add_argument_group("Basic Boxing Options")
    basic_grp.add_argument(
        "--full",
        action="store_true",
        help="Export dynamically cropped full session without initial warmup (default export).",
    )
    basic_grp.add_argument(
        "--highlights",
        action="store_true",
        help="Export a compiled highlights video of intense exchanges.",
    )
    basic_grp.add_argument(
        "--clips",
        action="store_true",
        help="Save each highlight as an individual clip in clips/.",
    )
    basic_grp.add_argument(
        "--no-skip-warmup",
        action="store_true",
        help="Keep initial warmup and shadowboxing instead of skipping them.",
    )
    basic_grp.add_argument(
        "--fast",
        action="store_true",
        help=(
            "Fast preview mode (~5 min for 35 min 4K): 8 fps @ 640px analysis, 540p 2M fast encode, "
            "_fast suffix, does not mark video as processed."
        ),
    )
    basic_grp.add_argument(
        "--start",
        type=float,
        default=0.0,
        help="Start time in seconds for excerpts and --debug clips.",
    )
    basic_grp.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Duration in seconds for excerpts and --debug clips (default: 30s for --debug).",
    )
    basic_grp.add_argument(
        "--ratio",
        type=str,
        default="16:9",
        help="Output aspect ratio (e.g. 16:9, 9:16, 4:3, 1:1).",
    )
    basic_grp.add_argument(
        "--output-height",
        type=int,
        default=1080,
        help="Target output height in pixels (capped to source in landscape).",
    )
    basic_grp.add_argument(
        "--force",
        action="store_true",
        help="Reprocess videos already recorded in .processed_videos.json.",
    )

    # 2. Advanced boxing options (auto-tracking & highlights)
    adv_box_grp = parser.add_argument_group(
        "Advanced Boxing Options (Auto-Tracking & Highlights)"
    )
    adv_box_grp.add_argument(
        "--padding",
        type=float,
        default=0.25,
        help="Framing margin around the active pair (0.25 = 25%% per side).",
    )
    adv_box_grp.add_argument(
        "--pair-window",
        type=float,
        default=2.5,
        help="Sliding window (s) used to score fighter pairs in the ring.",
    )
    adv_box_grp.add_argument(
        "--switch-duration",
        type=float,
        default=1.5,
        help="Hysteresis duration (s) before switching to a new active pair.",
    )
    adv_box_grp.add_argument(
        "--switch-margin",
        type=float,
        default=1.25,
        help="Minimum score ratio required to switch active pair.",
    )
    adv_box_grp.add_argument(
        "--smooth-method",
        choices=("savgol", "ema"),
        default="savgol",
        help="Temporal camera smoothing filter.",
    )
    adv_box_grp.add_argument(
        "--smooth-window",
        type=float,
        default=1.5,
        help="Camera smoothing window (s).",
    )
    adv_box_grp.add_argument(
        "--max-pan-speed",
        type=float,
        default=0.35,
        help="Max pan speed (fraction of frame width per second).",
    )
    adv_box_grp.add_argument(
        "--max-zoom-speed",
        type=float,
        default=0.25,
        help="Max zoom speed (fraction of frame height per second).",
    )
    adv_box_grp.add_argument(
        "--threshold",
        type=float,
        default=0.55,
        help="Highlight trigger intensity threshold [0.0..1.0].",
    )
    adv_box_grp.add_argument(
        "--sustain-threshold",
        type=float,
        default=None,
        help="Low hysteresis threshold [0.0..1.0] to extend highlight bounds (default: 70%% of --threshold).",
    )
    adv_box_grp.add_argument(
        "--buffer",
        type=float,
        default=2.0,
        help="Padding (s) added before and after each highlight.",
    )
    adv_box_grp.add_argument(
        "--min-highlight",
        type=float,
        default=1.0,
        help="Minimum peak duration (s) required to qualify as a highlight.",
    )
    adv_box_grp.add_argument(
        "--merge-gap",
        type=float,
        default=1.5,
        help="Max gap (s) to merge adjacent highlights into one clip.",
    )
    adv_box_grp.add_argument(
        "--no-audio-peaks",
        action="store_true",
        help="Disable audio glove-impact peak detection.",
    )

    # 3. Advanced technical options (AI, ROI, debug, encoding, cache, paths)
    tech_grp = parser.add_argument_group(
        "Advanced Technical Options (AI, ROI, Debug, Encoding & Paths)"
    )
    tech_grp.add_argument(
        "--debug",
        action="store_true",
        help="Export an annotated diagnostic clip (skeletons, ROI, crop box, HUD; uses --start/--duration, 30s default).",
    )
    tech_grp.add_argument(
        "--model",
        type=str,
        default="yolo11n-pose.pt",
        help="YOLO11-Pose weights (e.g. yolo11n-pose.pt, yolo11s-pose.pt).",
    )
    tech_grp.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: 'auto' (CUDA/ROCm then CPU), 'cuda', 'cuda:0', or 'cpu'.",
    )
    tech_grp.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="YOLO inference resolution in pixels.",
    )
    tech_grp.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Minimum person detection confidence.",
    )
    tech_grp.add_argument(
        "--analysis-fps",
        type=float,
        default=15.0,
        help="Tracking analysis frame rate in fps (0 = native).",
    )
    tech_grp.add_argument(
        "--roi",
        type=str,
        default=None,
        help="Ring region to ignore outsiders: 'x1,y1,x2,y2' or polygon 'x1,y1,x2,y2,x3,y3,...' (normalized or px).",
    )
    tech_grp.add_argument(
        "--rotate",
        choices=("auto", "0", "90", "180", "270"),
        default="auto",
        help="Clockwise rotation override (degrees) on top of MP4 metadata; 'auto' detects via pose.",
    )
    tech_grp.add_argument(
        "--encoder",
        choices=("auto", "h264_nvenc", "hevc_nvenc", "libx264", "libx265"),
        default="auto",
        help="FFmpeg video encoder ('auto' selects h264_nvenc on NVIDIA GPU, else libx264).",
    )
    tech_grp.add_argument(
        "--crf",
        type=int,
        default=None,
        help="Video quality factor (lower = higher quality; auto: 27 h264_nvenc, 28 hevc_nvenc, 23 libx264, 26 libx265).",
    )
    tech_grp.add_argument(
        "--max-bitrate",
        type=str,
        default="6M",
        help="FFmpeg video max bitrate cap (e.g. 6M, 4M; '0' disables cap).",
    )
    tech_grp.add_argument(
        "--use-cache",
        action="store_true",
        help="Reuse existing analysis_cache.pkl.gz without re-running YOLO.",
    )
    tech_grp.add_argument(
        "--no-crop",
        action="store_true",
        help="Skip cropping and cut highlights losslessly via FFmpeg stream copy (-c copy).",
    )
    tech_grp.add_argument(
        "--from-timestamps",
        type=Path,
        default=None,
        help="Cut highlights directly from an existing timestamps.json without running YOLO.",
    )
    tech_grp.add_argument(
        "--extra-before",
        type=float,
        default=0.0,
        help="Extra seconds prepended to each --from-timestamps segment.",
    )
    tech_grp.add_argument(
        "--extra-after",
        type=float,
        default=0.0,
        help="Extra seconds appended to each --from-timestamps segment.",
    )
    tech_grp.add_argument(
        "--clip-offset",
        type=float,
        default=None,
        help="Time offset (s) subtracted from --from-timestamps (auto-detected on *_excerpt_<start>s-*.mp4).",
    )
    tech_grp.add_argument(
        "--dir",
        type=Path,
        default=Path("."),
        help="Directory to scan when no video files are passed.",
    )
    tech_grp.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Root output directory (output/<video_name>/).",
    )
    tech_grp.add_argument(
        "--state-file",
        type=Path,
        default=Path(".processed_videos.json"),
        help="JSON state file tracking processed videos.",
    )
    tech_grp.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show detailed timestamped logs (model, pairs, scores, audio, cache).",
    )
    tech_grp.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress progress output; show warnings and errors only.",
    )

    return parser


def _export_cropped_segment(
    metadata: VideoMetadata,
    crops: np.ndarray,
    crop_timestamps: np.ndarray,
    start_sec: float,
    duration_sec: Optional[float],
    output_path: Path,
    out_w: int,
    out_h: int,
    config: TrackerConfig,
    encoder: str,
    reencode_audio: bool,
    log_progress: bool = False,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> Path:
    """Decode source frames for a time range, apply smooth crop trajectory, and encode via FFmpeg."""
    eff_dur = duration_sec if duration_sec is not None else max(0.0, metadata.duration - start_sec)
    expected_frames = max(1, int(round(eff_dur * metadata.fps)))
    log_every = max(1, expected_frames // 10)

    # Downscale hardware-decoded source proportionally to target output resolution
    # to avoid transferring 4K raw frames (25 MB/frame) over Python pipes unnecessarily.
    if config.fast_mode:
        max_decode_w = 1280
    elif out_h <= 720:
        max_decode_w = 1600
    elif out_h <= 1080:
        max_decode_w = 2560
    else:
        max_decode_w = metadata.width

    read_w, read_h = compute_even_dimensions(metadata.width, metadata.height, max_width=max_decode_w)
    scale_x = read_w / float(metadata.width)
    scale_y = read_h / float(metadata.height)

    with (
        FFmpegFrameReader(
            video_path=metadata.path,
            out_width=read_w,
            out_height=read_h,
            target_fps=metadata.fps,
            start_sec=start_sec,
            duration_sec=duration_sec,
            hwaccel=encoder.endswith("_nvenc"),
            codec_name=metadata.codec_name,
            rotation=metadata.rotation,
            extra_rotation_cw=metadata.extra_rotation_cw,
        ) as reader,
        FFmpegVideoWriter(
            output_path=output_path,
            width=out_w,
            height=out_h,
            fps=metadata.fps,
            encoder=encoder,
            crf=config.crf,
            max_bitrate=config.max_bitrate,
            fast_preset=config.fast_mode,
            audio_source=metadata.path if metadata.has_audio else None,
            audio_start=start_sec,
            audio_duration=duration_sec,
            reencode_audio=reencode_audio,
        ) as writer,
    ):
        for f_idx, ts, frame in reader:
            cidx = int(np.clip(np.searchsorted(crop_timestamps, ts), 0, len(crops) - 1))
            cbox = crops[cidx]
            if read_w != metadata.width or read_h != metadata.height:
                cbox = np.array(
                    [cbox[0] * scale_x, cbox[1] * scale_y, cbox[2] * scale_x, cbox[3] * scale_y],
                    dtype=np.float32,
                )
            cropped = crop_and_resize_frame(frame, cbox, out_w, out_h)
            writer.write(cropped)
            if progress_cb is not None:
                progress_cb(min(1.0, (f_idx + 1) / expected_frames))

            if log_progress and ((f_idx + 1) % log_every == 0 or f_idx == 0):
                pct = min(100.0, 100.0 * (f_idx + 1) / expected_frames)
                logger.info(
                    "Encoding %s: %5.1f%% (%d / ~%d frames)",
                    output_path.name,
                    pct,
                    f_idx + 1,
                    expected_frames,
                )

    return output_path


def _export_highlights_and_clips(
    metadata: VideoMetadata,
    segments: list[HighlightSegment],
    crops: Optional[np.ndarray],
    crop_timestamps: Optional[np.ndarray],
    video_out_dir: Path,
    out_w: int,
    out_h: int,
    config: TrackerConfig,
    encoder: str,
    stream_copy: bool = False,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> list[Path]:
    """Export individual highlight clips and/or the compiled highlights video via FFmpeg."""
    generated: list[Path] = []
    if not segments:
        logger.warning(
            "No highlights detected at threshold %.2f for '%s'. Try lowering --threshold.",
            config.highlight_threshold,
            metadata.path.name,
        )
        return generated

    temp_dir: Optional[Path] = None
    if config.export_clips:
        clips_dir = video_out_dir / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_dir = Path(tempfile.mkdtemp(prefix="clavel_clips_"))
        clips_dir = temp_dir

    clip_paths: list[Path] = []
    try:
        for seg in segments:
            clip_name = f"clip_{seg.index:03d}_{int(seg.start):04d}s-{int(seg.end):04d}s.mp4"
            clip_path = clips_dir / clip_name
            mode_tag = "stream-copy" if stream_copy else "encode"
            logger.info(
                "Exporting highlight %d/%d (%s) [%.1fs -> %.1fs, dur %.1fs, peak %.2f]...",
                seg.index,
                len(segments),
                mode_tag,
                seg.start,
                seg.end,
                seg.duration,
                seg.peak_score,
            )
            if stream_copy:
                stream_copy_cut_clip(
                    input_path=metadata.path,
                    start_sec=seg.start,
                    duration_sec=seg.duration,
                    output_path=clip_path,
                    extra_rotation_cw=metadata.extra_rotation_cw,
                    metadata_rotation=metadata.rotation,
                )
            else:
                assert crops is not None and crop_timestamps is not None
                _export_cropped_segment(
                    metadata=metadata,
                    crops=crops,
                    crop_timestamps=crop_timestamps,
                    start_sec=seg.start,
                    duration_sec=seg.duration,
                    output_path=clip_path,
                    out_w=out_w,
                    out_h=out_h,
                    config=config,
                    encoder=encoder,
                    reencode_audio=True,
                    log_progress=False,
                )
            clip_paths.append(clip_path)
            if config.export_clips:
                generated.append(clip_path)
            if progress_cb is not None:
                progress_cb(len(clip_paths) / max(1, len(segments)), f"({len(clip_paths)}/{len(segments)})")

        if config.export_highlights and clip_paths:
            hl_suffix = "_fast_highlights.mp4" if config.fast_mode else "_highlights.mp4"
            comp_path = video_out_dir / f"{metadata.stem}{hl_suffix}"
            logger.info(
                "Concatenating highlights compilation (%d clips) -> %s",
                len(clip_paths),
                comp_path,
            )
            concat_video_clips(clip_paths, comp_path)
            generated.append(comp_path)
    finally:
        if temp_dir is not None and temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)

    return generated


def _detect_clip_offset(video_path: Path, explicit_offset: Optional[float]) -> float:
    """Detect timeline offset for *_excerpt_<start>s-*.mp4 files unless overridden."""
    if explicit_offset is not None:
        return float(explicit_offset)
    m = re.search(r"_excerpt_(\d+(?:\.\d+)?)s-", video_path.stem)
    if m:
        val = float(m.group(1))
        logger.info("Auto-detected time offset from filename: %.1fs", val)
        return val
    return 0.0


def _load_segments_from_timestamps(
    json_path: Path,
    video_duration: float,
    clip_offset: float,
    extra_before: float,
    extra_after: float,
    merge_gap: float,
) -> list[HighlightSegment]:
    """Load highlight segments from an existing timestamps.json, apply extra padding & merge."""
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    items = raw.get("highlights") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        raise ValueError(f"Invalid timestamps.json format (missing 'highlights' key): {json_path}")

    adjusted: list[tuple[float, float, float, float, float, Optional[tuple[int, int]]]] = []
    for item in items:
        orig_s = float(item["start"])
        orig_e = float(item["end"])
        s = (orig_s - clip_offset) - extra_before
        e = (orig_e - clip_offset) + extra_after
        if e <= 0.0 or s >= video_duration:
            continue
        s = max(0.0, s)
        e = min(video_duration, e)
        if (e - s) < 0.5:
            continue
        peak_t = float(np.clip(float(item.get("peak_time", 0.5 * (orig_s + orig_e))) - clip_offset, s, e))
        peak_sc = float(item.get("peak_score", 0.0))
        mean_sc = float(item.get("mean_score", 0.0))
        ap_raw = item.get("active_pair")
        ap = (int(ap_raw[0]), int(ap_raw[1])) if isinstance(ap_raw, list) and len(ap_raw) == 2 else None
        adjusted.append((s, e, peak_t, peak_sc, mean_sc, ap))

    adjusted.sort(key=lambda x: x[0])

    merged_raw: list[list] = []
    for s, e, pt, ps, ms, ap in adjusted:
        if not merged_raw:
            merged_raw.append([s, e, pt, ps, ms, ap])
        else:
            prev = merged_raw[-1]
            if s <= prev[1] + merge_gap:
                prev[1] = max(prev[1], e)
                if ps > prev[3]:
                    prev[2] = pt
                    prev[3] = ps
                    prev[5] = ap
                prev[4] = 0.5 * (prev[4] + ms)
            else:
                merged_raw.append([s, e, pt, ps, ms, ap])

    return [
        HighlightSegment(
            index=i,
            start=row[0],
            end=row[1],
            peak_time=row[2],
            peak_score=row[3],
            mean_score=row[4],
            active_pair=row[5],
        )
        for i, row in enumerate(merged_raw, start=1)
    ]


def process_single_video(
    video: DiscoveredVideo,
    base_dir: Path,
    config: TrackerConfig,
    state_manager: ProcessedStateManager,
    device: str,
    has_cuda: bool,
    encoder: str,
    ui: Optional[ConsoleUI] = None,
    bout_index: int = 1,
    bout_total: int = 1,
) -> list[Path]:
    """Run complete tracking, framing, highlight detection, and FFmpeg export for one video."""
    t0 = time.monotonic()
    ui = ui or ConsoleUI(verbose=True)
    metadata = probe_video(video.path)

    # If the input video is already inside output/<folder>/, write next to it instead of nesting
    in_output_tree = False
    try:
        video.path.resolve().relative_to(config.output_dir.resolve())
        in_output_tree = True
    except ValueError:
        in_output_tree = False

    video_out_dir = (
        video.path.resolve().parent if in_output_tree else (config.output_dir / metadata.stem).resolve()
    )
    video_out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 72)
    logger.info(
        "Video: %s (%dx%d @ %.2f fps, duration %s, audio=%s)",
        video.path.name,
        metadata.width,
        metadata.height,
        metadata.fps,
        format_duration(metadata.duration),
        "yes" if metadata.has_audio else "no",
    )

    # Ultra-fast path: re-cut highlights directly from an existing timestamps.json without YOLO or re-encoding
    if config.from_timestamps is not None:
        ui.bout_header(
            index=bout_index,
            total=bout_total,
            filename=video.path.name,
            width=metadata.width,
            height=metadata.height,
            fps=metadata.fps,
            duration=metadata.duration,
        )
        ts_path = config.from_timestamps.resolve()
        clip_offset = _detect_clip_offset(video.path, config.clip_offset)
        segments = _load_segments_from_timestamps(
            json_path=ts_path,
            video_duration=metadata.duration,
            clip_offset=clip_offset,
            extra_before=config.extra_before,
            extra_after=config.extra_after,
            merge_gap=config.highlight_merge_gap,
        )
        logger.info(
            "Direct cut (--from-timestamps %s): %d segments (total %.1fs, offset=%.1fs, +%.1fs before / +%.1fs after).",
            ts_path.name,
            len(segments),
            sum(s.duration for s in segments),
            clip_offset,
            config.extra_before,
            config.extra_after,
        )
        with ui.progress("Highlight reel") as prog:
            generated_files = _export_highlights_and_clips(
                metadata=metadata,
                segments=segments,
                crops=None,
                crop_timestamps=None,
                video_out_dir=video_out_dir,
                out_w=metadata.width,
                out_h=metadata.height,
                config=config,
                encoder=encoder,
                stream_copy=True,
                progress_cb=prog.update,
            )
            if generated_files:
                main_out = generated_files[-1]
                prog.finish(
                    f"Highlight reel: {rel_path(main_out, base_dir)} "
                    f"({len(segments)} clips, {format_elapsed(prog.elapsed)})"
                )
        elapsed = time.monotonic() - t0
        ui.final_bell(elapsed)
        logger.info(
            "Direct cut finished in %s (%d file(s) in %s).",
            format_duration(elapsed),
            len(generated_files),
            video_out_dir,
        )
        return generated_files

    debug_only = (
        config.debug_mode
        and not config.export_full
        and not config.export_highlights
        and not config.export_clips
    )
    is_partial = (config.start_sec > 0.0) or (config.duration_sec is not None)

    clip_start = min(config.start_sec, max(0.0, metadata.duration - 0.5))
    if config.duration_sec is not None:
        clip_dur: Optional[float] = min(config.duration_sec, max(0.5, metadata.duration - clip_start))
    elif config.start_sec > 0.0:
        clip_dur = max(0.5, metadata.duration - clip_start)
    else:
        clip_dur = None

    eff_dbg_start = clip_start
    raw_dbg_dur = config.duration_sec if config.duration_sec is not None else DEFAULT_DEBUG_DURATION
    eff_dbg_dur = min(raw_dbg_dur, max(0.5, metadata.duration - eff_dbg_start))

    excerpt_span = (
        (eff_dbg_start, eff_dbg_start + eff_dbg_dur)
        if debug_only
        else ((clip_start, clip_start + clip_dur) if (is_partial and clip_dur is not None) else None)
    )
    ui.bout_header(
        index=bout_index,
        total=bout_total,
        filename=video.path.name,
        width=metadata.width,
        height=metadata.height,
        fps=metadata.fps,
        duration=metadata.duration,
        excerpt=excerpt_span,
    )

    warmup = max(config.pair_window + 2.0, 4.0)

    # Determine analysis window (fast partial window for --debug-only or --start/--duration)
    if debug_only:
        an_start = max(0.0, eff_dbg_start - warmup)
        an_dur = min(
            metadata.duration - an_start,
            (eff_dbg_start - an_start) + eff_dbg_dur + 2.0,
        )
        kpt_range = (eff_dbg_start - 0.5, eff_dbg_start + eff_dbg_dur + 0.5)
    elif is_partial:
        assert clip_dur is not None
        an_start = max(0.0, clip_start - warmup)
        an_dur = min(
            metadata.duration - an_start,
            (clip_start - an_start) + clip_dur + 1.5,
        )
        kpt_range = (
            (eff_dbg_start - 0.5, eff_dbg_start + eff_dbg_dur + 0.5)
            if config.debug_mode
            else None
        )
        logger.info(
            "Excerpt mode: exporting [%.1fs -> %.1fs] (tracking pre-roll from %.1fs).",
            clip_start,
            clip_start + clip_dur,
            an_start,
        )
    else:
        an_start = 0.0
        an_dur = None
        kpt_range = (
            (eff_dbg_start - 0.5, eff_dbg_start + eff_dbg_dur + 0.5)
            if config.debug_mode
            else None
        )

    # Pass 1: Load from analysis cache (--use-cache) OR run YOLO11-Pose + ByteTrack
    cache_path = video_out_dir / f"{metadata.stem}_analysis_cache.pkl.gz"
    fallback_cache = video_out_dir / "analysis_cache.pkl.gz"
    loaded_cache = False
    analysis: Optional[TrackAnalysisResult] = None

    if config.use_cache and not config.debug_mode:
        cand_cache = cache_path if cache_path.exists() else (fallback_cache if fallback_cache.exists() else None)
        if cand_cache is not None:
            logger.info("Loading existing analysis cache (skipping YOLO): %s", cand_cache.name)
            analysis, cache_meta = load_analysis_cache(cand_cache)
            analysis.metadata = metadata
            loaded_cache = True
            ui.step_done(f"Ring tape loaded from cache ({cand_cache.name})")
            logger.info(
                "Cache loaded: %d steps [%.1fs -> %.1fs], model=%s.",
                len(analysis.steps),
                analysis.start_sec,
                analysis.end_sec,
                cache_meta.get("model", "?"),
            )
        else:
            logger.warning(
                "--use-cache requested but no cache found in %s; running YOLO analysis.",
                video_out_dir,
            )

    if analysis is None:
        # Automatic orientation check at the very start of analysis (handles upside-down / sideways footage)
        extra_cw = detect_video_rotation(
            metadata=metadata,
            config=config,
            device=device,
            use_half=has_cuda,
            sample_start=an_start,
            sample_duration=an_dur,
        )
        if extra_cw != 0:
            metadata.extra_rotation_cw = extra_cw
            if extra_cw in (90, 270):
                metadata.width, metadata.height = metadata.height, metadata.width
            ui.step_done(f"Ring squared (+{extra_cw} deg rotation)")

        with ui.progress("Scouting the ring") as prog:
            analysis = analyze_video_tracks(
                metadata=metadata,
                config=config,
                device=device,
                use_half=has_cuda,
                start_sec=an_start,
                duration_sec=an_dur,
                keep_keypoints_range=kpt_range,
                progress_cb=prog.update,
            )
            prog.finish(f"Ring scouted ({format_elapsed(prog.elapsed)})")
        if not debug_only:
            save_analysis_cache(
                analysis,
                cache_path,
                meta_tag={
                    "video": video.path.name,
                    "model": config.model_name,
                    "start_sec": an_start,
                    "duration_sec": an_dur,
                    "extra_rotation_cw": metadata.extra_rotation_cw,
                },
            )
            logger.info("Analysis cache saved: %s (reusable via --use-cache).", cache_path.name)
    else:
        cached_rot = int(cache_meta.get("extra_rotation_cw", 0)) % 360
        if cached_rot != 0:
            metadata.extra_rotation_cw = cached_rot
            if cached_rot in (90, 270):
                metadata.width, metadata.height = metadata.height, metadata.width
            analysis.metadata = metadata

    # Highlight intensity scoring & JSON/CSV timestamp export
    highlights: HighlightAnalysis = compute_highlights(analysis, config)
    if is_partial and clip_dur is not None:
        clip_end = clip_start + clip_dur
        clamped_segs: list[HighlightSegment] = []
        for seg in highlights.segments:
            s = max(clip_start, seg.start)
            e = min(clip_end, seg.end)
            if (e - s) >= 0.5:
                clamped_segs.append(
                    HighlightSegment(
                        index=len(clamped_segs) + 1,
                        start=s,
                        end=e,
                        peak_time=float(np.clip(seg.peak_time, s, e)),
                        peak_score=seg.peak_score,
                        mean_score=seg.mean_score,
                        active_pair=seg.active_pair,
                    )
                )
        highlights.segments = clamped_segs

    config._applied_rotation_cw = metadata.extra_rotation_cw  # type: ignore[attr-defined]
    json_path, csv_path = export_analysis_reports(
        video_name=video.path.name,
        metadata_duration=metadata.duration,
        highlights=highlights,
        out_dir=video_out_dir,
        config=config,
    )
    generated_files: list[Path] = [json_path, csv_path]
    logger.info("Timestamp reports exported: %s, %s", json_path.name, csv_path.name)

    if (config.export_highlights or config.export_clips) and highlights.segments:
        total_hl = sum(seg.duration for seg in highlights.segments)
        n_seg = len(highlights.segments)
        word = "exchange" if n_seg == 1 else "exchanges"
        ui.step_done(f"Rounds scored: {n_seg} {word} ({format_duration(total_hl)} total)")

    crops: Optional[np.ndarray] = None
    crop_timestamps: Optional[np.ndarray] = None
    need_crops = config.debug_mode or config.export_full or (
        (config.export_highlights or config.export_clips) and not config.no_crop
    )

    if need_crops:
        span_start = analysis.start_sec
        span_end = max(analysis.end_sec, span_start + 1.0 / metadata.fps)
        n_native = max(1, int(np.ceil((span_end - span_start) * metadata.fps)) + 1)
        crop_timestamps = span_start + np.arange(n_native, dtype=np.float64) / metadata.fps

        union_boxes, _ = build_active_union_boxes(analysis, crop_timestamps, config)
        crops = compute_smooth_crop_trajectory(
            union_boxes=union_boxes,
            frame_width=metadata.width,
            frame_height=metadata.height,
            fps=metadata.fps,
            config=config,
        )

    out_w, out_h = compute_output_dimensions(
        aspect_ratio=config.aspect_ratio,
        target_height=config.output_height,
        src_width=metadata.width,
        src_height=metadata.height,
    )

    # Export --debug excerpt if requested
    if config.debug_mode:
        assert crops is not None and crop_timestamps is not None
        debug_path = video_out_dir / f"{metadata.stem}_debug.mp4"
        with ui.progress("Corner review") as prog:
            export_debug_video(
                analysis=analysis,
                highlights=highlights,
                crops=crops,
                crop_timestamps=crop_timestamps,
                output_path=debug_path,
                config=config,
                encoder=encoder,
                start_sec=eff_dbg_start,
                duration_sec=eff_dbg_dur,
                progress_cb=prog.update,
            )
            prog.finish(f"Corner review: {rel_path(debug_path, base_dir)} ({format_elapsed(prog.elapsed)})")
        generated_files.append(debug_path)

    # Export --full dynamically cropped training video (skips initial warmup automatically unless --no-skip-warmup)
    if config.export_full:
        assert crops is not None and crop_timestamps is not None
        fast_tag = "_fast" if config.fast_mode else ""
        if is_partial and clip_dur is not None:
            export_start = clip_start
            export_dur: Optional[float] = clip_dur
            reenc_audio = True
            full_path = (
                video_out_dir
                / f"{metadata.stem}{fast_tag}_excerpt_{int(clip_start)}s-{int(clip_start + clip_dur)}s.mp4"
            )
        else:
            warmup_cut = highlights.warmup_end_sec if config.skip_warmup else 0.0
            if 0.0 < warmup_cut < metadata.duration - 1.0:
                export_start = warmup_cut
                export_dur = max(0.5, metadata.duration - warmup_cut)
                reenc_audio = True
                ui.step_done(f"Warmup skipped (opening bell at {format_duration(export_start)})")
                logger.info(
                    "Initial warmup skipped on full video: exporting from %.1fs (instead of 0.0s).",
                    export_start,
                )
            else:
                if warmup_cut >= metadata.duration - 1.0:
                    logger.warning(
                        "No sustained sparring detected to trim warmup; exporting full video from 0.0s."
                    )
                export_start = 0.0
                export_dur = None
                reenc_audio = False
            full_path = video_out_dir / f"{metadata.stem}{fast_tag}_full.mp4"

        logger.info(
            "Exporting cropped video (%dx%d, ratio %s) -> %s",
            out_w,
            out_h,
            config.aspect_ratio_str,
            full_path,
        )
        with ui.progress("Cutting the tape") as prog:
            _export_cropped_segment(
                metadata=metadata,
                crops=crops,
                crop_timestamps=crop_timestamps,
                start_sec=export_start,
                duration_sec=export_dur,
                output_path=full_path,
                out_w=out_w,
                out_h=out_h,
                config=config,
                encoder=encoder,
                reencode_audio=reenc_audio,
                log_progress=True,
                progress_cb=prog.update,
            )
            prog.finish(
                f"Fight tape: {rel_path(full_path, base_dir)} "
                f"({out_w}x{out_h}, {format_elapsed(prog.elapsed)})"
            )
        generated_files.append(full_path)

    # Export --highlights compilation and/or individual --clips
    if config.export_highlights or config.export_clips:
        with ui.progress("Highlight reel") as prog:
            hl_files = _export_highlights_and_clips(
                metadata=metadata,
                segments=highlights.segments,
                crops=crops,
                crop_timestamps=crop_timestamps,
                video_out_dir=video_out_dir,
                out_w=out_w,
                out_h=out_h,
                config=config,
                encoder=encoder,
                stream_copy=config.no_crop,
                progress_cb=prog.update,
            )
            if hl_files:
                n_clips = len(highlights.segments)
                clip_word = "clip" if n_clips == 1 else "clips"
                if config.export_highlights:
                    prog.finish(
                        f"Highlight reel: {rel_path(hl_files[-1], base_dir)} "
                        f"({n_clips} {clip_word}, {format_elapsed(prog.elapsed)})"
                    )
                else:
                    prog.finish(
                        f"Highlight clips: {rel_path(video_out_dir / 'clips', base_dir)}/ "
                        f"({n_clips} {clip_word}, {format_elapsed(prog.elapsed)})"
                    )
        generated_files.extend(hl_files)

    # Only record video in .processed_videos.json once full (non-partial, non-fast, non-debug-only, non-output) exports succeed
    if debug_only or is_partial or in_output_tree or loaded_cache or config.fast_mode:
        reason = (
            "Debug-only mode"
            if debug_only
            else (
                "Fast preview mode (--fast)"
                if config.fast_mode
                else (
                    "Video inside output/"
                    if in_output_tree
                    else ("Cached mode (--use-cache)" if loaded_cache else "Partial excerpt mode (--start/--duration)")
                )
            )
        )
        logger.info(
            "%s: '%s' is NOT marked as processed in %s.",
            reason,
            video.path.name,
            state_manager.state_path.name,
        )
    else:
        state_manager.mark_processed(
            video_path=video.path,
            base_dir=base_dir,
            outputs=generated_files,
            status="completed",
        )
        logger.info(
            "State updated in %s: '%s' -> completed.",
            state_manager.state_path.name,
            video.path.name,
        )

    elapsed = time.monotonic() - t0
    ui.final_bell(elapsed)
    logger.info(
        "Finished '%s' in %s (%d file(s) generated in %s).",
        video.path.name,
        format_duration(elapsed),
        len(generated_files),
        video_out_dir,
    )
    return generated_files


_STATUS_ONLY_FLAGS = {"--dir", "--output-dir", "--state-file", "--force", "-v", "--verbose", "-q", "--quiet"}


def print_video_status(
    videos: list[DiscoveredVideo],
    force: bool,
    show_run_hint: bool = False,
) -> int:
    """Display pending and already-processed videos without running analysis."""
    if not videos:
        print("Fight card empty: no videos found in the target directory.")
        return 0

    pending = [v for v in videos if (force or not v.already_processed)]
    skipped = [v for v in videos if (not force and v.already_processed)]
    bout_word = "bout" if len(videos) == 1 else "bouts"

    print(f"Fight card: {len(videos)} {bout_word} ({len(pending)} pending, {len(skipped)} completed)")
    print("-" * 92)
    print(f"{'STATUS':<24} {'SIZE':>11} {'DURATION':>9}  {'FILE'}")
    print("-" * 92)

    for v in videos:
        if v.already_processed and not force:
            status = "COMPLETED (skipped)"
        elif v.already_processed and force:
            status = "REMATCH (--force)"
        else:
            status = "PENDING"

        dur_str = "?"
        try:
            meta = probe_video(v.path)
            dur_str = format_duration(meta.duration)
        except Exception:
            pass
        print(f"{status:<24} {v.size_human:>11} {dur_str:>9}  {v.key}")

    print("-" * 92)
    if show_run_hint:
        print(
            "Run 'clavel run' to ring the bell "
            "(or 'clavel --help' to see all options)."
        )
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    parser = build_arg_parser()
    args = parser.parse_args(raw_argv)

    ui = ConsoleUI(verbose=args.verbose, quiet=args.quiet)
    ui.configure_logging()

    # Extract optional leading command ('run' or 'status') from positional targets
    targets: list[str] = list(args.targets)
    command: Optional[str] = None
    if targets and targets[0].lower() in {"run", "status"} and not Path(targets[0]).is_file():
        command = targets.pop(0).lower()
    explicit_videos = targets

    has_processing_flag = any(
        a.startswith("-") and a.split("=", 1)[0] not in _STATUS_ONLY_FLAGS for a in raw_argv
    )
    status_only_mode = (
        command == "status"
        or (command is None and not explicit_videos and not has_processing_flag)
    )

    if command is None and not status_only_mode:
        if (
            len(explicit_videos) == 1
            and not has_processing_flag
            and Path(explicit_videos[0]).suffix.lower() not in {".mp4", ".mov", ".mkv", ".avi"}
            and not Path(explicit_videos[0]).exists()
        ):
            logger.error(
                "Unknown command '%s'. Use 'run' to start processing or 'status' "
                "(or no arguments) to list directory status.",
                explicit_videos[0],
            )
            return 2
        suggested = " ".join(["clavel", "run", *raw_argv])
        logger.error(
            "Command 'run' is required to start processing.\n"
            "  Example: %s\n"
            "  With no arguments (or 'status'), only directory status is shown.",
            suggested,
        )
        return 2

    # Validate CLI parameters early
    try:
        check_ffmpeg_available()
        roi_cfg = parse_roi(args.roi)
        parse_aspect_ratio(args.ratio)
    except (ValueError, RuntimeError) as exc:
        logger.error("Configuration error: %s", exc)
        return 2

    if not (0.0 <= args.threshold <= 1.0):
        logger.error("--threshold must be between 0.0 and 1.0.")
        return 2
    if args.sustain_threshold is not None and not (0.0 <= args.sustain_threshold <= args.threshold):
        logger.error("--sustain-threshold must be between 0.0 and --threshold.")
        return 2
    if args.padding < 0.0:
        logger.error("--padding must be >= 0.0.")
        return 2
    if args.start < 0.0:
        logger.error("--start must be >= 0.0.")
        return 2
    if args.duration is not None and args.duration <= 0.0:
        logger.error("--duration must be > 0.")
        return 2

    base_dir = args.dir.resolve()
    output_dir = args.output_dir if args.output_dir.is_absolute() else (base_dir / args.output_dir)
    state_path = args.state_file if args.state_file.is_absolute() else (base_dir / args.state_file)

    state_manager = ProcessedStateManager(state_path)

    try:
        discovered = discover_videos(
            base_dir=base_dir,
            output_dir=output_dir,
            state_manager=state_manager,
            explicit_files=explicit_videos or None,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 2

    if status_only_mode:
        return print_video_status(discovered, force=args.force, show_run_hint=True)

    if args.from_timestamps is not None and not args.from_timestamps.exists():
        logger.error("--from-timestamps file not found: %s", args.from_timestamps)
        return 2

    # Default exports:
    # - In --from-timestamps or --no-crop mode without explicit flag: --highlights only
    # - Otherwise without explicit flag: --full only (pass --highlights explicitly to extract highlights)
    any_export_flag = args.full or args.highlights or args.clips or args.debug
    if args.from_timestamps is not None or args.no_crop:
        export_full = args.full
        export_highlights = args.highlights if any_export_flag else True
        export_clips = args.clips
    else:
        export_full = args.full if any_export_flag else True
        export_highlights = args.highlights
        export_clips = args.clips

    is_partial_run = (args.start > 0.0) or (args.duration is not None)
    is_debug_only = args.debug and not (export_full or export_highlights or export_clips)
    bypass_state_skip = (
        is_debug_only
        or is_partial_run
        or args.use_cache
        or args.no_crop
        or args.fast
        or (args.from_timestamps is not None)
    )

    queue: list[DiscoveredVideo] = []
    for v in discovered:
        if v.already_processed and not args.force and not bypass_state_skip:
            logger.info("Skipped (already processed in %s): %s", state_path.name, v.key)
            continue
        queue.append(v)

    if not queue:
        ui.no_bouts_pending()
        logger.info("No pending videos to process. Use --force to reprocess completed videos.")
        return 0

    # Apply --fast preview defaults while still respecting explicit CLI overrides
    def _was_passed(flag: str) -> bool:
        return any(a == flag or a.startswith(flag + "=") for a in raw_argv)

    eff_analysis_fps = args.analysis_fps
    eff_imgsz = args.imgsz
    eff_output_height = args.output_height
    eff_crf = args.crf
    eff_max_bitrate = args.max_bitrate
    eff_analysis_max_w = 960

    if args.fast:
        eff_analysis_max_w = 640
        if not _was_passed("--analysis-fps"):
            eff_analysis_fps = 8.0
        if not _was_passed("--imgsz"):
            eff_imgsz = 480
        if not _was_passed("--output-height"):
            eff_output_height = 540
        if not _was_passed("--crf"):
            eff_crf = 32
        if not _was_passed("--max-bitrate"):
            eff_max_bitrate = "2M"
        logger.info(
            "Fast mode enabled: analysis %.0f fps @ %dpx (imgsz=%d), export %dp @ max %s (CRF/CQ=%s).",
            eff_analysis_fps,
            eff_analysis_max_w,
            eff_imgsz,
            eff_output_height,
            eff_max_bitrate,
            eff_crf,
        )

    config = TrackerConfig(
        model_name=args.model,
        device=args.device,
        imgsz=eff_imgsz,
        conf_threshold=args.conf,
        analysis_fps=eff_analysis_fps,
        analysis_max_width=eff_analysis_max_w,
        rotate_mode=args.rotate,
        roi=roi_cfg,
        pair_window=args.pair_window,
        switch_duration=args.switch_duration,
        switch_margin=args.switch_margin,
        padding=args.padding,
        aspect_ratio_str=args.ratio,
        output_height=eff_output_height,
        smooth_method=args.smooth_method,
        smooth_window=args.smooth_window,
        max_pan_speed=args.max_pan_speed,
        max_zoom_speed=args.max_zoom_speed,
        highlight_threshold=args.threshold,
        highlight_sustain_threshold=args.sustain_threshold,
        highlight_buffer=args.buffer,
        highlight_min_duration=args.min_highlight,
        highlight_merge_gap=args.merge_gap,
        skip_warmup=not args.no_skip_warmup,
        use_audio_peaks=not args.no_audio_peaks,
        output_dir=output_dir,
        start_sec=args.start,
        duration_sec=args.duration,
        export_full=export_full,
        export_highlights=export_highlights,
        export_clips=export_clips,
        no_crop=args.no_crop,
        use_cache=args.use_cache,
        from_timestamps=args.from_timestamps,
        extra_before=args.extra_before,
        extra_after=args.extra_after,
        clip_offset=args.clip_offset,
        debug_mode=args.debug,
        encoder=args.encoder,
        crf=eff_crf,
        max_bitrate=eff_max_bitrate,
        fast_mode=args.fast,
    )

    if config.from_timestamps is not None:
        device, has_cuda, encoder = "cpu", False, "copy"
        device_label = "CPU"
        logger.info("Direct cut mode (--from-timestamps, FFmpeg -c copy) | Queued videos: %d", len(queue))
    else:
        device, has_cuda = resolve_device(config.device)
        device_label = format_device_label(device, has_cuda)
        encoder = "copy" if (config.no_crop and not config.export_full and not config.debug_mode) else detect_video_encoder(config.encoder, has_cuda)
        logger.info("Selected FFmpeg encoder: %s | Queued videos: %d", encoder, len(queue))

    ui.header(
        device_label=device_label,
        encoder=encoder,
        queue_len=len(queue),
        fast_mode=config.fast_mode,
        from_timestamps=config.from_timestamps is not None,
    )

    failures = 0
    for bout_idx, video in enumerate(queue, start=1):
        try:
            process_single_video(
                video=video,
                base_dir=base_dir,
                config=config,
                state_manager=state_manager,
                device=device,
                has_cuda=has_cuda,
                encoder=encoder,
                ui=ui,
                bout_index=bout_idx,
                bout_total=len(queue),
            )
        except KeyboardInterrupt:
            ui.clear_progress_line()
            logger.warning("Towel thrown — interrupted by user.")
            return 130
        except Exception as exc:
            ui.clear_progress_line()
            failures += 1
            logger.exception("Processing failed for '%s': %s", video.path.name, exc)

    if failures > 0:
        logger.error("Completed with %d error(s).", failures)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
