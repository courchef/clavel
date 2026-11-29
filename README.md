# clavel

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/courchef/clavel/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![YOLO11-Pose](https://img.shields.io/badge/YOLO11-Pose%20%2B%20ByteTrack-00FFFF.svg)](https://github.com/ultralytics/ultralytics)

Linux Python CLI tool that analyzes boxing sparring footage, dynamically tracks the **two active fighters** (ignoring coaches, waiting boxers, and handling ring rotations), outputs a smoothly cropped video, and optionally extracts high-intensity **highlights**.

## Key Features

- **Directory scanning & state tracking (`.processed_videos.json`)**: Scans `.mp4`, `.mov`, `.mkv`, and `.avi` files, ignores `output/` and generated files, and only marks a video as completed after full FFmpeg export succeeds.
- **Multi-person tracking & rotation handling**: Runs **YOLO11-Pose** + **ByteTrack** to score candidate pairs inside the ring over a sliding window (relative wrist/elbow speed, mutual proximity, face-to-face alignment, mobility, and edge penalties). Configurable hysteresis prevents jitter during rotations, and interpolation bridges clinch occlusions.
- **Smooth dynamic framing**: Computes the active pair's union bounding box with configurable margin (`--padding`), fixed output aspect ratio (`16:9`, `9:16`, `4:3`, `1:1`), temporal smoothing (**Savitzky-Golay** or **EMA**), and capped pan/zoom speeds.
- **Automatic warmup skip & highlight detection**:
  - Automatically skips initial warmup and shadowboxing on both the full training export and highlights (via shared depth plane, glove reach, face-to-face alignment, guard posture, and group-shadowboxing detection).
  - Scores sparring intensity every `0.5 s` using active-pair motion, proximity, and log-compressed FFmpeg/SciPy glove-impact audio peaks, with dual-threshold hysteresis (`--threshold` / `--sustain-threshold`) and JSON/CSV timestamp reports.
- **Automatic orientation correction (`--rotate auto`)**: Respects MP4 rotation metadata and visually checks sample frames via YOLO11-Pose to auto-correct upside-down (`180°`) or sideways (`90°`/`270°`) recordings.
- **Zero-clap multi-camera montage (`--multicam`, `--montage`)**: Drop overlapping footage from mixed devices (iPhone, Android, GoPro, action cams) into the same folder. Pairs sessions via container timestamps (handling iPhone start vs. Android end times and GoPro local-time-as-UTC offsets), locks sync to millisecond precision + compensates quartz clock drift via 2-stage ambient audio correlation (no clap or cue required), and builds an auto-switching director montage (`switch`, default), side-by-side (`split`), or picture-in-picture (`pip`) with one continuous master audio track.
- **Hardware acceleration & fast workflows**:
  - Auto-uses CUDA/ROCm (PyTorch), NVIDIA NVDEC hardware decode/resize (`hevc_cuvid` / `h264_cuvid`), and NVENC encoding (`h264_nvenc` / `hevc_nvenc`), falling back cleanly to CPU / `libx264`.
  - VFR-safe CFR audio/video sync, `--fast` preview mode (~5 min for 35 min 4K), reusable analysis cache (`--use-cache`), and lossless stream-copy re-cutting (`--no-crop` / `--from-timestamps`).

---

## Installation

### Prerequisites
- Linux with **Python 3.10+** and **FFmpeg / ffprobe** in `PATH` (e.g. `sudo apt install ffmpeg`).
- *(Optional)* NVIDIA GPU (CUDA / NVDEC / NVENC) or AMD GPU (ROCm).

### Install from PyPI (recommended)

```bash
# With uv (isolated CLI install)
uv tool install clavel

# Or run directly without installing
uvx clavel --help

# With pipx or pip
pipx install clavel
```

### Install from source (editable CLI command)

```bash
git clone https://github.com/courchef/clavel.git
cd clavel

python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

> YOLO11-Pose weights (`yolo11n-pose.pt`, `yolo11s-pose.pt`) are downloaded automatically on first run.

Once installed, invoke `clavel` directly from your shell.

### Running / Testing from Source (Without Installing)

To run or test `clavel` directly from the cloned repository without installing the package (`pip install -e .`), install only the dependencies and invoke the module with `python -m clavel`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m clavel                 # check video status in the current directory
python -m clavel --help          # list all CLI options
python -m clavel run --fast      # run a fast 540p preview
```

You can also invoke it without activating the virtual environment:

```bash
.venv/bin/python -m clavel run --start 120 --duration 30 --fast
```

---

## Usage

### 1. Check directory status (default with no arguments)
Running without arguments (or with `status`) lists discovered videos and their processing status without starting analysis:

```bash
clavel
clavel status --dir ./sessions
```

### 2. Process videos (`run`)
Use **`run`** to start processing. By default, it exports the **dynamically cropped full training session** with initial warmup/shadowboxing automatically skipped, plus `timestamps.json` and `timestamps.csv` in `output/<video_name>/`:

```bash
# Full cropped training video (warmup skipped automatically)
clavel run

# Full video + highlights compilation
clavel run --full --highlights

# Highlights compilation + individual clips in vertical 9:16
clavel run sparring.mp4 --highlights --clips --ratio 9:16
```

### 3. Fast preview (`--fast`), excerpts, and diagnostic view (`--debug`)

```bash
# Fast 540p preview (~5 min on a 35 min 4K video with NVIDIA GPU)
clavel run sparring.mp4 --fast

# 30-second cropped excerpt (from 120s to 150s)
clavel run sparring.mp4 --start 120 --duration 30 --fast

# Annotated diagnostic clip (grey ignored, green active + skeletons, ROI, crop box, HUD)
clavel run sparring.mp4 --debug --start 60 --duration 30
```

### 4. Restrict detection to the ring (`--roi`)

```bash
# Normalized rectangle [0..1] (x1,y1,x2,y2)
clavel run sparring.mp4 --roi 0.10,0.15,0.90,0.95 --debug

# Perspective polygon (x1,y1,x2,y2,x3,y3,...)
clavel run sparring.mp4 --roi 0.05,0.15,0.75,0.15,0.95,0.98,0.05,0.98
```

### 5. Multi-camera montage (mixed iPhone / Android / GoPro — no clap needed)

Place two (or more) overlapping recordings of the same sparring session in the same folder and run `clavel` normally. `clavel` pairs overlapping sessions via metadata and fine-syncs them to millisecond precision (including clock-drift compensation) using ambient gym audio:

```bash
# Inspect detected multi-cam sessions in the folder
clavel

# Default: auto-switching director montage with one continuous master audio track
clavel run

# Side-by-side split-screen or Picture-in-Picture (reusing cached YOLO tracks)
clavel run --montage split --use-cache
clavel run --montage pip --use-cache

# Force pairing two specific files (e.g. stripped metadata) or disable auto-pairing
clavel run cam1.mp4 cam2.MOV --multicam on
clavel run --multicam off
```

### 6. Reuse cache (`--use-cache`), direct re-cut (`--from-timestamps`), and reprocess (`--force`)

```bash
# Final 1080p export reusing the saved YOLO cache
clavel run sparring.mp4 --full --highlights --use-cache

# Retune highlight thresholds on an already-cropped video without re-encoding (-c copy)
clavel run output/sparring/sparring_full.mp4 \
  --highlights --no-crop --use-cache --threshold 0.52 --sustain-threshold 0.35 --buffer 2.5

# Instant lossless re-cut from an existing timestamps.json
clavel run output/sparring/sparring_full.mp4 \
  --from-timestamps output/sparring/timestamps.json --no-crop --extra-before 4 --extra-after 2

# Reprocess videos already marked as completed
clavel run --force
```

---

## Building a Standalone Executable

To distribute `clavel` to machines without Python installed, bundle it with **PyInstaller** (`--onedir` is strongly recommended over `--onefile` for fast startup because PyTorch + CUDA libraries are large):

```bash
pip install pyinstaller
pyinstaller --onedir --name clavel --collect-all ultralytics clavel/__main__.py
# Binary output: dist/clavel/clavel
```

> Ensure `ffmpeg` and `ffprobe` are available in `PATH` (or bundle them with `--add-binary`).

---

## Project Structure

```text
.
├── clavel/
│   ├── __init__.py            # Package metadata & version
│   ├── __main__.py            # `python -m clavel` entry point
│   ├── cli.py                 # CLI parser (argparse) & pipeline orchestration
│   ├── console.py             # Boxing-themed terminal UI, progress bars & verbosity control
│   ├── config.py              # Dataclasses, --roi and --ratio parsers
│   ├── state.py               # Directory discovery & atomic .processed_videos.json
│   ├── tracker.py             # YOLO11-Pose + ByteTrack, pair scoring, orientation & cache
│   ├── framing.py             # Dynamic crop box, Savitzky-Golay / EMA, pan/zoom limits
│   ├── highlights.py          # 0.5s intensity scoring, warmup skip & JSON/CSV reports
│   ├── multicam.py            # Cross-device pairing, 2-stage audio sync, director & montage renderer
│   ├── video_io.py            # FFmpeg/ffprobe, CUVID NVDEC, NVENC/x264, stream copy, audio
│   └── debug_viz.py           # Annotated --debug renderer with skeletons & live HUD
├── requirements.txt
├── pyproject.toml
├── LICENSE
└── README.md
```

### Output Layout

```text
output/
└── <video_name>/
    ├── <video_name>_full.mp4                 # Cropped full session without warmup (default / --full)
    ├── <video_name>_fast_full.mp4            # Fast 540p preview (--fast)
    ├── <video_name>_highlights.mp4           # Highlights compilation (--highlights)
    ├── <video_name>_fast_highlights.mp4      # Fast 540p highlights (--fast --highlights)
    ├── <video_name>_debug.mp4                # Annotated diagnostic excerpt (--debug)
    ├── <video_name>_analysis_cache.pkl.gz    # Reusable YOLO tracking cache (--use-cache)
    ├── clips/                                # Individual highlight clips (--clips)
    ├── timestamps.json                       # Highlights, warmup_end_sec, and rotations
    └── timestamps.csv                        # Chronological event table
```

---

## CLI Options

### Basic Boxing Options

| Option | Default | Description |
| :--- | :--- | :--- |
| `--full` | *(default)* | Export dynamically cropped full session without initial warmup |
| `--highlights` | `False` | Export a compiled highlights video of intense exchanges |
| `--clips` | `False` | Save each highlight as an individual clip in `clips/` |
| `--no-skip-warmup` | `False` | Keep initial warmup and shadowboxing |
| `--fast` | `False` | Fast 540p preview (`8 fps`, `2M` max bitrate, fast GPU preset) |
| `--start` / `--duration` | `0.0` / `None` | Start time and duration (s) for excerpts and `--debug` (`30s` default for `--debug`) |
| `--ratio` / `--output-height` | `16:9` / `1080` | Output aspect ratio and target height (px) |
| `--force` | `False` | Reprocess videos already recorded in `.processed_videos.json` |

### Multi-Camera Montage Options

| Option | Default | Description |
| :--- | :--- | :--- |
| `--multicam` | `auto` | Multi-cam pairing: `auto` (metadata + audio verification), `on` (force combine), or `off` |
| `--montage` | `switch` | Montage layout: `switch` (auto-director cuts), `split` (side-by-side), or `pip` (picture-in-picture) |
| `--sync` | `auto` | Sync mode: `auto` (metadata + ambient audio fine-sync & drift), `audio`, or `metadata` |
| `--sync-offset` | `None` | Manual sync offset (s) for Cam 2 relative to Cam 1 (overrides auto sync) |
| `--min-shot-duration` | `4.0` | Minimum seconds on one angle before auto-switching (unless fighters are occluded) |
| `--max-shot-duration` | `18.0` | Max seconds on one angle before cutting for variety (`0` disables rhythm cuts) |
| `--audio-cam` | `None` | 1-based camera index for the continuous master audio track (`None` = auto) |

### Advanced Boxing Options (Auto-Tracking & Highlights)

| Option | Default | Description |
| :--- | :--- | :--- |
| `--padding` | `0.25` | Framing margin around the active pair (25% per side) |
| `--pair-window` / `--switch-duration` | `2.5` / `1.5` | Pair-scoring window and rotation hysteresis (s) |
| `--smooth-method` / `--smooth-window` | `savgol` / `1.5` | Camera smoothing filter (`savgol` or `ema`) and window (s) |
| `--max-pan-speed` / `--max-zoom-speed` | `0.35` / `0.25` | Max camera pan/zoom speeds |
| `--threshold` / `--sustain-threshold` | `0.55` / `70%` | High trigger and low sustain hysteresis thresholds `[0..1]` |
| `--buffer` / `--merge-gap` | `2.0` / `1.5` | Pre/post highlight padding and max merge gap (s) |
| `--no-audio-peaks` | `False` | Disable audio glove-impact peak detection |

### Advanced Technical Options (AI, ROI, Debug, Encoding & Paths)

| Option | Default | Description |
| :--- | :--- | :--- |
| `--debug` | `False` | Annotated diagnostic clip with skeletons, ROI, and live HUD (uses `--start`/`--duration`, 30s default) |
| `--model` / `--device` | `yolo11n-pose.pt` / `auto` | YOLO11-Pose weights and compute device (`auto`, `cuda`, `cpu`) |
| `--roi` / `--rotate` | `None` / `auto` | Ring ROI rectangle/polygon and clockwise orientation correction |
| `--encoder` / `--crf` / `--max-bitrate` | `auto` / auto / `6M` | FFmpeg encoder (`h264_nvenc`, `hevc_nvenc`, `libx264`, `libx265`) and quality/bitrate |
| `--use-cache` / `--no-crop` / `--from-timestamps` | `False` / `None` | Reuse YOLO cache or lossless `-c copy` cutting |
| `--dir` / `--output-dir` / `--state-file` | `.` / `output` / `.processed_videos.json` | Input/output directories and processed-state JSON file |
| `-v` (`--verbose`) / `-q` (`--quiet`) | `False` | Detailed timestamped debug logs / warnings & errors only |

---

## Contributing

Contributions, bug reports, and feature requests are welcome! See [CONTRIBUTING.md](https://github.com/courchef/clavel/blob/main/CONTRIBUTING.md).

## License

This project is licensed under the **MIT License**. See [LICENSE](https://github.com/courchef/clavel/blob/main/LICENSE) for details.
