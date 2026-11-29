"""Clean boxing-themed terminal UI, progress bars, and verbosity control for clavel."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Optional


def format_duration(seconds: float) -> str:
    """Format duration as MM:SS or HH:MM:SS."""
    total = max(0, int(round(seconds)))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def format_elapsed(seconds: float) -> str:
    """Format short elapsed timings cleanly (e.g. '4.2s' or '01:42')."""
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    return format_duration(seconds)


def rel_path(path: Path, base_dir: Path) -> str:
    """Display path relative to base_dir when inside it, otherwise as-is."""
    try:
        return path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return str(path)


class _ClearingStreamHandler(logging.StreamHandler):
    """Logging handler that clears any active TTY progress bar before writing."""

    def __init__(self, ui: "ConsoleUI") -> None:
        super().__init__(stream=sys.stderr)
        self._ui = ui

    def emit(self, record: logging.LogRecord) -> None:
        self._ui.clear_progress_line()
        super().emit(record)


class ProgressTracker:
    """Context manager for an in-place TTY progress bar with ETA."""

    def __init__(self, ui: "ConsoleUI", label: str, width: int = 20) -> None:
        self._ui = ui
        self._label = label
        self._width = width
        self._start = time.monotonic()
        self._last_draw = 0.0
        self._finished = False

    def __enter__(self) -> "ProgressTracker":
        self._start = time.monotonic()
        if self._ui.active_progress:
            self._draw(0.0, force=True)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if not self._finished:
            self._ui.clear_progress_line()

    @property
    def elapsed(self) -> float:
        return max(0.0, time.monotonic() - self._start)

    def update(self, fraction: float, detail: str = "") -> None:
        if not self._ui.active_progress:
            return
        self._draw(fraction, detail=detail, force=False)

    def _draw(self, fraction: float, detail: str = "", force: bool = False) -> None:
        now = time.monotonic()
        frac = min(1.0, max(0.0, float(fraction)))
        if not force and (now - self._last_draw) < 0.10 and frac < 1.0:
            return
        self._last_draw = now

        filled = int(round(self._width * frac))
        bar = "█" * filled + "░" * (self._width - filled)
        pct = int(round(frac * 100))

        eta_txt = ""
        elapsed = now - self._start
        if 0.03 <= frac < 1.0 and elapsed >= 0.4:
            eta_sec = elapsed * (1.0 - frac) / frac
            eta_txt = f"  ETA {format_duration(eta_sec)}"

        extra = f"  {detail}" if detail else ""
        line = f"  {self._label:<18} [{bar}] {pct:3d}%{extra}{eta_txt}"
        self._ui._write_progress_line(line)

    def finish(self, done_text: str) -> None:
        self._finished = True
        self._ui.clear_progress_line()
        self._ui.step_done(done_text)


class ConsoleUI:
    """Controls CLI output verbosity and boxing-themed phase summaries."""

    def __init__(self, verbose: bool = False, quiet: bool = False) -> None:
        self.verbose = bool(verbose)
        self.quiet = bool(quiet) and not self.verbose
        self.is_tty = bool(getattr(sys.stdout, "isatty", lambda: False)())
        self._progress_len = 0

    @property
    def show_summary(self) -> bool:
        return not self.verbose and not self.quiet

    @property
    def active_progress(self) -> bool:
        return self.show_summary and self.is_tty

    def configure_logging(self) -> None:
        """Configure root logging cleanly for default, --verbose, or --quiet mode."""
        root = logging.getLogger()
        for h in list(root.handlers):
            root.removeHandler(h)

        if self.verbose:
            handler = logging.StreamHandler(stream=sys.stderr)
            handler.setFormatter(
                logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
            )
            root.setLevel(logging.DEBUG)
            root.addHandler(handler)
        else:
            handler = _ClearingStreamHandler(self)
            handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
            root.setLevel(logging.WARNING)
            root.addHandler(handler)
            # Keep third-party libraries silent unless --verbose
            for noisy in ("ultralytics", "urllib3", "matplotlib"):
                logging.getLogger(noisy).setLevel(logging.ERROR)

    def _write_progress_line(self, line: str) -> None:
        pad = max(0, self._progress_len - len(line))
        sys.stdout.write(f"\r{line}{' ' * pad}")
        sys.stdout.flush()
        self._progress_len = len(line)

    def clear_progress_line(self) -> None:
        if self._progress_len > 0:
            sys.stdout.write(f"\r{' ' * self._progress_len}\r")
            sys.stdout.flush()
            self._progress_len = 0

    def print_line(self, text: str = "") -> None:
        if not self.show_summary:
            return
        self.clear_progress_line()
        print(text, flush=True)

    def header(
        self,
        device_label: str,
        encoder: str,
        queue_len: int,
        fast_mode: bool = False,
        from_timestamps: bool = False,
    ) -> None:
        if not self.show_summary:
            return
        bouts = f"{queue_len} bout" if queue_len == 1 else f"{queue_len} bouts"
        parts = ["clavel"]
        if from_timestamps:
            parts.append("direct cut (-c copy)")
        else:
            parts.append(device_label)
            parts.append(encoder)
        if fast_mode:
            parts.append("fast preview (540p, state not saved)")
        parts.append(bouts)
        self.print_line("  •  ".join(parts))

    def bout_header(
        self,
        index: int,
        total: int,
        filename: str,
        width: int,
        height: int,
        fps: float,
        duration: float,
        excerpt: Optional[tuple[float, float]] = None,
    ) -> None:
        if not self.show_summary:
            return
        dur_str = format_duration(duration)
        if excerpt is not None:
            span = f"{dur_str} -> excerpt {int(excerpt[0])}s-{int(excerpt[1])}s"
        else:
            span = dur_str
        self.print_line(f"\n[Bout {index}/{total}] {filename}  ({width}x{height} @ {fps:.2f}fps, {span})")

    def multicam_bout_header(
        self,
        index: int,
        total: int,
        session_name: str,
        montage_style: str,
        fps: float,
        duration: float,
        overlap_duration: float,
        camera_lines: list[str],
        excerpt: Optional[tuple[float, float]] = None,
    ) -> None:
        if not self.show_summary:
            return
        dur_str = format_duration(duration)
        if excerpt is not None:
            span = f"{dur_str} -> excerpt {int(excerpt[0])}s-{int(excerpt[1])}s"
        else:
            span = dur_str
        ov_str = format_duration(overlap_duration)
        self.print_line(
            f"\n[Bout {index}/{total}] {len(camera_lines)}-CAM MONTAGE: {session_name}  "
            f"({montage_style}, {fps:.2f}fps, {span}, overlap {ov_str})"
        )
        for line in camera_lines:
            self.print_line(f"    • {line}")

    def step_done(self, text: str) -> None:
        self.print_line(f"  ✓ {text}")

    def progress(self, label: str) -> ProgressTracker:
        return ProgressTracker(self, label=label)

    def final_bell(self, elapsed_sec: float) -> None:
        self.print_line(f"  Final bell in {format_duration(elapsed_sec)}")

    def no_bouts_pending(self) -> None:
        self.print_line("Fight card clear: no pending bouts (use --force to reprocess).")
