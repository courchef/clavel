"""Directory scanning and persistent state management for processed videos."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi"}
IGNORED_DIR_NAMES = {"output", ".venv", "venv", ".git", "__pycache__", "clavel"}
GENERATED_SUFFIXES = ("_full", "_highlights", "_debug")


@dataclass
class DiscoveredVideo:
    """Represents a video candidate discovered during scanning."""

    path: Path
    key: str
    size: int
    mtime: float
    already_processed: bool
    state_entry: Optional[dict] = None

    @property
    def size_human(self) -> str:
        size = float(self.size)
        for unit in ("B", "KB", "MB", "GB", "TB"):
            if size < 1024.0:
                return f"{size:.2f} {unit}"
            size /= 1024.0
        return f"{size:.2f} PB"


class ProcessedStateManager:
    """Manages `.processed_videos.json` with atomic updates."""

    def __init__(self, state_path: Path) -> None:
        self.state_path = state_path.resolve()
        self._data: dict = {"version": 1, "videos": {}}
        self.load()

    def load(self) -> None:
        """Load state file if it exists; start empty on missing or invalid file."""
        if not self.state_path.exists():
            self._data = {"version": 1, "videos": {}}
            return
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("videos"), dict):
                self._data = raw
            elif isinstance(raw, dict):
                # Support flat dictionary fallback if externally edited
                self._data = {"version": 1, "videos": raw}
            else:
                self._data = {"version": 1, "videos": {}}
        except (OSError, json.JSONDecodeError):
            self._data = {"version": 1, "videos": {}}

    def _save_atomic(self) -> None:
        """Atomically persist the state JSON to avoid partial/corrupted files."""
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.state_path.parent),
            prefix=".processed_videos_",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self._data, fh, indent=2, ensure_ascii=False)
                fh.write("\n")
            os.replace(tmp_name, self.state_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    @staticmethod
    def video_key(video_path: Path, base_dir: Path) -> str:
        """Return canonical relative key for a video path."""
        resolved = video_path.resolve()
        base = base_dir.resolve()
        try:
            return resolved.relative_to(base).as_posix()
        except ValueError:
            return resolved.name

    def get_entry(self, key: str) -> Optional[dict]:
        return self._data.get("videos", {}).get(key)

    def is_processed(self, key: str) -> bool:
        entry = self.get_entry(key)
        return bool(entry and entry.get("status") == "completed")

    def mark_processed(
        self,
        video_path: Path,
        base_dir: Path,
        outputs: list[Path],
        status: str = "completed",
        extra: Optional[dict] = None,
    ) -> dict:
        """Record a successfully exported video in `.processed_videos.json`."""
        stat = video_path.stat()
        key = self.video_key(video_path, base_dir)
        now_iso = datetime.now(timezone.utc).isoformat()
        mtime_iso = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()

        rel_outputs: list[str] = []
        base = base_dir.resolve()
        for out in outputs:
            try:
                rel_outputs.append(out.resolve().relative_to(base).as_posix())
            except ValueError:
                rel_outputs.append(str(out))

        entry = {
            "name": video_path.name,
            "path": key,
            "size": int(stat.st_size),
            "mtime": float(stat.st_mtime),
            "mtime_iso": mtime_iso,
            "status": status,
            "processed_at": now_iso,
            "outputs": rel_outputs,
        }
        if extra:
            entry.update(extra)
        self._data.setdefault("videos", {})[key] = entry
        self._save_atomic()
        return entry


def is_generated_video(path: Path, output_dir: Path) -> bool:
    """Return True if path resides inside output_dir or looks like a generated output."""
    resolved = path.resolve()
    out_resolved = output_dir.resolve()
    try:
        resolved.relative_to(out_resolved)
        return True
    except ValueError:
        pass

    stem_lower = path.stem.lower()
    if any(stem_lower.endswith(suffix) for suffix in GENERATED_SUFFIXES):
        return True
    if stem_lower.startswith("clip_") and path.parent.name.lower() == "clips":
        return True
    return False


def discover_videos(
    base_dir: Path,
    output_dir: Path,
    state_manager: ProcessedStateManager,
    explicit_files: Optional[list[str]] = None,
) -> list[DiscoveredVideo]:
    """Scan current directory (or validate explicit target files) for input videos."""
    base_resolved = base_dir.resolve()
    out_resolved = output_dir.resolve()
    candidates: list[Path] = []

    if explicit_files:
        for item in explicit_files:
            p = Path(item)
            if not p.is_absolute():
                p = (base_resolved / p).resolve()
            if not p.exists():
                raise FileNotFoundError(f"Video file not found: {item}")
            if not p.is_file():
                raise ValueError(f"Specified path is not a file: {item}")
            if p.suffix.lower() not in VIDEO_EXTENSIONS:
                raise ValueError(
                    f"Unsupported video extension for '{p.name}'. "
                    f"Supported extensions: {', '.join(sorted(VIDEO_EXTENSIONS))}"
                )
            candidates.append(p)
    else:
        for entry in sorted(base_resolved.iterdir(), key=lambda x: x.name.lower()):
            if entry.name.startswith("."):
                continue
            if entry.is_dir():
                # Explicitly ignore output/ and internal folders (we scan top-level videos)
                continue
            if not entry.is_file():
                continue
            if entry.suffix.lower() not in VIDEO_EXTENSIONS:
                continue
            if is_generated_video(entry, out_resolved):
                continue
            candidates.append(entry)

    discovered: list[DiscoveredVideo] = []
    for path in candidates:
        stat = path.stat()
        key = state_manager.video_key(path, base_resolved)
        entry = state_manager.get_entry(key)
        discovered.append(
            DiscoveredVideo(
                path=path,
                key=key,
                size=int(stat.st_size),
                mtime=float(stat.st_mtime),
                already_processed=state_manager.is_processed(key),
                state_entry=entry,
            )
        )
    return discovered
