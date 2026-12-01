"""The on-disk library: one folder per course, one set of files per lecture.

``<library>/<course>/.yuja-offline.json`` remembers, per YuJa video id, which file
stem the lecture was saved under and what has been done to it, so re-running a
command skips finished work and two lectures with the same title never collide.
"""

from __future__ import annotations

import json
import os
import re
from glob import escape as glob_escape
import tempfile
import unicodedata
from pathlib import Path

from . import markdown

STATE_FILE = ".yuja-offline.json"
WORK_DIR = ".streams"  # raw per-stream downloads, deleted when a lecture is finished
MAX_NAME_BYTES = 120  # leaves room for suffixes like ".words.json" under APFS's 255-byte limit
DIGEST_PART_CHARS = 450_000  # ~120k tokens: what a chat with a large context window takes in one go


def safe_name(text: str, fallback: str = "untitled", max_bytes: int = MAX_NAME_BYTES) -> str:
    """A file/folder name that is valid, visible and unambiguous on macOS (and elsewhere)."""
    s = unicodedata.normalize("NFC", text or "")
    s = "".join(" " if unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp") else c for c in s)
    s = re.sub(r"[/\\:*?\"<>|]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"^[\s.\-]+", "", s).strip()  # no hidden (".x") or option-like ("-x") names
    while len(s.encode()) > max_bytes:
        s = s[:-1]
    s = s.rstrip(" .")
    return s or fallback


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=path.suffix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def transcript_finished(e: dict) -> bool:
    """Transcribed, or nothing to transcribe (silent room, no audio track, no speech)."""
    return e.get("transcript") in ("done", "no-speech") or e.get("audio") in ("silent", "none") \
        or bool(e.get("transcribed") or e.get("silent"))  # older state files


class CourseFolder:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.mkdir(parents=True, exist_ok=True)
        self._state_path = path / STATE_FILE
        self.state: dict[str, dict] = self._load()

    def _load(self) -> dict[str, dict]:
        if not self._state_path.exists():
            return {}
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            # Corrupt (e.g. disk filled mid-write): keep a copy and start over; files on disk are untouched.
            self._state_path.replace(self._state_path.with_suffix(".json.broken"))
            return {}

    def _save(self) -> None:
        write_text_atomic(self._state_path, json.dumps(self.state, indent=1, ensure_ascii=False))

    # ---- per lecture -------------------------------------------------------
    def entry(self, video_pid: int) -> dict:
        self.state = self._load()  # always current, even if another job in this run updated the file
        return self.state.get(str(video_pid), {})

    def update(self, video_pid: int, **fields) -> None:
        """Read, merge, write: several jobs in one run may hold this folder, so never write a stale copy."""
        self.state = self._load()
        self.state.setdefault(str(video_pid), {}).update(fields)
        self._save()

    def name(self, video_pid: int, title: str, date: str) -> str:
        """File name (without extension) for a lecture: stable across runs and unique per video."""
        e = self.entry(video_pid)
        known = e.get("stem") or (Path(e["media"]).stem if e.get("media") else None)  # older state files
        if known:
            if not e.get("stem"):
                self.update(video_pid, stem=known)
            return known
        base = safe_name(title if date and date in title else f"{date} {title}".strip())
        taken = {str(e.get("stem", "")).casefold() for k, e in self.state.items() if k != str(video_pid)}
        clash = base.casefold() in taken or any(
            p.name.casefold().startswith(base.casefold() + ".") for p in self.path.iterdir())
        tag = f" [{video_pid}]"  # reserve room for it: a cut-off tag would collide again
        name = safe_name(base, max_bytes=MAX_NAME_BYTES - len(tag.encode())) + tag if clash else base
        self.update(video_pid, stem=name, title=title)
        return name

    def file(self, name: str, ext: str) -> Path:
        """``<folder>/<name><ext>``. Never Path.with_suffix: titles often contain dots ("Lecture 3.1")."""
        return self.path / f"{name}{ext}"

    def work_dir(self, video_pid: int) -> Path:
        return self.path / WORK_DIR / str(video_pid)

    def done(self, video_pid: int, want_video: bool, want_transcript: bool) -> bool:
        """Is everything that was asked for already on disk?"""
        e = self.entry(video_pid)
        if e.get("not_video"):
            return True
        media = e.get("media")
        if not media or not (self.path / media).exists():
            return False
        if want_video and not e.get("has_video", str(media).endswith(".mp4")) and e.get("video_offered", True):
            return False  # only the audio was saved before (and YuJa does have video)
        return not want_transcript or transcript_finished(e)

    # ---- course digest -----------------------------------------------------
    def write_digest(self, heading: str) -> list[Path]:
        """Every transcript of the course in posting order, split into parts an AI chat can take whole."""
        self.state = self._load()
        lectures = []
        for e in sorted(self.state.values(), key=lambda e: e.get("posted", "")):
            stem = e.get("stem") or (Path(e["media"]).stem if e.get("media") else "")  # older entries: no stem
            md = self.path / f"{stem}.md"
            if stem and transcript_finished(e) and md.exists():
                lectures.append((stem, md.read_text(encoding="utf-8")))
        base = f"_All lectures - {safe_name(heading)}"
        for old in self.path.glob(f"{glob_escape(base)}*.md"):
            old.unlink()
        parts: list[list[tuple[str, str]]] = []
        for lec in lectures:
            if not parts or sum(len(t) for _, t in parts[-1]) + len(lec[1]) > DIGEST_PART_CHARS:
                parts.append([])
            parts[-1].append(lec)
        out = []
        for n, part in enumerate(parts, 1):
            name = base if len(parts) == 1 else f"{base} (part {n} of {len(parts)})"
            dest = self.path / f"{name}.md"
            write_text_atomic(dest, markdown.course_digest(heading if len(parts) == 1 else
                                                           f"{heading} (part {n} of {len(parts)})", part))
            out.append(dest)
        return out
