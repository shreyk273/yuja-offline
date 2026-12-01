"""Everything that touches ffmpeg.

Uses the ``ffmpeg`` on PATH if there is one, otherwise the copy bundled with the
``imageio-ffmpeg`` wheel, so nothing has to be installed with Homebrew. ffprobe
is not needed: :func:`probe` reads ``ffmpeg -i`` output.
"""

from __future__ import annotations

import functools
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .errors import MediaError


@functools.cache
def ffmpeg() -> str:
    if path := shutil.which("ffmpeg"):
        return path
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:  # pragma: no cover - only without both
        raise MediaError("ffmpeg is missing. Reinstall yuja-offline (it bundles ffmpeg).") from e


def run(args: list[str], what: str) -> subprocess.CompletedProcess:
    """Run ffmpeg; on failure raise MediaError with ffmpeg's own last words."""
    try:
        cp = subprocess.run([ffmpeg(), "-nostdin", "-hide_banner", *args], capture_output=True, text=True,
                            errors="replace")
    except OSError as e:
        raise MediaError(f"Couldn't start ffmpeg to {what}: {e}") from e
    if cp.returncode != 0:
        tail = " | ".join(cp.stderr.strip().splitlines()[-3:])
        raise MediaError(f"ffmpeg failed to {what}: {tail}")
    return cp


@dataclass(frozen=True)
class Info:
    duration: float  # seconds, 0.0 if unknown
    video: int  # number of video streams (cover art excluded)
    audio: int


_DURATION = re.compile(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)")
_STREAM = re.compile(r"^\s*Stream #\d+:\d+.*?: (Video|Audio): (.*)$", re.M)


def probe(path: Path) -> Info:
    cp = subprocess.run([ffmpeg(), "-nostdin", "-hide_banner", "-i", str(path)], capture_output=True, text=True,
                        errors="replace")
    err = cp.stderr
    if "Invalid data found" in err or "No such file" in err:
        raise MediaError(f"Can't read {path.name}: it is missing or not a media file.")
    m = _DURATION.search(err)
    duration = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0
    streams = _STREAM.findall(err)
    video = sum(1 for kind, desc in streams if kind == "Video" and "attached pic" not in desc)
    audio = sum(1 for kind, _ in streams if kind == "Audio")
    return Info(duration, video, audio)


@dataclass(frozen=True)
class Input:
    path: Path
    offset_ms: int  # how late this stream started relative to the recording
    label: str  # "Lecture audio", "Angle 1", ...


def mux(inputs: list[Input], out: Path, audio_from: int | None = None) -> Path:
    """Combine audio + every video angle into one file without re-encoding.

    Each input is delayed by its offset so slides, faces and voice line up. Extra
    angles become extra video tracks (VLC/IINA: Video > Video Track). The audio
    comes from input ``audio_from`` (default: the first input that has audio).
    """
    if not inputs:
        raise MediaError("Nothing to save: YuJa returned no streams.")
    base = min(i.offset_ms for i in inputs)
    infos = [probe(i.path) for i in inputs]
    args: list[str] = ["-y"]
    for i in inputs:
        delay = (i.offset_ms - base) / 1000
        if delay > 0:
            args += ["-itsoffset", f"{delay:.3f}"]
        args += ["-i", str(i.path)]
    maps: list[str] = []
    meta: list[str] = []
    n_video = 0
    has_audio = False
    for n, (i, info) in enumerate(zip(inputs, infos)):
        if info.video:
            maps += ["-map", f"{n}:v:0"]
            meta += [f"-metadata:s:v:{n_video}", f"title={i.label}"]
            if n_video:
                meta += [f"-disposition:v:{n_video}", "0"]
            n_video += 1
        if info.audio and not has_audio and (audio_from is None or audio_from == n):
            maps += ["-map", f"{n}:a:0"]
            meta += ["-metadata:s:a:0", "title=Lecture audio", "-metadata:s:a:0", "language=eng"]
            has_audio = True
    if not maps:
        raise MediaError("The downloaded streams contain neither audio nor video.")
    tmp = out.with_name(out.stem + ".partial" + out.suffix)
    run(args + maps + ["-c:v", "copy", "-c:a", "copy"] + meta + ["-movflags", "+faststart", str(tmp)],
        f"save {out.name}")
    tmp.replace(out)
    return out


def embed_subtitles(media_file: Path, srt: Path) -> None:
    """Add (or replace) the transcript as a soft subtitle track, keeping every other stream."""
    tmp = media_file.with_name(media_file.stem + ".partial" + media_file.suffix)
    run(["-y", "-i", str(media_file), "-i", str(srt), "-map", "0", "-map", "-0:s", "-map", "1:0", "-c", "copy",
         "-c:s", "mov_text", "-metadata:s:s:0", "language=eng", "-metadata:s:s:0", "title=Transcript",
         "-movflags", "+faststart", str(tmp)], f"add subtitles to {media_file.name}")
    tmp.replace(media_file)


def to_asr_wav(src: Path, dest: Path) -> Path:
    """16 kHz mono WAV of ``src``'s first audio track, on the file's own timeline.

    If the audio track starts late (YuJa stream offsets), the gap is padded with silence so
    word timestamps line up with the video. Gentle loudness normalisation helps quiet mics.
    """
    if dest.exists() and dest.stat().st_size > 44:
        return dest
    tmp = dest.with_name(dest.stem + ".partial.wav")
    run(["-y", "-i", str(src), "-map", "0:a:0", "-af",
         "aresample=async=1:first_pts=0,highpass=f=60,dynaudnorm=f=250:g=15", "-ac", "1", "-ar", "16000",
         "-c:a", "pcm_s16le", str(tmp)], f"prepare audio from {src.name}")
    tmp.replace(dest)
    return dest


_MAX_VOLUME = re.compile(r"max_volume: (-?[\d.]+|-inf) dB")


def is_silent(src: Path, duration: float, threshold_db: float = -50.0) -> bool:
    """True for a recording of an empty room (e.g. a cancelled class the recorder still captured).

    Samples five 30 s windows; speech peaks above about -20 dB, a dead mic sits near -60 dB.
    """
    if duration <= 0:
        return False
    for frac in (0.1, 0.3, 0.5, 0.7, 0.9):
        start = max(0.0, duration * frac - 15)
        cp = subprocess.run([ffmpeg(), "-nostdin", "-hide_banner", "-ss", f"{start:.1f}", "-t", "30", "-i", str(src),
                             "-vn", "-af", "volumedetect", "-f", "null", "-"], capture_output=True, text=True,
                            errors="replace")
        m = _MAX_VOLUME.search(cp.stderr)
        if m is None or (m[1] != "-inf" and float(m[1]) >= threshold_db):
            return False  # loud enough (or unmeasurable): treat as a real lecture
    return True


def frames(video: Path, out_dir: Path, every: float, stream: int = 0) -> list[tuple[float, Path]]:
    """One frame per ``every`` seconds from video track ``stream``.

    Decodes keyframes only, which is fast for lecture captures (a keyframe every ~2 s);
    files with sparse keyframes get a full decode so no slide is missed.
    """
    def grab(fast: bool) -> list[tuple[float, Path]]:
        for old in out_dir.glob("*.jpg"):
            old.unlink()
        run((["-skip_frame", "nokey"] if fast else []) + [
            "-i", str(video), "-map", f"0:v:{stream}", "-vf", f"fps=1/{every:g},scale=1600:-2",
            "-fps_mode", "cfr", "-q:v", "3", str(out_dir / "%06d.jpg")], f"read frames from {video.name}")
        return [((int(p.stem) - 1) * every, p) for p in sorted(out_dir.glob("*.jpg"))]

    shots = grab(fast=True)
    expected = probe(video).duration / every
    return shots if len(shots) >= 0.5 * expected else grab(fast=False)


def frame_at(video: Path, t: float, dest: Path, stream: int = 0) -> Path | None:
    cp = subprocess.run([ffmpeg(), "-nostdin", "-hide_banner", "-y", "-ss", f"{t:.1f}", "-i", str(video),
                         "-map", f"0:v:{stream}", "-frames:v", "1", "-vf", "scale=1600:-2", str(dest)],
                        capture_output=True)
    return dest if cp.returncode == 0 and dest.exists() else None
