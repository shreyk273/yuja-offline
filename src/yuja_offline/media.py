"""ffmpeg helpers: merge YuJa's separate streams into one file, prep audio for ASR."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


def require_ffmpeg() -> None:
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is required:  brew install ffmpeg")


def probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return json.loads(out)


def has_audio(path: Path) -> bool:
    return any(s.get("codec_type") == "audio" for s in probe(path).get("streams", []))


@dataclass
class Input:
    path: Path
    offset_ms: int
    label: str  # e.g. "Mic", "Angle 1"


def mux(inputs: list[Input], out: Path, subtitles: Path | None = None) -> Path:
    """Combine audio + every video angle into one MP4 without re-encoding.

    Each YuJa stream reports how many ms after the recording start it began; we
    delay each input by that amount so lips and slides line up with the audio.
    Extra camera/screen angles become extra video tracks (switch them in VLC/IINA
    via Video > Video Track). An optional SRT is embedded as a soft subtitle track.
    """
    tmp = out.with_name(out.stem + ".muxing" + out.suffix)
    cmd = ["ffmpeg", "-v", "error", "-y"]
    base = min(i.offset_ms for i in inputs)
    for i in inputs:
        delay = (i.offset_ms - base) / 1000
        if delay:
            cmd += ["-itsoffset", f"{delay:.3f}"]
        cmd += ["-i", str(i.path)]
    if subtitles:
        cmd += ["-i", str(subtitles)]

    maps, meta = [], []
    v_idx = a_idx = 0
    for n, i in enumerate(inputs):
        info = probe(i.path)
        kinds = {s["codec_type"] for s in info.get("streams", [])}
        if "video" in kinds:
            maps += ["-map", f"{n}:v:0"]
            meta += [f"-metadata:s:v:{v_idx}", f"title={i.label}"]
            if v_idx:
                meta += [f"-disposition:v:{v_idx}", "0"]
            v_idx += 1
        if "audio" in kinds and a_idx == 0:  # one audio track is enough
            maps += ["-map", f"{n}:a:0"]
            meta += ["-metadata:s:a:0", "title=Lecture audio", "-metadata:s:a:0", "language=eng"]
            a_idx += 1
    if subtitles:
        maps += ["-map", f"{len(inputs)}:0"]
        meta += ["-c:s", "mov_text", "-metadata:s:s:0", "language=eng", "-metadata:s:s:0", "title=Transcript"]

    cmd += maps + ["-c:v", "copy", "-c:a", "copy"] + meta + ["-movflags", "+faststart", str(tmp)]
    subprocess.run(cmd, check=True)
    tmp.replace(out)
    return out


def to_asr_wav(src: Path, dest: Path) -> Path:
    """16 kHz mono WAV with gentle loudness normalisation (helps quiet lecture mics)."""
    if dest.exists():
        return dest
    tmp = dest.with_name(dest.stem + ".part.wav")
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-i", str(src), "-vn",
            "-af", "highpass=f=60,dynaudnorm=f=250:g=15",
            "-ac", "1", "-ar", "16000", str(tmp),
        ],
        check=True,
    )
    tmp.replace(dest)
    return dest


def _max_volume_db(src: Path, start: float, seconds: float) -> float:
    r = subprocess.run(
        ["ffmpeg", "-hide_banner", "-ss", f"{start:.1f}", "-t", f"{seconds:.1f}", "-i", str(src),
         "-vn", "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    for line in r.stderr.splitlines():
        if "max_volume:" in line:
            return float(line.split("max_volume:")[1].split("dB")[0])
    return -91.0


def is_silent(src: Path, threshold_db: float = -50.0) -> bool:
    """True for recordings of an empty room (e.g. a cancelled class the recorder still captured).

    Samples five 30 s windows across the file; speech peaks are typically > -20 dB,
    a dead mic sits around -60 dB or lower.
    """
    duration = float(probe(src).get("format", {}).get("duration") or 0)
    if duration <= 0:
        return False
    points = [duration * f for f in (0.1, 0.3, 0.5, 0.7, 0.9)]
    return all(_max_volume_db(src, max(0, p - 15), 30) < threshold_db for p in points)
