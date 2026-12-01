"""Qwen3-ASR on Apple Silicon (MLX) with self-repair.

One pass over the whole lecture with the context hint, then every chunk that
looks wrong (echoed context, looping, cut off by the token limit) and every
stretch of dropped speech is decoded again *without* the hint and spliced back
in. See :mod:`yuja_offline.asr_guard` for the detection rules.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from . import asr_guard as guard
from .captions import Word
from .errors import TranscriptionUnavailable
from .transcribe import ProgressFn, restore_punctuation

MODEL = "Qwen/Qwen3-ASR-1.7B"
SMALL = "Qwen/Qwen3-ASR-0.6B"  # also the speculative-decoding draft: identical output, ~20% faster
ALIGNER = "Qwen/Qwen3-ForcedAligner-0.6B"
SAMPLE_RATE = 16_000


def _plan() -> tuple[str, str | None, tuple[str, ...], float]:
    """(model, draft, files to download, download GB) for this Mac's memory.

    16 GB+: the 1.7B model with the 0.6B as draft (best accuracy). 8 GB Macs can't hold that
    (6.5 GB+ resident), so they use the 0.6B alone.
    """
    if _ram_gb() > 12:
        return MODEL, SMALL, (MODEL, SMALL, ALIGNER), 8.4
    return SMALL, None, (SMALL, ALIGNER), 3.7


def _ram_gb() -> float:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30


def _complete(repo: Path) -> bool:
    """All weight files of a cached model are present (an interrupted download leaves some missing)."""
    if any(repo.glob("blobs/*.incomplete")):
        return False
    for snap in repo.glob("snapshots/*"):
        index = snap / "model.safetensors.index.json"
        if index.exists():
            try:
                shards = set(json.loads(index.read_text())["weight_map"].values())
            except (OSError, ValueError, KeyError):
                return False
            if shards and all((snap / f).exists() for f in shards):
                return True
        elif any(snap.glob("*.safetensors")):
            return True
    return False


def _ensure_models(files: tuple[str, ...], size_gb: float) -> None:
    """Explain (and check disk space for) the one-time model download."""
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    missing = [m for m in files if not _complete(hub / f"models--{m.replace('/', '--')}")]
    if not missing:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")  # cached: don't contact huggingface.co at all
        return
    hub.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(hub).free / 1e9
    if free < size_gb + 2:
        raise TranscriptionUnavailable(f"The speech models need about {size_gb + 2:.0f} GB of free disk space "
                                       f"(only {free:.0f} GB free). Free some space, or use --no-transcribe.")
    from . import ui

    ui.info(f"  first transcription: downloading the speech models (about {size_gb:.0f} GB, one time only)…")


def read_wav(path: Path):
    """16 kHz mono 16-bit WAV (as written by media.to_asr_wav) -> float32 samples."""
    import wave

    import numpy as np

    with wave.open(str(path), "rb") as f:
        if f.getframerate() != SAMPLE_RATE or f.getnchannels() != 1 or f.getsampwidth() != 2:
            raise ValueError(f"{path.name}: expected 16 kHz mono 16-bit WAV")
        pcm = f.readframes(f.getnframes())
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def _words(result, offset: float = 0.0) -> list[Word]:
    aligned = [Word(float(s["start"]) + offset, float(s["end"]) + offset, str(s["text"]).strip())
               for s in (result.segments or [])]
    return restore_punctuation(aligned, result.text or "")


def transcribe(wav: Path, context: str, on_progress: ProgressFn | None = None) -> tuple[list[Word], dict]:
    from mlx_qwen3_asr import ForcedAligner, Session

    model, draft, files, size_gb = _plan()
    _ensure_models(files, size_gb)
    audio = read_wav(wav)
    duration = len(audio) / SAMPLE_RATE
    session = Session(model)
    aligner = ForcedAligner(ALIGNER)
    echo = guard.Echo(context)

    def first_pass_progress(ev: dict) -> None:
        if on_progress and "progress" in ev:
            on_progress(0.92 * float(ev["progress"]))

    def decode(samples, ctx: str, progress=None):
        return session.transcribe(
            (samples, SAMPLE_RATE), draft_model=draft, context=ctx, language="English",
            return_timestamps=True, return_chunks=True, forced_aligner=aligner, on_progress=progress,
        )

    first = decode(audio, context, first_pass_progress)
    words = _words(first)

    db, floor = guard.speech_frames(audio, SAMPLE_RATE)
    chunks = first.chunks or []
    repairs: list[dict] = []

    def repair(region: guard.Region) -> None:
        nonlocal words
        if region.reason != "gap" and not guard.has_speech(db, floor, region.start, region.end):
            new = []  # echo/loop over silence: nothing was said, and re-decoding would invent something
        else:
            a, b = int(region.start * SAMPLE_RATE), int(region.end * SAMPLE_RATE)
            # Only an echo is caused by the hint; a stutter loop or a cut-off keeps it (better jargon),
            # falling back to no hint if the redo is still bad.
            hint = "" if region.reason == "echo" else context
            redo = decode(audio[a:b], hint)
            if hint and any(guard.suspicious(c.get("text", ""), c.get("finish_reason"), echo) for c in redo.chunks or []):
                hint, redo = "", decode(audio[a:b], "")
            new = guard.scrub(_words(redo, offset=region.start), guard.Echo(hint))
        before = sum(region.start <= w.start < region.end for w in words)
        words = guard.insert(words, region, new) if region.reason == "gap" else guard.splice(words, region, new)
        repairs.append({"start": round(region.start, 2), "end": round(region.end, 2), "reason": region.reason,
                        "words_before": before, "words_after": sum(region.start <= w.start < region.end for w in words)})

    # 1) chunks that went wrong (echoed the hint, looped, hit the token limit) are decoded again without the hint
    for c in chunks:
        if why := guard.suspicious(c.get("text", ""), c.get("finish_reason"), echo):
            repair(guard.Region(float(c["start"]), float(c["end"]), why))
    if on_progress:
        on_progress(0.95)
    # 2) then, on the repaired words: speech the decoder skipped (stopped on a repeated phrase, or dropped)
    gaps = [r for c in chunks if (r := guard.cut_short(float(c["start"]), float(c["end"]), c.get("finish_reason"),
                                                       words))]
    for region in sorted(gaps + guard.dropped_speech(words, db, floor, duration), key=lambda r: r.start):
        repair(region)

    words = guard.scrub(words, echo)  # last line of defence
    if on_progress:
        on_progress(1.0)
    return words, {"engine": "qwen3-asr-mlx", "model": model, "draft": draft, "context": context,
                   "repairs": repairs}
