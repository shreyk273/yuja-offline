"""Qwen3-ASR on Apple Silicon (MLX) with self-repair.

One pass over the whole lecture with the context hint, then every chunk that
looks wrong (echoed context, looping, cut off by the token limit) and every
stretch of dropped speech is decoded again *without* the hint and spliced back
in. See :mod:`yuja_offline.asr_guard` for the detection rules.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from . import asr_guard as guard
from .captions import Word
from .errors import TranscriptionUnavailable
from .transcribe import ProgressFn, restore_punctuation

MODEL = "Qwen/Qwen3-ASR-1.7B"
DRAFT = "Qwen/Qwen3-ASR-0.6B"  # speculative decoding: identical output, ~20% faster, +1.9 GB of memory
ALIGNER = "Qwen/Qwen3-ForcedAligner-0.6B"
MODELS_GB = 8.4  # all three, downloaded once into the Hugging Face cache
SAMPLE_RATE = 16_000


def _ram_gb() -> float:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30


def _ensure_models() -> None:
    """Explain (and check disk space for) the one-time model download."""
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    missing = [m for m in (MODEL, DRAFT, ALIGNER) if not (hub / f"models--{m.replace('/', '--')}").exists()]
    if not missing:
        return
    hub.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(hub).free / 1e9
    if free < MODELS_GB + 2:
        raise TranscriptionUnavailable(f"The speech models need about {MODELS_GB + 2:.0f} GB of free disk space "
                                       f"(only {free:.0f} GB free). Free some space, or use --no-transcribe.")
    from . import ui

    ui.info(f"  first transcription: downloading the speech models (about {MODELS_GB:.0f} GB, one time only)…")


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

    _ensure_models()
    audio = read_wav(wav)
    duration = len(audio) / SAMPLE_RATE
    draft = DRAFT if _ram_gb() > 12 else None  # 8 GB Macs: skip the draft model to save memory
    session = Session(MODEL)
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

    # Regions to redo: bad chunks, then real speech the first pass skipped.
    regions = [guard.Region(float(c["start"]), float(c["end"]), why)
               for c in (first.chunks or [])
               if (why := guard.suspicious(c.get("text", ""), c.get("finish_reason"), echo))]
    db, floor = guard.speech_frames(audio, SAMPLE_RATE)
    regions += guard.dropped_speech(words, db, floor, duration)

    repairs = []
    for i, region in enumerate(sorted(regions, key=lambda r: r.start)):
        if region.reason != "gap" and not guard.has_speech(db, floor, region.start, region.end):
            new = []  # echo/loop over silence: nothing was said, and re-decoding would invent something
        else:
            a, b = int(region.start * SAMPLE_RATE), int(region.end * SAMPLE_RATE)
            redo = decode(audio[a:b], "")
            new = guard.scrub(_words(redo, offset=region.start), guard.Echo(""))
        before = sum(region.start <= w.start < region.end for w in words)
        words = guard.insert(words, region, new) if region.reason == "gap" else guard.splice(words, region, new)
        after = sum(region.start <= w.start < region.end for w in words)
        repairs.append({"start": round(region.start, 2), "end": round(region.end, 2),
                        "reason": region.reason, "words_before": before, "words_after": after})
        if on_progress:
            on_progress(0.92 + 0.08 * (i + 1) / len(regions))

    words = guard.scrub(words, echo)  # last line of defence
    if on_progress:
        on_progress(1.0)
    return words, {"engine": "qwen3-asr-mlx", "model": MODEL, "draft": draft, "context": context,
                   "repairs": repairs}
