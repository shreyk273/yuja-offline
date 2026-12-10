"""Qwen3-ASR on NVIDIA GPUs (Linux), through the official ``qwen-asr`` package, with self-repair.

It uses the same models as the Apple Silicon engine: Qwen3-ASR-1.7B for the text,
Qwen3-ForcedAligner-0.6B for the word timestamps, and the same free-text *context*.
That keeps transcripts from both engines comparable.

Two backends (measured on an RTX 4090 with a 95-minute lecture):

* ``transformers`` (default): ~11 s model load + ~35 s per lecture, ~11 GB VRAM,
  identical output on every run. ``uv sync --extra cuda``.
* ``vllm``: ~40 s engine start-up, then ~14 s per lecture, ~21 GB VRAM. Worth it
  for a backlog of lectures in one process. ``uv sync --extra vllm`` and set
  ``YUJA_CUDA_BACKEND=vllm``.
"""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import asr_guard as guard
from .captions import Word
from .errors import TranscriptionUnavailable

QWEN_MODEL = "Qwen/Qwen3-ASR-1.7B"
ALIGNER_MODEL = "Qwen/Qwen3-ForcedAligner-0.6B"

SAMPLE_RATE = 16_000
# Same piece length as the MLX engine (mlx-qwen3-asr), so both machines see the same
# inputs. A 95-minute lecture becomes ~190 pieces.
CHUNK_SECONDS = 30.0
# Pieces decoded together. vLLM pages its KV cache, so it takes big batches; the
# transformers backend pads every piece to the longest one in its batch.
BATCH = {"vllm": 64, "transformers": 16}
# 30 s of fast speech is ~120 words; leave headroom for the occasional run-on.
MAX_NEW_TOKENS = 512
# vLLM's share of VRAM. The 1.7B model needs ~4 GB; the rest is KV cache. The
# aligner runs outside vLLM and needs its own few GB, so don't take everything.
VLLM_GPU_FRACTION = float(os.environ.get("YUJA_VLLM_GPU_FRACTION", "0.4"))

ProgressFn = Callable[[float], None]

_models: dict[str, object] = {}  # backend -> loaded Qwen3ASRModel (reused across lectures)


def available() -> bool:
    """True when qwen-asr is installed and an NVIDIA GPU is usable."""
    if importlib.util.find_spec("qwen_asr") is None or importlib.util.find_spec("torch") is None:
        return False
    import torch

    return torch.cuda.is_available()


def backend() -> str:
    want = os.environ.get("YUJA_CUDA_BACKEND", "transformers").lower()
    if want not in ("vllm", "transformers"):
        raise TranscriptionUnavailable(f"YUJA_CUDA_BACKEND must be 'transformers' or 'vllm', not {want!r}")
    if want == "vllm" and importlib.util.find_spec("vllm") is None:
        raise TranscriptionUnavailable("YUJA_CUDA_BACKEND=vllm needs:  uv sync --extra vllm")
    return want


def _batch(which: str) -> int:
    return int(os.environ.get("YUJA_CUDA_BATCH", BATCH[which]))


def _load(which: str):
    if which in _models:
        return _models[which]
    # Fewer fragmentation OOMs when chunk lengths vary; must be set before CUDA starts.
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    import torch
    from qwen_asr import Qwen3ASRModel

    aligner_kwargs = dict(dtype=torch.bfloat16, device_map="cuda:0")
    if which == "vllm":
        model = Qwen3ASRModel.LLM(
            model=QWEN_MODEL,
            gpu_memory_utilization=VLLM_GPU_FRACTION,
            # A piece is ~400 audio tokens + prompt + up to MAX_NEW_TOKENS of text. The
            # model's default (64k) would reserve KV cache for far longer inputs.
            max_model_len=4096,
            max_inference_batch_size=_batch(which),
            max_new_tokens=MAX_NEW_TOKENS,
            forced_aligner=ALIGNER_MODEL,
            forced_aligner_kwargs=aligner_kwargs,
        )
    else:
        model = Qwen3ASRModel.from_pretrained(
            QWEN_MODEL,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            max_inference_batch_size=_batch(which),
            max_new_tokens=MAX_NEW_TOKENS,
            forced_aligner=ALIGNER_MODEL,
            forced_aligner_kwargs=aligner_kwargs,
        )
    _models[which] = model
    return model


def _read_wav(audio: Path):
    import numpy as np
    import soundfile as sf

    wav, sr = sf.read(str(audio), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE:  # the pipeline always hands us 16 kHz; be lenient for ad-hoc files
        import librosa

        wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE)
    return np.ascontiguousarray(wav, dtype=np.float32)


@dataclass
class _Piece:
    start: float  # seconds into the lecture
    end: float
    text: str
    words: list[Word]
    finish: str  # "stop", or "length" if it hit MAX_NEW_TOKENS


def _decode(model, wav, offset: float, context: str, on_progress: ProgressFn | None = None,
            batch: int = 16) -> list[_Piece]:
    """Cut ``wav`` into ~30 s pieces at quiet points and decode them in batches.

    We cut ourselves, like mlx-qwen3-asr. Left to itself, qwen-asr uses 180 s pieces
    when timestamps are on, and on lecture audio the model sometimes stops early in a
    long piece, silently dropping ~2 min of speech.
    """
    from qwen_asr.inference.utils import split_audio_into_chunks

    from .transcribe import restore_punctuation

    chunks = split_audio_into_chunks(wav, SAMPLE_RATE, CHUNK_SECONDS)
    tok = getattr(getattr(model, "processor", None), "tokenizer", None)
    pieces: list[_Piece] = []
    group = max(1, batch) * 4  # several batches per call; also our progress granularity
    for g in range(0, len(chunks), group):
        part = chunks[g : g + group]
        results = model.transcribe(
            audio=[(c, SAMPLE_RATE) for c, _ in part],
            context=[context] * len(part),
            language=["English"] * len(part),
            return_time_stamps=True,
        )
        for (c, off), r in zip(part, results):
            t0 = offset + off
            text = r.text.strip()
            aligned = [
                Word(t0 + float(it.start_time), t0 + float(it.end_time), str(it.text).strip())
                for it in (r.time_stamps or [])
            ]
            # qwen-asr doesn't report why decoding stopped; a text as long as the token
            # budget means it ran out rather than finished.
            n_tok = len(tok(text, add_special_tokens=False)["input_ids"]) if tok and text else 0
            pieces.append(_Piece(
                start=t0, end=t0 + len(c) / SAMPLE_RATE, text=text,
                words=restore_punctuation(aligned, text) if text else [],
                finish="length" if n_tok >= MAX_NEW_TOKENS - 8 else "stop",
            ))
        if on_progress:
            on_progress(min(1.0, (g + len(part)) / len(chunks)))
    return pieces


def _repair(model, wav, words: list[Word], pieces: list[_Piece], context: str, batch: int,
            on_progress: ProgressFn | None):
    """Fix what the first pass got wrong (same order and rules as asr_mlx; see asr_guard).

    1. Pieces that echoed the hint, looped or hit the token limit are decoded again.
    2. Then, on the repaired words, speech the decoder skipped is filled in.
    """
    echo = guard.Echo(context)
    db, floor = guard.speech_frames(wav, SAMPLE_RATE)
    repairs: list[dict] = []

    def repair(reg: guard.Region) -> None:
        nonlocal words
        if reg.reason != "gap" and not guard.has_speech(db, floor, reg.start, reg.end):
            new = []  # echo/loop over dead air: nothing was said, and re-decoding would invent something
        else:
            a, b = int(reg.start * SAMPLE_RATE), int(reg.end * SAMPLE_RATE)
            # Only an echo is caused by the hint; a stutter loop or a cut-off keeps it (better jargon),
            # falling back to no hint if the redo is still bad.
            hint = "" if reg.reason == "echo" else context
            redo = _decode(model, wav[a:b], reg.start, hint, batch=batch)
            if hint and any(guard.suspicious(p.text, p.finish, echo) for p in redo):
                hint, redo = "", _decode(model, wav[a:b], reg.start, "", batch=batch)
            new = guard.scrub([w for p in redo for w in p.words], guard.Echo(hint))
        before = sum(reg.start <= w.start < reg.end for w in words)
        words = guard.insert(words, reg, new) if reg.reason == "gap" else guard.splice(words, reg, new)
        repairs.append({"start": round(reg.start, 2), "end": round(reg.end, 2), "reason": reg.reason,
                        "words_before": before, "words_after": sum(reg.start <= w.start < reg.end for w in words)})

    for p in pieces:
        if why := guard.suspicious(p.text, p.finish, echo):
            repair(guard.Region(p.start, p.end, why))
    if on_progress:
        on_progress(0.95)
    # qwen-asr never reports a repetition stop, so cut_short is a no-op today; kept for parity with asr_mlx.
    gaps = [r for p in pieces if (r := guard.cut_short(p.start, p.end, p.finish, words))]
    for reg in sorted(gaps + guard.dropped_speech(words, db, floor, len(wav) / SAMPLE_RATE), key=lambda r: r.start):
        repair(reg)
    return guard.scrub(words, echo), repairs  # last line of defence


def transcribe(audio: Path, context: str, on_progress: ProgressFn | None = None) -> tuple[list[Word], dict]:
    """Engine entry point: 16 kHz mono WAV -> timestamped words (same contract as asr_mlx)."""
    if not available():
        raise TranscriptionUnavailable(
            "The qwen3-cuda engine needs an NVIDIA GPU with a working driver (nvidia-smi) and "
            "the CUDA extra:  uv sync --extra cuda")
    which = backend()
    try:
        model = _load(which)
    except (OSError, RuntimeError, ValueError) as e:  # no disk/network for the models, CUDA OOM, …
        raise TranscriptionUnavailable(f"Couldn't load the speech model on the GPU: {e}") from e
    wav = _read_wav(audio)

    if on_progress:
        on_progress(0.0)
    first_pass = (lambda p: on_progress(0.92 * p)) if on_progress else None
    pieces = _decode(model, wav, 0.0, context, first_pass, batch=_batch(which))
    words = [w for p in pieces for w in p.words]
    words, repairs = _repair(model, wav, words, pieces, context, _batch(which), on_progress)
    if on_progress:
        on_progress(1.0)
    import torch

    return words, {
        "engine": "qwen3-asr-cuda",
        "model": QWEN_MODEL,
        "aligner": ALIGNER_MODEL,
        "backend": which,
        "batch": _batch(which),
        "device": torch.cuda.get_device_name(0),
        "context": context,
        "repairs": repairs,
    }
