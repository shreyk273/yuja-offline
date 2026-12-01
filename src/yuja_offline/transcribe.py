"""Local speech-to-text on Apple Silicon.

Default engine: **Qwen3-ASR-1.7B** (MLX port ``mlx-qwen3-asr``), with the 0.6B
model as a speculative-decoding draft for speed and Qwen3-ForcedAligner for
word-level timestamps. It was the strongest open model on the Hugging Face Open
ASR Leaderboard that fits in 16 GB (Nov 2026), handles punctuation/casing natively,
and accepts a free-text *context* (course name, jargon) that biases it toward the
right technical terms.

Optional engine: ``parakeet`` (NVIDIA Parakeet-family model via ``mlx-audio``),
much faster, no context prompt. Install with ``uv sync --extra parakeet``.
"""

from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Callable

from .captions import Word

QWEN_MODEL = "Qwen/Qwen3-ASR-1.7B"
QWEN_DRAFT = "Qwen/Qwen3-ASR-0.6B"
PARAKEET_MODEL = "FluidVoice-Labs/fluid-speech-pro-mlx"

ProgressFn = Callable[[float], None]  # 0.0 … 1.0


def _norm(t: str) -> str:
    return re.sub(r"[^\w]", "", t.lower())


def restore_punctuation(aligned: list[Word], text: str) -> list[Word]:
    """Aligners emit bare words; copy punctuation/casing back from the decoded text."""
    tokens = text.split()
    a = [_norm(w.text) for w in aligned]
    b = [_norm(t) for t in tokens]
    out = [Word(w.start, w.end, w.text) for w in aligned]
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                out[i1 + k].text = tokens[j1 + k]
        elif tag == "replace" and (i2 - i1) == (j2 - j1):
            for k in range(i2 - i1):
                out[i1 + k].text = tokens[j1 + k]
    return [w for w in out if w.text.strip()]


def _qwen(audio: Path, context: str, on_progress: ProgressFn | None) -> tuple[list[Word], dict]:
    from mlx_qwen3_asr import transcribe

    def cb(ev: dict) -> None:
        if on_progress and "progress" in ev:
            on_progress(float(ev["progress"]))

    r = transcribe(
        str(audio),
        model=QWEN_MODEL,
        draft_model=QWEN_DRAFT,
        language="English",
        context=context,
        return_timestamps=True,
        on_progress=cb,
    )
    aligned = [Word(float(s["start"]), float(s["end"]), str(s["text"]).strip()) for s in (r.segments or [])]
    words = restore_punctuation(aligned, r.text)
    return words, {"engine": "qwen3-asr", "model": QWEN_MODEL, "draft": QWEN_DRAFT, "context": context}


def _parakeet(audio: Path, context: str, on_progress: ProgressFn | None) -> tuple[list[Word], dict]:
    try:
        from mlx_audio.stt import load
    except ImportError as e:  # pragma: no cover
        raise SystemExit("The parakeet engine needs:  uv sync --extra parakeet") from e
    model = load(PARAKEET_MODEL)
    r = model.generate(str(audio), chunk_duration=30, overlap_duration=2)
    words: list[Word] = []
    for s in r.sentences:
        toks = getattr(s, "tokens", None) or []
        # Merge sub-word tokens into words (a token starting with a space begins a new word).
        cur: Word | None = None
        for t in toks:
            txt = t.text
            if cur is None or txt.startswith(" "):
                if cur:
                    words.append(cur)
                cur = Word(float(t.start), float(t.end), txt.strip())
            else:
                cur.text += txt
                cur.end = float(t.end)
        if cur:
            words.append(cur)
        if not toks:
            words.append(Word(float(s.start), float(s.end), s.text.strip()))
    if on_progress:
        on_progress(1.0)
    return words, {"engine": "parakeet", "model": PARAKEET_MODEL}


ENGINES = {"qwen3": _qwen, "parakeet": _parakeet}


def transcribe(
    audio: Path, *, engine: str = "qwen3", context: str = "", on_progress: ProgressFn | None = None
) -> tuple[list[Word], dict]:
    if engine not in ENGINES:
        raise SystemExit(f"Unknown engine {engine!r}; choose from {', '.join(ENGINES)}")
    return ENGINES[engine](audio, context, on_progress)
