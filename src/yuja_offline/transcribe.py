"""Speech-to-text engines.

Each engine is a module exposing ``transcribe(wav_path, context, on_progress)
-> (list[Word], meta)`` where ``wav_path`` is a 16 kHz mono WAV, ``context`` a
free-text vocabulary hint, and ``on_progress`` receives 0.0 … 1.0.

* ``qwen3`` — Qwen3-ASR-1.7B on Apple Silicon via MLX (:mod:`.asr_mlx`).
* ``qwen3-cuda`` — the same model on NVIDIA GPUs (:mod:`.asr_cuda`, if present).
"""

from __future__ import annotations

import difflib
import importlib
import importlib.util
import platform
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from .captions import Word
from .errors import TranscriptionUnavailable

ProgressFn = Callable[[float], None]

# name -> (module, requirement check)
ENGINES: dict[str, tuple[str, Callable[[], bool]]] = {
    "qwen3": (
        "yuja_offline.asr_mlx",
        lambda: sys.platform == "darwin" and platform.machine() == "arm64"
        and importlib.util.find_spec("mlx_qwen3_asr") is not None,
    ),
    "qwen3-cuda": (
        "yuja_offline.asr_cuda",
        lambda: importlib.util.find_spec("yuja_offline.asr_cuda") is not None
        and importlib.util.find_spec("torch") is not None,
    ),
}


def available() -> list[str]:
    out = []
    for name, (_, ok) in ENGINES.items():
        try:
            if ok():
                out.append(name)
        except Exception:  # a broken optional install must never break the CLI
            pass
    return out


def default_engine() -> str | None:
    engines = available()
    return engines[0] if engines else None


def _rosetta() -> bool:
    try:
        return subprocess.run(["sysctl", "-n", "sysctl.proc_translated"], capture_output=True, text=True,
                              timeout=5).stdout.strip() == "1"
    except (OSError, subprocess.SubprocessError):
        return False


def unavailable_reason() -> str:
    if sys.platform == "darwin":
        if platform.machine() != "arm64":
            if _rosetta():
                return ("yuja-offline was installed for Intel (Rosetta). Run install.sh again from a normal "
                        "Terminal to get transcription; downloading still works.")
            return "Transcription needs an Apple Silicon Mac (M1 or newer); downloading still works."
        if int((platform.mac_ver()[0] or "0").split(".")[0]) < 14:
            return "Transcription needs macOS 14 (Sonoma) or newer; downloading still works."
        return "The speech engine isn't installed (e.g. after a macOS upgrade): run the installer again."
    if sys.platform == "linux":
        return ("No speech engine is installed. With an NVIDIA GPU, run:  uv sync --extra cuda. "
                "Downloading still works.")
    return "No speech engine is installed on this computer; downloading still works."


def transcribe(wav: Path, *, engine: str | None = None, context: str = "",
               on_progress: ProgressFn | None = None) -> tuple[list[Word], dict]:
    name = engine or default_engine()
    if name is None or name not in available():
        raise TranscriptionUnavailable(
            unavailable_reason() if name is None or name not in ENGINES else f"The {name!r} engine can't run here.")
    module = importlib.import_module(ENGINES[name][0])
    return module.transcribe(wav, context, on_progress)


# --------------------------------------------------------------------------- punctuation
def _norm(t: str) -> str:
    return re.sub(r"[^\w]", "", t.lower())


def restore_punctuation(aligned: list[Word], text: str) -> list[Word]:
    """Aligners return bare words; copy punctuation and casing back from the decoded text.

    Words are matched in order. Where the aligner tokenised differently (e.g. "s-t"
    vs "s", "t"), the block keeps the aligner's words but inherits the trailing
    punctuation and leading capital of the decoded text, so sentence boundaries survive.
    """
    tokens = text.split()
    a = [_norm(w.text) for w in aligned]
    b = [_norm(t) for t in tokens]
    out = [Word(w.start, w.end, w.text) for w in aligned]
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
            for k in range(i2 - i1):
                out[i1 + k].text = tokens[j1 + k]
        elif tag == "replace":
            first, last = tokens[j1], tokens[j2 - 1]
            if first[:1].isupper():
                out[i1].text = out[i1].text[:1].upper() + out[i1].text[1:]
            tail = re.search(r"[.,;:?!…]+$", last)
            if tail and not out[i2 - 1].text.endswith(tail.group()):
                out[i2 - 1].text += tail.group()
    return [w for w in out if w.text.strip() and w.end >= w.start]
