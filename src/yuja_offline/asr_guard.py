"""Engine-agnostic guards against the typical failures of LLM-style ASR decoders.

Qwen3-ASR (and Whisper-like models) occasionally:

* **echo the context prompt** on silent or ambiguous audio
  (for example the course name, repeated many times during a class break);
* **loop** on an n-gram until the token budget runs out;
* **stop early** inside a chunk, silently dropping real speech.

An engine transcribes once, asks :func:`suspicious` about each chunk and
:func:`dropped_speech` about the whole result, re-decodes those regions without
the context, and splices the new words in with :func:`splice` / :func:`insert`.
:func:`scrub` is a last line of defence that runs on every transcript.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .captions import Word

_NON_ALNUM = re.compile(r"[^a-z0-9]+")

# A repeated n-gram is a hallucinated loop only when the repeated material is long:
# "I I I I" or "we can we can we can" are real stutters and are left alone.
LOOP_MIN_REPEATS = 3
LOOP_MIN_TOKENS = 8
# An echo is a run of the context copied in order across at least two of its terms.
ECHO_MIN_TOKENS = 5
# Dropped speech: a stretch this long without words while the microphone shows speech.
GAP_MIN_SECONDS = 6.0
GAP_MIN_ACTIVE = 0.4  # fraction of 100 ms frames that rise clearly above the noise floor
GAP_MIN_WORDS, GAP_MIN_RATE = 3, 0.4  # a gap repair must recover real speech, not "Okay." over a pause
FILLERS = {"um", "uh", "uhm", "erm", "er", "ah", "hmm", "mm", "mhm", "okay", "ok", "so", "yeah", "right", "the"}
SPEECH_ABOVE_FLOOR_DB = 15.0
FLOOR_MIN_DB = -70.0


@dataclass(frozen=True)
class Region:
    start: float
    end: float
    reason: str  # "echo" | "loop" | "truncated" | "gap"


def norm(word: str) -> str:
    """One comparable token per spoken word: "BIO-101-01" -> "bio10101", "Mendel's" -> "mendels"."""
    return _NON_ALNUM.sub("", word.lower())


def tokens(text: str) -> list[str]:
    return [t for t in map(norm, text.split()) if t]


# --------------------------------------------------------------------------- echo
class Echo:
    """Recognises the context string being parroted back.

    Built to never fire on real speech: a lecturer may say one slide title, say it twice, or
    read two neighbouring titles; only three or more hint terms copied in order, or one term
    repeated three or more times back to back, count as an echo.
    """

    def __init__(self, context: str) -> None:
        terms = [tokens(t) for t in re.split(r"[.,;:\n]+", context or "")]
        self.terms = [t for t in terms if t]
        self.seq = [tok for t in self.terms for tok in t]
        self.term_of = [i for i, t in enumerate(self.terms) for _ in t]

    def spans(self, toks: list[str]) -> list[tuple[int, int]]:
        """[start, end) token spans of ``toks`` that copy the context."""
        if not self.seq or not toks:
            return []
        hits: list[tuple[int, int]] = []
        # Longest common substrings with the context that run across at least three of its terms.
        prev = [0] * (len(self.seq) + 1)
        best_end: dict[int, int] = {}
        for i in range(1, len(toks) + 1):
            cur = [0] * (len(self.seq) + 1)
            for j in range(1, len(self.seq) + 1):
                if toks[i - 1] == self.seq[j - 1]:
                    cur[j] = n = prev[j - 1] + 1
                    if n >= ECHO_MIN_TOKENS and self.term_of[j - 1] - self.term_of[j - n] >= 2:
                        best_end[i] = max(best_end.get(i, 0), n)
            prev = cur
        hits += [(i - n, i) for i, n in best_end.items()]
        # One multi-word term repeated back to back three or more times: drop the copies, keep the first.
        for term in self.terms:
            n = len(term)
            if n < 2:
                continue
            i = 0
            while i + LOOP_MIN_REPEATS * n <= len(toks):
                j = i
                while toks[j:j + n] == term:
                    j += n
                if j - i >= LOOP_MIN_REPEATS * n:
                    hits.append((i + n, j))
                    i = j
                else:
                    i += 1
        return _merge(hits)

    def found_in(self, text: str) -> bool:
        return bool(self.spans(tokens(text)))


def _merge(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


# --------------------------------------------------------------------------- loops
def loops(toks: list[str]) -> list[tuple[int, int, int]]:
    """(start, n, repeats) for each hallucination-length n-gram loop."""
    found, i = [], 0
    while i < len(toks):
        hit = None
        for n in range(1, 13):
            if i + LOOP_MIN_REPEATS * n > len(toks):
                break
            gram, k = toks[i:i + n], 1
            while toks[i + k * n:i + (k + 1) * n] == gram:
                k += 1
            if k >= LOOP_MIN_REPEATS and n * k >= LOOP_MIN_TOKENS:
                hit = (i, n, k)
                break
        if hit:
            found.append(hit)
            i += hit[1] * hit[2]
        else:
            i += 1
    return found


# --------------------------------------------------------------------------- per chunk
def suspicious(text: str, finish_reason: str | None, echo: Echo) -> str | None:
    """Why a decoded chunk should be redone without context (None if it looks fine)."""
    if finish_reason == "length":
        return "truncated"
    toks = tokens(text)
    hint = set(echo.seq)
    if echo.spans(toks) or (len(toks) >= 3 and sum(t in hint for t in toks) >= 0.8 * len(toks)):
        return "echo"  # copied hint, or a chunk that says almost nothing but hint words
    if loops(toks):
        return "loop"
    return None


# --------------------------------------------------------------------------- dropped speech
def speech_frames(samples, sample_rate: int):
    """Per-100 ms loudness (dB) and the recording's noise floor."""
    import numpy as np

    hop = max(1, sample_rate // 10)
    n = len(samples) // hop
    if n == 0:
        return np.zeros(0), 0.0
    frames = np.asarray(samples[: n * hop], dtype=np.float32).reshape(n, hop)
    db = 10 * np.log10((frames.astype(np.float64) ** 2).mean(axis=1) + 1e-12)
    # Stretches of digital zero would drag the "floor" to -120 dB and make every pause look like speech.
    return db, max(float(np.percentile(db, 10)), FLOOR_MIN_DB)


def dropped_speech(words: list[Word], db, floor: float, duration: float) -> list[Region]:
    """Long stretches with no words although the microphone clearly picked up speech."""
    if len(db) == 0:
        return []
    edges = [0.0] + [t for w in words for t in (w.start, w.end)] + [duration]
    out = []
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a < GAP_MIN_SECONDS:
            continue
        seg = db[int(a * 10):int(b * 10)]
        if len(seg) and float((seg > floor + SPEECH_ABOVE_FLOOR_DB).mean()) >= GAP_MIN_ACTIVE:
            out.append(Region(a, b, "gap"))
    return out


# --------------------------------------------------------------------------- word surgery
def splice(words: list[Word], region: Region, new: list[Word]) -> list[Word]:
    """Replace the words that start inside ``region`` with ``new``."""
    keep = [w for w in words if not (region.start <= w.start < region.end)]
    return sorted(keep + [w for w in new if region.start <= w.start < region.end], key=lambda w: w.start)


def insert(words: list[Word], region: Region, new: list[Word]) -> list[Word]:
    """Add words found in a gap, without touching the words around it.

    Only when the re-decode recovered real speech: board-writing pauses with marker noise
    otherwise come back as a lone "Okay." that was never dropped in the first place.
    """
    pad = 0.2
    taken = [(w.start - 0.05, w.end + 0.05) for w in words if w.end > region.start and w.start < region.end]
    fresh = [w for w in new if region.start + pad <= w.start < region.end - pad
             and not any(a < w.end and w.start < b for a, b in taken)]  # never duplicate existing words
    real = [w for w in fresh if norm(w.text) not in FILLERS]
    if len(real) < GAP_MIN_WORDS and len(real) < GAP_MIN_RATE * (region.end - region.start):
        return words
    return sorted(words + fresh, key=lambda w: w.start)


def has_speech(db, floor: float, start: float, end: float, min_active: float = 0.05) -> bool:
    """Does the microphone show any speech at all in [start, end)? (Silence makes decoders hallucinate.)"""
    seg = db[int(start * 10):int(end * 10)]
    return bool(len(seg)) and float((seg > floor + SPEECH_ABOVE_FLOOR_DB).mean()) >= min_active


def scrub(words: list[Word], echo: Echo) -> list[Word]:
    """Remove any remaining context echoes and collapse hallucinated loops."""
    toks = [norm(w.text) for w in words]
    drop: set[int] = set()
    for s, e in echo.spans(toks):
        drop.update(range(s, e))
    for start, n, k in loops(toks):
        drop.update(range(start + n, start + n * k))  # keep the first copy
    return [w for i, w in enumerate(words) if i not in drop]


def drop_in_silence(words: list[Word], spans: list[tuple[float, float]], margin: float = 0.3) -> list[Word]:
    """Remove words "heard" inside stretches where the microphone recorded near-total silence.

    Decoders hallucinate on dead air (seen live during a class break); real speech can't be there.
    """
    if not spans:
        return words
    inner = [(a + margin, b - margin) for a, b in spans if b - a > 2 * margin]
    return [w for w in words if not any(a <= w.start and w.end <= b for a, b in inner)]


def cut_short(start: float, end: float, finish_reason: str | None, words: list[Word]) -> Region | None:
    """A chunk whose decoding stopped on a repeated phrase loses everything after it: redo that tail.

    Lecturers often restart a sentence, which the decoder's loop detector mistakes for a loop.
    """
    if finish_reason != "repetition":
        return None
    last = max((w.end for w in words if start <= w.start < end), default=start)
    return Region(last, end, "gap") if end - last >= 3.0 else None
