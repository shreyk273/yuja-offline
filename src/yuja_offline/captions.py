"""Turn timestamped words into readable subtitle cues (SRT / WebVTT) and plain text.

Every speech model we support is normalised to a flat list of ``Word``s first, so
the caption layout rules below are the same no matter which model produced them.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

# Broadcast-style caption limits: two lines of ~42 characters, on screen 1-7 s.
MAX_LINE_CHARS = 42
MAX_LINES = 2
MAX_CUE_SECONDS = 7.0
MIN_CUE_SECONDS = 1.0
PAUSE_BREAK_SECONDS = 0.9  # a silence this long starts a new cue
TINY_CUE_CHARS = 12  # fold cues like "right?" into the previous one
SENTENCE_END = (".", "?", "!", "…")
CLAUSE_END = (",", ";", ":", "—", "–")


@dataclass
class Word:
    start: float
    end: float
    text: str  # includes its own punctuation, no surrounding spaces


@dataclass
class Cue:
    start: float
    end: float
    lines: list[str]

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def _wrap(words: list[str], width: int) -> list[str]:
    """Greedy-wrap words into lines no wider than ``width`` (balanced for 2 lines)."""
    text = " ".join(words)
    if len(text) <= width:
        return [text]
    # Pick the split point that makes the two lines most even.
    best, best_score = None, None
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        if len(a) > width or len(b) > width:
            continue
        score = abs(len(a) - len(b))
        if best_score is None or score < best_score:
            best, best_score = [a, b], score
    if best:
        return best
    # Fallback: plain greedy wrap (may exceed 2 lines for very long words).
    lines, cur = [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}" if cur else w
    if cur:
        lines.append(cur)
    return lines


def words_to_cues(words: list[Word]) -> list[Cue]:
    cues: list[Cue] = []
    buf: list[Word] = []

    def flush() -> None:
        if not buf:
            return
        cues.append(Cue(buf[0].start, buf[-1].end, _wrap([w.text for w in buf], MAX_LINE_CHARS)))
        buf.clear()

    capacity = MAX_LINE_CHARS * MAX_LINES
    for w in words:
        if not w.text:
            continue
        if buf:
            chars = len(" ".join(x.text for x in buf)) + 1 + len(w.text)
            duration = w.end - buf[0].start
            gap = w.start - buf[-1].end
            prev = buf[-1].text
            if (
                chars > capacity
                or duration > MAX_CUE_SECONDS
                or gap >= PAUSE_BREAK_SECONDS
                or (prev.endswith(SENTENCE_END) and buf[-1].end - buf[0].start >= MIN_CUE_SECONDS)
                or (prev.endswith(CLAUSE_END) and chars > capacity * 0.6)
            ):
                flush()
        buf.append(w)
    flush()

    # Fold tiny fragments ("right?", "Okay.") into the previous cue when they fit.
    merged: list[Cue] = []
    for c in cues:
        prev = merged[-1] if merged else None
        if (
            prev
            and len(c.text) <= TINY_CUE_CHARS
            and c.start - prev.end < 2.0
            and c.end - prev.start <= MAX_CUE_SECONDS
            and len(" ".join(prev.lines + c.lines)) <= capacity
        ):
            words_ = " ".join(prev.lines + c.lines).split()
            merged[-1] = Cue(prev.start, c.end, _wrap(words_, MAX_LINE_CHARS))
        else:
            merged.append(c)
    cues = merged

    # Keep short cues on screen a little longer when there's room before the next one.
    for i, c in enumerate(cues):
        nxt = cues[i + 1].start if i + 1 < len(cues) else c.end + MIN_CUE_SECONDS
        if c.end - c.start < MIN_CUE_SECONDS:
            c.end = min(c.start + MIN_CUE_SECONDS, nxt)
    return cues


def _ts(seconds: float, sep: str) -> str:
    ms = max(0, round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def to_srt(cues: list[Cue]) -> str:
    return "".join(
        f"{i}\n{_ts(c.start, ',')} --> {_ts(c.end, ',')}\n{c.text}\n\n" for i, c in enumerate(cues, 1)
    )


def to_vtt(cues: list[Cue]) -> str:
    body = "".join(f"{_ts(c.start, '.')} --> {_ts(c.end, '.')}\n{c.text}\n\n" for c in cues)
    return "WEBVTT\n\n" + body


def to_paragraphs(words: list[Word], pause: float = 1.5, min_chars: int = 350, max_chars: int = 1000) -> str:
    """Readable transcript: ~1-paragraph-per-thought, split at sentence ends, with timestamps."""
    paras: list[tuple[float, list[str]]] = []
    cur: list[str] = []
    start = words[0].start if words else 0.0
    for i, w in enumerate(words):
        cur.append(w.text)
        nxt = words[i + 1] if i + 1 < len(words) else None
        size = len(" ".join(cur))
        if nxt is None or (
            w.text.endswith(SENTENCE_END)
            and ((nxt.start - w.end >= pause and size >= min_chars) or size >= max_chars)
        ):
            paras.append((start, cur))
            cur = []
            if nxt:
                start = nxt.start
    out = []
    for t, ws in paras:
        m, s = divmod(int(t), 60)
        h, m = divmod(m, 60)
        out.append(f"[{h:d}:{m:02d}:{s:02d}] " + " ".join(ws))
    return "\n\n".join(out) + "\n"


def write_all(words: list[Word], stem: Path, meta: dict | None = None) -> list[Path]:
    """Write ``stem.srt``, ``stem.vtt``, ``stem.txt`` and ``stem.words.json`` next to the video."""
    cues = words_to_cues(words)
    outputs = {
        stem.with_suffix(".srt"): to_srt(cues),
        stem.with_suffix(".vtt"): to_vtt(cues),
        stem.with_suffix(".txt"): to_paragraphs(words),
        stem.with_suffix(".words.json"): json.dumps(
            {"meta": meta or {}, "words": [asdict(w) for w in words]}, ensure_ascii=False, indent=1
        ),
    }
    for path, text in outputs.items():
        path.write_text(text, encoding="utf-8")
    return list(outputs)
