"""Timestamped words -> readable subtitle cues (SRT / WebVTT).

Every engine returns a flat list of :class:`Word`, so the caption layout rules
are the same no matter which model produced the words.
"""

from __future__ import annotations

from dataclasses import dataclass

# Broadcast-style limits: two lines of ~42 characters, on screen 1-7 s.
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


MAX_WORD_SECONDS = 1.5


def tidy(words: list[Word]) -> list[Word]:
    """Sorted, non-overlapping, plausibly timed words.

    Aligners occasionally stretch a word across a pause ("Okay," lasting 10 s), which would
    show as a stale subtitle; such words are shrunk to 1 s on the side next to the speech.
    """
    out = [Word(w.start, max(w.start, w.end), w.text.strip()) for w in words if w.text and w.text.strip()]
    out.sort(key=lambda w: (w.start, w.end))
    for i in range(1, len(out)):  # strictly increasing starts (aligners sometimes give runs of equal times)
        if out[i].start <= out[i - 1].start:
            out[i].start = out[i - 1].start + 0.01
            out[i].end = max(out[i].end, out[i].start)
    for i, w in enumerate(out):
        nxt = out[i + 1].start if i + 1 < len(out) else None
        if nxt is not None and w.end > nxt:
            w.end = max(w.start, nxt)
        if w.end - w.start > MAX_WORD_SECONDS:
            before = w.start - (out[i - 1].end if i else 0.0)
            after = (nxt if nxt is not None else w.end) - w.end
            if before > after:
                w.start = w.end - 1.0
            else:
                w.end = w.start + 1.0
    return out


def _wrap(words: list[str], width: int) -> list[str]:
    """Wrap into lines no wider than ``width``, balancing two lines when possible."""
    text = " ".join(words)
    if len(text) <= width:
        return [text]
    best: list[str] | None = None
    best_score = None
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        if len(a) <= width and len(b) <= width and (best_score is None or abs(len(a) - len(b)) < best_score):
            best, best_score = [a, b], abs(len(a) - len(b))
    if best:
        return best
    lines, cur = [], ""
    for w in words:  # very long words: plain greedy wrap
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}" if cur else w
    return lines + [cur] if cur else lines


def words_to_cues(words: list[Word]) -> list[Cue]:
    words = tidy(words)
    capacity = MAX_LINE_CHARS * MAX_LINES
    cues: list[Cue] = []
    buf: list[Word] = []

    def flush() -> None:
        if buf:
            cues.append(Cue(buf[0].start, buf[-1].end, _wrap([w.text for w in buf], MAX_LINE_CHARS)))
            buf.clear()

    for w in words:
        if buf:
            chars = sum(len(x.text) + 1 for x in buf) + len(w.text)
            prev = buf[-1].text
            if (
                chars > capacity
                or len(_wrap([x.text for x in buf] + [w.text], MAX_LINE_CHARS)) > MAX_LINES
                or w.end - buf[0].start > MAX_CUE_SECONDS
                or w.start - buf[-1].end >= PAUSE_BREAK_SECONDS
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
        joined = " ".join(prev.lines + c.lines) if prev else ""
        if (prev and len(c.text) <= TINY_CUE_CHARS and c.start - prev.end < 2.0
                and c.end - prev.start <= MAX_CUE_SECONDS and len(joined) <= capacity
                and len(_wrap(joined.split(), MAX_LINE_CHARS)) <= MAX_LINES):
            merged[-1] = Cue(prev.start, c.end, _wrap(joined.split(), MAX_LINE_CHARS))
        else:
            merged.append(c)

    # Never overlap the next cue; keep short cues up for at least MIN_CUE_SECONDS when there is room.
    for i, c in enumerate(merged):
        nxt = merged[i + 1].start if i + 1 < len(merged) else c.end + MIN_CUE_SECONDS
        c.end = min(max(c.end, c.start + MIN_CUE_SECONDS), nxt)  # nxt > c.start: tidy() makes starts increase
    return merged


def _ts(seconds: float, sep: str) -> str:
    ms = max(0, round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def to_srt(cues: list[Cue]) -> str:
    return "".join(f"{i}\n{_ts(c.start, ',')} --> {_ts(c.end, ',')}\n{c.text}\n\n" for i, c in enumerate(cues, 1))


def to_vtt(cues: list[Cue]) -> str:
    return "WEBVTT\n\n" + "".join(f"{_ts(c.start, '.')} --> {_ts(c.end, '.')}\n{c.text}\n\n" for c in cues)
