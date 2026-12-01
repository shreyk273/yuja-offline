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


FILLERS = {"um", "umm", "uh", "uhh", "uhm", "erm", "er", "ah", "hmm", "mm", "mhm"}


def _norm(t: str) -> str:
    return "".join(c for c in t.lower() if c.isalnum())


def _cap(t: str) -> str:
    return t[:1].upper() + t[1:] if t[:1].islower() else t


def clean_for_reading(words: list[Word]) -> list[Word]:
    """Drop "um/uh" and collapse stutters ("there, there, there are" → "There are").

    Only used for the Markdown reading copy; subtitles stay verbatim.
    """
    out: list[Word] = []
    for w in words:
        n = _norm(w.text)
        if n in FILLERS:
            end = w.text[-1:]
            if end in ".?!" and out and not out[-1].text.endswith(SENTENCE_END + CLAUSE_END):
                out[-1] = Word(out[-1].start, out[-1].end, out[-1].text + end)
            continue
        if out and n and n.isalpha() and n == _norm(out[-1].text):
            prev = out[-1]
            text = _cap(w.text) if prev.text[:1].isupper() else w.text
            out[-1] = Word(prev.start, w.end, text)
            continue
        if not out or out[-1].text.endswith(SENTENCE_END):
            w = Word(w.start, w.end, _cap(w.text))
        out.append(w)
    return out


def _hms(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"


def to_markdown(words: list[Word], slides: list | None = None, meta: dict | None = None,
                min_slide_seconds: float = 20.0) -> str:
    """One self-contained Markdown file per lecture, designed to be dropped into an AI chat.

    * a short header saying what this is and how it was made (so the AI knows to
      expect ASR errors and what the [h:mm:ss] markers mean);
    * an outline of the slides covered;
    * the transcript in paragraphs, each prefixed with its time, with the text of
      each slide quoted at the moment it appeared.
    """
    meta = meta or {}
    words = clean_for_reading(words)
    shown = [s for s in (slides or []) if s.end - s.start >= min_slide_seconds and s.title]
    # merge consecutive entries for the same slide (bullets building up, brief flicker)
    merged = []
    for s in shown:
        if merged and merged[-1].title == s.title:
            merged[-1].end = s.end
            if len(s.lines) > len(merged[-1].lines):
                merged[-1].lines = s.lines
        else:
            merged.append(type(s)(s.start, s.end, s.title, list(s.lines)))
    shown = merged

    title = meta.get("title") or "Lecture"
    md = [f"# {title}" + (f" — {meta['course_name']}" if meta.get("course_name") else ""), ""]
    facts = []
    if meta.get("course_full"):
        facts.append(f"**Course:** {meta['course_full']}")
    if meta.get("date"):
        dur = meta.get("duration") or 0
        facts.append(f"**Recorded:** {meta['date']}" + (f" · {dur // 3600} h {dur % 3600 // 60} min" if dur >= 3600 else f" · {dur // 60} min" if dur else ""))
    if meta.get("source"):
        facts.append(f"**Source:** {meta['source']}")
    facts.append(
        f"**Transcript:** generated on-device with {meta.get('model', 'a local speech model')}. "
        "It is machine transcription: expect occasional errors, especially in spoken math and names. "
        "Filler words are removed. `[h:mm:ss]` marks the time in the recording."
    )
    if shown:
        facts.append("**Slides:** printed slide text read from the screen recording (OCR) is quoted where each "
                     "slide appears. Handwritten notes and equations drawn during class are not captured.")
    md += ["  \n".join(facts), ""]

    if shown:
        md += ["## Slides covered", ""]
        seen: set[str] = set()
        n = 0
        for s in shown:
            if s.title.lower() in seen:
                continue
            seen.add(s.title.lower())
            n += 1
            md.append(f"{n}. [{_hms(s.start)}] {s.title}")
        md.append("")

    md += ["## Transcript", ""]
    slide_i = 0
    shown_titles: set[str] = set()
    para: list[Word] = []

    def flush() -> None:
        if para:
            md.append(f"[{_hms(para[0].start)}] " + " ".join(w.text for w in para))
            md.append("")
            para.clear()

    def emit_slide(s) -> None:
        flush()
        if s.title.lower() in shown_titles:
            md.append(f"### [{_hms(s.start)}] Back to slide: {s.title}")
            md.append("")
            return
        shown_titles.add(s.title.lower())
        md.append(f"### [{_hms(s.start)}] Slide: {s.title}")
        body = [l for l in s.lines if l.strip() and l.strip() != s.title.strip()]
        if body:
            md.append("")
            md.extend(f"> {l}" for l in body)
        md.append("")

    for i, w in enumerate(words):
        # A new slide starts: wait for a sentence boundary (max ~15 s) so we don't cut a sentence in half.
        while slide_i < len(shown) and shown[slide_i].start <= w.start and (
            not para or para[-1].text.endswith(SENTENCE_END) or w.start - shown[slide_i].start > 15
        ):
            emit_slide(shown[slide_i])
            slide_i += 1
        para.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        size = sum(len(x.text) + 1 for x in para)
        if nxt is None or (
            w.text.endswith(SENTENCE_END) and ((nxt.start - w.end >= 1.5 and size >= 350) or size >= 1000)
        ):
            flush()
    flush()
    while slide_i < len(shown):
        emit_slide(shown[slide_i])
        slide_i += 1
    return "\n".join(md).rstrip() + "\n"


def write_all(words: list[Word], stem: Path, meta: dict | None = None, slides: list | None = None) -> list[Path]:
    """Write ``stem.srt``, ``.vtt``, ``.md`` (AI-ready) and ``.words.json`` next to the video."""
    cues = words_to_cues(words)
    meta = meta or {}
    outputs = {
        stem.with_suffix(".srt"): to_srt(cues),
        stem.with_suffix(".vtt"): to_vtt(cues),
        stem.with_suffix(".md"): to_markdown(words, slides, meta),
        stem.with_suffix(".words.json"): json.dumps(
            {"meta": meta, "words": [asdict(w) for w in words],
             "slides": [asdict(s) for s in (slides or [])]},
            ensure_ascii=False, indent=1,
        ),
    }
    for path, text in outputs.items():
        path.write_text(text, encoding="utf-8")
    return list(outputs)


def write_course_digest(folder: Path, heading: str) -> Path | None:
    """Concatenate every lecture's .md in a course folder into one file (oldest first)."""
    lectures = sorted(p for p in folder.glob("*.md") if not p.name.startswith("_"))
    if not lectures:
        return None
    out = [f"# {heading} — all lecture transcripts", "",
           f"{len(lectures)} lecture(s), oldest first. Each section is one recording; "
           "`[h:mm:ss]` times are relative to that recording.", ""]
    out += [f"- {p.stem}" for p in lectures] + [""]
    for p in lectures:
        body = p.read_text(encoding="utf-8").splitlines()
        out += ["---", ""] + [("#" + l if l.startswith("#") else l) for l in body] + [""]
    dest = folder / f"_All lectures - {heading}.md"
    dest.write_text("\n".join(out), encoding="utf-8")
    return dest
