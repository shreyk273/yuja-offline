"""AI-ready Markdown transcripts: one self-explanatory file per lecture, plus a course digest.

Designed to be dragged straight into ChatGPT / Claude: a header says what the file
is and how it was made, an outline lists the slides, and the transcript is in
timestamped paragraphs with each slide's text quoted where it appeared.
"""

from __future__ import annotations

from .captions import CLAUSE_END, SENTENCE_END, Word, tidy

FILLERS = {"um", "umm", "uh", "uhh", "uhm", "erm", "er", "ah", "hmm", "mm", "mhm"}
# Single-word stutters worth collapsing: function words. "log log n" or "very very" stay as spoken.
STUTTER = {"i", "the", "a", "an", "and", "to", "of", "we", "you", "it", "is", "in", "on", "so", "this", "but", "or",
           "if", "what", "there", "they", "he", "she", "my", "your", "be", "can", "will", "for", "with", "at"}
PAUSE_BREAK = 8.0  # a pause this long always starts a new paragraph
SHOW_BREAK = 60.0  # and one this long is marked, so an AI can tell when the class paused
MIN_SLIDE_SECONDS = 20.0  # shorter = flipping past a slide; not worth a heading
PARA_PAUSE, PARA_MIN, PARA_MAX = 1.5, 350, 1000  # paragraph breaks: pause (s), min/max chars


def _norm(t: str) -> str:
    return "".join(c for c in t.lower() if c.isalnum())


def _cap(t: str) -> str:
    return t[:1].upper() + t[1:] if t[:1].islower() else t


def clean_for_reading(words: list[Word]) -> list[Word]:
    """Drop "um/uh" and stutters ("there, there, there are" -> "There are", "we can we can" -> "we can").

    Only for the reading copy; subtitles stay verbatim.
    """
    out: list[Word] = []
    for w in tidy(words):
        n = _norm(w.text)
        prev_num = bool(out) and any(ch.isdigit() for ch in out[-1].text)
        if n in FILLERS and not w.text.isupper() and not prev_num:  # keep "ER" and "5 mm"
            end = w.text[-1:]
            if end in ".?!" and out and not out[-1].text.endswith(SENTENCE_END + CLAUSE_END):
                out[-1] = Word(out[-1].start, out[-1].end, out[-1].text + end)
            continue
        if (out and n in STUTTER and n == _norm(out[-1].text)
                and not out[-1].text.endswith(SENTENCE_END)):  # "like m. M is" is two sentences, not a stutter
            prev = out[-1]
            out[-1] = Word(prev.start, w.end, _cap(w.text) if prev.text[:1].isupper() else w.text)
            continue
        if not out or out[-1].text.endswith(SENTENCE_END):
            w = Word(w.start, w.end, _cap(w.text))
        out.append(w)
    # Two- and three-word stutters said three or more times: "we can, we can, we can do" -> "we can do".
    # (Twice can be meaningful: "f of f of x".)
    for n in (3, 2):
        i, res = 0, []
        while i < len(out):
            gram = [_norm(x.text) for x in out[i:i + n]]
            j = i + n
            while (len(gram) == n and all(gram) and [_norm(x.text) for x in out[j:j + n]] == gram
                   and not any(x.text.endswith(SENTENCE_END) for x in out[j - n:j])):
                j += n
            if j >= i + 3 * n:
                kept = out[j - n:j]  # keep the last copy (it carries the right punctuation)
                if out[i].text[:1].isupper():
                    kept = [Word(kept[0].start, kept[0].end, _cap(kept[0].text)), *kept[1:]]
                res.extend(kept)
                i = j
            else:
                res.append(out[i])
                i += 1
        out = res
    return out


def hms(t: float) -> str:
    t = int(max(0, t))
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"


def _slides_to_show(slides: list) -> list:
    shown = []
    for s in slides or []:
        if s.end - s.start < MIN_SLIDE_SECONDS or not s.title:
            continue
        if shown and shown[-1].title == s.title:  # bullets building up, brief flicker
            shown[-1] = type(s)(shown[-1].start, s.end, s.title, shown[-1].lines)
        else:
            shown.append(type(s)(s.start, s.end, s.title, list(s.lines)))
    return shown


def to_markdown(words: list[Word], slides: list | None, meta: dict) -> str:
    words = clean_for_reading(words)
    shown = _slides_to_show(slides or [])

    title = meta.get("title") or "Lecture"
    md = [f"# {title}" + (f" — {meta['course_name']}" if meta.get("course_name") else ""), ""]
    facts = []
    if meta.get("course_full"):
        facts.append(f"**Course:** {meta['course_full']}")
    if meta.get("date"):
        dur = int(meta.get("duration") or 0)
        length = f" · {dur // 3600} h {dur % 3600 // 60} min" if dur >= 3600 else f" · {dur // 60} min" if dur else ""
        facts.append(f"**Recorded:** {meta['date']}{length}")
    if meta.get("source"):
        facts.append(f"**Source:** {meta['source']}")
    facts.append(f"**Transcript:** generated on-device with {meta.get('model') or 'a local speech model'}. "
                 "It is machine transcription: expect occasional errors, especially in spoken math and names. "
                 "Filler words are removed. `[h:mm:ss]` marks the time in the recording.")
    if shown:
        facts.append("**Slides:** printed slide text read from the screen recording (OCR) is quoted where each "
                     "slide appears. Handwritten notes and equations drawn during class are not captured.")
    md += ["  \n".join(facts), ""]

    if shown:
        md += ["## Slides covered", ""]
        seen: set[str] = set()
        for s in shown:
            if s.title.lower() not in seen:
                seen.add(s.title.lower())
                md.append(f"{len(seen)}. [{hms(s.start)}] {s.title}")
        md.append("")

    md += ["## Transcript", ""]
    if not words:
        md += ["_(No speech was recognised in this recording.)_", ""]
    titled: set[str] = set()
    para: list[Word] = []

    def flush() -> None:
        if para:
            md.extend([f"[{hms(para[0].start)}] " + " ".join(w.text for w in para), ""])
            para.clear()

    def slide_heading(s) -> None:
        flush()
        if s.title.lower() in titled:
            md.extend([f"### [{hms(s.start)}] Back to slide: {s.title}", ""])
            return
        titled.add(s.title.lower())
        md.append(f"### [{hms(s.start)}] Slide: {s.title}")
        body = [line for line in s.lines if line.strip() and line.strip() != s.title.strip()]
        if body:
            md.append("")
            md.extend(f"> {line}" for line in body)
        md.append("")

    k = 0
    for i, w in enumerate(words):
        # A new slide: wait for a sentence boundary (at most ~15 s) so sentences aren't cut in half.
        while k < len(shown) and shown[k].start <= w.start and (
                not para or para[-1].text.endswith(SENTENCE_END) or w.start - shown[k].start > 15):
            slide_heading(shown[k])
            k += 1
        para.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        size = sum(len(x.text) + 1 for x in para)
        gap = nxt.start - w.end if nxt else 0.0
        if nxt is None or gap >= PAUSE_BREAK or (w.text.endswith(SENTENCE_END)
                                                 and ((gap >= PARA_PAUSE and size >= PARA_MIN) or size >= PARA_MAX)):
            flush()
            if gap >= SHOW_BREAK:
                md.extend([f"*[no speech {hms(w.end)}–{hms(nxt.start)}]*", ""])
    flush()
    while k < len(shown):
        slide_heading(shown[k])
        k += 1
    return "\n".join(md).rstrip() + "\n"


def course_digest(heading: str, lectures: list[tuple[str, str]]) -> str:
    """One file with every lecture's Markdown (oldest first); headings shift down one level."""
    out = [f"# {heading} — all lecture transcripts", "",
           f"{len(lectures)} lecture(s), oldest first. Each section is one recording; "
           "`[h:mm:ss]` times are relative to that recording.", ""]
    out += [f"- {name}" for name, _ in lectures] + [""]
    for _, text in lectures:
        out += ["---", ""] + [("#" + line if line.startswith("#") else line) for line in text.splitlines()] + [""]
    return "\n".join(out)
