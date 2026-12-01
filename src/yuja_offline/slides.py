"""Read the slides: on-device OCR of the lecture video.

We sample one frame every few seconds, OCR it, and merge consecutive frames with
the same text into a single slide (pen annotations and bullets that build up
don't start a new slide). The result serves two purposes:

* **better transcripts**: slide titles and terms become the ASR ``context`` hint,
  so names like "Karger" or "s-t min cut" are spelled right;
* **AI-ready notes**: the Markdown transcript shows each slide's text at the
  moment it appeared, next to what was said.

OCR backend: Apple Vision on macOS (fast, private, no download). Elsewhere,
``rapidocr`` is used if installed; otherwise slides are simply skipped.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

SAMPLE_EVERY = 10.0  # seconds between sampled frames
MIN_CONF = 0.8  # drop low-confidence OCR (handwriting over slides comes out as gibberish)


@dataclass
class Line:
    text: str
    height: float  # relative glyph height (0-1), bigger = title-ish
    top: float  # 0 = top of frame
    conf: float = 1.0  # OCR confidence; printed slide text ~1.0, handwriting/ink ~0.3-0.5


@dataclass
class Slide:
    start: float
    end: float
    title: str
    lines: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


# ---------------------------------------------------------------- OCR backends
def _ocr_vision(path: Path) -> list[Line]:
    import Vision
    from Foundation import NSURL

    handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(NSURL.fileURLWithPath_(str(path)), None)
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    req.setUsesLanguageCorrection_(True)
    ok, _err = handler.performRequests_error_([req], None)
    out = []
    for obs in (req.results() or []) if ok else []:
        cand = obs.topCandidates_(1)
        if not cand:
            continue
        box = obs.boundingBox()  # normalised, origin bottom-left
        out.append(Line(str(cand[0].string()), float(box.size.height),
                        1.0 - float(box.origin.y + box.size.height), float(cand[0].confidence())))
    out.sort(key=lambda l: l.top)
    return out


def _ocr_rapid(path: Path) -> list[Line]:
    from rapidocr import RapidOCR  # type: ignore

    engine = getattr(_ocr_rapid, "_engine", None) or RapidOCR()
    _ocr_rapid._engine = engine  # type: ignore[attr-defined]
    res = engine(str(path))
    out = []
    h = float(getattr(res, "img", None).shape[0]) if getattr(res, "img", None) is not None else 1080.0
    for box, txt, score in zip(res.boxes or [], res.txts or [], res.scores or []):
        ys = [p[1] for p in box]
        out.append(Line(txt, (max(ys) - min(ys)) / h, min(ys) / h, 1.0 if score >= 0.75 else float(score)))
    out.sort(key=lambda l: l.top)
    return out


def _backend():
    if sys.platform == "darwin":
        try:
            import Vision  # noqa: F401

            return _ocr_vision
        except ImportError:
            pass
    try:
        import rapidocr  # noqa: F401

        return _ocr_rapid
    except ImportError:
        return None


# ---------------------------------------------------------------- helpers
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9'\-]*")


def _clean(lines: list[Line]) -> list[Line]:
    keep = []
    for l in lines:
        if l.conf < MIN_CONF:  # instructor's pen annotations, smudged math
            continue
        t = l.text.strip()
        letters = sum(c.isalpha() for c in t)
        if letters < 3 or letters / max(len(t), 1) < 0.45:  # page numbers, formula soup
            continue
        keep.append(Line(t, l.height, l.top))
    return keep


def _words(lines: list[str]) -> set[str]:
    return {w.lower() for l in lines for w in _WORD.findall(l)}


def _same_slide(a: set[str], b: set[str]) -> bool:
    if not a or not b:
        return a == b
    return len(a & b) / min(len(a), len(b)) >= 0.7


MATHY = set("=≤≥<>|[]{}^_/\\∑∫√±×÷→←∈∉⊂⊆∩∪")


def _valid_title(t: str) -> bool:
    letters = sum(c.isalpha() for c in t)
    return bool(t) and letters >= 4 and not (set(t) & MATHY) and letters / len(t) >= 0.6


def _title(lines: list[Line]) -> str:
    """The topmost reasonably large line: slide titles sit at the top; pen scribbles are big but lower."""
    if not lines:
        return ""
    biggest = max(l.height for l in lines)
    candidates = [l for l in lines if l.height >= biggest * 0.6 and l.top < 0.35]
    t = min(candidates, key=lambda l: l.top).text if candidates else ""
    return t if _valid_title(t) else ""


def frames(video: Path, out_dir: Path, every: float = SAMPLE_EVERY) -> list[tuple[float, Path]]:
    """One frame per ``every`` seconds (keyframes only: fast even for 90-minute videos)."""
    subprocess.run(
        ["ffmpeg", "-v", "error", "-skip_frame", "nokey", "-i", str(video),
         "-vf", f"fps=1/{every},scale=1600:-2", "-fps_mode", "cfr", "-q:v", "3", str(out_dir / "%06d.jpg")],
        check=True,
    )
    return [((int(p.stem) - 1) * every, p) for p in sorted(out_dir.glob("*.jpg"))]


def text_amount(video: Path, samples: int = 6) -> int:
    """How much text a video angle shows (to pick the screen/slides angle over the camera)."""
    ocr = _backend()
    if ocr is None:
        return 0
    from .media import probe

    dur = float(probe(video).get("format", {}).get("duration") or 0)
    total = 0
    with tempfile.TemporaryDirectory() as td:
        for i in range(samples):
            t = dur * (i + 0.5) / samples
            p = Path(td) / f"{i}.jpg"
            subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.1f}", "-i", str(video), "-frames:v", "1",
                            "-vf", "scale=1600:-2", str(p)], check=False)
            if p.exists():
                total += sum(len(l.text) for l in _clean(ocr(p)))
    return total


# ---------------------------------------------------------------- main entry
def extract(video: Path, every: float = SAMPLE_EVERY) -> list[Slide]:
    ocr = _backend()
    if ocr is None:
        return []
    with tempfile.TemporaryDirectory() as td:
        shots = frames(video, Path(td), every)
        slides: list[Slide] = []
        prev_words: set[str] = set()
        for t, path in shots:
            lines = _clean(ocr(path))
            words = _words([l.text for l in lines])
            if len(words) < 3:  # blank screen, webcam, desktop
                if slides:
                    slides[-1].end = t
                prev_words = set()
                continue
            title = _title(lines)
            if slides and (_same_slide(prev_words, words) or not title):
                # Same slide (or an untitled frame, e.g. the instructor writing on a blank page):
                # extend it. We keep the text of the slide's *first* frame, which is the clean
                # version before any pen annotations were drawn on top.
                cur = slides[-1]
                cur.end = t + every
                cur.title = cur.title or title
            else:
                slides.append(Slide(t, t + every, title, [l.text for l in lines]))
            prev_words = words
    return slides


STOP = set(
    """the a an and or of to in on for with is are be by as at from that this these those it its we you
    they he she i our your their not no yes if then than so but can will would should could may might
    have has had do does did what which who whom when where why how all any each every some more most
    other such only own same too very just also into over under about after before between both up down
    out off again further once here there one two three four five first second next new use using used
    let given suppose example note recall define definition proof theorem lemma claim show shows case
    page slide optional today lecture class question questions""".split()
)


def context_terms(slides: list[Slide], limit_chars: int = 700) -> str:
    """Slide titles + the most frequent distinctive words, as an ASR context hint."""
    titles, seen = [], set()
    for s in slides:
        t = s.title.strip()
        mathy = sum(not (c.isalnum() or c in " -'’:,.") for c in t)
        if t and t.lower() not in seen and len(t) <= 80 and mathy == 0:
            seen.add(t.lower())
            titles.append(t)
    counts: Counter[str] = Counter()
    proper: dict[str, str] = {}
    for s in slides:
        for line in s.lines:
            if sum(not (c.isalnum() or c in " -'’:,.()") for c in line) > 2:  # formula line
                continue
            for w in _WORD.findall(line):
                lw = w.lower()
                if len(lw) < 4 or lw in STOP:
                    continue
                counts[lw] += 1
                if w[0].isupper() and lw not in proper:
                    proper[lw] = w
    terms = [proper.get(w, w) for w, _ in counts.most_common(80)]
    out, size = [], 0
    for piece in titles + terms:
        if size + len(piece) + 2 > limit_chars:
            break
        if piece.lower() in {p.lower() for p in out}:
            continue
        out.append(piece)
        size += len(piece) + 2
    return ", ".join(out)
