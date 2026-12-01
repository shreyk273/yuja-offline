"""Read the slides: on-device OCR (Apple Vision) of the lecture's screen recording.

A frame is sampled every few seconds and OCR'd; consecutive frames with the same
text are merged into one slide. The result is used twice:

* as the ASR ``context`` hint, so names such as "Karger" or "s-t min cut" come out right;
* in the Markdown transcript, where each slide's text is quoted at the moment it appeared.

Only printed text is kept: low-confidence lines (instructor's pen annotations) and
formula soup are dropped, and a slide keeps the text of its *first* frame, the
clean version before anything was drawn on it. Without Apple Vision (non-macOS),
:func:`extract` simply returns no slides.
"""

from __future__ import annotations

import functools
import json
import logging
import re
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import media

log = logging.getLogger(__name__)
SAMPLE_EVERY = 10.0  # seconds between sampled frames
OCR_TIMEOUT = 15 * 60  # Apple's Neural Engine occasionally stalls: give up on slides rather than hang
MIN_CONF = 0.8  # printed slide text scores ~1.0; handwriting 0.3-0.5
MIN_REAL_WORDS = 0.75  # share of a line's words the spell checker knows; OCR'd handwriting is mostly gibberish
MIN_PRINTED_SHARE = 0.5  # below this, the lecture is handwritten on a tablet/board: don't use the OCR at all
MATHY = set("=≤≥<>|[]{}^_/\\∑∫√±×÷→←∈∉⊂⊆∩∪")
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9'\-]*")


@dataclass
class Line:
    text: str
    height: float  # relative glyph height (0-1); bigger = title-ish
    top: float  # 0 = top of frame
    conf: float = 1.0


@dataclass
class Slide:
    start: float
    end: float
    title: str
    lines: list[str] = field(default_factory=list)


def available() -> bool:
    if sys.platform != "darwin":
        return False
    try:
        import Vision  # noqa: F401
    except Exception:
        return False
    return True


def ocr(path: Path) -> list[Line]:
    import Vision
    from Foundation import NSURL

    handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(NSURL.fileURLWithPath_(str(path)), None)
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    req.setUsesLanguageCorrection_(True)
    ok, _ = handler.performRequests_error_([req], None)
    out = []
    for obs in (req.results() or []) if ok else []:
        cand = obs.topCandidates_(1)
        if cand:
            box = obs.boundingBox()  # normalised, origin bottom-left
            out.append(Line(str(cand[0].string()), float(box.size.height),
                            1.0 - float(box.origin.y + box.size.height), float(cand[0].confidence())))
    return sorted(out, key=lambda line: line.top)


@functools.cache
def _known(word: str) -> bool:
    """Does macOS's spell checker (which knows Markov, Karger, KKT, amortized...) accept this word?"""
    try:
        import AppKit

        checker = AppKit.NSSpellChecker.sharedSpellChecker()
        miss = checker.checkSpellingOfString_startingAt_language_wrap_inSpellDocumentWithTag_wordCount_(
            word, 0, "en", False, 0, None)[0]
        return miss.location >= len(word)
    except Exception:
        return True  # no spell checker: don't filter


def _real_share(text: str, names: frozenset[str] = frozenset()) -> float:
    """Share of real words; ``names`` are capitalised words that recur across the slides (Chernoff, Chebyshev)."""
    words = [w for w in _WORD.findall(text) if len(w) >= 3]
    return sum(w.lower() in names or _known(w) for w in words) / len(words) if words else 0.0


def _recurring_names(texts: list[str]) -> frozenset[str]:
    seen: Counter[str] = Counter()
    for t in set(texts):
        seen.update({w.lower() for w in _WORD.findall(t) if w[:1].isupper()})
    return frozenset(w for w, n in seen.items() if n >= 2)


def _printed(lines: list[Line]) -> list[Line]:
    keep = []
    for line in lines:
        t = line.text.strip()
        letters = sum(c.isalpha() for c in t)
        if line.conf >= MIN_CONF and letters >= 3 and letters / max(len(t), 1) >= 0.45:
            keep.append(Line(t, line.height, line.top, line.conf))
    return keep


def _words(lines: list[Line]) -> set[str]:
    return {w.lower() for line in lines for w in _WORD.findall(line.text)}


def _same_slide(a: set[str], b: set[str]) -> bool:
    return bool(a and b) and len(a & b) / min(len(a), len(b)) >= 0.7


def _valid_title(t: str) -> bool:
    letters = sum(c.isalpha() for c in t)
    return letters >= 4 and not (set(t) & MATHY) and letters / len(t) >= 0.6


def _title(lines: list[Line]) -> str:
    """Topmost reasonably large line: titles sit at the top; pen scribbles are big but lower."""
    if not lines:
        return ""
    biggest = max(line.height for line in lines)
    top = [line for line in lines if line.height >= biggest * 0.6 and line.top < 0.35]
    t = min(top, key=lambda line: line.top).text if top else ""
    return t if _valid_title(t) else ""


def text_amount(video: Path, stream: int = 0, samples: int = 5) -> int:
    """How much printed text an angle shows (to OCR the screen capture, not the room camera)."""
    if not available():
        return 0
    duration = media.probe(video).duration
    total = 0
    with tempfile.TemporaryDirectory() as td:
        for i in range(samples):
            p = media.frame_at(video, duration * (i + 0.5) / samples, Path(td) / f"{i}.jpg", stream)
            if p:
                total += sum(len(line.text) for line in _printed(ocr(p)))
    return total


def extract(video: Path, stream: int = 0, every: float = SAMPLE_EVERY, work: Path | None = None) -> list[Slide]:
    if not available():
        return []
    with tempfile.TemporaryDirectory(dir=work) as td:
        shots = media.frames(video, Path(td), every, stream)
        pages = [_printed(ocr(path)) for _, path in shots]  # Vision already uses the Neural Engine
    every_line = [line.text for page in pages for line in page]
    names = _recurring_names(every_line)
    if every_line and sum(_real_share(t, names) >= MIN_REAL_WORDS for t in every_line) < MIN_PRINTED_SHARE * len(
            every_line):
        return []  # handwriting (tablet / board): the OCR would be gibberish and mislead the transcript
    pages = [[line for line in page if _real_share(line.text, names) >= MIN_REAL_WORDS] for page in pages]
    slides: list[Slide] = []
    prev: set[str] = set()
    for (t, _), lines in zip(shots, pages):
        words = _words(lines)
        if len(words) < 3:  # blank screen, webcam, desktop
            if slides:
                slides[-1].end = t
            prev = set()
            continue
        title = _title(lines)
        if slides and (_same_slide(prev, words) or not title):
            # Same slide, or an untitled frame (e.g. writing on a blank page): extend the current one,
            # keeping its first frame's text.
            slides[-1].end = t + every
            slides[-1].title = slides[-1].title or title
        else:
            slides.append(Slide(t, t + every, title, [line.text for line in lines]))
        prev = words
    return slides


STOP = set("""the a an and or of to in on for with is are be by as at from that this these those it its we you
they he she i our your their not no yes if then than so but can will would should could may might have has had
do does did what which who whom when where why how all any each every some more most other such only own same too
very just also into over under about after before between both up down out off again further once here there one
two three four five first second next new use using used let given suppose example note recall define definition
proof theorem lemma claim show shows case page slide optional today lecture class question questions""".split())


def context_terms(slides: list[Slide], limit_chars: int = 700) -> str:
    """Slide titles + the most frequent distinctive words, as an ASR context hint."""
    pieces: list[str] = []
    seen: set[str] = set()

    def add(p: str) -> None:
        if p.lower() not in seen:
            seen.add(p.lower())
            pieces.append(p)

    for s in slides:
        t = s.title.strip()
        if t and len(t) <= 80 and not any(not (c.isalnum() or c in " -'’:,.") for c in t):
            add(t)
    counts: Counter[str] = Counter()
    spelled: dict[str, str] = {}
    lines_with: Counter[str] = Counter()
    for line in {line for s in slides for line in s.lines}:
        lines_with.update({w.lower() for w in _WORD.findall(line)})
    for s in slides:
        for line in s.lines:
            if sum(not (c.isalnum() or c in " -'’:,.()") for c in line) > 2:  # formula line
                continue
            for w in _WORD.findall(line):
                lw = w.lower()
                # a real word, or a name the spell checker doesn't know (Chernoff) that recurs on the slides
                if len(lw) >= 4 and lw not in STOP and (_known(w) or (w[0].isupper() and lines_with[lw] >= 2)):
                    counts[lw] += 1
                    if w[0].isupper():
                        spelled.setdefault(lw, w)
    for w, _ in counts.most_common(80):
        add(spelled.get(w, w))
    out, size = [], 0
    for p in pieces:
        if size + len(p) + 2 > limit_chars:
            break
        out.append(p)
        size += len(p) + 2
    return ", ".join(out)


# ---------------------------------------------------------------- isolated entry points
def _best_track(video: Path, work: Path) -> list[Slide]:
    n = media.probe(video).video
    if not n:
        return []
    return extract(video, 0 if n == 1 else max(range(n), key=lambda i: text_amount(video, i)), work=work)


def _child(args: list[str], timeout: float):
    """Run this module in a child process (so a stalled Vision call can be killed); None on any failure.

    The child runs isolated (-I) from a private folder, so files named like Python modules in the
    user's current folder can't interfere, and that folder (frames included) is always removed.
    """
    with tempfile.TemporaryDirectory() as work:
        try:
            cp = subprocess.run([sys.executable, "-I", "-m", "yuja_offline.slides", work, *args], capture_output=True,
                                text=True, timeout=timeout, stdin=subprocess.DEVNULL, cwd=work)
            if cp.returncode == 0:
                return json.loads(cp.stdout.strip().splitlines()[-1])  # last line: library chatter can't break it
            log.warning("slide reading failed: %s", cp.stderr[-500:])
        except subprocess.TimeoutExpired:
            log.warning("slide reading timed out after %.0f s; continuing without slides", timeout)
        except (OSError, ValueError, IndexError) as e:
            log.warning("slide reading failed: %s", e)
    return None


def read(video: Path, timeout: float = OCR_TIMEOUT) -> list[Slide]:
    """Slides of the angle showing the most text. Never raises, never hangs: [] if anything goes wrong."""
    if not available():
        return []
    data = _child(["read", str(video.resolve())], timeout)
    try:
        return [Slide(**d) for d in data] if isinstance(data, list) else []
    except TypeError:
        return []


def amounts(videos: list[Path], timeout: float = 120) -> list[int]:
    """Printed-text amount per file (to put the slides angle first). Zeros if anything goes wrong."""
    data = _child(["amounts", *(str(v.resolve()) for v in videos)], timeout) if available() else None
    return data if isinstance(data, list) and len(data) == len(videos) else [0] * len(videos)


if __name__ == "__main__":  # python -I -m yuja_offline.slides <workdir> read <video> | amounts <video>...
    work, cmd, files = Path(sys.argv[1]), sys.argv[2], [Path(a) for a in sys.argv[3:]]
    out = [asdict(x) for x in _best_track(files[0], work)] if cmd == "read" else [text_amount(f) for f in files]
    print(json.dumps(out))
