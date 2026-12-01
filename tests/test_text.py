from yuja_offline import asr_guard as g
from yuja_offline.captions import Word, to_srt, to_vtt, words_to_cues
from yuja_offline.markdown import clean_for_reading, course_digest, to_markdown
from yuja_offline.slides import Slide, context_terms
from yuja_offline.transcribe import restore_punctuation


def W(*texts, step=0.5):
    return [Word(i * step, i * step + 0.4, t) for i, t in enumerate(texts)]


# ---- punctuation
def test_restore_punctuation_keeps_timing():
    aligned = W("so", "is", "the", "problem", "clear", "okay")
    out = restore_punctuation(aligned, "So is the problem clear? Okay.")
    assert [w.text for w in out] == ["So", "is", "the", "problem", "clear?", "Okay."]
    assert [w.start for w in out] == [w.start for w in aligned]


def test_restore_punctuation_unequal_block_keeps_sentence_end():
    aligned = W("the", "s", "t", "cut", "works")
    out = restore_punctuation(aligned, "The s-t cut works.")
    assert out[0].text == "The" and out[-1].text == "works."


# ---- captions
def test_cues_readable_ordered_non_overlapping():
    words = [Word(i * 0.3, i * 0.3 + 0.25, f"word{i}" + ("." if i % 9 == 8 else "")) for i in range(200)]
    words[50], words[51] = words[51], words[50]  # out-of-order input
    words.append(Word(5.0, 4.0, "backwards"))  # end < start
    cues = words_to_cues(words)
    assert all(len(line) <= 42 for c in cues for line in c.lines)
    assert all(len(c.lines) <= 2 for c in cues)
    assert all(c.end > c.start for c in cues)
    assert all(a.end <= b.start + 1e-9 for a, b in zip(cues, cues[1:]))
    assert to_srt(cues).startswith("1\n00:00:00,000 --> ")
    assert to_vtt(cues).startswith("WEBVTT\n\n00:00:00.000 --> ")


def test_empty_transcript():
    assert words_to_cues([]) == [] and to_srt([]) == ""
    md = to_markdown([], [], {"title": "Empty"})
    assert "No speech was recognised" in md


# ---- reading copy
def test_clean_for_reading():
    out = clean_for_reading(W("right?", "Um,", "probably", "this", "is", "fine.", "There,", "there,", "there", "are",
                              "no", "edges.", "We", "can", "we", "can", "we", "can", "do", "that", "that", "works."))
    assert " ".join(w.text for w in out) == (
        "Right? Probably this is fine. There are no edges. We can do that that works.")
    kept = clean_for_reading(W("n", "log", "log", "n", "and", "f", "of", "f", "of", "x", "in", "the", "ER,", "5",
                               "mm."))
    assert " ".join(w.text for w in kept) == "N log log n and f of f of x in the ER, 5 mm."


def test_markdown_layout():
    ws = [Word(i * 0.5, i * 0.5 + 0.4, f"w{i}" + ("." if i % 10 == 9 else "")) for i in range(200)]
    sl = [Slide(0, 40, "Intro", ["Intro", "first bullet"]), Slide(40, 90, "Karger's algorithm", ["Karger's algorithm"]),
          Slide(90, 100, "Flash", ["Flash"])]  # < 20 s: not shown
    md = to_markdown(ws, sl, {"title": "BIOH1 01 2026-11-24", "course_name": "Introduction to Biology"})
    assert md.startswith("# BIOH1 01 2026-11-24 — Introduction to Biology\n")
    assert "## Slides covered" in md and "2. [0:00:40] Karger's algorithm" in md and "Flash" not in md
    assert "### [0:00:00] Slide: Intro\n\n> first bullet" in md
    assert "\n[0:00:00] W0 " in md
    digest = course_digest("BIOH1-01", [("L1", md), ("L2", md)])
    assert digest.startswith("# BIOH1-01 — all lecture transcripts") and "\n## BIOH1 01 2026-11-24" in digest


def test_context_terms_skip_formulas():
    sl = [Slide(0, 10, "Karger's contraction algorithm", ["Pick an edge uniformly at random", "Pr[C] ≥ 2/n(n-1)"])]
    ctx = context_terms(sl)
    assert ctx.startswith("Karger's contraction algorithm") and "Pr[C]" not in ctx


# ---- guards
CTX = "Introduction to Biology. Coupon collector, Global minimum cut, Edge contraction, BIOH1-01"


def test_echo_detection():
    e = g.Echo(CTX)
    assert e.found_in("then coupon collector global minimum cut edge contraction and")  # 3 terms in order
    assert e.found_in("introduction to biology introduction to biology introduction to biology")  # term x3
    assert not e.found_in("so the global minimum cut is what we want")  # one term, naturally spoken
    assert not e.found_in("Karger's algorithm. Karger's algorithm picks an edge")  # a title said twice
    assert not e.found_in("from the coupon collector to the global minimum cut")  # two titles read out
    assert not g.Echo("Chemistry. H2SO4, COVID-19").found_in("dilute H2SO4 and COVID-19 testing")  # identifiers
    assert not g.Echo("").found_in("anything at all")
    assert g.suspicious("Introduction to Biology. Introduction to Biology.", "eos", e) == "echo"  # hint-only chunk
    assert g.suspicious("okay so the global minimum cut is next", "eos", e) is None


def test_loops_only_flag_long_repeats():
    assert g.loops(g.tokens("I I I I think so")) == []
    assert g.loops(g.tokens("we can we can we can do it")) == []
    assert g.loops(g.tokens("a b c d a b c d a b c d end"))  # 4-gram x3 = 12 tokens
    assert g.suspicious("ok", "length", g.Echo("")) == "truncated"


def test_scrub_removes_echo_and_loop_keeps_speech():
    words = W("so", "we", "stop.", *["BIOH1-01", "Analysis", "of", "Algorithms"] * 5, "Okay", "back.")
    out = g.scrub(words, g.Echo("BIOH1-01 Introduction to Biology"))
    assert [w.text for w in out] == ["so", "we", "stop.", "BIOH1-01", "Analysis", "of", "Algorithms", "Okay", "back."]


def test_dropped_speech_and_surgery():
    import numpy as np

    sr = 16000
    t = np.arange(sr * 30) / sr
    audio = (0.001 * np.random.default_rng(0).standard_normal(len(t))).astype(np.float32)
    audio[sr * 10:sr * 20] += (0.3 * np.sin(2 * np.pi * 220 * t[sr * 10:sr * 20])).astype(np.float32)  # "speech"
    words = [Word(1, 2, "hello"), Word(25, 26, "bye")]
    db, floor = g.speech_frames(audio, sr)
    regions = g.dropped_speech(words, db, floor, 30.0)
    assert len(regions) == 1 and regions[0].start == 2 and regions[0].end == 25
    found = [Word(1.5, 1.9, "dup"), Word(12, 13, "real"), Word(13, 14, "words"), Word(14, 15, "here")]
    assert [w.text for w in g.insert(words, regions[0], found)] == ["hello", "real", "words", "here", "bye"]
    assert g.insert(words, regions[0], [Word(12, 13, "Okay.")]) == words  # a pause, not dropped speech
    assert g.has_speech(db, floor, 10, 20) and not g.has_speech(db, floor, 21, 29)
    replaced = g.splice(words, g.Region(0, 10, "echo"), [Word(3, 4, "new")])
    assert [w.text for w in replaced] == ["new", "bye"]


def test_insert_never_duplicates_existing_words():
    words = [Word(10, 10.4, "And"), Word(10.5, 10.9, "then"), Word(11, 11.3, "I'm"), Word(11.4, 11.8, "going")]
    region = g.Region(9, 25, "gap")
    redo = [Word(10.02, 10.4, "And"), Word(10.5, 10.9, "then"), Word(11.0, 11.3, "I'm"), Word(11.4, 11.8, "going"),
            Word(14, 14.3, "to"), Word(14.4, 14.8, "divide"), Word(15, 15.4, "both"), Word(15.5, 16, "sides.")]
    out = g.insert(words, region, redo)
    assert [w.text for w in out] == ["And", "then", "I'm", "going", "to", "divide", "both", "sides."]


def test_cut_short_redoes_the_tail_after_a_repetition_stop():
    ws = [Word(100, 101, "a"), Word(102, 103, "b")]
    assert g.cut_short(100, 130, "repetition", ws) == g.Region(103, 130, "gap")
    assert g.cut_short(100, 130, "eos", ws) is None
    assert g.cut_short(100, 104, "repetition", ws) is None  # nothing meaningful left


def test_reading_copy_respects_sentences_and_emphasis():
    out = clean_for_reading(W("I", "have", "seen", "m.", "M", "is", "my", "threshold.", "It's", "very", "very",
                              "good."))
    assert " ".join(w.text for w in out) == "I have seen m. M is my threshold. It's very very good."


def test_long_pauses_break_paragraphs_and_are_marked():
    ws = [Word(0, 0.4, "Before"), Word(0.5, 0.9, "break."), Word(300, 300.4, "After"), Word(300.5, 300.9, "break.")]
    md = to_markdown(ws, [], {"title": "T"})
    assert "[0:00:00] Before break." in md and "*[no speech 0:00:00–0:05:00]*" in md and "[0:05:00] After break." in md


def test_stretched_words_are_shrunk():
    from yuja_offline.captions import tidy
    out = tidy([Word(0, 0.3, "So"), Word(0.4, 11.0, "Okay,"), Word(11.1, 11.4, "right.")])
    assert all(w.end - w.start <= 1.5 for w in out) and out[1].end == 11.0  # kept next to the following speech


def test_digital_silence_does_not_fake_speech():
    import numpy as np

    audio = np.zeros(16000 * 20, dtype=np.float32)
    audio[16000 * 5:16000 * 6] = 0.0005  # faint room noise only
    db, floor = g.speech_frames(audio, 16000)
    assert floor >= g.FLOOR_MIN_DB and not g.has_speech(db, floor, 0, 20)


def test_equal_timestamps_never_overlap():
    ws = [Word(5.0, 5.0, f"w{i}") for i in range(30)] + [Word(5.0, 6.0, "end.")]
    cues = words_to_cues(ws)
    assert all(c.end > c.start for c in cues) and all(a.end <= b.start + 1e-9 for a, b in zip(cues, cues[1:]))
