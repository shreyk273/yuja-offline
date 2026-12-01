from urllib.parse import quote

from yuja_offline.captions import Word, to_srt, to_vtt, words_to_cues
from yuja_offline.transcribe import restore_punctuation
from yuja_offline.yuja import parse_video_url, safe_name


def test_parse_player_link():
    assert parse_video_url("https://yuja.example.edu/V/Video?v=1000001&node=2000001&a=1&autoplay=1") == (
        1000001, 2000001, 1)


def test_parse_direct_link():
    assert parse_video_url("https://yuja.example.edu/V/Video?v=1000002&a=3000001") == (1000002, None, 3000001)


def test_parse_lms_wrapped_link():
    inner = "https://yuja.example.edu/V/Video?v=1000002&a=3000001"
    url = "https://yuja.example.edu/LMSEntry.jsp?redirectURL=" + quote(inner, safe="")
    assert parse_video_url(url) == (1000002, None, 3000001)


def test_safe_name():
    assert safe_name('BIOH1 [2026 Fall] A/B: "C"?') == "BIOH1 [2026 Fall] A B C"


def test_restore_punctuation_keeps_timing():
    aligned = [Word(0.0, 0.2, "so"), Word(0.2, 0.4, "is"), Word(0.4, 0.6, "the"), Word(0.6, 0.9, "problem"),
               Word(0.9, 1.2, "clear"), Word(2.0, 2.3, "okay")]
    out = restore_punctuation(aligned, "So is the problem clear? Okay.")
    assert [w.text for w in out] == ["So", "is", "the", "problem", "clear?", "Okay."]
    assert [w.start for w in out] == [w.start for w in aligned]


def test_cues_are_readable_and_never_overlap():
    words = [Word(i * 0.3, i * 0.3 + 0.25, f"word{i}" + ("." if i % 9 == 8 else "")) for i in range(200)]
    cues = words_to_cues(words)
    assert all(len(line) <= 42 for c in cues for line in c.lines)
    assert all(c.end - c.start <= 7.5 for c in cues)
    assert all(a.end <= b.start + 1e-9 for a, b in zip(cues, cues[1:]))
    assert to_srt(cues).startswith("1\n00:00:00,000 --> ")
    assert to_vtt(cues).startswith("WEBVTT\n\n00:00:00.000 --> ")
