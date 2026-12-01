from urllib.parse import quote

import pytest

from yuja_offline.auth import site_candidates
from yuja_offline.errors import YujaError
from yuja_offline.interactive import parse_selection
from yuja_offline.yuja import parse_video_url


@pytest.mark.parametrize("url,expected", [
    ("https://example.yuja.com/V/Video?v=1234567&node=7654321&a=1&autoplay=1", (1234567, 7654321, 1)),
    ("https://example.yuja.com/V/Video?v=2345678&a=1111111", (2345678, None, 1111111)),
    ("https://school.yuja.com/V/Watch?v=123#t=30", (123, None, None)),
    (" <https://media.example.edu/V/Video?v=5&node=6> ", (5, 6, None)),
])
def test_video_links(url, expected):
    assert parse_video_url(url) == expected


def test_lms_wrapped_link():
    inner = "https://example.yuja.com/V/Video?v=2345678&a=1111111"
    assert parse_video_url("https://media.example.edu/LMSEntry.jsp?redirectURL=" + quote(inner, safe="")) == (
        2345678, None, 1111111)


@pytest.mark.parametrize("bad", ["https://media.example.edu/P/VideoManagement/MediaLibrary", "hello", "?v=abc"])
def test_not_a_video_link(bad):
    with pytest.raises(YujaError):
        parse_video_url(bad)


@pytest.mark.parametrize("text,expected", [
    ("school", ["https://school.yuja.com"]),
    ("media.example.edu", ["https://media.example.edu"]),
    ("https://media.example.edu/V/Video?v=1", ["https://media.example.edu"]),
    ("media.example.edu/P/VideoManagement", ["https://media.example.edu"]),
])
def test_site_candidates(text, expected):
    assert site_candidates(text) == expected


def test_selection():
    assert parse_selection("all", 5) == [1, 2, 3, 4, 5]
    assert parse_selection("new", 5, {1, 2}) == [3, 4, 5]
    assert parse_selection("", 3, {3}) == [1, 2]
    assert parse_selection("last 2", 5) == [4, 5]
    assert parse_selection("1, 3 5-7", 6) == [1, 3, 5, 6]
    assert parse_selection("9-7", 10) == [7, 8, 9]
    with pytest.raises(ValueError):
        parse_selection("first", 5)
