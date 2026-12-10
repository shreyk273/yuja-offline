from yuja_offline.library import CourseFolder, safe_name, transcript_finished


def test_safe_name():
    assert safe_name('BIO-101 [2026 Fall] A/B: "C"?') == "BIO-101 [2026 Fall] A B C"
    assert safe_name("../../etc/passwd") == "etc passwd"
    assert safe_name("-rf .hidden") == "rf .hidden"
    assert safe_name("Lecture‮gnp.exe") == "Lecture gnp.exe"  # bidi override removed
    assert safe_name("") == "untitled" and safe_name("...") == "untitled"
    assert len(safe_name("é" * 300).encode()) <= 120


def test_dotted_and_duplicate_titles_never_collide(tmp_path):
    f = CourseFolder(tmp_path / "c")
    a = f.name(1, "Lecture 3.1 Sorting", "2026-01-01")
    b = f.name(2, "Lecture 3.2 Heaps", "2026-01-01")
    c = f.name(3, "Lecture 3.1 Sorting", "2026-01-01")
    assert len({a, b, c}) == 3 and c.endswith("[3]")
    assert f.file(a, ".mp4").name == "2026-01-01 Lecture 3.1 Sorting.mp4"  # no with_suffix truncation
    assert f.name(1, "Renamed", "2026-01-02") == a  # stable across runs
    assert CourseFolder(tmp_path / "c").name(2, "x", "y") == b  # persisted


def test_done_tracks_video_and_transcript_separately(tmp_path):
    f = CourseFolder(tmp_path / "c")
    n = f.name(1, "L", "2026-01-01")
    assert not f.done(1, False, False)
    f.file(n, ".m4a").write_bytes(b"x")
    f.update(1, media=f"{n}.m4a", has_video=False)
    assert f.done(1, False, False) and not f.done(1, True, False)  # audio-only, then video wanted
    f.file(n, ".mp4").write_bytes(b"x")
    f.update(1, media=f"{n}.mp4", has_video=True, audio="ok")
    assert f.done(1, True, False) and not f.done(1, True, True)
    f.update(1, transcript="no-speech")
    assert f.done(1, True, True)
    assert transcript_finished({"audio": "none"}) and transcript_finished({"transcribed": True})
    f.update(9, not_video=True)
    assert f.done(9, True, True)


def test_corrupt_state_is_set_aside(tmp_path):
    d = tmp_path / "c"
    d.mkdir()
    (d / ".yuja-offline.json").write_text("{not json")
    f = CourseFolder(d)
    assert f.state == {} and (d / ".yuja-offline.json.broken").exists()
    f.update(5, title="ok")
    assert CourseFolder(d).entry(5)["title"] == "ok"


def test_old_state_format_is_reused(tmp_path):
    d = tmp_path / "c"
    f = CourseFolder(d)
    (d / "Lecture 2026-11-24.mp4").write_bytes(b"x")
    f.update(42, media=str(d / "Lecture 2026-11-24.mp4"), transcribed=True)  # v0.1 format: absolute path
    assert f.name(42, "Lecture 2026-11-24", "2026-11-24") == "Lecture 2026-11-24"
    assert f.done(42, True, True)


def test_digest_orders_by_posting_date(tmp_path):
    f = CourseFolder(tmp_path / "c")
    for pid, date in ((2, "2026-02-01"), (1, "2026-01-01")):
        n = f.name(pid, f"L{pid}", date)
        f.file(n, ".md").write_text(f"# {n}\n\nbody {pid}\n")
        f.update(pid, transcript="done", posted=date)
    [out] = f.write_digest("BIO/CHEM 101")  # "/" in a course code must not create a sub-folder
    text = out.read_text()
    assert out.parent == f.path and text.index("body 1") < text.index("body 2")


def test_digest_splits_into_chat_sized_parts(tmp_path, monkeypatch):
    import yuja_offline.library as lib

    monkeypatch.setattr(lib, "DIGEST_PART_CHARS", 100)
    f = CourseFolder(tmp_path / "c")
    for pid in range(1, 4):
        n = f.name(pid, f"L{pid}", f"2026-01-0{pid}")
        f.file(n, ".md").write_text(f"# {n}\n\n" + "x" * 80 + "\n")
        f.update(pid, transcript="done", posted=f"2026-01-0{pid}")
    parts = f.write_digest("C")
    assert [p.name for p in parts] == [f"_All lectures - C (part {i} of 3).md" for i in (1, 2, 3)]
    assert len(f.write_digest("C")) == 3 and len(list(f.path.glob("_All*"))) == 3  # no stale parts
