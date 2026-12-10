from pathlib import Path

from yuja_offline import media, pipeline
from yuja_offline.yuja import Stream


def S(i, audio_only):
    return Stream(i, f"s{i}", audio_only, f"https://x/{i}.mp4", 0, False)


def test_choose_streams():
    streams = [S(0, True), S(1, False), S(2, False)]
    opt = pipeline.Options(library=Path("."))
    assert [s.index for s in pipeline._choose(streams, opt)] == [0, 1, 2]
    opt.all_angles = False
    assert [s.index for s in pipeline._choose(streams, opt)] == [0, 1]
    opt.video = False
    assert [s.index for s in pipeline._choose(streams, opt)] == [0]
    assert [s.index for s in pipeline._choose([S(5, False), S(6, False)], opt)] == [5]  # no mic: first angle


def test_dead_mic_falls_back_to_camera_audio(tmp_path):
    def make(name, *args):
        p = tmp_path / name
        media.run(["-y", *args, str(p)], "make")
        return p

    mic = make("mic.mp4", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "4", "-c:a", "aac")
    cam = make("cam.mp4", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=5:duration=4", "-f", "lavfi", "-i",
               "sine=frequency=300:duration=4", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest")
    files = [(S(0, True), mic), (S(1, False), cam)]
    infos = {p: media.probe(p) for _, p in files}
    assert pipeline._pick_audio(files, infos) == (1, "ok")
    assert pipeline._pick_audio(files[:1], {mic: infos[mic]}) == (0, "silent")
    assert pipeline._pick_audio([(S(2, False), make("v.mp4", "-f", "lavfi", "-i", "testsrc=duration=2", "-c:v",
                                                    "libx264", "-pix_fmt", "yuv420p"))],
                                {tmp_path / "v.mp4": media.Info(2, 1, 0)}) == (None, "none")


def test_transcribe_job_end_to_end_with_fake_engine(tmp_path, monkeypatch):
    """The whole transcription path (prepare -> engine -> silence filter -> outputs -> state -> digest)."""
    from yuja_offline import transcribe as asr
    from yuja_offline.captions import Word
    from yuja_offline.library import CourseFolder
    from yuja_offline.yuja import Course

    folder = CourseFolder(tmp_path / "lib" / "C")
    name = folder.name(7, "Lecture 3.1 Intro", "2026-01-01")
    mp4 = folder.file(name, ".mp4")
    media.run(["-y", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=5:duration=6", "-f", "lavfi", "-i",
               "sine=frequency=300:duration=3", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
               str(mp4)], "make")  # 3 s of tone, then 3 s of silence
    folder.update(7, media=mp4.name, has_video=True, audio="ok")

    def fake(wav, *, engine=None, context="", on_progress=None):
        assert wav.exists() and "Introduction to Biology" in context
        on_progress and on_progress(1.0)
        return [Word(0.2, 0.6, "Hello"), Word(0.7, 1.0, "class."), Word(4.5, 5.0, "phantom")], {
            "engine": "fake", "model": "org/fake-1"}

    monkeypatch.setattr(asr, "transcribe", fake)
    course = Course(1, "BIO 101", "BIO-101-01", "2026 Fall", "Introduction to Biology", 0)
    job = pipeline.Job(pipeline.Target(7, course=course), folder, name, mp4, "Lecture 3.1 Intro", "2026-01-01", "ok")
    prepared = pipeline.prepare(mp4, folder.work_dir(7))
    pipeline.transcribe_job(job, prepared, pipeline.Options(library=tmp_path / "lib"))

    md = folder.file(name, ".md").read_text()
    assert "Hello class." in md and "phantom" not in md  # word inside the silent tail was dropped
    assert folder.file(name, ".srt").exists() and folder.file(name, ".words.json").exists()
    assert '"generator": "yuja-offline' in folder.file(name, ".words.json").read_text()
    assert folder.entry(7)["transcript"] == "done" and not folder.work_dir(7).exists()
    assert (folder.path / "_All lectures - BIO-101-01.md").exists()
    assert "Subtitle" in media.run(["-i", str(mp4), "-f", "null", "-"], "read").stderr


def test_slide_reading_never_hangs_or_raises(tmp_path, monkeypatch):
    from yuja_offline import slides

    assert slides.read(tmp_path / "missing.mp4") == []  # child fails cleanly
    clip = tmp_path / "v.mp4"
    media.run(["-y", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=5:duration=30", "-c:v", "libx264", "-pix_fmt",
               "yuv420p", str(clip)], "make")
    assert slides.read(clip, timeout=0.01) == []  # stalled child is killed, no slides
    assert slides.amounts([clip, clip], timeout=0.01) == [0, 0]
    assert isinstance(slides.read(clip), list)  # the real thing works end to end


def test_signed_out_mid_batch_still_transcribes_what_was_downloaded(tmp_path, monkeypatch):
    import pytest

    from yuja_offline.errors import NotSignedIn
    from yuja_offline.library import CourseFolder

    class FakeYuJa:
        def keep_alive(self):
            return lambda: None

        def ensure_signed_in(self):
            raise NotSignedIn()

        def signed_in(self):
            return False

    fetched, transcribed = [], []

    def fake_fetch(yj, t, opt):
        if t.video_pid == 2:
            raise NotSignedIn()
        fetched.append(t.video_pid)
        folder = CourseFolder(tmp_path / "Other videos")
        return pipeline.Job(t, folder, f"L{t.video_pid}", tmp_path / f"L{t.video_pid}.mp4", "L", "", "ok")

    monkeypatch.setattr(pipeline, "fetch", fake_fetch)
    monkeypatch.setattr(pipeline, "_transcribe_all", lambda jobs, opt, report: transcribed.extend(
        j.target.video_pid for j in jobs))
    with pytest.raises(NotSignedIn):
        pipeline.run(FakeYuJa(), [pipeline.Target(i) for i in (1, 2, 3)], pipeline.Options(library=tmp_path))
    assert fetched == [1] and transcribed == [1]  # stopped at 2, never tried 3, still transcribed 1


def test_one_refused_video_does_not_stop_the_batch(tmp_path, monkeypatch):
    from yuja_offline.errors import NotSignedIn
    from yuja_offline.library import CourseFolder

    class FakeYuJa:  # the session is fine; YuJa just refuses video 2
        def keep_alive(self):
            return lambda: None

        def ensure_signed_in(self):
            pass

        def signed_in(self):
            return True

    fetched = []

    def fake_fetch(yj, t, opt):
        if t.video_pid == 2:
            raise NotSignedIn()
        fetched.append(t.video_pid)
        return pipeline.Job(t, CourseFolder(tmp_path / "x"), f"L{t.video_pid}", tmp_path / "f.mp4", "L", "", "ok")

    monkeypatch.setattr(pipeline, "fetch", fake_fetch)
    monkeypatch.setattr(pipeline, "_transcribe_all", lambda jobs, opt, report: None)
    report = pipeline.run(FakeYuJa(), [pipeline.Target(i) for i in (1, 2, 3)], pipeline.Options(library=tmp_path))
    assert fetched == [1, 3] and [f[0] for f in report.failed] == ["2"]


def test_transcribe_all_prepares_ahead_and_reports(tmp_path, monkeypatch):
    from yuja_offline import transcribe as asr
    from yuja_offline.captions import Word
    from yuja_offline.library import CourseFolder

    folder = CourseFolder(tmp_path / "C")
    jobs = []
    for pid in (1, 2):
        name = folder.name(pid, f"Lecture {pid}", "2026-01-0{pid}")
        mp4 = folder.file(name, ".mp4")
        media.run(["-y", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=5:duration=3", "-f", "lavfi", "-i",
                   "sine=frequency=300:duration=3", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                   str(mp4)], "make")
        folder.update(pid, media=mp4.name, has_video=True, audio="ok")
        jobs.append(pipeline.Job(pipeline.Target(pid), folder, name, mp4, f"Lecture {pid}", "", "ok"))
    monkeypatch.setattr(asr, "default_engine", lambda: "fake")
    monkeypatch.setattr(asr, "transcribe", lambda wav, **kw: ([Word(0.2, 0.6, "Hi.")], {"engine": "fake"}))
    report = pipeline.Report()
    pipeline._transcribe_all(jobs, pipeline.Options(library=tmp_path), report)
    assert report.transcribed == [j.name for j in jobs] and not report.failed
    assert all(folder.entry(pid)["transcript"] == "done" for pid in (1, 2))
