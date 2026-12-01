from pathlib import Path

import pytest

from yuja_offline import media
from yuja_offline.errors import MediaError


def make(path: Path, *args: str) -> Path:
    media.run(["-y", *args, str(path)], "make test media")
    return path


@pytest.fixture
def clips(tmp_path):
    audio = make(tmp_path / "a.mp4", "-f", "lavfi", "-i", "sine=frequency=440:duration=4", "-c:a", "aac")
    quiet = make(tmp_path / "q.mp4", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "4", "-c:a", "aac")
    video = make(tmp_path / "v.mp4", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10:duration=4", "-c:v", "libx264",
                 "-pix_fmt", "yuv420p")
    return audio, quiet, video


def test_probe(clips):
    audio, _, video = clips
    a, v = media.probe(audio), media.probe(video)
    assert (a.audio, a.video, v.audio, v.video) == (1, 0, 0, 1)
    assert 3.5 < a.duration < 4.5


def test_probe_missing(tmp_path):
    with pytest.raises(MediaError):
        media.probe(tmp_path / "nope.mp4")


def test_mux_with_offsets_and_subtitles(clips, tmp_path):
    audio, _, video = clips
    srt = tmp_path / "s.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nhello\n\n")
    out = media.mux([media.Input(audio, 0, "Lecture audio"), media.Input(video, 250, "Angle 1"),
                     media.Input(video, 500, "Angle 2")], tmp_path / "out.mp4")
    info = media.probe(out)
    assert (info.video, info.audio) == (2, 1)
    media.embed_subtitles(out, srt)
    assert "Subtitle" in media.run(["-i", str(out), "-f", "null", "-"], "read").stderr
    assert not list(tmp_path.glob("*.partial*"))


def test_audio_only_mux(clips, tmp_path):
    out = media.mux([media.Input(clips[0], 0, "Lecture audio")], tmp_path / "out.m4a")
    assert media.probe(out).audio == 1


def test_silence_and_wav(clips, tmp_path):
    audio, quiet, _ = clips
    assert media.is_silent(quiet, 4.0) and not media.is_silent(audio, 4.0)
    wav = media.to_asr_wav(audio, tmp_path / "a.wav")
    import wave
    with wave.open(str(wav)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)


def test_frames(clips, tmp_path):
    shots = media.frames(clips[2], tmp_path, every=1.0)
    assert len(shots) >= 3 and 0.85 <= shots[1][0] - shots[0][0] <= 1.05  # real timestamps, ~every 1 s


def test_mux_takes_audio_from_the_chosen_input(tmp_path):
    mic = make(tmp_path / "mic.mp4", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "4", "-c:a", "aac")
    cam = make(tmp_path / "cam.mp4", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=5:duration=4", "-f", "lavfi",
               "-i", "sine=frequency=300:duration=4", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
               "-shortest")
    out = media.mux([media.Input(mic, 0, "Lecture audio"), media.Input(cam, 0, "Angle 1")], tmp_path / "o.mp4",
                    audio_from=1)
    info = media.probe(out)
    assert (info.video, info.audio) == (1, 1) and not media.is_silent(out, 4.0)  # the camera's sound, not the dead mic
    audio_only = media.mux([media.Input(cam, 0, "Angle 1")], tmp_path / "o.m4a", video=False)
    assert media.probe(audio_only).video == 0 and media.probe(audio_only).audio == 1
