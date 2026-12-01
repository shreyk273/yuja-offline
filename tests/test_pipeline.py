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
    assert pipeline._pick_audio(files, infos, 4.0) == (1, "ok")
    assert pipeline._pick_audio(files[:1], {mic: infos[mic]}, 4.0) == (0, "silent")
    assert pipeline._pick_audio([(S(2, False), make("v.mp4", "-f", "lavfi", "-i", "testsrc=duration=2", "-c:v",
                                                    "libx264", "-pix_fmt", "yuv420p"))],
                                {tmp_path / "v.mp4": media.Info(2, 1, 0)}, 2.0) == (None, "none")
