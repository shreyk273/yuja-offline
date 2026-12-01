"""qwen3-cuda engine. Skipped entirely where torch isn't installed (every Mac install)."""

import pytest

pytest.importorskip("torch")

from yuja_offline import asr_cuda, transcribe  # noqa: E402
from yuja_offline.errors import TranscriptionUnavailable  # noqa: E402


def test_registered_and_importable():
    assert transcribe.ENGINES["qwen3-cuda"][0] == "yuja_offline.asr_cuda"
    assert "qwen3-cuda" in transcribe.available()


def test_backend_defaults_to_transformers(monkeypatch):
    monkeypatch.delenv("YUJA_CUDA_BACKEND", raising=False)
    assert asr_cuda.backend() == "transformers"


def test_backend_rejects_unknown(monkeypatch):
    monkeypatch.setenv("YUJA_CUDA_BACKEND", "tensorrt")
    with pytest.raises(TranscriptionUnavailable):
        asr_cuda.backend()


def test_no_gpu_is_a_friendly_error(monkeypatch, tmp_path):
    monkeypatch.setattr(asr_cuda, "available", lambda: False)
    with pytest.raises(TranscriptionUnavailable, match="NVIDIA"):
        asr_cuda.transcribe(tmp_path / "x.wav", "")


class _FakeModel:
    """Stands in for Qwen3ASRModel: echoes the context on a piece when given one."""

    class _R:
        def __init__(self, text, n):
            self.text = text
            words = text.split()
            self.time_stamps = [type("It", (), {"text": w, "start_time": i * n / len(words),
                                                "end_time": (i + 1) * n / len(words)})() for i, w in enumerate(words)]

    WORDS = "so the min cut here is small because each contraction keeps it with good probability".split()

    def __init__(self):
        self.calls = 0

    def transcribe(self, audio, context, language, return_time_stamps):
        out = []
        for (wav, sr), ctx in zip(audio, context):
            n = len(wav) / sr
            self.calls += 1
            k = self.calls % len(self.WORDS)
            text = " ".join(self.WORDS[k:] + self.WORDS[:k])  # different words per piece, like real speech
            if ctx and n > 20:  # the failure mode asr_guard exists for
                text += " " + " ".join([ctx] * 4)
            out.append(self._R(text, n))
        return out


def _speechlike(seconds: float, silent_from: float | None = None):
    """Noise in 200 ms bursts (syllable-like energy swings), optionally dead air after ``silent_from``."""
    import numpy as np

    sr = 16_000
    t = np.arange(int(seconds * sr)) / sr
    env = np.where((t // 0.2) % 2 == 0, 0.3, 0.003)
    if silent_from is not None:
        env[t >= silent_from] = 0.0005
    return (env * np.random.default_rng(0).standard_normal(len(t))).astype(np.float32)


def test_repair_pass_removes_context_echo():
    import numpy as np

    wav = _speechlike(70)
    ctx = "BIOH1-01 Introduction to Biology"
    model = _FakeModel()
    pieces = asr_cuda._decode(model, wav, 0.0, ctx, batch=4)
    words = [w for p in pieces for w in p.words]
    assert any("Algorithms" in w.text for w in words)
    fixed, repairs = asr_cuda._repair(model, wav, words, pieces, ctx, 4, None)
    echoed = [p for p in pieces if "Algorithms" in p.text]
    assert [r["reason"] for r in repairs] == ["echo"] * len(echoed)
    assert not any("Algorithms" in w.text for w in fixed)
    assert sum(w.text.strip(".,") == "contraction" for w in fixed) >= len(pieces)  # speech kept


def test_echo_over_silence_is_dropped_not_redecoded():
    wav = _speechlike(60, silent_from=30)  # second half is a break in the lecture
    ctx = "BIOH1-01 Introduction to Biology"
    model = _FakeModel()
    pieces = asr_cuda._decode(model, wav, 0.0, ctx, batch=4)
    words = [w for p in pieces for w in p.words]
    calls = model.calls
    fixed, repairs = asr_cuda._repair(model, wav, words, pieces, ctx, 4, None)
    silent = [r for r in repairs if r["start"] >= 29]
    assert silent and all(r["words_after"] == 0 for r in silent)
    assert model.calls > calls  # the voiced region was re-decoded…
    assert all(not (r["start"] <= w.start < r["end"]) for r in silent for w in fixed)  # …the break was not
    assert not any("Algorithms" in w.text for w in fixed)
