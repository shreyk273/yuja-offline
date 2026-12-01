"""Time the qwen3-cuda engine on one WAV: model load, ASR + alignment, peak VRAM.

    uv run python bench/cuda_bench.py lecture.wav "BIOH1-01 Introduction to Biology" out.words.json

Peak VRAM is sampled from nvidia-smi (vLLM runs in a child process), minus the
usage before the run.
"""

import json
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path


def vram_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.split()[0])


def main() -> None:
    wav, ctx, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    from yuja_offline import asr_cuda

    base = vram_mib()
    peak = [base]
    stop = threading.Event()

    def sample() -> None:
        while not stop.is_set():
            peak[0] = max(peak[0], vram_mib())
            time.sleep(0.2)

    threading.Thread(target=sample, daemon=True).start()
    t0 = time.time()
    asr_cuda._load(asr_cuda.backend())
    t1 = time.time()
    words, meta = asr_cuda.transcribe(wav, ctx)
    t2 = time.time()
    # Second run with the model already loaded: what `yuja get` sees for lecture 2+.
    words2, _ = asr_cuda.transcribe(wav, ctx)
    t3 = time.time()
    stop.set()
    meta.update(load_s=round(t1 - t0, 1), transcribe_s=round(t2 - t1, 1), warm_transcribe_s=round(t3 - t2, 1),
                peak_vram_mib=peak[0] - base, words=len(words), deterministic=[w.text for w in words] == [w.text for w in words2])
    out.write_text(json.dumps({"meta": meta, "words": [asdict(w) for w in words]}, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
