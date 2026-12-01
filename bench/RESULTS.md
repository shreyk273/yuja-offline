# CUDA vs Apple Silicon: BIOH1 01 2026-11-24 (5701 s of audio)

Identical input: `00-audio.mp4` → `media.to_asr_wav()` (16 kHz mono), context
`"BIOH1-01 Introduction to Biology"`, Qwen3-ASR-1.7B + Qwen3-ForcedAligner-0.6B.

| machine / engine | model load | wav → words | total, first lecture | each extra lecture | peak VRAM |
|---|---|---|---|---|---|
| M5 16 GB, `qwen3` (MLX, 0.6B draft) | incl. | incl. | **510 s** | ~500 s | (unified) |
| RTX 4090, `qwen3-cuda` transformers, batch 16 | 11 s | 34 s | **~50 s** (10x) | 34 s (15x) | 11.0 GB |
| RTX 4090, `qwen3-cuda` vLLM, batch 64 | 38 s | 18 s (14 s warm) | ~61 s (8x) | 14 s (37x) | 20.9 GB |

Totals include the 4 s WAV conversion. transformers gives identical output run to run;
vLLM output varies slightly between runs (batched kernels).

Agreement with the Mac transcript (`bench/diff_words.py`, ignoring um/uh): 94.3 %
(transformers) and ~94 % (vLLM); the two CUDA backends agree 96.6 % with each other. The
differences are ambiguous words both ways ("hiring phase" vs "hiding face", "Mark Vinogradty"
vs "Markov inequality"), with no dropped stretches. Timestamps on matching words: median
drift 30 ms, p95 ~300 ms.

**Why 30 s chunks.** With timestamps on, qwen-asr cuts into 180 s chunks by default. On
this lecture the model stopped early twice inside one (66.6-68.7 min and 86.9-89.5 min) and
~600 words were silently lost. `asr_cuda` now cuts into ~30 s pieces at quiet points, like
mlx-qwen3-asr, and batches them.

## With asr_guard (on master 4749fa3: repairs in asr_mlx order and hint policy, transformers backend)

Same WAV and context. ~9.5 s load + 34-39 s (run-to-run spread), plus 4 s for the WAV and 1.9 s for `media.silences`,
comes to **~50-55 s end to end**. Peak VRAM 14.9-15.5 GB. Output is deterministic. 10,775 words, with no context
echo left.

- **Echo:** seven ~30 s windows at 56:13-59:47 were flagged (the Mac's run1 flagged eight around
  56:30-60:00). It's a break in the lecture with no speech energy (`has_speech` is false), so the
  words are dropped without re-decoding: 4 → 0 words each.
- **46:01 (the Mac's one real gap):** not flagged. The CUDA first pass already has those words.
- **Gaps:** 23 pauses (board writing, 6-20 s) still pass the 0.4-active test on qwen-asr's tight word
  timings. The insert gate (≥3 non-filler words or ≥0.4 words/s) rejects every one, so nothing is
  added. The re-decodes cost < 2 s in total.
- **drop_in_silence** (46 silent spans on the raw audio) removed 0 words: the guards had already
  cleaned the break.
- Agreement with the Mac's run1 transcript is 93.6 %. That run predates the guards and still contains
  its echo words.
