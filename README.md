# yuja-offline

Keep your YuJa lecture recordings offline and get **much better transcripts** than YuJa's
auto-captions, all on your own Mac.

* Signs in through your school's normal SSO/Duo page in a real browser window. The tool never
  sees your password.
* Pulls the **original recordings** (not the re-encoded stream): the lecture mic plus every
  camera/screen angle. It merges them into one MP4 in sync, with no re-encoding.
* Transcribes locally with **Qwen3-ASR-1.7B** (MLX, Apple Silicon). Nothing is uploaded anywhere.
* **Reads the slides** with on-device OCR (Apple Vision). Slide titles and terms steer the
  speech model toward the right jargon, and the slide text is placed into the transcript.
* Writes an **AI-ready Markdown transcript** (`.md`) you can drag straight into ChatGPT or Claude.
  It has a header that tells the AI what it's reading, an outline of the slides covered,
  `[h:mm:ss]`-stamped paragraphs, and each slide's text quoted where it appeared.
  A combined `_All lectures - <course>.md` is kept up to date for whole-course questions.
* Also writes `.srt` / `.vtt` subtitles and a word-level `.words.json`. The transcript is
  embedded as a subtitle track, and YuJa's own captions are saved as `.yuja.srt` for comparison.
* Skips recordings of an empty room (cancelled class, holiday) instead of "transcribing" silence.
* Resumable parallel downloads, so a 600 MB lecture takes seconds on campus Wi-Fi.

## Install

Requirements: an Apple Silicon Mac, [Homebrew](https://brew.sh), and Google Chrome.
(A CUDA backend for Linux/NVIDIA is in progress on the `cuda-backend` branch.)

```bash
brew install uv ffmpeg
git clone <this repo> && cd yuja-offline
uv sync
```

The first transcription downloads the speech models (~5 GB) into `~/.cache/huggingface`.

## Use

```bash
uv run yuja login https://yuja.example.edu     # once; your school's YuJa address
uv run yuja courses --term "2026 Fall"         # your course channels
uv run yuja lectures "BIOH1"                 # what's in one course (✓ = already offline)

uv run yuja get "BIOH1" --last 1             # newest lecture: video + transcript
uv run yuja get "BIOH1"                      # the whole course (skips what you already have)
uv run yuja get "https://yuja.example.edu/V/Video?v=…&node=…"   # one video by link
uv run yuja get "BIOH1" --audio-only         # small files: audio + transcript only

uv run yuja follow "BIOH1"                   # then, after each class:
uv run yuja sync

uv run yuja transcribe some-recording.m4a      # transcribe any local file
```

Files land in `~/Movies/YuJa/<course>/`:

```
BIOH1-01 2026 Fall Quarter - Introduction to Biology/
  _All lectures - BIOH1-01.md      ← every lecture in one file, for "explain week 6" questions
  BIOH1 01 2026-11-24.mp4          ← all angles + audio + embedded transcript
  BIOH1 01 2026-11-24.md           ← AI-ready transcript with slide text (drag into a chat)
  BIOH1 01 2026-11-24.srt / .vtt   ← subtitles, verbatim (VLC/IINA load these automatically)
  BIOH1 01 2026-11-24.words.json   ← every word with start/end time + slide OCR
  BIOH1 01 2026-11-24.yuja.srt     ← YuJa's captions, for comparison
  vocab.txt                          ← optional: course jargon, one term per line
```

**Better jargon:** this happens automatically from the slides and course name. For lectures
without slides, drop a `vocab.txt` in the course folder (e.g. `Karger`, `amortized`,
`s-t min cut`) or pass `--context "…"`.

**Using the transcript with an AI:** drag the lecture's `.md` (about 16k tokens for 95 minutes)
or the course's `_All lectures` file into the chat and ask away. For example: "summarize the
argument for why Karger's algorithm succeeds with probability ≥ 2/n², with timestamps". The
`.md` drops "um/uh" and stutters for readability; the `.srt` stays word-for-word.

**Multiple angles:** lectures recorded with several cameras/screens get one video track per
angle. Switch with *Video → Video Track* in VLC or IINA.

## Speech engines

| engine | model | notes |
|---|---|---|
| `qwen3` (default) | Qwen/Qwen3-ASR-1.7B + Qwen3-ForcedAligner | Best accuracy that fits in 16 GB; takes a vocabulary hint; word timestamps |
| `parakeet` | FluidVoice-Labs/fluid-speech-pro-mlx | Much faster, no vocabulary hint. `uv sync --extra parakeet` |

## How it works

YuJa's web player calls a handful of JSON endpoints after you sign in (`VideoListNodeChildrenJSON`,
`VideoJSON`, `VideoSource`, `CaptionFile`). This tool calls the same ones with your own session,
so it can only reach videos your account can already watch. See `src/yuja_offline/yuja.py`.

Your session cookies are kept in `~/Library/Application Support/yuja-offline/` (mode 600),
never in this repo.

## Fair use

This is for your own studying and accessibility, e.g. as part of a disability accommodation.
Don't redistribute course recordings. Instructors and schools set their own rules on
downloads.

## License

MIT
