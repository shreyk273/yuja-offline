# yuja-offline

Keep your YuJa lecture recordings offline and get **much better transcripts** than YuJa's
auto-captions, all on your own Mac.

* Signs in through your school's normal SSO/Duo page in a real browser window. The tool never
  sees your password.
* Pulls the **original recordings** (not the re-encoded stream): the lecture mic plus every
  camera/screen angle. It merges them into one MP4 in sync, with no re-encoding.
* Transcribes locally with **Qwen3-ASR-1.7B** (MLX, Apple Silicon). Nothing is uploaded anywhere.
* Writes `.srt` / `.vtt` subtitles, a readable `.txt`, and word-level `.words.json` next to
  each video. The transcript is also embedded as a subtitle track, and YuJa's own captions
  are saved as `.yuja.srt` for comparison.
* Skips recordings of an empty room (cancelled class, holiday) instead of "transcribing" silence.
* Resumable parallel downloads, so a 600 MB lecture takes seconds on campus Wi-Fi.

## Install

Requirements: an Apple Silicon Mac, [Homebrew](https://brew.sh), and Google Chrome.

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
  BIOH1 01 2026-11-24.mp4          ← all angles + audio + embedded transcript
  BIOH1 01 2026-11-24.srt / .vtt   ← subtitles (VLC/IINA load these automatically)
  BIOH1 01 2026-11-24.txt          ← readable transcript with [h:mm:ss] markers
  BIOH1 01 2026-11-24.words.json   ← every word with start/end time
  BIOH1 01 2026-11-24.yuja.srt     ← YuJa's captions, for comparison
  vocab.txt                          ← optional: course jargon, one term per line
```

**Better jargon:** drop a `vocab.txt` in a course folder (e.g. `Karger`, `amortized`,
`s-t min cut`), or pass `--context "…"`. The course name is always included automatically.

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
