# yuja-offline

Download your YuJa lecture recordings to watch in any player, and get **much better
transcripts** than YuJa's auto-captions, all on your own Mac.

- **Signs in like you do:** your school's normal SSO/Duo page in a real browser window. The tool never sees your password.
- **Original quality:** the lecture mic plus every camera/screen angle, merged into one MP4 in sync, with no re-encoding.
- **Better transcripts, locally:** Qwen3-ASR-1.7B on Apple Silicon. Nothing is uploaded anywhere.
- **Reads the slides** (Apple Vision OCR): slide terms steer the transcript toward the right jargon, and slide
  text appears in the transcript.
- **AI-ready Markdown:** one `.md` per lecture (plus one per course) to drag into ChatGPT or Claude.
- **Robust:** downloads resume, finished lectures are skipped, an empty-room recording isn't "transcribed",
  and one bad lecture never stops the rest.

## Install

Works on any Mac (Apple Silicon or Intel, Chrome, Edge or just Safari). No Homebrew, Xcode or admin
password needed.

1. Double-click **Install.command** (or, in Terminal: `bash install.sh`).
2. Double-click **YuJa Offline** on your Desktop, or type `yuja` in a new Terminal window.

If macOS says it "cannot verify" Install.command, see **READ ME FIRST.txt**.

| | Apple Silicon (M1+), macOS 14+ | Intel Mac, or macOS 13 and older |
|---|---|---|
| Download lectures | ✓ | ✓ |
| Transcripts, slide reading, AI-ready Markdown | ✓ (one-time model download: 8.4 GB; 3.7 GB on 8 GB Macs) | — |

Transcription is set up for lectures in English.

**Uninstall:** double-click **Uninstall.command** (or `bash uninstall.sh`). Your downloaded lectures are kept.

### Linux with an NVIDIA GPU

The same speech models also run on NVIDIA GPUs (engine `qwen3-cuda`, picked automatically):

```bash
git clone <this repo> && cd yuja-offline
uv sync --extra cuda
uv run yuja transcribe lecture.mp4        # or: uv run yuja get …  after  uv run yuja login …
```

On an RTX 4090, a 95-minute lecture takes about 50 s, versus about 8.5 min on an M5 MacBook. Lectures
go to `~/Videos/YuJa`. A handy split: download on the Mac, which holds the YuJa sign-in, copy the
`.mp4` across (e.g. `scp`), and transcribe on the PC. Sign-in cookies never leave the
Mac. For a large backlog in one run, `uv sync --extra vllm` plus `YUJA_CUDA_BACKEND=vllm` brings
each lecture after the first down to about 15 s. It needs ~21 GB of VRAM and ~40 s to start.

## Use

The easiest way is the guided mode: run `yuja` with nothing after it. It asks for your school's YuJa
address, opens a sign-in window, lists your courses, and downloads what you pick.

Or use commands:

```bash
yuja login yourschool.yuja.com      # once (the address you see when watching a lecture)
yuja courses --term "2026 Fall"     # your course channels
yuja lectures "BIOH1"             # what's in a course, and what you already have

yuja get "BIOH1"                  # every lecture of the course (skips what you have)
yuja get "BIOH1" --pick new       # only new ones   (also: --pick "last 3", --pick "1,4,6-9")
yuja get "BIOH1 2025 Winter"      # an older offering of the same course
yuja get "BIOH1" --no-transcribe  # videos only
yuja get "BIOH1" --audio-only     # small files: audio + transcript
yuja get "https://yourschool.yuja.com/V/Video?v=…&node=…"   # one video, by its link

yuja follow "BIOH1"               # then after each class:
yuja sync

yuja transcribe recording.m4a       # transcribe any local audio/video file
yuja doctor                         # check that everything works
yuja logout                         # forget your sign-in on this Mac
```

Files land in `~/Movies/YuJa/<course>/`:

```
_All lectures - BIOH1-01.md        every transcript in one file, for whole-course questions
BIOH1 01 2026-11-24.mp4            all angles + audio + transcript as a subtitle track
BIOH1 01 2026-11-24.md             AI-ready transcript with slide text
BIOH1 01 2026-11-24.srt / .vtt     subtitles, word for word (VLC/IINA load them automatically)
BIOH1 01 2026-11-24.words.json     every word with its time, plus the slides
BIOH1 01 2026-11-24.yuja.srt       YuJa's own captions, for comparison
vocab.txt                            optional: course jargon, one term per line
```

**Several camera angles:** each becomes a video track; switch with *Video → Video Track* in VLC or IINA. The
angle showing the slides is put first, since QuickTime only plays the first one.

**Signing in again:** YuJa signs you out after about 30 idle minutes. If you're at the keyboard, the sign-in
window simply opens again and the download continues; otherwise `yuja login` and run the same command.
Finished work is never redone.

**Using a transcript with an AI:** drag the lecture's `.md` (about 16k tokens for 95 minutes) or the course's
`_All lectures` file into the chat. The header tells the AI what it is reading; `[h:mm:ss]` marks let it
point you to the moment in the video.

**Jargon:** slide titles and terms are used automatically. For lectures without slides, add a `vocab.txt`
to the course folder or pass `--context "Dijkstra, amortized, …"`.

## How it works

YuJa's own web player calls a handful of JSON endpoints after you sign in. This tool calls the same ones
with your session, so it can only reach recordings your account can already watch (see `yuja.py`).

Transcription runs Qwen3-ASR (1.7B on Macs with 16 GB or more, 0.6B on 8 GB Macs) over ~30 s chunks with
the slide terms as a hint, then double-checks itself: chunks where the model echoed the hint, looped or
stopped early, and stretches where the microphone hears speech but no words came out, are decoded again
without the hint, and anything "heard" during dead silence is dropped (see `asr_guard.py`). Slide text is
read with Apple Vision in a separate, time-limited process; handwriting that OCR turns into gibberish is
filtered out with the macOS spell checker.

Your session lives in `~/Library/Application Support/yuja-offline/` (private to your user), never in the
library or this repo. Logs: `~/Library/Logs/yuja-offline.log` (signed links and tokens are redacted).

## Sharing it

The repo is private. To give it to a friend, commit, run `scripts/make-zip.sh` (it writes
`YuJa Offline.zip` to your Desktop) and send them the zip. They unzip it, then follow READ ME FIRST.txt.
They don't need git, a GitHub account, Homebrew or an admin password.

## Fair use

This is for your own studying and accessibility, for example as part of a disability accommodation.
Don't redistribute course recordings. Instructors and schools set their own rules about downloads.

## Development

```bash
uv sync && uv run pytest
```

## License

MIT
