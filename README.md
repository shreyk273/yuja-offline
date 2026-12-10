# yuja-offline

A command-line tool that downloads your YuJa lecture recordings so you can watch them offline.
It can also make new transcripts of them on your own computer, using the open Qwen3-ASR speech models.

It works with any school that uses YuJa. You give it your school's YuJa address and sign in
through your school's normal login page.

This is for recordings your own account is allowed to watch. It uses the same requests the YuJa
web player makes, with your session. It is not affiliated with or endorsed by YuJa. Your school
or instructor may have rules about downloading recordings; follow them, and don't share
recordings you were not allowed to share.

## Requirements

- macOS or Linux. Windows is not supported.
- [uv](https://docs.astral.sh/uv/). It installs Python 3.12 for you if needed.
- A desktop session with a visible browser window, for signing in.
- Internet access.

You do not need to install ffmpeg. A copy comes with the `imageio-ffmpeg` package.

Downloading works on every supported system. Transcription needs one of:

- A Mac with Apple Silicon (M1 or newer) and macOS 14 or newer. The first run downloads the
  models: 8.4 GB on Macs with more than 12 GB of memory, 3.7 GB on smaller ones.
- Linux with an NVIDIA GPU and CUDA drivers. The default backend uses about 11 GB of GPU memory.

Reading slide text from the video (used to help the transcript with technical terms) works on
macOS only.

Transcription is tuned for English.

## Install

### macOS

Clone the repository, or download it as a zip from GitHub and unzip it. Then in Terminal:

```
cd yuja-offline
bash install.sh
```

This installs a private copy of uv and the `yuja` command into `~/.local/bin`, and puts a
"YuJa Offline" launcher on your Desktop. It does not need Homebrew or an admin password. You can
also double-click `Install.command`. If macOS blocks it, see `READ ME FIRST.txt`.

To remove it, run `bash uninstall.sh`. Your downloaded lectures are kept.

### Linux

```
git clone https://github.com/shreyk273/yuja-offline.git
cd yuja-offline
uv sync
uv run yuja doctor
```

For transcription on an NVIDIA GPU, install the extra packages (several GB):

```
uv sync --extra cuda
```

Run every command below as `uv run yuja ...` from the project folder.

The first sign-in may download a copy of Chromium (about 150 MB) if Chrome or Edge is not
installed. On some Linux systems that browser needs extra system libraries. If it fails to start,
run `uv run playwright install-deps chromium` (it uses sudo).

## Signing in

```
yuja login yourschool.yuja.com
```

Use the address you see in your browser when you watch a lecture. It may be a `yuja.com` address
or your school's own domain.

A browser window opens. Sign in as you normally do (SSO, Duo and so on). The tool never sees your
password. When you reach YuJa, the window closes and the session cookies are saved.

The session and settings are stored in:

- macOS: `~/Library/Application Support/yuja-offline/`
- Linux: `~/.local/share/yuja-offline/`

Set `YUJA_OFFLINE_HOME` to use a different folder. The cookie file is readable only by your user.

YuJa sessions expire after some idle time. The tool tries to renew the session on its own. If it
can't, it opens the sign-in window again, or tells you to run `yuja login`.

`yuja logout` deletes the saved session and the sign-in browser profile.

## Commands

Run `yuja` with no arguments for a guided mode that asks questions and downloads what you pick.

```
yuja login [SITE]               sign in
yuja logout                     forget the sign-in
yuja courses [--term "2026 Fall"]
                                list your course channels
yuja lectures "BIO 101"         list a course's recordings and which ones you already have
yuja get TARGET...              download (and transcribe) lectures
yuja transcribe FILE...         transcribe local audio or video files
yuja follow "BIO 101"           add a course to `yuja sync`
yuja unfollow "BIO 101"         remove it
yuja sync                       get new lectures from every followed course
yuja doctor                     check the setup
```

A target for `yuja get` is a course code, or a link to one video copied from the browser:

```
yuja get "BIO 101"
yuja get "BIO 101 2025 Winter"
yuja get "https://yourschool.yuja.com/V/Video?v=...&node=..."
```

Options for `yuja get`:

```
--pick all|new|"last 3"|"1,4,6-9"   which lectures (numbers as shown by `yuja lectures`)
--last N                            only the N most recent
--since YYYY-MM-DD                  only lectures from that date on
--audio-only                        keep only the audio
--main-angle                        keep only the first camera or screen angle
--no-transcribe                     download only
--context "term, term"              words to help the transcript
--out FOLDER                        where to save
--redo                              download and transcribe again
```

Lectures you already have are skipped. Interrupted downloads resume. Only one download runs at a
time.

## Output

Lectures are saved to `~/Movies/YuJa` on macOS and `~/Videos/YuJa` on Linux, one folder per
course. For each lecture:

```
<lecture>.mp4          all camera/screen angles as separate video tracks, the audio,
                       and the transcript as a subtitle track
<lecture>.srt, .vtt    subtitles
<lecture>.md           transcript with timestamps (and slide text on macOS)
<lecture>.words.json   every word with its start and end time
<lecture>.yuja.srt     YuJa's own captions, if it has them
```

Each course folder also gets `_All lectures - <course>.md` with all transcripts in one file.

The first video track is the angle that shows the slides, because some players only play the
first track. VLC and IINA can switch tracks.

## Transcription

The engine is chosen automatically:

- `qwen3` on Apple Silicon Macs (MLX).
- `qwen3-cuda` on Linux with an NVIDIA GPU (the `qwen-asr` package with PyTorch).

Both use Qwen3-ASR for the text and Qwen3-ForcedAligner for word timings. Audio is decoded in
30-second pieces. Pieces where the model repeated the hint, looped, or stopped early are decoded
again, and words "heard" during silence are dropped.

The course name and any slide text are passed to the model as a hint. To add your own terms,
put a `vocab.txt` file (one term per line) in the course folder, or pass `--context`.

Settings for `qwen3-cuda`, as environment variables:

- `YUJA_CUDA_BACKEND=vllm` uses vLLM instead of transformers. It is faster for many lectures in
  one run but takes about 21 GB of GPU memory. Install it with `uv sync --extra vllm`
  (x86_64 only).
- `YUJA_CUDA_BATCH` sets how many pieces are decoded together (default 16, or 64 with vLLM).
- `YUJA_VLLM_GPU_FRACTION` sets vLLM's share of GPU memory (default 0.4).

Models are stored in the Hugging Face cache (`~/.cache/huggingface`).

## Limits

- It only reaches recordings your account can already watch in YuJa.
- It depends on YuJa's web API, which is not documented and may change.
- Signing in needs a graphical browser window. It does not work on a headless server.
- Transcription is not available on Intel Macs, macOS 13 or older, Linux without an NVIDIA GPU,
  or Windows. Downloading still works on Intel Macs and Linux.
- Tested at one school. Other YuJa sites may differ.

## Logs

- macOS: `~/Library/Logs/yuja-offline.log`
- Linux: `~/.local/share/yuja-offline/yuja-offline.log`

Signed links and tokens are removed from the log.

## Development

```
uv sync
uv run pytest
```

## License

MIT. See `LICENSE`.
