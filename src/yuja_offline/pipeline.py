"""Download → merge → transcribe, for one lecture at a time."""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TimeRemainingColumn, TransferSpeedColumn

from . import captions, media, slides as slides_mod
from .download import LinkExpired, download, download_hls
from .transcribe import transcribe
from .yuja import Course, Stream, Video, YuJa, safe_name

console = Console()
STATE = ".yuja-offline.json"


@dataclass
class Options:
    out_root: Path
    video: bool = True  # False = audio only
    all_angles: bool = True
    transcribe: bool = True
    engine: str = "qwen3"
    context: str = ""
    keep_streams: bool = False
    connections: int = 8


@dataclass
class Job:
    video: Video
    course: Course | None
    folder: Path
    stem: Path  # folder / "<title>" (no extension)
    media_file: Path | None = None
    asr_source: Path | None = None
    video_files: list[Path] | None = None
    silent: bool = False


def _state(folder: Path) -> dict:
    p = folder / STATE
    return json.loads(p.read_text()) if p.exists() else {}


def _save_state(folder: Path, st: dict) -> None:
    (folder / STATE).write_text(json.dumps(st, indent=1))


def already_done(folder: Path, video_pid: int, need_transcript: bool) -> bool:
    entry = _state(folder).get(str(video_pid))
    if not entry or not Path(entry.get("media", "")).exists():
        return False
    return entry.get("transcribed") or entry.get("silent") or not need_transcript


def _record(job: Job, **kw) -> None:
    st = _state(job.folder)
    e = st.setdefault(str(job.video.video_pid), {})
    e.update(title=job.video.title, posted=job.video.posted_utc, **kw)
    _save_state(job.folder, st)


def _progress() -> Progress:
    return Progress(
        TextColumn("  {task.description}"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=True,
    )


def fetch(yj: YuJa, video_pid: int, node_pid: int | None, auth_code: int | None,
          course: Course | None, opt: Options) -> Job:
    """Download every stream for one lecture and merge them into a single file."""
    v = yj.video(video_pid, node_pid, auth_code)
    folder = opt.out_root / (course.folder_name if course else "Other")
    folder.mkdir(parents=True, exist_ok=True)
    title = v.title if v.date and v.date in v.title else f"{v.date} {v.title}".strip()
    job = Job(v, course, folder, folder / safe_name(title))

    work = folder / ".streams" / str(v.video_pid)
    streams = yj.streams(v)
    audio = [s for s in streams if s.audio_only]
    videos = [s for s in streams if not s.audio_only]
    if not opt.video:
        # Audio-only mode still needs *some* sound: use a video stream if there is no mic stream.
        videos = [] if audio else videos[:1]
    elif not opt.all_angles:
        videos = videos[:1]
    wanted = audio + videos

    console.print(f"[bold]{v.title}[/]  ({v.duration // 60} min, {len(audio)} audio + {len(videos)} video stream(s))")

    files: dict[str, Path] = {}
    for attempt in range(2):
        try:
            with _progress() as prog:
                for i, s in enumerate(wanted):
                    label = "audio" if s.audio_only else f"video {i + 1 - len(audio)}"
                    dest = work / f"{i:02d}-{s.kind}.{'ts.mp4' if s.is_hls else 'mp4'}"
                    task = prog.add_task(label, total=None)
                    if s.is_hls:
                        download_hls(s.url, dest)
                    else:
                        download(s.url, dest, connections=opt.connections,
                                 on_progress=lambda d, t, task=task: prog.update(task, completed=d, total=t))
                    files[s.name] = dest
            break
        except LinkExpired:
            if attempt:
                raise
            console.print("  signed link expired; asking YuJa for fresh ones…")
            streams = yj.streams(v)
            by_name = {s.name: s for s in streams}
            wanted = [by_name.get(s.name, s) for s in wanted]

    # YuJa's own captions, kept for comparison (VLC/IINA list them as a second subtitle track).
    if srt := yj.captions(v):
        job.stem.with_suffix(".yuja.srt").write_text(srt, encoding="utf-8")

    # Pick the audio we'll transcribe: the dedicated mic stream if present.
    src = files[audio[0].name] if audio else next((files[s.name] for s in videos if media.has_audio(files[s.name])), None)
    job.asr_source = src
    job.video_files = [files[s.name] for s in videos if s.name in files]
    if src is not None and media.is_silent(src):
        job.silent = True
        console.print("  [yellow]this recording is silent (empty room / cancelled class?) — skipping transcript[/]")

    inputs = [
        media.Input(files[s.name], s.offset_ms, "Lecture audio" if s.audio_only else f"Angle {n}")
        for n, s in enumerate(wanted, start=1 - len(audio))
    ]
    out = job.stem.with_suffix(".mp4" if any(not s.audio_only for s in wanted) else ".m4a")
    media.mux(inputs, out)
    job.media_file = out
    _record(job, media=str(out), silent=job.silent, streams=[s.name for s in wanted])
    console.print(f"  saved [green]{out}[/]")
    return job


def build_context(job: Job, extra: str, slide_terms: str = "") -> str:
    parts = []
    if job.course:
        parts.append(f"{job.course.code} {job.course.name}")
    vocab = job.folder / "vocab.txt"  # optional: one term per line, per course
    if vocab.exists():
        parts.append(" ".join(l.strip() for l in vocab.read_text().splitlines() if l.strip() and not l.startswith("#")))
    if extra:
        parts.append(extra)
    if slide_terms:
        parts.append(slide_terms)
    return ". ".join(p for p in parts if p)


def _slides_for(job: Job) -> list:
    """OCR the angle that shows the most text (the screen/slides capture, not the room camera)."""
    vids = [v for v in (job.video_files or []) if v.exists()]
    if not vids:
        return []
    try:
        best = vids[0] if len(vids) == 1 else max(vids, key=slides_mod.text_amount)
        with console.status("  reading slides…"):
            return slides_mod.extract(best)
    except Exception as e:  # OCR is a bonus; never fail the lecture over it
        console.print(f"  [yellow]slide reading skipped: {e}[/]")
        return []


def _md_meta(job: Job) -> dict:
    v, c = job.video, job.course
    from .paths import load_config

    host = (load_config().get("base_url") or "").split("://")[-1]
    return {
        "title": v.title,
        "course": c.code if c else "",
        "course_name": c.name if c else "",
        "course_full": f"{c.code} {c.name} ({c.term})" if c else "",
        "date": v.date,
        "duration": v.duration,
        "source": f"YuJa recording ({host}, video {v.video_pid})" if host else f"YuJa video {v.video_pid}",
    }


def transcribe_job(job: Job, opt: Options) -> list[Path]:
    work = job.folder / ".streams" / str(job.video.video_pid)
    if job.silent or job.asr_source is None:
        if not opt.keep_streams:
            shutil.rmtree(work, ignore_errors=True)
        return []
    slides = _slides_for(job)
    if slides:
        console.print(f"  read {len(slides)} slide views")
    wav = work / "asr.wav"
    media.to_asr_wav(job.asr_source, wav)
    ctx = build_context(job, opt.context, slides_mod.context_terms(slides) if slides else "")
    t0 = time.time()
    with Progress(TextColumn("  transcribing"), BarColumn(), TextColumn("{task.percentage:>3.0f}%"),
                  TimeRemainingColumn(), console=console, transient=True) as prog:
        task = prog.add_task("asr", total=1.0)
        words, meta = transcribe(wav, engine=opt.engine, context=ctx,
                                 on_progress=lambda p: prog.update(task, completed=p))
    meta.update(seconds=round(time.time() - t0, 1), video_pid=job.video.video_pid)
    meta.update(_md_meta(job))
    meta["model"] = meta.get("model", "").split("/")[-1]  # "Qwen3-ASR-1.7B"
    outs = captions.write_all(words, job.stem, meta, slides)
    # Embed our transcript as a soft subtitle track too, so it travels with the video.
    if job.media_file and job.media_file.suffix == ".mp4":
        _embed_subs(job.media_file, job.stem.with_suffix(".srt"))
    _record(job, transcribed=True, engine=meta["engine"])
    digest = captions.write_course_digest(job.folder, job.course.code if job.course else job.folder.name)
    console.print(f"  transcript done in {meta['seconds'] / 60:.1f} min → {job.stem.with_suffix('.md').name}"
                  + (f" (+ {digest.name})" if digest else ""))
    if not opt.keep_streams:
        shutil.rmtree(work, ignore_errors=True)
    return outs


def _embed_subs(mp4: Path, srt: Path) -> None:
    import subprocess

    tmp = mp4.with_name(mp4.stem + ".subs.mp4")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(mp4), "-i", str(srt), "-map", "0", "-map", "-0:s", "-map", "1:0",
         "-c", "copy", "-c:s", "mov_text", "-metadata:s:s:0", "language=eng",
         "-metadata:s:s:0", "title=Transcript (Qwen3-ASR)", "-movflags", "+faststart", str(tmp)],
        check=True,
    )
    tmp.replace(mp4)


def cleanup(job: Job, opt: Options) -> None:
    if not opt.keep_streams and not opt.transcribe:
        shutil.rmtree(job.folder / ".streams" / str(job.video.video_pid), ignore_errors=True)
