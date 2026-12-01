"""Download → merge → (slides + transcript), lecture by lecture.

Everything after the merge works from the merged file, so subtitles and slide
times match exactly what you watch, and the raw per-stream downloads can be
deleted straight away. One bad lecture never stops the batch: its error is
reported and logged, and the next run continues where this one stopped
(finished lectures are skipped, partial downloads resume).
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from rich.markup import escape

from . import __version__, asr_guard, captions, markdown, media, ui
from . import slides as slides_mod
from . import transcribe as asr
from .download import download, download_hls
from .errors import LinkExpired, MediaError, NotAVideo, NotSignedIn, YujaError, YujaOfflineError
from .library import CourseFolder, safe_name, transcript_finished, write_text_atomic
from .yuja import Course, Stream, Video, YuJa

log = logging.getLogger(__name__)
TRANSCRIPT_EXTS = (".srt", ".vtt", ".md", ".words.json")


@dataclass
class Options:
    library: Path
    video: bool = True  # False: keep only the audio (much smaller files)
    all_angles: bool = True  # False: only the first camera/screen angle
    transcribe: bool = True
    context: str = ""
    redo: bool = False


@dataclass(frozen=True)
class Target:
    video_pid: int
    node_pid: int | None = None
    auth_code: int | None = None
    course: Course | None = None
    label: str = ""


@dataclass
class Job:
    target: Target
    folder: CourseFolder
    name: str  # file name without extension
    media_file: Path
    title: str
    date: str
    audio: str  # "ok" | "silent" | "none"
    downloaded: bool = True  # False: reused a file saved by an earlier run


@dataclass
class Report:
    saved: list[str] = field(default_factory=list)
    transcribed: list[str] = field(default_factory=list)
    skipped: int = 0
    silent: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)


def course_folder(library: Path, course: Course | None) -> CourseFolder:
    return CourseFolder(library / (safe_name(course.label) if course else "Other videos"))


# --------------------------------------------------------------------------- fetch
def _choose(streams: list[Stream], opt: Options) -> list[Stream]:
    audio = [s for s in streams if s.audio_only]
    video = [s for s in streams if not s.audio_only]
    voiced = [s for s in video if s.has_audio]  # cameras that record their own sound
    if not opt.video:  # just the sound: the mic, else a camera that has sound
        return audio[:1] or voiced[:1] or video[:1]
    angles = video if opt.all_angles else video[:1]
    if not audio and voiced and not any(s.has_audio for s in angles):
        angles = angles + voiced[:1]  # keep the only source of sound
    return audio[:1] + angles


def _download_streams(yj: YuJa, v: Video, wanted: list[Stream], work: Path) -> list[tuple[Stream, Path]]:
    for attempt in range(2):
        try:
            out = []
            for s in wanted:
                dest = work / f"{s.index:02d}-{'audio' if s.audio_only else 'video'}.mp4"
                label = "audio" if s.audio_only else f"video {s.index}"
                if s.is_hls:
                    with ui.status(f"downloading {label}…"):
                        download_hls(s.url, dest, float(v.duration))
                else:
                    with ui.transfer(label) as update:
                        download(s.url, dest, on_progress=update)
                out.append((s, dest))
            return out
        except LinkExpired:
            if attempt:
                raise YujaOfflineError("YuJa's download link keeps expiring. Try again in a minute.") from None
            fresh = {s.index: s for s in yj.streams(v)}  # signed links last ~24 h: get new ones, then resume
            wanted = [fresh.get(s.index, s) for s in wanted]
    raise AssertionError("unreachable")


def _order_angles(files: list[tuple[Stream, Path]], infos: dict[Path, media.Info]) -> list[tuple[Stream, Path]]:
    """Audio first, then the angle most likely to show the slides (players default to the first video track)."""
    audio = [f for f in files if not infos[f[1]].video]
    video = [f for f in files if infos[f[1]].video]
    if len(video) > 1:
        text = dict(zip([p for _, p in video], slides_mod.amounts([p for _, p in video]), strict=True))
        video.sort(key=lambda f: (f[0].screen, text[f[1]]), reverse=True)
    return audio + video


def _pick_audio(files: list[tuple[Stream, Path]], infos: dict[Path, media.Info]) -> tuple[int | None, str]:
    """Input index whose audio to keep: the lecture mic, or a camera's own mic if the lecture mic is dead."""
    candidates = [i for i, (s, p) in enumerate(files) if s.audio_only and infos[p].audio]
    candidates += [i for i, (s, p) in enumerate(files) if not s.audio_only and infos[p].audio]
    if not candidates:
        return None, "none"
    for i in candidates:
        if not media.is_silent(files[i][1], infos[files[i][1]].duration):
            return i, "ok"
    return candidates[0], "silent"


def _reuse(t: Target, folder: CourseFolder, e: dict, old: Path) -> Job:
    return Job(t, folder, e.get("stem") or old.stem, old, e.get("title") or old.stem,
               e.get("date") or str(e.get("posted", ""))[:10],
               e.get("audio") or ("silent" if e.get("silent") else "ok"), downloaded=False)


def fetch(yj: YuJa, t: Target, opt: Options) -> Job:
    folder = course_folder(opt.library, t.course)
    e = folder.entry(t.video_pid)
    old = folder.path / e["media"] if e.get("media") else None
    if old and old.exists() and not opt.redo and folder.done(t.video_pid, opt.video, False) and not (
            opt.all_angles and opt.video and e.get("all_angles") is False):
        return _reuse(t, folder, e, old)  # already downloaded; at most the transcript is missing

    v = yj.video(t.video_pid, t.node_pid, t.auth_code)
    name = folder.name(v.video_pid, v.title, v.date)
    work = folder.work_dir(v.video_pid)
    if opt.redo:
        shutil.rmtree(work, ignore_errors=True)  # start clean: earlier raw files may be damaged
    ui.info(f"[bold]{escape(v.title)}[/]  ({max(1, v.duration // 60)} min)")
    streams = yj.streams(v)
    wanted = _choose(streams, opt)
    if not wanted:
        raise YujaOfflineError(f"YuJa offers nothing downloadable for “{v.title}”.")
    try:
        files = _download_streams(yj, v, wanted, work)
        infos = {p: media.probe(p) for _, p in files}
        audio_from, audio = _pick_audio(files, infos)
        spare = [s for s in streams if s.has_audio and not s.audio_only and s not in wanted]
        if audio == "silent" and spare:  # the lecture mic is dead, but a camera recorded sound
            files += _download_streams(yj, v, spare[:1], work)
            infos = {p: media.probe(p) for _, p in files}
            audio_from, audio = _pick_audio(files, infos)
        files = _order_angles(files, infos)
        audio_from, audio = _pick_audio(files, infos)  # indices changed with the new order
        has_video = opt.video and any(infos[p].video for _, p in files)
        base_ms = min(s.offset_ms for s, _ in files)
        audio_delay_ms = files[audio_from][0].offset_ms - base_ms if audio_from is not None else 0
        out = folder.file(name, ".mp4" if has_video else ".m4a")
        need = sum(p.stat().st_size for _, p in files)
        if shutil.disk_usage(folder.path).free < need + 200_000_000:
            raise YujaOfflineError(f"Not enough free disk space to save “{v.title}” ({need / 1e9:.1f} GB needed).")
        n_audio = sum(s.audio_only for s, _ in files)
        with ui.status(f"saving {escape(out.name)}…"):
            media.mux([media.Input(p, s.offset_ms, "Lecture audio" if s.audio_only else f"Angle {k}")
                       for k, (s, p) in enumerate(files, start=1 - n_audio)], out, audio_from, video=has_video)
    except MediaError:
        shutil.rmtree(work, ignore_errors=True)  # a damaged download: fetch it fresh next time
        raise
    if srt := yj.captions(v):
        write_text_atomic(folder.file(name, ".yuja.srt"), srt)
    same_layout = old is not None and old.suffix == out.suffix and not opt.redo
    if old and old.exists() and old != out and old.suffix == ".m4a" and out.suffix == ".mp4":
        old.unlink()  # the audio-only file, now superseded by the full video (never delete a video for audio)
    # The merged file's timeline can differ from an earlier layout (offsets): only keep a transcript made on it.
    keep_transcript = (same_layout and e.get("transcript") == "done" and folder.file(name, ".srt").exists()
                       and e.get("audio_delay_ms") == audio_delay_ms)  # the words still line up with the new file
    if keep_transcript and has_video:
        media.embed_subtitles(out, folder.file(name, ".srt"))
    folder.update(v.video_pid, media=out.name, has_video=has_video, title=v.title, date=v.date,
                  posted=v.posted_utc, audio=audio, all_angles=opt.all_angles, audio_delay_ms=audio_delay_ms,
                  video_offered=any(not s.audio_only for s in streams),
                  transcript=e.get("transcript") if keep_transcript else None, transcribed=False)
    shutil.rmtree(work, ignore_errors=True)  # everything else works from the merged file
    ui.ok(f"saved {escape(str(out))}")
    if audio == "silent":
        ui.warn("this recording is silent (empty room / cancelled class?), so there is nothing to transcribe")
    elif audio == "none":
        ui.warn("this recording has no audio track")
    return Job(t, folder, name, out, v.title, v.date, audio)


# --------------------------------------------------------------------------- transcribe
def read_slides(path: Path) -> list:
    """Best effort: never raises, never hangs (OCR runs in a child process with a time limit)."""
    return slides_mod.read(path)


def build_context(course: Course | None, folder: Path, extra: str, slides: list) -> str:
    parts = [course.name if course else ""]
    vocab = folder / "vocab.txt"  # optional, one term per line
    if vocab.exists():
        parts.append(", ".join(line.strip() for line in vocab.read_text(errors="replace").splitlines()
                               if line.strip() and not line.startswith("#")))
    parts += [extra, slides_mod.context_terms(slides) if slides else ""]
    return ". ".join(p for p in parts if p)


def write_transcript(stem: Path, words: list, slides: list, meta: dict) -> None:
    """``stem``.srt / .vtt / .md / .words.json (``stem`` is a path without extension)."""
    def out(ext: str) -> Path:
        return stem.parent / f"{stem.name}{ext}"

    meta = {"generator": f"yuja-offline {__version__}", **meta}
    cues = captions.words_to_cues(words)
    write_text_atomic(out(".srt"), captions.to_srt(cues))
    write_text_atomic(out(".vtt"), captions.to_vtt(cues))
    write_text_atomic(out(".md"), markdown.to_markdown(words, slides, meta))
    write_text_atomic(out(".words.json"), json.dumps(
        {"meta": meta, "words": [asdict(w) for w in captions.tidy(words)], "slides": [asdict(s) for s in slides]},
        ensure_ascii=False, indent=1))


def prepare(src: Path, work: Path) -> tuple[list, Path]:
    """Slides + 16 kHz WAV for one recording. Runs ahead of time, while the previous lecture is transcribed."""
    work.mkdir(parents=True, exist_ok=True)
    return read_slides(src), media.to_asr_wav(src, work / "asr.wav")


def transcribe_file(src: Path, wav: Path, context: str) -> tuple[list, dict]:
    t0 = time.time()
    with ui.fraction("transcribing") as update:
        words, meta = asr.transcribe(wav, context=context, on_progress=update)
    kept = asr_guard.drop_in_silence(words, media.silences(src))  # hallucinations on dead air
    meta = {**meta, "seconds": round(time.time() - t0, 1), "model": str(meta.get("model", "")).split("/")[-1],
            "dropped_in_silence": len(words) - len(kept)}
    return kept, meta


def transcribe_job(job: Job, prepared: tuple[list, Path], opt: Options) -> None:
    course = job.target.course
    slides, wav = prepared
    try:
        if slides:
            ui.info(f"  read {len(slides)} slide views")
        words, meta = transcribe_file(job.media_file, wav, build_context(course, job.folder.path, opt.context, slides))
        meta.update(title=job.title, date=job.date, duration=int(media.probe(job.media_file).duration),
                    video_pid=job.target.video_pid, source=f"YuJa video {job.target.video_pid}",
                    course=course.code if course else "", course_name=course.name if course else "",
                    course_full=f"{course.code} {course.name} ({course.term})" if course else "")
        write_transcript(job.folder.path / job.name, words, slides, meta)
        if words and job.media_file.suffix == ".mp4":
            try:
                with ui.status("adding subtitles to the video…"):
                    media.embed_subtitles(job.media_file, job.folder.file(job.name, ".srt"))
            except YujaOfflineError as e:  # the .srt next to the video still works
                log.warning("subtitle embedding failed: %s", e)
        job.folder.update(job.target.video_pid, transcript="done" if words else "no-speech",
                          engine=meta.get("engine", ""))
        job.folder.write_digest(course.code if course and course.code else job.folder.path.name)
    finally:
        shutil.rmtree(job.folder.work_dir(job.target.video_pid), ignore_errors=True)
    repairs = len(meta.get("repairs") or [])
    ui.ok(f"transcript ready in {meta['seconds'] / 60:.1f} min → {escape(job.name)}.md"
          + (f" ({repairs} passage(s) re-checked)" if repairs else "") + ("" if words else " (no speech found)"))


# --------------------------------------------------------------------------- batch
def _fail(report: Report, label: str, e: BaseException) -> None:
    if isinstance(e, YujaOfflineError):
        msg = str(e)
    elif isinstance(e, OSError) and e.strerror:  # unplugged drive, read-only folder, no permission, disk full
        msg = f"can't use {e.filename or 'the library folder'}: {e.strerror}"
    else:
        log.exception("unexpected error: %s", label)
        msg = f"unexpected error ({type(e).__name__}); details are in the log"
    ui.error(f"{escape(label)}: {escape(msg)}")
    report.failed.append((label, msg))


def _renew(yj: YuJa) -> bool:
    try:
        yj.ensure_signed_in()  # silent renewal, or the sign-in window if someone is at the keyboard
        return True
    except YujaOfflineError:  # includes NotSignedIn and a sign-in window closed early
        return False


def run(yj: YuJa, targets: list[Target], opt: Options) -> Report:
    report = Report()
    jobs: list[Job] = []
    seen: set[int] = set()
    signed_out: NotSignedIn | None = None
    stop_pinging = yj.keep_alive()
    try:
        signed_out = _download_all(yj, targets, opt, report, jobs, seen)
    finally:
        stop_pinging()
    if opt.transcribe:
        _transcribe_all([j for j in jobs if j.audio == "ok" and not transcript_finished(
            {} if opt.redo else j.folder.entry(j.target.video_pid))], opt, report)
    if signed_out:
        raise signed_out
    return report


def _download_all(yj: YuJa, targets: list[Target], opt: Options, report: Report, jobs: list[Job],
                  seen: set[int]) -> NotSignedIn | None:
    """Phase 1: downloads (fast), so every video is watchable early. Returns the sign-out that stopped it, if any."""
    for t in targets:
        if t.video_pid in seen:
            continue
        seen.add(t.video_pid)
        folder = course_folder(opt.library, t.course)
        if not opt.redo and folder.done(t.video_pid, opt.video, opt.transcribe) and not (
                opt.all_angles and opt.video and folder.entry(t.video_pid).get("all_angles") is False):
            report.skipped += 1
            continue
        label = t.label or str(t.video_pid)
        for attempt in range(2):
            try:
                job = fetch(yj, t, opt)
                jobs.append(job)
                if job.downloaded:
                    report.saved.append(job.media_file.name)
                if job.audio == "silent":
                    report.silent.append(job.media_file.name)
            except NotSignedIn as err:
                if attempt == 0 and _renew(yj):
                    continue  # signed in again: retry this lecture
                if _session_ok(yj):  # the session is fine: YuJa refused just this one video
                    _fail(report, label, YujaError("YuJa refused access to this recording."))
                    break
                return err
            except NotAVideo:
                report.skipped += 1  # a document, link or quiz (or still processing): nothing to download
            except Exception as e:  # one lecture must never take the batch down
                _fail(report, label, e)
            break
    return None


def _session_ok(yj: YuJa) -> bool:
    try:
        return yj.signed_in()
    except YujaOfflineError:
        return False


def _transcribe_all(todo: list[Job], opt: Options, report: Report) -> None:
    if not todo:
        return
    if asr.default_engine() is None:
        ui.warn(asr.unavailable_reason())
        return
    # The next lecture is prepared (slides on the Neural Engine, audio by ffmpeg) while this one is transcribed.
    ocr = ThreadPoolExecutor(max_workers=1)
    try:
        pending: dict[int, Future] = {}
        for i, job in enumerate(todo):
            for k in (i, i + 1):
                if k < len(todo) and k not in pending:
                    nxt = todo[k]
                    pending[k] = ocr.submit(prepare, nxt.media_file, nxt.folder.work_dir(nxt.target.video_pid))
            ui.info(f"[bold]Transcribing[/] {escape(job.name)}" + (f"  ({i + 1}/{len(todo)})" if len(todo) > 1 else ""))
            try:
                transcribe_job(job, pending.pop(i).result(), opt)
                report.transcribed.append(job.name)
            except MemoryError:
                _fail(report, job.name, YujaOfflineError("ran out of memory; close other apps and run again"))
            except Exception as e:
                _fail(report, job.name, e)
    finally:  # on Ctrl-C, don't start preparing lectures that will never be transcribed
        ocr.shutdown(wait=False, cancel_futures=True)
