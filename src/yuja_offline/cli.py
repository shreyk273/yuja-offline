"""yuja — keep your YuJa lectures offline, with better transcripts."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.table import Table

from . import auth, captions, media
from .paths import default_library, load_config, save_config
from .pipeline import Options, already_done, console, fetch, transcribe_job
from .transcribe import transcribe as run_asr
from .yuja import NotSignedIn, YuJa, YujaError, parse_video_url, safe_name

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)


def _client() -> YuJa:
    yj = YuJa()
    try:
        yj.ensure_signed_in()
    except NotSignedIn as e:
        raise SystemExit(str(e))
    return yj


@app.command()
def login(
    url: Annotated[Optional[str], typer.Argument(help="Your school's YuJa site, e.g. https://yuja.example.edu")] = None,
):
    """Sign in once in a browser window (SSO/Duo as usual). The session is reused afterwards."""
    cfg = load_config()
    base = (url or cfg.get("base_url") or "").rstrip("/")
    if not base:
        raise SystemExit("Give your YuJa site once, e.g.:  yuja login https://yuja.example.edu")
    if not base.startswith("http"):
        base = "https://" + base
    learned = auth.login(base)
    if base != cfg.get("base_url"):
        cfg.pop("course_root_node", None)
    cfg.update(base_url=base, **learned)
    save_config(cfg)
    console.print(f"[green]Signed in to {base}.[/] Try:  yuja courses")


@app.command()
def courses(
    term: Annotated[Optional[str], typer.Option(help="Only courses whose term contains this, e.g. '2026 Fall'")] = None,
):
    """List your course channels (most recently active first)."""
    yj = _client()
    rows = yj.courses()
    if term:
        rows = [c for c in rows if term.lower() in c.term.lower()]
    rows.sort(key=lambda c: c.last_modified or 0, reverse=True)
    t = Table("Course", "Term", "Name", "Last upload")
    for c in rows:
        last = datetime.fromtimestamp(c.last_modified / 1000).strftime("%Y-%m-%d") if c.last_modified else "—"
        t.add_row(c.code or c.title, c.term, c.name, last)
    console.print(t)


@app.command()
def lectures(course: Annotated[str, typer.Argument(help="Course code (e.g. 'BIOH1') or channel id")]):
    """List the recordings in one course."""
    yj = _client()
    c = yj.find_course(course)
    out_dir = default_library() / c.folder_name
    t = Table("#", "Title", "Video id", "Offline?", title=f"{c.code} — {c.name} ({c.term})")
    for i, lec in enumerate(yj.lectures(c.node_pid), 1):
        t.add_row(str(i), (lec.folder + "/" if lec.folder else "") + lec.title, str(lec.video_pid),
                  "✓" if already_done(out_dir, lec.video_pid, True) else "")
    console.print(t)


def _since(value: Optional[str]) -> Optional[str]:
    if value and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise typer.BadParameter("use YYYY-MM-DD")
    return value


@app.command()
def get(
    targets: Annotated[list[str], typer.Argument(help="Video links, or course codes like 'BIOH1' for every lecture")],
    out: Annotated[Optional[Path], typer.Option("--out", "-o", help="Library folder (default ~/Movies/YuJa)")] = None,
    audio_only: Annotated[bool, typer.Option("--audio-only", help="Skip video; just audio + transcript")] = False,
    main_angle: Annotated[bool, typer.Option("--main-angle", help="Only the first camera/screen angle")] = False,
    no_transcribe: Annotated[bool, typer.Option("--no-transcribe", help="Download only")] = False,
    engine: Annotated[str, typer.Option(help="qwen3 (best) or parakeet (fastest)")] = "qwen3",
    context: Annotated[str, typer.Option(help="Extra jargon to bias the transcript, e.g. 'Dijkstra amortized'")] = "",
    last: Annotated[Optional[int], typer.Option(help="Only the N most recent lectures of a course")] = None,
    since: Annotated[Optional[str], typer.Option(help="Only lectures posted on/after YYYY-MM-DD", callback=_since)] = None,
    redo: Annotated[bool, typer.Option(help="Re-download/re-transcribe even if done")] = False,
    keep_streams: Annotated[bool, typer.Option(help="Keep the raw per-angle files")] = False,
):
    """Download lectures (all angles + mic audio merged into one MP4) and transcribe them."""
    media.require_ffmpeg()
    yj = _client()
    opt = Options(
        out_root=(out or default_library()).expanduser(),
        video=not audio_only,
        all_angles=not main_angle,
        transcribe=not no_transcribe,
        engine=engine,
        context=context,
        keep_streams=keep_streams,
    )

    # Resolve every target to (videoPID, nodePID, authCode, course).
    todo = []
    for t in targets:
        if "://" in t:  # a video link; anything else is a course code or channel id
            v, node, a = parse_video_url(t)
            todo.append((v, node, a, None))
        else:
            c = yj.find_course(t)
            lecs = yj.lectures(c.node_pid)
            if since:
                lecs = [l for l in lecs if re.search(r"\d{4}-\d{2}-\d{2}", l.title) and
                        re.search(r"\d{4}-\d{2}-\d{2}", l.title).group(0) >= since]
            if last:
                lecs = lecs[-last:]
            console.print(f"[bold]{c.code}[/] {c.name}: {len(lecs)} lecture(s)")
            todo += [(l.video_pid, l.node_pid, None, c) for l in lecs]

    # Phase 1: downloads (fast, so every video is watchable early). Phase 2: transcripts.
    jobs = []
    for v, node, a, c in todo:
        folder = opt.out_root / (c.folder_name if c else "Other")
        if not redo and already_done(folder, v, opt.transcribe):
            continue
        try:
            jobs.append(fetch(yj, v, node, a, c, opt))
        except YujaError as e:
            console.print(f"[red]  skipped {v}: {e}[/]")
    if opt.transcribe:
        todo_asr = [j for j in jobs if not j.silent]
        for j in jobs:
            if j.silent:
                transcribe_job(j, opt)  # just cleans up its temporary files
        for i, job in enumerate(todo_asr, 1):
            if len(todo_asr) > 1:
                console.print(f"[bold]Transcribing {i}/{len(todo_asr)}:[/] {job.video.title}")
            transcribe_job(job, opt)
    if not jobs:
        console.print("Nothing new to do.")


@app.command("transcribe")
def transcribe_cmd(
    files: Annotated[list[Path], typer.Argument(help="Any local audio/video files", exists=True)],
    engine: Annotated[str, typer.Option(help="qwen3 (best) or parakeet (fastest)")] = "qwen3",
    context: Annotated[str, typer.Option(help="Course name / jargon to bias the transcript")] = "",
):
    """Transcribe local files → .srt / .vtt / .txt / .words.json next to each file."""
    media.require_ffmpeg()
    import tempfile

    from . import slides as slides_mod

    for f in files:
        with tempfile.TemporaryDirectory() as td:
            console.print(f"[bold]{f.name}[/]")
            has_video = any(s.get("codec_type") == "video" for s in media.probe(f).get("streams", []))
            sl = slides_mod.extract(f) if has_video else []
            ctx = ". ".join(x for x in (context, slides_mod.context_terms(sl)) if x)
            wav = media.to_asr_wav(f, Path(td) / "a.wav")
            words, meta = run_asr(wav, engine=engine, context=ctx)
            meta.update(title=f.stem, model=meta.get("model", "").split("/")[-1])
            for p in captions.write_all(words, f.with_suffix(""), meta, sl):
                console.print(f"  wrote {p.name}")


@app.command()
def follow(course: Annotated[str, typer.Argument(help="Course code, e.g. 'BIOH1'")]):
    """Add a course to `yuja sync`."""
    c = _client().find_course(course)
    cfg = load_config()
    cfg.setdefault("follow", {})[str(c.node_pid)] = f"{c.code} {c.term}"
    save_config(cfg)
    console.print(f"Following {c.code} ({c.term}). Run `yuja sync` after each lecture.")


@app.command()
def unfollow(course: Annotated[str, typer.Argument()]):
    """Stop syncing a course."""
    cfg = load_config()
    f = cfg.get("follow", {})
    for k, v in list(f.items()):
        if course.lower().replace(" ", "") in v.lower().replace(" ", "").replace("-", "") or k == course:
            del f[k]
            console.print(f"Unfollowed {v}")
    save_config(cfg)


@app.command()
def sync(
    no_transcribe: Annotated[bool, typer.Option("--no-transcribe")] = False,
    audio_only: Annotated[bool, typer.Option("--audio-only")] = False,
):
    """Fetch and transcribe any new lectures in the courses you follow."""
    followed = load_config().get("follow", {})
    if not followed:
        raise SystemExit("Not following any courses yet:  yuja follow 'BIOH1'")
    get(list(followed.keys()), out=None, audio_only=audio_only, main_angle=False, no_transcribe=no_transcribe,
        engine="qwen3", context="", last=None, since=None, redo=False, keep_streams=False)


def main() -> None:
    try:
        app()
    except NotSignedIn as e:
        raise SystemExit(str(e))
