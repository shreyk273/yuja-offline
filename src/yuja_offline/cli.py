"""yuja: keep your YuJa lectures offline, with better transcripts.

Run `yuja` with no arguments for a guided mode.
"""

from __future__ import annotations

import logging
import logging.handlers
import re
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer
from rich.markup import escape
from rich.table import Table

from . import __version__, auth, interactive, media, pipeline, slides, ui
from . import transcribe as asr
from .errors import NotSignedIn, YujaError, YujaOfflineError
from .paths import data_dir, default_library, exclusive_run, load_config, log_path, save_config
from .yuja import YuJa, parse_video_url

app = typer.Typer(add_completion=False, help=__doc__, invoke_without_command=True,
                  context_settings={"help_option_names": ["-h", "--help"]})
log = logging.getLogger("yuja_offline")


@app.callback()
def _root(ctx: typer.Context,
          version: Annotated[bool, typer.Option("--version", help="Show the version and exit.")] = False) -> None:
    if version:
        ui.info(f"yuja-offline {__version__}")
        raise typer.Exit()
    if ctx.invoked_subcommand is None:
        interactive.main()


def _client() -> YuJa:
    yj = YuJa()
    yj.ensure_signed_in()
    return yj


def _date(value: str | None) -> str | None:
    if value:
        try:
            datetime.strptime(value, "%Y-%m-%d")
        except ValueError:
            raise typer.BadParameter("use a real date like 2026-10-01") from None
    return value


@app.command()
def login(site: Annotated[str | None, typer.Argument(
        help="Your school's YuJa address, e.g. yourschool.yuja.com or media.yourschool.edu")] = None) -> None:
    """Sign in once in a browser window (SSO / Duo as usual)."""
    cfg = load_config()
    site = site or cfg.get("base_url") or typer.prompt("Your school's YuJa address (e.g. yourschool.yuja.com)")
    base = auth.sign_in(site)
    ui.ok(f"Signed in to {escape(base)}. Next:  yuja courses")


@app.command()
def logout() -> None:
    """Forget your YuJa sign-in on this computer (cookies and the sign-in browser profile)."""
    auth.forget()
    ui.ok("Signed out. Run `yuja login` to sign in again.")


@app.command()
def courses(term: Annotated[str | None, typer.Option(help="Only terms containing this, e.g. '2026 Fall'")] = None
            ) -> None:
    """List your course channels, most recently active first."""
    rows = _client().courses()
    if term:
        rows = [c for c in rows if term.lower() in c.term.lower()]
    t = Table("Course", "Term", "Name", "Last upload")
    for c in rows:
        last = datetime.fromtimestamp(c.last_modified / 1000).strftime("%Y-%m-%d") if c.last_modified else "—"
        t.add_row(escape(c.code or c.title), escape(c.term), escape(c.name), last)
    ui.console.print(t)


@app.command()
def lectures(course: Annotated[str, typer.Argument(help="Course code (e.g. 'BIO 101') or channel id")]) -> None:
    """List the recordings in one course (✓ = already saved)."""
    yj = _client()
    c = yj.find_course(course)
    folder = pipeline.course_folder(default_library(), c)
    t = Table("#", "Lecture", "Saved", "Transcript", title=escape(f"{c.code} — {c.name} ({c.term})"))
    for i, lec in enumerate(yj.lectures(c.node_pid), 1):
        e = folder.entry(lec.video_pid)
        saved = folder.done(lec.video_pid, False, False)
        t.add_row(str(i), escape((lec.folder + " / " if lec.folder else "") + lec.title),
                  ("✓" if e.get("has_video", True) else "audio") if saved else "",
                  "✓" if e.get("transcript") == "done" or e.get("transcribed") else
                  {"silent": "silent", "none": "no audio"}.get(e.get("audio", ""), ""))
    ui.console.print(t)


@app.command()
def get(
    targets: Annotated[list[str], typer.Argument(help="Course codes (e.g. 'BIO 101') and/or video links")],
    pick: Annotated[str, typer.Option(help="Which lectures of each course: all, new, 'last 3', '1,4,6-9'")] = "all",
    out: Annotated[Path | None, typer.Option("--out", "-o", help="Library folder (default ~/Movies/YuJa on macOS, ~/Videos/YuJa elsewhere)")] = None,
    audio_only: Annotated[bool, typer.Option("--audio-only", help="Keep only the audio (small files)")] = False,
    main_angle: Annotated[bool, typer.Option("--main-angle", help="Only the first camera/screen angle")] = False,
    transcript: Annotated[bool | None, typer.Option(
        "--transcribe/--no-transcribe", help="Make transcripts (default: yes where supported)")] = None,
    context: Annotated[str, typer.Option(help="Extra jargon to bias the transcript, e.g. 'Dijkstra, amortized'")] = "",
    last: Annotated[int | None, typer.Option(min=1, help="Only the N most recent lectures of each course")] = None,
    since: Annotated[str | None, typer.Option(callback=_date, help="Only lectures from YYYY-MM-DD on")] = None,
    redo: Annotated[bool, typer.Option(help="Download/transcribe again even if already done")] = False,
) -> None:
    """Download lectures (every camera/screen angle + audio in one file) and transcribe them."""
    transcript = _want_transcript(transcript)
    yj = _client()
    opt = pipeline.Options(library=(out or default_library()).expanduser(), video=not audio_only,
                           all_angles=not main_angle, transcribe=transcript, context=context, redo=redo)
    plan: list[pipeline.Target] = []
    unresolved = 0
    for t in targets:
        try:
            plan += _resolve(yj, t, pick, last, since, opt)
        except YujaError as e:
            ui.warn(f"{escape(t)}: {escape(str(e))}")
            unresolved += 1
    _run_plan(yj, plan, opt, unresolved)


def _run_plan(yj: YuJa, plan: list[pipeline.Target], opt: pipeline.Options, unresolved: int = 0) -> None:
    with exclusive_run():
        report = pipeline.run(yj, plan, opt)
    interactive.summary(report)
    if report.failed or unresolved:
        raise typer.Exit(1)


def _resolve(yj: YuJa, target: str, pick: str, last: int | None, since: str | None, opt: pipeline.Options
             ) -> list[pipeline.Target]:
    t = target.strip()
    if "v=" in t or "/V/" in t:
        v, node, a = parse_video_url(t)
        return [pipeline.Target(v, node, a, None, t)]
    if t.isdigit() and len(t) >= 6 and not any(str(c.node_pid) == t for c in yj.courses()):
        raise YujaError("YuJa needs the full link for a single video: open it in YuJa and copy the address bar.")
    return course_targets(yj, yj.find_course(t), pick, last, since, opt)


def course_targets(yj: YuJa, c, pick: str, last: int | None, since: str | None, opt: pipeline.Options
                   ) -> list[pipeline.Target]:
    lecs = yj.lectures(c.node_pid)
    if since:
        def day(lec) -> str:
            m = re.search(r"\b(20\d\d-\d\d-\d\d)\b", lec.title)
            if m:
                return m[1]
            try:  # look the date up only when the title has none
                return yj.video(lec.video_pid, lec.node_pid).date or since
            except YujaError:
                return since  # can't tell: keep it rather than silently dropping it
        lecs = [lec for lec in lecs if day(lec) >= since]
    if last:
        lecs = lecs[-last:]
    folder = pipeline.course_folder(opt.library, c)
    done = {i for i, lec in enumerate(lecs, 1) if folder.done(lec.video_pid, opt.video, opt.transcribe)}
    try:
        chosen = [lecs[i - 1] for i in interactive.parse_selection(pick, len(lecs), done)]
    except ValueError:
        raise YujaError(f"Can't read --pick “{pick}”; use all, new, 'last 3' or '1,4,6-9'.") from None
    ui.info(f"[bold]{escape(c.code or c.title)}[/] {escape(c.name)}: {len(chosen)} lecture(s)")
    return [pipeline.Target(lec.video_pid, lec.node_pid, None, c, lec.title) for lec in chosen]


@app.command("transcribe")
def transcribe_cmd(
    files: Annotated[list[Path], typer.Argument(help="Local audio/video files", exists=True, dir_okay=False)],
    context: Annotated[str, typer.Option(help="Course name / jargon to bias the transcript")] = "",
) -> None:
    """Transcribe local files: writes .srt / .vtt / .md / .words.json next to each."""
    if asr.default_engine() is None:
        raise YujaOfflineError(asr.unavailable_reason())
    with exclusive_run():
        _transcribe_files(files, context)


def _transcribe_files(files: list[Path], context: str) -> None:
    for f in files:
        ui.info(f"[bold]{escape(f.name)}[/]")
        try:
            info = media.probe(f)
            if not info.audio:
                ui.warn("no audio track; skipped")
                continue
            stem = f.parent / f.stem
            if any((f.parent / f"{f.stem}{ext}").exists() for ext in pipeline.TRANSCRIPT_EXTS) and not _ours(stem):
                stem = f.parent / f"{f.stem} (transcript)"  # never overwrite the user's own notes
            with tempfile.TemporaryDirectory() as td:
                sl, wav = pipeline.prepare(f, Path(td))
                words, meta = pipeline.transcribe_file(f, wav, ". ".join(
                    x for x in (context, slides.context_terms(sl)) if x))
            meta.update(title=f.stem, duration=int(info.duration))
            pipeline.write_transcript(stem, words, sl, meta)
            ui.ok(f"wrote {escape(stem.name)}.srt / .vtt / .md / .words.json")
        except YujaOfflineError as e:
            ui.error(escape(str(e)))
        except Exception as e:  # one file must never stop the rest
            log.exception("transcribing %s failed", f)
            ui.error(f"{escape(f.name)}: unexpected error ({type(e).__name__}); details are in the log")


def _ours(stem: Path) -> bool:
    try:
        return '"generator": "yuja-offline' in (stem.parent / f"{stem.name}.words.json").read_text()[:4000]
    except OSError:
        return False


@app.command()
def follow(course: Annotated[str, typer.Argument(help="Course code, e.g. 'BIO 101'")]) -> None:
    """Add a course to `yuja sync`."""
    c = _client().find_course(course)
    cfg = load_config()
    cfg.setdefault("follow", {})[str(c.node_pid)] = f"{c.code} {c.term}".strip()
    save_config(cfg)
    ui.ok(escape(f"Following {c.code} ({c.term}). Run `yuja sync` after each class."))


@app.command()
def unfollow(course: Annotated[str, typer.Argument(help="Course code as shown by `yuja sync`")]) -> None:
    """Stop syncing a course."""
    cfg = load_config()
    follows = cfg.get("follow", {})
    q = re.sub(r"[^a-z0-9]", "", course.lower())
    exact = [k for k, v in follows.items() if k == course or re.sub(r"[^a-z0-9]", "", v.lower()) == q]
    matches = exact or [k for k, v in follows.items() if q and q in re.sub(r"[^a-z0-9]", "", v.lower())]
    if len(matches) != 1:
        listing = escape(", ".join(follows.values())) or "nothing"
        ui.warn(("Several courses match; be more specific. " if matches else f"Not following “{escape(course)}”. ")
                + f"Following: {listing}")
        return
    ui.ok(f"Unfollowed {escape(follows.pop(matches[0]))}")
    save_config(cfg)


@app.command()
def sync(
    audio_only: Annotated[bool, typer.Option("--audio-only")] = False,
    transcript: Annotated[bool | None, typer.Option("--transcribe/--no-transcribe")] = None,
) -> None:
    """Fetch (and transcribe) new lectures in every course you follow."""
    follows = load_config().get("follow", {})
    if not follows:
        raise YujaOfflineError("You're not following any course yet:  yuja follow \"BIO 101\"")
    yj = _client()
    listed = {str(c.node_pid): c for c in yj.courses()}
    opt = pipeline.Options(library=default_library(), video=not audio_only, transcribe=_want_transcript(transcript))
    plan: list[pipeline.Target] = []
    unresolved = 0
    for pid, label in follows.items():
        if pid not in listed:
            ui.warn(f"{escape(label)} is no longer in your YuJa course list; skipping "
                    f"(stop syncing it with: yuja unfollow \"{escape(label)}\")")
            continue
        try:
            plan += course_targets(yj, listed[pid], "new", None, None, opt)
        except YujaError as e:
            ui.warn(f"{escape(label)}: {escape(str(e))}")
            unresolved += 1
    _run_plan(yj, plan, opt, unresolved)


def _want_transcript(asked: bool | None) -> bool:
    if asked is None:
        if asr.default_engine() is None:
            ui.info(f"[dim]{escape(asr.unavailable_reason())}[/]")
            return False
        return True
    if asked and asr.default_engine() is None:
        raise YujaOfflineError(asr.unavailable_reason())
    return asked


@app.command()
def doctor() -> None:
    """Check that everything needed is in place."""
    def row(ok: bool, what: str, detail: str) -> None:
        (ui.ok if ok else ui.warn)(f"{what}: {detail}")

    try:
        media.run(["-version"], "start")
        row(True, "ffmpeg", media.ffmpeg())
    except YujaOfflineError as e:
        row(False, "ffmpeg", str(e))
    import subprocess

    try:
        cp = subprocess.run([sys.executable, "-I", "-m", "playwright", "--version"], capture_output=True, text=True,
                            timeout=60, stdin=subprocess.DEVNULL)
        row(cp.returncode == 0, "sign-in browser driver", cp.stdout.strip() if cp.returncode == 0 else
            "can't start on this macOS; sign-in won't work (macOS 13.5 or newer recommended)")
    except (OSError, subprocess.TimeoutExpired) as e:
        row(False, "sign-in browser driver", f"can't start ({type(e).__name__})")
    engine = asr.default_engine()
    row(engine is not None, "transcription", engine or asr.unavailable_reason())
    row(slides.available(), "slide reading", "Apple Vision" if slides.available() else "not available (macOS only)")
    lib = default_library()
    lib.mkdir(parents=True, exist_ok=True)
    row(True, "library", f"{lib}  ({shutil.disk_usage(lib).free / 1e9:.0f} GB free)")
    cfg = load_config()
    if not cfg.get("base_url"):
        row(False, "YuJa", "not set up yet; run `yuja login`")
        return
    try:
        signed = YuJa().signed_in()
        row(signed, "YuJa", f"{cfg['base_url']} — {'signed in' if signed else 'session expired; run `yuja login`'}")
    except YujaOfflineError as e:
        row(False, "YuJa", str(e))
    row(True, "logs", str(log_path()))


class _Redact(logging.Formatter):
    """Never write signed media links or session tokens to the log."""
    SECRET = re.compile(r"((?:Signature|Policy|Key-Pair-Id|Expires|contentToken|signature|authkey|token)=)[^&\s'\"]+")

    def format(self, record: logging.LogRecord) -> str:
        return self.SECRET.sub(r"\1…", super().format(record))


def _setup_logging() -> None:
    logging.raiseExceptions = False  # a full disk or unwritable log must never print a traceback
    handler = logging.handlers.RotatingFileHandler(log_path(), maxBytes=2_000_000, backupCount=2, encoding="utf-8")
    handler.setFormatter(_Redact("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(logging.INFO)


def main() -> None:
    """Entry point: every failure ends in a clear message, never a traceback."""
    try:
        _setup_logging()
        data_dir()
    except OSError:  # no log file: stay quiet rather than letting logging print to the terminal
        logging.getLogger().addHandler(logging.NullHandler())
    try:
        code = app(standalone_mode=False)
        if code == 130:  # click turns Ctrl-C into an exit code in this mode
            ui.info("\nStopped. Run the same command again to pick up where it left off.")
        sys.exit(code if isinstance(code, int) else 0)
    except (typer.Exit, SystemExit) as e:
        code = getattr(e, "exit_code", getattr(e, "code", 0))
        sys.exit(code if isinstance(code, int) else 0)
    except NotSignedIn as e:
        ui.error(escape(str(e)))
        sys.exit(2)
    except YujaOfflineError as e:
        ui.error(escape(str(e)))
        sys.exit(1)
    except (KeyboardInterrupt, EOFError):
        ui.info("\nStopped. Run the same command again to pick up where it left off.")
        sys.exit(130)
    except Exception as e:
        # Usage errors (typer bundles its own click, so match by shape rather than class).
        if type(e).__name__ == "Abort":
            ui.info("\nStopped.")
            sys.exit(130)
        if callable(getattr(e, "show", None)) and isinstance(getattr(e, "exit_code", None), int):
            e.show()
            sys.exit(e.exit_code)
        if isinstance(e, OSError) and e.strerror:  # e.g. an unplugged drive or a read-only folder
            ui.error(escape(f"Can't use {e.filename or 'a folder'}: {e.strerror}."))
            sys.exit(1)
        log.exception("unexpected error")
        ui.error(escape(f"Something unexpected went wrong ({type(e).__name__}: {e})."))
        ui.info(f"Details were saved to {escape(str(log_path()))}. Running the command again usually resumes fine.")
        sys.exit(1)
