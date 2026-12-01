"""`yuja` with no arguments: a guided, question-and-answer way to download lectures."""

from __future__ import annotations

import re
import subprocess
import sys

from rich.markup import escape
from rich.prompt import Confirm, Prompt
from rich.table import Table

from . import auth, pipeline, ui
from . import transcribe as asr
from .errors import NotSignedIn, YujaError, YujaOfflineError
from .paths import default_library, exclusive_run, load_config
from .yuja import Course, YuJa, parse_video_url

COURSES_SHOWN = 15


def parse_selection(text: str, n: int, done: set[int] = frozenset()) -> list[int]:
    """'all' | 'new' | 'last 3' | '1,3,5-8' -> sorted 1-based lecture numbers (within 1..n)."""
    t = text.strip().lower()
    if t in ("", "new"):
        return [i for i in range(1, n + 1) if i not in done]
    if t == "all":
        return list(range(1, n + 1))
    if m := re.fullmatch(r"last\s*(\d+)", t):
        return list(range(max(1, n - int(m[1]) + 1), n + 1))
    picked: set[int] = set()
    for part in re.split(r"[,\s]+", t):
        if not part:
            continue
        if m := re.fullmatch(r"(\d+)\s*-\s*(\d+)", part):
            a, b = sorted((int(m[1]), int(m[2])))
            picked.update(range(max(1, a), min(n, b) + 1))  # clamp first: "1-99999999" must stay cheap
        elif part.isdigit():
            picked.add(int(part))
        else:
            raise ValueError(part)
    return sorted(i for i in picked if 1 <= i <= n)


def _ensure_login() -> YuJa:
    cfg = load_config()
    if cfg.get("base_url"):
        try:
            yj = YuJa()
            yj.ensure_signed_in()
            return yj
        except NotSignedIn:
            ui.info("Your YuJa sign-in has expired; let's sign in again.")
    site = cfg.get("base_url")
    while True:
        site = site or Prompt.ask(
            "What's your school's YuJa address? [dim](what you see in the browser while watching a lecture, "
            "e.g. yourschool.yuja.com)[/]")
        try:
            base = auth.sign_in(site)
            break
        except YujaOfflineError as e:
            ui.warn(escape(str(e)))
            site = None
    ui.ok(f"Signed in to {escape(base)}")
    return YuJa(base)


def _pick_course(yj: YuJa) -> Course | None:
    try:
        courses = yj.courses()
    except YujaError as e:
        ui.warn(escape(str(e)))
        courses = []
    if not courses:
        link = Prompt.ask("YuJa didn't list any courses. Paste a lecture's link from the browser "
                          "(or press Return to stop)", default="")
        if link.strip():
            _get_link(yj, link)
        return None
    shown = courses[:COURSES_SHOWN]
    t = Table("#", "Course", "Term", "Name", box=None)
    for i, c in enumerate(shown, 1):
        t.add_row(str(i), escape(c.code or "—"), escape(c.term), escape(c.name))
    ui.console.print(t)
    while True:
        ans = Prompt.ask("Pick a course number, type a course code to search, or paste a video link").strip()
        if ans.isdigit() and len(ans) <= 3:
            if 1 <= int(ans) <= len(shown):
                return shown[int(ans) - 1]
            ui.warn(f"Pick a number from 1 to {len(shown)}.")
            continue
        if "://" in ans or "v=" in ans:
            _get_link(yj, ans)
            return None
        try:
            course = yj.find_course(ans)
            ui.info(f"→ {escape(course.code or course.title)} {escape(course.term)}: {escape(course.name)}")
            return course
        except YujaError as e:
            ui.warn(escape(str(e)))


def _get_link(yj: YuJa, link: str) -> bool:
    try:
        v, node, a = parse_video_url(link)
    except YujaError as e:
        ui.warn(escape(str(e)))
        return False
    opt = _options()
    _run(yj, [pipeline.Target(v, node, a, None, "video")], opt)
    return True


def _options() -> pipeline.Options:
    can_transcribe = asr.default_engine() is not None
    choices = {"1": "Videos", "2": "Videos + AI-ready transcripts", "3": "Audio only + transcripts (small files)"}
    if not can_transcribe:
        ui.info(f"[dim]{escape(asr.unavailable_reason())}[/]")
        return pipeline.Options(library=default_library(), transcribe=False)
    for k, v in choices.items():
        ui.info(f"  {k}) {v}")
    pick = Prompt.ask("What would you like", choices=list(choices), default="1")
    if pick != "1":
        ui.info("[dim]Transcripts take about 10 minutes per lecture; the first one also downloads the speech "
                "models once (about 4-8 GB, depending on your Mac's memory).[/]")
    return pipeline.Options(library=default_library(), video=pick != "3", transcribe=pick != "1")


def _run(yj: YuJa, targets: list[pipeline.Target], opt: pipeline.Options) -> None:
    with exclusive_run():
        report = pipeline.run(yj, targets, opt)
    summary(report)
    folder = opt.library
    if sys.platform == "darwin" and (report.saved or report.transcribed) and Confirm.ask("Open the folder in Finder?",
                                                                                         default=True):
        subprocess.run(["open", str(folder)], check=False)


def summary(report: pipeline.Report) -> None:
    parts = []
    if report.saved:
        parts.append(f"{len(report.saved)} saved")
    if report.transcribed:
        parts.append(f"{len(report.transcribed)} transcribed")
    if report.skipped:
        parts.append(f"{report.skipped} already done")
    if report.silent:
        parts.append(f"{len(report.silent)} silent (skipped transcript)")
    if report.failed:
        parts.append(f"[red]{len(report.failed)} failed[/]")
    ui.info("Done: " + (", ".join(parts) if parts else "nothing to do") + ".")
    if report.failed:
        ui.info("Run the same command again to retry the failed ones; finished work is kept.")


def main() -> None:
    ui.info("[bold]YuJa Offline[/]: download your lectures to watch in any player.\n")
    yj = _ensure_login()
    while True:
        course = _pick_course(yj)
        if course:
            _download_course(yj, course)
        if not Confirm.ask("Download something else?", default=False):
            return


def _download_course(yj: YuJa, course: Course) -> None:
    try:
        lectures = yj.lectures(course.node_pid)
    except YujaError as e:
        ui.warn(escape(str(e)))
        return
    if not lectures:
        ui.warn("No recordings in this course yet.")
        return
    opt = _options()  # first: "new" depends on whether transcripts are wanted
    folder = pipeline.course_folder(opt.library, course)
    done = {i for i, lec in enumerate(lectures, 1) if folder.done(lec.video_pid, opt.video, opt.transcribe)}
    t = Table("#", "Lecture", "", box=None)
    for i, lec in enumerate(lectures, 1):
        t.add_row(str(i), escape((lec.folder + " / " if lec.folder else "") + lec.title), "✓" if i in done else "")
    ui.console.print(t)
    while True:
        ans = Prompt.ask("Which lectures? [dim]new / all / last 3 / 1,4,6-9[/]", default="new")
        try:
            picked = parse_selection(ans, len(lectures), done)
            break
        except ValueError:
            ui.warn("Type e.g. new, all, last 3, or 1,4,6-9")
    if not picked:
        ui.info("Nothing new to download.")
        return
    _run(yj, [pipeline.Target(lectures[i - 1].video_pid, lectures[i - 1].node_pid, None, course,
                              lectures[i - 1].title) for i in picked], opt)
