"""Console output: one place for messages and progress bars."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager

from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

console = Console(highlight=False)


def info(msg: str) -> None:
    console.print(msg)


def ok(msg: str) -> None:
    console.print(f"[green]✓[/] {msg}")


def warn(msg: str) -> None:
    console.print(f"[yellow]![/] {msg}")


def error(msg: str) -> None:
    console.print(f"[red]✗[/] {msg}")


@contextmanager
def transfer(label: str) -> Iterator[Callable[[int, int], None]]:
    """Byte progress bar; yields ``update(done, total)``."""
    with Progress(TextColumn(f"  {label}"), BarColumn(), DownloadColumn(), TransferSpeedColumn(),
                  TimeRemainingColumn(), console=console, transient=True) as prog:
        task = prog.add_task(label, total=None)
        yield lambda done, total: prog.update(task, completed=done, total=total)


@contextmanager
def fraction(label: str) -> Iterator[Callable[[float], None]]:
    """0..1 progress bar; yields ``update(fraction)``."""
    with Progress(TextColumn(f"  {label}"), BarColumn(), TextColumn("{task.percentage:>3.0f}%"),
                  TimeRemainingColumn(), console=console, transient=True) as prog:
        task = prog.add_task(label, total=1.0)
        yield lambda f: prog.update(task, completed=max(0.0, min(1.0, f)))


@contextmanager
def status(label: str) -> Iterator[None]:
    with console.status(f"  {label}"):
        yield
