"""Where the tool keeps its own state (never inside the git repo or the lecture library)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

APP = "yuja-offline"


def data_dir() -> Path:
    """~/Library/Application Support/yuja-offline on macOS, XDG elsewhere. Holds your session: mode 700."""
    if env := os.environ.get("YUJA_OFFLINE_HOME"):
        d = Path(env).expanduser()
    elif sys.platform == "darwin":
        d = Path.home() / "Library" / "Application Support" / APP
    else:
        d = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / APP
    if not d.exists():
        d.mkdir(parents=True, mode=0o700)
    return d


def log_path() -> Path:
    if os.environ.get("YUJA_OFFLINE_HOME"):
        return data_dir() / f"{APP}.log"
    if sys.platform == "darwin":
        d = Path.home() / "Library" / "Logs"
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{APP}.log"
    return data_dir() / f"{APP}.log"


def _config_path() -> Path:
    return data_dir() / "config.json"


def load_config() -> dict:
    try:
        data = json.loads(_config_path().read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_config(cfg: dict) -> None:
    path = _config_path()
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(cfg, f, indent=2)
    os.replace(tmp, path)


def default_library() -> Path:
    """Where lectures go unless --out is given: ~/Movies/YuJa on a Mac, ~/Videos/YuJa elsewhere."""
    if lib := load_config().get("library"):
        return Path(lib).expanduser()
    return Path.home() / ("Movies" if sys.platform == "darwin" else "Videos") / "YuJa"


@contextmanager
def exclusive_run() -> Iterator[None]:
    """One yuja download/transcription at a time (they would fight over files and memory), Mac kept awake."""
    import fcntl

    from .errors import YujaOfflineError

    lock = open(data_dir() / "run.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise YujaOfflineError("Another yuja download is already running. Let it finish, then try again.") from None
    awake = None
    if sys.platform == "darwin":  # long batches: no idle sleep while we work (ends with this process)
        try:
            awake = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())], stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
        except OSError:
            pass
    try:
        yield
    finally:
        if awake:
            awake.terminate()
        lock.close()
