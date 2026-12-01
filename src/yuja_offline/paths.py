"""Where the tool keeps its own state (never inside the git repo or the lecture library)."""

from __future__ import annotations

import json
import os
import sys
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
