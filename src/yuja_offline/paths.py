"""Where the tool keeps its own state (never inside the git repo)."""

from __future__ import annotations

import json
import os
from pathlib import Path

APP = "yuja-offline"


def data_dir() -> Path:
    """~/Library/Application Support/yuja-offline on macOS, XDG elsewhere."""
    if env := os.environ.get("YUJA_OFFLINE_HOME"):
        d = Path(env).expanduser()
    elif (mac := Path.home() / "Library" / "Application Support").is_dir():
        d = mac / APP
    else:
        d = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / APP
    d.mkdir(parents=True, exist_ok=True)
    os.chmod(d, 0o700)  # holds your session cookies
    return d


def config_path() -> Path:
    return data_dir() / "config.json"


def load_config() -> dict:
    p = config_path()
    return json.loads(p.read_text()) if p.exists() else {}


def save_config(cfg: dict) -> None:
    p = config_path()
    p.write_text(json.dumps(cfg, indent=2))
    os.chmod(p, 0o600)


def default_library() -> Path:
    """Where downloaded lectures go unless --out is given."""
    return Path(load_config().get("library", Path.home() / "Movies" / "YuJa")).expanduser()
