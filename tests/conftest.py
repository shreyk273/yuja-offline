import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Never touch the real config, cookies or library."""
    monkeypatch.setenv("YUJA_OFFLINE_HOME", str(tmp_path / "home"))
    yield
