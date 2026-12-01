"""Fast, resumable downloads of YuJa's signed media links.

Files are fetched as 16 MB byte ranges over several connections and written in
place. A small ``.part.json`` sidecar records finished ranges, so an interrupted
download (Ctrl-C, sleep, dropped Wi-Fi, an expired link) resumes where it stopped.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Callable

import httpx

from . import media
from .auth import USER_AGENT
from .errors import LinkExpired, YujaOfflineError

CHUNK = 16 * 1024 * 1024
CONNECTIONS = 8
Progress = Callable[[int, int], None]


def _check_space(folder: Path, need: int) -> None:
    free = shutil.disk_usage(folder).free
    if free < need + 200 * 1024 * 1024:
        raise YujaOfflineError(f"Not enough disk space in {folder}: need {need / 1e9:.1f} GB, "
                               f"{free / 1e9:.1f} GB free.")


def _probe(client: httpx.Client, url: str) -> tuple[int | None, bool]:
    """(total size, server honours byte ranges)."""
    r = client.get(url, headers={"Range": "bytes=0-0"})
    if r.status_code in (401, 403, 410):
        raise LinkExpired(url)
    r.raise_for_status()
    cr = r.headers.get("content-range", "")
    if r.status_code == 206 and "/" in cr and cr.rsplit("/", 1)[1].isdigit():
        return int(cr.rsplit("/", 1)[1]), True
    length = r.headers.get("content-length")
    return (int(length) if length and length.isdigit() else None), False


def _stream_whole(client: httpx.Client, url: str, part: Path, on_progress: Progress | None, total: int | None) -> None:
    done = 0
    with client.stream("GET", url) as r, open(part, "wb") as f:
        if r.status_code in (401, 403, 410):
            raise LinkExpired(url)
        r.raise_for_status()
        for b in r.iter_bytes(1 << 20):
            f.write(b)
            done += len(b)
            if on_progress:
                on_progress(done, total or done)


def download(url: str, dest: Path, *, on_progress: Progress | None = None) -> Path:
    """Download ``url`` to ``dest`` (resuming if a previous attempt was interrupted)."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    state_path = dest.with_name(dest.name + ".part.json")
    try:
        with httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True,
                          timeout=httpx.Timeout(60, connect=20)) as client:
            total, ranged = _probe(client, url)
            if total:
                _check_space(dest.parent, total)
            if not total or not ranged:
                _stream_whole(client, url, part, on_progress, total)
            else:
                _ranged(client, url, part, state_path, total, on_progress)
    except httpx.HTTPStatusError as e:
        if e.response.status_code in (401, 403, 410):
            raise LinkExpired(url) from e
        raise YujaOfflineError(f"Download failed (HTTP {e.response.status_code}). Run the command again to resume.") \
            from e
    except httpx.TransportError as e:
        raise YujaOfflineError(f"Download interrupted ({type(e).__name__}). Run the command again to resume.") from e
    part.replace(dest)
    state_path.unlink(missing_ok=True)
    return dest


def _ranged(client: httpx.Client, url: str, part: Path, state_path: Path, total: int,
            on_progress: Progress | None) -> None:
    try:
        state = json.loads(state_path.read_text()) if state_path.exists() and part.exists() else {}
    except ValueError:
        state = {}
    if state.get("total") != total or not part.exists() or part.stat().st_size != total:
        state = {"total": total, "done": []}
        with open(part, "wb") as f:
            f.truncate(total)
    done: set[int] = set(state["done"])
    n_chunks = (total + CHUNK - 1) // CHUNK
    lock = threading.Lock()
    got = [sum(min(CHUNK, total - i * CHUNK) for i in done)]
    if on_progress:
        on_progress(got[0], total)

    fd = os.open(part, os.O_RDWR)

    def fetch(i: int) -> int:
        start, end = i * CHUNK, min(total, (i + 1) * CHUNK) - 1
        for attempt in range(4):
            pos = start
            try:
                with client.stream("GET", url, headers={"Range": f"bytes={start}-{end}"}) as r:
                    if r.status_code in (401, 403, 410):
                        raise LinkExpired(url)
                    if r.status_code != 206:  # a server that ignores Range would corrupt the file
                        raise httpx.HTTPStatusError(f"expected 206, got {r.status_code}", request=r.request,
                                                    response=r)
                    for b in r.iter_bytes(1 << 20):
                        b = b[: end + 1 - pos]
                        os.pwrite(fd, b, pos)
                        pos += len(b)
                        with lock:
                            got[0] += len(b)
                            if on_progress:
                                on_progress(got[0], total)
                if pos == end + 1:
                    return i
                raise httpx.ReadError(f"short read on chunk {i}")
            except (httpx.TransportError, httpx.HTTPStatusError):
                with lock:
                    got[0] -= pos - start
                if attempt == 3:
                    raise
        return i

    pool = ThreadPoolExecutor(max_workers=CONNECTIONS)
    try:
        futures = {pool.submit(fetch, i) for i in range(n_chunks) if i not in done}
        while futures:
            finished, futures = wait(futures, return_when=FIRST_COMPLETED)
            for f in finished:
                done.add(f.result())  # re-raises the first failure
            state["done"] = sorted(done)
            tmp = state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(state))
            tmp.replace(state_path)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        os.close(fd)


def download_hls(url: str, dest: Path) -> Path:
    """Fallback for HLS-only media: ffmpeg pulls the playlist and remuxes it (no re-encode)."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.stem + ".partial" + dest.suffix)
    media.run(["-y", "-user_agent", USER_AGENT, "-i", url, "-map", "0", "-c", "copy", str(tmp)],
              f"download {dest.name}")
    tmp.replace(dest)
    return dest
