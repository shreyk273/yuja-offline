"""Fast, resumable downloads of YuJa's signed CloudFront MP4 links.

Files are fetched as 16 MB byte ranges over several connections and written in
place. A small ``.part.json`` sidecar records finished ranges, so an interrupted
download (or an expired signed URL) resumes where it stopped.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

import httpx

from .auth import USER_AGENT

CHUNK = 16 * 1024 * 1024


class LinkExpired(RuntimeError):
    """The signed URL stopped working (usually after ~24 h); ask YuJa for a fresh one."""


def _size(client: httpx.Client, url: str) -> int | None:
    r = client.get(url, headers={"Range": "bytes=0-0"})
    if r.status_code in (401, 403):
        raise LinkExpired(url)
    r.raise_for_status()
    cr = r.headers.get("content-range", "")
    if "/" in cr:
        return int(cr.rsplit("/", 1)[1])
    return int(r.headers["content-length"]) if r.status_code == 200 else None


def download(
    url: str,
    dest: Path,
    *,
    connections: int = 8,
    on_progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Download ``url`` to ``dest``. ``on_progress(done_bytes, total_bytes)``."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    state_path = dest.with_name(dest.name + ".part.json")

    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=60, follow_redirects=True) as client:
        total = _size(client, url)
        if not total:  # server won't tell us the size: plain streaming download
            with client.stream("GET", url) as r, open(part, "wb") as f:
                if r.status_code in (401, 403):
                    raise LinkExpired(url)
                r.raise_for_status()
                for b in r.iter_bytes(1 << 20):
                    f.write(b)
            part.rename(dest)
            return dest

        state = json.loads(state_path.read_text()) if state_path.exists() and part.exists() else {}
        if state.get("total") != total:
            state = {"total": total, "done": []}
        done: set[int] = set(state["done"])
        n_chunks = (total + CHUNK - 1) // CHUNK

        if not part.exists() or part.stat().st_size != total:
            with open(part, "wb") as f:
                f.truncate(total)

        lock = threading.Lock()
        progress = [sum(min(CHUNK, total - i * CHUNK) for i in done)]
        if on_progress:
            on_progress(progress[0], total)

        fd = os.open(part, os.O_RDWR)

        def fetch(i: int) -> int:
            start = i * CHUNK
            end = min(total, start + CHUNK) - 1
            for attempt in range(4):
                try:
                    pos = start
                    with client.stream("GET", url, headers={"Range": f"bytes={start}-{end}"}) as r:
                        if r.status_code in (401, 403):
                            raise LinkExpired(url)
                        r.raise_for_status()
                        for b in r.iter_bytes(1 << 20):
                            os.pwrite(fd, b, pos)
                            pos += len(b)
                            with lock:
                                progress[0] += len(b)
                                if on_progress:
                                    on_progress(progress[0], total)
                    if pos != end + 1:
                        raise httpx.ReadError(f"short read on chunk {i}")
                    return i
                except (httpx.TransportError, httpx.HTTPStatusError):
                    with lock:  # roll back partial progress for this chunk and retry
                        progress[0] -= pos - start
                    if attempt == 3:
                        raise
            return i

        try:
            with ThreadPoolExecutor(max_workers=connections) as pool:
                futures = [pool.submit(fetch, i) for i in range(n_chunks) if i not in done]
                for fut in as_completed(futures):
                    done.add(fut.result())
                    with lock:
                        state["done"] = sorted(done)
                        state_path.write_text(json.dumps(state))
        finally:
            os.close(fd)

    part.rename(dest)
    state_path.unlink(missing_ok=True)
    return dest


def download_hls(url: str, dest: Path) -> Path:
    """Fallback for HLS-only media: let ffmpeg pull and remux the playlist (no re-encode)."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.stem + ".part" + dest.suffix)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-user_agent", USER_AGENT, "-i", url, "-map", "0", "-c", "copy", str(tmp)],
        check=True,
    )
    tmp.rename(dest)
    return dest
