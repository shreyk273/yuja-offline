"""Fast, resumable downloads of YuJa's signed media links.

Files are fetched as 16 MB byte ranges over several connections and written in
place. A small ``.part.json`` sidecar records finished ranges, so an interrupted
download (Ctrl-C, sleep, dropped Wi-Fi, an expired link) resumes where it stopped.
Transient failures back off and retry for about two minutes before giving up.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import threading
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from urllib.parse import urljoin

import httpx

from . import media
from .auth import USER_AGENT
from .errors import LinkExpired, YujaOfflineError

CHUNK = 16 * 1024 * 1024
CONNECTIONS = 8
BACKOFF = (1, 2, 4, 8, 16, 30, 30)  # seconds between retries of a transient failure (~1.5 min)
Progress = Callable[[int, int], None]


class _Stopped(Exception):
    pass


def _client() -> httpx.Client:
    return httpx.Client(headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}, follow_redirects=True,
                        timeout=httpx.Timeout(10, connect=15))  # a stalled read is retried (and Ctrl-C noticed) in 10 s


def _check(r: httpx.Response) -> None:
    if r.status_code in (401, 403):
        raise LinkExpired("signed link expired")
    if r.status_code in (404, 410):
        raise YujaOfflineError("YuJa no longer has this stream; try again later.")
    if r.status_code in (408, 429) or r.status_code >= 500:
        raise httpx.HTTPStatusError(f"HTTP {r.status_code}", request=r.request, response=r)
    if r.status_code >= 400:
        raise YujaOfflineError(f"Download refused (HTTP {r.status_code}).")


def _retrying(fn, stop: threading.Event | None = None):
    """Run ``fn`` with backoff on network errors and 408/429/5xx; other errors pass straight through.

    With a ``stop`` event (Ctrl-C or another connection failing) the wait ends at once.
    """
    for delay in (*BACKOFF, None):
        if stop is not None and stop.is_set():
            raise _Stopped()
        try:
            return fn()
        except (httpx.TransportError, httpx.HTTPStatusError):
            if delay is None:
                raise
            pause = delay + random.random()
            if stop is not None:
                if stop.wait(pause):
                    raise _Stopped() from None
            else:
                time.sleep(pause)
    raise AssertionError("unreachable")


def _probe(client: httpx.Client, url: str) -> tuple[int | None, bool]:
    """(total size, server honours byte ranges). Never reads a full body."""
    def go():
        with client.stream("GET", url, headers={"Range": "bytes=0-0"}) as r:
            _check(r)
            cr = r.headers.get("content-range", "")
            if r.status_code == 206 and cr.startswith("bytes 0-0/") and cr.rsplit("/", 1)[1].isdigit():
                return int(cr.rsplit("/", 1)[1]), True
            length = r.headers.get("content-length", "")
            return (int(length) if length.isdigit() else None), False
    return _retrying(go)


def _check_space(folder: Path, need: int) -> None:
    free = shutil.disk_usage(folder).free
    if free < need + 200_000_000:
        raise YujaOfflineError(f"Not enough free disk space: need {need / 1e9:.1f} GB, {free / 1e9:.1f} GB free.")


def download(url: str, dest: Path, *, on_progress: Progress | None = None) -> Path:
    """Download ``url`` to ``dest`` (resuming an earlier interrupted attempt)."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    state_path = dest.with_name(dest.name + ".part.json")
    try:
        with _client() as client:
            total, ranged = _probe(client, url)
            if total:  # a resumed file already holds part of the data
                have = part.stat().st_blocks * 512 if part.exists() and part.stat().st_size == total else 0
                _check_space(dest.parent, max(0, total - have))
            if total and ranged:
                _ranged(client, url, part, state_path, total, on_progress)
            else:
                _retrying(lambda: _whole(client, url, part, total, on_progress))
    except (httpx.TransportError, httpx.HTTPStatusError) as e:
        raise YujaOfflineError(f"Download interrupted ({type(e).__name__}). Run the same command again to resume.") \
            from e
    part.replace(dest)
    state_path.unlink(missing_ok=True)
    return dest


def _whole(client: httpx.Client, url: str, part: Path, total: int | None, on_progress: Progress | None) -> None:
    done = 0
    with client.stream("GET", url) as r, open(part, "wb") as f:
        _check(r)
        for b in r.iter_raw(1 << 20):
            f.write(b)
            done += len(b)
            if on_progress:
                on_progress(done, total or done)
    if total and done != total:
        raise httpx.ReadError(f"got {done} of {total} bytes")


def _load_state(state_path: Path, part: Path, total: int) -> dict:
    try:
        state = json.loads(state_path.read_text())
    except (OSError, ValueError):
        state = {}
    if state.get("total") == total and state.get("chunk") == CHUNK and part.exists() and part.stat().st_size == total:
        return state
    with open(part, "wb") as f:  # (re)create the file: nothing in it can be trusted any more
        f.truncate(total)
    return {"total": total, "chunk": CHUNK, "done": []}


def _ranged(client: httpx.Client, url: str, part: Path, state_path: Path, total: int,
            on_progress: Progress | None) -> None:
    state = _load_state(state_path, part, total)
    done: set[int] = set(state["done"])
    lock, stop = threading.Lock(), threading.Event()
    got = [sum(min(CHUNK, total - i * CHUNK) for i in done)]
    if on_progress:
        on_progress(got[0], total)
    fd = os.open(part, os.O_RDWR)

    def save() -> None:
        state["done"] = sorted(done)
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state))
        tmp.replace(state_path)

    def fetch(i: int) -> int:
        start, end = i * CHUNK, min(total, (i + 1) * CHUNK) - 1

        def attempt() -> None:
            pos = start
            try:
                with client.stream("GET", url, headers={"Range": f"bytes={start}-{end}"}) as r:
                    _check(r)
                    if r.status_code != 206 or not r.headers.get("content-range", "").startswith(
                            f"bytes {start}-{end}/"):
                        raise httpx.HTTPStatusError("server ignored the byte range", request=r.request, response=r)
                    for b in r.iter_raw(1 << 20):
                        if stop.is_set():
                            raise _Stopped()
                        view = memoryview(b)[: end + 1 - pos]
                        while view:
                            n = os.pwrite(fd, view, pos)
                            pos, view = pos + n, view[n:]
                        with lock:
                            got[0] += len(b)
                            if on_progress:
                                on_progress(min(got[0], total), total)
                if pos != end + 1:
                    raise httpx.ReadError(f"short read on chunk {i}")
            except BaseException:
                with lock:
                    got[0] -= pos - start  # this chunk will be fetched again
                raise

        _retrying(attempt, stop)
        return i

    pool = ThreadPoolExecutor(max_workers=CONNECTIONS)
    futures = {pool.submit(fetch, i) for i in range((total + CHUNK - 1) // CHUNK) if i not in done}
    try:
        while futures:
            finished, futures = wait(futures, return_when=FIRST_COMPLETED)
            for f in finished:
                done.add(f.result())  # re-raises the first failure
            save()
    except BaseException:
        stop.set()  # Ctrl-C or a failure: stop the other connections promptly,
        client.close()  # including ones stuck waiting on a stalled read
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        os.close(fd)
        for f in futures:  # chunks that finished while we were stopping are kept for the resume
            if f.done() and not f.cancelled() and f.exception() is None:
                done.add(f.result())
        save()


def _best_variant(client: httpx.Client, url: str) -> str:
    """The highest-BANDWIDTH variant of an HLS master playlist (or the playlist itself)."""
    def get() -> httpx.Response:
        r = client.get(url)
        _check(r)
        return r

    r = _retrying(get)
    lines, best = r.text.splitlines(), (-1, url)
    for k, line in enumerate(lines):
        if line.startswith("#EXT-X-STREAM-INF") and k + 1 < len(lines):
            bw = int(line.split("BANDWIDTH=")[1].split(",")[0]) if "BANDWIDTH=" in line else 0
            if bw > best[0]:
                best = (bw, urljoin(str(r.url), lines[k + 1].strip()))
    return best[1]


def download_hls(url: str, dest: Path, expected_seconds: float) -> Path:
    """Fallback for HLS-only media: the best-quality variant, remuxed by ffmpeg (no re-encode)."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with _client() as client:
            variant = _best_variant(client, url)
    except (httpx.TransportError, httpx.HTTPStatusError) as e:
        raise YujaOfflineError(f"Download interrupted ({type(e).__name__}). Run the same command again.") from e
    tmp = dest.with_name(dest.stem + ".partial" + dest.suffix)
    media.run(["-y", "-user_agent", USER_AGENT, "-protocol_whitelist", "https,tls,tcp,crypto,file,data",
               "-i", variant, "-map", "0:v?", "-map", "0:a?", "-c", "copy", str(tmp)], f"download {dest.name}")
    if expected_seconds and media.probe(tmp).duration < 0.98 * expected_seconds:  # ffmpeg skips failed segments
        tmp.unlink(missing_ok=True)
        raise YujaOfflineError("Parts of the stream failed to download. Run the same command again.")
    tmp.replace(dest)
    return dest
