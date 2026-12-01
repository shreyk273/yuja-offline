import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from yuja_offline import download as dl
from yuja_offline.errors import LinkExpired, YujaOfflineError

BLOB = bytes(range(256)) * 4096 * 9  # ~9 MB


class Handler(BaseHTTPRequestHandler):
    mode = "ranged"  # "ranged" | "ignore-range" | "expired" | "flaky"
    calls = 0
    failed_once: set = set()

    def log_message(self, *a):
        pass

    def do_GET(self):
        cls = type(self)
        cls.calls += 1
        if cls.mode == "expired":
            self.send_response(403)
            self.end_headers()
            return
        rng = self.headers.get("Range")
        if rng and cls.mode != "ignore-range":
            a, b = rng.split("=")[1].split("-")
            a, b = int(a), min(int(b), len(BLOB) - 1)
            body = BLOB[a:b + 1]
            if cls.mode == "flaky" and rng not in cls.failed_once and len(body) > 10:
                cls.failed_once.add(rng)  # every range is cut short once: the client must retry it
                body = body[: len(body) // 2]  # short read: client must retry
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {a}-{b}/{len(BLOB)}")
                self.send_header("Content-Length", str(b - a + 1))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
                self.connection.close()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(BLOB)}")
        else:
            body = BLOB
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(dl, "BACKOFF", (0, 0))


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(dl, "CHUNK", 1024 * 1024)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    Handler.calls = 0
    Handler.failed_once = set()
    yield f"http://127.0.0.1:{srv.server_address[1]}/f.mp4"
    srv.shutdown()


@pytest.mark.parametrize("mode", ["ranged", "ignore-range", "flaky"])
def test_download_modes(server, tmp_path, mode):
    Handler.mode = mode
    seen = []
    out = dl.download(server, tmp_path / "f.mp4", on_progress=lambda d, t: seen.append((d, t)))
    assert out.read_bytes() == BLOB
    assert seen and seen[-1][0] == len(BLOB)
    assert not list(tmp_path.glob("*.part*"))


def test_resume_skips_finished_chunks(server, tmp_path):
    Handler.mode = "ranged"
    dest = tmp_path / "f.mp4"
    part = tmp_path / "f.mp4.part"
    part.write_bytes(BLOB[: 3 * dl.CHUNK] + b"\0" * (len(BLOB) - 3 * dl.CHUNK))
    (tmp_path / "f.mp4.part.json").write_text(f'{{"total": {len(BLOB)}, "chunk": {dl.CHUNK}, "done": [0, 1, 2]}}')
    dl.download(server, dest)
    assert dest.read_bytes() == BLOB
    assert Handler.calls == 1 + (len(BLOB) + dl.CHUNK - 1) // dl.CHUNK - 3  # probe + missing chunks only


def test_expired_link(server, tmp_path):
    Handler.mode = "expired"
    with pytest.raises(LinkExpired):
        dl.download(server, tmp_path / "f.mp4")


def test_unreachable(tmp_path):
    with pytest.raises(YujaOfflineError):
        dl.download("http://127.0.0.1:9/nothing", tmp_path / "f.mp4")


def test_stale_state_is_not_trusted(server, tmp_path):
    Handler.mode = "ranged"
    (tmp_path / "f.mp4.part").write_bytes(b"short")  # wrong size: the recorded chunks can't be trusted
    (tmp_path / "f.mp4.part.json").write_text(f'{{"total": {len(BLOB)}, "chunk": {dl.CHUNK}, "done": [0, 1]}}')
    assert dl.download(server, tmp_path / "f.mp4").read_bytes() == BLOB


def test_gone(server, tmp_path, monkeypatch):
    Handler.mode = "expired"
    monkeypatch.setattr(Handler, "do_GET", lambda self: (self.send_response(404), self.end_headers()))
    with pytest.raises(YujaOfflineError, match="no longer has"):
        dl.download(server, tmp_path / "f.mp4")


def test_ctrl_c_stops_a_stalled_download_quickly(tmp_path, monkeypatch):
    import os
    import signal
    import time

    class Stall(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            rng = self.headers.get("Range", "")
            if rng == "bytes=0-0":
                self.send_response(206)
                self.send_header("Content-Range", f"bytes 0-0/{len(BLOB)}")
                self.send_header("Content-Length", "1")
                self.end_headers()
                self.wfile.write(BLOB[:1])
                return
            a, b = map(int, rng.split("=")[1].split("-"))
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(BLOB)}")
            self.send_header("Content-Length", str(b - a + 1))
            self.end_headers()
            self.wfile.write(BLOB[a:a + 1000])
            self.wfile.flush()
            time.sleep(20)  # stall mid-body

    monkeypatch.setattr(dl, "CHUNK", 1024 * 1024)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Stall)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    threading.Timer(1.0, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
    t0 = time.time()
    with pytest.raises(KeyboardInterrupt):
        dl.download(f"http://127.0.0.1:{srv.server_address[1]}/f.mp4", tmp_path / "f.mp4")
    assert time.time() - t0 < 13  # within one read timeout, not minutes
    assert (tmp_path / "f.mp4.part.json").exists()  # resumable
    srv.shutdown()
