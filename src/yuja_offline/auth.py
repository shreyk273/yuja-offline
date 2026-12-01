"""Sign in to YuJa once in a real browser window and reuse that session.

``yuja login`` opens Google Chrome (or Playwright's Chromium) with a profile that
belongs to this tool. You sign in exactly as you normally would (school SSO, Duo,
etc.); the tool never sees your password. Afterwards the session cookies are saved
to ``cookies.json`` (mode 600) in the tool's data folder and reused for API calls
and downloads. Because the browser profile persists, ``refresh()`` can usually
renew an expired YuJa session headlessly as long as your SSO session is alive.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

from .paths import data_dir

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36"
)


def profile_dir() -> Path:
    return data_dir() / "browser-profile"


def cookies_path() -> Path:
    return data_dir() / "cookies.json"


def _launch(p, headless: bool):
    kwargs = dict(user_data_dir=str(profile_dir()), headless=headless, viewport=None)
    try:
        return p.chromium.launch_persistent_context(channel="chrome", **kwargs)
    except Exception:
        # No Google Chrome installed: fall back to Playwright's Chromium
        # (run `uv run playwright install chromium` once).
        return p.chromium.launch_persistent_context(**kwargs)


XHR = {"X-Requested-With": "XMLHttpRequest"}


def _host_cookies(cookies: list[dict], base_url: str) -> list[dict]:
    """Keep only cookies the YuJa host would receive (drop SSO / Duo / Google cookies)."""
    host = urlparse(base_url).hostname or ""
    return [c for c in cookies if host == c["domain"].lstrip(".") or host.endswith("." + c["domain"].lstrip("."))]


def _save(cookies: list[dict], base_url: str) -> None:
    path = cookies_path()
    path.write_text(json.dumps({"saved_at": time.time(), "cookies": _host_cookies(cookies, base_url)}, indent=1))
    os.chmod(path, 0o600)


SESSION_PROBE = "/P/DataPage/UserClassListJSON?includeClassPID=-1"


def looks_signed_in(body: str) -> bool:
    """Signed in, this endpoint answers JSON; signed out, YuJa serves its HTML login page."""
    try:
        return json.loads(body).get("success") is True
    except (ValueError, AttributeError):
        return False


def _session_alive(ctx, base_url: str) -> bool:
    try:
        r = ctx.request.get(base_url.rstrip("/") + SESSION_PROBE, headers=XHR)
        return r.ok and looks_signed_in(r.text())
    except Exception:
        return False


def login(base_url: str, timeout_s: int = 600) -> dict:
    """Open a browser window, wait until the user has signed in, save cookies.

    Returns facts learned along the way (currently the institution id YuJa uses
    to list course channels).
    """
    from playwright.sync_api import sync_playwright

    learned: dict = {}

    def on_request(req) -> None:
        m = re.search(r"InstitutionVideoListNodeRootJSON\?institutionPID=(\d+)", req.url)
        if m:
            learned["institution_pid"] = int(m.group(1))

    with sync_playwright() as p:
        ctx = _launch(p, headless=False)
        ctx.on("request", on_request)
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        page.goto(base_url)
        print("Sign in to YuJa in the browser window (SSO / Duo as usual). Waiting…", flush=True)
        deadline = time.time() + timeout_s
        while not _session_alive(ctx, base_url):
            if time.time() > deadline:
                ctx.close()
                raise SystemExit("Timed out waiting for sign-in.")
            time.sleep(2)
        # Load the media library once so we learn how to list your course channels.
        page.goto(base_url.rstrip("/") + "/P/VideoManagement/MediaLibrary")
        for _ in range(30):
            if "institution_pid" in learned:
                break
            page.wait_for_timeout(500)
        _save(ctx.cookies(), base_url)
        ctx.close()
    return learned


def refresh(base_url: str) -> bool:
    """Renew the YuJa session headlessly with the saved profile. True if it worked."""
    from playwright.sync_api import sync_playwright

    if not profile_dir().exists():
        return False
    with sync_playwright() as p:
        ctx = _launch(p, headless=True)
        page = ctx.new_page()
        try:
            page.goto(base_url, wait_until="networkidle", timeout=45_000)
        except Exception:
            pass
        ok = _session_alive(ctx, base_url)
        if ok:
            _save(ctx.cookies(), base_url)
        ctx.close()
    return ok


def load_cookies() -> list[dict]:
    path = cookies_path()
    if not path.exists():
        raise SystemExit("Not signed in yet. Run:  yuja login https://<your-school>.yuja.com")
    return json.loads(path.read_text())["cookies"]


def client(base_url: str) -> httpx.Client:
    jar = httpx.Cookies()
    for c in load_cookies():
        jar.set(c["name"], c["value"], domain=c["domain"], path=c.get("path", "/"))
    return httpx.Client(
        base_url=base_url,
        cookies=jar,
        headers={"User-Agent": USER_AGENT, "Referer": base_url.rstrip("/") + "/"},
        follow_redirects=True,
        timeout=60,
    )


def write_netscape_cookies(dest: Path) -> Path:
    """cookies.txt for yt-dlp / ffmpeg-based downloaders."""
    lines = ["# Netscape HTTP Cookie File"]
    for c in load_cookies():
        domain = c["domain"]
        include_sub = "TRUE" if domain.startswith(".") else "FALSE"
        expires = int(c.get("expires") or 0)
        expires = max(expires, 0)
        lines.append(
            "\t".join(
                [
                    domain,
                    include_sub,
                    c.get("path", "/"),
                    "TRUE" if c.get("secure") else "FALSE",
                    str(expires),
                    c["name"],
                    c["value"],
                ]
            )
        )
    dest.write_text("\n".join(lines) + "\n")
    os.chmod(dest, 0o600)
    return dest
