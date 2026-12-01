"""Sign in to YuJa once in a real browser window and reuse that session.

``yuja login`` opens a browser window with a profile that belongs to this tool
(Google Chrome or Microsoft Edge if installed, otherwise a private Chromium that is
downloaded once). You sign in exactly as usual (school SSO, Duo, ...); the tool
never sees your password. The YuJa session cookies are then saved (mode 600) and
reused. Because the profile persists, an expired YuJa session is usually renewed
silently (:func:`refresh`) while your school's SSO session is still alive.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

from .errors import NotSignedIn, YujaOfflineError
from .paths import data_dir, load_config, save_config

USER_AGENT = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/142.0.0.0 Safari/537.36")
XHR = {"X-Requested-With": "XMLHttpRequest"}
# Signed in, this answers JSON; signed out, YuJa serves its HTML login page.
SESSION_PROBE = "/P/DataPage/UserClassListJSON?includeClassPID=-1"
LOGIN_TIMEOUT_S = 15 * 60


def profile_root() -> Path:
    return data_dir() / "browser-profile"


def profile_dir(browser: str) -> Path:
    """One profile per browser (a profile used by a newer browser can't be opened by an older one)."""
    root = profile_root()
    if (root / "Default").exists() and not (root / "chrome").exists():  # pre-1.0 layout: a Chrome profile
        tmp = root.with_name("browser-profile.migrating")
        root.rename(tmp)
        root.mkdir()
        tmp.rename(root / "chrome")
    return root / browser


def cookies_path() -> Path:
    return data_dir() / "cookies.json"


def looks_signed_in(body: str) -> bool:
    try:
        return json.loads(body).get("success") is True
    except (ValueError, AttributeError):
        return False


# --------------------------------------------------------------------------- which site
def site_candidates(text: str) -> list[str]:
    t = text.strip().strip("/")
    if "://" in t:
        try:
            u = urlparse(t)
        except ValueError:  # e.g. a malformed IPv6 address: just no candidates
            return []
        return [f"https://{u.netloc}"] if u.netloc else []
    host = t.split("/")[0]
    if "." in host:
        return [f"https://{host}"]
    return [f"https://{host.lower()}.yuja.com"]  # just the school's short name, e.g. "myschool"


def find_site(text: str) -> str:
    """Normalise what the user typed into a YuJa site origin, checking that it really is YuJa."""
    if not (text or "").strip():
        raise YujaOfflineError("Type your school's YuJa address, e.g. yourschool.yuja.com.")
    for origin in site_candidates(text):
        try:
            r = httpx.get(origin, follow_redirects=True, timeout=20, headers={"User-Agent": USER_AGENT})
        except Exception:  # bad address, DNS failure, TLS error, timeout...
            continue
        if r.status_code < 500 and "yuja" in r.text.lower():
            final = urlparse(str(r.url))
            # A vanity address may forward to the real site; SSO pages live elsewhere, so only follow to YuJa hosts.
            if final.scheme == "https" and final.netloc and ("yuja" in final.netloc or final.netloc == urlparse(origin).netloc):
                return f"https://{final.netloc}"
            return origin
    raise YujaOfflineError(f"Couldn't find a YuJa site at “{text.strip()}”. Use the address you see in the browser "
                           "when you watch a lecture, e.g. yourschool.yuja.com or media.yourschool.edu.")


# --------------------------------------------------------------------------- browser
def _install_chromium() -> None:
    print("Setting up a browser for sign-in (one-time download, about 150 MB)…", flush=True)
    cp = subprocess.run([sys.executable, "-I", "-m", "playwright", "install", "chromium"], capture_output=True,
                        text=True, stdin=subprocess.DEVNULL)
    if cp.returncode != 0:
        raise YujaOfflineError("Couldn't download the sign-in browser. Check your internet connection, or install "
                               "Google Chrome, then run `yuja login` again.")


def _no_password_saving(profile: Path) -> None:
    prefs = profile / "Default" / "Preferences"
    try:
        data = json.loads(prefs.read_text()) if prefs.exists() else {}
    except (OSError, ValueError):
        data = {}
    data["credentials_enable_service"] = False
    data.setdefault("profile", {})["password_manager_enabled"] = False
    prefs.parent.mkdir(parents=True, exist_ok=True)
    prefs.write_text(json.dumps(data))


def _browsers() -> list[tuple[str, dict]]:
    """Installed Chromium-family browsers Playwright can drive, best first; Playwright's own Chromium last."""
    found: list[tuple[str, dict]] = [("chrome", {"channel": "chrome"}), ("msedge", {"channel": "msedge"})]
    home_apps, apps = Path.home() / "Applications", Path("/Applications")
    for key, path in (("chrome-user", home_apps / "Google Chrome.app/Contents/MacOS/Google Chrome"),
                      ("brave", home_apps / "Brave Browser.app/Contents/MacOS/Brave Browser"),
                      ("brave", apps / "Brave Browser.app/Contents/MacOS/Brave Browser"),
                      ("chromium-app", apps / "Chromium.app/Contents/MacOS/Chromium")):
        if path.exists() and key not in {k for k, _ in found}:
            found.append((key, {"executable_path": str(path)}))
    return found + [("playwright-chromium", {})]


def _launch(p, headless: bool):
    """A persistent browser window with this tool's own profile (never your everyday browser profile)."""
    last: Exception | None = None
    for key, how in _browsers():
        profile = profile_dir(key)
        _no_password_saving(profile)
        for attempt in range(2):
            try:
                return p.chromium.launch_persistent_context(
                    user_data_dir=str(profile), headless=headless, viewport=None,
                    args=["--no-first-run", "--no-default-browser-check"], **how)
            except Exception as e:  # Playwright raises its own Error type for everything
                last = e
                msg = str(e)
                if "ProcessSingleton" in msg or "already in use" in msg or "SingletonLock" in msg:
                    raise YujaOfflineError("Another yuja sign-in window is still open. Close it and try again.") from e
                if key == "playwright-chromium" and attempt == 0 and "Executable doesn't exist" in msg:
                    _install_chromium()
                    continue
                break
    raise YujaOfflineError(f"Couldn't open a browser window for sign-in ({type(last).__name__}). "
                           "Installing Google Chrome usually fixes this.") from last


def _host_cookies(cookies: list[dict], base_url: str) -> list[dict]:
    """Keep only cookies the YuJa host receives (drop SSO / Duo / Google cookies)."""
    host = urlparse(base_url).hostname or ""
    out = []
    for c in cookies:
        d = c.get("domain", "").lstrip(".")
        if d and (host == d or host.endswith("." + d)):
            out.append(c)
    return out


def _save(cookies: list[dict], base_url: str) -> None:
    path = cookies_path()
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"saved_at": time.time(), "site": base_url, "cookies": _host_cookies(cookies, base_url)}, f)
    os.replace(tmp, path)


def _session_alive(ctx, base_url: str) -> bool:
    try:
        r = ctx.request.get(base_url.rstrip("/") + SESSION_PROBE, headers=XHR, timeout=15_000)
        return r.ok and looks_signed_in(r.text())
    except Exception:
        return False


def _canonical(ctx, base_url: str) -> str:
    """The origin YuJa really serves from (a school's vanity domain may redirect to it)."""
    try:
        r = ctx.request.get(base_url.rstrip("/") + SESSION_PROBE, headers=XHR, timeout=15_000)
        u = urlparse(r.url)
        if r.ok and looks_signed_in(r.text()) and u.scheme == "https" and u.netloc:
            return f"https://{u.netloc}"
    except Exception:
        pass
    return base_url


def login(base_url: str) -> dict:
    """Open a window, wait until the user has signed in, save the session.

    Returns what was learned on the way (the institution id YuJa uses to list course channels).
    """
    from playwright.sync_api import sync_playwright

    learned: dict = {}

    def on_request(req) -> None:
        if "institution_pid" in learned:
            return
        try:
            body = req.post_data or ""
        except Exception:
            body = ""
        m = re.search(r"[?&]institutionPID=(\d+)", req.url) or re.search(r"institutionPID=(\d+)", body)
        if m:
            learned["institution_pid"] = int(m.group(1))

    with sync_playwright() as p:
        ctx = _launch(p, headless=False)
        try:
            ctx.on("request", on_request)
            page = ctx.pages[0] if ctx.pages else ctx.new_page()
            try:
                page.goto(base_url, wait_until="domcontentloaded", timeout=60_000)
            except Exception as e:
                raise YujaOfflineError(f"Couldn't open {base_url}. Check your internet connection.") from e
            print("Sign in to YuJa in the browser window (SSO / Duo as usual). Waiting…", flush=True)
            deadline = time.time() + LOGIN_TIMEOUT_S
            while not _session_alive(ctx, base_url):
                if not ctx.pages:
                    raise YujaOfflineError("The sign-in window was closed before sign-in finished. "
                                           "Run `yuja login` again.")
                if time.time() > deadline:
                    raise YujaOfflineError("Gave up waiting for sign-in after 15 minutes. Run `yuja login` again.")
                time.sleep(2)
            _save(ctx.cookies(), base_url)  # keep the session even if the window is closed right away
            # Visit the media library once: its first request reveals how to list course channels.
            try:
                page = ctx.pages[0] if ctx.pages else ctx.new_page()
                page.goto(base_url.rstrip("/") + "/P/VideoManagement/MediaLibrary", wait_until="domcontentloaded",
                          timeout=60_000)
                for _ in range(40):
                    if "institution_pid" in learned:
                        break
                    page.wait_for_timeout(500)
            except Exception:
                pass  # course listing is optional; links still work
            try:  # best effort: the session was saved above, even if the window is closed by now
                base_url = _canonical(ctx, base_url)
                _save(ctx.cookies(), base_url)
            except Exception:
                pass
            learned["base_url"] = base_url
        finally:
            try:
                ctx.close()
            except Exception:
                pass
    return learned


def refresh(base_url: str) -> bool:
    """Renew the YuJa session headlessly with the saved profile (≤ ~30 s). True if it worked. Never raises."""
    profile_dir("chrome")  # migrates a pre-1.0 profile so it can be reused here
    if not any(profile_root().glob("*/Default")):
        return False
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            ctx = _launch(p, headless=True)
            try:
                try:  # YuJa's SAML entry point; the landing page itself never starts single sign-on
                    ctx.new_page().goto(base_url.rstrip("/") + "/D/SamlAuthentication", wait_until="commit",
                                        timeout=20_000)
                except Exception:
                    pass
                for _ in range(15):  # SSO redirects bounce back to YuJa within a few seconds
                    if _session_alive(ctx, base_url):
                        _save(ctx.cookies(), base_url)
                        return True
                    time.sleep(1)
                return False
            finally:
                ctx.close()
    except Exception:
        return False


def sign_in(site: str) -> str:
    """Find the school's YuJa site, sign in, and remember it. Returns the site's origin."""
    cfg = load_config()
    base = find_site(site)
    learned = login(base)
    base = learned.pop("base_url", base)
    if base != cfg.get("base_url"):
        for key in ("course_root_node", "institution_pid", "follow"):  # these belong to the old school
            cfg.pop(key, None)
    cfg.update(base_url=base, **learned)
    save_config(cfg)
    return base


def forget() -> None:
    """Delete the saved YuJa session and the sign-in browser profile."""
    cookies_path().unlink(missing_ok=True)
    shutil.rmtree(profile_root(), ignore_errors=True)


def load_cookies(base_url: str) -> list[dict]:
    try:
        data = json.loads(cookies_path().read_text())
    except (OSError, ValueError):
        raise NotSignedIn("Not signed in yet. Run:  yuja login") from None
    if data.get("site", base_url) != base_url:
        raise NotSignedIn(f"Your saved sign-in is for {data.get('site')}. Run:  yuja login")
    return data.get("cookies") or []


def client(base_url: str) -> httpx.Client:
    jar = httpx.Cookies()
    for c in load_cookies(base_url):
        jar.set(c["name"], c["value"], domain=c["domain"], path=c.get("path", "/"))
    return httpx.Client(base_url=base_url, cookies=jar, follow_redirects=True, timeout=httpx.Timeout(60, connect=20),
                        headers={"User-Agent": USER_AGENT, "Referer": base_url.rstrip("/") + "/"})
