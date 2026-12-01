"""Minimal client for the (undocumented) YuJa web API, as used by YuJa's own player.

* ``VideoListNodeChildrenJSON``  list a folder: course channels, lectures, sub-folders
* ``VideoJSON``                  one video's metadata + a short-lived ``contentToken``
* ``VideoSource``                signed CloudFront URLs for each recorded stream
                                 (lecture mic, camera / screen / document-camera angles)
* ``CaptionFile/<key>.srt``      YuJa's own captions (kept for comparison)

Only content your account can already watch is reachable: the calls carry your
own session, and nothing here bypasses YuJa's access checks.
"""

from __future__ import annotations

import re
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from urllib.parse import parse_qs, unquote, urlparse

import httpx

from . import auth
from .errors import NotAVideo, NotSignedIn, YujaError
from .paths import load_config, save_config

XHR = {"X-Requested-With": "XMLHttpRequest"}
FORM = {**XHR, "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8"}
RETRY_STATUS = {429, 500, 502, 503, 504}


@dataclass(frozen=True)
class Stream:
    index: int  # position in YuJa's list: the stable identity (names can repeat or be missing)
    name: str
    audio_only: bool
    url: str
    offset_ms: int
    is_hls: bool
    has_audio: bool = False  # a camera/screen stream that carries its own sound
    screen: bool = False  # YuJa marks screen captures (usually the slides)


@dataclass(frozen=True)
class Video:
    video_pid: int
    node_pid: int | None
    auth_code: int | None
    title: str
    posted_utc: str
    duration: int
    video_link: str
    content_token: str
    caption_link: str | None

    @property
    def date(self) -> str:
        """Lecture day: the YYYY-MM-DD in the title if there is one, else the local posting day."""
        if m := re.search(r"\b(20\d\d-\d\d-\d\d)\b", self.title):
            return m[1]
        try:
            t = datetime.fromisoformat(self.posted_utc.replace("Z", "+00:00"))
            return (t if t.tzinfo else t.replace(tzinfo=UTC)).astimezone().strftime("%Y-%m-%d")
        except ValueError:
            return ""


@dataclass(frozen=True)
class Course:
    node_pid: int
    title: str
    code: str
    term: str
    name: str
    last_modified: int

    @property
    def label(self) -> str:
        return f"{self.code} {self.term} - {self.name}" if self.code else self.title


@dataclass(frozen=True)
class Lecture:
    video_pid: int
    node_pid: int
    title: str
    folder: str = ""  # sub-folder inside the course, "" at top level
    raw: dict = field(default_factory=dict, compare=False, repr=False)


def parse_video_url(url: str) -> tuple[int, int | None, int | None]:
    """(videoPID, nodePID, authCode) from any YuJa video link, including Canvas/LMS wrappers."""
    url = url.strip().strip("<>\"'")
    for _ in range(3):  # unwrap LMSEntry.jsp?redirectURL=... style links
        q = parse_qs(urlparse(url).query)
        inner = q.get("redirectURL") or q.get("redirectUrl") or q.get("redirect")
        if inner and ("v=" in unquote(inner[0]) or "video=" in unquote(inner[0])):
            url = unquote(inner[0])
        else:
            break
    q = parse_qs(urlparse(url).query)
    v = q.get("v") or q.get("video") or q.get("videoPID")
    if not v or not v[0].isdigit():
        raise YujaError("That doesn't look like a YuJa video link. Open the video in YuJa and copy the "
                        "address from the browser (it contains “?v=”).")

    def num(key: str) -> int | None:
        x = q.get(key)
        return int(x[0]) if x and x[0].isdigit() else None

    return int(v[0]), num("node") or num("videoListNodePID"), num("a")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _code_tokens(s: str) -> list[str]:
    """"BIOH1-01" / "bioH1" / "BIOH1" -> ["cse", "201", ...]."""
    return re.findall(r"[a-z]+|\d+", s.lower())


class YuJa:
    def __init__(self, base_url: str | None = None) -> None:
        cfg = load_config()
        self.base = (base_url or cfg.get("base_url") or "").rstrip("/")
        if not self.base:
            raise YujaError("No YuJa site set up yet. Run:  yuja login")
        self.http = auth.client(self.base)

    # ---- transport -------------------------------------------------------
    def _request(self, method: str, path: str, **kw) -> httpx.Response:
        for attempt in range(4):
            try:
                r = self.http.request(method, path, **kw)
            except httpx.TransportError as e:
                if attempt == 3:
                    raise YujaError(f"Can't reach {urlparse(self.base).hostname} ({type(e).__name__}). "
                                    "Check your internet connection and try again.") from e
            else:
                if r.status_code not in RETRY_STATUS or attempt == 3:
                    return r
            time.sleep(1.5 * 2 ** attempt)
        raise AssertionError("unreachable")

    def _json(self, r: httpx.Response):
        if r.status_code in (401, 403):
            raise NotSignedIn()
        if r.status_code >= 400:
            raise YujaError(f"YuJa answered {r.status_code} for {urlparse(str(r.url)).path}. Try again later.")
        try:
            data = r.json()
        except ValueError:
            if "<html" in r.text[:2000].lower():
                raise NotSignedIn() from None  # YuJa serves its login page to signed-out requests
            raise YujaError(f"Unexpected answer from YuJa ({urlparse(str(r.url)).path}).") from None
        if isinstance(data, dict) and data.get("reason") == "PortalAuthReq":
            raise NotSignedIn()
        return data

    def get_json(self, path: str, **params):
        return self._json(self._request("GET", path, params=params, headers=XHR))

    # ---- session ---------------------------------------------------------
    def signed_in(self) -> bool:
        r = self._request("GET", auth.SESSION_PROBE, headers=XHR)
        if r.status_code >= 500:  # an outage, not an expired session
            raise YujaError(f"YuJa isn't responding right now (HTTP {r.status_code}). Try again in a few minutes.")
        return r.status_code == 200 and auth.looks_signed_in(r.text)

    def ensure_signed_in(self) -> None:
        if self.signed_in():
            return
        from . import ui

        with ui.status("renewing your YuJa session…"):
            renewed = auth.refresh(self.base)  # silent while the school's SSO session is still alive
        if renewed:
            self.http = auth.client(self.base)
            if self.signed_in():
                return
        if sys.stdin.isatty():  # someone is at the keyboard: just open the sign-in window and carry on
            ui.info("Your YuJa session has expired (YuJa signs you out after a while); opening the sign-in window…")
            self.base = auth.sign_in(self.base)
            self.http = auth.client(self.base)
            if self.signed_in():
                return
        raise NotSignedIn("Your YuJa session has expired. Run:  yuja login")

    def keep_alive(self, every: float = 600.0):
        """Ping YuJa while a long download runs (it signs you out after ~30 idle minutes). Returns a stop()."""
        stop = threading.Event()

        def loop() -> None:
            while not stop.wait(every):
                try:
                    self._request("GET", auth.SESSION_PROBE, headers=XHR)
                except Exception:
                    pass

        threading.Thread(target=loop, daemon=True, name="yuja-keepalive").start()
        return stop.set

    # ---- folders / courses -------------------------------------------------
    def children(self, node_pid: int) -> list[dict]:
        data = self.get_json("/P/Data/VideoListNodeChildrenJSON", videoListNodePID=node_pid, getUserInfoJSON="true",
                             searchTerm="", limitResults="", quickLoad="false", sortType="")
        if isinstance(data, dict) and data.get("success") is False:
            raise YujaError(f"YuJa won't list this folder: {data.get('reason') or 'access denied'}.")
        items = data.get("data") if isinstance(data, dict) else None
        return [x for x in items if isinstance(x, dict)] if isinstance(items, list) else []

    def course_root(self) -> int:
        cfg = load_config()
        if cfg.get("course_root_node"):
            return int(cfg["course_root_node"])
        inst = cfg.get("institution_pid")
        if not inst:
            raise YujaError("YuJa didn't reveal your school's course list during sign-in. Run `yuja login` again, "
                            "or download by pasting a video link:  yuja get <link>")
        data = self.get_json("/P/Data/InstitutionVideoListNodeRootJSON", institutionPID=inst)
        root = (data.get("data") or {}).get("videoListNodePID") if isinstance(data, dict) else None
        if not root:
            raise YujaError("Couldn't open your school's course list on YuJa.")
        for n in self.children(root):
            if n.get("siblingKey") == "MediaChannel" or n.get("title") == "Course Channels":
                cfg["course_root_node"] = int(n["videoListNodePID"])
                save_config(cfg)
                return cfg["course_root_node"]
        raise YujaError("Couldn't find “Course Channels” on your school's YuJa.")

    def courses(self) -> list[Course]:
        out = [Course(int(n["videoListNodePID"]), n.get("title") or "", n.get("classCode") or "", n.get("term") or "",
                      n.get("className") or n.get("title") or "", int(n.get("contentsLastModifiedTimestamp") or 0))
               for n in self.children(self.course_root()) if n.get("videoListNodePID")]
        return sorted(out, key=lambda c: c.last_modified, reverse=True)

    def find_course(self, query: str) -> Course:
        courses = self.courses()
        if query.isdigit():
            for c in courses:
                if c.node_pid == int(query):
                    return c
        q, qt = _norm(query), _code_tokens(query)
        if not q:
            raise YujaError("Tell me which course, e.g.  yuja get \"BIOH1\"")
        ranked = []
        for c in courses:  # code tokens match (BIOH != BIOH1) > words in the title; then most recent
            ct, term = _code_tokens(c.code), _code_tokens(c.term)
            k = next((k for k in range(len(qt), 0, -1) if ct[:k] == qt[:k]), 0)
            if ct and k and all(t in term for t in qt[k:]):  # e.g. "BIOH1 2025 Winter": code + term words
                score = 3
            else:
                score = 1 if q in _norm(f"{c.code} {c.name} {c.title}") else 0
            if score:
                ranked.append((score, c.last_modified, c))
        if not ranked:
            raise YujaError(f"No course matches “{query}”. See your courses with:  yuja courses")
        return max(ranked, key=lambda x: (x[0], x[1]))[2]

    def lectures(self, node_pid: int, _folder: str = "", _depth: int = 0) -> list[Lecture]:
        out: list[Lecture] = []
        for n in self.children(node_pid):
            if n.get("isDeleted") or n.get("isAncestorDeleted") or n.get("hidden"):
                continue
            if n.get("videoPID"):
                out.append(Lecture(int(n["videoPID"]), int(n["videoListNodePID"]), n.get("title") or "", _folder, n))
            elif not n.get("classNode") and _depth < 4 and n.get("videoListNodePID"):
                sub = f"{_folder}/{n.get('title')}" if _folder else (n.get("title") or "")
                try:
                    out += self.lectures(int(n["videoListNodePID"]), sub, _depth + 1)
                except YujaError:
                    pass  # one sub-folder YuJa won't list must not hide the rest of the course
        # YuJa lists in "publish" order (instructors often publish in batches); video ids are
        # assigned when a recording is made, so they give the true chronological order.
        return sorted(out, key=lambda lec: lec.video_pid) if _depth == 0 else out

    # ---- one video ---------------------------------------------------------
    def video(self, video_pid: int, node_pid: int | None = None, auth_code: int | None = None) -> Video:
        data = {"video": video_pid}
        if node_pid:
            data["node"] = node_pid
        if auth_code:
            data["a"] = auth_code
        j = self._json(self._request("POST", "/P/Data/VideoJSON", data=data, headers=FORM))
        if not isinstance(j, dict) or not j.get("success") or not isinstance(j.get("video"), dict):
            reason = j.get("reason") if isinstance(j, dict) else None
            if reason and "Direct Link" in reason:
                raise YujaError("YuJa needs the full link for this video. Open it in YuJa and copy the address "
                                "from the browser (it contains “node=” or “a=”).")
            raise YujaError(f"YuJa won't open video {video_pid}: {reason or 'no details given'}.")
        v = j["video"]
        if not v.get("videoLink"):
            raise NotAVideo(f"“{v.get('videoTitle') or video_pid}” has no recording (a document, link or quiz, "
                            "or still processing).")
        return Video(video_pid, node_pid, auth_code, (v.get("videoTitle") or v.get("description") or str(video_pid)),
                     v.get("postedUTC") or "", int(v.get("duration") or 0), v["videoLink"],
                     j.get("contentToken") or "", v.get("captionFileLink") or None)

    def streams(self, v: Video) -> list[Stream]:
        """Signed URLs for every recorded stream: original MP4s if offered, else HLS."""
        for mp4_only in ("true", "false"):
            j = self.get_json("/P/Data/VideoSource", video=v.video_link, videoPID=v.video_pid,
                              videoListNodePID=v.node_pid or "", mp4Only=mp4_only, useCookie="false",
                              trackingClassPID="", includeThumbnails="false", contentToken=v.content_token)
            out = []
            for i, s in enumerate((j.get("streams") or []) if isinstance(j, dict) else []):
                srcs = s.get("typeAndVideoSourceMap") or {}
                key = next((k for k in ("MP4", "AUDIO") if k in srcs), None) or next(iter(srcs), None)
                src = srcs.get(key) or {}
                url = src.get("fileURL") or src.get("cloudFrontURL") or ""
                if urlparse(url).scheme == "https":  # never fetch lecture media over plain http
                    out.append(Stream(i, str(s.get("streamName") or key), bool(s.get("isAudioOnly")), url,
                                      int(src.get("offset") or 0), "HLS" in str(key) or ".m3u8" in url.split("?")[0],
                                      bool(s.get("hasAudioCodec")), bool(s.get("isScreenCapture"))))
            if out:
                return out
        raise YujaError(f"YuJa offers no downloadable streams for “{v.title}”.")

    def captions(self, v: Video) -> str | None:
        """YuJa's own captions, or None. Never raises: they are only kept for comparison."""
        if not v.caption_link:
            return None
        try:
            r = self._request("GET", v.caption_link, params={"contentToken": v.content_token})
        except YujaError:
            return None
        return r.text if r.status_code == 200 and "-->" in r.text else None
