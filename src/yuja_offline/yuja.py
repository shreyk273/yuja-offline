"""Minimal client for the (undocumented) YuJa Lumina web API.

Everything here mirrors what YuJa's own web player does after you sign in:

* ``VideoListNodeChildrenJSON``  list a folder: course channels, lectures, sub-folders
* ``VideoJSON``                  one video's metadata + a short-lived ``contentToken``
* ``VideoSource``                signed CloudFront URLs for each recorded stream
                                 (mic audio, camera / screen / doc-cam video)
* ``CaptionFile/<key>.srt``      YuJa's own auto-captions (kept for comparison)

Only content your account can already watch is reachable; there is no DRM on
these streams, and nothing here bypasses access checks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import parse_qs, unquote, urlparse

import httpx

from . import auth
from .paths import load_config, save_config

XHR = {"X-Requested-With": "XMLHttpRequest"}
FORM = {**XHR, "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8"}


class YujaError(RuntimeError):
    pass


class NotSignedIn(YujaError):
    pass


@dataclass
class Stream:
    name: str
    audio_only: bool
    url: str
    offset_ms: int
    is_hls: bool
    has_audio: bool  # a video stream that also carries sound
    screen: bool

    @property
    def kind(self) -> str:
        return "audio" if self.audio_only else "video"


@dataclass
class Video:
    video_pid: int
    node_pid: int | None
    title: str
    description: str
    posted_utc: str
    duration: int
    video_link: str
    content_token: str
    caption_link: str | None
    raw: dict = field(repr=False, default_factory=dict)

    @property
    def date(self) -> str:
        return (self.posted_utc or "")[:10]


@dataclass
class Course:
    node_pid: int
    title: str
    code: str
    term: str
    name: str
    last_modified: int | None

    @property
    def folder_name(self) -> str:
        return safe_name(f"{self.code} {self.term} - {self.name}" if self.code else self.title)


@dataclass
class Lecture:
    video_pid: int
    node_pid: int
    title: str
    folder: str  # sub-folder path inside the course ("" for top level)


def safe_name(s: str, limit: int = 150) -> str:
    s = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', " ", s)
    s = re.sub(r"\s+", " ", s).strip(" .")
    return s[:limit] or "untitled"


def parse_video_url(url: str) -> tuple[int, int | None, int | None]:
    """(videoPID, nodePID, authCode) from any YuJa video link (incl. LMS/Canvas wrappers)."""
    if url.isdigit():
        return int(url), None, None
    for _ in range(3):  # unwrap LMSEntry.jsp?redirectURL=... style links
        q = parse_qs(urlparse(url).query)
        inner = q.get("redirectURL") or q.get("redirectUrl")
        if inner and "v=" in unquote(inner[0]):
            url = unquote(inner[0])
            continue
        break
    q = parse_qs(urlparse(url).query)
    v = q.get("v") or q.get("video") or q.get("videoPID")
    if not v:
        raise YujaError(f"Can't find a video id (v=…) in {url!r}")
    node = q.get("node") or q.get("videoListNodePID")
    a = q.get("a")
    return int(v[0]), int(node[0]) if node else None, int(a[0]) if a else None


class YuJa:
    def __init__(self, base_url: str | None = None):
        cfg = load_config()
        self.base = (base_url or cfg.get("base_url") or "").rstrip("/")
        if not self.base:
            raise SystemExit("No YuJa site configured. Run:  yuja login https://<your-school-yuja-site>")
        self.http = auth.client(self.base)

    # ---- session -------------------------------------------------------
    def signed_in(self) -> bool:
        r = self.http.get(auth.SESSION_PROBE, headers=XHR)
        return r.status_code == 200 and auth.looks_signed_in(r.text)

    def ensure_signed_in(self) -> None:
        if self.signed_in():
            return
        # Try to renew silently with the saved browser profile (works while SSO is alive).
        if auth.refresh(self.base):
            self.http = auth.client(self.base)
            if self.signed_in():
                return
        raise NotSignedIn("Your YuJa session expired. Run:  yuja login")

    def _json(self, r: httpx.Response) -> dict:
        r.raise_for_status()
        try:
            j = r.json()
        except ValueError as e:
            raise YujaError(f"Unexpected response from {r.url}: {r.text[:200]}") from e
        if isinstance(j, dict) and j.get("reason") == "PortalAuthReq":
            raise NotSignedIn("Your YuJa session expired. Run:  yuja login")
        return j

    # ---- folders / courses --------------------------------------------
    def children(self, node_pid: int) -> list[dict]:
        r = self.http.get(
            "/P/Data/VideoListNodeChildrenJSON",
            params={
                "videoListNodePID": node_pid,
                "getUserInfoJSON": "true",
                "searchTerm": "",
                "limitResults": "",
                "quickLoad": "false",
                "sortType": "",
            },
            headers=XHR,
        )
        return self._json(r).get("data") or []

    def course_root(self) -> int:
        cfg = load_config()
        if cfg.get("course_root_node"):
            return int(cfg["course_root_node"])
        inst = cfg.get("institution_pid")
        if not inst:
            raise YujaError("Don't know your institution's course list yet. Run `yuja login` once more.")
        root = self._json(
            self.http.get("/P/Data/InstitutionVideoListNodeRootJSON", params={"institutionPID": inst}, headers=XHR)
        )["data"]["videoListNodePID"]
        for n in self.children(root):
            if n.get("siblingKey") == "MediaChannel":
                cfg["course_root_node"] = n["videoListNodePID"]
                save_config(cfg)
                return n["videoListNodePID"]
        raise YujaError("Couldn't find the 'Course Channels' folder.")

    def courses(self) -> list[Course]:
        out = []
        for n in self.children(self.course_root()):
            out.append(
                Course(
                    node_pid=n["videoListNodePID"],
                    title=n.get("title") or "",
                    code=n.get("classCode") or "",
                    term=n.get("term") or "",
                    name=n.get("className") or n.get("title") or "",
                    last_modified=n.get("contentsLastModifiedTimestamp"),
                )
            )
        return out

    def find_course(self, query: str) -> Course:
        if query.isdigit():
            for c in self.courses():
                if c.node_pid == int(query):
                    return c
        norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())  # noqa: E731
        q = norm(query)
        matches = [c for c in self.courses() if q in norm(c.title) or q in norm(c.code + c.name)]
        if not matches:
            raise YujaError(f"No course matches {query!r}. Try `yuja courses`.")
        # Prefer the most recently active channel (e.g. this quarter's offering).
        matches.sort(key=lambda c: c.last_modified or 0, reverse=True)
        return matches[0]

    def lectures(self, node_pid: int, _folder: str = "") -> list[Lecture]:
        out: list[Lecture] = []
        for n in self.children(node_pid):
            if n.get("isDeleted") or n.get("hidden"):
                continue
            if n.get("videoPID"):
                out.append(Lecture(n["videoPID"], n["videoListNodePID"], n.get("title") or "", _folder))
            elif not n.get("classNode"):
                sub = f"{_folder}/{n.get('title')}" if _folder else (n.get("title") or "")
                out += self.lectures(n["videoListNodePID"], safe_name(sub))
        return out

    # ---- one video -----------------------------------------------------
    def video(self, video_pid: int, node_pid: int | None = None, auth_code: int | None = None) -> Video:
        data = {"video": video_pid}
        if node_pid:
            data["node"] = node_pid
        if auth_code:
            data["a"] = auth_code
        j = self._json(self.http.post("/P/Data/VideoJSON", data=data, headers=FORM))
        if not j.get("success"):
            raise YujaError(f"YuJa refused video {video_pid}: {j.get('reason')}")
        v = j["video"]
        return Video(
            video_pid=video_pid,
            node_pid=node_pid,
            title=v.get("videoTitle") or v.get("description") or str(video_pid),
            description=v.get("description") or "",
            posted_utc=v.get("postedUTC") or "",
            duration=int(v.get("duration") or 0),
            video_link=v["videoLink"],
            content_token=j.get("contentToken") or "",
            caption_link=v.get("captionFileLink") or None,
            raw=v,
        )

    def streams(self, v: Video) -> list[Stream]:
        """Signed URLs for every recorded stream. Prefers original MP4s; falls back to HLS."""
        for mp4_only in ("true", "false"):
            j = self._json(
                self.http.get(
                    "/P/Data/VideoSource",
                    params={
                        "video": v.video_link,
                        "videoPID": v.video_pid,
                        "videoListNodePID": v.node_pid or "",
                        "mp4Only": mp4_only,
                        "useCookie": "false",
                        "trackingClassPID": "",
                        "includeThumbnails": "false",
                        "contentToken": v.content_token,
                    },
                    headers=XHR,
                )
            )
            out = []
            for s in j.get("streams") or []:
                srcs = s.get("typeAndVideoSourceMap") or {}
                # MP4 / AUDIO = original files; *HLS = segmented fallback.
                key = next((k for k in ("MP4", "AUDIO") if k in srcs), None) or next(iter(srcs), None)
                if not key:
                    continue
                src = srcs[key]
                url = src.get("fileURL") or src.get("cloudFrontURL")
                if not url:
                    continue
                out.append(
                    Stream(
                        name=s.get("streamName") or key,
                        audio_only=bool(s.get("isAudioOnly")),
                        url=url,
                        offset_ms=int(src.get("offset") or 0),
                        is_hls="HLS" in key or ".m3u8" in url.split("?")[0],
                        has_audio=bool(s.get("hasAudioCodec")),
                        screen=bool(s.get("isScreenCapture")),
                    )
                )
            if out:
                return out
        raise YujaError(f"No playable streams for {v.title!r}.")

    def captions(self, v: Video) -> str | None:
        if not v.caption_link:
            return None
        r = self.http.get(v.caption_link, params={"contentToken": v.content_token})
        text = r.text if r.status_code == 200 else ""
        return text if "-->" in text else None
