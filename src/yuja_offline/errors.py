"""Errors the user can act on. Their message is shown as-is, without a traceback."""


class YujaOfflineError(Exception):
    """Base class: ``str(err)`` is a complete, friendly explanation."""


class NotSignedIn(YujaOfflineError):
    def __init__(self, msg: str = "You're not signed in to YuJa (or the session expired). Run:  yuja login") -> None:
        super().__init__(msg)


class YujaError(YujaOfflineError):
    """YuJa refused or returned something unexpected."""


class NotAVideo(YujaError):
    """A course item that is a document, link or quiz rather than a recording."""


class LinkExpired(YujaOfflineError):
    """A signed media link stopped working (they last ~24 h); fetch a fresh one."""


class MediaError(YujaOfflineError):
    """ffmpeg could not read or write a media file."""


class TranscriptionUnavailable(YujaOfflineError):
    """No speech engine can run on this computer."""
