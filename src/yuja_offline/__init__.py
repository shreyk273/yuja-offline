"""yuja-offline: download your YuJa lectures and re-transcribe them locally."""

__version__ = "1.0.0"


def main() -> None:
    from .cli import main as _main

    _main()
