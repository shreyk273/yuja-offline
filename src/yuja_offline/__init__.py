"""yuja-offline: download your YuJa lectures and re-transcribe them locally."""


def main() -> None:
    from .cli import main as _main

    _main()
