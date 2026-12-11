import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import NoReturn

import typer
from rich.text import Text

from dirseek.db import connect, init_schema
from dirseek.settings import Settings, default_mount_dir, default_settings
from dirseek.settings import load_settings as read_settings
from dirseek.theme import line

REASON_TEXT = {
    "unsupported": "unsupported format",
    "too_large": "file is too large (setting max_file_size_mb)",
    "encoding": "content is not valid UTF-8",
    "password": "password protected",
    "no_text": "no text to index",
    "corrupt": "corrupted file",
    "too_many_pages": "too many pages (setting max_pdf_pages)",
    "unreadable": "file cannot be read",
}


MAX_LISTED = 20


def fail(message: str) -> NoReturn:
    line((f"Error: {message}", "sd.error"), err=True)
    raise typer.Exit(code=1)


def warn(message: str) -> None:
    line((f"Warning: {message}", "sd.warning"), err=True)


def load_settings() -> Settings:
    try:
        return read_settings(default_settings())
    except ValueError as error:
        fail(f"Invalid configuration: {error}")


def protected_dirs(settings: Settings) -> list[Path]:
    return [
        settings.config_dir,
        settings.data_dir,
        settings.cache_dir,
        default_mount_dir(),
    ]


@contextmanager
def database(settings: Settings) -> Iterator[sqlite3.Connection]:
    if not settings.db_path.exists():
        fail(
            "dirseek is not initialized. "
            "Run /init"
        )

    conn = connect(settings.db_path)

    try:
        init_schema(conn)
        yield conn
    finally:
        conn.close()


def mounted_dir() -> Path | None:
    from dirseek.mount import is_mounted

    path = default_mount_dir()
    return path if is_mounted(path) else None


def format_time(value: str, *, seconds: bool = False) -> str:
    moment = datetime.fromisoformat(value).astimezone()
    clock = moment.strftime("%H:%M:%S" if seconds else "%H:%M")
    return f"{moment.day}.{moment.month}.{moment.year}. {clock}"


def folder_location(name: str) -> Text:
    mounted = mounted_dir()
    if mounted is None:
        return Text("The disk is shown while dirseek runs in interactive mode.", "sd.muted")
    return Text.assemble(("Location: ", "sd.label"), (str(mounted / name), "sd.muted"))


def files_text(count: int) -> str:
    return f"{count} file" if count == 1 else f"{count} files"


def joined(words: list[str] | None) -> str:
    return " ".join(words or []).strip()
