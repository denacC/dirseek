import sys
from pathlib import Path
from time import monotonic

import typer

from dirseek.theme import GOLD, MUTED, RESET, SILVER, TRACK, ansi, blend, hex_rgb

BAR_WIDTH = 24
REFRESH_SECONDS = 0.08

SPINNER = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")

GOLD_ANSI = ansi(hex_rgb(GOLD))
GOLD_BOLD_ANSI = ansi(hex_rgb(GOLD), bold=True)
SILVER_ANSI = ansi(hex_rgb(SILVER))
MUTED_ANSI = ansi(hex_rgb(MUTED))
TRACK_ANSI = ansi(hex_rgb(TRACK))


class ProgressDisplay:
    def __init__(self) -> None:
        self._last_update = 0.0
        self._phase = ""
        self._interactive = sys.stdout.isatty()

        self._last_scan: tuple[int, int] | None = None
        self._last_index: tuple[int, int] | None = None

    def _paint(self, color: str, text: str) -> str:
        return f"{color}{text}{RESET}" if self._interactive else text

    def _counts(self, directories: int, files: int) -> str:
        return (
            self._paint(GOLD_BOLD_ANSI, str(directories))
            + self._paint(SILVER_ANSI, " directory | " if directories == 1 else " directories | ")
            + self._paint(GOLD_BOLD_ANSI, str(files))
            + self._paint(SILVER_ANSI, " file" if files == 1 else " files")
        )

    def _bar(self, filled: int) -> str:
        if not self._interactive:
            return "█" * filled + "░" * (BAR_WIDTH - filled)
        cells = [
            f"{ansi(blend(index / max(BAR_WIDTH - 1, 1)))}█" for index in range(filled)
        ]
        return "".join(cells) + f"{TRACK_ANSI}{'░' * (BAR_WIDTH - filled)}{RESET}"

    def _write(self, message: str, *, force: bool = False) -> None:
        now = monotonic()

        if not force and now - self._last_update < REFRESH_SECONDS:
            return

        self._last_update = now

        if self._interactive:
            typer.echo(f"\r\x1b[2K{message}", nl=False)
        elif force:
            typer.echo(message)

    def scan(
        self,
        directories: int,
        files: int,
        path: Path,
    ) -> None:
        if self._phase != "scan":
            self.finish()
            self._phase = "scan"

            if self._interactive:
                typer.echo(self._paint(SILVER_ANSI, "Scanning directories..."))

        self._last_scan = (directories, files)

        spinner = SPINNER[directories % len(SPINNER)]

        message = (
            self._paint(GOLD_ANSI, spinner)
            + self._paint(SILVER_ANSI, " Scanning: ")
            + self._counts(directories, files)
            + self._paint(SILVER_ANSI, " | ")
            + self._paint(MUTED_ANSI, path.name[:30])
        )

        self._write(message)

    def index(
        self,
        completed: int,
        total: int,
        path: Path,
    ) -> None:
        if self._phase != "index":
            self.finish()
            self._phase = "index"

            if self._interactive:
                typer.echo(self._paint(SILVER_ANSI, "Indexing documents..."))

        self._last_index = (completed, total)

        self._write(
            self._index_bar(completed, total)
            + self._paint(SILVER_ANSI, " | ")
            + self._paint(MUTED_ANSI, path.name[:30])
        )

    def _index_bar(self, completed: int, total: int) -> str:
        fraction = completed / total if total else 1.0
        return (
            self._paint(SILVER_ANSI, "Indexing [")
            + self._bar(round(BAR_WIDTH * fraction))
            + self._paint(SILVER_ANSI, "] ")
            + self._paint(GOLD_BOLD_ANSI, str(completed))
            + self._paint(SILVER_ANSI, "/")
            + self._paint(GOLD_BOLD_ANSI, str(total))
            + self._paint(SILVER_ANSI, " (")
            + self._paint(GOLD_BOLD_ANSI, f"{fraction:.0%}")
            + self._paint(SILVER_ANSI, ")")
        )

    def finish(self) -> None:
        if self._phase == "scan" and self._last_scan is not None:
            directories, files = self._last_scan

            message = self._paint(SILVER_ANSI, "Scanned: ") + self._counts(directories, files)

            self._write(message, force=True)

        elif self._phase == "index" and self._last_index is not None:
            self._write(self._index_bar(*self._last_index), force=True)

        else:
            return

        if self._interactive:
            typer.echo()

        self._phase = ""
        self._last_update = 0.0
        self._last_scan = None
        self._last_index = None

