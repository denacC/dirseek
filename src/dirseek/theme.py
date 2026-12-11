import sys
from pathlib import Path

from rich.console import Console
from rich.text import Text
from rich.theme import Theme

SILVER = "#CDD2D8"
GOLD = "#E9E686"
MIST = "#DBDCAF"
MUTED = "#A0A0A0"
BORDER = "#6E737B"
TRACK = "#4B5057"
SUCCESS = "#A3BE8C"
WARNING = "#E5C07B"
ERROR = "#E06C75"

SILVER_RGB = (205, 210, 216)
GOLD_RGB = (233, 230, 134)

PANEL_PADDING = (0, 1, 0, 2)

THEME = Theme(
    {
        "sd.label": SILVER,
        "sd.value": f"bold {GOLD}",
        "sd.accent": GOLD,
        "sd.mist": MIST,
        "sd.muted": MUTED,
        "sd.border": BORDER,
        "sd.title": f"bold {SILVER}",
        "sd.success": SUCCESS,
        "sd.warning": WARNING,
        "sd.error": ERROR,
    }
)

SIZE_UNITS = (("GB", 10**9, 2), ("MB", 10**6, 1), ("KB", 10**3, 0))

_consoles: dict[int, tuple[object, Console]] = {}


def format_size(size: int) -> str:
    for unit, factor, decimals in SIZE_UNITS:
        if size >= factor:
            return f"{size / factor:.{decimals}f} {unit}"
    return f"{size} B"


def file_size(path: str | Path) -> int | None:
    try:
        return Path(path).stat().st_size
    except OSError:
        return None


def size_text(size: int | None) -> tuple[str, str]:
    return (f"  {format_size(size)}" if size is not None else "", "sd.value")


def get_console(*, err: bool = False) -> Console:
    stream = sys.stderr if err else sys.stdout
    cached = _consoles.get(id(stream))
    if cached is None or cached[0] is not stream:
        cached = (
            stream,
            Console(file=stream, theme=THEME, highlight=False, soft_wrap=True, emoji=False),
        )
        _consoles[id(stream)] = cached
    return cached[1]


def blend(ratio: float, start=SILVER_RGB, end=GOLD_RGB) -> tuple[int, int, int]:
    ratio = min(max(ratio, 0.0), 1.0)
    red, green, blue = (round(a + (b - a) * ratio) for a, b in zip(start, end, strict=True))
    return red, green, blue


def ansi(rgb: tuple[int, int, int], *, bold: bool = False) -> str:
    red, green, blue = rgb
    return f"\x1b[{'1;' if bold else ''}38;2;{red};{green};{blue}m"


def hex_rgb(color: str) -> tuple[int, int, int]:
    value = color.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


RESET = "\x1b[0m"


def panel(title: str | Text, rows: list, *, err: bool = False) -> None:
    from rich import box
    from rich.panel import Panel

    console = get_console(err=err)
    if isinstance(title, str):
        title = Text(title, style="sd.title")
    if not console.is_terminal:
        console.print(title if ":" in title.plain else Text.assemble(title, (":", "sd.title")))
        for row in rows:
            console.print(row)
        return
    console.print(
        Panel(
            Text("\n").join(Text(row) if isinstance(row, str) else row for row in rows),
            title=title,
            title_align="left",
            border_style="sd.accent",
            box=box.ROUNDED,
            padding=PANEL_PADDING,
            expand=False,
        )
    )


def line(*parts: str | tuple[str, str], err: bool = False) -> None:
    get_console(err=err).print(Text.assemble(*parts))
