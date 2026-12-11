from pathlib import Path
from typing import Annotated

import typer
from rich.style import Style
from rich.text import Text

from dirseek.cli import common, session
from dirseek.cli.app import app
from dirseek.theme import get_console, line, panel, size_text


def _linked_path(label: str, path: Path, folder: Path | None) -> Text:
    prefix = f"   {label}"
    text = Text.assemble((prefix, "sd.muted"), (str(path), "sd.mist"))
    if folder is not None:
        text.stylize(Style(link=folder.as_uri()), len(prefix))
    return text


def _location_rows(index: int, location) -> list[Text]:
    rows = [
        Text(),
        Text.assemble(
            (f"{index}. ", "sd.muted"), (location.app.name, "sd.title"), size_text(location.size)
        ),
    ]
    if location.program is not None and location.folder is not None:
        parent = location.program.parent
        rows.append(
            _linked_path("Program:  ", location.program, None if parent == location.folder else parent)
        )
    if location.folder is not None:
        rows.append(_linked_path("Folder:   ", location.folder, location.folder))
    else:
        rows.append(Text.assemble(("   Folder:   ", "sd.muted"), ("not found", "sd.warning")))
    return rows


@app.command(help="Find the path of an installed application.")
def locate(
    name: Annotated[
        list[str],
        typer.Argument(help="Application name."),
    ],
) -> None:
    from dirseek import apps

    query = common.joined(name)
    if not query:
        common.fail("The application name cannot be empty.")

    installed = installed_apps()
    with get_console().status("Calculating application sizes…"):
        found, total = apps.locate(query, installed)
    if not found:
        line((f'Application "{query}" not found.', "sd.muted"))
        close = apps.suggestions(installed, query)
        if close:
            line(("Did you mean: ", "sd.muted"), (", ".join(close), "sd.accent"), ("?", "sd.muted"))
        return

    rows = [row for index, location in enumerate(found, 1) for row in _location_rows(index, location)]
    if total > len(found):
        rows += [Text(), Text(f"Showing {len(found)} of {total}. Be more specific.", "sd.muted")]
    panel(f"Applications found: {total}", rows[1:])


def installed_apps() -> list:
    if not session.current.apps:
        from dirseek.apps import list_apps

        session.current.apps[:] = list_apps()
    return session.current.apps
