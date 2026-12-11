import sqlite3
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer
from rich.text import Text

from dirseek.cli import common, search, session, sources
from dirseek.cli.app import folder_app
from dirseek.settings import Settings
from dirseek.theme import file_size, get_console, line, panel, size_text


@contextmanager
def _folder_errors() -> Iterator[None]:
    from dirseek import folders

    try:
        yield
    except folders.FolderError as error:
        common.fail(str(error))


def _target(name: list[str] | None, all_folders: bool) -> str:
    target = common.joined(name)
    if not target and not all_folders:
        common.fail("Give a folder name or --all.")
    return target


def _ask_name(conn: sqlite3.Connection, suggested: str) -> tuple[str, bool] | None:
    from dirseek import folders

    name = suggested
    while True:
        try:
            clean = folders.clean_name(name)
        except folders.FolderError as error:
            line((str(error), "sd.warning"))
        else:
            if folders.get_folder(conn, clean) is None:
                return clean, False
            if typer.confirm(f"Folder '{clean}' already exists. Replace it?", default=False):
                return clean, True
        name = typer.prompt(
            "Another folder name (Enter to cancel)", default="", show_default=False
        ).strip()
        if not name:
            return None


def _save_search(conn: sqlite3.Connection, record: session.SearchRecord, name: str) -> None:
    from dirseek import folders

    choice = _ask_name(conn, name)
    if choice is None:
        line(("Folder not saved.", "sd.muted"))
        return
    clean, replace = choice

    folder = folders.save_folder(
        conn,
        clean,
        record.query,
        record.limit,
        record.threshold,
        record.results,
        replace=replace,
    )
    record.saved = True
    count = len(folders.entries(conn, folder.id))
    line(
        ("Folder saved: ", "sd.success"),
        (folder.name, "sd.value"),
        (f" ({common.files_text(count)})", "sd.muted"),
    )
    get_console().print(common.folder_location(folder.name))


def _choose_search(labels: list[str]) -> int | None:
    if sys.stdin.isatty() and sys.stdout.isatty():
        from dirseek.shell import select_option

        return select_option("Choose a search for the folder", labels)

    panel(
        "Searches from this session",
        [Text.assemble((f"{index}. ", "sd.muted"), (label, "sd.title")) for index, label in enumerate(labels, 1)],
    )
    answer = typer.prompt(
        "Search number (Enter to cancel)", default="", show_default=False
    ).strip()
    if not answer:
        return None
    if not answer.isdigit() or not 1 <= int(answer) <= len(labels):
        common.fail(f"Invalid choice: {answer}")
    return int(answer) - 1


@folder_app.command("save", help="Save a search from this session as a folder.")
def folder_save(
    all_searches: Annotated[
        bool,
        typer.Option("--all", help="Save all searches from this session (query = folder name)."),
    ] = False,
) -> None:
    pending = session.current.unsaved_searches()
    if not pending:
        line(("There are no searches from this session that are not saved as a folder.", "sd.muted"))
        line(("Search with ", "sd.muted"), ("/search <query>", "sd.accent"), (".", "sd.muted"))
        return

    if all_searches:
        settings = common.load_settings()
        with common.database(settings) as conn:
            for record in pending:
                _save_search(conn, record, record.query)
        return

    labels = []
    for item in pending:
        details = common.files_text(len(item.results))
        if item.limit != 10:
            details += f", limit {item.limit}"
        if item.threshold is not None:
            details += f", threshold {item.threshold:g}"
        labels.append(f"{item.query}  ({details})")

    choice = _choose_search(labels)
    if choice is None:
        line(("Folder not saved.", "sd.muted"))
        return

    record = pending[choice]
    line(("Search: ", "sd.label"), (labels[choice], "sd.value"))
    if typer.confirm(f"Keep the current name '{record.query}'?", default=True):
        name = record.query
    else:
        name = typer.prompt("New folder name").strip()

    settings = common.load_settings()
    with common.database(settings) as conn:
        _save_search(conn, record, name)


@folder_app.command("list", help="List saved folders.")
def folder_list() -> None:
    from dirseek import folders

    settings = common.load_settings()

    with common.database(settings) as conn:
        items = folders.list_folders(conn)

    if not items:
        line(("No saved folders. Search with /search and save with /folder save.", "sd.muted"))
        return

    mounted = common.mounted_dir()
    rows = [
        Text.assemble(
            ("Disk: ", "sd.label"),
            (str(mounted), "sd.muted") if mounted else ("not mounted", "sd.muted"),
        )
    ]
    for folder in items:
        rows += [
            Text(),
            Text(folder.name, "sd.title"),
            Text.assemble(
                ("   Query: ", "sd.muted"),
                (folder.query, "sd.mist"),
                ("   Files: ", "sd.muted"),
                (str(folder.count), "sd.value"),
                ("   Updated: ", "sd.muted"),
                (common.format_time(folder.updated_at), "sd.muted"),
            ),
        ]
        if folder.pending:
            rows.append(
                Text(
                    f"   New or changed documents since the update: {folder.pending}"
                    " (/folder update)",
                    "sd.warning",
                )
            )

    panel("Folders", rows)


@folder_app.command("show", help="Show the files in a folder.")
def folder_show(
    name: Annotated[list[str], typer.Argument(help="Folder name.")],
) -> None:
    from dirseek import folders

    settings = common.load_settings()

    with common.database(settings) as conn:
        with _folder_errors():
            folder = folders.require_folder(conn, common.joined(name))
        items = folders.entries(conn, folder.id)
        excluded = len(folders.excluded_ids(conn, folder.id))

    rows = [
        Text.assemble(("Query: ", "sd.label"), (folder.query, "sd.value")),
        Text.assemble(
            ("Limit: ", "sd.label"),
            (str(folder.limit), "sd.value"),
            ("   Threshold: ", "sd.label"),
            ("default" if folder.threshold is None else f"{folder.threshold:g}", "sd.value"),
        ),
        Text.assemble(("Updated: ", "sd.label"), (common.format_time(folder.updated_at), "sd.muted")),
        common.folder_location(folder.name),
    ]
    if excluded:
        rows.append(Text.assemble(("Excluded files: ", "sd.label"), (str(excluded), "sd.value")))

    if not items:
        rows += [Text(), Text("The folder is empty.", "sd.muted")]

    for index, entry in enumerate(items, start=1):
        rows += [
            Text(),
            Text.assemble(
                (f"{index}. ", "sd.muted"),
                (entry.name, "sd.title"),
                size_text(file_size(entry.source_path)),
            ),
            Text.assemble(("   Score: ", "sd.muted"), (f"{entry.score:.4f}", "sd.value")),
            Text.assemble(("   Path: ", "sd.muted"), (entry.source_path, "sd.muted")),
        ]

    panel(folder.name, rows)


def _index_before_update(settings: Settings, conn: sqlite3.Connection) -> None:
    line(("Indexing new and changed files...", "sd.muted"))
    report = sources.run_index(settings, conn)
    if report is None:
        common.warn("no registered sources, indexing skipped.")
        return

    line(
        ("Indexing finished: ", "sd.success"),
        ("added ", "sd.label"),
        (str(report.added), "sd.value"),
        (", updated ", "sd.label"),
        (str(report.updated), "sd.value"),
        (", removed ", "sd.label"),
        (str(report.removed), "sd.value"),
    )
    problems = len(report.scan_errors) + len(report.incomplete_sources)
    if problems:
        common.warn(f"indexing is incomplete ({problems} errors), details: /index")


def _update_folder(settings: Settings, conn: sqlite3.Connection, folder) -> None:
    from dirseek import folders

    line(("Updating folder: ", "sd.label"), (folder.name, "sd.value"))
    results = search.run_search(
        settings,
        conn,
        folder.query,
        folders.search_limit(conn, folder),
        folder.threshold,
    )
    if results is None:
        return

    diff, fresh = folders.compare(conn, folder, results)
    if not diff.changed:
        folders.apply_update(conn, folder, fresh)
        line(("No changes.", "sd.muted"))
        return

    rows: list[Text] = []
    for result in diff.added:
        rows.append(
            Text.assemble(
                ("+ ", "sd.success"),
                (Path(result["source_path"]).name, "sd.title"),
                (f"  {result['score']:.4f}", "sd.value"),
                (f"  {result['source_path']}", "sd.muted"),
            )
        )
    for entry in diff.removed:
        rows.append(
            Text.assemble(
                ("− ", "sd.error"),
                (entry.name, "sd.title"),
                ("  no longer among the results", "sd.mist"),
                (f"  {entry.source_path}", "sd.muted"),
            )
        )

    panel(
        Text.assemble(
            ("Changes: ", "sd.title"),
            (folder.name, "sd.value"),
            (f"  (+{len(diff.added)} / −{len(diff.removed)})", "sd.muted"),
        ),
        rows,
    )

    if typer.confirm("Accept changes?", default=True):
        folders.apply_update(conn, folder, fresh)
        line(("Folder updated.", "sd.success"))
    else:
        line(("Changes were not applied.", "sd.muted"))


@folder_app.command("update", help="Index, rerun the folder search and show new files.")
def folder_update(
    name: Annotated[
        list[str] | None,
        typer.Argument(help="Folder name.", show_default=False),
    ] = None,
    all_folders: Annotated[
        bool,
        typer.Option("--all", help="Update all folders."),
    ] = False,
) -> None:
    from dirseek import folders

    target = _target(name, all_folders)

    settings = common.load_settings()

    with common.database(settings) as conn:
        if all_folders:
            items = folders.list_folders(conn)
            if not items:
                line(("No saved folders.", "sd.muted"))
                return
        else:
            with _folder_errors():
                items = [folders.require_folder(conn, target)]

        _index_before_update(settings, conn)

        for folder in items:
            _update_folder(settings, conn, folder)


@folder_app.command("remove", help="Delete a folder (original files remain untouched).")
def folder_remove(
    name: Annotated[
        list[str] | None,
        typer.Argument(help="Folder name.", show_default=False),
    ] = None,
    all_folders: Annotated[
        bool,
        typer.Option("--all", help="Delete all folders."),
    ] = False,
) -> None:
    from dirseek import folders

    target = _target(name, all_folders)

    settings = common.load_settings()

    with common.database(settings) as conn:
        if not all_folders:
            with _folder_errors():
                folders.remove_folder(conn, target)
            line(("Folder deleted: ", "sd.success"), (target, "sd.value"))
            line(("Original files remain untouched.", "sd.muted"))
            return

        names = folders.folder_names(conn)
        if not names:
            line(("No saved folders.", "sd.muted"))
            return
        if not typer.confirm("Delete all folders?", default=False):
            line(("Folders were not deleted.", "sd.muted"))
            return
        for folder_name in names:
            folders.remove_folder(conn, folder_name)

    line(("Folders deleted: ", "sd.success"), (str(len(names)), "sd.value"))
    line(("Original files remain untouched.", "sd.muted"))


@folder_app.command("rename", help="Rename a folder.")
def folder_rename(
    name: Annotated[list[str], typer.Argument(help="Current folder name.")],
) -> None:
    from dirseek import folders

    settings = common.load_settings()

    with common.database(settings) as conn:
        with _folder_errors():
            folder = folders.require_folder(conn, common.joined(name))

        new = typer.prompt("Enter a new name").strip()

        with _folder_errors():
            renamed = folders.rename_folder(conn, folder.name, new)

    if renamed == folder.name:
        line(("The new name is the same as the old one; nothing was changed.", "sd.muted"))
        return

    panel(
        Text("Folder renamed", "sd.success"),
        [
            Text.assemble(("Old name: ", "sd.label"), (folder.name, "sd.muted")),
            Text.assemble(("New name: ", "sd.label"), (renamed, "sd.value")),
        ],
    )


@folder_app.command("exclude", help="Remove a file from a folder and from future updates.")
def folder_exclude(
    name: Annotated[str, typer.Argument(help="Folder name.")],
    file: Annotated[list[str], typer.Argument(help="File name in the folder.")],
) -> None:
    from dirseek import folders

    settings = common.load_settings()

    with common.database(settings) as conn, _folder_errors():
        entry = folders.exclude(conn, name, common.joined(file))

    line(("File excluded from the folder: ", "sd.success"), (entry.name, "sd.value"))
    line(("It will not be added again on update. The original was not touched.", "sd.muted"))
