import sqlite3
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer
from rich.text import Text

from dirseek.cli import common, models, session
from dirseek.cli.app import app, source_app
from dirseek.db import init_db
from dirseek.indexer.indexing import index_all
from dirseek.indexer.scanner import SourceError, validate_source
from dirseek.progress import ProgressDisplay
from dirseek.settings import Settings, default_mount_dir, ensure_dirs
from dirseek.sources import add_source, remove_source
from dirseek.theme import line, panel


@app.command(help="Create the local database and required folders.")
def init() -> None:
    settings = common.load_settings()
    existed = settings.db_path.exists()

    ensure_dirs(settings)
    init_db(settings.db_path).close()

    if existed:
        message = Text(
            "dirseek is already initialized. Existing data remains untouched.", style="sd.label"
        )
    else:
        message = Text("dirseek is initialized.", style="sd.success")

    panel(
        "Initialization",
        [
            message,
            Text.assemble(("Database: ", "sd.value"), (str(settings.db_path), "sd.muted")),
            Text.assemble(("Configuration: ", "sd.value"), (str(settings.config_path), "sd.muted")),
        ],
    )


@source_app.command("add", help="Add a folder whose documents are searched.")
def source_add(
    path: Annotated[
        str,
        typer.Argument(help="Directory with documents, or 'all' for the home folder."),
    ],
) -> None:
    settings = common.load_settings()

    if path == "all":
        path = str(Path.home())

    with common.database(settings) as conn, indexing_paused():
        try:
            root = validate_source(
                path,
                common.protected_dirs(settings),
            )
            add_source(conn, root)
        except SourceError as error:
            common.fail(str(error))

    sync_watcher()
    typer.echo(f"Source added: {root}")
    typer.echo("Run /index to index it.")


@source_app.command("list", help="List added folders.")
def source_list() -> None:
    settings = common.load_settings()

    with common.database(settings) as conn:
        rows = conn.execute(
            "SELECT s.root_path,"
            " COUNT(CASE WHEN d.status = 'indexed' THEN 1 END) AS indexed,"
            " COUNT(CASE WHEN d.status = 'skipped' THEN 1 END) AS skipped"
            " FROM sources s LEFT JOIN documents d ON d.source_id = s.id"
            " GROUP BY s.id ORDER BY s.id"
        ).fetchall()

    if not rows:
        line(("No registered sources.", "sd.muted"))
        return

    panel(
        "Registered sources",
        [
            Text.assemble(
                (row["root_path"], "sd.label"),
                (" (", "sd.muted"),
                (str(row["indexed"]), "sd.value"),
                (" indexed, ", "sd.muted"),
                (str(row["skipped"]), "sd.value"),
                (" skipped)", "sd.muted"),
            )
            for row in rows
        ],
    )


@source_app.command("remove", help="Remove a folder from search.")
def source_remove(
    path: Annotated[
        str,
        typer.Argument(help="Registered source."),
    ],
) -> None:
    settings = common.load_settings()

    with common.database(settings) as conn, indexing_paused():
        removed = remove_source(conn, Path(path))

    if not removed:
        common.fail(f"Source is not registered: {path}")

    sync_watcher()

    typer.echo(
        "Source removed from the database. "
        "Original files remain untouched."
    )


def sync_watcher() -> None:
    watcher = session.current.watcher
    if watcher is not None:
        import threading

        threading.Thread(target=watcher.sync_sources, daemon=True).start()


@contextmanager
def indexing_paused() -> Iterator[None]:
    lock = session.current.index_lock
    if not lock.acquire(blocking=False):
        line(("Waiting for live indexing to finish...", "sd.muted"))
        lock.acquire()
    try:
        yield
    finally:
        lock.release()


def run_index(settings: Settings, conn: sqlite3.Connection):
    count = conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
    if count == 0:
        return None

    engine = session.current.engine
    if engine is None:
        line(("Loading AI models...", "sd.muted"))
        engine = models.load_embedding_engine(settings)
        line(("AI model loaded successfully.", "sd.success"))

    progress = ProgressDisplay()

    with indexing_paused():
        try:
            return index_all(
                conn,
                settings,
                excluded=[default_mount_dir()],
                engine=engine,
                on_scan_progress=progress.scan,
                on_index_progress=progress.index,
            )
        finally:
            progress.finish()


@app.command(help="Index documents for search.")
def index() -> None:
    settings = common.load_settings()

    with common.database(settings) as conn:
        report = run_index(settings, conn)

    if report is None:
        common.fail(
            "No registered sources. "
            "Run /source add <folder> to add a source."
        )

    line(("Indexing finished.", "sd.success"))
    panel(
        "Indexing result",
        [
            Text.assemble((f"{label}: ", "sd.label"), (str(value), "sd.value"))
            for label, value in (
                ("Added", report.added),
                ("Updated", report.updated),
                ("Unchanged", report.unchanged),
                ("Removed", report.removed),
            )
        ],
    )

    if report.skipped:
        skipped_rows = [
            Text.assemble(
                (str(path), "sd.muted"),
                (" — ", "sd.muted"),
                (common.REASON_TEXT.get(reason, reason), "sd.mist"),
            )
            for path, reason in report.skipped[:common.MAX_LISTED]
        ]

        extra = len(report.skipped) - common.MAX_LISTED

        if extra > 0:
            skipped_rows.append(
                Text.assemble(("... and ", "sd.muted"), (str(extra), "sd.value"))
            )

        panel(
            Text.assemble(
                ("Documents skipped: ", "sd.title"), (str(len(report.skipped)), "sd.value")
            ),
            skipped_rows,
        )

    for message in report.scan_errors[:common.MAX_LISTED]:
        common.warn(f"processing error: {message}")

    for root in report.incomplete_sources:
        common.warn(
            f"source was not fully scanned: {root} "
            "(old records were not deleted)"
        )

    if report.scan_errors or report.incomplete_sources:
        raise typer.Exit(code=1)


@app.command(help="Count documents without indexing.")
def scan() -> None:
    from dirseek.indexer.extractors import SUPPORTED_EXTENSIONS
    from dirseek.indexer.scanner import scan_source

    settings = common.load_settings()

    with common.database(settings) as conn:
        sources = conn.execute(
            "SELECT root_path FROM sources ORDER BY root_path"
        ).fetchall()

    if not sources:
        common.fail(
            "No registered sources. "
            "Run /source add <folder> to add a source."
        )

    excluded = common.protected_dirs(settings)
    counts: Counter[str] = Counter()
    total = 0
    errors: list[str] = []

    progress = ProgressDisplay()

    try:
        for source in sources:
            root = Path(source["root_path"])

            line(("Scanning source: ", "sd.label"), (str(root), "sd.muted"))

            result = scan_source(
                root,
                excluded=excluded,
                on_progress=progress.scan,
            )

            progress.finish()

            for item in result.files:
                counts[item.path.suffix.lower()] += 1

            total += len(result.files)
            errors.extend(result.errors)

    finally:
        progress.finish()

    panel(
        "Supported documents found",
        [
            *(
                Text.assemble((f"{extension}: ", "sd.label"), (str(counts[extension]), "sd.value"))
                for extension in sorted(SUPPORTED_EXTENSIONS)
            ),
            Text(),
            Text.assemble(
                ("Total: ", "sd.label"), (str(total), "sd.value"), (" documents", "sd.label")
            ),
        ],
    )

    if errors:
        error_rows = [Text(message, style="sd.warning") for message in errors[:common.MAX_LISTED]]

        remaining = len(errors) - common.MAX_LISTED

        if remaining > 0:
            error_rows.append(
                Text.assemble(
                    ("... and ", "sd.muted"), (str(remaining), "sd.value"), (" errors", "sd.muted")
                )
            )

        panel(
            Text.assemble(("Errors during scan: ", "sd.title"), (str(len(errors)), "sd.value")),
            error_rows,
            err=True,
        )

        common.warn(
            "The scan is incomplete. "
            "The number of documents found may be lower "
            "than the real number."
        )
        raise typer.Exit(code=1)

    line(("Scan finished.", "sd.success"))
