
from rich.text import Text

from dirseek.cli import common, session
from dirseek.cli.app import app
from dirseek.theme import panel


@app.command(help="Show folder and document counts.")
def status() -> None:
    settings = common.load_settings()

    with common.database(settings) as conn:
        sources = conn.execute(
            "SELECT COUNT(*) FROM sources"
        ).fetchone()[0]

        indexed, skipped, latest = conn.execute(
            "SELECT COUNT(CASE WHEN status = 'indexed' THEN 1 END),"
            " COUNT(CASE WHEN status = 'skipped' THEN 1 END),"
            " MAX(indexed_at) FROM documents"
        ).fetchone()

        embedded_documents = conn.execute(
            "SELECT COUNT(DISTINCT document_id) FROM chunks"
            " WHERE embedding IS NOT NULL"
        ).fetchone()[0]

        word_lists = conn.execute(
            "SELECT COUNT(*) FROM documents WHERE doc_kind = 'wordlist'"
        ).fetchone()[0]

        total_chunks = conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]

        folder_count = conn.execute("SELECT COUNT(*) FROM semantic_views").fetchone()[0]

    mounted = common.mounted_dir()

    latest_text = common.format_time(latest, seconds=True) if latest else "never"

    rows = [
        Text.assemble(("Database: ", "sd.label"), (str(settings.db_path), "sd.muted")),
        Text.assemble(("Sources: ", "sd.label"), (str(sources), "sd.value")),
        Text.assemble(
            ("Documents: indexed ", "sd.label"),
            (str(indexed), "sd.value"),
            (", skipped ", "sd.label"),
            (str(skipped), "sd.value"),
        ),
        Text.assemble(("Documents with embeddings: ", "sd.label"), (str(embedded_documents), "sd.value")),
        Text.assemble(("Word lists (no embeddings): ", "sd.label"), (str(word_lists), "sd.value")),
        Text.assemble(("Total chunks: ", "sd.label"), (str(total_chunks), "sd.value")),
        Text.assemble(
            ("Last index change: ", "sd.label"),
            (latest_text, "sd.muted" if latest_text == "never" else "sd.value"),
        ),
        Text.assemble(("Folders: ", "sd.label"), (str(folder_count), "sd.value")),
        Text.assemble(
            ("Disk: ", "sd.label"),
            (f"{mounted} (mounted)", "sd.value") if mounted else ("not mounted", "sd.muted"),
        ),
        live_indexing_row(),
    ]

    panel("Status", rows)


def live_indexing_row() -> Text:
    watcher = session.current.watcher
    if watcher is None:
        return Text.assemble(("Live indexing: ", "sd.label"), ("off", "sd.muted"))
    text = Text.assemble(
        ("Live indexing: ", "sd.label"),
        ("on", "sd.success"),
        (f" ({watcher.watched} folders watched", "sd.muted"),
    )
    if watcher.last_update:
        report = watcher.last_report
        text.append_text(
            Text.assemble(
                (", last change ", "sd.muted"),
                (common.format_time(watcher.last_update, seconds=True), "sd.value"),
                (f": +{report.added} ~{report.updated} −{report.removed}", "sd.muted"),
            )
        )
    text.append(")", "sd.muted")
    if watcher.error:
        text.append(f"\n   Last problem: {watcher.error}", "sd.warning")
    return text
