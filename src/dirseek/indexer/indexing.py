import re
import sqlite3
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from dirseek.db import INDEX_VERSION
from dirseek.indexer.chunk_store import replace_document_chunks
from dirseek.indexer.chunker import chunk_words
from dirseek.indexer.code import detect_code_languages
from dirseek.indexer.extractors import SkipReason, extract_text
from dirseek.indexer.quality import is_word_list
from dirseek.indexer.scanner import (
    ScannedFile,
    ScanProgress,
    is_indexable,
    scan_source,
)
from dirseek.settings import Settings

if TYPE_CHECKING:
    from dirseek.ai.embeddings import EmbeddingEngine

IndexProgress = Callable[[int, int, Path], None]

LIMIT_REASONS = frozenset({
    SkipReason.TOO_LARGE.value,
    SkipReason.TOO_MANY_PAGES.value,
})

_TITLE_SEPARATORS = re.compile(r"[\s_.-]+")

DOCUMENT_COLUMNS = """
    id,
    source_path,
    size_bytes,
    mtime_ns,
    status,
    skip_reason,
    doc_kind,
    code_languages,
    index_version
"""


@dataclass
class IndexReport:
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    removed: int = 0
    skipped: list[tuple[Path, str]] = field(default_factory=list)
    scan_errors: list[str] = field(default_factory=list)
    incomplete_sources: list[Path] = field(default_factory=list)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def embedding_title(path: Path) -> str:
    return _TITLE_SEPARATORS.sub(" ", path.stem).strip()


def _metadata_changed(
    existing: sqlite3.Row | None,
    scanned: ScannedFile,
) -> bool:
    if existing is None:
        return True

    return (
        existing["size_bytes"] != scanned.size_bytes
        or existing["mtime_ns"] != scanned.mtime_ns
    )


def _has_current_chunks(
    conn: sqlite3.Connection,
    document_id: int,
    model_name: str | None,
) -> bool:
    row = conn.execute(
        """
        SELECT
            COUNT(*) AS total,
            COUNT(CASE WHEN chunk_text IS NULL THEN 1 END) AS missing_text,
            COUNT(
                CASE WHEN embedding IS NULL OR model_name IS NOT ? THEN 1 END
            ) AS stale
        FROM chunks
        WHERE document_id = ?
        """,
        (model_name, document_id),
    ).fetchone()

    if row["total"] == 0:
        return False

    if model_name is None:
        return row["missing_text"] == 0

    return row["stale"] == 0


def _is_complete(
    conn: sqlite3.Connection,
    row: sqlite3.Row,
    model_name: str | None,
) -> bool:
    if row["status"] == "skipped":
        return True
    if row["index_version"] != INDEX_VERSION or row["code_languages"] is None:
        return False
    return row["doc_kind"] == "wordlist" or _has_current_chunks(conn, row["id"], model_name)


def _process(
    conn: sqlite3.Connection,
    settings: Settings,
    source_id: int,
    scanned: ScannedFile,
    existing: sqlite3.Row | None,
    report: IndexReport,
    engine: "EmbeddingEngine | None",
    model_name: str | None,
) -> None:
    result = extract_text(
        scanned.path,
        settings.max_file_size_mb,
        settings.max_pdf_pages,
    )

    status = "indexed" if result.ok else "skipped"
    reason = None if result.ok else result.skip_reason.value

    if reason is not None:
        report.skipped.append((scanned.path, reason))

    doc_kind = "wordlist" if result.ok and is_word_list(result.text) else "text"
    code_languages = (
        " ".join(detect_code_languages(result.text))
        if result.ok and doc_kind == "text"
        else ""
    )

    if (
        existing is not None
        and not _metadata_changed(existing, scanned)
        and existing["status"] == status
        and existing["skip_reason"] == reason
        and existing["doc_kind"] == doc_kind
        and existing["index_version"] == INDEX_VERSION
        and (
            existing["status"] == "skipped"
            or doc_kind == "wordlist"
            or _has_current_chunks(conn, existing["id"], model_name)
        )
    ):
        if existing["code_languages"] != code_languages:
            with conn:
                conn.execute(
                    "UPDATE documents SET code_languages = ? WHERE id = ?",
                    (code_languages, existing["id"]),
                )
        report.unchanged += 1
        return

    chunks = None
    vectors = None

    if result.ok and doc_kind == "text" and engine is None:
        chunks = chunk_words(result.text)

    elif result.ok and doc_kind == "text":
        try:
            chunks = engine.chunk_document(result.text)

            if not chunks:
                raise ValueError(
                    "Extraction succeeded, "
                    "but no chunks were created."
                )

            title = embedding_title(scanned.path)
            vectors = engine.encode_documents(
                [f"{title}\n\n{chunk.text}" for chunk in chunks]
            )

        except Exception as exc:
            report.scan_errors.append(
                f"AI processing failed: {scanned.path}: "
                f"{type(exc).__name__}: {exc}"
            )
            return

    with conn:
        if existing is None:
            cursor = conn.execute(
                """
                INSERT INTO documents (
                    source_id, source_path, filename, extension,
                    size_bytes, mtime_ns, status, skip_reason, indexed_at,
                    doc_kind, code_languages, index_version
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_id,
                    str(scanned.path),
                    scanned.path.name,
                    scanned.path.suffix.lower(),
                    scanned.size_bytes,
                    scanned.mtime_ns,
                    status,
                    reason,
                    _now(),
                    doc_kind,
                    code_languages,
                    INDEX_VERSION,
                ),
            )

            document_id = cursor.lastrowid

        else:
            document_id = existing["id"]

            conn.execute(
                """
                UPDATE documents
                SET size_bytes = ?,
                    mtime_ns = ?,
                    status = ?,
                    skip_reason = ?,
                    indexed_at = ?,
                    doc_kind = ?,
                    code_languages = ?,
                    index_version = ?
                WHERE id = ?
                """,
                (
                    scanned.size_bytes,
                    scanned.mtime_ns,
                    status,
                    reason,
                    _now(),
                    doc_kind,
                    code_languages,
                    INDEX_VERSION,
                    document_id,
                ),
            )

        if chunks:
            replace_document_chunks(
                conn,
                document_id,
                chunks,
                vectors,
                model_name,
                manage_transaction=False,
            )
        else:
            conn.execute(
                "DELETE FROM chunks WHERE document_id = ?",
                (document_id,),
            )

    if existing is None:
        report.added += 1
    else:
        report.updated += 1


def _source_exists(conn: sqlite3.Connection, source_id: int) -> bool:
    return conn.execute("SELECT 1 FROM sources WHERE id = ?", (source_id,)).fetchone() is not None


def _update_file(
    conn: sqlite3.Connection,
    settings: Settings,
    source_id: int,
    scanned: ScannedFile,
    row: sqlite3.Row | None,
    report: IndexReport,
    engine: "EmbeddingEngine | None",
    model_name: str | None,
) -> bool:
    try:
        _refresh_file(conn, settings, source_id, scanned, row, report, engine, model_name)
    except sqlite3.IntegrityError as error:
        if not _source_exists(conn, source_id):
            return False
        report.scan_errors.append(f"{scanned.path}: {error}")
    return True


def _refresh_file(
    conn: sqlite3.Connection,
    settings: Settings,
    source_id: int,
    scanned: ScannedFile,
    row: sqlite3.Row | None,
    report: IndexReport,
    engine: "EmbeddingEngine | None",
    model_name: str | None,
) -> None:
    if (
        row is not None
        and not _metadata_changed(row, scanned)
        and row["skip_reason"] not in LIMIT_REASONS
        and _is_complete(conn, row, model_name)
    ):
        report.unchanged += 1
    else:
        _process(conn, settings, source_id, scanned, row, report, engine, model_name)


def _index_source(
    conn: sqlite3.Connection,
    settings: Settings,
    source_id: int,
    root: Path,
    excluded: Collection[Path],
    report: IndexReport,
    engine: "EmbeddingEngine | None",
    model_name: str | None,
    on_scan_progress: ScanProgress | None,
    on_index_progress: IndexProgress | None,
) -> None:
    scan = scan_source(
        root,
        excluded,
        ignore_patterns=settings.ignore,
        on_progress=on_scan_progress,
    )

    report.scan_errors.extend(scan.errors)

    existing = {
        row["source_path"]: row
        for row in conn.execute(
            f"SELECT {DOCUMENT_COLUMNS} FROM documents WHERE source_id = ?",
            (source_id,),
        )
    }

    seen: set[str] = set()
    total = len(scan.files)

    for completed, scanned in enumerate(scan.files, start=1):
        key = str(scanned.path)
        seen.add(key)

        if not _update_file(
            conn,
            settings,
            source_id,
            scanned,
            existing.get(key),
            report,
            engine,
            model_name,
        ):
            return

        if on_index_progress is not None:
            on_index_progress(
                completed,
                total,
                scanned.path,
            )

    if not scan.complete:
        report.incomplete_sources.append(root)

    def unreachable(path: Path) -> bool:
        return any(
            path == failed or failed in path.parents
            for failed in scan.failed_paths
        )

    stale = [
        (row["id"],)
        for key, row in existing.items()
        if key not in seen and not unreachable(Path(key))
    ]

    with conn:
        conn.executemany(
            "DELETE FROM documents WHERE id = ?",
            stale,
        )

    report.removed += len(stale)


def index_all(
    conn: sqlite3.Connection,
    settings: Settings,
    excluded: Collection[Path] = (),
    *,
    engine: "EmbeddingEngine | None" = None,
    on_scan_progress: ScanProgress | None = None,
    on_index_progress: IndexProgress | None = None,
) -> IndexReport:
    model_name = None

    if engine is not None:
        model_name = engine.model_name

    skipped_dirs = skipped_directories(settings, excluded)
    report = IndexReport()

    sources = conn.execute(
        "SELECT id, root_path FROM sources ORDER BY id"
    ).fetchall()

    for source in sources:
        _index_source(
            conn,
            settings,
            source["id"],
            Path(source["root_path"]),
            skipped_dirs,
            report,
            engine,
            model_name,
            on_scan_progress,
            on_index_progress,
        )

    return report


def skipped_directories(settings: Settings, excluded: Collection[Path] = ()) -> list[Path]:
    return [
        path.resolve()
        for path in (
            settings.config_dir,
            settings.data_dir,
            settings.cache_dir,
            *excluded,
        )
    ]


def _escape_like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _remove_documents(conn: sqlite3.Connection, path: Path) -> int:
    with conn:
        cursor = conn.execute(
            "DELETE FROM documents WHERE source_path = ? OR source_path LIKE ? ESCAPE '\\'",
            (str(path), _escape_like(str(path)) + "/%"),
        )
    return cursor.rowcount


def index_paths(
    conn: sqlite3.Connection,
    settings: Settings,
    paths: Collection[Path],
    excluded: Collection[Path] = (),
    *,
    engine: "EmbeddingEngine | None" = None,
) -> IndexReport:
    model_name = engine.model_name if engine is not None else None
    skipped_dirs = skipped_directories(settings, excluded)
    sources = sorted(
        ((row["id"], Path(row["root_path"])) for row in conn.execute("SELECT id, root_path FROM sources")),
        key=lambda item: len(item[1].parts),
        reverse=True,
    )
    report = IndexReport()

    for path in sorted(set(paths)):
        source = next(
            ((source_id, root) for source_id, root in sources if path == root or root in path.parents),
            None,
        )
        if source is None:
            continue
        source_id, root = source
        rules = {"ignore_patterns": settings.ignore, "excluded": skipped_dirs}

        if path.is_dir() and not path.is_symlink():
            if path != root and not is_indexable(root, path, is_dir=True, **rules):
                report.removed += _remove_documents(conn, path)
                continue
            scan = scan_source(path, skipped_dirs, ignore_patterns=settings.ignore)
            report.scan_errors.extend(scan.errors)
            files = {
                str(scanned.path): scanned
                for scanned in scan.files
                if is_indexable(root, scanned.path, **rules)
            }
            for scanned in files.values():
                if not _index_one(conn, settings, source_id, scanned, report, engine, model_name):
                    break
            stale = [
                Path(row["source_path"])
                for row in conn.execute(
                    "SELECT source_path FROM documents WHERE source_path LIKE ? ESCAPE '\\'",
                    (_escape_like(str(path)) + "/%",),
                )
                if row["source_path"] not in files
            ]
            for item in stale:
                report.removed += _remove_documents(conn, item)
            continue

        try:
            info = path.stat(follow_symlinks=False)
        except OSError:
            info = None
        if info is None or not path.is_file() or not is_indexable(root, path, **rules):
            report.removed += _remove_documents(conn, path)
            continue

        scanned = ScannedFile(path=path, size_bytes=info.st_size, mtime_ns=info.st_mtime_ns)
        _index_one(conn, settings, source_id, scanned, report, engine, model_name)

    return report


def _index_one(
    conn: sqlite3.Connection,
    settings: Settings,
    source_id: int,
    scanned: ScannedFile,
    report: IndexReport,
    engine: "EmbeddingEngine | None",
    model_name: str | None,
) -> bool:
    row = conn.execute(
        f"SELECT {DOCUMENT_COLUMNS} FROM documents WHERE source_path = ?",
        (str(scanned.path),),
    ).fetchone()
    return _update_file(conn, settings, source_id, scanned, row, report, engine, model_name)
