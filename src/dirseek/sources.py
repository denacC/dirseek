import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from dirseek.indexer.scanner import SourceError


def _is_within(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def add_source(conn: sqlite3.Connection, path: Path) -> int:
    root = Path(path)
    for row in conn.execute("SELECT root_path FROM sources"):
        existing = Path(row["root_path"])
        if root == existing:
            raise SourceError(f"Source is already registered: {root}")
        if _is_within(root, existing):
            raise SourceError(f"Source is already covered by a registered source: {existing}")
        if _is_within(existing, root):
            raise SourceError(f"Source covers an already registered source {existing}; remove it first.")
    with conn:
        cursor = conn.execute(
            "INSERT INTO sources (root_path, created_at) VALUES (?, ?)",
            (str(root), datetime.now(UTC).isoformat()),
        )
    return cursor.lastrowid


def remove_source(conn: sqlite3.Connection, path: Path) -> bool:
    root = Path(path).expanduser().resolve()
    with conn:
        cursor = conn.execute("DELETE FROM sources WHERE root_path = ?", (str(root),))
    return cursor.rowcount > 0
