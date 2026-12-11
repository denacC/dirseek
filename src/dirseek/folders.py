import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import PurePath

MAX_NAME_BYTES = 255


class FolderError(Exception):
    pass


@dataclass(frozen=True)
class Folder:
    id: int
    name: str
    query: str
    limit: int
    threshold: float | None
    updated_at: str
    count: int = 0
    pending: int = 0


@dataclass(frozen=True)
class Entry:
    document_id: int
    name: str
    source_path: str
    score: float
    position: int


@dataclass
class Diff:
    added: list[dict] = field(default_factory=list)
    removed: list[Entry] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.added or self.removed)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def clean_name(name: str) -> str:
    cleaned = " ".join(name.replace("/", "-").replace("\x00", "").split())
    if cleaned in ("", ".", ".."):
        raise FolderError("The folder name is not valid.")
    while len(cleaned.encode()) > MAX_NAME_BYTES:
        cleaned = cleaned[:-1].rstrip()
    return cleaned


def _folder(row: sqlite3.Row) -> Folder:
    keys = row.keys()
    return Folder(
        id=row["id"],
        name=row["name"],
        query=row["query"],
        limit=row["result_limit"],
        threshold=row["threshold"],
        updated_at=row["updated_at"],
        count=row["count"] if "count" in keys else 0,
        pending=row["pending"] if "pending" in keys else 0,
    )


def get_folder(conn: sqlite3.Connection, name: str) -> Folder | None:
    row = conn.execute("SELECT * FROM semantic_views WHERE name = ?", (name,)).fetchone()
    return _folder(row) if row else None


def require_folder(conn: sqlite3.Connection, name: str) -> Folder:
    folder = get_folder(conn, name)
    if folder is None:
        raise FolderError(f"Folder does not exist: {name}")
    return folder


def list_folders(conn: sqlite3.Connection) -> list[Folder]:
    rows = conn.execute(
        """
        SELECT v.*,
            (SELECT COUNT(*) FROM view_results r WHERE r.view_id = v.id) AS count,
            (SELECT COUNT(*) FROM documents d
                WHERE d.status = 'indexed'
                AND d.indexed_at > v.updated_at
                AND d.id NOT IN (SELECT document_id FROM view_results WHERE view_id = v.id)
                AND d.id NOT IN (SELECT document_id FROM view_exclusions WHERE view_id = v.id)
            ) AS pending
        FROM semantic_views v
        ORDER BY v.name COLLATE NOCASE
        """
    ).fetchall()
    return [_folder(row) for row in rows]


def folder_names(conn: sqlite3.Connection) -> list[str]:
    return [
        row["name"]
        for row in conn.execute("SELECT name FROM semantic_views ORDER BY name COLLATE NOCASE")
    ]


def entries(conn: sqlite3.Connection, folder_id: int) -> list[Entry]:
    rows = conn.execute(
        """
        SELECT r.document_id, r.exposed_name, d.source_path, r.score, r.position
        FROM view_results r JOIN documents d ON d.id = r.document_id
        WHERE r.view_id = ?
        ORDER BY r.position
        """,
        (folder_id,),
    ).fetchall()
    return [
        Entry(
            document_id=row["document_id"],
            name=row["exposed_name"],
            source_path=row["source_path"],
            score=row["score"],
            position=row["position"],
        )
        for row in rows
    ]


def excluded_ids(conn: sqlite3.Connection, folder_id: int) -> set[int]:
    return {
        row[0]
        for row in conn.execute(
            "SELECT document_id FROM view_exclusions WHERE view_id = ?", (folder_id,)
        )
    }


def _resolve(conn: sqlite3.Connection, results: list[dict], excluded: set[int]) -> list[dict]:
    resolved = []
    seen: set[int] = set()
    for result in results:
        row = conn.execute(
            "SELECT id FROM documents WHERE source_path = ?", (result["source_path"],)
        ).fetchone()
        if row is None or row["id"] in excluded or row["id"] in seen:
            continue
        seen.add(row["id"])
        resolved.append({**result, "document_id": row["id"]})
    return resolved


def _unique(name: str, taken: set[str]) -> str:
    if name not in taken:
        return name
    path = PurePath(name)
    stem, suffix = (path.stem, path.suffix) if path.stem else (name, "")
    number = 2
    while f"{stem} ({number}){suffix}" in taken:
        number += 1
    return f"{stem} ({number}){suffix}"


def _assign_names(results: list[dict], existing: dict[int, str]) -> list[str]:
    taken = {existing[r["document_id"]] for r in results if r["document_id"] in existing}
    names = []
    for result in results:
        name = existing.get(result["document_id"])
        if name is None:
            name = _unique(PurePath(result["source_path"]).name or result["filename"], taken)
            taken.add(name)
        names.append(name)
    return names


def _write_entries(
    conn: sqlite3.Connection, folder_id: int, results: list[dict], existing: dict[int, str]
) -> None:
    names = _assign_names(results, existing)
    conn.execute("DELETE FROM view_results WHERE view_id = ?", (folder_id,))
    conn.executemany(
        "INSERT INTO view_results (view_id, document_id, exposed_name, position, score)"
        " VALUES (?, ?, ?, ?, ?)",
        [
            (folder_id, result["document_id"], name, position, float(result["score"]))
            for position, (result, name) in enumerate(zip(results, names, strict=True))
        ],
    )


def save_folder(
    conn: sqlite3.Connection,
    name: str,
    query: str,
    limit: int,
    threshold: float | None,
    results: list[dict],
    *,
    replace: bool = False,
) -> Folder:
    name = clean_name(name)
    with conn:
        existing = get_folder(conn, name)
        if existing is not None:
            if not replace:
                raise FolderError(f"Folder already exists: {name}")
            conn.execute("DELETE FROM semantic_views WHERE id = ?", (existing.id,))
        now = _now()
        folder_id = conn.execute(
            "INSERT INTO semantic_views (name, query, result_limit, threshold, created_at,"
            " updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (name, query, limit, threshold, now, now),
        ).lastrowid
        _write_entries(conn, folder_id, _resolve(conn, results, set()), {})
    return require_folder(conn, name)


def search_limit(conn: sqlite3.Connection, folder: Folder) -> int:
    return folder.limit + len(excluded_ids(conn, folder.id))


def compare(conn: sqlite3.Connection, folder: Folder, results: list[dict]) -> tuple[Diff, list[dict]]:
    fresh = _resolve(conn, results, excluded_ids(conn, folder.id))[: folder.limit]
    current = {entry.document_id: entry for entry in entries(conn, folder.id)}
    fresh_ids = {result["document_id"] for result in fresh}
    diff = Diff(
        added=[result for result in fresh if result["document_id"] not in current],
        removed=[entry for doc_id, entry in current.items() if doc_id not in fresh_ids],
    )
    return diff, fresh


def apply_update(conn: sqlite3.Connection, folder: Folder, fresh: list[dict]) -> None:
    existing = {entry.document_id: entry.name for entry in entries(conn, folder.id)}
    with conn:
        _write_entries(conn, folder.id, fresh, existing)
        conn.execute(
            "UPDATE semantic_views SET updated_at = ? WHERE id = ?", (_now(), folder.id)
        )


def remove_folder(conn: sqlite3.Connection, name: str) -> None:
    folder = require_folder(conn, name)
    with conn:
        conn.execute("DELETE FROM semantic_views WHERE id = ?", (folder.id,))


def rename_folder(conn: sqlite3.Connection, old: str, new: str) -> str:
    folder = require_folder(conn, old)
    new = clean_name(new)
    if new == folder.name:
        return new
    if get_folder(conn, new) is not None:
        raise FolderError(f"Folder already exists: {new}")
    with conn:
        conn.execute("UPDATE semantic_views SET name = ? WHERE id = ?", (new, folder.id))
    return new


def exclude(conn: sqlite3.Connection, name: str, filename: str) -> Entry:
    folder = require_folder(conn, name)
    match = next(
        (entry for entry in entries(conn, folder.id) if entry.name == filename),
        None,
    )
    if match is None:
        raise FolderError(f"File is not in folder {folder.name}: {filename}")
    with conn:
        conn.execute(
            "INSERT OR IGNORE INTO view_exclusions (view_id, document_id) VALUES (?, ?)",
            (folder.id, match.document_id),
        )
        conn.execute(
            "DELETE FROM view_results WHERE view_id = ? AND document_id = ?",
            (folder.id, match.document_id),
        )
    return match
