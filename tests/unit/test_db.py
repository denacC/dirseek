import sqlite3
import stat

import pytest

from dirseek.db import connect, init_db, init_schema

NOW = "2026-01-01T00:00:00+00:00"


@pytest.fixture
def conn(tmp_path):
    connection = init_db(tmp_path / "data" / "dirseek.db")
    yield connection
    connection.close()


def _add_source(conn, root="/tmp/izvor"):
    cursor = conn.execute("INSERT INTO sources (root_path, created_at) VALUES (?, ?)", (root, NOW))
    return cursor.lastrowid


def _add_document(conn, source_id, path="/tmp/izvor/a.txt"):
    cursor = conn.execute(
        "INSERT INTO documents (source_id, source_path, filename, extension, size_bytes,"
        " mtime_ns, status, indexed_at) VALUES (?, ?, 'a.txt', '.txt', 1, 1, 'indexed', ?)",
        (source_id, path, NOW),
    )
    return cursor.lastrowid


def _add_chunk(conn, document_id, index=0):
    conn.execute(
        "INSERT INTO chunks (document_id, chunk_index, token_count, model_name, embedding)"
        " VALUES (?, ?, 10, 'test-model', ?)",
        (document_id, index, b"\x00" * 8),
    )


def _add_view(conn, name="Računarske mreže"):
    cursor = conn.execute(
        "INSERT INTO semantic_views (name, query, result_limit, threshold, created_at, updated_at)"
        " VALUES (?, ?, 10, NULL, ?, ?)",
        (name, name, NOW, NOW),
    )
    return cursor.lastrowid


def _count(conn, table):
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_schema_creates_all_tables(conn):
    names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"sources", "documents", "chunks", "semantic_views", "view_results", "view_exclusions"} <= names


def test_init_schema_is_idempotent(conn):
    source_id = _add_source(conn)
    conn.commit()
    init_schema(conn)
    assert _count(conn, "sources") == 1
    assert source_id == 1


def test_database_file_is_private(tmp_path):
    path = tmp_path / "data" / "dirseek.db"
    init_db(path).close()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


def test_foreign_keys_are_enforced(conn):
    with pytest.raises(sqlite3.IntegrityError):
        _add_document(conn, source_id=999)


def test_foreign_keys_enabled_on_every_connection(tmp_path):
    path = tmp_path / "dirseek.db"
    init_db(path).close()
    second = connect(path)
    assert second.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    second.close()


def test_removing_source_removes_documents_and_chunks(conn):
    source_id = _add_source(conn)
    document_id = _add_document(conn, source_id)
    _add_chunk(conn, document_id)
    conn.execute("DELETE FROM sources WHERE id = ?", (source_id,))
    assert _count(conn, "documents") == 0
    assert _count(conn, "chunks") == 0


def test_removing_view_keeps_document(conn):
    source_id = _add_source(conn)
    document_id = _add_document(conn, source_id)
    view_id = _add_view(conn)
    conn.execute(
        "INSERT INTO view_results (view_id, document_id, exposed_name, position, score)"
        " VALUES (?, ?, 'a.txt', 0, 0.5)",
        (view_id, document_id),
    )
    conn.execute("DELETE FROM semantic_views WHERE id = ?", (view_id,))
    assert _count(conn, "view_results") == 0
    assert _count(conn, "documents") == 1


def test_chunk_index_is_unique_per_document(conn):
    source_id = _add_source(conn)
    document_id = _add_document(conn, source_id)
    _add_chunk(conn, document_id, index=0)
    with pytest.raises(sqlite3.IntegrityError):
        _add_chunk(conn, document_id, index=0)


def test_exposed_name_is_unique_within_view(conn):
    source_id = _add_source(conn)
    first = _add_document(conn, source_id, "/tmp/izvor/a.txt")
    second = _add_document(conn, source_id, "/tmp/izvor/b.txt")
    view_id = _add_view(conn)
    sql = (
        "INSERT INTO view_results (view_id, document_id, exposed_name, position, score)"
        " VALUES (?, ?, 'isto.txt', 0, 0.5)"
    )
    conn.execute(sql, (view_id, first))
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(sql, (view_id, second))


def test_document_status_is_validated(conn):
    source_id = _add_source(conn)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO documents (source_id, source_path, filename, extension,"
            " size_bytes, mtime_ns, status, indexed_at)"
            " VALUES (?, '/x', 'x', '.txt', 1, 1, 'nesto', ?)",
            (source_id, NOW),
        )
