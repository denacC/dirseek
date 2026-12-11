from contextlib import closing

"""Testovi SQLite FTS5 migracije i automatskog ažuriranja."""

import sqlite3

from dirseek.db import (
    CHUNKS_TABLE,
    CHUNKS_TABLE_V4,
    FTS_SCHEMA_V5,
    SCHEMA,
    SCHEMA_VERSION,
    connect,
    init_db,
    init_schema,
)


def test_new_database_has_fts5(tmp_path):
    path = tmp_path / "new.db"

    with init_db(path) as conn:
        version = conn.execute(
            "PRAGMA user_version"
        ).fetchone()[0]

        table = conn.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
              AND name = 'chunks_fts'
            """
        ).fetchone()

        assert version == SCHEMA_VERSION
        assert table is not None


def test_migration_preserves_embeddings(tmp_path):
    path = tmp_path / "legacy.db"
    original_embedding = b"\x01\x02\x03\x04"

    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE documents (
                id INTEGER PRIMARY KEY,
                source_id INTEGER NOT NULL,
                source_path TEXT NOT NULL UNIQUE,
                filename TEXT NOT NULL,
                extension TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                status TEXT NOT NULL,
                skip_reason TEXT,
                indexed_at TEXT NOT NULL
            );

            CREATE TABLE chunks (
                id INTEGER PRIMARY KEY,
                document_id INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                token_count INTEGER NOT NULL,
                model_name TEXT NOT NULL,
                chunk_text TEXT,
                embedding BLOB NOT NULL,
                UNIQUE (document_id, chunk_index)
            );

            PRAGMA user_version = 2;
        """)

        conn.execute(
            "INSERT INTO documents VALUES "
            "(1, 1, '/x/a.txt', 'a.txt', '.txt', 1, 1, 'indexed', NULL, 'now')"
        )

        conn.execute(
            """
            INSERT INTO chunks (
                id,
                document_id,
                chunk_index,
                token_count,
                model_name,
                chunk_text,
                embedding
            )
            VALUES (1, 1, 0, 10, ?, ?, ?)
            """,
            (
                "test-model",
                "Recept za čokoladnu tortu",
                original_embedding,
            ),
        )
        conn.commit()

    with connect(path) as conn:
        init_schema(conn)

        row = conn.execute(
            """
            SELECT chunk_text, embedding
            FROM chunks
            WHERE id = 1
            """
        ).fetchone()

        results = conn.execute(
            """
            SELECT rowid
            FROM chunks_fts
            WHERE chunks_fts MATCH 'tortu'
            """
        ).fetchall()

        assert row["chunk_text"] == "Recept za čokoladnu tortu"
        assert row["embedding"] == original_embedding
        assert [result["rowid"] for result in results] == [1]
        assert conn.execute(
            "PRAGMA user_version"
        ).fetchone()[0] == SCHEMA_VERSION


def test_fts5_tracks_insert_update_and_delete(tmp_path):
    path = tmp_path / "test.db"

    with connect(path) as conn:
        init_schema(conn)
        conn.execute("INSERT INTO sources VALUES (1, '/x', 'now')")
        conn.execute(
            "INSERT INTO documents (id, source_id, source_path, filename, extension,"
            " size_bytes, mtime_ns, status, indexed_at)"
            " VALUES (1, 1, '/x/a.txt', 'a.txt', '.txt', 1, 1, 'indexed', 'now')"
        )

        with conn:
            conn.execute(
                """
                INSERT INTO chunks (id, document_id, chunk_index, token_count, chunk_text)
                VALUES (1, 1, 0, 5, 'Računarske mreže i TCP protokol')
                """
            )

        found = conn.execute(
            """
            SELECT rowid
            FROM chunks_fts
            WHERE chunks_fts MATCH 'TCP'
            """
        ).fetchall()

        assert len(found) == 1

        with conn:
            conn.execute(
                """
                UPDATE chunks
                SET chunk_text = 'SQL baze podataka'
                WHERE id = 1
                """
            )

        old_results = conn.execute(
            """
            SELECT rowid
            FROM chunks_fts
            WHERE chunks_fts MATCH 'TCP'
            """
        ).fetchall()

        new_results = conn.execute(
            """
            SELECT rowid
            FROM chunks_fts
            WHERE chunks_fts MATCH 'SQL'
            """
        ).fetchall()

        assert old_results == []
        assert len(new_results) == 1

        with conn:
            conn.execute(
                "DELETE FROM chunks WHERE id = 1"
            )

        final_results = conn.execute(
            """
            SELECT rowid
            FROM chunks_fts
            WHERE chunks_fts MATCH 'SQL'
            """
        ).fetchall()

        assert final_results == []


def test_fts5_handles_null_text(tmp_path):
    path = tmp_path / "test_null.db"

    with connect(path) as conn:
        init_schema(conn)
        conn.execute("INSERT INTO sources VALUES (1, '/x', 'now')")
        conn.execute(
            "INSERT INTO documents (id, source_id, source_path, filename, extension,"
            " size_bytes, mtime_ns, status, indexed_at)"
            " VALUES (1, 1, '/x/a.txt', 'a.txt', '.txt', 1, 1, 'indexed', 'now')"
        )

        with conn:
            conn.execute(
                """
                INSERT INTO chunks (id, document_id, chunk_index, token_count, chunk_text)
                VALUES (1, 1, 0, 5, NULL)
                """
            )

            conn.execute(
                """
                UPDATE chunks
                SET chunk_text = 'Python programiranje'
                WHERE id = 1
                """
            )

        results = conn.execute(
            """
            SELECT rowid
            FROM chunks_fts
            WHERE chunks_fts MATCH 'Python'
            """
        ).fetchall()

        assert len(results) == 1

        with conn:
            conn.execute(
                """
                UPDATE chunks
                SET chunk_text = NULL
                WHERE id = 1
                """
            )

        results = conn.execute(
            """
            SELECT rowid
            FROM chunks_fts
            WHERE chunks_fts MATCH 'Python'
            """
        ).fetchall()

        assert results == []


def test_migration_is_idempotent(tmp_path):
    path = tmp_path / "repeat.db"

    with init_db(path) as conn:
        init_schema(conn)
        init_schema(conn)

        assert conn.execute(
            "PRAGMA user_version"
        ).fetchone()[0] == SCHEMA_VERSION


def _v5_database(path):
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(
            SCHEMA.replace(CHUNKS_TABLE, CHUNKS_TABLE_V4).replace(
                ",\n    index_version INTEGER NOT NULL DEFAULT 0", ""
            )
            + FTS_SCHEMA_V5
            + "PRAGMA user_version = 5;"
        )


def test_migration_to_v5_adds_code_languages(tmp_path):
    db_path = tmp_path / "db.sqlite"
    _v5_database(db_path)
    conn = connect(db_path)
    conn.executescript(
        "ALTER TABLE documents DROP COLUMN code_languages;\nPRAGMA user_version = 4;"
    )

    init_schema(conn)

    columns = {row["name"] for row in conn.execute("PRAGMA table_info(documents)")}
    assert "code_languages" in columns
    assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    conn.close()


def test_migration_to_v6_indexes_folded_text(tmp_path):
    db_path = tmp_path / "db.sqlite"
    _v5_database(db_path)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("INSERT INTO sources VALUES (1, '/x', 'now')")
        conn.execute(
            "INSERT INTO documents (id, source_id, source_path, filename, extension,"
            " size_bytes, mtime_ns, status, indexed_at, code_languages)"
            " VALUES (1, 1, '/x/a.txt', 'a.txt', '.txt', 1, 1, 'indexed', 'now', '')"
        )
        conn.execute(
            "INSERT INTO chunks (id, document_id, chunk_index, token_count, chunk_text)"
            " VALUES (1, 1, 0, 5, 'Novi električni uređaj i C# projekat')"
        )

    with closing(connect(db_path)) as conn:
        init_schema(conn)

        def matches(query):
            return conn.execute(
                "SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH ?", (query,)
            ).fetchone()[0]

        row = conn.execute("SELECT chunk_text, search_text FROM chunks").fetchone()
        document = conn.execute("SELECT index_version FROM documents").fetchone()
        assert row["chunk_text"] == "Novi električni uređaj i C# projekat"
        assert row["search_text"] == "novi elektricni uredaj i  csharp  projekat"
        assert document["index_version"] == 0
        assert matches('"uredaj"') == 1
        assert matches('"csharp"') == 1
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION

        with conn:
            conn.execute("DELETE FROM chunks")
        assert matches('"uredaj"') == 0


def test_migration_to_v7_keeps_dj_and_adds_variants(tmp_path):
    db_path = tmp_path / "db.sqlite"
    with init_db(db_path) as conn:
        conn.execute("INSERT INTO sources VALUES (1, '/x', 'now')")
        conn.execute(
            "INSERT INTO documents (id, source_id, source_path, filename, extension,"
            " size_bytes, mtime_ns, status, indexed_at)"
            " VALUES (1, 1, '/x/a.txt', 'a.txt', '.txt', 1, 1, 'indexed', 'now')"
        )
        conn.execute(
            "INSERT INTO chunks (id, document_id, chunk_index, token_count, chunk_text, search_text)"
            " VALUES (1, 1, 0, 3, 'Django uredjaj', 'dango uredaj')"
        )
        conn.execute("PRAGMA user_version = 6")
        conn.commit()

    with closing(connect(db_path)) as conn:
        init_schema(conn)

        def matches(query):
            return conn.execute(
                "SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH ?", (query,)
            ).fetchone()[0]

        assert conn.execute("SELECT search_text FROM chunks").fetchone()[0] == (
            "django uredjaj\ndango uredaj"
        )
        assert matches('"django"') == 1
        assert matches('"django" + "uredjaj"') == 1
        assert matches('"uredaj"') == 1
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
