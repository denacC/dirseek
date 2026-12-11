import os
import sqlite3
from pathlib import Path

from dirseek.ai.text import search_text

SCHEMA_VERSION = 8
INDEX_VERSION = 1

SCHEMA = """
CREATE TABLE sources (
    id INTEGER PRIMARY KEY,
    root_path TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);

CREATE TABLE documents (
    id INTEGER PRIMARY KEY,
    source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    source_path TEXT NOT NULL UNIQUE,
    filename TEXT NOT NULL,
    extension TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('indexed', 'skipped')),
    skip_reason TEXT,
    indexed_at TEXT NOT NULL,
    doc_kind TEXT NOT NULL DEFAULT 'text',
    code_languages TEXT,
    index_version INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX idx_documents_source ON documents(source_id);

CHUNKS_TABLE

VIEW_TABLES
"""

CHUNKS_TABLE_V4 = """
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    token_count INTEGER NOT NULL,
    model_name TEXT,
    chunk_text TEXT,
    embedding BLOB,
    UNIQUE (document_id, chunk_index)
);
"""

CHUNKS_TABLE = """
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    token_count INTEGER NOT NULL,
    model_name TEXT,
    chunk_text TEXT,
    embedding BLOB,
    search_text TEXT,
    UNIQUE (document_id, chunk_index)
);
"""

VIEW_TABLES = """
CREATE TABLE semantic_views (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    query TEXT NOT NULL,
    result_limit INTEGER NOT NULL,
    threshold REAL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE view_results (
    id INTEGER PRIMARY KEY,
    view_id INTEGER NOT NULL REFERENCES semantic_views(id) ON DELETE CASCADE,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    exposed_name TEXT NOT NULL,
    position INTEGER NOT NULL,
    score REAL NOT NULL,
    UNIQUE (view_id, document_id),
    UNIQUE (view_id, exposed_name)
);

CREATE TABLE view_exclusions (
    view_id INTEGER NOT NULL REFERENCES semantic_views(id) ON DELETE CASCADE,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    PRIMARY KEY (view_id, document_id)
);
"""

SCHEMA = SCHEMA.replace("CHUNKS_TABLE", CHUNKS_TABLE).replace("VIEW_TABLES", VIEW_TABLES)

FTS_TABLE_V5 = """
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    chunk_text,
    content='chunks',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);
"""

FTS_TRIGGERS_V5 = """

CREATE TRIGGER chunks_fts_ai
AFTER INSERT ON chunks
WHEN NEW.chunk_text IS NOT NULL
BEGIN
    INSERT INTO chunks_fts(rowid, chunk_text)
    VALUES (NEW.id, NEW.chunk_text);
END;

CREATE TRIGGER chunks_fts_ad
AFTER DELETE ON chunks
WHEN OLD.chunk_text IS NOT NULL
BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, chunk_text)
    VALUES ('delete', OLD.id, OLD.chunk_text);
END;

CREATE TRIGGER chunks_fts_au
AFTER UPDATE OF chunk_text ON chunks
BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, chunk_text)
    SELECT 'delete', OLD.id, OLD.chunk_text
    WHERE OLD.chunk_text IS NOT NULL;

    INSERT INTO chunks_fts(rowid, chunk_text)
    SELECT NEW.id, NEW.chunk_text
    WHERE NEW.chunk_text IS NOT NULL;
END;
"""

FTS_SCHEMA_V5 = FTS_TABLE_V5 + FTS_TRIGGERS_V5

FTS_TABLE = """
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    search_text,
    content='chunks',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);
"""

FTS_TRIGGERS = """

CREATE TRIGGER chunks_fts_ai
AFTER INSERT ON chunks
WHEN COALESCE(NEW.search_text, NEW.chunk_text) IS NOT NULL
BEGIN
    INSERT INTO chunks_fts(rowid, search_text)
    VALUES (NEW.id, COALESCE(NEW.search_text, NEW.chunk_text));
END;

CREATE TRIGGER chunks_fts_ad
AFTER DELETE ON chunks
WHEN COALESCE(OLD.search_text, OLD.chunk_text) IS NOT NULL
BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, search_text)
    VALUES ('delete', OLD.id, COALESCE(OLD.search_text, OLD.chunk_text));
END;

CREATE TRIGGER chunks_fts_au
AFTER UPDATE OF chunk_text, search_text ON chunks
BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, search_text)
    SELECT 'delete', OLD.id, COALESCE(OLD.search_text, OLD.chunk_text)
    WHERE COALESCE(OLD.search_text, OLD.chunk_text) IS NOT NULL;

    INSERT INTO chunks_fts(rowid, search_text)
    SELECT NEW.id, COALESCE(NEW.search_text, NEW.chunk_text)
    WHERE COALESCE(NEW.search_text, NEW.chunk_text) IS NOT NULL;
END;
"""

FTS_SCHEMA = FTS_TABLE + FTS_TRIGGERS

MIGRATE_TO_V4 = (
    """
ALTER TABLE documents ADD COLUMN doc_kind TEXT NOT NULL DEFAULT 'text';
DROP TRIGGER chunks_fts_ai;
DROP TRIGGER chunks_fts_ad;
DROP TRIGGER chunks_fts_au;
ALTER TABLE chunks RENAME TO chunks_v3;
"""
    + CHUNKS_TABLE_V4
    + """
INSERT INTO chunks (
    id, document_id, chunk_index, token_count, model_name, chunk_text, embedding
)
SELECT id, document_id, chunk_index, token_count, model_name, chunk_text, embedding
FROM chunks_v3;
DROP TABLE chunks_v3;
"""
    + FTS_TRIGGERS_V5
)

MIGRATE_TO_V5 = """
ALTER TABLE documents ADD COLUMN code_languages TEXT;
"""

MIGRATE_TO_V6 = (
    """
DROP TRIGGER IF EXISTS chunks_fts_ai;
DROP TRIGGER IF EXISTS chunks_fts_ad;
DROP TRIGGER IF EXISTS chunks_fts_au;
DROP TABLE IF EXISTS chunks_fts;
ALTER TABLE chunks ADD COLUMN search_text TEXT;
ALTER TABLE documents ADD COLUMN index_version INTEGER NOT NULL DEFAULT 0;
UPDATE chunks SET search_text = dirseek_search_text(chunk_text)
WHERE chunk_text IS NOT NULL;
"""
    + FTS_SCHEMA
    + """
INSERT INTO chunks_fts(rowid, search_text)
SELECT id, COALESCE(search_text, chunk_text)
FROM chunks
WHERE COALESCE(search_text, chunk_text) IS NOT NULL;
"""
)

MIGRATE_TO_V7 = """
UPDATE chunks SET search_text = dirseek_search_text(chunk_text)
WHERE chunk_text IS NOT NULL;
"""

MIGRATE_TO_V8 = (
    """
DROP TABLE IF EXISTS view_exclusions;
DROP TABLE IF EXISTS view_results;
DROP TABLE IF EXISTS semantic_views;
"""
    + VIEW_TABLES
)


def connect(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    if conn.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
        conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    version = conn.execute(
        "PRAGMA user_version"
    ).fetchone()[0]

    if version > SCHEMA_VERSION:
        raise RuntimeError(
            f"The database has a newer version ({version}) "
            f"than supported ({SCHEMA_VERSION})."
        )

    if version == SCHEMA_VERSION:
        return

    if version == 0:
        conn.executescript(
            "BEGIN IMMEDIATE;\n"
            + SCHEMA
            + FTS_SCHEMA
            + f"PRAGMA user_version = {SCHEMA_VERSION};\n"
            + "COMMIT;"
        )
        return

    migration = "BEGIN IMMEDIATE;\n"

    if version == 1:
        migration += (
            "ALTER TABLE chunks "
            "ADD COLUMN chunk_text TEXT;\n"
        )

    if version < 3:
        migration += FTS_SCHEMA_V5
        migration += """
INSERT INTO chunks_fts(chunks_fts)
VALUES ('rebuild');
"""

    if version < 4:
        migration += MIGRATE_TO_V4

    if version < 5:
        migration += MIGRATE_TO_V5

    if version < 6:
        migration += MIGRATE_TO_V6
    elif version < 7:
        migration += MIGRATE_TO_V7

    if version < 8:
        migration += MIGRATE_TO_V8

    migration += (
        f"PRAGMA user_version = {SCHEMA_VERSION};\n"
        "COMMIT;"
    )

    conn.create_function("dirseek_search_text", 1, search_text, deterministic=True)

    try:
        conn.executescript(migration)
    except Exception:
        if conn.in_transaction:
            conn.rollback()
        raise


def init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(
        parents=True,
        exist_ok=True,
        mode=0o700,
    )

    conn = connect(db_path)

    try:
        init_schema(conn)
        os.chmod(db_path, 0o600)
    except Exception:
        conn.close()
        raise

    return conn
