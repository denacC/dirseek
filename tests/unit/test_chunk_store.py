import sqlite3

import numpy as np
import pytest
from embedding_rows import load_document_embeddings

from dirseek.db import init_db
from dirseek.indexer.chunk_store import replace_document_chunks
from dirseek.indexer.chunker import TextChunk


@pytest.fixture
def database(tmp_path):
    conn = init_db(tmp_path / "test.db")

    with conn:
        cursor = conn.execute(
            """
            INSERT INTO sources (root_path, created_at)
            VALUES (?, ?)
            """,
            (str(tmp_path), "2026-01-01T00:00:00Z"),
        )
        source_id = cursor.lastrowid

        cursor = conn.execute(
            """
            INSERT INTO documents (
                source_id, source_path, filename, extension,
                size_bytes, mtime_ns, status, skip_reason, indexed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                source_id,
                str(tmp_path / "test.txt"),
                "test.txt",
                ".txt",
                100,
                1,
                "indexed",
                None,
                "2026-01-01T00:00:00Z",
            ),
        )
        document_id = cursor.lastrowid

    yield conn, document_id
    conn.close()


def make_chunks(count):
    return [
        TextChunk(index=i, text=f"Tekst {i}", token_count=10)
        for i in range(count)
    ]


def make_vectors(count):
    vectors = np.zeros((count, 384), dtype=np.float32)
    vectors[:, 0] = 1.0
    return vectors


def test_save_and_load_embeddings(database):
    conn, document_id = database
    vectors = make_vectors(3)

    replace_document_chunks(
        conn,
        document_id,
        make_chunks(3),
        vectors,
        "test-model",
    )

    loaded = load_document_embeddings(conn, document_id)

    np.testing.assert_array_equal(loaded, vectors)


def test_replacing_embeddings_removes_old_chunks(database):
    conn, document_id = database

    replace_document_chunks(
        conn, document_id, make_chunks(3),
        make_vectors(3), "test-model",
    )
    replace_document_chunks(
        conn, document_id, make_chunks(1),
        make_vectors(1), "test-model",
    )

    count = conn.execute(
        "SELECT COUNT(*) FROM chunks WHERE document_id = ?",
        (document_id,),
    ).fetchone()[0]

    assert count == 1


def test_invalid_vector_dimension_is_rejected(database):
    conn, document_id = database

    with pytest.raises(ValueError):
        replace_document_chunks(
            conn,
            document_id,
            make_chunks(1),
            np.zeros((1, 0), dtype=np.float32),
            "test-model",
        )


def test_wrong_vector_count_is_rejected(database):
    conn, document_id = database

    with pytest.raises(ValueError):
        replace_document_chunks(
            conn,
            document_id,
            make_chunks(2),
            make_vectors(1),
            "test-model",
        )


def test_nan_vectors_are_rejected(database):
    conn, document_id = database
    vectors = make_vectors(1)
    vectors[0, 0] = np.nan

    with pytest.raises(ValueError):
        replace_document_chunks(
            conn, document_id, make_chunks(1),
            vectors, "test-model",
        )


def test_invalid_replacement_preserves_old_data(database):
    conn, document_id = database

    replace_document_chunks(
        conn, document_id, make_chunks(2),
        make_vectors(2), "test-model",
    )

    with pytest.raises(ValueError):
        replace_document_chunks(
            conn, document_id, make_chunks(1),
            np.zeros((1, 0), dtype=np.float32),
            "test-model",
        )

    loaded = load_document_embeddings(conn, document_id)

    assert loaded.shape == (2, 384)


def test_foreign_key_prevents_orphan_chunks(database):
    conn, _ = database

    with pytest.raises(sqlite3.IntegrityError):
        replace_document_chunks(
            conn, 999999, make_chunks(1),
            make_vectors(1), "test-model",
        )


def test_deleting_document_removes_embeddings(database):
    conn, document_id = database

    replace_document_chunks(
        conn, document_id, make_chunks(1),
        make_vectors(1), "test-model",
    )

    with conn:
        conn.execute(
            "DELETE FROM documents WHERE id = ?",
            (document_id,),
        )

    count = conn.execute(
        "SELECT COUNT(*) FROM chunks WHERE document_id = ?",
        (document_id,),
    ).fetchone()[0]

    assert count == 0


def test_external_transaction_commits_embeddings(database):
    conn, document_id = database

    with conn:
        replace_document_chunks(
            conn,
            document_id,
            make_chunks(2),
            make_vectors(2),
            "test-model",
            manage_transaction=False,
        )

    loaded = load_document_embeddings(conn, document_id)

    assert loaded.shape == (2, 384)


def test_external_transaction_rolls_back_embeddings(database):
    conn, document_id = database

    original = make_vectors(2)

    replace_document_chunks(
        conn,
        document_id,
        make_chunks(2),
        original,
        "test-model",
    )

    new_vectors = make_vectors(1)
    new_vectors[0, 0] = 0.5

    with pytest.raises(RuntimeError), conn:
        conn.execute(
            "UPDATE documents SET filename = ? WHERE id = ?",
            ("promijenjen.txt", document_id),
        )

        replace_document_chunks(
            conn,
            document_id,
            make_chunks(1),
            new_vectors,
            "test-model",
            manage_transaction=False,
        )

        raise RuntimeError("Simulated indexing error")

    loaded = load_document_embeddings(conn, document_id)

    np.testing.assert_array_equal(loaded, original)

    filename = conn.execute(
        "SELECT filename FROM documents WHERE id = ?",
        (document_id,),
    ).fetchone()["filename"]

    assert filename == "test.txt"
