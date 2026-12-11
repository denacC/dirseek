import numpy as np
import pytest
from embedding_rows import load_document_embeddings

from dirseek.ai.embeddings import MODEL_NAME
from dirseek.db import init_db
from dirseek.indexer.chunker import TextChunk
from dirseek.indexer.indexing import index_all
from dirseek.settings import Settings


class FakeEmbeddingEngine:
    model_name = "BAAI/bge-m3"


    def __init__(self):
        self.calls = 0
        self.fail = False

    def chunk_document(self, text):
        if not text.strip():
            return []

        return [
            TextChunk(index=0, text=text, token_count=10)
        ]

    def encode_documents(self, texts):
        self.calls += 1

        if self.fail:
            raise RuntimeError("Simulated AI error")

        vectors = np.zeros(
            (len(texts), 384),
            dtype=np.float32,
        )
        vectors[:, 0] = 1.0
        return vectors


@pytest.fixture
def setup_index(tmp_path):
    root = tmp_path / "dokumenti"
    root.mkdir()

    settings = Settings(
        config_dir=tmp_path / "config",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
    )

    conn = init_db(settings.db_path)

    with conn:
        conn.execute(
            """
            INSERT INTO sources (root_path, created_at)
            VALUES (?, ?)
            """,
            (str(root), "2026-01-01T00:00:00Z"),
        )

    engine = FakeEmbeddingEngine()

    yield conn, settings, root, engine

    conn.close()


def get_document(conn):
    return conn.execute(
        "SELECT * FROM documents LIMIT 1"
    ).fetchone()


def test_new_document_generates_embeddings(setup_index):
    conn, settings, root, engine = setup_index
    (root / "mreze.txt").write_text("TCP/IP protokol")

    report = index_all(conn, settings, engine=engine)

    assert report.added == 1
    assert engine.calls == 1

    document = get_document(conn)
    assert document["status"] == "indexed"

    vectors = load_document_embeddings(
        conn, document["id"]
    )

    assert vectors.shape == (1, 384)


def test_unchanged_document_skips_ai_processing(setup_index):
    conn, settings, root, engine = setup_index
    (root / "mreze.txt").write_text("TCP/IP protokol")

    index_all(conn, settings, engine=engine)
    report = index_all(conn, settings, engine=engine)

    assert report.unchanged == 1
    assert engine.calls == 1


def test_modified_document_regenerates_embeddings(setup_index):
    conn, settings, root, engine = setup_index
    path = root / "mreze.txt"
    path.write_text("TCP/IP")

    index_all(conn, settings, engine=engine)

    path.write_text("TCP/IP i DNS protokoli")

    report = index_all(conn, settings, engine=engine)

    assert report.updated == 1
    assert engine.calls == 2


def test_missing_embeddings_are_regenerated(setup_index):
    conn, settings, root, engine = setup_index
    (root / "mreze.txt").write_text("TCP/IP protokol")

    index_all(conn, settings, engine=engine)

    document = get_document(conn)

    with conn:
        conn.execute(
            "DELETE FROM chunks WHERE document_id = ?",
            (document["id"],),
        )

    report = index_all(conn, settings, engine=engine)

    assert report.updated == 1
    assert engine.calls == 2

    vectors = load_document_embeddings(
        conn, document["id"]
    )
    assert vectors.shape == (1, 384)


def test_changed_model_regenerates_embeddings(setup_index):
    conn, settings, root, engine = setup_index
    (root / "mreze.txt").write_text("TCP/IP protokol")

    index_all(conn, settings, engine=engine)

    with conn:
        conn.execute(
            "UPDATE chunks SET model_name = ?",
            ("stari-model",),
        )

    report = index_all(conn, settings, engine=engine)

    assert report.updated == 1
    assert engine.calls == 2

    stored_model = conn.execute(
        "SELECT model_name FROM chunks LIMIT 1"
    ).fetchone()["model_name"]

    assert stored_model == MODEL_NAME


def test_ai_failure_preserves_existing_data(setup_index):
    conn, settings, root, engine = setup_index
    path = root / "mreze.txt"
    path.write_text("Prvobitni tekst")

    index_all(conn, settings, engine=engine)

    original = get_document(conn)
    old_vectors = load_document_embeddings(
        conn, original["id"]
    )

    path.write_text("Potpuno drugačiji i duži tekst")
    engine.fail = True

    report = index_all(conn, settings, engine=engine)

    assert len(report.scan_errors) == 1

    current = get_document(conn)
    assert current["size_bytes"] == original["size_bytes"]

    np.testing.assert_array_equal(
        load_document_embeddings(conn, current["id"]),
        old_vectors,
    )


def test_skipped_document_has_no_stale_embeddings(setup_index):
    conn, settings, root, engine = setup_index
    path = root / "mreze.txt"
    path.write_text("Računarske mreže")

    index_all(conn, settings, engine=engine)

    path.write_text("")

    report = index_all(conn, settings, engine=engine)

    document = get_document(conn)

    assert len(report.skipped) == 1
    assert document["status"] == "skipped"
    assert load_document_embeddings(
        conn, document["id"]
    ).size == 0


def test_removed_document_removes_embeddings(setup_index):
    conn, settings, root, engine = setup_index
    path = root / "mreze.txt"
    path.write_text("Računarske mreže")

    index_all(conn, settings, engine=engine)
    path.unlink()

    report = index_all(conn, settings, engine=engine)

    assert report.removed == 1

    assert conn.execute(
        "SELECT COUNT(*) FROM documents"
    ).fetchone()[0] == 0

    assert conn.execute(
        "SELECT COUNT(*) FROM chunks"
    ).fetchone()[0] == 0


def test_indexing_without_ai_still_works(setup_index):
    conn, settings, root, engine = setup_index
    (root / "mreze.txt").write_text("TCP/IP protokol")

    report = index_all(conn, settings)

    assert report.added == 1
    assert engine.calls == 0
    assert get_document(conn)["status"] == "indexed"
    row = conn.execute(
        "SELECT chunk_text, embedding, model_name FROM chunks"
    ).fetchone()
    assert row["chunk_text"] == "TCP/IP protokol"
    assert row["embedding"] is None
    assert row["model_name"] is None
    assert conn.execute(
        "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH 'protokol'"
    ).fetchone() is not None

    assert index_all(conn, settings).unchanged == 1

    index_all(conn, settings, engine=engine)
    assert engine.calls > 0
    assert conn.execute(
        "SELECT COUNT(*) FROM chunks WHERE embedding IS NULL"
    ).fetchone()[0] == 0


def test_word_list_is_indexed_without_embeddings(setup_index):
    conn, settings, root, engine = setup_index
    words = [f"rijec{i}" for i in range(300)]
    (root / "rjecnik.txt").write_text("\n".join(words))

    report = index_all(conn, settings, engine=engine)

    assert report.added == 1
    assert engine.calls == 0
    document = get_document(conn)
    assert document["status"] == "indexed"
    assert document["doc_kind"] == "wordlist"
    assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
    assert index_all(conn, settings, engine=engine).unchanged == 1


def test_database_failure_preserves_existing_embeddings(
    setup_index,
    monkeypatch,
):
    import sqlite3

    from dirseek.indexer import indexing

    conn, settings, root, engine = setup_index
    path = root / "mreze.txt"

    path.write_text("Prvobitni sadržaj dokumenta", encoding="utf-8")
    index_all(conn, settings, engine=engine)

    original = get_document(conn)
    original_size = original["size_bytes"]
    original_mtime = original["mtime_ns"]

    old_vectors = load_document_embeddings(
        conn,
        original["id"],
    ).copy()

    path.write_text(
        "Novi sadržaj dokumenta koji zahtijeva ponovno indeksiranje.",
        encoding="utf-8",
    )

    def failing_replace(*args, **kwargs):
        connection = args[0]
        document_id = args[1]

        connection.execute(
            "DELETE FROM chunks WHERE document_id = ?",
            (document_id,),
        )

        raise sqlite3.OperationalError("Simulated SQL error")

    monkeypatch.setattr(
        indexing,
        "replace_document_chunks",
        failing_replace,
    )

    with pytest.raises(sqlite3.OperationalError):
        index_all(conn, settings, engine=engine)

    current = get_document(conn)

    assert current["size_bytes"] == original_size
    assert current["mtime_ns"] == original_mtime

    np.testing.assert_array_equal(
        load_document_embeddings(conn, current["id"]),
        old_vectors,
    )


def test_no_ai_preserves_embeddings_for_unchanged_document(setup_index):
    conn, settings, root, engine = setup_index

    path = root / "mreze.txt"
    path.write_text("TCP/IP i računarske mreže", encoding="utf-8")

    first = index_all(conn, settings, engine=engine)
    assert first.added == 1

    document = get_document(conn)
    original_vectors = load_document_embeddings(
        conn, document["id"]
    ).copy()

    report = index_all(conn, settings)

    assert report.unchanged == 1
    assert report.updated == 0
    assert engine.calls == 1

    current_vectors = load_document_embeddings(
        conn, document["id"]
    )

    np.testing.assert_array_equal(
        current_vectors,
        original_vectors,
    )


def test_no_ai_removes_stale_embeddings_for_modified_document(setup_index):
    conn, settings, root, engine = setup_index

    path = root / "mreze.txt"
    path.write_text("TCP/IP protokol", encoding="utf-8")

    index_all(conn, settings, engine=engine)

    document = get_document(conn)
    document_id = document["id"]

    assert load_document_embeddings(
        conn, document_id
    ).shape == (1, 384)

    path.write_text(
        "Novi sadržaj o bazama podataka i SQL upitima.",
        encoding="utf-8",
    )

    report = index_all(conn, settings)

    assert report.updated == 1
    assert engine.calls == 1

    current = get_document(conn)

    assert current["id"] == document_id
    assert current["status"] == "indexed"

    vectors = load_document_embeddings(
        conn, document_id
    )

    assert vectors.size == 0


def test_ai_regenerates_embeddings_after_no_ai_update(setup_index):
    conn, settings, root, engine = setup_index

    path = root / "mreze.txt"
    path.write_text("Računarske mreže", encoding="utf-8")

    index_all(conn, settings, engine=engine)

    document = get_document(conn)
    document_id = document["id"]

    path.write_text(
        "Programiranje u Pythonu i rad s bazama podataka.",
        encoding="utf-8",
    )

    no_ai_report = index_all(conn, settings)

    assert no_ai_report.updated == 1
    assert load_document_embeddings(
        conn, document_id
    ).size == 0

    ai_report = index_all(conn, settings, engine=engine)

    assert ai_report.updated == 1
    assert engine.calls == 2

    vectors = load_document_embeddings(
        conn, document_id
    )

    assert vectors.shape == (1, 384)

    stored_model = conn.execute(
        """
        SELECT model_name
        FROM chunks
        WHERE document_id = ?
        """,
        (document_id,),
    ).fetchone()["model_name"]

    assert stored_model == MODEL_NAME

    final_report = index_all(conn, settings, engine=engine)

    assert final_report.unchanged == 1
    assert engine.calls == 2


def test_indexing_stores_detected_code_language(setup_index):
    conn, settings, root, engine = setup_index
    (root / "kod.txt").write_text(
        "public class Main {\n"
        "  public static void main(String[] args) {\n"
        "    System.out.println(1);\n"
        "  }\n"
        "}"
    )
    (root / "biljeske.txt").write_text("Obične bilješke.")

    index_all(conn, settings, engine=engine)

    languages = dict(conn.execute("SELECT filename, code_languages FROM documents"))
    assert languages == {"kod.txt": "java", "biljeske.txt": ""}


def test_missing_code_language_is_backfilled_without_new_embeddings(setup_index):
    conn, settings, root, engine = setup_index
    (root / "skripta.txt").write_text(
        "def pozdrav(ime):\n    return ime\n\nif __name__ == \"__main__\":\n    pozdrav(1)\n"
    )
    index_all(conn, settings, engine=engine)
    with conn:
        conn.execute("UPDATE documents SET code_languages = NULL")

    report = index_all(conn, settings, engine=engine)

    assert report.unchanged == 1
    assert engine.calls == 1
    assert get_document(conn)["code_languages"] == "python"


class RecordingEngine(FakeEmbeddingEngine):
    def __init__(self):
        super().__init__()
        self.texts = []

    def encode_documents(self, texts):
        self.texts.extend(texts)
        return super().encode_documents(texts)


def test_embedding_text_starts_with_file_title(setup_index):
    conn, settings, root, _engine = setup_index
    engine = RecordingEngine()
    (root / "baze_podataka-skripta.txt").write_text("SQL indeksi")

    index_all(conn, settings, engine=engine)

    assert engine.texts == ["baze podataka skripta\n\nSQL indeksi"]
    assert conn.execute("SELECT chunk_text FROM chunks").fetchone()[0] == "SQL indeksi"


def test_outdated_index_version_is_reprocessed(setup_index):
    from dirseek.db import INDEX_VERSION

    conn, settings, root, engine = setup_index
    (root / "mreze.txt").write_text("TCP/IP protokol")
    index_all(conn, settings, engine=engine)
    assert get_document(conn)["index_version"] == INDEX_VERSION

    with conn:
        conn.execute("UPDATE documents SET index_version = 0")

    report = index_all(conn, settings, engine=engine)

    assert report.updated == 1
    assert engine.calls == 2
    assert get_document(conn)["index_version"] == INDEX_VERSION
    assert index_all(conn, settings, engine=engine).unchanged == 1


def test_old_word_list_without_line_structure_becomes_text(setup_index):
    conn, settings, root, engine = setup_index
    (root / "zid_teksta.txt").write_text(" ".join(["planina rijeka oblak plavi slon"] * 60))
    index_all(conn, settings, engine=engine)
    with conn:
        conn.execute("UPDATE documents SET doc_kind = 'wordlist', index_version = 0")
        conn.execute("DELETE FROM chunks")

    index_all(conn, settings, engine=engine)

    assert get_document(conn)["doc_kind"] == "text"
    assert conn.execute(
        "SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH '\"slon\"'"
    ).fetchone()[0] == 1
