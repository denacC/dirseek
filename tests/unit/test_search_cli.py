import numpy as np
import pytest
from typer.testing import CliRunner

from dirseek import cli
from dirseek.ai.embeddings import MODEL_NAME
from dirseek.cli import common, models
from dirseek.db import connect, init_db
from dirseek.indexer.chunk_store import replace_document_chunks
from dirseek.indexer.chunker import TextChunk
from dirseek.settings import Settings

TEXTS = {
    "mreze.txt": "Računarske mreže i TCP protokol",
    "programiranje.txt": "Python programiranje",
}


class FakeEngine:
    model_name = MODEL_NAME

    def encode_query(self, query):
        vector = np.zeros(8, dtype=np.float32)
        vector[0] = 1.0
        return vector


class FakeReranker:
    def score(self, query, passages):
        return np.array(
            [0.9 if "mreže" in passage and "mre" in query else 0.001 for passage in passages],
            dtype=np.float32,
        )


@pytest.fixture
def search_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    settings = Settings(
        config_dir=tmp_path / "config",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
    )

    conn = init_db(settings.db_path)

    with conn:
        source_id = conn.execute(
            "INSERT INTO sources (root_path, created_at) VALUES (?, ?)",
            (str(tmp_path), "2026-01-01T00:00:00Z"),
        ).lastrowid

        for position, (filename, text) in enumerate(TEXTS.items()):
            document_id = conn.execute(
                """
                INSERT INTO documents (
                    source_id, source_path, filename, extension,
                    size_bytes, mtime_ns, status, skip_reason, indexed_at
                ) VALUES (?, ?, ?, '.txt', 100, 1, 'indexed', NULL, 'now')
                """,
                (source_id, str(tmp_path / filename), filename),
            ).lastrowid
            vector = np.zeros((1, 8), dtype=np.float32)
            vector[0, position] = 1.0
            replace_document_chunks(
                conn,
                document_id,
                [TextChunk(index=0, text=text, token_count=5)],
                vector,
                MODEL_NAME,
                manage_transaction=False,
            )

    conn.close()

    monkeypatch.setattr(common, "load_settings", lambda: settings)
    monkeypatch.setattr(models, "load_embedding_engine", lambda *_: FakeEngine())
    monkeypatch.setattr(models, "load_reranker", lambda *_: FakeReranker())

    return settings


def _run(*args):
    return CliRunner().invoke(cli.app, ["search", *args])


def test_search_returns_only_relevant_documents(search_environment):
    result = _run("računarske mreže")

    assert result.exit_code == 0, result.output
    assert "mreze.txt" in result.output
    assert "programiranje.txt" not in result.output


def test_search_without_relevant_documents_is_empty(search_environment):
    result = _run("recepti za kolače")

    assert result.exit_code == 0, result.output
    assert "No relevant documents" in result.output


def test_search_threshold_and_limit(search_environment):
    both = _run("mreže", "--threshold", "0.0005")
    one = _run("mreže", "--threshold", "0.0005", "--limit", "1")

    assert "programiranje.txt" in both.output
    assert "Documents found: 1" in one.output
    assert "mreze.txt" in one.output


def test_search_rejects_invalid_threshold(search_environment):
    assert _run("mreže", "--threshold", "1.5").exit_code != 0


def test_search_on_empty_index_skips_model_loading(search_environment, monkeypatch):
    with connect(search_environment.db_path) as conn, conn:
        conn.execute("DELETE FROM chunks")

    def unexpected_loader(*_):
        raise AssertionError("The model must not be loaded.")

    monkeypatch.setattr(models, "load_embedding_engine", unexpected_loader)
    monkeypatch.setattr(models, "load_reranker", unexpected_loader)

    result = _run("mreže")

    assert result.exit_code == 0, result.output
    assert "The index is empty" in result.output


def test_second_search_reuses_loaded_model_without_warning(search_environment, monkeypatch):
    first = _run("računarske mreže")
    monkeypatch.setattr(models, "load_embedding_engine", lambda *_: pytest.fail("model loaded again"))
    second = _run("računarske mreže")

    assert "Warning" not in first.output
    assert "Warning" not in second.output
    assert "mreze.txt" in second.output
