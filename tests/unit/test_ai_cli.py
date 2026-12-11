import numpy as np
import pytest
from typer.testing import CliRunner

from dirseek import cli
from dirseek.cli import common, models
from dirseek.db import init_db
from dirseek.indexer.chunker import TextChunk
from dirseek.settings import Settings


class FakeEmbeddingEngine:
    model_name = "BAAI/bge-m3"


    def chunk_document(self, text):
        return [TextChunk(index=0, text=text, token_count=10)]

    def encode_documents(self, texts):
        vectors = np.zeros((len(texts), 384), dtype=np.float32)
        vectors[:, 0] = 1.0
        return vectors


@pytest.fixture
def environment(tmp_path, monkeypatch):
    root = tmp_path / "dokumenti"
    root.mkdir()

    (root / "mreze.txt").write_text(
        "TCP/IP omogućava komunikaciju u računarskim mrežama.",
        encoding="utf-8",
    )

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

    conn.close()

    monkeypatch.setattr(common, "load_settings", lambda: settings)

    return settings


def test_index_uses_ai_by_default(environment, monkeypatch):
    calls = []

    def fake_loader(*_):
        calls.append("loaded")
        return FakeEmbeddingEngine()

    monkeypatch.setattr(models, "load_embedding_engine", fake_loader)

    result = CliRunner().invoke(cli.app, ["index"])

    assert result.exit_code == 0, result.output
    assert calls == ["loaded"]
    assert "AI model loaded successfully" in result.output

    from dirseek.db import connect

    with connect(environment.db_path) as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0] == 1


def test_missing_ai_model_does_not_modify_database(
    environment,
    monkeypatch,
):
    def failing_loader(*_):
        common.fail("Test: AI model is not available.")

    monkeypatch.setattr(models, "load_embedding_engine", failing_loader)

    result = CliRunner().invoke(cli.app, ["index"])

    assert result.exit_code == 1
    assert "AI model is not available" in result.output

    from dirseek.db import connect

    with connect(environment.db_path) as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM documents"
        ).fetchone()[0] == 0

        assert conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0] == 0
