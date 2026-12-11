import pytest
from typer.testing import CliRunner

from dirseek import cli
from dirseek.cli import common, models
from dirseek.db import connect, init_db
from dirseek.settings import Settings


@pytest.fixture
def scan_environment(tmp_path, monkeypatch):
    settings = Settings(
        config_dir=tmp_path / "config",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
    )

    source = tmp_path / "dokumenti"
    source.mkdir()

    conn = init_db(settings.db_path)

    with conn:
        conn.execute(
            """
            INSERT INTO sources (root_path, created_at)
            VALUES (?, ?)
            """,
            (str(source), "2026-01-01T00:00:00Z"),
        )

    conn.close()

    monkeypatch.setattr(common, "load_settings",
        lambda: settings,
    )

    return settings, source


def test_scan_counts_supported_files(scan_environment):
    settings, source = scan_environment

    (source / "skripta.pdf").write_bytes(b"test")
    (source / "biljeske.txt").write_text(
        "test",
        encoding="utf-8",
    )
    (source / "slika.png").write_bytes(b"test")

    result = CliRunner().invoke(cli.app, ["scan"])

    assert result.exit_code == 0, result.output

    assert "Supported documents found:" in result.output
    assert ".pdf: 1" in result.output
    assert ".txt: 1" in result.output
    assert ".md: 0" in result.output
    assert "Total: 2 documents" in result.output
    assert "Scan finished." in result.output

    with connect(settings.db_path) as conn:
        document_count = conn.execute(
            "SELECT COUNT(*) FROM documents"
        ).fetchone()[0]

        chunk_count = conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]

    assert document_count == 0
    assert chunk_count == 0


def test_scan_skips_hidden_directories(scan_environment):
    _, source = scan_environment

    hidden = source / ".cache"
    hidden.mkdir()

    (hidden / "skriven.txt").write_text(
        "test",
        encoding="utf-8",
    )

    (source / "vidljiv.txt").write_text(
        "test",
        encoding="utf-8",
    )

    result = CliRunner().invoke(cli.app, ["scan"])

    assert result.exit_code == 0, result.output
    assert ".txt: 1" in result.output
    assert "Total: 1 documents" in result.output


def test_scan_with_no_sources(scan_environment):
    settings, _ = scan_environment

    with connect(settings.db_path) as conn, conn:
        conn.execute("DELETE FROM sources")

    result = CliRunner().invoke(cli.app, ["scan"])

    assert result.exit_code == 1
    assert "No registered sources" in result.output


def test_scan_counts_all_supported_extensions(scan_environment):
    _, source = scan_environment

    extensions = (
        ".pdf",
        ".txt",
        ".md",
        ".docx",
        ".pptx",
        ".odt",
        ".odp",
    )

    for extension in extensions:
        (source / f"dokument{extension}").write_bytes(b"test")

    result = CliRunner().invoke(cli.app, ["scan"])

    assert result.exit_code == 0, result.output

    for extension in extensions:
        assert f"{extension}: 1" in result.output

    assert "Total: 7 documents" in result.output


def test_scan_does_not_load_ai_model(
    scan_environment,
    monkeypatch,
):
    _, source = scan_environment

    (source / "dokument.txt").write_text(
        "Testni dokument",
        encoding="utf-8",
    )

    def unexpected_loader(*_):
        raise AssertionError(
            "Komanda scan ne smije učitavati AI model."
        )

    monkeypatch.setattr(models, "load_embedding_engine",
        unexpected_loader,
    )

    result = CliRunner().invoke(cli.app, ["scan"])

    assert result.exit_code == 0, result.output
    assert ".txt: 1" in result.output
    assert "Scan finished." in result.output
