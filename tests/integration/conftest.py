import pytest
from documents import DOCUMENTS, HashingEngine, write_document
from typer.testing import CliRunner

from dirseek import cli
from dirseek.cli import common, models
from dirseek.settings import Settings


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    home = tmp_path / "home"
    docs = home / "Documents"
    for name, text in DOCUMENTS.items():
        write_document(docs / name, text)
    write_document(docs / ".hidden" / "tajna.txt", "Inflacija u skrivenom folderu.")
    write_document(docs / "node_modules" / "paket.txt", "Inflacija u zavisnostima.")

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    settings = Settings(
        config_dir=tmp_path / "config",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
    )
    engine = HashingEngine(settings.embedding_model)
    monkeypatch.setattr(common, "load_settings", lambda: settings)
    monkeypatch.setattr(models, "load_embedding_engine", lambda *_args, **_kwargs: engine)
    monkeypatch.setattr(models, "load_reranker", lambda *_args, **_kwargs: None)

    runner = CliRunner()

    def run(*args, input=None):
        result = runner.invoke(cli.app, list(args), input=input)
        assert result.exit_code == 0, result.output
        return result.output

    run("init")
    run("source", "add", str(docs))
    return run, settings, docs, engine
