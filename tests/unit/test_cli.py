import shutil
import stat

import numpy as np
import pytest
import typer
from typer.testing import CliRunner

from dirseek import cli
from dirseek.cli import app, common, interactive, models, search, session
from dirseek.db import init_db
from dirseek.indexer.chunker import TextChunk
from dirseek.settings import Settings, default_mount_dir, default_settings

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated_home(monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / ".local" / "share"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(home / ".cache"))
    return home


def run(*args):
    return runner.invoke(app, list(args))


@pytest.fixture
def initialized(isolated_home):
    assert run("init").exit_code == 0


@pytest.fixture
def docs(isolated_home):
    path = isolated_home / "Dokumenti"
    path.mkdir()
    return path.resolve()


def test_default_mount_dir(isolated_home):
    assert default_mount_dir() == isolated_home / "dirseek"


def test_init_creates_private_database(isolated_home):
    result = run("init")
    assert result.exit_code == 0
    assert "dirseek is initialized." in result.output
    db_path = default_settings().db_path
    assert db_path.exists()
    assert stat.S_IMODE(db_path.stat().st_mode) == 0o600


def test_init_is_idempotent_and_keeps_data(initialized, docs):
    assert run("source", "add", str(docs)).exit_code == 0
    second = run("init")
    assert second.exit_code == 0
    assert "already initialized" in second.output
    assert str(docs) in run("source", "list").output


@pytest.mark.parametrize("args", [("source", "list"), ("index",), ("status",)])
def test_commands_require_init(isolated_home, args):
    result = run(*args)
    assert result.exit_code == 1
    assert "/init" in result.output


def test_invalid_config_is_reported(isolated_home):
    config = isolated_home / ".config" / "dirseek"
    config.mkdir(parents=True)
    (config / "config.toml").write_text("max_pdf_pages = 0\n", encoding="utf-8")
    result = run("init")
    assert result.exit_code == 1
    assert "Invalid configuration" in result.output


def test_source_add_and_list(initialized, docs):
    added = run("source", "add", str(docs))
    assert added.exit_code == 0
    assert f"Source added: {docs}" in added.output
    listed = run("source", "list")
    assert listed.exit_code == 0
    assert str(docs) in listed.output


def test_source_list_when_empty(initialized):
    assert "No registered sources." in run("source", "list").output


def test_source_add_missing_path_fails(initialized, isolated_home):
    result = run("source", "add", str(isolated_home / "nema"))
    assert result.exit_code == 1
    assert "does not exist" in result.output


def test_source_add_root_fails(initialized):
    result = run("source", "add", "/")
    assert result.exit_code == 1
    assert "root directory" in result.output


def test_source_add_application_directory_fails(initialized):
    result = run("source", "add", str(default_settings().config_dir))
    assert result.exit_code == 1
    assert "protected directory" in result.output


def test_source_add_duplicate_fails(initialized, docs):
    assert run("source", "add", str(docs)).exit_code == 0
    result = run("source", "add", str(docs))
    assert result.exit_code == 1
    assert "already registered" in result.output


def test_source_add_nested_fails(initialized, docs):
    nested = docs / "pod"
    nested.mkdir()
    assert run("source", "add", str(docs)).exit_code == 0
    assert run("source", "add", str(nested)).exit_code == 1


def test_source_remove(initialized, docs):
    run("source", "add", str(docs))
    result = run("source", "remove", str(docs))
    assert result.exit_code == 0
    assert "remain untouched" in result.output
    assert "No registered sources." in run("source", "list").output


def test_source_remove_unknown_fails(initialized, docs):
    result = run("source", "remove", str(docs))
    assert result.exit_code == 1
    assert "is not registered" in result.output


@pytest.fixture(autouse=True)
def fake_embedding_engine(monkeypatch):
    class Engine:
        model_name = "BAAI/bge-m3"

        def chunk_document(self, text):
            return [TextChunk(index=0, text=text, token_count=10)]

        def encode_documents(self, texts):
            vectors = np.zeros((len(texts), 4), dtype=np.float32)
            vectors[:, 0] = 1.0
            return vectors

    monkeypatch.setattr(models, "load_embedding_engine", lambda *_: Engine())


def test_index_without_sources_fails(initialized):
    result = run("index")
    assert result.exit_code == 1
    assert "No registered sources" in result.output


def test_index_end_to_end(initialized, docs):
    (docs / "a.txt").write_text("tekst o mrežama", encoding="utf-8")
    (docs / "prazan.txt").write_text("", encoding="utf-8")
    run("source", "add", str(docs))

    first = run("index")
    assert first.exit_code == 0
    assert "Added: 2" in first.output
    assert "no text to index" in first.output

    second = run("index")
    assert second.exit_code == 0
    assert "Added: 0" in second.output
    assert "Unchanged: 2" in second.output


def test_source_list_shows_document_counts(initialized, docs):
    (docs / "a.txt").write_text("tekst", encoding="utf-8")
    run("source", "add", str(docs))
    run("index")
    assert "1 indexed, 0 skipped" in run("source", "list").output


def test_index_reports_incomplete_source(initialized, docs):
    (docs / "a.txt").write_text("tekst", encoding="utf-8")
    run("source", "add", str(docs))
    run("index")
    shutil.rmtree(docs)
    result = run("index")
    assert result.exit_code == 1
    assert "not fully scanned" in result.output
    assert "indexed 1" in run("status").output


def test_status_when_empty(initialized):
    result = run("status")
    assert result.exit_code == 0
    assert "Sources: 0" in result.output
    assert "never" in result.output


def test_status_after_index(initialized, docs):
    (docs / "a.txt").write_text("tekst", encoding="utf-8")
    run("source", "add", str(docs))
    run("index")
    result = run("status")
    assert "Sources: 1" in result.output
    assert "indexed 1" in result.output
    assert "never" not in result.output


def test_interactive_shell_starts_and_stops_daemon(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    settings = Settings(
        config_dir=tmp_path / "config",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
    )
    init_db(settings.db_path).close()
    started = []

    class Handle:
        pass

    monkeypatch.setattr(common, "load_settings", lambda: settings)
    monkeypatch.setattr(interactive, "start_daemon", lambda s, **_: started.append(1) or Handle())
    stopped = []
    monkeypatch.setattr(interactive, "stop_daemon", lambda handle: stopped.append(handle))
    mounts = []
    monkeypatch.setattr(interactive, "start_mount", lambda s: mounts.append("start") or "mount")
    monkeypatch.setattr(interactive, "stop_mount", lambda m: mounts.append(("stop", m)))

    result = CliRunner().invoke(cli.app, [], input="/status\n/exit\n")

    assert result.exit_code == 0, result.output
    assert started == [1]
    assert len(stopped) == 1
    assert mounts == ["start", ("stop", "mount")]


@pytest.mark.parametrize(
    ("rest", "expected"),
    [
        (' "Java" programski jezik', ["search", "--", '"Java" programski jezik']),
        (' "Java programski jezik"', ["search", "--", '"Java programski jezik"']),
        (" Java jezik --limit 5", ["search", "--limit", "5", "--", "Java jezik"]),
        (" --help", ["search", "--help"]),
    ],
)
def test_shell_search_keeps_quotes(rest, expected):
    assert interactive.search_args(rest) == expected


class OfferJudge:
    def __init__(self, available=True):
        self.ready = available
        self.unloads = 0

    def available(self):
        return self.ready

    def unload(self):
        self.unloads += 1


def _second_opinion_db(path, *, embedded=True):
    from dirseek.indexer.chunk_store import replace_document_chunks

    conn = init_db(path)
    conn.execute("INSERT INTO sources VALUES (1, '/x', 'now')")
    document_id = conn.execute(
        "INSERT INTO documents (source_id, source_path, filename, extension, size_bytes,"
        " mtime_ns, status, indexed_at) VALUES (1, '/x/a.txt', 'a.txt', '.txt', 1, 1, 'indexed', 'now')"
    ).lastrowid
    vectors, model = (np.array([[1.0, 0.0]]), "BAAI/bge-m3") if embedded else (None, None)
    replace_document_chunks(conn, document_id, [TextChunk(0, "tekst", 2)], vectors, model)
    conn.commit()
    return conn


@pytest.fixture
def terminal(monkeypatch):
    monkeypatch.setattr(search.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(search.sys.stdout, "isatty", lambda: True, raising=False)


@pytest.mark.usefixtures("terminal")
def test_second_opinion_is_offered_only_when_it_can_help(monkeypatch, tmp_path):
    settings = Settings(tmp_path, tmp_path, tmp_path)
    conn = _second_opinion_db(tmp_path / "offer.db")
    judge = OfferJudge()
    monkeypatch.setattr(models, "load_judge", lambda _: judge)
    one = [{"source_path": "/x/a.txt", "score": 0.5}]

    assert search.can_offer_second_opinion(settings, conn, "mreže", 10, []) is judge
    assert search.can_offer_second_opinion(settings, conn, "mreže", 1, one) is None
    assert search.can_offer_second_opinion(settings, conn, '"mreže"', 10, []) is None
    judge.ready = False
    assert search.can_offer_second_opinion(settings, conn, "mreže", 10, []) is None
    monkeypatch.setattr(models, "load_judge", lambda _: None)
    assert search.can_offer_second_opinion(settings, conn, "mreže", 10, []) is None
    monkeypatch.setattr(models, "load_judge", lambda _: OfferJudge())
    unembedded = _second_opinion_db(tmp_path / "plain.db", embedded=False)
    assert search.can_offer_second_opinion(settings, unembedded, "mreže", 10, []) is None


def test_second_opinion_is_not_offered_outside_terminal(monkeypatch, tmp_path):
    monkeypatch.setattr(search.sys.stdin, "isatty", lambda: False, raising=False)
    monkeypatch.setattr(models, "load_judge", lambda _: OfferJudge())
    conn = _second_opinion_db(tmp_path / "offer.db")
    settings = Settings(tmp_path, tmp_path, tmp_path)

    assert search.can_offer_second_opinion(settings, conn, "a", 10, []) is None


FOUND = [
    {"filename": "b.txt", "source_path": "/x/b.txt", "score": 0.3, "preview": "porezi"},
    {"filename": "c.txt", "source_path": "/x/c.txt", "score": 0.3, "preview": "kamata"},
]


@pytest.fixture
def offer(monkeypatch, tmp_path):
    state = {"requests": [], "response": {"results": FOUND, "complete": True}, "choice": [1],
             "confirm": True, "titles": []}
    state["judge"] = OfferJudge()
    monkeypatch.setattr(search, "can_offer_second_opinion", lambda *_: state["judge"])
    monkeypatch.setattr(search.typer, "confirm", lambda *_, **__: state["confirm"])
    monkeypatch.setattr(session.current, "judge", None)
    monkeypatch.setattr(session.current, "interactive", False)

    def request(settings, conn, judge, payload):
        state["requests"].append(payload)
        return state["response"]

    def select(title, items):
        state["titles"].append((title, items))
        return state["choice"]

    monkeypatch.setattr(search, "second_opinion_request", request)
    monkeypatch.setattr("dirseek.shell.select_files", select)
    state["settings"] = Settings(tmp_path, tmp_path, tmp_path)
    return state


def test_accepted_second_opinion_files_join_the_results(offer, capsys):
    results = [{"filename": "a.txt", "source_path": "/x/a.txt", "score": 0.6, "doc_kind": "text"}]

    search.offer_second_opinion(offer["settings"], None, "porezi", 10, results)

    assert offer["requests"] == [
        {"second_opinion": True, "query": "porezi", "exclude": ["/x/a.txt"], "score": 0.6}
    ]
    assert offer["titles"] == [
        ("Qwen suggests 2 files", [("b.txt", "", "/x/b.txt", "porezi"), ("c.txt", "", "/x/c.txt", "kamata")])
    ]
    assert [item["filename"] for item in results] == ["a.txt", "c.txt"]
    assert results[1]["second_opinion"] is True
    assert results[1]["doc_kind"] == "text"
    assert "Added from the Qwen check" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("confirm", "response", "choice", "message", "asked"),
    [
        (False, None, None, "", False),
        (True, {"results": FOUND, "complete": True}, None, "Qwen suggestions were not added.", True),
        (True, {"results": FOUND, "complete": True}, [], "Qwen suggestions were not added.", True),
        (True, {"results": [], "complete": True}, None, "Qwen found no additional documents.", True),
        (True, {"results": [], "complete": False}, None, "The Qwen check failed", True),
    ],
)
def test_second_opinion_without_new_files_keeps_results(
    offer, capsys, confirm, response, choice, message, asked
):
    offer.update(confirm=confirm, response=response, choice=choice)
    results = []

    search.offer_second_opinion(offer["settings"], None, "porezi", 10, results)

    assert results == []
    assert bool(offer["requests"]) is asked
    assert message in capsys.readouterr().out


def test_partial_second_opinion_is_announced(offer, capsys):
    offer["response"] = {"results": FOUND, "complete": False}
    results = []

    search.offer_second_opinion(offer["settings"], None, "porezi", 10, results)

    assert "did not get through all documents" in capsys.readouterr().out
    assert [item["filename"] for item in results] == ["c.txt"]


def test_second_opinion_runs_locally_without_daemon(monkeypatch, tmp_path):
    from dirseek.ai.hybrid import SecondOpinionResult

    calls = []

    def fake(conn, query, engine, judge, *, exclude, score):
        calls.append((query, engine, exclude, score))
        return [SecondOpinionResult("b.txt", "/x/b.txt", 0.2, "porezi")], False

    monkeypatch.setattr("dirseek.daemon.call_daemon", lambda *_: None)
    monkeypatch.setattr("dirseek.ai.hybrid.second_opinion", fake)
    monkeypatch.setattr(session.current, "engine", None)
    request = {"query": "porezi", "exclude": ["/x/a.txt"], "score": 0.4}

    response = search.second_opinion_request(Settings(tmp_path, tmp_path, tmp_path), None, None, request)

    assert response == {
        "results": [{"filename": "b.txt", "source_path": "/x/b.txt", "score": 0.2, "preview": "porezi"}],
        "complete": False,
    }
    assert calls[0][0] == "porezi"
    assert calls[0][2:] == ({"/x/a.txt"}, 0.4)
    assert session.current.engine is not None


@pytest.mark.parametrize(("confirm", "in_shell", "unloads"), [
    (False, False, 0),
    (True, False, 1),
    (True, True, 1),
])
def test_qwen_is_loaded_only_after_yes_and_unloaded_right_after(
    offer, monkeypatch, confirm, in_shell, unloads
):
    offer["confirm"] = confirm
    monkeypatch.setattr(session.current, "interactive", in_shell)

    search.offer_second_opinion(offer["settings"], None, "porezi", 10, [])

    assert len(offer["requests"]) == int(confirm)
    assert offer["judge"].unloads == unloads
    assert session.current.judge is None

    session.current.unload_judge()
    session.current.unload_judge()

    assert offer["judge"].unloads == (1 if confirm else 0)
    assert session.current.judge is None


@pytest.mark.parametrize(
    ("value", "seconds", "text"),
    [
        ("2026-03-09T08:05:07", False, "9.3.2026. 08:05"),
        ("2026-12-12T23:59:01", True, "12.12.2026. 23:59:01"),
        ("2026-04-12T10:00:00", False, "12.4.2026. 10:00"),
    ],
)
def test_dates_use_bosnian_format(value, seconds, text):
    assert common.format_time(value, seconds=seconds) == text


def test_status_shows_live_indexing(initialized, monkeypatch):
    from dirseek.indexer.indexing import IndexReport

    assert "Live indexing: off" in runner.invoke(app, ["status"]).output

    class FakeWatcher:
        watched = 12
        last_update = "2026-03-09T08:05:07+00:00"
        last_report = IndexReport(added=2, updated=1, removed=0)
        error = None

    monkeypatch.setattr(session.current, "watcher", FakeWatcher())
    output = runner.invoke(app, ["status"]).output

    assert "Live indexing: on (12 folders watched, last change 9.3.2026." in output
    assert "+2 ~1 −0" in output


def test_watcher_starts_only_with_loaded_model_and_setting(monkeypatch, tmp_path):
    started = []

    class FakeWatcher:
        def __init__(self, settings, engine, lock, excluded):
            started.append((engine, lock, excluded))

        def start(self):
            return self

    monkeypatch.setattr("dirseek.watcher.Watcher", FakeWatcher)
    settings = Settings(tmp_path, tmp_path, tmp_path)

    assert interactive.start_watcher(settings) is None
    monkeypatch.setattr(session.current, "engine", object())
    assert interactive.start_watcher(Settings(tmp_path, tmp_path, tmp_path, watch=False)) is None
    assert isinstance(interactive.start_watcher(settings), FakeWatcher)
    assert started == [(session.current.engine, session.current.index_lock, [default_mount_dir()])]


class BarWatcher:
    watched = 40
    indexing = None
    last_update = None
    last_report = None
    last_changes = ()
    error = None


def bar_text(monkeypatch, **state) -> str:
    watcher = BarWatcher()
    for key, value in state.items():
        setattr(watcher, key, value)
    monkeypatch.setattr(session.current, "watcher", watcher)
    return "".join(text for _, text in interactive.status_bar())


def test_status_bar_dot_blinks_faster_while_indexing(monkeypatch):
    from pathlib import Path

    def dots(**state):
        styles = []
        for moment in (0.1, 0.35, 0.6, 1.1, 2.1):
            monkeypatch.setattr(interactive.time, "monotonic", lambda moment=moment: moment)
            bar_text(monkeypatch, **state)
            styles.append(interactive.status_bar()[0][0])
        return styles

    on, dim = "class:status.on", "class:status.dim"
    assert dots() == [on, on, on, dim, on]
    assert dots(indexing=[Path("/d/a.txt")]) == [on, dim, on, on, on]


def test_status_bar_describes_live_indexing(monkeypatch):
    from datetime import UTC, datetime, timedelta
    from pathlib import Path

    from dirseek.indexer.indexing import IndexReport

    assert interactive.status_bar() == []
    assert bar_text(monkeypatch) == "● Live indexing · watching 40 folders"
    assert bar_text(monkeypatch, indexing=[Path("/d/test.txt")]) == "● Live indexing · indexing test.txt…"
    assert bar_text(monkeypatch, indexing=[Path("/a"), Path("/b"), Path("/c")]).endswith(
        "indexing a +2 more…"
    )
    assert bar_text(monkeypatch, indexing=[]).endswith("indexing catching up…")

    recent = (datetime.now(UTC) - timedelta(seconds=5)).isoformat()
    assert bar_text(monkeypatch, last_update=recent, last_changes=[("test.txt", False)]) == (
        "● Live indexing · last: test.txt · 5 s ago"
    )
    assert "last: stari.txt (removed)" in bar_text(
        monkeypatch, last_update=recent, last_changes=[("stari.txt", True)]
    )
    older = (datetime.now(UTC) - timedelta(minutes=7)).isoformat()
    assert bar_text(
        monkeypatch,
        last_update=older,
        last_report=IndexReport(added=3, updated=1),
    ).endswith("last: caught up +3 ~1 −0 · 7 min ago")
    assert bar_text(monkeypatch, error="boom").endswith("problem, see /status")


def test_status_bar_sits_under_the_input_box(monkeypatch):
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    from dirseek import shell

    monkeypatch.setattr(shell.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(shell, "echo_command", lambda text: None)
    state = {"bar": [("class:status", "Live indexing")]}
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        read = shell.make_reader(typer.main.get_command(app), status=lambda: state["bar"])
        pipe.send_text("/status\r")
        assert read() == "/status"
