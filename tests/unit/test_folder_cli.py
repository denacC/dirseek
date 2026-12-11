import pytest
import typer
from typer.testing import CliRunner
from typing_keys import picker_screen, type_keys

from dirseek import cli
from dirseek.cli import common, models, search, session, sources
from dirseek.db import init_db
from dirseek.indexer.indexing import IndexReport
from dirseek.settings import Settings

NOW = "2026-01-01T00:00:00+00:00"


@pytest.fixture
def environment(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    settings = Settings(
        config_dir=tmp_path / "config",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
    )
    conn = init_db(settings.db_path)
    with conn:
        conn.execute("INSERT INTO sources (root_path, created_at) VALUES ('/docs', ?)", (NOW,))
        for name in ("a.pdf", "b.pdf", "c.pdf"):
            conn.execute(
                "INSERT INTO documents (source_id, source_path, filename, extension, size_bytes,"
                " mtime_ns, status, indexed_at) VALUES (1, ?, ?, '.pdf', 1, 1, 'indexed', ?)",
                (f"/docs/{name}", name, NOW),
            )
    conn.close()

    responses = {"results": [result("a.pdf", 0.9), result("b.pdf", 0.5)]}
    calls = []

    def fake_search(settings, conn, query, limit, threshold):
        calls.append((query, limit, threshold))
        return responses["results"]

    monkeypatch.setattr(common, "load_settings", lambda: settings)
    monkeypatch.setattr(search, "run_search", fake_search)

    def fake_index(settings, conn):
        calls.append("index")
        return responses.get("report", IndexReport(added=1))

    monkeypatch.setattr(sources, "run_index", fake_index)
    return responses, calls


def result(name, score):
    return {"filename": name, "source_path": f"/docs/{name}", "score": score, "doc_kind": "text"}


def run(*args, input=None):
    return CliRunner().invoke(cli.app, list(args), input=input)


def saved(*search):
    run("search", *search)
    return run("folder", "save", "--all")


def test_search_does_not_create_folder(environment):
    output = run("search", "Ekonomija")
    assert output.exit_code == 0, output.output
    assert "/folder save" not in output.output
    assert "Sačuvaj kao folder" not in output.output
    assert "No saved folders" in run("folder", "list").output


def test_folder_save_lists_unsaved_session_searches(environment):
    responses, _ = environment
    run("search", "Ekonomija")
    responses["results"] = [result("c.pdf", 0.7)]
    run("search", "Mreze", "--limit", "5")

    output = run("folder", "save", input="2\n\n")
    assert output.exit_code == 0, output.output
    assert "1. Ekonomija  (2 files)" in output.output
    assert "2. Mreze  (1 file, limit 5)" in output.output
    assert "Folder saved: Mreze (1 file)" in output.output

    shown = run("folder", "show", "Mreze").output
    assert "c.pdf" in shown
    assert "Limit: 5" in shown

    remaining = run("folder", "save", input="\n").output
    assert "1. Ekonomija" in remaining
    assert "Mreze" not in remaining.split("Searches from this session")[1]
    assert "Folder not saved" in remaining


def test_folder_save_with_custom_name(environment):
    run("search", "Ekonomija")
    output = run("folder", "save", input="1\nn\nEko 2025\n")
    assert "Keep the current name 'Ekonomija'?" in output.output
    assert "New folder name" in output.output
    assert "Folder saved: Eko 2025 (2 files)" in output.output


def test_folder_save_keeps_query_as_name(environment):
    run("search", "Ekonomija")
    output = run("folder", "save", input="1\ny\n")
    assert "New folder name" not in output.output
    assert "Folder saved: Ekonomija (2 files)" in output.output


def test_folder_save_takes_no_arguments(environment):
    run("search", "Ekonomija")
    output = run("folder", "save", "X")
    assert output.exit_code != 0


def test_folder_save_without_searches(environment):
    output = run("folder", "save")
    assert output.exit_code == 0
    assert "There are no searches from this session" in output.output


def test_folder_save_skips_searches_without_results(environment):
    responses, _ = environment
    responses["results"] = []
    run("search", "Recepti")
    output = run("folder", "save")
    assert "There are no searches from this session" in output.output


def test_folder_save_rejects_invalid_choice(environment):
    run("search", "Ekonomija")
    output = run("folder", "save", input="7\n")
    assert output.exit_code == 1
    assert "Invalid choice" in output.output


def test_repeated_search_is_listed_once(environment):
    run("search", "Ekonomija")
    run("search", "Ekonomija")
    output = run("folder", "save", input="\n").output
    assert output.count("Ekonomija  (") == 1


def test_existing_folder_is_replaced_only_after_confirmation(environment):
    responses, _ = environment
    saved("Ekonomija")
    responses["results"] = [result("c.pdf", 0.7)]
    run("search", "Ekonomija")

    declined = run("folder", "save", input="1\n\nn\n\n")
    assert "Folder not saved" in declined.output
    assert "a.pdf" in run("folder", "show", "Ekonomija").output

    renamed = run("folder", "save", input="1\n\nn\nEkonomija nova\n")
    assert "Folder saved: Ekonomija nova (1 file)" in renamed.output

    run("search", "Ekonomija", "--limit", "3")
    accepted = run("folder", "save", input="1\n\ny\n")
    assert "Folder saved: Ekonomija" in accepted.output
    shown = run("folder", "show", "Ekonomija").output
    assert "c.pdf" in shown
    assert "a.pdf" not in shown


@pytest.mark.parametrize(
    ("count", "text"),
    [
        (1, "1 file"),
        (2, "2 files"),
        (21, "21 files"),
        (0, "0 files"),
    ],
)
def test_files_text_uses_correct_plural(count, text):
    assert common.files_text(count) == text


def test_folder_update_shows_diff_and_asks(environment):
    responses, calls = environment
    saved("Ekonomija", "--limit", "5", "--threshold", "0.2")
    responses["results"] = [result("a.pdf", 0.9), result("c.pdf", 0.6)]

    declined = run("folder", "update", "Ekonomija", input="n\n")
    assert "+ c.pdf" in declined.output
    assert "− b.pdf" in declined.output
    assert "Changes were not applied" in declined.output
    assert calls[-1] == ("Ekonomija", 5, 0.2)
    assert "b.pdf" in run("folder", "show", "Ekonomija").output

    accepted = run("folder", "update", "Ekonomija", input="\n")
    assert "Folder updated" in accepted.output
    shown = run("folder", "show", "Ekonomija").output
    assert "c.pdf" in shown
    assert "b.pdf" not in shown


def test_folder_update_without_changes(environment):
    saved("Ekonomija")
    output = run("folder", "update", "Ekonomija")
    assert "No changes" in output.output


def test_folder_update_all(environment):
    saved("Ekonomija")
    saved("Mreze")
    output = run("folder", "update", "--all")
    assert output.output.count("No changes") == 2


def test_folder_update_requires_target(environment):
    output = run("folder", "update")
    assert output.exit_code == 1
    assert "--all" in output.output


def test_folder_list_rename_exclude_remove(environment):
    saved("Ekonomija")

    listed = run("folder", "list").output
    assert "Ekonomija" in listed
    assert "Files: 2" in listed

    renamed = run("folder", "rename", "Ekonomija", input="Eko novo\n")
    assert renamed.exit_code == 0, renamed.output
    assert "Enter a new name" in renamed.output
    assert "Folder renamed" in renamed.output
    assert "Old name: Ekonomija" in renamed.output
    assert "New name: Eko novo" in renamed.output
    assert "File excluded" in run("folder", "exclude", "Eko novo", "b.pdf").output
    assert "b.pdf" not in run("folder", "show", "Eko", "novo").output

    assert "Folder deleted" in run("folder", "remove", "Eko", "novo").output
    missing = run("folder", "show", "Eko", "novo")
    assert missing.exit_code == 1
    assert "Folder does not exist" in missing.output


def completions(text):
    from prompt_toolkit.document import Document

    from dirseek.shell import SlashCompleter, command_entries, command_options

    root = typer.main.get_command(cli.app)
    completer = SlashCompleter(
        command_entries(root),
        list,
        command_options(root),
        lambda: {"Računarske mreže": ["a.pdf", "Moj fajl.pdf"], "Ekonomija": ["b.pdf"]},
    )
    return [item.text for item in completer.get_completions(Document(text), None)]


def test_completer_suggests_folder_subcommands():
    assert "/folder save" in completions("/folder s")


def test_completer_suggests_folder_names():
    assert completions("/folder show Rač") == ["/folder show 'Računarske mreže'"]
    assert completions("/folder update E") == ["/folder update Ekonomija"]


def test_completer_suggests_files_for_exclude():
    assert completions("/folder exclude 'Računarske mreže' M") == [
        "/folder exclude 'Računarske mreže' 'Moj fajl.pdf'"
    ]
    assert completions("/folder exclude Ekonomija ") == ["/folder exclude Ekonomija b.pdf"]
    assert completions("/folder rename Rač") == ["/folder rename 'Računarske mreže'"]


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        ("\r", 0),
        ("\x1b[B\r", 1),
        ("\x1b[B\x1b[B\r", 0),
        ("\x1b[A\r", 1),
        ("\x1b", None),
    ],
)
def test_select_option_uses_arrow_keys(keys, expected):
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    from dirseek.shell import select_option

    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        pipe.send_text(keys)
        assert select_option("Choose:", ["Ekonomija", "Mreze"]) == expected


def test_folder_rename_unknown_folder_fails_before_prompt(environment):
    output = run("folder", "rename", "Nema")
    assert output.exit_code == 1
    assert "Folder does not exist" in output.output
    assert "Enter a new name" not in output.output


def test_folder_rename_to_existing_name_fails(environment):
    saved("Ekonomija")
    saved("Mreze")
    output = run("folder", "rename", "Ekonomija", input="Mreze\n")
    assert output.exit_code == 1
    assert "Folder already exists: Mreze" in output.output


def test_folder_rename_to_same_name(environment):
    saved("Ekonomija")
    output = run("folder", "rename", "Ekonomija", input="Ekonomija\n")
    assert "nothing was changed" in output.output


def test_folder_remove_all_asks_for_confirmation(environment):
    saved("Ekonomija")
    saved("Mreze")

    declined = run("folder", "remove", "--all", input="n\n")
    assert "Delete all folders? [y/N]" in declined.output
    assert "Folders were not deleted" in declined.output
    assert "Files: 2" in run("folder", "list").output

    accepted = run("folder", "remove", "--all", input="y\n")
    assert "Folders deleted: 2" in accepted.output
    assert "No saved folders" in run("folder", "list").output


def test_folder_remove_all_without_folders(environment):
    assert "No saved folders" in run("folder", "remove", "--all").output


def test_folder_remove_requires_target(environment):
    output = run("folder", "remove")
    assert output.exit_code == 1
    assert "--all" in output.output


def test_folder_save_all_saves_every_unsaved_search(environment):
    responses, _ = environment
    saved("Mreze")
    run("search", "Ekonomija")
    responses["results"] = []
    run("search", "Recepti")
    responses["results"] = [result("c.pdf", 0.7)]
    run("search", "Programiranje")

    output = run("folder", "save", "--all")
    assert output.exit_code == 0, output.output
    assert "Folder saved: Ekonomija (2 files)" in output.output
    assert "Folder saved: Programiranje (1 file)" in output.output
    assert "Mreze" not in output.output
    assert "Recepti" not in output.output
    assert "There are no searches from this session" in run("folder", "save", "--all").output


def test_folder_hints_show_arguments():
    from dirseek.shell import command_entries

    subs = command_entries(typer.main.get_command(cli.app))["folder"][3]
    assert subs["rename"][2] == "<name>"
    assert subs["update"][2] == "[name]"
    assert subs["save"][2] == ""


def test_enter_submits_argless_subcommand_with_flag():
    from dirseek.shell import _is_complete_without_arguments, command_entries

    entries = command_entries(typer.main.get_command(cli.app))
    assert _is_complete_without_arguments("/folder save --all", entries)
    assert _is_complete_without_arguments("/folder save", entries)
    assert not _is_complete_without_arguments("/folder rename", entries)
    assert _is_complete_without_arguments("/folder remove Ekonomija", entries)
    assert _is_complete_without_arguments("/folder update 'Računarske mreže'", entries)
    assert _is_complete_without_arguments("/folder rename Ekonomija", entries)


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        ("/folder remove Ek", "/folder remove Ekonomija"),
        ("/folder update Rač", "/folder update 'Računarske mreže'"),
        ("/folder rename Ek", "/folder rename Ekonomija"),
    ],
)
def test_tab_then_enter_submits_folder_command(monkeypatch, keys, expected):

    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    from dirseek import shell

    monkeypatch.setattr(shell.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(shell, "echo_command", lambda text: None)
    root = typer.main.get_command(cli.app)

    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        read = shell.make_reader(
            root, list, lambda: {"Ekonomija": ["a.pdf"], "Računarske mreže": []}
        )
        try:
            submitted = type_keys(pipe, read, [keys, "\t", "\r"])
        except KeyboardInterrupt:
            pytest.fail("Enter did not submit the command after Tab completion")
        assert submitted == expected


def test_folder_update_indexes_before_searching(environment):
    _, calls = environment
    saved("Ekonomija")
    calls.clear()

    output = run("folder", "update", "Ekonomija")

    assert output.exit_code == 0, output.output
    assert calls[0] == "index"
    assert calls[1][0] == "Ekonomija"
    assert "Indexing finished: added 1, updated 0, removed 0" in output.output


def test_folder_update_all_indexes_once(environment):
    _, calls = environment
    saved("Ekonomija")
    saved("Mreze")
    calls.clear()

    run("folder", "update", "--all")

    assert calls.count("index") == 1
    assert calls[0] == "index"
    assert len(calls) == 3


def test_folder_update_unknown_folder_does_not_index(environment):
    _, calls = environment
    output = run("folder", "update", "Nema")
    assert output.exit_code == 1
    assert "index" not in calls


def test_folder_update_without_sources_still_searches(environment):
    responses, calls = environment
    saved("Ekonomija")
    responses["report"] = None
    calls.clear()

    output = run("folder", "update", "Ekonomija")

    assert "indexing skipped" in output.output
    assert "No changes" in output.output


def test_folder_update_warns_about_incomplete_index(environment):
    responses, _ = environment
    saved("Ekonomija")
    responses["report"] = IndexReport(scan_errors=["x"])

    output = run("folder", "update", "Ekonomija")

    assert "indexing is incomplete (1 errors)" in output.output
    assert "No changes" in output.output


def test_index_reuses_session_engine(monkeypatch, tmp_path):
    settings = Settings(
        config_dir=tmp_path / "config",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
    )
    conn = init_db(settings.db_path)
    with conn:
        conn.execute("INSERT INTO sources (root_path, created_at) VALUES (?, ?)", (str(tmp_path), NOW))
    engine = object()
    used = []
    monkeypatch.setattr(session.current, "engine", engine)
    monkeypatch.setattr(models, "load_embedding_engine", lambda *_: pytest.fail("model loaded again"))
    monkeypatch.setattr(
        sources, "index_all", lambda conn, settings, **kwargs: used.append(kwargs["engine"]) or IndexReport()
    )

    report = sources.run_index(settings, conn)
    conn.close()

    assert used == [engine]
    assert report == IndexReport()


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        ("\x1b[B\x1b[B\r", []),
        ("\r\x1b[B\x1b[B\r", [0]),
        ("\r\x1b[B\r\x1b[B\r", [0, 1]),
        ("\r\r\x1b[B\x1b[B\r", []),
        ("\x1b[A\r", []),
        ("\x1b[B\r\x1b[A\x1b[A\r", [1]),
        ("\r\x1b", None),
    ],
)
def test_select_files_toggles_with_enter_and_confirms_with_button(keys, expected):
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    from dirseek.shell import select_files

    items = [("b.txt", "12 KB", "/x/b.txt", "porezi " * 40), ("c.txt", "", "/x/c.txt", "")]
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        pipe.send_text(keys)
        assert select_files("Qwen suggests 2 files", items) == expected


@pytest.mark.parametrize(("downs", "visible", "hidden_above"), [(0, "file0.txt", False), (7, "file7.txt", True)])
def test_select_files_scrolls_and_keeps_confirm_visible(monkeypatch, downs, visible, hidden_above):
    from dirseek import shell

    items = [(f"file{i}.txt", "1 KB", f"/x/file{i}.txt", "preview") for i in range(9)]

    screen, _ = picker_screen(monkeypatch, (90, 20), "\x1b[B" * downs + "\x1b", lambda: shell.select_files("Qwen suggests 9 files", items))
    assert len(screen.splitlines()) <= 20
    assert "[Confirm]" in screen
    assert f"❯ ○ {visible}" in screen
    assert ("↑" in screen.split("\n")[1]) is hidden_above
    assert "more" in screen


@pytest.mark.parametrize(("downs", "expected"), [(0, 0), (30, 30), (39, 39)])
def test_select_option_scrolls_long_lists(monkeypatch, downs, expected):
    from dirseek import shell

    options = [f"Pretraga {i} " + "x" * 80 for i in range(40)]

    screen, chosen = picker_screen(monkeypatch, (60, 15), "\x1b[B" * downs + "\r", lambda: shell.select_option("Choose a search", options))
    assert chosen == expected
    assert len(screen.splitlines()) <= 15
    assert f"❯ Pretraga {expected} " in screen
    assert max(len(line) for line in screen.splitlines()[:-1]) <= 60


def test_search_results_print_every_document(capsys):
    results = [
        {"filename": f"doc{i}.txt", "source_path": f"/x/doc{i}.txt", "score": 0.5, "doc_kind": "text"}
        for i in range(15)
    ]

    search.print_results("ekonomija", results)

    output = capsys.readouterr().out
    assert "Documents found: 15" in output
    assert all(f"{i + 1}. doc{i}.txt" in output for i in range(15))
