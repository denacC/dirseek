import os
from pathlib import Path

import pytest
import typer
from typing_keys import type_keys

from dirseek import apps


def desktop(directory: Path, name: str, text: str) -> Path:
    path = directory / "applications" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def system(tmp_path, monkeypatch):
    local = tmp_path / "home" / ".local" / "share"
    shared = tmp_path / "usr" / "share"
    flat = tmp_path / "flatpak" / "exports" / "share"
    binary = tmp_path / "bin"
    opt = tmp_path / "opt" / "brave"
    binary.mkdir()
    opt.mkdir(parents=True)
    program = opt / "brave-browser"
    program.write_text("#!/bin/sh\n")
    program.chmod(0o755)
    (binary / "brave-browser-stable").symlink_to(program)
    for tool in ("git", "git-shell", "gitk"):
        (binary / tool).write_text("#!/bin/sh\n")
        (binary / tool).chmod(0o755)
    (binary / "gitignore.txt").write_text("")
    flatpak_files = tmp_path / "apps" / "com.spotify.Client" / "current" / "active" / "files"
    flatpak_files.mkdir(parents=True)

    desktop(shared, "brave-browser.desktop", (
        "[Desktop Entry]\nType=Application\nName=Brave Web Browser\nGenericName=Web Browser\n"
        "GenericName[bs]=Web preglednik\nExec=brave-browser-stable %U\n"
        "[Desktop Action new-window]\nName=New Window\nExec=brave-browser-stable --new-window\n"
    ))
    desktop(shared, "com.brave.Browser.desktop", (
        "[Desktop Entry]\nType=Application\nName=Brave Web Browser\nExec=brave-browser-stable\n"
        "NoDisplay=true\n"
    ))
    desktop(shared, "calc.desktop", (
        "[Desktop Entry]\nType=Application\nName=Calculator\nName[bs]=Kalkulator\n"
        "Comment=Računanje\nKeywords=math;digitize;\nExec=env LANG=C gnome-calculator\n"
    ))
    desktop(shared, "link.desktop", "[Desktop Entry]\nType=Link\nName=Web\nURL=https://x\n")
    desktop(shared, "broken.desktop", "nije desktop fajl")
    desktop(shared, "notes.desktop", "[Desktop Entry]\nName=Bilješke\nExec=notes\n")
    desktop(local, "notes.desktop", "[Desktop Entry]\nName=Moje bilješke\nExec=notes\n")
    desktop(flat, "com.spotify.Client.desktop", (
        "[Desktop Entry]\nType=Application\nName=Spotify\nGenericName=Music Player\n"
        "Exec=/usr/bin/flatpak run --branch=stable --command=spotify com.spotify.Client %U\n"
        "X-Flatpak=com.spotify.Client\n"
    ))

    monkeypatch.setattr(apps.Path, "home", classmethod(lambda cls: tmp_path / "home"))
    monkeypatch.setattr(apps, "EXTRA_DATA_DIRS", (flat,))
    monkeypatch.setattr(apps, "FLATPAK_ROOTS", (tmp_path / "apps",))
    monkeypatch.setattr(apps, "package_size", lambda program: None)
    monkeypatch.setenv("XDG_DATA_HOME", str(local))
    monkeypatch.setenv("XDG_DATA_DIRS", str(shared))
    monkeypatch.setenv("PATH", str(binary))
    return {"local": local, "shared": shared, "flat": flat, "program": program, "files": flatpak_files}


def test_data_dirs_follow_xdg_and_add_flatpak_exports(system):
    assert apps.data_dirs() == [system["local"], system["shared"], system["flat"]]


def test_list_apps_reads_visible_applications_only(system):
    installed = apps.list_apps()

    assert [(app.name, app.kind) for app in installed] == [
        ("Brave Web Browser", "System"),
        ("Calculator", "System"),
        ("Moje bilješke", "Local"),
        ("Spotify", "Flatpak"),
    ]
    brave, calculator, _, spotify = installed
    assert brave.description == "Web Browser"
    assert "Web preglednik" in brave.keywords
    assert brave.command == ("brave-browser-stable",)
    assert "Kalkulator" in calculator.names
    assert calculator.command == ("gnome-calculator",)
    assert calculator.keywords == ("math", "digitize", "Računanje")
    assert spotify.flatpak_id == "com.spotify.Client"


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("brave %U", ("brave",)),
        ("env A=1 B=2 /opt/x/run --flag %F", ("/opt/x/run", "--flag")),
        ('"/opt/My App/run" %u', ("/opt/My App/run",)),
        ('broken "quote', ("broken", '"quote')),
    ],
)
def test_parse_command_drops_field_codes_and_environment(line, expected):
    assert apps.parse_command(line) == expected


def test_matching_orders_by_name_then_keywords_without_diacritics(system):
    installed = apps.list_apps()
    names = lambda query: [app.name for app in apps.matching(installed, query)]

    assert names("brav") == ["Brave Web Browser"]
    assert names("BROWSER") == ["Brave Web Browser"]
    assert names("kalk") == ["Calculator"]
    assert names("biljeske") == ["Moje bilješke"]
    assert names("preglednik") == ["Brave Web Browser"]
    assert names("git") == []
    assert names("") == [app.name for app in installed]
    assert apps.rank(installed[0], "brave web browser") == 0
    assert apps.rank(installed[0], "web") == 2
    assert apps.rank(installed[0], "rowse") == 3


def test_resolve_follows_symlink_to_installed_program(system):
    brave = apps.list_apps()[0]

    location = apps.resolve(brave)

    assert location.program == system["program"]
    assert location.folder == system["program"].parent


def test_resolve_flatpak_uses_application_folder(system):
    spotify = apps.list_apps()[-1]

    location = apps.resolve(spotify)

    assert location.program is None
    assert location.folder == system["files"]


def test_resolve_missing_program_has_no_folder(system):
    calculator = apps.list_apps()[1]

    location = apps.resolve(calculator)

    assert (location.program, location.folder) == (None, None)


def test_locate_falls_back_to_programs_without_shortcut(system):
    found, total = apps.locate("git")

    assert total == 3
    assert [location.app.name for location in found] == ["git", "gitk", "git-shell"]
    assert found[0].app.kind == "Program"
    assert found[0].folder == Path(os.environ["PATH"])


def test_locate_limits_results_and_ignores_empty_query(system):
    found, total = apps.locate("r", limit=1)

    assert total == 2
    assert len(found) == 1
    assert apps.locate("  ") == ([], 0)


def test_suggestions_catch_typos(system):
    installed = apps.list_apps()

    assert apps.suggestions(installed, "brvae") == ["Brave Web Browser"]
    assert apps.suggestions(installed, "spotfy") == ["Spotify"]
    assert apps.suggestions(installed, "xyzzq") == []


def app_completions(text, installed):
    from prompt_toolkit.document import Document

    from dirseek import cli
    from dirseek.shell import SlashCompleter, command_entries, command_options

    root = typer.main.get_command(cli.app)
    completer = SlashCompleter(command_entries(root), list, command_options(root), dict, lambda: installed)
    return [(item.text, item.display_meta_text) for item in completer.get_completions(Document(text), None)]


def test_locate_menu_lists_and_filters_installed_apps(system):
    installed = apps.list_apps()
    quoted = apps.App("Bob's App", "", "Local", ("bob",), ("Bob's App",), ())

    assert app_completions("/locate ", installed) == [
        ("/locate Brave Web Browser", "Web Browser · System"),
        ("/locate Calculator", "Računanje · System"),
        ("/locate Moje bilješke", "Local"),
        ("/locate Spotify", "Music Player · Flatpak"),
    ]
    assert app_completions("/locate brav", installed) == [
        ("/locate Brave Web Browser", "Web Browser · System")
    ]
    assert app_completions("/locate Spotify", installed) == []
    assert app_completions("/locate bob", [quoted]) == [("/locate 'Bob'\"'\"'s App'", "Local")]
    assert app_completions("/loc", installed)[0][0] == "/locate"


@pytest.fixture
def cli_system(system, monkeypatch):
    from dirseek import cli
    return cli


def test_locate_command_shows_paths(cli_system, system):
    from typer.testing import CliRunner

    result = CliRunner().invoke(cli_system.app, ["locate", "brave", "web"])

    assert result.exit_code == 0
    assert "1. Brave Web Browser  10 B\n" in result.output
    assert "(" not in result.output
    assert f"Program:  {system['program']}" in result.output
    assert f"Folder:   {system['program'].parent}" in result.output
    assert "Komanda" not in result.output
    assert "Prečica" not in result.output
    assert "Klik na putanju" not in result.output


def test_locate_command_suggests_close_names(cli_system):
    from typer.testing import CliRunner

    result = CliRunner().invoke(cli_system.app, ["locate", "spotfy"])

    assert result.exit_code == 0
    assert 'Application "spotfy" not found.' in result.output
    assert "Did you mean: Spotify?" in result.output


def _links(rows):
    return {
        row.plain.split()[0]: {span.style.link for span in row.spans if hasattr(span.style, "link")}
        for row in rows
        if row.plain.strip()
    }


def test_location_links_once_when_program_sits_in_install_folder(cli_system, system):
    location = apps.resolve(apps.list_apps()[0])

    links = _links(cli_system.locate._location_rows(1, location))

    assert links["Program:"] == set()
    assert links["Folder:"] == {system["program"].parent.as_uri()}
    assert set(links) == {"1.", "Program:", "Folder:"}


def test_program_in_bin_links_to_bin_and_folder_to_install_root(cli_system, tmp_path):
    root = tmp_path / "idea-IU-262"
    (root / "bin").mkdir(parents=True)
    program = root / "bin" / "idea"
    app = apps.App("IntelliJ IDEA", "", "Local", (str(program),), ("IntelliJ IDEA",), ())
    location = apps.AppLocation(app, program, apps.install_folder(program))

    links = _links(cli_system.locate._location_rows(1, location))

    assert location.folder == root
    assert links["Program:"] == {(root / "bin").as_uri()}
    assert links["Folder:"] == {root.as_uri()}


@pytest.mark.parametrize(
    ("program", "folder"),
    [
        ("/opt/idea/bin/idea", "/opt/idea"),
        ("/usr/bin/git", "/usr/bin"),
        ("/usr/local/bin/tool", "/usr/local/bin"),
        ("/opt/brave.com/brave/brave-browser", "/opt/brave.com/brave"),
    ],
)
def test_install_folder_skips_private_bin_but_not_system_bin(program, folder):
    assert apps.install_folder(Path(program)) == Path(folder)


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        (["/locate Brav", "\t", "\r"], "/locate Brave Web Browser"),
        (["/locate ", "\t", "\t", "\r"], "/locate Calculator"),
        (["/locate brav", "\r"], "/locate brav"),
    ],
)
def test_tab_picks_app_from_menu_and_enter_submits(system, monkeypatch, keys, expected):

    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    from dirseek import cli, shell

    monkeypatch.setattr(shell.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(shell, "echo_command", lambda text: None)
    root = typer.main.get_command(cli.app)
    installed = apps.list_apps()

    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        read = shell.make_reader(root, list, dict, lambda: installed)
        try:
            submitted = type_keys(pipe, read, keys)
        except KeyboardInterrupt:
            pytest.fail("Enter did not submit the command")
        assert submitted == expected


def test_locate_menu_shortens_long_names_but_inserts_full_name(system):
    from prompt_toolkit.document import Document

    from dirseek import cli
    from dirseek.shell import APP_NAME_WIDTH, SlashCompleter, command_entries, command_options

    name = "OpenJDK 25 for x86_64 Monitoring & Management Console"
    long_app = apps.App(name, "", "System", ("jconsole",), (name,), ())
    root = typer.main.get_command(cli.app)
    completer = SlashCompleter(command_entries(root), list, command_options(root), dict, lambda: [long_app])

    [item] = completer.get_completions(Document("/locate open"), None)

    assert len(item.display_text) == APP_NAME_WIDTH
    assert item.display_text.endswith("…")
    assert item.text == f"/locate {name}"


@pytest.mark.parametrize(
    ("size", "text"),
    [(0, "0 B"), (999, "999 B"), (12_345, "12 KB"), (3_456_789, "3.5 MB"), (4_620_000_000, "4.62 GB")],
)
def test_format_size_uses_readable_units(size, text):
    from dirseek.theme import format_size

    assert format_size(size) == text


def test_folder_size_counts_hard_links_once_and_symlinks_not_their_target(tmp_path):
    (tmp_path / "a").write_bytes(b"x" * 100)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b").write_bytes(b"x" * 50)
    os.link(tmp_path / "a", tmp_path / "sub" / "a-link")
    (tmp_path / "link").symlink_to(tmp_path / "a")

    assert apps.folder_size(tmp_path) == 150 + len(str(tmp_path / "a"))


def test_app_size_prefers_package_then_folder(system, monkeypatch, tmp_path):
    brave, calculator, _, spotify = apps.list_apps()
    (system["files"] / "lib").write_bytes(b"x" * 70)
    tool = tmp_path / "usr" / "bin" / "tool"
    tool.parent.mkdir(parents=True, exist_ok=True)
    tool.write_bytes(b"x" * 30)
    monkeypatch.setattr(apps, "SYSTEM_BIN", frozenset({tool.parent}))
    in_system_bin = apps.AppLocation(brave, tool, tool.parent)

    assert apps.app_size(apps.resolve(brave)) == 10
    assert apps.app_size(apps.resolve(spotify)) == 70
    assert apps.app_size(apps.resolve(calculator)) is None
    assert apps.app_size(in_system_bin) == 30
    monkeypatch.setattr(apps, "package_size", lambda program: 5_000_000)
    assert apps.app_size(apps.resolve(brave)) == 5_000_000
    assert apps.locate("brave")[0][0].size == 5_000_000


def test_search_results_show_file_size_in_gold(cli_system, tmp_path):
    document = tmp_path / "porez.txt"
    document.write_bytes(b"x" * 2048)
    results = [
        {"filename": "porez.txt", "source_path": str(document), "score": 0.5, "doc_kind": "text"},
        {"filename": "nema.txt", "source_path": str(tmp_path / "nema.txt"), "score": 0.4, "doc_kind": "text"},
    ]

    rows = cli_system.search.result_rows(results)

    first, missing = rows[1], rows[5]
    assert first.plain == "1. porez.txt  2 KB"
    assert [span.style for span in first.spans if first.plain[span.start : span.end] == "  2 KB"] == ["sd.value"]
    assert missing.plain == "2. nema.txt"
