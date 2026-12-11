from dirseek.indexer.ignore import is_boilerplate_file, is_default_ignored_dir
from dirseek.indexer.quality import is_word_list
from dirseek.indexer.scanner import scan_source


def _names(result, root):
    return sorted(item.path.relative_to(root).as_posix() for item in result.files)


def _touch(path, text="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_dependency_dirs_and_boilerplate_are_skipped(tmp_path):
    _touch(tmp_path / "projekat" / "README.md")
    _touch(tmp_path / "projekat" / "LICENSE.md")
    _touch(tmp_path / "projekat" / "CHANGELOG.md")
    _touch(tmp_path / "projekat" / "node_modules" / "lib" / "README.md")
    _touch(tmp_path / "projekat" / "build" / "out.txt")
    _touch(tmp_path / "projekat" / "pkg.egg-info" / "SOURCES.txt")
    _touch(tmp_path / "projekat" / "cmake-build-debug" / "log.txt")
    _touch(tmp_path / "skripta.pdf")

    assert _names(scan_source(tmp_path), tmp_path) == [
        "projekat/README.md",
        "skripta.pdf",
    ]


def test_gitignore_applies_to_its_subtree(tmp_path):
    _touch(tmp_path / "app" / ".gitignore", "generated/\n*.log.txt\n/docs/private.md\n# x\n")
    _touch(tmp_path / "app" / "generated" / "a.txt")
    _touch(tmp_path / "app" / "run.log.txt")
    _touch(tmp_path / "app" / "docs" / "private.md")
    _touch(tmp_path / "app" / "docs" / "javno.md")
    _touch(tmp_path / "other" / "run.log.txt")

    assert _names(scan_source(tmp_path), tmp_path) == [
        "app/docs/javno.md",
        "other/run.log.txt",
    ]


def test_configured_ignore_patterns(tmp_path):
    _touch(tmp_path / "Downloads" / "winlibs-gcc" / "test.txt")
    _touch(tmp_path / "Downloads" / "upute.txt")
    _touch(tmp_path / "nesto.tmp.md")

    result = scan_source(tmp_path, ignore_patterns=["Downloads/winlibs*", "*.tmp.md"])

    assert _names(result, tmp_path) == ["Downloads/upute.txt"]


def test_name_helpers():
    assert is_default_ignored_dir("node_modules")
    assert not is_default_ignored_dir("Dokumenti")
    assert is_boilerplate_file("LICENSE")
    assert is_boilerplate_file("code-of-conduct.md")
    assert not is_boilerplate_file("README.md")
    assert not is_boilerplate_file("historija.txt")


def test_word_list_detection():
    dictionary = "\n".join(f"kolač{i}" for i in range(300))
    with_some_phrases = "\n".join(
        f"kolač{i}" if i % 20 else f"kolač {i}" for i in range(300)
    )
    prose = (
        "Računarske mreže su sistemi koji povezuju računare, a TCP/IP je skup "
        "protokola za prenos podataka. U ovom poglavlju se objašnjava model. "
    ) * 20
    wall_of_words = " ".join(["planina rijeka oblak vjetar kamen šuma"] * 100)
    inventory = "\n".join(["laptop dell monitor samsung odyssey tastatura"] * 300)

    assert is_word_list(dictionary)
    assert is_word_list(with_some_phrases)
    assert not is_word_list(prose)
    assert not is_word_list(wall_of_words)
    assert not is_word_list(inventory)
    assert not is_word_list("kratka\nlista\nriječi")


def test_installed_software_dirs_are_skipped(tmp_path):
    for name in ("bin", "lib", "plugins"):
        (tmp_path / "idea" / name).mkdir(parents=True)
    (tmp_path / "idea" / "bin" / "idea").write_bytes(b"\x7fELF\x02\x01\x01")
    _touch(tmp_path / "idea" / "Install-Linux-tar.txt")
    _touch(tmp_path / "idea" / "plugins" / "readme.md")
    _touch(tmp_path / "jdk" / "bin" / "README.txt")
    _touch(tmp_path / "jdk" / "lib" / "rt.jar")
    _touch(tmp_path / "jdk" / "release.txt")
    _touch(tmp_path / "env" / "pyvenv.cfg", "home = /usr/bin")
    _touch(tmp_path / "env" / "notes.txt")
    _touch(tmp_path / "projekat" / "lib" / "notes.md")
    _touch(tmp_path / "projekat" / "bilješke.txt")

    assert _names(scan_source(tmp_path), tmp_path) == [
        "projekat/bilješke.txt",
        "projekat/lib/notes.md",
    ]


def test_bin_and_lib_without_binaries_are_scanned(tmp_path):
    (tmp_path / "moj_alat" / "bin").mkdir(parents=True)
    (tmp_path / "moj_alat" / "lib").mkdir()
    _touch(tmp_path / "moj_alat" / "uputstvo.txt")
    _touch(tmp_path / "skripte" / "bin" / "deploy.sh", "#!/bin/sh\necho ok")
    _touch(tmp_path / "skripte" / "lib" / "util.txt")

    assert _names(scan_source(tmp_path), tmp_path) == [
        "moj_alat/uputstvo.txt",
        "skripte/lib/util.txt",
    ]


def test_binaries_in_lib_subfolders_mark_software_install(tmp_path):
    for tool, binary in (
        ("alat_a", "lib/x86_64-linux-gnu/libfoo.so.1"),
        ("alat_b", "lib/python3.12/site-packages/numpy/core.cpython-312.so"),
    ):
        (tmp_path / tool / "bin").mkdir(parents=True)
        _touch(tmp_path / tool / binary)
        _touch(tmp_path / tool / "readme.txt")
    _touch(tmp_path / "projekat" / "bin" / "run.sh", "#!/bin/sh")
    _touch(tmp_path / "projekat" / "lib" / "docs" / "notes.txt")

    assert _names(scan_source(tmp_path), tmp_path) == ["projekat/lib/docs/notes.txt"]
