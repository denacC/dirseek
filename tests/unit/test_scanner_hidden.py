from pathlib import Path

from dirseek.indexer.scanner import scan_source


def test_scanner_finds_only_supported_extensions(tmp_path: Path):
    files = [
        "skripta.pdf",
        "biljeske.txt",
        "opis.md",
        "seminarski.docx",
        "prezentacija.pptx",
        "rad.odt",
        "slajdovi.odp",
        "main.py",
        "App.java",
        "slika.png",
        "video.mp4",
    ]

    for filename in files:
        (tmp_path / filename).write_bytes(b"test")

    result = scan_source(tmp_path)

    found = {item.path.name for item in result.files}

    assert result.complete
    assert found == {
        "skripta.pdf",
        "biljeske.txt",
        "opis.md",
        "seminarski.docx",
        "prezentacija.pptx",
        "rad.odt",
        "slajdovi.odp",
    }


def test_scanner_skips_hidden_directories(tmp_path: Path):
    (tmp_path / ".cache").mkdir()
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".git").mkdir()

    (tmp_path / ".cache" / "cached.txt").write_text("cache")
    (tmp_path / ".venv" / "package.md").write_text("package")
    (tmp_path / ".git" / "history.txt").write_text("history")

    (tmp_path / "korisno.txt").write_text("korisno")

    result = scan_source(tmp_path)

    assert result.complete
    assert [item.path.name for item in result.files] == [
        "korisno.txt"
    ]


def test_scanner_finds_supported_files_in_subdirectories(
    tmp_path: Path,
):
    documents = tmp_path / "Documents"
    university = documents / "Fakultet"

    university.mkdir(parents=True)

    (documents / "rad.docx").write_bytes(b"test")
    (university / "mreze.pdf").write_bytes(b"test")

    result = scan_source(tmp_path)

    found = {item.path.name for item in result.files}

    assert result.complete
    assert found == {"rad.docx", "mreze.pdf"}


def test_scanner_accepts_uppercase_extensions(tmp_path: Path):
    (tmp_path / "SKRIPTA.PDF").write_bytes(b"test")
    (tmp_path / "BILJESKE.TXT").write_bytes(b"test")

    result = scan_source(tmp_path)

    found = {item.path.name for item in result.files}

    assert found == {"SKRIPTA.PDF", "BILJESKE.TXT"}


def test_scanner_does_not_follow_symlinks(tmp_path: Path):
    real_dir = tmp_path / "real"
    real_dir.mkdir()

    (real_dir / "dokument.txt").write_text("sadržaj")

    (tmp_path / "link").symlink_to(
        real_dir,
        target_is_directory=True,
    )
    (tmp_path / "link.txt").symlink_to(
        real_dir / "dokument.txt",
    )

    result = scan_source(tmp_path)

    assert result.complete
    assert len(result.files) == 1
    assert result.files[0].path == real_dir / "dokument.txt"


def test_scanner_respects_excluded_directories(tmp_path: Path):
    included = tmp_path / "Documents"
    excluded = tmp_path / "Downloads"

    included.mkdir()
    excluded.mkdir()

    (included / "rad.pdf").write_bytes(b"test")
    (excluded / "arhiva.pdf").write_bytes(b"test")

    result = scan_source(
        tmp_path,
        excluded=[excluded],
    )

    assert result.complete
    assert [item.path.name for item in result.files] == [
        "rad.pdf"
    ]
