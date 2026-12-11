import os

import pytest

from dirseek.indexer.scanner import SourceError, scan_source, validate_source


def _names(result):
    return [item.path.name for item in result.files]


def test_scan_finds_supported_files_recursively(tmp_path):
    (tmp_path / "podfolder").mkdir()
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "b.PDF").write_bytes(b"x")
    (tmp_path / "podfolder" / "c.md").write_text("c")
    (tmp_path / "slika.png").write_bytes(b"x")
    (tmp_path / "d.docx").write_bytes(b"x")
    result = scan_source(tmp_path)
    assert result.complete
    assert sorted(_names(result)) == ["a.txt", "b.PDF", "c.md", "d.docx"]


def test_scan_result_is_sorted_by_path(tmp_path):
    for name in ("c.txt", "a.txt", "b.txt"):
        (tmp_path / name).write_text(name)
    assert _names(scan_source(tmp_path)) == ["a.txt", "b.txt", "c.txt"]


def test_scan_records_size_and_mtime(tmp_path):
    path = tmp_path / "a.txt"
    path.write_bytes(b"12345")
    (item,) = scan_source(tmp_path).files
    info = path.stat()
    assert item.size_bytes == 5
    assert item.mtime_ns == info.st_mtime_ns


def test_scan_empty_directory(tmp_path):
    result = scan_source(tmp_path)
    assert result.files == []
    assert result.complete


def test_scan_does_not_follow_symlinked_directories(tmp_path):
    outside = tmp_path / "vani"
    source = tmp_path / "izvor"
    outside.mkdir()
    source.mkdir()
    (outside / "tajna.txt").write_text("tajna")
    (source / "link").symlink_to(outside, target_is_directory=True)
    assert scan_source(source).files == []


def test_scan_skips_symlinked_files(tmp_path):
    source = tmp_path / "izvor"
    source.mkdir()
    real = tmp_path / "stvarni.txt"
    real.write_text("x")
    (source / "link.txt").symlink_to(real)
    assert scan_source(source).files == []


def test_scan_skips_excluded_directories(tmp_path):
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "baza.txt").write_text("x")
    (tmp_path / "a.txt").write_text("a")
    result = scan_source(tmp_path, excluded=[tmp_path / "app"])
    assert _names(result) == ["a.txt"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root zaobilazi dozvole")
def test_scan_reports_unreadable_directory(tmp_path):
    locked = tmp_path / "zakljucano"
    locked.mkdir()
    (locked / "a.txt").write_text("a")
    (tmp_path / "b.txt").write_text("b")
    locked.chmod(0)
    try:
        result = scan_source(tmp_path)
    finally:
        locked.chmod(0o700)
    assert not result.complete
    assert len(result.errors) == 1
    assert _names(result) == ["b.txt"]


def test_validate_source_returns_resolved_directory(tmp_path):
    real = tmp_path / "pravi"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    assert validate_source(link) == real.resolve()


def test_validate_source_rejects_missing_path(tmp_path):
    with pytest.raises(SourceError):
        validate_source(tmp_path / "nema")


def test_validate_source_rejects_file(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("a")
    with pytest.raises(SourceError):
        validate_source(path)


@pytest.mark.parametrize("path", ["/", "/proc", "/sys", "/dev"])
def test_validate_source_rejects_system_directories(path):
    with pytest.raises(SourceError):
        validate_source(path)


def test_validate_source_rejects_protected_directories(tmp_path):
    protected = tmp_path / "app"
    (protected / "podatci").mkdir(parents=True)
    with pytest.raises(SourceError):
        validate_source(protected, [protected])
    with pytest.raises(SourceError):
        validate_source(protected / "podatci", [protected])


def test_validate_source_allows_parent_of_protected_directory(tmp_path):
    protected = tmp_path / "app"
    protected.mkdir()
    assert validate_source(tmp_path, [protected]) == tmp_path.resolve()
