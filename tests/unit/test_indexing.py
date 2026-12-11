import dataclasses
import os
import shutil

import pytest

from dirseek.db import init_db
from dirseek.indexer.indexing import index_all
from dirseek.settings import Settings
from dirseek.sources import add_source, remove_source


@pytest.fixture
def settings(tmp_path):
    return Settings(
        config_dir=tmp_path / "cfg", data_dir=tmp_path / "data", cache_dir=tmp_path / "cache"
    )


@pytest.fixture
def conn(tmp_path):
    connection = init_db(tmp_path / "db" / "dirseek.db")
    yield connection
    connection.close()


@pytest.fixture
def source(tmp_path, conn):
    path = tmp_path / "izvor"
    path.mkdir()
    path = path.resolve()
    add_source(conn, path)
    return path


def _docs(conn):
    rows = conn.execute("SELECT * FROM documents ORDER BY source_path").fetchall()
    return {row["filename"]: row for row in rows}


def _count(conn):
    return conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]


def test_first_index_adds_documents(conn, settings, source):
    (source / "a.txt").write_text("tekst o mrežama", encoding="utf-8")
    (source / "b.md").write_text("# Naslov", encoding="utf-8")
    (source / "prazan.txt").write_text("", encoding="utf-8")
    report = index_all(conn, settings)
    assert report.added == 3
    assert report.skipped == [(source / "prazan.txt", "no_text")]
    docs = _docs(conn)
    assert docs["a.txt"]["status"] == "indexed"
    assert docs["a.txt"]["extension"] == ".txt"
    assert docs["prazan.txt"]["status"] == "skipped"
    assert docs["prazan.txt"]["skip_reason"] == "no_text"


def test_reindex_without_changes_is_idempotent(conn, settings, source):
    (source / "a.txt").write_text("tekst", encoding="utf-8")
    (source / "prazan.txt").write_text("", encoding="utf-8")
    index_all(conn, settings)
    before = {name: row["indexed_at"] for name, row in _docs(conn).items()}
    report = index_all(conn, settings)
    assert (report.added, report.updated, report.removed) == (0, 0, 0)
    assert report.unchanged == 2
    assert report.skipped == []
    assert {name: row["indexed_at"] for name, row in _docs(conn).items()} == before
    assert _count(conn) == 2


def test_mtime_change_updates_document_and_keeps_id(conn, settings, source):
    path = source / "a.txt"
    path.write_text("tekst", encoding="utf-8")
    index_all(conn, settings)
    old_id = _docs(conn)["a.txt"]["id"]
    info = path.stat()
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 10**9))
    report = index_all(conn, settings)
    assert (report.added, report.updated) == (0, 1)
    assert _docs(conn)["a.txt"]["id"] == old_id
    assert _docs(conn)["a.txt"]["mtime_ns"] == info.st_mtime_ns + 10**9


def test_size_change_updates_document(conn, settings, source):
    path = source / "a.txt"
    path.write_text("kratko", encoding="utf-8")
    index_all(conn, settings)
    path.write_text("mnogo duži tekst", encoding="utf-8")
    report = index_all(conn, settings)
    assert report.updated == 1
    assert _docs(conn)["a.txt"]["size_bytes"] == len("mnogo duži tekst".encode())


def test_deleted_file_is_removed_after_complete_scan(conn, settings, source):
    (source / "a.txt").write_text("a", encoding="utf-8")
    (source / "b.txt").write_text("b", encoding="utf-8")
    index_all(conn, settings)
    (source / "b.txt").unlink()
    report = index_all(conn, settings)
    assert report.removed == 1
    assert list(_docs(conn)) == ["a.txt"]


def test_incomplete_scan_does_not_remove_documents(conn, settings, source):
    (source / "a.txt").write_text("a", encoding="utf-8")
    index_all(conn, settings)
    shutil.rmtree(source)
    report = index_all(conn, settings)
    assert report.removed == 0
    assert report.incomplete_sources == [source]
    assert report.scan_errors
    assert _count(conn) == 1


def test_skipped_document_is_not_reprocessed_when_unchanged(conn, settings, source):
    (source / "prazan.txt").write_text("", encoding="utf-8")
    index_all(conn, settings)
    report = index_all(conn, settings)
    assert report.unchanged == 1
    assert report.skipped == []


def test_limit_skip_is_reevaluated_when_limits_change(conn, settings, source):
    (source / "velik.txt").write_bytes(b"a" * (1024 * 1024 + 10))
    strict = dataclasses.replace(settings, max_file_size_mb=1)
    report = index_all(conn, strict)
    assert report.skipped == [(source / "velik.txt", "too_large")]
    assert _docs(conn)["velik.txt"]["status"] == "skipped"

    relaxed = dataclasses.replace(settings, max_file_size_mb=5)
    report = index_all(conn, relaxed)
    assert report.updated == 1
    assert _docs(conn)["velik.txt"]["status"] == "indexed"
    assert _docs(conn)["velik.txt"]["skip_reason"] is None


def test_corrupt_pdf_does_not_stop_indexing(conn, settings, source):
    (source / "los.pdf").write_bytes(b"%PDF-1.7\nnije pravi pdf")
    (source / "dobar.txt").write_text("dobar tekst", encoding="utf-8")
    report = index_all(conn, settings)
    assert report.added == 2
    docs = _docs(conn)
    assert docs["los.pdf"]["status"] == "skipped"
    assert docs["dobar.txt"]["status"] == "indexed"


def test_excluded_directories_are_not_indexed(conn, settings, source):
    (source / "izuzeto").mkdir()
    (source / "izuzeto" / "x.txt").write_text("x", encoding="utf-8")
    (source / "a.txt").write_text("a", encoding="utf-8")
    index_all(conn, settings, excluded=[source / "izuzeto"])
    assert list(_docs(conn)) == ["a.txt"]


def test_application_directories_are_never_indexed(conn, settings, source):
    inside = dataclasses.replace(settings, config_dir=source / "cfg")
    (source / "cfg").mkdir()
    (source / "cfg" / "x.txt").write_text("x", encoding="utf-8")
    (source / "a.txt").write_text("a", encoding="utf-8")
    index_all(conn, inside)
    assert list(_docs(conn)) == ["a.txt"]


def test_removing_source_removes_its_documents(conn, settings, source):
    (source / "a.txt").write_text("a", encoding="utf-8")
    index_all(conn, settings)
    assert _count(conn) == 1
    remove_source(conn, source)
    assert _count(conn) == 0
    assert (source / "a.txt").exists()


def test_unreadable_subdirectory_does_not_block_cleanup(conn, settings, source):
    (source / "a.txt").write_text("a", encoding="utf-8")
    (source / "zakljucano").mkdir()
    (source / "zakljucano" / "b.txt").write_text("b", encoding="utf-8")
    index_all(conn, settings)

    (source / "a.txt").unlink()
    (source / "zakljucano").chmod(0)
    try:
        report = index_all(conn, settings)
    finally:
        (source / "zakljucano").chmod(0o700)

    assert report.incomplete_sources == [source]
    assert report.removed == 1
    assert list(_docs(conn)) == ["b.txt"]
