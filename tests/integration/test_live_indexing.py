import os
import shutil
import threading
import time

import pytest
from documents import first_result, write_document

from dirseek.db import connect
from dirseek.indexer.indexing import index_paths
from dirseek.indexer.scanner import is_indexable
from dirseek.watcher import Watcher


def indexed(settings) -> set[str]:
    with connect(settings.db_path) as conn:
        return {
            row["source_path"].split("/Documents/", 1)[1]
            for row in conn.execute("SELECT source_path FROM documents")
        }


def text_of(settings, filename: str) -> str:
    with connect(settings.db_path) as conn:
        rows = conn.execute(
            "SELECT c.chunk_text FROM chunks c JOIN documents d ON d.id = c.document_id"
            " WHERE d.filename = ?",
            (filename,),
        ).fetchall()
    return " ".join(row["chunk_text"] or "" for row in rows)


def idle(watcher) -> bool:
    return watcher.indexing is None and not watcher._pending


def eventually(condition, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.05)
    assert condition()


@pytest.fixture
def watching(workspace):
    run, settings, docs, engine = workspace
    run("index")
    watcher = Watcher(settings, engine, threading.Lock(), quiet=0.2, catch_up=False).start()
    yield run, settings, docs, watcher
    watcher.stop()


def test_new_changed_and_deleted_files_are_indexed_without_running_index(watching):
    run, settings, docs, watcher = watching

    write_document(docs / "porezi.docx", "Porez na dodanu vrijednost i fiskalna politika.")
    eventually(lambda: "porezi.docx" in indexed(settings))
    assert first_result(run("search", "fiskalna politika")) == "porezi.docx"

    (docs / "algoritmi.txt").write_text("Kvantna fizika i talasna funkcija.", encoding="utf-8")
    eventually(lambda: "Kvantna" in text_of(settings, "algoritmi.txt"))
    assert first_result(run("search", "kvantna fizika")) == "algoritmi.txt"

    (docs / "kolaci.pptx").unlink()
    eventually(lambda: "kolaci.pptx" not in indexed(settings))

    assert watcher.last_changes == [("kolaci.pptx", True)]
    assert watcher.last_update is not None
    assert watcher.error is None


def test_directories_created_moved_and_removed_are_followed(watching):
    _run, settings, docs, watcher = watching

    project = docs / "projekat"
    write_document(project / "plan.txt", "Plan projekta i rokovi.")
    eventually(lambda: "projekat/plan.txt" in indexed(settings))

    write_document(project / "dublje" / "biljeske.txt", "Bilješke sa sastanka.")
    eventually(lambda: "projekat/dublje/biljeske.txt" in indexed(settings))

    project.rename(docs / "arhiva")
    eventually(
        lambda: {"arhiva/plan.txt", "arhiva/dublje/biljeske.txt"} <= indexed(settings)
        and not any(path.startswith("projekat/") for path in indexed(settings))
    )

    write_document(docs / "arhiva" / "dublje" / "novo.txt", "Nova bilješka nakon premještanja.")
    eventually(lambda: "arhiva/dublje/novo.txt" in indexed(settings))

    shutil.rmtree(docs / "arhiva")
    eventually(lambda: not any(path.startswith("arhiva/") for path in indexed(settings)))
    assert all("projekat" not in path.parts for path in watcher._watches)


def test_hidden_ignored_and_unsupported_files_stay_out(watching):
    _run, settings, docs, watcher = watching
    before = indexed(settings)

    write_document(docs / ".skriveno" / "tajna.txt", "Tajna.")
    write_document(docs / "node_modules" / "novi.txt", "Zavisnost.")
    write_document(docs / "slika.xyz", "nije dokument")
    (docs / ".gitignore").write_text("privatno/\n", encoding="utf-8")
    write_document(docs / "privatno" / "dnevnik.txt", "Privatni dnevnik.")
    write_document(docs / "vidljivo.txt", "Ovo treba biti indeksirano.")

    eventually(lambda: "vidljivo.txt" in indexed(settings))
    eventually(lambda: idle(watcher))
    assert indexed(settings) == before | {"vidljivo.txt"}


def test_new_source_is_watched_after_sync(watching, tmp_path):
    run, settings, _docs, watcher = watching
    other = tmp_path / "home" / "Projekti"
    other.mkdir()
    run("source", "add", str(other))
    watcher.sync_sources()

    write_document(other / "ideje.txt", "Ideje za novi projekat.")
    eventually(lambda: any(path.endswith("Projekti/ideje.txt") for path in all_paths(settings)))

    run("source", "remove", str(other))
    watcher.sync_sources()
    assert all(other not in path.parents for path in watcher._watches)


def all_paths(settings) -> set[str]:
    with connect(settings.db_path) as conn:
        return {row["source_path"] for row in conn.execute("SELECT source_path FROM documents")}


def test_catch_up_indexes_changes_made_while_dirseek_was_closed(workspace):
    run, settings, docs, engine = workspace
    run("index")
    write_document(docs / "offline.txt", "Promjena dok aplikacija nije radila.")
    (docs / "mreze.docx").unlink()

    watcher = Watcher(settings, engine, threading.Lock(), quiet=0.2).start()
    try:
        eventually(lambda: idle(watcher) and "offline.txt" in indexed(settings))
        assert "mreze.docx" not in indexed(settings)
    finally:
        watcher.stop()


def test_watcher_waits_for_a_running_index(workspace):
    run, settings, docs, engine = workspace
    run("index")
    lock = threading.Lock()
    watcher = Watcher(settings, engine, lock, quiet=0.1, catch_up=False).start()
    try:
        with lock:
            write_document(docs / "kasnije.txt", "Dodano dok traje indeksiranje.")
            time.sleep(0.6)
            assert "kasnije.txt" not in indexed(settings)
        eventually(lambda: "kasnije.txt" in indexed(settings))
    finally:
        watcher.stop()


def test_index_paths_escapes_like_wildcards(workspace):
    run, settings, docs, engine = workspace
    write_document(docs / "a_b" / "prvi.txt", "Prvi dokument.")
    write_document(docs / "aXb" / "drugi.txt", "Drugi dokument.")
    run("index")

    shutil.rmtree(docs / "a_b")
    with connect(settings.db_path) as conn:
        report = index_paths(conn, settings, [docs / "a_b"], engine=engine)

    assert report.removed == 1
    assert "aXb/drugi.txt" in indexed(settings)


def test_is_indexable_follows_scanner_rules(tmp_path):
    root = tmp_path / "root"
    write_document(root / ".gitignore", "build/\n*.log\n")
    write_document(root / "build" / "out.txt", "x")
    write_document(root / "docs" / "ok.txt", "x")
    os.symlink(root / "docs" / "ok.txt", root / "link.txt")

    assert is_indexable(root, root / "docs" / "ok.txt")
    assert not is_indexable(root, root / "build" / "out.txt")
    assert not is_indexable(root, root / "docs" / "debug.log")
    assert not is_indexable(root, root / ".cache" / "ok.txt")
    assert not is_indexable(root, root / "link.txt")
    assert not is_indexable(root, tmp_path / "elsewhere.txt")
    assert not is_indexable(root, root / "docs" / "ok.txt", excluded=[root / "docs"])
    assert is_indexable(root, root / "docs", is_dir=True)
    assert not is_indexable(root, root / "build", is_dir=True)
