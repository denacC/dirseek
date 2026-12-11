import os
import re
import shutil
import threading

import pytest
from documents import DOCUMENTS, first_result, write_document

from dirseek.db import connect


def test_index_extracts_every_supported_format_and_skips_hidden_folders(workspace):
    run, settings, _docs, _engine = workspace

    output = run("index")

    assert re.search(r"Added: 4\b", output)
    with connect(settings.db_path) as conn:
        indexed = {row["filename"] for row in conn.execute("SELECT filename FROM documents")}
        chunks = conn.execute("SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL").fetchone()[0]
    assert indexed == set(DOCUMENTS)
    assert chunks >= len(DOCUMENTS)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("inflacija i kamatne stope", "ekonomija.pdf"),
        ("TCP protokol", "mreze.docx"),
        ("čokoladna torta", "kolaci.pptx"),
        ("algoritmi sortiranja", "algoritmi.txt"),
    ],
)
def test_search_finds_the_right_document_in_each_format(workspace, query, expected):
    run, *_ = workspace
    run("index")

    assert first_result(run("search", query)) == expected


def test_reindex_picks_up_changed_new_and_deleted_files(workspace):
    run, _settings, docs, _engine = workspace
    run("index")

    (docs / "algoritmi.txt").write_text("Kvantna fizika i Schrödingerova jednačina.", encoding="utf-8")
    os.utime(docs / "algoritmi.txt", ns=(1, 1))
    (docs / "kolaci.pptx").unlink()
    write_document(docs / "novo" / "porezi.docx", "Porez na dodanu vrijednost i fiskalna politika.")

    output = run("index")

    assert re.search(r"Added: 1\b", output)
    assert re.search(r"Updated: 1\b", output)
    assert re.search(r"Removed: 1\b", output)
    assert first_result(run("search", "kvantna fizika")) == "algoritmi.txt"
    assert first_result(run("search", "fiskalna politika porez")) == "porezi.docx"
    assert "kolaci.pptx" not in run("search", "čokoladna torta")


def test_saved_folder_follows_the_index(workspace):
    run, _settings, docs, _engine = workspace
    run("index")
    run("search", "inflacija ekonomija")

    assert "Folder saved: inflacija ekonomija" in run("folder", "save", "--all")
    assert "ekonomija.pdf" in run("folder", "show", "inflacija", "ekonomija")

    write_document(docs / "inflacija.txt", "Inflacija u eurozoni i ekonomija Evrope.")
    update = run("folder", "update", "inflacija", "ekonomija", input="y\n")

    assert "+ inflacija.txt" in update
    assert "Folder updated" in update
    assert "inflacija.txt" in run("folder", "show", "inflacija", "ekonomija")


def test_search_service_answers_over_the_socket(workspace):
    run, settings, _docs, engine = workspace
    run("index")
    from dirseek import daemon

    ready = threading.Event()
    box = {}
    thread = threading.Thread(
        target=daemon.serve,
        args=(settings, engine, None),
        kwargs={"on_ready": lambda path: ready.set(), "on_server": lambda s: box.update(server=s)},
        daemon=True,
    )
    thread.start()
    assert ready.wait(10)
    try:
        assert daemon.query_daemon(settings, None) == []
        remote = daemon.query_daemon(settings, {"query": "TCP protokol", "limit": 3})
        assert remote[0]["filename"] == "mreze.docx"
        assert first_result(run("search", "TCP protokol")) == "mreze.docx"
    finally:
        box["server"].shutdown()
        thread.join(5)
    assert not daemon.socket_path(settings).exists()


@pytest.mark.skipif(
    not os.path.exists("/dev/fuse") or shutil.which("fusermount3") is None,
    reason="FUSE is not available",
)
def test_mounted_disk_shows_saved_folder_as_links_to_originals(workspace, tmp_path):
    run, settings, docs, _engine = workspace
    run("index")
    run("search", "TCP protokol")
    run("folder", "save", "--all")
    from dirseek.mount import MountError, start

    target = tmp_path / "mnt"
    try:
        mount = start(settings.db_path, target)
    except MountError as error:
        pytest.skip(f"FUSE mount is not allowed here: {error}")
    try:
        link = target / "TCP protokol" / "mreze.docx"
        assert sorted(os.listdir(target)) == ["TCP protokol"]
        assert os.readlink(link) == str(docs / "mreze.docx")
        assert link.read_bytes() == (docs / "mreze.docx").read_bytes()
        with pytest.raises(OSError):
            (target / "TCP protokol" / "novi.txt").write_text("x")
    finally:
        mount.stop()
