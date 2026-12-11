import errno
import stat

import pyfuse3
import pytest
import trio

from dirseek import folders, mount
from dirseek.db import init_db

NOW = "2026-01-01T00:00:00+00:00"


@pytest.fixture
def operations(tmp_path):
    db_path = tmp_path / "dirseek.db"
    conn = init_db(db_path)
    with conn:
        conn.execute("INSERT INTO sources (root_path, created_at) VALUES ('/docs', ?)", (NOW,))
        for path in ("/docs/a/Skripta.pdf", "/docs/b/Skripta.pdf"):
            conn.execute(
                "INSERT INTO documents (source_id, source_path, filename, extension, size_bytes,"
                " mtime_ns, status, indexed_at) VALUES (1, ?, 'Skripta.pdf', '.pdf', 1, 1,"
                " 'indexed', ?)",
                (path, NOW),
            )
    folders.save_folder(
        conn,
        "Ekonomija",
        "Ekonomija",
        10,
        None,
        [
            {"source_path": "/docs/a/Skripta.pdf", "filename": "Skripta.pdf", "score": 0.9},
            {"source_path": "/docs/b/Skripta.pdf", "filename": "Skripta.pdf", "score": 0.4},
        ],
    )
    conn.close()
    return mount.FolderOperations(db_path)


def call(coroutine):
    return trio.run(lambda: coroutine)


def test_root_lists_folders(operations):
    names = [name for name, _ in operations._listing(pyfuse3.ROOT_INODE)]
    assert names == [b"Ekonomija"]


def test_folder_contains_symlinks_to_originals(operations):
    folder = call(operations.lookup(pyfuse3.ROOT_INODE, b"Ekonomija"))
    assert stat.S_ISDIR(folder.st_mode)

    listing = operations._listing(folder.st_ino)
    assert [name for name, _ in listing] == [b"Skripta.pdf", b"Skripta (2).pdf"]

    entry = call(operations.lookup(folder.st_ino, b"Skripta (2).pdf"))
    assert stat.S_ISLNK(entry.st_mode)
    assert call(operations.readlink(entry.st_ino, None)) == b"/docs/b/Skripta.pdf"
    assert call(operations.getattr(entry.st_ino)).st_size == len(b"/docs/b/Skripta.pdf")


def test_missing_entries_raise_enoent(operations):
    with pytest.raises(pyfuse3.FUSEError) as error:
        call(operations.lookup(pyfuse3.ROOT_INODE, b"Nema"))
    assert error.value.errno == errno.ENOENT

    with pytest.raises(pyfuse3.FUSEError):
        call(operations.getattr(999 << mount.FOLDER_SHIFT))


def test_start_refuses_non_empty_directory(tmp_path):
    target = tmp_path / "dirseek"
    target.mkdir()
    (target / "fajl.txt").write_text("x")

    with pytest.raises(mount.MountError):
        mount.start(tmp_path / "dirseek.db", target)

    assert (target / "fajl.txt").exists()


def test_is_mounted_is_false_for_plain_directory(tmp_path):
    assert not mount.is_mounted(tmp_path)


def test_database_errors_become_eio(tmp_path):
    import sqlite3

    db_path = tmp_path / "stara.db"
    sqlite3.connect(db_path).close()
    operations = mount.FolderOperations(db_path)

    with pytest.raises(pyfuse3.FUSEError) as error:
        call(operations.lookup(pyfuse3.ROOT_INODE, b"Ekonomija"))
    assert error.value.errno == errno.EIO


fuse_available = pytest.mark.skipif(
    not (mount.shutil.which("fusermount3") and mount.os.access("/dev/fuse", mount.os.W_OK)),
    reason="FUSE nije dostupan",
)


@fuse_available
def test_mount_migrates_database_and_serves_folders(tmp_path):
    import os
    import sqlite3

    db_path = tmp_path / "stara.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE x (id INTEGER)")
    conn.close()
    target = tmp_path / "dirseek"

    handle = mount.start(db_path, target)
    try:
        assert mount.is_mounted(target)
        assert os.listdir(target) == []
    finally:
        handle.stop()

    assert not mount.is_mounted(target)
    assert not target.exists()
