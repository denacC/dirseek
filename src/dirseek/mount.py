import errno
import os
import shutil
import sqlite3
import stat
import subprocess
import threading
import time
from contextlib import suppress
from datetime import datetime
from pathlib import Path

import pyfuse3

from dirseek.db import connect, init_schema

FOLDER_SHIFT = 32
CACHE_SECONDS = 1.0


def _decode(value: str) -> str:
    return (
        value.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
    )


def is_mounted(path: Path) -> bool:
    try:
        lines = Path("/proc/self/mountinfo").read_text().splitlines()
    except OSError:
        return False
    target = os.path.abspath(path)
    return any(
        len(fields) > 4 and _decode(fields[4]) == target
        for fields in (line.split() for line in lines)
    )


def unmount(path: Path) -> bool:
    command = shutil.which("fusermount3") or shutil.which("fusermount")
    if command is None:
        return False
    try:
        result = subprocess.run(
            [command, "-u", "-z", os.path.abspath(path)],
            capture_output=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def _timestamp_ns(value: str | None, fallback: int) -> int:
    if not value:
        return fallback
    try:
        return int(datetime.fromisoformat(value).timestamp() * 1e9)
    except ValueError:
        return fallback


FOLDER_QUERY = "SELECT id, name, updated_at FROM semantic_views"
ENTRY_QUERY = (
    "SELECT r.view_id, r.document_id, r.exposed_name, d.source_path, v.updated_at"
    " FROM view_results r"
    " JOIN documents d ON d.id = r.document_id"
    " JOIN semantic_views v ON v.id = r.view_id"
)


class FolderOperations(pyfuse3.Operations):
    def __init__(self, db_path: Path) -> None:
        super().__init__()
        self.db_path = db_path
        self.conn: sqlite3.Connection | None = None
        self.started_ns = time.time_ns()
        self.uid = os.getuid()
        self.gid = os.getgid()

    def _db(self) -> sqlite3.Connection:
        if self.conn is None:
            self.conn = connect(self.db_path)
        return self.conn

    def _one(self, sql: str, params: tuple = ()) -> sqlite3.Row | None:
        try:
            return self._db().execute(sql, params).fetchone()
        except sqlite3.Error:
            raise pyfuse3.FUSEError(errno.EIO) from None

    def _all(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        try:
            return self._db().execute(sql, params).fetchall()
        except sqlite3.Error:
            raise pyfuse3.FUSEError(errno.EIO) from None

    def _attributes(self, inode: int, mode: int, size: int, time_ns: int) -> pyfuse3.EntryAttributes:
        attributes = pyfuse3.EntryAttributes()
        attributes.st_ino = inode
        attributes.st_mode = mode
        attributes.st_nlink = 2 if stat.S_ISDIR(mode) else 1
        attributes.st_uid = self.uid
        attributes.st_gid = self.gid
        attributes.st_size = size
        attributes.st_blksize = 4096
        attributes.st_blocks = 0
        attributes.st_atime_ns = time_ns
        attributes.st_mtime_ns = time_ns
        attributes.st_ctime_ns = time_ns
        attributes.generation = 0
        attributes.entry_timeout = CACHE_SECONDS
        attributes.attr_timeout = CACHE_SECONDS
        return attributes

    def _root(self) -> pyfuse3.EntryAttributes:
        return self._attributes(pyfuse3.ROOT_INODE, stat.S_IFDIR | 0o555, 0, self.started_ns)

    def _folder_attributes(self, row: sqlite3.Row) -> pyfuse3.EntryAttributes:
        return self._attributes(
            row["id"] << FOLDER_SHIFT,
            stat.S_IFDIR | 0o555,
            0,
            _timestamp_ns(row["updated_at"], self.started_ns),
        )

    def _entry_attributes(self, row: sqlite3.Row) -> pyfuse3.EntryAttributes:
        return self._attributes(
            (row["view_id"] << FOLDER_SHIFT) | row["document_id"],
            stat.S_IFLNK | 0o777,
            len(os.fsencode(row["source_path"])),
            _timestamp_ns(row["updated_at"], self.started_ns),
        )

    def _split(self, inode: int) -> tuple[int, int]:
        return inode >> FOLDER_SHIFT, inode & ((1 << FOLDER_SHIFT) - 1)

    def _folder_row(self, folder_id: int) -> sqlite3.Row | None:
        return self._one(
            f"{FOLDER_QUERY} WHERE id = ?", (folder_id,)
        )

    def _entry_row(self, folder_id: int, document_id: int) -> sqlite3.Row | None:
        return self._one(
            f"{ENTRY_QUERY} WHERE r.view_id = ? AND r.document_id = ?",
            (folder_id, document_id),
        )

    def _missing(self) -> pyfuse3.FUSEError:
        return pyfuse3.FUSEError(errno.ENOENT)

    async def getattr(self, inode, ctx=None):
        if inode == pyfuse3.ROOT_INODE:
            return self._root()
        folder_id, document_id = self._split(inode)
        if document_id == 0:
            row = self._folder_row(folder_id)
            if row is None:
                raise self._missing()
            return self._folder_attributes(row)
        row = self._entry_row(folder_id, document_id)
        if row is None:
            raise self._missing()
        return self._entry_attributes(row)

    async def lookup(self, parent_inode, name, ctx=None):
        text = os.fsdecode(name)
        if parent_inode == pyfuse3.ROOT_INODE:
            if text == ".":
                return self._root()
            row = self._one(
                f"{FOLDER_QUERY} WHERE name = ?", (text,)
            )
            if row is None:
                raise self._missing()
            return self._folder_attributes(row)
        folder_id, document_id = self._split(parent_inode)
        if document_id != 0:
            raise pyfuse3.FUSEError(errno.ENOTDIR)
        if text == "..":
            return self._root()
        row = self._one(
            f"{ENTRY_QUERY} WHERE r.view_id = ? AND r.exposed_name = ?",
            (folder_id, text),
        )
        if row is None:
            raise self._missing()
        return self._entry_attributes(row)

    async def opendir(self, inode, ctx):
        if inode == pyfuse3.ROOT_INODE:
            return inode
        folder_id, document_id = self._split(inode)
        if document_id != 0:
            raise pyfuse3.FUSEError(errno.ENOTDIR)
        if self._folder_row(folder_id) is None:
            raise self._missing()
        return inode

    def _listing(self, inode: int) -> list[tuple[bytes, pyfuse3.EntryAttributes]]:
        if inode == pyfuse3.ROOT_INODE:
            rows = self._all(
                f"{FOLDER_QUERY} ORDER BY name COLLATE NOCASE"
            )
            return [(os.fsencode(row["name"]), self._folder_attributes(row)) for row in rows]
        folder_id, _ = self._split(inode)
        rows = self._all(
            f"{ENTRY_QUERY} WHERE r.view_id = ? ORDER BY r.position",
            (folder_id,),
        )
        return [(os.fsencode(row["exposed_name"]), self._entry_attributes(row)) for row in rows]

    async def readdir(self, fh, start_id, token):
        for index, (name, attributes) in enumerate(self._listing(fh)):
            if index < start_id:
                continue
            if not pyfuse3.readdir_reply(token, name, attributes, index + 1):
                break

    async def releasedir(self, fh):
        return None

    async def readlink(self, inode, ctx):
        folder_id, document_id = self._split(inode)
        row = self._entry_row(folder_id, document_id) if document_id else None
        if row is None:
            raise self._missing()
        return os.fsencode(row["source_path"])

    async def statfs(self, ctx):
        result = pyfuse3.StatvfsData()
        result.f_bsize = 4096
        result.f_frsize = 4096
        result.f_namemax = 255
        return result


class Mount:
    def __init__(self, path: Path, thread: threading.Thread) -> None:
        self.path = path
        self.thread = thread

    def stop(self) -> None:
        if is_mounted(self.path):
            unmount(self.path)
        self.thread.join(timeout=5)
        with suppress(OSError):
            self.path.rmdir()


class MountError(Exception):
    pass


def start(db_path: Path, path: Path) -> Mount:
    import trio

    path = Path(os.path.abspath(path))
    if is_mounted(path):
        try:
            os.stat(path)
        except OSError:
            if not unmount(path):
                raise MountError(f"could not remove the old mount: {path}") from None
        else:
            raise MountError(f"{path} is already mounted (is dirseek running in another terminal?)")

    path.mkdir(exist_ok=True)
    if any(path.iterdir()):
        raise MountError(f"{path} is not an empty folder, the disk was not mounted")

    try:
        conn = connect(db_path)
        try:
            init_schema(conn)
        finally:
            conn.close()
    except (sqlite3.Error, RuntimeError) as error:
        with suppress(OSError):
            path.rmdir()
        raise MountError(f"database is not ready: {error}") from error

    options = set(pyfuse3.default_options)
    options |= {"fsname=dirseek", "subtype=dirseek", "ro"}

    try:
        pyfuse3.init(FolderOperations(db_path), str(path), options)
    except Exception as error:
        with suppress(OSError):
            path.rmdir()
        raise MountError(f"{type(error).__name__}: {error}") from error

    def run() -> None:
        try:
            with suppress(Exception):
                trio.run(pyfuse3.main)
        finally:
            if is_mounted(path):
                unmount(path)
            with suppress(Exception):
                pyfuse3.close(unmount=False)

    thread = threading.Thread(target=run, name="dirseek-mount", daemon=True)
    thread.start()
    return Mount(path, thread)
