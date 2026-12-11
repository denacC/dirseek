import threading
import time
from collections.abc import Callable, Collection
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from dirseek.db import connect
from dirseek.indexer.indexing import IndexReport, index_all, index_paths, skipped_directories
from dirseek.indexer.inotify import (
    IN_CLOSE_WRITE,
    IN_CREATE,
    IN_DELETE,
    IN_DELETE_SELF,
    IN_IGNORED,
    IN_MOVE_SELF,
    IN_MOVED_FROM,
    IN_MOVED_TO,
    IN_ONLYDIR,
    IN_Q_OVERFLOW,
    Event,
    Inotify,
)
from dirseek.indexer.scanner import is_indexable, scan_source
from dirseek.settings import Settings

if TYPE_CHECKING:
    from dirseek.ai.embeddings import EmbeddingEngine

WATCH_MASK = (
    IN_CLOSE_WRITE
    | IN_CREATE
    | IN_DELETE
    | IN_MOVED_FROM
    | IN_MOVED_TO
    | IN_DELETE_SELF
    | IN_MOVE_SELF
    | IN_ONLYDIR
)
QUIET_SECONDS = 2.0
POLL_SECONDS = 0.5


class Watcher:
    def __init__(
        self,
        settings: Settings,
        engine: "EmbeddingEngine | None",
        lock: threading.Lock,
        excluded: Collection[Path] = (),
        *,
        quiet: float = QUIET_SECONDS,
        catch_up: bool = True,
    ) -> None:
        self.settings = settings
        self.engine = engine
        self.lock = lock
        self.excluded = list(excluded)
        self.quiet = quiet
        self.catch_up = catch_up
        self.last_update: str | None = None
        self.last_report: IndexReport | None = None
        self.error: str | None = None
        self.indexing: list[Path] | None = None
        self.last_changes: list[tuple[str, bool]] = []
        self._inotify: Inotify | None = None
        self._directories: dict[int, Path] = {}
        self._watches: dict[Path, int] = {}
        self._roots: set[Path] = set()
        self._pending: set[Path] = set()
        self._last_event = 0.0
        self._mutex = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def watched(self) -> int:
        with self._mutex:
            return len(self._watches)

    def start(self) -> "Watcher":
        self._inotify = Inotify()
        self.sync_sources()
        self._thread = threading.Thread(target=self._run, name="dirseek-watcher", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(5)
        if self._inotify is not None:
            self._inotify.close()

    def sync_sources(self) -> None:
        with closing(connect(self.settings.db_path)) as conn:
            roots = {Path(row["root_path"]) for row in conn.execute("SELECT root_path FROM sources")}
        with self._mutex:
            removed = self._roots - roots
            added = roots - self._roots
            self._roots = roots
        for root in removed:
            self._unwatch(root)
        for root in added:
            self._watch_tree(root)

    def _skipped(self) -> list[Path]:
        return skipped_directories(self.settings, self.excluded)

    def _watch_tree(self, directory: Path) -> None:
        scan = scan_source(directory, self._skipped(), ignore_patterns=self.settings.ignore)
        for path in scan.directories:
            try:
                wd = self._inotify.add_watch(path, WATCH_MASK)
            except OSError as error:
                self.error = f"{path}: {error.strerror or error}"
                continue
            with self._mutex:
                self._directories[wd] = path
                self._watches[path] = wd

    def _unwatch(self, directory: Path) -> None:
        with self._mutex:
            inside = [
                (path, wd)
                for path, wd in self._watches.items()
                if path == directory or directory in path.parents
            ]
            for path, wd in inside:
                del self._watches[path]
                self._directories.pop(wd, None)
        for _path, wd in inside:
            self._inotify.remove_watch(wd)

    def _root_of(self, path: Path) -> Path | None:
        with self._mutex:
            roots = sorted(self._roots, key=lambda root: len(root.parts), reverse=True)
        return next((root for root in roots if path == root or root in path.parents), None)

    def _handle(self, event: Event) -> None:
        if event.mask & IN_Q_OVERFLOW:
            with self._mutex:
                self._pending.update(self._roots)
                self._last_event = time.monotonic()
            return

        with self._mutex:
            directory = self._directories.get(event.wd)
        if directory is None:
            return

        if event.mask & IN_IGNORED:
            with self._mutex:
                self._directories.pop(event.wd, None)
                if self._watches.get(directory) == event.wd:
                    del self._watches[directory]
            return
        if event.mask & (IN_DELETE_SELF | IN_MOVE_SELF) or not event.name:
            return

        path = directory / event.name
        root = self._root_of(path)
        if root is None:
            return

        if event.is_dir:
            if event.mask & (IN_MOVED_FROM | IN_DELETE):
                self._unwatch(path)
            elif is_indexable(
                root,
                path,
                is_dir=True,
                ignore_patterns=self.settings.ignore,
                excluded=self._skipped(),
            ):
                self._watch_tree(path)
            else:
                return
        with self._mutex:
            self._pending.add(path)
            self._last_event = time.monotonic()

    def _flush(self) -> None:
        with self._mutex:
            paths, self._pending = self._pending, set()
        if not paths:
            return
        self._index(
            lambda conn: index_paths(conn, self.settings, paths, self.excluded, engine=self.engine),
            sorted(paths),
        )

    def _index(self, run: Callable, paths: list[Path] | None = None) -> None:
        self.indexing = paths or []
        try:
            with self.lock, closing(connect(self.settings.db_path)) as conn:
                report = run(conn)
        except Exception as error:
            self.error = f"{type(error).__name__}: {error}"
            return
        finally:
            self.indexing = None
        self.error = None
        if report.added or report.updated or report.removed:
            self.last_changes = [(path.name, not path.exists()) for path in paths or []]
            self.last_update = datetime.now(UTC).isoformat()
            self.last_report = report

    def _run(self) -> None:
        if self.catch_up:
            self._index(lambda conn: index_all(
                conn, self.settings, self.excluded, engine=self.engine
            ))
        while not self._stop.is_set():
            try:
                events = self._inotify.read(POLL_SECONDS)
            except OSError as error:
                self.error = f"{type(error).__name__}: {error}"
                return
            for event in events:
                self._handle(event)
            with self._mutex:
                due = self._pending and time.monotonic() - self._last_event >= self.quiet
            if due:
                self._flush()
