import os
import sqlite3
import sys
import threading
import time

import click
import typer

from dirseek.cli import common, locate, models, session
from dirseek.cli.app import app
from dirseek.settings import Settings, default_mount_dir
from dirseek.theme import line


def start_daemon(settings: Settings, on_download=None):
    from huggingface_hub.utils import enable_progress_bars
    from transformers.utils import logging as transformers_logging

    from dirseek.daemon import serve as run_server

    transformers_logging.disable_progress_bar()
    enable_progress_bars()

    try:
        engine = models.load_embedding_engine(settings, on_download)
    except typer.Exit:
        return None
    session.current.engine = engine
    reranker = models.load_reranker(settings, on_download)

    ready = threading.Event()
    box: dict = {}

    def run() -> None:
        try:
            run_server(
                settings,
                engine,
                reranker,
                on_ready=lambda path: ready.set(),
                on_server=lambda server: box.update(server=server),
                judge=models.load_judge(settings),
            )
        except Exception as error:
            box["error"] = error
        finally:
            ready.set()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    ready.wait()

    if "error" in box:
        common.warn(f"service not started: {box['error']}")
        return None

    from dirseek.daemon import socket_path

    return socket_path(settings)


def create_watcher(settings: Settings):
    from dirseek.watcher import Watcher

    return Watcher(
        settings,
        session.current.engine,
        session.current.index_lock,
        excluded=[default_mount_dir()],
    ).start()


def start_watcher(settings: Settings):
    if not settings.watch or session.current.engine is None:
        return None

    try:
        return create_watcher(settings)
    except OSError as error:
        common.warn(f"live indexing is off: {error}")
        return None


class LiveIndexing:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.pending: str | None = None
        self.error: str | None = None
        self._lock = threading.Lock()

    def state(self) -> bool | None:
        if session.current.engine is None:
            return None
        return session.current.watcher is not None

    def switch(self) -> None:
        with self._lock:
            if self.pending is not None or self.state() is None:
                return
            self.pending = "stopping" if session.current.watcher is not None else "starting"
        threading.Thread(target=self._switch, daemon=True).start()

    def _switch(self) -> None:
        try:
            if session.current.watcher is not None:
                stop_watcher()
            else:
                self.error = None
                try:
                    session.current.watcher = create_watcher(self.settings)
                except OSError as error:
                    self.error = str(error)
        finally:
            self.pending = None


IDLE_BLINK = 1.0
BUSY_BLINK = 0.25


def _ago(moment: str) -> str:
    from datetime import UTC, datetime

    seconds = max(0, int((datetime.now(UTC) - datetime.fromisoformat(moment)).total_seconds()))
    if seconds < 60:
        return f"{seconds} s ago"
    if seconds < 3600:
        return f"{seconds // 60} min ago"
    if seconds < 86400:
        return f"{seconds // 3600} h ago"
    return common.format_time(moment)


def _names(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{items[0]} +{len(items) - 1} more"


def status_bar(live: LiveIndexing | None = None) -> list[tuple[str, str]]:
    watcher = session.current.watcher
    if live is not None and live.pending is not None:
        return [("class:status.busy", "● "), ("class:status", f"Live indexing · {live.pending}…")]
    if watcher is None:
        if live is None or live.state() is None:
            return []
        parts = [("class:status.dim", "○ "), ("class:status", "Live indexing · off")]
        if live.error:
            parts += [("class:status", " · "), ("class:status.warning", f"could not start: {live.error}")]
        return parts

    indexing = watcher.indexing
    period = BUSY_BLINK if indexing is not None else IDLE_BLINK
    lit = int(time.monotonic() / period) % 2 == 0
    parts = [("class:status.on" if lit else "class:status.dim", "● "), ("class:status", "Live indexing")]
    if indexing is not None:
        detail = _names([path.name for path in indexing]) if indexing else "catching up"
        parts += [("class:status", " · "), ("class:status.busy", f"indexing {detail}…")]
    elif watcher.last_update:
        changes = watcher.last_changes
        if changes:
            label = _names([name for name, _removed in changes])
            if all(removed for _name, removed in changes):
                label += " (removed)"
        else:
            report = watcher.last_report
            label = f"caught up +{report.added} ~{report.updated} −{report.removed}"
        parts += [
            ("class:status", " · last: "),
            ("class:status.value", label),
            ("class:status", f" · {_ago(watcher.last_update)}"),
        ]
    else:
        parts += [("class:status", f" · watching {watcher.watched} folders")]
    if watcher.error:
        parts += [("class:status", " · "), ("class:status.warning", "problem, see /status")]
    return parts


def stop_watcher() -> None:
    if session.current.watcher is not None:
        session.current.watcher.stop()
        session.current.watcher = None


def start_mount(settings: Settings):
    try:
        from dirseek.mount import MountError, start
    except ImportError as error:
        common.warn(f"dirseek disk is not available: {error}")
        return None

    try:
        return start(settings.db_path, default_mount_dir())
    except MountError as error:
        common.warn(f"dirseek disk is not mounted: {error}")
        return None


def stop_mount(mount) -> None:
    if mount is not None:
        mount.stop()


def stop_daemon(handle) -> None:
    if handle is None:
        return
    handle.unlink(missing_ok=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def run(settings: Settings) -> None:
    import shlex

    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    os.environ["PYTHONWARNINGS"] = "ignore::UserWarning:multiprocessing.resource_tracker"

    import signal

    from dirseek.shell import (
        Banner,
        check_group,
        clear_screen,
        command_entries,
        make_reader,
        print_menu,
        report_usage_error,
    )

    def _terminate(signum, frame) -> None:
        raise SystemExit(128 + signum)

    for signum in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(signum, _terminate)
    session.current.interactive = True
    banner = Banner().start()
    handle = None
    mount = None
    try:
        if settings.db_path.exists():
            handle = start_daemon(settings, on_download=banner.stop)
            mount = start_mount(settings)
            if handle is not None:
                session.current.watcher = start_watcher(settings)
    finally:
        banner.stop()
    if (handle is not None or not settings.db_path.exists()) and sys.stdout.isatty():
        clear_screen()
    if handle is None and not settings.db_path.exists():
        common.warn("dirseek is not initialized. Run /init")

    root = typer.main.get_command(app)
    entries = command_entries(root)

    def source_paths() -> list[str]:
        try:
            with common.database(settings) as conn:
                return [row["root_path"] for row in conn.execute("SELECT root_path FROM sources")]
        except (typer.Exit, sqlite3.Error):
            return []

    def folder_files() -> dict[str, list[str]]:
        from dirseek.folders import entries, list_folders

        try:
            with common.database(settings) as conn:
                return {
                    folder.name: [entry.name for entry in entries(conn, folder.id)]
                    for folder in list_folders(conn)
                }
        except (typer.Exit, sqlite3.Error):
            return {}

    threading.Thread(target=locate.installed_apps, daemon=True).start()
    live = LiveIndexing(settings)
    read_line = make_reader(
        root,
        source_paths,
        folder_files,
        locate.installed_apps,
        status=lambda: status_bar(live),
        live=live,
    )

    def show_menu() -> None:
        print_menu(entries)

    show_menu()

    try:
        while True:
            try:
                command = read_line().strip()
            except EOFError:
                typer.echo()
                break
            except KeyboardInterrupt:
                typer.echo()
                continue

            if not command:
                continue

            if not command.startswith("/"):
                typer.echo("Commands start with /. Type / for the list of commands.")
                continue

            command = command[1:].strip()
            if command in ("exit", "quit"):
                break
            if command == "clear":
                clear_screen()
                show_menu()
                continue

            try:
                if command == "search" or command.startswith("search "):
                    args = search_args(command[len("search"):])
                else:
                    args = shlex.split(command)
            except ValueError as error:
                typer.echo(f"Invalid input: {error}")
                continue

            if not args or args[0] not in root.commands:
                typer.echo(f"Unknown command: /{args[0] if args else ''}. Type / for the list of commands.")
                continue

            if not check_group(root, args):
                continue

            try:
                app(args, standalone_mode=False)
            except typer.TyperException as error:
                report_usage_error(error)
            except click.ClickException as error:
                error.show()
            except (click.exceptions.Exit, click.Abort):
                pass
            except KeyboardInterrupt:
                typer.echo("\nInterrupted.")
            except Exception as error:
                line((f"Error: {type(error).__name__}: {error}", "sd.error"), err=True)

            if mount is None and args[0] == "init" and settings.db_path.exists():
                mount = start_mount(settings)
    finally:
        try:
            session.current.unload_judge()
            stop_watcher()
            stop_mount(mount)
        finally:
            stop_daemon(handle)


def search_args(rest: str) -> list[str]:
    import re

    options: list[str] = []

    def take(match: re.Match[str]) -> str:
        options.extend([match.group(1), match.group(2)])
        return " "

    query = re.sub(
        r"(?:^|\s)(--limit|--threshold)(?:\s*=\s*|\s+)(\S+)",
        take,
        rest,
    ).strip()
    if query in ("--help", "-h"):
        return ["search", "--help"]
    if not query:
        return ["search", *options]
    return ["search", *options, "--", query]
