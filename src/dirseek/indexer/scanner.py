import os
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from pathlib import Path

from dirseek.indexer.extractors import SUPPORTED_EXTENSIONS
from dirseek.indexer.ignore import (
    Rule,
    is_ignored,
    looks_like_software_install,
    parse_rules,
    read_gitignore,
)

FORBIDDEN_SYSTEM_DIRS = (Path("/proc"), Path("/sys"), Path("/dev"))

ScanProgress = Callable[[int, int, Path], None]


class SourceError(ValueError):
    pass


@dataclass(frozen=True)
class ScannedFile:
    path: Path
    size_bytes: int
    mtime_ns: int


@dataclass
class ScanResult:
    files: list[ScannedFile] = field(default_factory=list)
    directories: list[Path] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    failed_paths: list[Path] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return not self.errors


def _is_within(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def _is_real_dir(entry: os.DirEntry) -> bool:
    try:
        return entry.is_dir(follow_symlinks=False)
    except OSError:
        return False


def validate_source(
    path: str | Path,
    protected_dirs: Collection[Path] = (),
) -> Path:
    candidate = Path(path).expanduser()

    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError:
        raise SourceError(
            f"Directory does not exist: {candidate}"
        ) from None
    except (OSError, RuntimeError):
        raise SourceError(
            f"The path cannot be resolved: {candidate}"
        ) from None

    if not resolved.is_dir():
        raise SourceError(
            f"The source must be a directory: {resolved}"
        )

    if resolved == Path(resolved.anchor):
        raise SourceError(
            "The root directory '/' cannot be registered as a source."
        )

    for system_dir in FORBIDDEN_SYSTEM_DIRS:
        if _is_within(resolved, system_dir):
            raise SourceError(
                "A system directory is not allowed as a source: "
                f"{resolved}"
            )

    for protected in protected_dirs:
        if _is_within(resolved, protected.resolve()):
            raise SourceError(
                "A protected directory is not allowed as a source: "
                f"{resolved}"
            )

    return resolved


def is_indexable(
    root: Path,
    path: Path,
    *,
    is_dir: bool = False,
    ignore_patterns: Collection[str] = (),
    excluded: Collection[Path] = (),
) -> bool:
    try:
        relative = path.relative_to(root)
    except ValueError:
        return False

    excluded_set = {Path(item) for item in excluded}
    rules = parse_rules(root, ignore_patterns) + read_gitignore(root)
    directory = root

    for part in relative.parts if is_dir else relative.parts[:-1]:
        directory = directory / part
        if (
            part.startswith(".")
            or directory in excluded_set
            or directory.is_symlink()
            or is_ignored(directory, True, rules)
        ):
            return False
        rules = rules + read_gitignore(directory)
        try:
            names = [entry.name for entry in os.scandir(directory) if _is_real_dir(entry)]
        except OSError:
            names = []
        if looks_like_software_install(directory, names):
            return False

    if is_dir:
        return True

    return (
        path.suffix.lower() in SUPPORTED_EXTENSIONS
        and not path.is_symlink()
        and not is_ignored(path, False, rules)
    )


def scan_source(
    root: Path,
    excluded: Collection[Path] = (),
    *,
    ignore_patterns: Collection[str] = (),
    on_progress: ScanProgress | None = None,
) -> ScanResult:
    excluded_set = {Path(item) for item in excluded}

    result = ScanResult()
    base_rules = parse_rules(root, ignore_patterns)
    stack: list[tuple[Path, list[Rule]]] = [(root, base_rules)]
    directories_scanned = 0

    while stack:
        directory, inherited = stack.pop()
        directories_scanned += 1
        result.directories.append(directory)
        rules = inherited + read_gitignore(directory)

        try:
            with os.scandir(directory) as iterator:
                entries = sorted(
                    iterator,
                    key=lambda entry: entry.name,
                )
        except OSError as error:
            result.errors.append(
                f"{directory}: {error.strerror or error}"
            )
            result.failed_paths.append(directory)

            if on_progress is not None:
                on_progress(
                    directories_scanned,
                    len(result.files),
                    directory,
                )

            continue

        if directory != root and looks_like_software_install(
            directory,
            [entry.name for entry in entries if _is_real_dir(entry)],
        ):
            entries = []

        for entry in entries:
            path = Path(entry.path)

            try:
                if entry.is_symlink():
                    continue

                if entry.is_dir(follow_symlinks=False):
                    if (
                        not entry.name.startswith(".")
                        and path not in excluded_set
                        and not is_ignored(path, True, rules)
                    ):
                        stack.append((path, rules))

                elif (
                    entry.is_file(follow_symlinks=False)
                    and path.suffix.lower() in SUPPORTED_EXTENSIONS
                    and not is_ignored(path, False, rules)
                ):
                    info = entry.stat(follow_symlinks=False)

                    result.files.append(
                        ScannedFile(
                            path=path,
                            size_bytes=info.st_size,
                            mtime_ns=info.st_mtime_ns,
                        )
                    )

            except OSError as error:
                result.errors.append(
                    f"{path}: {error.strerror or error}"
                )
                result.failed_paths.append(path)

        if on_progress is not None:
            on_progress(
                directories_scanned,
                len(result.files),
                directory,
            )

    result.files.sort(
        key=lambda item: str(item.path)
    )

    return result
