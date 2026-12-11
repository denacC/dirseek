import configparser
import difflib
import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

from dirseek.ai.text import fold

LOCALES = ("bs", "hr", "sr@latin")
FIELD_CODES = frozenset({"%f", "%F", "%u", "%U", "%d", "%D", "%n", "%N", "%i", "%c", "%k", "%v", "%m"})
EXTRA_DATA_DIRS = (
    Path("/var/lib/flatpak/exports/share"),
    Path.home() / ".local/share/flatpak/exports/share",
    Path("/var/lib/snapd/desktop"),
)
FLATPAK_ROOTS = (Path("/var/lib/flatpak/app"), Path.home() / ".local/share/flatpak/app")
MAX_PROGRAMS = 10
PACKAGE_TIMEOUT = 2.0
SYSTEM_BIN = frozenset(
    Path(path)
    for path in ("/bin", "/sbin", "/usr/bin", "/usr/sbin", "/usr/local/bin", "/usr/local/sbin", "/usr/games")
)
MAX_RESULTS = 10
SUGGESTION_CUTOFF = 0.7


@dataclass(frozen=True)
class App:
    name: str
    description: str
    kind: str
    command: tuple[str, ...]
    names: tuple[str, ...]
    keywords: tuple[str, ...]
    flatpak_id: str | None = None


@dataclass(frozen=True)
class AppLocation:
    app: App
    program: Path | None
    folder: Path | None
    size: int | None = None


def data_dirs() -> list[Path]:
    home = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local/share")
    system = os.environ.get("XDG_DATA_DIRS") or "/usr/local/share:/usr/share"
    dirs = [Path(home), *(Path(item) for item in system.split(":") if item)]
    dirs += [extra for extra in EXTRA_DATA_DIRS if extra not in dirs]
    return list(dict.fromkeys(dirs))


def _localized(entry: configparser.SectionProxy, key: str) -> list[str]:
    values = [entry.get(f"{key}[{locale}]", "") for locale in LOCALES]
    return [value.strip() for value in [*values, entry.get(key, "")] if value.strip()]


def _kind(directory: Path, home: Path) -> str:
    text = str(directory)
    if "flatpak" in text:
        return "Flatpak"
    if "snapd" in text:
        return "Snap"
    if directory.is_relative_to(home):
        return "Local"
    return "System"


def parse_command(line: str) -> tuple[str, ...]:
    try:
        tokens = shlex.split(line)
    except ValueError:
        tokens = line.split()
    tokens = [token for token in tokens if token not in FIELD_CODES]
    while tokens and (tokens[0] == "env" or ("=" in tokens[0] and not tokens[0].startswith("/"))):
        tokens.pop(0)
    return tuple(tokens)


def read_entry(path: Path, kind: str) -> App | None:
    parser = configparser.ConfigParser(interpolation=None, strict=False, delimiters=("=",))
    parser.optionxform = str
    try:
        parser.read_string(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, configparser.Error):
        return None
    if not parser.has_section("Desktop Entry"):
        return None
    entry = parser["Desktop Entry"]
    if entry.get("Type", "Application") != "Application":
        return None
    if entry.get("Hidden", "").lower() == "true" or entry.get("NoDisplay", "").lower() == "true":
        return None
    names = _localized(entry, "Name")
    command = parse_command(entry.get("Exec", ""))
    if not names or not command:
        return None
    descriptions = _localized(entry, "GenericName") + _localized(entry, "Comment")
    english = [entry.get(key, "").strip() for key in ("GenericName", "Comment")]
    description = next((text for text in [*english, *descriptions] if text), "")
    keywords = tuple(
        dict.fromkeys(
            [
                *(
                    word.strip()
                    for value in _localized(entry, "Keywords")
                    for word in value.split(";")
                    if word.strip()
                ),
                *descriptions,
            ]
        )
    )
    flatpak_id = entry.get("X-Flatpak") or (
        _flatpak_id(command) if Path(command[0]).name == "flatpak" else None
    )
    return App(
        entry["Name"].strip() if entry.get("Name", "").strip() else names[0],
        description,
        "Flatpak" if flatpak_id else kind,
        command,
        tuple(dict.fromkeys([*names, path.stem])),
        keywords,
        flatpak_id,
    )


def _flatpak_id(command: tuple[str, ...]) -> str | None:
    if "run" not in command:
        return None
    for token in command[command.index("run") + 1 :]:
        if not token.startswith("-"):
            return token
    return None


def list_apps(dirs: list[Path] | None = None) -> list[App]:
    home = Path.home()
    seen: set[str] = set()
    apps: list[App] = []
    for base in data_dirs() if dirs is None else dirs:
        directory = base / "applications"
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*.desktop")):
            desktop_id = path.relative_to(directory).as_posix().replace("/", "-")
            if desktop_id in seen:
                continue
            seen.add(desktop_id)
            app = read_entry(path, _kind(base, home))
            if app is not None:
                apps.append(app)
    return sorted(apps, key=lambda app: (fold(app.name), app.kind))


def rank(app: App, query: str) -> int | None:
    typed = fold(query).strip()
    if not typed:
        return 5
    names = [fold(name) for name in app.names]
    if typed in names:
        return 0
    if any(name.startswith(typed) for name in names):
        return 1
    if any(word.startswith(typed) for name in names for word in name.split()):
        return 2
    if any(typed in name for name in names):
        return 3
    extra = [fold(text) for text in (app.description, *app.keywords)]
    if any(word.startswith(typed) for text in extra for word in text.split()):
        return 4
    return None


def matching(apps: list[App], query: str) -> list[App]:
    ranked = [(score, index, app) for index, app in enumerate(apps) if (score := rank(app, query)) is not None]
    return [app for _, _, app in sorted(ranked, key=lambda item: item[:2])]


def suggestions(apps: list[App], query: str, count: int = 3) -> list[str]:
    typed = fold(query).strip()
    scored = {}
    for app in apps:
        name = fold(app.name)
        score = max(
            difflib.SequenceMatcher(None, typed, candidate).ratio()
            for candidate in [name, *name.split()]
        )
        if score >= SUGGESTION_CUTOFF:
            scored[app.name] = max(score, scored.get(app.name, 0.0))
    return sorted(scored, key=lambda name: (-scored[name], name))[:count]


def _flatpak_folder(flatpak_id: str) -> Path | None:
    for root in FLATPAK_ROOTS:
        active = root / flatpak_id / "current" / "active"
        if active.is_dir():
            files = active / "files"
            return files if files.is_dir() else active
    return None


def folder_size(folder: Path) -> int:
    total = 0
    seen: set[tuple[int, int]] = set()
    for root, _, files in os.walk(folder):
        for name in files:
            try:
                stat = os.lstat(os.path.join(root, name))
            except OSError:
                continue
            if stat.st_nlink > 1:
                key = (stat.st_dev, stat.st_ino)
                if key in seen:
                    continue
                seen.add(key)
            total += stat.st_size
    return total


def package_size(program: Path) -> int | None:
    if shutil.which("rpm") is None:
        return None
    try:
        result = subprocess.run(
            ["rpm", "-qf", "--queryformat", "%{SIZE}\n", str(program)],
            capture_output=True,
            text=True,
            timeout=PACKAGE_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = result.stdout.split()
    return int(lines[0]) if result.returncode == 0 and lines and lines[0].isdigit() else None


def _system_folder(folder: Path) -> bool:
    return folder in SYSTEM_BIN or folder == Path.home() / ".local/bin"


def app_size(location: AppLocation) -> int | None:
    if location.app.flatpak_id:
        return folder_size(location.folder) if location.folder is not None else None
    if location.program is None or location.folder is None:
        return None
    size = package_size(location.program)
    if size is not None:
        return size
    if _system_folder(location.folder):
        try:
            return location.program.stat().st_size
        except OSError:
            return None
    return folder_size(location.folder)


def install_folder(program: Path) -> Path:
    folder = program.parent
    if folder.name in ("bin", "sbin") and not _system_folder(folder):
        return folder.parent
    return folder


def resolve(app: App) -> AppLocation:
    if app.flatpak_id:
        return AppLocation(app, None, _flatpak_folder(app.flatpak_id))

    found = shutil.which(app.command[0])
    if found is None:
        return AppLocation(app, None, None)

    path = Path(found)
    if path.parent == Path("/snap/bin"):
        snap = Path("/snap") / path.name.split(".")[0] / "current"
        return AppLocation(app, path, snap if snap.is_dir() else None)

    program = Path(os.path.realpath(path))
    return AppLocation(app, program, install_folder(program))


def _programs(query: str) -> list[AppLocation]:
    typed = fold(query).strip()
    if not typed:
        return []
    found: dict[str, Path] = {}
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        try:
            entries = sorted(Path(directory).iterdir())
        except OSError:
            continue
        for path in entries:
            if path.name in found or not fold(path.name).startswith(typed):
                continue
            if path.is_file() and os.access(path, os.X_OK):
                found[path.name] = path
    ordered = sorted(found, key=lambda name: (fold(name) != typed, len(name), name))[:MAX_PROGRAMS]
    locations = []
    for name in ordered:
        program = Path(os.path.realpath(found[name]))
        app = App(name, "", "Program", (str(found[name]),), (name,), ())
        locations.append(AppLocation(app, program, program.parent))
    return locations


def locate(
    query: str, apps: list[App] | None = None, limit: int = MAX_RESULTS
) -> tuple[list[AppLocation], int]:
    if not fold(query).strip():
        return [], 0
    found = matching(list_apps() if apps is None else apps, query)
    if found:
        locations, total = [resolve(app) for app in found[:limit]], len(found)
    else:
        locations = _programs(query)
        total = len(locations)
    return [replace(location, size=app_size(location)) for location in locations], total
