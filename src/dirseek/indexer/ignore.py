import os
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

DEFAULT_IGNORED_DIRS = frozenset({
    "node_modules",
    "bower_components",
    "jspm_packages",
    "vendor",
    "venv",
    "virtualenv",
    "site-packages",
    "dist-packages",
    "__pycache__",
    "dist",
    "build",
    "target",
    "coverage",
    "htmlcov",
})

DEFAULT_IGNORED_DIR_PATTERNS = (
    "*.egg-info",
    "cmake-build-*",
)

BOILERPLATE_STEMS = frozenset({
    "LICENSE",
    "LICENCE",
    "COPYING",
    "CHANGELOG",
    "CHANGES",
    "HISTORY",
    "CONTRIBUTING",
    "CONTRIBUTORS",
    "CODE_OF_CONDUCT",
    "SECURITY",
    "AUTHORS",
    "NOTICE",
    "THIRD_PARTY_NOTICES",
})


@dataclass(frozen=True)
class Rule:
    base: Path
    pattern: str
    dir_only: bool
    anchored: bool

    @classmethod
    def parse(cls, base: Path, line: str) -> "Rule | None":
        text = line.strip()
        if not text or text.startswith(("#", "!")):
            return None
        dir_only = text.endswith("/")
        text = text.rstrip("/")
        anchored = "/" in text
        text = text.lstrip("/")
        if not text:
            return None
        return cls(base, text, dir_only, anchored)

    def matches(self, path: Path, is_dir: bool) -> bool:
        if self.dir_only and not is_dir:
            return False
        if not self.anchored:
            return fnmatchcase(path.name, self.pattern)
        try:
            relative = path.relative_to(self.base).as_posix()
        except ValueError:
            return False
        return fnmatchcase(relative, self.pattern) or fnmatchcase(
            relative, self.pattern.removeprefix("**/")
        )


def parse_rules(base: Path, lines: Iterable[str]) -> list[Rule]:
    return [rule for line in lines if (rule := Rule.parse(base, line)) is not None]


def read_gitignore(directory: Path) -> list[Rule]:
    try:
        text = (directory / ".gitignore").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return parse_rules(directory, text.splitlines())


def is_default_ignored_dir(name: str) -> bool:
    return name in DEFAULT_IGNORED_DIRS or any(
        fnmatchcase(name, pattern) for pattern in DEFAULT_IGNORED_DIR_PATTERNS
    )


def is_boilerplate_file(name: str) -> bool:
    stem = name.split(".", 1)[0].upper().replace("-", "_")
    return stem in BOILERPLATE_STEMS


def is_ignored(path: Path, is_dir: bool, rules: Iterable[Rule]) -> bool:
    if is_dir and is_default_ignored_dir(path.name):
        return True
    if not is_dir and is_boilerplate_file(path.name):
        return True
    return any(rule.matches(path, is_dir) for rule in rules)


SOFTWARE_MARKER_DIRS = frozenset({"bin", "lib"})
BINARY_SUFFIXES = frozenset({
    ".so", ".dll", ".dylib", ".jar", ".a", ".lib", ".exe", ".pyd", ".node", ".class",
})
BINARY_MAGIC = (b"\x7fELF", b"MZ", b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe")
MAX_BINARY_PROBES = 256
MAX_BINARY_DEPTH = 3


def _is_binary_artifact(path: Path) -> bool:
    name = path.name.lower()
    if path.suffix.lower() in BINARY_SUFFIXES or ".so." in name:
        return True
    try:
        with path.open("rb") as handle:
            head = handle.read(4)
    except OSError:
        return False
    return head.startswith(BINARY_MAGIC)


def _has_binary_artifacts(directory: Path) -> bool:
    pending = [(directory, 0)]
    probed = 0
    while pending:
        current, depth = pending.pop()
        try:
            with os.scandir(current) as iterator:
                entries = list(iterator)
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    if depth < MAX_BINARY_DEPTH:
                        pending.append((Path(entry.path), depth + 1))
                    continue
                if not entry.is_file(follow_symlinks=False):
                    continue
            except OSError:
                continue
            probed += 1
            if probed > MAX_BINARY_PROBES:
                return False
            if _is_binary_artifact(Path(entry.path)):
                return True
    return False


def looks_like_software_install(directory: Path, subdirectory_names: Iterable[str]) -> bool:
    if (directory / "pyvenv.cfg").is_file():
        return True
    if not set(subdirectory_names) >= SOFTWARE_MARKER_DIRS:
        return False
    return any(_has_binary_artifacts(directory / name) for name in sorted(SOFTWARE_MARKER_DIRS))
