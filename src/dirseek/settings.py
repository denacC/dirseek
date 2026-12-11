import dataclasses
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

APP_NAME = "dirseek"


@dataclass(frozen=True)
class Settings:
    config_dir: Path
    data_dir: Path
    cache_dir: Path
    max_file_size_mb: int = 50
    max_pdf_pages: int = 200
    ignore: tuple[str, ...] = ()
    embedding_model: str = "BAAI/bge-m3"
    device: str = "auto"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_threshold: float = 0.05
    second_opinion: bool = True
    watch: bool = True
    ollama_model: str = "qwen3.5:4b"
    ollama_url: str = "http://127.0.0.1:11434"

    @property
    def config_path(self) -> Path:
        return self.config_dir / "config.toml"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "dirseek.db"


def _xdg_dir(variable: str, fallback: str) -> Path:
    value = os.environ.get(variable)
    base = Path(value) if value else Path.home() / fallback
    return base / APP_NAME


def default_settings() -> Settings:
    return Settings(
        config_dir=_xdg_dir("XDG_CONFIG_HOME", ".config"),
        data_dir=_xdg_dir("XDG_DATA_HOME", ".local/share"),
        cache_dir=_xdg_dir("XDG_CACHE_HOME", ".cache"),
    )


def load_settings(settings: Settings) -> Settings:
    if not settings.config_path.exists():
        return settings
    with settings.config_path.open("rb") as handle:
        raw = tomllib.load(handle)

    allowed = {
        "max_file_size_mb",
        "max_pdf_pages",
        "ignore",
        "embedding_model",
        "device",
        "reranker_model",
        "rerank_threshold",
        "second_opinion",
        "watch",
        "ollama_model",
        "ollama_url",
    }
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown settings in config.toml: {sorted(unknown)}")
    values = dict(raw)
    for key, value in raw.items():
        if key == "ignore":
            if not isinstance(value, list) or not all(
                isinstance(item, str) and item.strip() for item in value
            ):
                raise ValueError("Setting 'ignore' must be a list of non-empty strings.")
            values[key] = tuple(item.strip() for item in value)
        elif key == "rerank_threshold":
            if isinstance(value, bool) or not isinstance(value, int | float) or not (
                0.0 <= value <= 1.0
            ):
                raise ValueError("Setting 'rerank_threshold' must be a number between 0 and 1.")
            values[key] = float(value)
        elif key in {"second_opinion", "watch"}:
            if not isinstance(value, bool):
                raise ValueError(f"Setting '{key}' must be true or false.")
        elif key in {"embedding_model", "device", "reranker_model", "ollama_model", "ollama_url"}:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Setting '{key}' must be a non-empty string.")
            values[key] = value.strip()
        elif not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"Setting '{key}' must be a positive integer.")
    return dataclasses.replace(settings, **values)


def ensure_dirs(settings: Settings) -> None:
    for path in (settings.config_dir, settings.data_dir, settings.cache_dir):
        path.mkdir(parents=True, exist_ok=True, mode=0o700)
        path.chmod(0o700)


def default_mount_dir() -> Path:
    return Path.home() / "dirseek"
