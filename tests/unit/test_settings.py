import stat

import pytest

from dirseek.settings import default_settings, ensure_dirs, load_settings


def test_default_settings_use_xdg_variables(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "c"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "d"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "k"))
    settings = default_settings()
    assert settings.config_dir == tmp_path / "c" / "dirseek"
    assert settings.db_path == tmp_path / "d" / "dirseek" / "dirseek.db"
    assert settings.cache_dir == tmp_path / "k" / "dirseek"


def test_default_settings_fall_back_to_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    for variable in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(variable, raising=False)
    settings = default_settings()
    assert settings.config_dir == tmp_path / ".config" / "dirseek"
    assert settings.data_dir == tmp_path / ".local" / "share" / "dirseek"


def test_load_settings_without_file_keeps_defaults(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    settings = load_settings(default_settings())
    assert settings.max_file_size_mb == 50
    assert settings.max_pdf_pages == 200


def _settings_with_config(monkeypatch, tmp_path, content):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    settings = default_settings()
    settings.config_dir.mkdir(parents=True)
    settings.config_path.write_text(content, encoding="utf-8")
    return settings


def test_load_settings_reads_overrides(monkeypatch, tmp_path):
    base = _settings_with_config(monkeypatch, tmp_path, "max_file_size_mb = 10\n")
    loaded = load_settings(base)
    assert loaded.max_file_size_mb == 10
    assert loaded.max_pdf_pages == 200


@pytest.mark.parametrize(
    "content",
    ["max_pdf_pages = 0\n", "max_pdf_pages = 'x'\n", "nepoznato = 1\n"],
)
def test_load_settings_rejects_invalid_values(monkeypatch, tmp_path, content):
    base = _settings_with_config(monkeypatch, tmp_path, content)
    with pytest.raises(ValueError):
        load_settings(base)


def test_ensure_dirs_creates_private_directories(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "c"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "d"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "k"))
    settings = default_settings()
    ensure_dirs(settings)
    for path in (settings.config_dir, settings.data_dir, settings.cache_dir):
        assert stat.S_IMODE(path.stat().st_mode) == 0o700


def test_load_settings_reads_ignore_list(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    base = default_settings()
    base.config_dir.mkdir(parents=True)
    base.config_path.write_text('ignore = ["Downloads/winlibs*", "*.log.txt"]\n')

    assert load_settings(base).ignore == ("Downloads/winlibs*", "*.log.txt")


@pytest.mark.parametrize("content", ['ignore = "x"\n', 'ignore = [""]\n', "ignore = [1]\n"])
def test_load_settings_rejects_invalid_ignore(monkeypatch, tmp_path, content):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    base = default_settings()
    base.config_dir.mkdir(parents=True)
    base.config_path.write_text(content)

    with pytest.raises(ValueError):
        load_settings(base)


def test_load_settings_reads_second_opinion_options(monkeypatch, tmp_path):
    base = _settings_with_config(
        monkeypatch,
        tmp_path,
        'second_opinion = false\nollama_model = " gemma3:4b "\nollama_url = "http://h:1"\n',
    )
    loaded = load_settings(base)
    assert loaded.second_opinion is False
    assert loaded.ollama_model == "gemma3:4b"
    assert loaded.ollama_url == "http://h:1"
    assert default_settings().second_opinion is True


@pytest.mark.parametrize(
    "content",
    ["second_opinion = 1\n", "second_opinion = 'da'\n", "ollama_model = ''\n", "ollama_url = 5\n"],
)
def test_load_settings_rejects_invalid_second_opinion(monkeypatch, tmp_path, content):
    base = _settings_with_config(monkeypatch, tmp_path, content)
    with pytest.raises(ValueError):
        load_settings(base)


@pytest.mark.parametrize(("content", "expected"), [("", True), ("watch = false\n", False)])
def test_load_settings_reads_watch(monkeypatch, tmp_path, content, expected):
    assert load_settings(_settings_with_config(monkeypatch, tmp_path, content)).watch is expected


def test_load_settings_rejects_invalid_watch(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="watch"):
        load_settings(_settings_with_config(monkeypatch, tmp_path, "watch = 'yes'\n"))
