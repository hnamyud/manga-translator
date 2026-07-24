from pathlib import Path

from pipeline import config


def test_config_path_uses_data_dir_env(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("MANGA_TRANSLATOR_DATA_DIR", str(tmp_path))

    path = config.get_config_path()

    assert path == tmp_path / "config.json"


def test_get_data_dir_creates_dir_if_missing(monkeypatch, tmp_path: Path):
    target = tmp_path / "nested" / "data"
    monkeypatch.setenv("MANGA_TRANSLATOR_DATA_DIR", str(target))

    result = config.get_data_dir()

    assert result == target
    assert target.is_dir()


def test_get_data_dir_falls_back_to_project_root(monkeypatch):
    monkeypatch.delenv("MANGA_TRANSLATOR_DATA_DIR", raising=False)

    result = config.get_data_dir()

    assert result == Path(config.__file__).resolve().parent.parent


def test_load_returns_independent_nested_defaults(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("MANGA_TRANSLATOR_DATA_DIR", str(tmp_path))

    first = config.load()
    first["rendering"]["dialogue_font_id"] = "user:temporary"
    second = config.load()

    assert second["rendering"]["dialogue_font_id"] == ""
    assert config.DEFAULT_CONFIG["rendering"]["dialogue_font_id"] == ""
