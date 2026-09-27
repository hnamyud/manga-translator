import json
from pathlib import Path

from backend.schemas import SaveSettingsRequest, SettingsResponse
from pipeline import config


EXPECTED_EASYOCR: dict = {}


def test_default_config_has_engine_defaults():
    assert config.DEFAULT_CONFIG["ocr"] == {"engine": "auto"}
    assert config.DEFAULT_CONFIG["inpaint"] == {"engine": "iopaint_lama"}


def test_invalid_engines_are_normalized(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("MANGA_TRANSLATOR_DATA_DIR", str(tmp_path))
    config.save({"ocr": {"engine": "paddleocr"}, "inpaint": {"engine": "sd"}})
    loaded = config.load()
    assert loaded["ocr"]["engine"] == "auto"
    assert loaded["inpaint"]["engine"] == "iopaint_lama"


def test_valid_engines_roundtrip(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("MANGA_TRANSLATOR_DATA_DIR", str(tmp_path))
    config.save({"ocr": {"engine": "hayai"}, "inpaint": {"engine": "aot"}})
    loaded = config.load()
    assert loaded["ocr"]["engine"] == "hayai"
    assert loaded["inpaint"]["engine"] == "aot"


def test_legacy_ocr_keys_are_retired_on_load(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("MANGA_TRANSLATOR_DATA_DIR", str(tmp_path))
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "default_provider": "google",
                "ocr": {
                    "english": {
                        "provider": "mit48px",
                        "device": "cuda",
                    },
                    "easyocr": {"device": "cpu"},
                },
                "text_detection": {
                    "engine": "paddleocr",
                    "english_profile": "legacy",
                },
            }
        ),
        encoding="utf-8",
    )

    loaded = config.load()

    assert loaded["default_provider"] == "google"
    assert loaded["ocr"] == {"engine": "auto"}
    assert loaded["text_detection"]["engine"] == "comic_onnx"
    assert "english_profile" not in loaded["text_detection"]


def test_save_writes_only_canonical_ocr_engine_configuration(
    monkeypatch,
    tmp_path: Path,
):
    monkeypatch.setenv("MANGA_TRANSLATOR_DATA_DIR", str(tmp_path))

    config.save(
        {
            "ocr": {"english": {"provider": "paddleocr"},
                    "easyocr": {"device": "cpu"}},
            "text_detection": {"engine": "comic_onnx"},
        }
    )

    saved = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert saved["ocr"] == {"engine": "auto"}


def test_settings_schemas_preserve_easyocr_configuration():
    common = {
        "providers": {},
        "iopaint_port": 8081,
        "default_provider": "anthropic",
        "default_style": "scanlation",
    }

    response = SettingsResponse(**common, ocr={})
    request = SaveSettingsRequest(**common, ocr={})

    assert response.model_dump()["ocr"] == {}
    assert request.model_dump()["ocr"] == {}
