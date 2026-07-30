import json
from pathlib import Path

from backend.schemas import SaveSettingsRequest, SettingsResponse
from pipeline import config


EXPECTED_EASYOCR = {"device": "cpu"}


def test_default_config_selects_easyocr_for_non_japanese_languages():
    assert config.DEFAULT_CONFIG["ocr"] == {"easyocr": EXPECTED_EASYOCR}


def test_old_provider_config_is_normalized_to_easyocr(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("MANGA_TRANSLATOR_DATA_DIR", str(tmp_path))
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "default_provider": "google",
                "ocr": {
                    "english": {
                        "provider": "mit48px",
                        "device": "cuda",
                    }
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
    assert loaded["ocr"] == {"easyocr": EXPECTED_EASYOCR}
    assert loaded["text_detection"]["engine"] == "comic_onnx"
    assert "english_profile" not in loaded["text_detection"]


def test_save_writes_only_canonical_easyocr_configuration(
    monkeypatch,
    tmp_path: Path,
):
    monkeypatch.setenv("MANGA_TRANSLATOR_DATA_DIR", str(tmp_path))

    config.save(
        {
            "ocr": {"english": {"provider": "paddleocr"}},
            "text_detection": {"engine": "comic_onnx"},
        }
    )

    saved = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert saved["ocr"] == {"easyocr": EXPECTED_EASYOCR}


def test_settings_schemas_preserve_easyocr_configuration():
    common = {
        "providers": {},
        "iopaint_port": 8081,
        "default_provider": "anthropic",
        "default_style": "scanlation",
    }

    response = SettingsResponse(**common, ocr={"easyocr": EXPECTED_EASYOCR})
    request = SaveSettingsRequest(**common, ocr={"easyocr": EXPECTED_EASYOCR})

    assert response.model_dump()["ocr"]["easyocr"] == EXPECTED_EASYOCR
    assert request.model_dump()["ocr"]["easyocr"] == EXPECTED_EASYOCR
