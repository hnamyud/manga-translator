import json
from pathlib import Path

from backend.schemas import SaveSettingsRequest, SettingsResponse
from pipeline import config


EXPECTED_ENGLISH_OCR = {
    "provider": "paddleocr",
    "runtime": "onnxruntime",
    "detector_model": "PP-OCRv5_mobile_det",
    "recognizer_model": "en_PP-OCRv5_mobile_rec",
    "device": "cpu",
    "secondary_detection": True,
    "fallback_provider": "easyocr",
}


def test_default_config_selects_bundled_paddleocr_for_english():
    assert config.DEFAULT_CONFIG["ocr"]["english"] == EXPECTED_ENGLISH_OCR


def test_old_config_deep_merges_new_english_ocr_defaults(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("MANGA_TRANSLATOR_DATA_DIR", str(tmp_path))
    (tmp_path / "config.json").write_text(
        json.dumps({"default_provider": "google"}),
        encoding="utf-8",
    )

    loaded = config.load()

    assert loaded["default_provider"] == "google"
    assert loaded["ocr"]["english"] == EXPECTED_ENGLISH_OCR


def test_settings_schemas_preserve_additive_ocr_configuration():
    common = {
        "providers": {},
        "iopaint_port": 8081,
        "default_provider": "anthropic",
        "default_style": "scanlation",
    }

    response = SettingsResponse(**common, ocr={"english": EXPECTED_ENGLISH_OCR})
    request = SaveSettingsRequest(**common, ocr={"english": EXPECTED_ENGLISH_OCR})

    assert response.model_dump()["ocr"]["english"] == EXPECTED_ENGLISH_OCR
    assert request.model_dump()["ocr"]["english"] == EXPECTED_ENGLISH_OCR
