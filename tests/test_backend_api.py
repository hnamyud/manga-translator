from fastapi.testclient import TestClient
import pytest
from types import SimpleNamespace

from backend.main import app
from backend.schemas import BubbleTranslation


def test_health_returns_ok():
    client = TestClient(app)

    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_bubble_translation_keeps_dynamic_fields_and_legacy_aliases_in_sync():
    legacy = BubbleTranslation(id=1, text_jp="hello", text_vi="bonjour")
    assert legacy.source_text == "hello"
    assert legacy.translated_text == "bonjour"

    dynamic = BubbleTranslation(
        id=2,
        source_text="hello",
        translated_text="hola",
        source_language="en",
        target_language="es",
    )
    assert dynamic.text_jp == "hello"
    assert dynamic.text_vi == "hola"


def test_meta_returns_providers_and_styles():
    client = TestClient(app)

    response = client.get("/api/meta")

    assert response.status_code == 200
    data = response.json()
    assert data["providers"] == ["anthropic", "google", "openai"]
    assert "scanlation" in data["styles"]


def test_settings_round_trip(monkeypatch):
    saved = {}

    monkeypatch.setattr("backend.main.config.load", lambda: {
        "providers": {"anthropic": {"api_key": "", "default_model": "claude-test"}},
        "iopaint_port": 8081,
        "default_provider": "anthropic",
        "default_style": "scanlation",
    })
    monkeypatch.setattr("backend.main.config.save", lambda cfg: saved.update(cfg))

    client = TestClient(app)
    payload = {
        "providers": {"anthropic": {"api_key": "sk-test", "default_model": "claude-test"}},
        "iopaint_port": 8082,
        "default_provider": "anthropic",
        "default_style": "literal",
        "default_target_language": "fr",
    }

    response = client.put("/api/settings", json=payload)

    assert response.status_code == 200
    assert response.json()["default_style"] == "literal"
    assert saved["iopaint_port"] == 8082
    assert saved["default_target_language"] == "fr"


def test_target_preference_patch_preserves_newer_provider_and_render_settings(
    monkeypatch,
):
    state = {
        "providers": {
            "anthropic": {"api_key": "new-key", "default_model": "new-model"}
        },
        "rendering": {
            "dialogue_font_id": "font-new",
            "narration_font_id": "font-new",
            "case_mode": "preserve",
            "layout_engine_v2": False,
        },
        "iopaint_port": 8088,
        "default_provider": "anthropic",
        "default_style": "literal",
        "default_target_language": "vi",
    }

    def save(updated):
        state.clear()
        state.update(updated)

    monkeypatch.setattr("backend.main.config.load", lambda: dict(state))
    monkeypatch.setattr("backend.main.config.save", save)
    monkeypatch.setattr("backend.main.resolve_font_profile", lambda *args, **kwargs: None)

    response = TestClient(app).patch(
        "/api/settings/default-target-language",
        json={"target_lang": "fr"},
    )

    assert response.status_code == 200
    assert response.json()["default_target_language"] == "fr"
    assert state["providers"]["anthropic"]["api_key"] == "new-key"
    assert state["rendering"]["dialogue_font_id"] == "font-new"
    assert state["iopaint_port"] == 8088


def test_languages_returns_registry_and_active_font_capability():
    response = TestClient(app).get("/api/languages")

    assert response.status_code == 200
    data = response.json()
    assert [entry["code"] for entry in data["target_languages"]] == [
        "vi",
        "en",
        "es",
        "fr",
        "de",
        "pt",
        "id",
        "it",
    ]
    assert data["default_target_language"] == "vi"
    assert set(data["target_languages"][0]["font_support"]) == {
        "dialogue",
        "narration",
        "ready",
        "dialogue_font_id",
        "narration_font_id",
    }


def test_translate_job_passes_validated_source_options_to_worker(monkeypatch):
    captured = {}

    class FakeThread:
        def __init__(self, *, target, args, daemon):
            captured["target"] = target
            captured["args"] = args
            captured["daemon"] = daemon

        def start(self):
            captured["started"] = True

    monkeypatch.setattr("backend.main.Thread", FakeThread)
    client = TestClient(app)

    response = client.post(
        "/api/jobs/translate",
        json={
            "folder_path": "chapter",
            "source_lang": "en",
            "reading_direction": "ltr",
            "target_lang": "fr",
        },
    )

    assert response.status_code == 200
    assert captured["args"][4:] == ("en", "ltr", "fr")
    assert captured["daemon"] is True
    assert captured["started"] is True


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("source_lang", "fr"),
        ("reading_direction", "top-to-bottom"),
        ("target_lang", "zh"),
    ),
)
def test_translate_job_rejects_unsupported_source_options(field, value):
    response = TestClient(app).post(
        "/api/jobs/translate",
        json={"folder_path": "chapter", field: value},
    )

    assert response.status_code == 422


def test_translate_job_rejects_same_source_and_target():
    response = TestClient(app).post(
        "/api/jobs/translate",
        json={"folder_path": "chapter", "source_lang": "en", "target_lang": "en"},
    )

    assert response.status_code == 422


def test_export_passes_target_language_to_backend(monkeypatch):
    captured = {}

    def fake_export(folder_path, format_name, target_lang):
        captured["args"] = (folder_path, format_name, target_lang)
        return SimpleNamespace(
            archive_path="chapter-fr.cbz",
            rendered_count=1,
            preserved_count=0,
            review_count=0,
            warnings=(),
        )

    monkeypatch.setattr("backend.main.export_archive_with_summary", fake_export)
    response = TestClient(app).post(
        "/api/export",
        json={"folder_path": "chapter", "format": "CBZ", "target_lang": "fr"},
    )

    assert response.status_code == 200
    assert captured["args"] == ("chapter", "CBZ", "fr")
