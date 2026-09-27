from fastapi.testclient import TestClient
import pytest
from types import SimpleNamespace

from backend.main import app, job_manager
from backend.schemas import BubbleTranslation, JobEvent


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


def test_settings_ui_language_defaults_to_vietnamese_for_legacy_config(monkeypatch):
    monkeypatch.setattr("backend.main.config.load", lambda: {
        "providers": {"anthropic": {"api_key": "", "default_model": "claude-test"}},
        "iopaint_port": 8081,
        "default_provider": "anthropic",
        "default_style": "scanlation",
    })
    monkeypatch.setattr("backend.main.resolve_font_profile", lambda *args, **kwargs: None)

    response = TestClient(app).get("/api/settings")

    assert response.status_code == 200
    assert response.json()["ui_language"] == "vi"


def test_settings_invalid_saved_ui_language_falls_back_to_vietnamese(monkeypatch):
    monkeypatch.setattr("backend.main.config.load", lambda: {
        "providers": {"anthropic": {"api_key": "", "default_model": "claude-test"}},
        "iopaint_port": 8081,
        "default_provider": "anthropic",
        "default_style": "scanlation",
        "ui_language": "fr",
    })
    monkeypatch.setattr("backend.main.resolve_font_profile", lambda *args, **kwargs: None)

    response = TestClient(app).get("/api/settings")

    assert response.status_code == 200
    assert response.json()["ui_language"] == "vi"


def test_settings_persists_english_ui_language(monkeypatch):
    saved = {}
    monkeypatch.setattr("backend.main.config.save", lambda cfg: saved.update(cfg))

    response = TestClient(app).put("/api/settings", json={
        "providers": {"anthropic": {"api_key": "", "default_model": "claude-test"}},
        "iopaint_port": 8081,
        "default_provider": "anthropic",
        "default_style": "scanlation",
        "default_target_language": "vi",
        "ui_language": "en",
    })

    assert response.status_code == 200
    assert response.json()["ui_language"] == "en"
    assert saved["ui_language"] == "en"


def test_settings_rejects_unknown_ui_language():
    response = TestClient(app).put("/api/settings", json={
        "providers": {"anthropic": {"api_key": "", "default_model": "claude-test"}},
        "iopaint_port": 8081,
        "default_provider": "anthropic",
        "default_style": "scanlation",
        "default_target_language": "vi",
        "ui_language": "fr",
    })

    assert response.status_code == 422


def test_job_event_includes_localization_descriptor_without_breaking_message():
    event = JobEvent(
        type="ocr_started",
        job_id="job-1",
        page=2,
        total=5,
        message="OCR ...",
        job_kind="ocr",
    )

    assert event.message == "OCR ..."
    assert event.message_descriptor is not None
    assert event.message_descriptor.key == "job.ocr.ocr_started"
    assert event.message_descriptor.params == {"page": 2, "total": 5, "jobKind": "ocr"}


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


def test_font_match_reports_missing_glyphs_and_recommends_compatible_font(
    monkeypatch,
):
    current = SimpleNamespace(id="font:current", path="current.ttf")
    fallback_payload = {
        "id": "font:fallback",
        "family": "Fallback",
        "style": "Regular",
    }
    fallback = SimpleNamespace(
        id="font:fallback",
        public_dict=lambda: fallback_payload,
    )
    rescans = {"count": 0}

    monkeypatch.setattr(
        "backend.main.refresh_discovered_fonts",
        lambda: rescans.update(count=rescans["count"] + 1) or (),
    )
    monkeypatch.setattr(
        "backend.main.resolve_font_profile",
        lambda font_id, role: current if font_id == current.id else None,
    )
    monkeypatch.setattr(
        "backend.main.font_missing_characters",
        lambda _path, _characters: ("☆",),
    )
    monkeypatch.setattr(
        "backend.main.compatible_font_profiles",
        lambda _characters, role: (fallback,),
    )

    response = TestClient(app).post(
        "/api/fonts/match",
        json={
            "text": "Xin chào☆",
            "role": "dialogue",
            "current_font_id": current.id,
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "current_font_id": current.id,
        "missing_glyphs": ["☆"],
        "fonts": [fallback_payload],
        "recommended_font_id": fallback.id,
    }
    assert rescans["count"] == 1


def test_font_match_rejects_unknown_role():
    response = TestClient(app).post(
        "/api/fonts/match",
        json={"text": "Xin chào", "role": "sound_effect"},
    )

    assert response.status_code == 422


def test_translate_job_passes_validated_source_options_to_worker(monkeypatch):
    captured = {}

    class FakeThread:
        def __init__(self, *, target, args, daemon):
            captured["target"] = target
            captured["args"] = args
            captured["daemon"] = daemon
            self.args = args

        def start(self):
            captured["started"] = True
            job_manager.release_chapter(self.args[0])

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
    assert captured["args"][5:] == ("en", "ltr", "fr", False, None)
    assert captured["daemon"] is True
    assert captured["started"] is True


def test_translate_job_passes_ignore_review_warnings_to_worker(monkeypatch):
    captured = {}

    class FakeThread:
        def __init__(self, *, target, args, daemon):
            captured["args"] = args
            self.args = args

        def start(self):
            job_manager.release_chapter(self.args[0])

    monkeypatch.setattr("backend.main.Thread", FakeThread)

    response = TestClient(app).post(
        "/api/jobs/translate",
        json={
            "folder_path": "chapter",
            "ignore_review_warnings": True,
        },
)
    assert response.status_code == 200
    assert captured["args"][-2] is True
    assert captured["args"][-1] is None


@pytest.mark.parametrize("value", [None, 1, "true"])
def test_translate_job_rejects_non_boolean_review_override(value):
    response = TestClient(app).post(
        "/api/jobs/translate",
        json={
            "folder_path": "chapter",
            "ignore_review_warnings": value,
        },
    )

    assert response.status_code == 422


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
