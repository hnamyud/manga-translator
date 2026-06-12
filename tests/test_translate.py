from pathlib import Path

import pytest

from pipeline import translate
from pipeline.ocr import BubbleBox


# ── _cache_key now takes provider+model+style ─────────────────────────────────

def test_translate_page_falls_back_to_scanlation_for_unknown_style(monkeypatch, tmp_path: Path):
    image_path = tmp_path / "page.png"
    image_path.write_bytes(b"not used")
    bubble = BubbleBox(id=1, x=0, y=0, w=10, h=10, text_jp="こんにちは")

    monkeypatch.setattr(translate, "_cache_key", lambda *a: "key:test")
    monkeypatch.setattr(translate, "_cache_get", lambda key: None)
    monkeypatch.setattr(translate, "_cache_set", lambda key, result: None)

    # Provide a key via the config resolver so translate_page doesn't raise
    monkeypatch.setattr(translate._cfg, "resolve_api_key", lambda provider, cfg=None: "sk-ant-test")
    monkeypatch.setattr(translate._cfg, "get_provider_cfg", lambda provider, cfg=None: {
        "default_model": "claude-test",
    })

    seen = {}

    def fake_anthropic(bubbles, style, api_key, model):
        seen["style"] = style
        return {1: "Xin chao"}

    monkeypatch.setattr(translate, "_call_anthropic", fake_anthropic)

    result = translate.translate_page(image_path, [bubble], "unknown", provider="anthropic")
    assert result == {1: "Xin chao"}
    assert seen["style"] == "scanlation"



# ── _parse_response handles {translations:[...]} wrapper ─────────────────────

def test_parse_response_handles_translations_object():
    raw = '{"translations":[{"id":"7","text":"Khoan da"}]}'
    result = translate._parse_response(raw)
    assert result == {7: "Khoan da"}


def test_parse_response_handles_bare_array():
    raw = '[{"id": 1, "text": "Xin chào"}]'
    result = translate._parse_response(raw)
    assert result == {1: "Xin chào"}


def test_parse_response_strips_code_fences():
    raw = "```json\n[{\"id\": 2, \"text\": \"Ổn thôi\"}]\n```"
    result = translate._parse_response(raw)
    assert result == {2: "Ổn thôi"}


# ── _call_anthropic integration (mocked) ────────────────────────────────────

def test_call_anthropic_parses_response(monkeypatch):
    bubble = BubbleBox(id=7, x=0, y=0, w=10, h=10, text_jp="待って")

    class FakeContent:
        text = '[{"id": 7, "text": "Khoan đã"}]'

    class FakeMessages:
        def create(self, **kwargs):
            return type("Response", (), {"content": [FakeContent()]})()

    class FakeClient:
        def __init__(self, api_key):
            self.messages = FakeMessages()

    import anthropic as _anthropic
    monkeypatch.setattr(_anthropic, "Anthropic", FakeClient)

    result = translate._call_anthropic([bubble], "scanlation", "sk-ant-test", "claude-test")
    assert result == {7: "Khoan đã"}
