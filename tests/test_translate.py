from pathlib import Path
import sys
import types

import pytest

from pipeline import translate
from pipeline.models import PageMetadata, Region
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


def test_parse_response_canonicalizes_star_and_heart_variants():
    raw = '[{"id": 1, "text": "Được thôi★️♥️"}]'

    result = translate._parse_response(raw)

    assert result == {1: "Được thôi☆♡"}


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

    monkeypatch.setitem(
        sys.modules,
        "anthropic",
        types.SimpleNamespace(Anthropic=FakeClient),
    )

    result = translate._call_anthropic([bubble], "scanlation", "sk-ant-test", "claude-test")
    assert result == {7: "Khoan đã"}


def test_build_region_user_message_excludes_sfx_regions_by_default():
    regions = [
        Region(
            id="p001_b001",
            numeric_id=1,
            type="dialogue",
            bbox=(10, 20, 110, 120),
            text_boxes=((20, 30, 100, 110),),
            source_text="待って",
            confidence=1.0,
            reading_order=1,
        ),
        Region(
            id="p001_s001",
            numeric_id=2,
            type="sfx",
            bbox=(20, 30, 120, 130),
            source_text="ドカッ",
            confidence=1.0,
            reading_order=2,
        ),
    ]

    message = translate._build_region_user_message(regions, "vi")

    assert "Translate these manga text regions into Vietnamese." in message
    assert "Dịch các vùng text manga" not in message
    assert '"id": "p001_b001"' in message
    assert '"type": "dialogue"' in message
    assert '"text": "待って"' in message
    assert "p001_s001" not in message
    assert "ドカッ" not in message


def test_translation_prompts_resolve_source_and_target_language_names():
    bubble = BubbleBox(id=1, x=0, y=0, w=10, h=10, text_jp="Wait")

    user_message = translate._build_user_message([bubble], "es")
    system_prompt = translate.build_style_prompt(
        "literal",
        target_lang="en",
        source_lang="ja",
    )

    assert "into Spanish" in user_message
    assert "Translate from Japanese into English." in system_prompt
    assert "Vietnamese" not in user_message
    assert "Vietnamese" not in system_prompt


def test_translation_prompt_requires_canonical_ornaments_to_be_preserved():
    system_prompt = translate.build_style_prompt(
        "literal",
        target_lang="vi",
        source_lang="ja",
    )

    assert "☆ and ♡ exactly" in system_prompt
    assert "never translate it into words" in system_prompt
    assert "Do not censor, soften, euphemize, or sanitize" in system_prompt


def test_build_region_user_message_canonicalizes_source_ornaments():
    region = Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(0, 0, 40, 40),
        text_boxes=((5, 5, 35, 35),),
        source_text="ねじるわよ★️♥",
    )

    message = translate._build_region_user_message([region], "vi")

    assert '"text": "ねじるわよ☆♡"' in message
    assert "★" not in message
    assert "♥" not in message


def test_build_region_user_message_excludes_empty_source_text_regions():
    regions = [
        Region(
            id="p001_b001",
            numeric_id=1,
            type="dialogue",
            bbox=(0, 0, 10, 10),
            text_boxes=((1, 1, 9, 9),),
            source_text="待って",
            reading_order=1,
        ),
        Region(
            id="p001_b002",
            numeric_id=2,
            type="dialogue",
            bbox=(10, 10, 20, 20),
            source_text="  ",
            reading_order=2,
        ),
    ]

    message = translate._build_region_user_message(regions, "vi")

    assert '"id": "p001_b001"' in message
    assert "p001_b002" not in message


def test_translation_text_regions_excludes_none_source_text_without_crashing():
    regions = [
        Region.from_dict({
            "id": "p001_b001",
            "numeric_id": 1,
            "type": "dialogue",
            "bbox": [0, 0, 10, 10],
            "source_text": None,
        }),
        Region(
            id="p001_b002",
            numeric_id=2,
            type="dialogue",
            bbox=(10, 10, 20, 20),
            text_boxes=((11, 11, 19, 19),),
            source_text="待って",
            reading_order=2,
        ),
    ]

    result = translate._translation_text_regions(regions)

    assert [region.id for region in result] == ["p001_b002"]


def test_translation_text_regions_excludes_sfx_regions():
    regions = [
        Region(
            id="p001_s001",
            numeric_id=1,
            type="sfx",
            bbox=(0, 0, 10, 10),
            source_text="ドカッ",
        ),
        Region(
            id="p001_b001",
            numeric_id=2,
            type="dialogue",
            bbox=(10, 10, 20, 20),
            text_boxes=((11, 11, 19, 19),),
            source_text="待って",
        ),
    ]

    result = translate._translation_text_regions(regions)

    assert [region.id for region in result] == ["p001_b001"]


def test_translation_text_regions_excludes_review_regions():
    region = Region(
        id="p001_b001",
        numeric_id=1,
        type="ambient",
        bbox=(0, 0, 40, 40),
        text_boxes=((5, 5, 35, 35),),
        source_text="待って",
        processing_state="review",
        review_reasons=["ambiguous_owner"],
    )

    assert translate._translation_text_regions([region]) == []


def test_parse_region_response_handles_string_ids_and_translations_wrapper():
    raw = '{"translations":[{"id":"p001_b001","text":"Khoan đã"}]}'

    result = translate._parse_region_response(raw)

    assert result == {"p001_b001": "Khoan đã"}


def test_region_cache_key_changes_when_source_text_changes():
    page_a = PageMetadata(
        page_id="001",
        image_path="input/001.png",
        clean_image_path="output/chapter/clean_pages/001.png",
        regions=[
            Region(
                id="p001_b001",
                numeric_id=1,
                type="dialogue",
                bbox=(0, 0, 10, 10),
                text_boxes=((1, 1, 9, 9),),
                source_text="待って",
                reading_order=1,
            )
        ],
    )
    page_b = PageMetadata(
        page_id="001",
        image_path="input/001.png",
        clean_image_path="output/chapter/clean_pages/001.png",
        regions=[
            Region(
                id="p001_b001",
                numeric_id=1,
                type="dialogue",
                bbox=(0, 0, 10, 10),
                text_boxes=((1, 1, 9, 9),),
                source_text="行け",
                reading_order=1,
            )
        ],
    )

    key_a = translate._region_cache_key(page_a, "vi", "anthropic", "claude-test", "scanlation", "")
    key_b = translate._region_cache_key(page_b, "vi", "anthropic", "claude-test", "scanlation", "")

    assert key_a != key_b
    assert key_a.startswith("regions:")


def test_region_cache_key_changes_when_base_url_changes():
    page = PageMetadata(
        page_id="001",
        image_path="input/001.png",
        clean_image_path="output/chapter/clean_pages/001.png",
        regions=[
            Region(
                id="p001_b001",
                numeric_id=1,
                type="dialogue",
                bbox=(0, 0, 10, 10),
                text_boxes=((1, 1, 9, 9),),
                source_text="待って",
                reading_order=1,
            )
        ],
    )

    key_a = translate._region_cache_key(
        page, "vi", "openai", "gpt-test", "scanlation", "https://one.example/v1"
    )
    key_b = translate._region_cache_key(
        page, "vi", "openai", "gpt-test", "scanlation", "https://two.example/v1"
    )

    assert key_a != key_b


def test_translate_regions_cache_hit_returns_string_keys_without_provider_call(monkeypatch):
    page = PageMetadata(
        page_id="001",
        image_path="input/001.png",
        clean_image_path="output/chapter/clean_pages/001.png",
        regions=[
            Region(
                id="p001_b001",
                numeric_id=1,
                type="dialogue",
                bbox=(0, 0, 10, 10),
                text_boxes=((1, 1, 9, 9),),
                source_text="待って",
                reading_order=1,
            )
        ],
    )

    monkeypatch.setattr(translate._cfg, "resolve_api_key", lambda provider, cfg=None: "sk-ant-test")
    monkeypatch.setattr(translate._cfg, "get_provider_cfg", lambda provider, cfg=None: {"default_model": "claude-test"})
    monkeypatch.setattr(translate, "_region_cache_key", lambda *a: "regions:test")
    monkeypatch.setattr(translate, "_cache_get", lambda key: {1: "Khoan đã"})

    def fail_provider(*args):
        raise AssertionError("provider should not be called on cache hit")

    monkeypatch.setattr(translate, "_call_anthropic_regions", fail_provider)

    result = translate.translate_regions(page, provider="anthropic")

    assert result == {"1": "Khoan đã"}


def test_translate_regions_cache_miss_dispatches_and_writes_cache(monkeypatch):
    page = PageMetadata(
        page_id="001",
        image_path="input/001.png",
        clean_image_path="output/chapter/clean_pages/001.png",
        regions=[
            Region(
                id="p001_b001",
                numeric_id=1,
                type="dialogue",
                bbox=(0, 0, 10, 10),
                text_boxes=((1, 1, 9, 9),),
                source_text="待って",
                reading_order=1,
            )
        ],
    )
    written = {}
    seen = {}

    monkeypatch.setattr(translate._cfg, "resolve_api_key", lambda provider, cfg=None: "sk-ant-test")
    monkeypatch.setattr(translate._cfg, "get_provider_cfg", lambda provider, cfg=None: {"default_model": "claude-test"})
    monkeypatch.setattr(translate, "_region_cache_key", lambda *a: "regions:test")
    monkeypatch.setattr(translate, "_cache_get", lambda key: None)
    monkeypatch.setattr(translate, "_cache_set", lambda key, result: written.update({key: result}))

    def fake_anthropic(regions, target_lang, style, api_key, model):
        seen.update({
            "region_ids": [region.id for region in regions],
            "target_lang": target_lang,
            "style": style,
            "api_key": api_key,
            "model": model,
        })
        return {"p001_b001": "Khoan đã"}

    monkeypatch.setattr(translate, "_call_anthropic_regions", fake_anthropic)

    result = translate.translate_regions(page, target_lang="vi", provider="anthropic")

    assert result == {"p001_b001": "Khoan đã"}
    assert seen == {
        "region_ids": ["p001_b001"],
        "target_lang": "vi",
        "style": "scanlation",
        "api_key": "sk-ant-test",
        "model": "claude-test",
    }
    assert written == {"regions:test": {"p001_b001": "Khoan đã"}}


def test_translate_regions_rejects_invalid_provider():
    page = PageMetadata(
        page_id="001",
        image_path="input/001.png",
        clean_image_path="output/chapter/clean_pages/001.png",
        regions=[
            Region(
                id="p001_b001",
                numeric_id=1,
                type="dialogue",
                bbox=(0, 0, 10, 10),
                text_boxes=((1, 1, 9, 9),),
                source_text="待って",
                reading_order=1,
            )
        ],
    )

    with pytest.raises(ValueError, match="Provider không hợp lệ"):
        translate.translate_regions(page, provider="bad")
