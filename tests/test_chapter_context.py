from __future__ import annotations

from types import SimpleNamespace

from pipeline.chapter_context import (
    ChapterContext,
    build_chapter_context,
    build_entity_extraction_prompt,
    chapter_sources,
    chunk_chapter_sources,
    context_window_hash,
    scene_context_window_payload,
    page_source_from_metadata,
)
from pipeline.models import PageMetadata, Region


def _page(page_id: str, text: str) -> PageMetadata:
    return PageMetadata(
        page_id=page_id,
        image_path=f"input/{page_id}.png",
        clean_image_path=f"output/clean/{page_id}.png",
        regions=[
            Region(
                id=f"p{page_id}_b001",
                numeric_id=1,
                type="dialogue",
                bbox=(0, 0, 20, 20),
                text_boxes=((2, 2, 18, 18),),
                source_text=text,
            ),
            Region(
                id=f"p{page_id}_s001",
                numeric_id=2,
                type="sfx",
                bbox=(20, 0, 40, 20),
                source_text="ドカッ",
            ),
        ],
    )


def test_source_conversion_uses_first_class_spans_and_excludes_sfx():
    region = SimpleNamespace(
        id="p001_b001",
        type="dialogue",
        reading_order=3,
        source_text="legacy derived text",
        spans=[
            SimpleNamespace(id="span-b", ocr_text="後", confidence=0.8, reading_order=2),
            SimpleNamespace(id="span-a", ocr_text="先", confidence=0.9, reading_order=1),
        ],
    )
    sfx = SimpleNamespace(
        id="p001_s001", type="sfx", reading_order=4, source_text="ドカッ", spans=[]
    )
    page = page_source_from_metadata(
        SimpleNamespace(page_id="001", regions=[sfx, region], image_path="secret.png")
    )

    assert [item.region_id for item in page.regions] == ["p001_b001"]
    assert [span.id for span in page.regions[0].spans] == ["span-a", "span-b"]
    assert page.regions[0].text == "先 後"
    assert "secret.png" not in str(page.to_dict())


def test_context_chunks_never_exceed_eight_pages_or_twelve_thousand_chars():
    pages = chapter_sources(_page(f"{index:03d}", "a" * 1_600) for index in range(9))
    chunks = chunk_chapter_sources(pages)

    assert len(chunks) == 2
    assert all(len(chunk.page_ids) <= 8 for chunk in chunks)
    assert all(chunk.source_char_count <= 12_000 for chunk in chunks)
    assert sum(chunk.source_char_count for chunk in chunks) == 9 * 1_600


def test_oversized_single_span_is_split_losslessly_under_character_cap():
    source = "漫画" * 6_500
    chunks = chunk_chapter_sources([page_source_from_metadata(_page("001", source))])

    assert len(chunks) == 2
    assert all(chunk.source_char_count <= 12_000 for chunk in chunks)
    assert "".join(fragment.text for chunk in chunks for fragment in chunk.fragments) == source
    assert {fragment.parts for chunk in chunks for fragment in chunk.fragments} == {2}


def test_automatic_context_never_overrides_user_locked_values():
    base = ChapterContext().with_user_locks(
        glossary={"先輩": "tiền bối"},
        canonical_names={"ミカ": "Mika"},
        register={"default": "thân mật"},
    )
    automatic = {
        "glossary": {"先輩": "đàn anh", "学校": "trường học"},
        "canonical_names": {"ミカ": "Mica", "レン": "Ren"},
        "register": {"default": "trang trọng", "レン": "cộc lốc"},
    }

    merged = base.merged_automatic(automatic)

    assert merged.glossary["先輩"] == "tiền bối"
    assert merged.glossary["学校"] == "trường học"
    assert merged.canonical_names["ミカ"] == "Mika"
    assert merged.canonical_names["レン"] == "Ren"
    assert merged.register["default"] == "thân mật"
    assert merged.register["レン"] == "cộc lốc"

    model_lock_attempt = merged.merged_automatic(
        {"glossary": [{"source": "学校", "target": "học đường", "locked": True}]}
    )
    assert "学校" not in model_lock_attempt.locked_glossary
    assert model_lock_attempt.merged_automatic(
        {"glossary": {"学校": "trường"}}
    ).glossary["学校"] == "trường"


def test_language_rebase_drops_automatic_context_and_preserves_user_locks():
    original = ChapterContext(
        source_language="ja",
        target_language="vi",
        glossary={"学校": "trường học", "先輩": "tiền bối"},
        canonical_names={"ミカ": "Mika", "レン": "Ren"},
        register={"default": "thân mật", "レン": "cộc lốc"},
        locked_glossary={"先輩"},
        locked_canonical_names={"ミカ"},
        locked_register={"default"},
        glossary_version=7,
    )

    rebased = original.rebased_for_languages("en", "vi")

    assert rebased.source_language == "en"
    assert rebased.target_language == "vi"
    assert rebased.glossary == {"先輩": "tiền bối"}
    assert rebased.canonical_names == {"ミカ": "Mika"}
    assert rebased.register == {"default": "thân mật"}
    assert rebased.locked_glossary == {"先輩"}
    assert rebased.locked_canonical_names == {"ミカ"}
    assert rebased.locked_register == {"default"}
    assert rebased.glossary_version == 8


def test_build_context_uses_text_only_prompt_and_preserves_locks():
    prompts: list[str] = []
    base = ChapterContext().with_user_locks(canonical_names={"ミカ": "Mika"})

    def extractor(prompt: str):
        prompts.append(prompt)
        return {
            "canonical_names": {"ミカ": "Mica"},
            "glossary": {"学校": "trường học"},
            "register": {"default": "thân mật"},
        }

    result = build_chapter_context([_page("001", "ミカは学校へ行く")], extractor, user_context=base)

    assert result.canonical_names["ミカ"] == "Mika"
    assert result.glossary["学校"] == "trường học"
    assert len(prompts) == 1
    assert "input/001.png" not in prompts[0]
    assert "clean/001.png" not in prompts[0]
    assert "ドカッ" not in prompts[0]


def test_context_json_hash_is_stable_across_round_trip(tmp_path):
    context = ChapterContext(
        glossary={"学校": "trường học"},
        canonical_names={"ミカ": "Mika"},
        register={"default": "thân mật"},
        locked_canonical_names={"ミカ"},
        glossary_version=4,
    )
    path = tmp_path / "chapter_context.json"
    context.write_json(path)
    loaded = ChapterContext.read_json(path)

    assert loaded.to_dict() == context.to_dict()
    assert loaded.context_hash == context.context_hash


def test_context_window_hash_changes_with_neighbor_source_text():
    current = _page("002", "いま行く")
    before_a = _page("001", "待って")
    before_b = _page("001", "急いで")

    assert context_window_hash(before_a, current, None) != context_window_hash(
        before_b, current, None
    )


def test_entity_prompt_carries_chunk_limits_as_observable_payload():
    chunk = chunk_chapter_sources([page_source_from_metadata(_page("001", "待って"))])[0]
    prompt = build_entity_extraction_prompt(chunk, ChapterContext())

    assert '"source_char_count": 3' in prompt
    assert '"page_ids": [' in prompt
    assert "TEXT-ONLY" in prompt


def test_legacy_register_migrates_to_persona_and_scene_window_falls_back_safely():
    context = ChapterContext.from_dict(
        {
            "schema_version": 1,
            "source_language": "ja",
            "target_language": "vi",
            "canonical_names": {"ミカ": "Mika"},
            "register": {"default": "thân mật", "ミカ": "cộc lốc"},
        }
    )
    page = _page("001", "ミカだ")

    assert context.schema_version == 2
    assert context.persona_defaults["default_voice"] == "thân mật"
    assert context.persona_cards
    assert scene_context_window_payload(context, [page], page) is None


def test_scene_persona_requires_confident_speaker_and_uses_relationship_timeline():
    page = _page("001", "待って")
    region_id = page.regions[0].id
    context = ChapterContext(
        persona_cards=[
            {
                "id": "mika",
                "canonical_name": "Mika",
                "aliases": ["ミカ"],
                "relationships": [{"listener_id": None, "from_scene_order": 0, "address_term": "cậu", "locked": True}],
            }
        ],
        scenes=[
            {
                "id": "scene_1",
                "order": 0,
                "region_ids": [region_id],
                "attributions": [{"region_id": region_id, "speaker_id": "mika", "confidence": 0.9}],
            }
        ],
    )

    payload = scene_context_window_payload(context, [page], page)

    assert payload is not None
    assert payload["persona_by_region"][region_id]["register"]["address_term"] == "cậu"
