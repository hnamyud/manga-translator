from __future__ import annotations

from dataclasses import dataclass, field
import json

import pytest

from pipeline.chapter_context import ChapterContext
from pipeline.models import PageMetadata, Region, TextSpan
from pipeline import translate


def _region(
    region_id: str = "p001_b001",
    text: str = "ミカは3回来ない",
) -> Region:
    return Region(
        id=region_id,
        numeric_id=1,
        type="dialogue",
        bbox=(0, 0, 100, 80),
        text_boxes=((10, 10, 90, 70),),
        source_text=text,
        translations={"vi": "stale translation"},
    )


def _page(page_id: str = "001", text: str = "ミカは3回来ない") -> PageMetadata:
    return PageMetadata(
        page_id=page_id,
        image_path=f"input/{page_id}.png",
        clean_image_path=f"output/{page_id}.png",
        regions=[_region(f"p{page_id}_b001", text)],
    )


def _context() -> ChapterContext:
    return ChapterContext(
        canonical_names={"ミカ": "Mika"},
        locked_canonical_names={"ミカ"},
    )


def _valid_payload(
    region_id: str = "p001_b001",
    span_id: str | None = None,
) -> str:
    span_id = span_id or f"{region_id}:span:001"
    return json.dumps(
        {
            "translations": [
                {
                    "id": region_id,
                    "full_translation": "Mika không đến 3 lần",
                    "segments": [
                        {
                            "text": "Mika không đến 3 lần",
                            "source_span_ids": [span_id],
                        }
                    ],
                }
            ]
        },
        ensure_ascii=False,
    )


def _two_region_page() -> PageMetadata:
    return PageMetadata(
        page_id="001",
        image_path="input/001.png",
        clean_image_path="output/001.png",
        regions=[
            _region("p001_b001", "Hello"),
            _region("p001_b002", "Leave now"),
        ],
    )


def _translation_entry(region: Region, text: str) -> dict[str, object]:
    span_ids = [span.id for span in translate.source_spans_for_region(region)]
    return {
        "id": region.id,
        "full_translation": text,
        "segments": [{"text": text, "source_span_ids": span_ids}],
    }


def _payload_for(*items: tuple[Region, str]) -> str:
    return json.dumps(
        {
            "translations": [
                _translation_entry(region, text) for region, text in items
            ]
        },
        ensure_ascii=False,
    )


def _payload_from_prompt(prompt: str) -> dict[str, object]:
    marker = '{\n  "target_language"'
    return json.loads(prompt[prompt.rfind(marker) :])


@dataclass
class _Span:
    id: str
    ocr_text: str
    confidence: float = 1.0
    reading_order: int = 0


@dataclass
class _SpanRegion:
    id: str = "p001_b001"
    source_text: str = "ミカは3回来ない"
    spans: list[_Span] = field(
        default_factory=lambda: [
            _Span("s1", "ミカは3回", reading_order=0),
            _Span("s2", "来ない", reading_order=1),
        ]
    )


def test_structured_validator_accepts_complete_spans_locked_name_number_and_negation():
    region = _SpanRegion()
    translations = translate._parse_structured_region_response(
        {
            "translations": [
                {
                    "id": region.id,
                    "full_translation": "Mika 3 lần không đến!",
                    "segments": [
                        {"text": "Mika 3 lần", "source_span_ids": ["s1"]},
                        {"text": "không đến", "source_span_ids": ["s2"]},
                        {"text": "!", "source_span_ids": []},
                    ],
                }
            ]
        }
    )

    validation = translate.validate_structured_translations(
        [region], translations, _context(), target_lang="vi"
    )

    assert validation.valid
    assert validation.errors == ()


def test_structured_validator_rejects_dropped_canonical_ornament():
    region = _region(text="ねじるわよ☆")
    translations = translate._parse_structured_region_response(
        {
            "translations": [
                {
                    "id": region.id,
                    "full_translation": "Ta sẽ xoắn ngươi đấy",
                    "segments": [
                        {
                            "text": "Ta sẽ xoắn ngươi đấy",
                            "source_span_ids": [region.spans[0].id],
                        }
                    ],
                }
            ]
        }
    )

    validation = translate.validate_structured_translations(
        [region],
        translations,
        ChapterContext(source_language="ja", target_language="vi"),
        target_lang="vi",
    )

    assert not validation.valid
    assert (
        f"decorative_symbol_mismatch:{region.id}:☆:1:0"
        in validation.errors
    )


def test_structured_parser_canonicalizes_variant_and_validator_accepts_it():
    region = _region(text="ねじるわよ☆")
    translations = translate._parse_structured_region_response(
        {
            "translations": [
                {
                    "id": region.id,
                    "full_translation": "Ta sẽ xoắn ngươi đấy⭐️",
                    "segments": [
                        {
                            "text": "Ta sẽ xoắn ngươi đấy⭐️",
                            "source_span_ids": [region.spans[0].id],
                        }
                    ],
                }
            ]
        }
    )

    validation = translate.validate_structured_translations(
        [region],
        translations,
        ChapterContext(source_language="ja", target_language="vi"),
        target_lang="vi",
    )

    assert validation.valid
    assert translations[0].full_translation.endswith("☆")
    assert translations[0].segments[0].text.endswith("☆")


def test_structured_validator_rejects_added_ornament():
    region = _region(text="待って")
    translations = translate._parse_structured_region_response(
        {
            "translations": [
                {
                    "id": region.id,
                    "full_translation": "Khoan đã♡",
                    "segments": [
                        {
                            "text": "Khoan đã♡",
                            "source_span_ids": [region.spans[0].id],
                        }
                    ],
                }
            ]
        }
    )

    validation = translate.validate_structured_translations(
        [region],
        translations,
        ChapterContext(source_language="ja", target_language="vi"),
        target_lang="vi",
    )

    assert not validation.valid
    assert (
        f"decorative_symbol_mismatch:{region.id}:♡:0:1"
        in validation.errors
    )


@pytest.mark.parametrize(
    ("target_lang", "translated"),
    [
        ("en", "Mika did not come 3 times"),
        ("es", "Mika no vino 3 veces"),
        ("fr", "Mika n'est pas venue 3 fois"),
        ("de", "Mika kam nicht 3-mal"),
        ("pt", "Mika não veio 3 vezes"),
        ("id", "Mika tidak datang 3 kali"),
        ("it", "Mika non è venuta 3 volte"),
    ],
)
def test_structured_validator_accepts_negation_for_every_supported_target(
    target_lang: str,
    translated: str,
):
    region = _SpanRegion()
    translations = translate._parse_structured_region_response(
        {
            "translations": [
                {
                    "id": region.id,
                    "full_translation": translated,
                    "segments": [
                        {
                            "text": translated,
                            "source_span_ids": ["s1", "s2"],
                        }
                    ],
                }
            ]
        }
    )

    validation = translate.validate_structured_translations(
        [region], translations, _context(), target_lang=target_lang
    )

    assert validation.valid, validation.errors


@pytest.mark.parametrize(
    ("source_lang", "source_text"),
    [("ko", "미카는 오지 않았다"), ("zh", "米卡没有来")],
)
def test_source_negation_gate_recognizes_korean_and_chinese(
    source_lang: str,
    source_text: str,
):
    assert translate._has_source_negation(source_text, source_lang)


def test_metadata_duplicate_span_inside_same_region_is_fatal():
    region = _region()
    region.spans = (
        TextSpan("duplicate", (0, 0, 40, 20), "Hello", reading_order=1),
        TextSpan("duplicate", (0, 20, 40, 40), "again", reading_order=2),
    )

    validation = translate.validate_structured_translations(
        [region],
        [],
        ChapterContext(),
    )

    assert any(
        error.startswith("metadata_duplicate_span:duplicate:")
        for error in validation.fatal_errors
    )


def test_metadata_duplicate_id_with_sfx_fails_before_provider_call():
    dialogue = _region("duplicate", "Hello")
    sfx = _region("duplicate", "BOOM")
    sfx.type = "sfx"
    page = PageMetadata("dup", "source.png", "clean.png", [dialogue, sfx])
    calls = {"count": 0}

    def requester(_prompt: str) -> str:
        calls["count"] += 1
        return "{}"

    outcome = translate.translate_regions_structured(
        page,
        ChapterContext(),
        requester=requester,
        use_cache=False,
    )

    assert calls["count"] == 0
    assert outcome.status == "translation_invalid"
    assert "metadata_duplicate_region:duplicate" in outcome.errors


def test_structured_validator_rejects_unknown_duplicate_and_missing_ids():
    regions = [_SpanRegion(id="wanted")]
    translations = translate._parse_structured_region_response(
        {
            "translations": [
                {
                    "id": "unknown",
                    "full_translation": "x",
                    "segments": [{"text": "x", "source_span_ids": ["s1", "s2"]}],
                },
                {
                    "id": "unknown",
                    "full_translation": "x",
                    "segments": [{"text": "x", "source_span_ids": ["s1", "s2"]}],
                },
            ]
        }
    )

    validation = translate.validate_structured_translations(regions, translations, _context())

    assert not validation.valid
    assert "unknown_region:unknown" in validation.errors
    assert "duplicate_region:unknown:2" in validation.errors
    assert "missing_region:wanted" in validation.errors


def test_structured_validator_requires_each_source_span_exactly_once():
    region = _SpanRegion()
    translations = translate._parse_structured_region_response(
        {
            "translations": [
                {
                    "id": region.id,
                    "full_translation": "Mika không đến 3 lần",
                    "segments": [
                        {
                            "text": "Mika không đến 3 lần",
                            "source_span_ids": ["s1", "s1", "foreign"],
                        }
                    ],
                }
            ]
        }
    )

    validation = translate.validate_structured_translations(
        [region], translations, _context()
    )

    assert "span_coverage:p001_b001:s1:2" in validation.errors
    assert "span_coverage:p001_b001:s2:0" in validation.errors
    assert "unknown_span:p001_b001:foreign" in validation.errors


def test_structured_validator_rejects_join_locked_name_number_and_negation_loss():
    region = _SpanRegion()
    translations = translate._parse_structured_region_response(
        {
            "translations": [
                {
                    "id": region.id,
                    "full_translation": "Cô ấy sẽ đến",
                    "segments": [
                        {"text": "Một bản dịch khác", "source_span_ids": ["s1", "s2"]}
                    ],
                }
            ]
        }
    )

    validation = translate.validate_structured_translations(
        [region], translations, _context(), target_lang="vi"
    )

    assert "segment_join_mismatch:p001_b001" in validation.errors
    assert "locked_term_missing:p001_b001:Mika" in validation.errors
    assert "number_missing:p001_b001:3" in validation.errors
    assert "negation_missing:p001_b001" in validation.errors


def test_locked_name_requires_a_complete_target_token():
    region = _SpanRegion(
        source_text="アン",
        spans=[_Span("s1", "アン")],
    )
    context = ChapterContext(
        canonical_names={"アン": "An"},
        locked_canonical_names={"アン"},
    )
    translations = translate._parse_structured_region_response(
        {
            "translations": [
                {
                    "id": region.id,
                    "full_translation": "Tôi đang đi",
                    "segments": [
                        {"text": "Tôi đang đi", "source_span_ids": ["s1"]}
                    ],
                }
            ]
        }
    )

    validation = translate.validate_structured_translations(
        [region], translations, context
    )

    assert "locked_term_missing:p001_b001:An" in validation.errors


def test_structured_prompt_is_text_only_and_limits_response_to_current_page():
    previous = _page("000", "前のページ")
    current = _page("001")
    following = _page("002", "次のページ")

    prompt = translate._build_structured_region_user_message(
        current,
        "vi",
        _context(),
        previous_page=previous,
        next_page=following,
    )

    assert "input/001.png" not in prompt
    assert "output/001.png" not in prompt
    assert "前のページ" in prompt
    assert "次のページ" in prompt
    assert "never return an ID outside current_page_regions" in prompt
    assert translate.source_spans_for_region(current.regions[0])[0].id in prompt


def test_structured_prompt_canonicalizes_ornaments_in_spans_and_context():
    previous = _page("000", "前のページ♥️")
    current = _page("001", "ねじるわよ★️")

    prompt = translate._build_structured_region_user_message(
        current,
        "vi",
        ChapterContext(source_language="ja", target_language="vi"),
        previous_page=previous,
    )
    payload = _payload_from_prompt(prompt)
    current_span = payload["current_page_regions"][0]["source_spans"][0]

    assert current_span["text"] == "ねじるわよ☆"
    assert payload["text_context_window"]["previous"]["regions"][0]["spans"][0][
        "text"
    ] == "前のページ♡"
    assert "★" not in prompt
    assert "♥" not in prompt


def test_structured_translation_repairs_once_then_accepts_valid_response():
    page = _page()
    span_id = translate.source_spans_for_region(page.regions[0])[0].id
    responses = iter(['{"translations":[]}', _valid_payload(span_id=span_id)])
    prompts: list[str] = []

    def requester(prompt: str) -> str:
        prompts.append(prompt)
        return next(responses)

    outcome = translate.translate_regions_structured(
        page,
        _context(),
        requester=requester,
        use_cache=False,
    )

    assert outcome.valid
    assert outcome.attempts == 2
    assert outcome.translations == {"p001_b001": "Mika không đến 3 lần"}
    assert len(prompts) == 2
    assert "VALIDATION_ERRORS" in prompts[1]
    persisted = translate.apply_structured_outcome(page, outcome)
    assert persisted == 1
    assert page.regions[0].translations["vi"] == "Mika không đến 3 lần"
    assert page.regions[0].translation_segments["vi"][0].id.endswith("segment:001")


def test_malformed_json_twice_stops_after_two_calls_and_marks_invalid():
    page = _page()
    calls = {"count": 0}

    def requester(_prompt: str) -> str:
        calls["count"] += 1
        return "not valid json"

    outcome = translate.translate_regions_structured(
        page,
        _context(),
        requester=requester,
        use_cache=False,
    )

    assert calls["count"] == 2
    assert outcome.attempts == 2
    assert outcome.status == "translation_invalid"
    assert outcome.translations == {}
    assert "translation_invalid" in page.regions[0].review_reasons


def test_provider_exception_during_repair_propagates_instead_of_returning_partial():
    page = _page()
    calls = {"count": 0}

    def requester(_prompt: str) -> str:
        calls["count"] += 1
        if calls["count"] == 1:
            return '{"translations":[]}'
        raise RuntimeError("provider network failure")

    with pytest.raises(RuntimeError, match="provider network failure"):
        translate.translate_regions_structured(
            page,
            _context(),
            requester=requester,
            use_cache=False,
        )

    assert calls["count"] == 2

def test_structured_translation_salvages_valid_region_and_repairs_only_failure():
    page = _two_region_page()
    first, second = page.regions
    responses = iter(
        [
            _payload_for((first, "Xin chào")),
            _payload_for((second, "Đi thôi")),
        ]
    )
    prompts: list[str] = []

    def requester(prompt: str) -> str:
        prompts.append(prompt)
        return next(responses)

    outcome = translate.translate_regions_structured(
        page,
        ChapterContext(),
        requester=requester,
        use_cache=False,
    )

    assert outcome.status == "ok"
    assert outcome.attempts == 2
    assert outcome.translations == {
        first.id: "Xin chào",
        second.id: "Đi thôi",
    }
    assert outcome.region_results[first.id].stage == "initial"
    assert outcome.region_results[second.id].stage == "repair"
    assert len(prompts) == 2
    initial_payload = _payload_from_prompt(prompts[0])
    repair_payload = _payload_from_prompt(prompts[1])
    assert [item["id"] for item in initial_payload["current_page_regions"]] == [
        first.id,
        second.id,
    ]
    assert [item["id"] for item in repair_payload["current_page_regions"]] == [
        second.id
    ]
    assert repair_payload["already_accepted_region_ids"] == [first.id]


def test_structured_translation_returns_partial_and_marks_only_failed_region():
    page = _two_region_page()
    first, second = page.regions
    second.translation_segments["vi"] = [object()]
    second.render["status"] = "rendered"
    responses = iter([_payload_for((first, "Xin chào")), '{"translations":[]}'])

    outcome = translate.translate_regions_structured(
        page,
        ChapterContext(),
        requester=lambda _prompt: next(responses),
        use_cache=False,
    )

    assert outcome.status == "partial"
    assert not outcome.valid
    assert outcome.translations == {first.id: "Xin chào"}
    assert outcome.preserve_source == {second.id: "Leave now"}
    assert outcome.region_results[first.id].status == "translated"
    assert outcome.region_results[second.id].status == "translation_invalid"
    assert first.processing_state == "ready"
    assert "translation_invalid" not in first.review_reasons
    assert second.processing_state == "review"
    assert "translation_invalid" in second.review_reasons
    assert "vi" not in second.translations
    assert "vi" not in second.translation_segments
    assert second.render["status"] == "preserved"
    assert second.render["reject_reason"] == "translation_invalid"

    assert translate.apply_structured_outcome(page, outcome) == 1
    assert first.translations["vi"] == "Xin chào"
    assert first.translation_diagnostics["vi"]["status"] == "translated"
    assert first.translation_diagnostics["vi"]["attempts"] == 1
    assert second.translation_diagnostics["vi"]["status"] == "translation_invalid"
    assert second.translation_diagnostics["vi"]["stage"] == "repair"
    assert second.translation_diagnostics["vi"]["attempts"] == 2


def test_successful_retry_removes_only_translation_invalid_safety_reason():
    page = _page()
    region = page.regions[0]

    outcome = translate.translate_regions_structured(
        page,
        _context(),
        requester=lambda _prompt: _valid_payload(),
        use_cache=False,
    )

    assert outcome.status == "ok"
    region.add_review_reason("translation_invalid")
    region.add_review_reason("layout_unfit")
    assert translate.apply_structured_outcome(page, outcome) == 1
    assert region.review_reasons == ["layout_unfit"]
    assert region.processing_state == "review"
    assert region.translation_diagnostics["vi"]["attempts"] == 1


def test_translation_invalid_is_scoped_per_target_and_legacy_reason_stays_synced():
    page = _page()
    region = page.regions[0]
    span_id = translate.source_spans_for_region(region)[0].id
    invalid_fr = translate.StructuredTranslationOutcome(
        status="translation_invalid",
        preserve_source={region.id: region.source_text or ""},
        region_results={
            region.id: translate.StructuredRegionResult(
                region_id=region.id,
                status="translation_invalid",
                errors=("negation_missing",),
                stage="repair",
                attempts=2,
            )
        },
    )

    translate.apply_structured_outcome(page, invalid_fr, "fr")

    assert translate.translation_invalid_for_target(region, "fr")
    assert not translate.translation_invalid_for_target(region, "en")
    assert "translation_invalid" in region.review_reasons
    assert translate.automatic_processing_enabled_for_target(region, "en")
    assert not translate.render_processing_enabled_for_target(region, "fr")

    def translated_outcome(text: str) -> translate.StructuredTranslationOutcome:
        item = translate.StructuredRegionTranslation(
            region_id=region.id,
            full_translation=text,
            segments=(
                translate.SemanticSegment(
                    id=f"{region.id}:segment:001",
                    text=text,
                    source_span_ids=(span_id,),
                ),
            ),
        )
        return translate.StructuredTranslationOutcome(
            status="ok",
            translations={region.id: text},
            structured={region.id: item},
            region_results={
                region.id: translate.StructuredRegionResult(
                    region_id=region.id,
                    status="translated",
                    attempts=1,
                )
            },
        )

    translate.apply_structured_outcome(page, translated_outcome("Mika did not come 3 times"), "en")

    assert region.translations["en"] == "Mika did not come 3 times"
    assert "translation_invalid" in region.review_reasons
    assert translate.translation_invalid_for_target(region, "fr")
    assert translate.automatic_processing_enabled_for_target(region, "en")

    translate.apply_structured_outcome(page, translated_outcome("Mika n'est pas venue 3 fois"), "fr")

    assert not translate.translation_invalid_for_target(region, "fr")
    assert "translation_invalid" not in region.review_reasons
    assert region.processing_state == "ready"


def test_destructive_processing_gate_never_bypasses_safety_review_reasons():
    region = _region()
    region.processing_state = "ready"
    region.review_reasons = ["mask_incomplete"]

    assert not translate.automatic_processing_enabled_for_target(region, "vi")
    assert not translate.render_processing_enabled_for_target(region, "vi")

    region.processing_state = "review"
    region.review_reasons = []
    assert not translate.automatic_processing_enabled_for_target(region, "vi")
    assert not translate.render_processing_enabled_for_target(region, "vi")

    region.review_reasons = ["layout_unfit"]
    assert not translate.automatic_processing_enabled_for_target(region, "vi")
    assert translate.render_processing_enabled_for_target(region, "vi")


def test_committed_forced_override_waives_only_audited_visual_reasons():
    region = _region()
    region.processing_state = "review"
    region.review_reasons = ["low_confidence"]

    translate.record_forced_review_override(
        region,
        region.review_reasons,
        inpaint_committed=False,
    )
    assert translate.effective_review_reasons_for_target(region, "vi") == {
        "low_confidence"
    }
    assert not translate.render_processing_enabled_for_target(region, "vi")

    translate.record_forced_review_override(
        region,
        region.review_reasons,
        inpaint_committed=True,
    )
    assert translate.effective_review_reasons_for_target(region, "vi") == {
        "low_confidence"
    }
    assert not translate.automatic_processing_enabled_for_target(region, "vi")
    assert not translate.render_processing_enabled_for_target(region, "vi")
    assert translate.forced_render_processing_enabled_for_target(region, "vi")

    region.render["inpaint_committed"] = False
    assert not translate.forced_render_processing_enabled_for_target(region, "vi")
    region.render["inpaint_committed"] = True

    region.add_review_reason("ambient_sfx_ambiguous")
    assert translate.effective_review_reasons_for_target(region, "vi") == {
        "ambient_sfx_ambiguous",
        "low_confidence",
    }
    assert not translate.automatic_processing_enabled_for_target(region, "vi")
    assert not translate.render_processing_enabled_for_target(region, "vi")
    assert not translate.forced_render_processing_enabled_for_target(region, "vi")


def test_forced_override_never_makes_sfx_or_empty_source_renderable():
    region = _region()
    region.processing_state = "review"
    region.review_reasons = ["low_confidence"]
    translate.record_forced_review_override(
        region,
        region.review_reasons,
        inpaint_committed=True,
    )

    region.type = "sfx"
    assert not translate.render_processing_enabled_for_target(region, "vi")
    assert not translate.forced_render_processing_enabled_for_target(region, "vi")

    region.type = "dialogue"
    region.source_text = ""
    assert not translate.render_processing_enabled_for_target(region, "vi")
    assert not translate.forced_render_processing_enabled_for_target(region, "vi")


def test_tolerant_parser_keeps_valid_peer_when_one_entry_is_malformed():
    page = _two_region_page()
    first, second = page.regions
    malformed = _translation_entry(second, "Đi thôi")
    malformed["full_translation"] = 123
    responses = iter(
        [
            json.dumps(
                {
                    "translations": [
                        _translation_entry(first, "Xin chào"),
                        malformed,
                    ]
                },
                ensure_ascii=False,
            ),
            '{"translations":[]}',
        ]
    )
    prompts: list[str] = []

    def requester(prompt: str) -> str:
        prompts.append(prompt)
        return next(responses)

    outcome = translate.translate_regions_structured(
        page,
        ChapterContext(),
        requester=requester,
        use_cache=False,
    )

    assert outcome.status == "partial"
    assert outcome.translations == {first.id: "Xin chào"}
    assert outcome.region_results[first.id].stage == "initial"
    repair_payload = _payload_from_prompt(prompts[1])
    assert [item["id"] for item in repair_payload["current_page_regions"]] == [
        second.id
    ]
    assert any(
        "full_translation must be a string" in error
        for error in repair_payload["validation_errors_by_region"][second.id]
    )


def test_unknown_extra_region_is_warning_not_page_level_failure():
    page = _two_region_page()
    first, second = page.regions
    unknown = {
        "id": "not-on-page",
        "full_translation": "Ngoài trang",
        "segments": [
            {
                "text": "Ngoài trang",
                "source_span_ids": ["not-on-page:span:001"],
            }
        ],
    }
    response = json.dumps(
        {
            "translations": [
                _translation_entry(first, "Xin chào"),
                _translation_entry(second, "Đi thôi"),
                unknown,
            ]
        },
        ensure_ascii=False,
    )
    calls = 0

    def requester(_prompt: str) -> str:
        nonlocal calls
        calls += 1
        return response

    outcome = translate.translate_regions_structured(
        page,
        ChapterContext(),
        requester=requester,
        use_cache=False,
    )

    assert outcome.status == "ok"
    assert calls == outcome.attempts == 1
    assert set(outcome.translations) == {first.id, second.id}
    assert "unknown_region:not-on-page" in outcome.warnings


def test_second_invalid_response_marks_translation_invalid_and_preserves_source():
    page = _page()
    calls = 0

    def requester(_prompt: str) -> str:
        nonlocal calls
        calls += 1
        return '{"translations":[]}'

    outcome = translate.translate_regions_structured(
        page,
        _context(),
        requester=requester,
        use_cache=False,
    )

    assert not outcome.valid
    assert outcome.status == "translation_invalid"
    assert outcome.translations == {}
    assert outcome.preserve_source == {"p001_b001": "ミカは3回来ない"}
    assert outcome.attempts == calls == 2
    assert page.regions[0].processing_state == "review"
    assert "translation_invalid" in page.regions[0].review_reasons
    assert "vi" not in page.regions[0].translations


def test_structured_cache_key_includes_context_glossary_version_and_window():
    page = _page()
    context_a = _context()
    context_b = ChapterContext(
        canonical_names={"ミカ": "Mika"},
        locked_canonical_names={"ミカ"},
        glossary_version=2,
    )
    key_a = translate.structured_region_cache_key(
        page, "vi", "anthropic", "model", "scanlation", "", context_a
    )
    key_b = translate.structured_region_cache_key(
        page, "vi", "anthropic", "model", "scanlation", "", context_b
    )
    key_neighbor = translate.structured_region_cache_key(
        page,
        "vi",
        "anthropic",
        "model",
        "scanlation",
        "",
        context_a,
        previous_page=_page("000", "違う"),
    )

    assert key_a.startswith("structured-regions:")
    assert key_a != key_b
    assert key_a != key_neighbor


def test_translation_invalid_retry_keeps_stable_candidate_cache_key():
    page = _page()
    context = _context()
    region = page.regions[0]
    key_before = translate.structured_region_cache_key(
        page, "vi", "anthropic", "model", "scanlation", "", context
    )

    region.add_review_reason("translation_invalid")
    key_after = translate.structured_region_cache_key(
        page, "vi", "anthropic", "model", "scanlation", "", context
    )

    assert translate.translation_candidate_regions(page) == [region]
    assert key_after == key_before

    region.add_review_reason("layout_unfit")
    assert translate.translation_candidate_regions(page) == [region]
    key_with_render_gate = translate.structured_region_cache_key(
        page, "vi", "anthropic", "model", "scanlation", "", context
    )
    assert key_with_render_gate == key_before

    region.review_reasons = ["mask_incomplete"]
    assert translate.translation_candidate_regions(page) == [region]
    key_with_safety_gate = translate.structured_region_cache_key(
        page, "vi", "anthropic", "model", "scanlation", "", context
    )
    assert key_with_safety_gate == key_before


def test_reviewed_prose_with_translation_and_mask_reasons_remains_retryable():
    page = _page()
    region = page.regions[0]
    region.processing_state = "ready"
    region.review_reasons = ["translation_invalid", "mask_incomplete"]

    assert translate.translation_candidate_regions(page) == [region]


def test_clear_multiword_prose_with_class_conflict_is_translation_only_review():
    page = _page(text="WE ARE STILL HERE")
    region = page.regions[0]
    region.type = "ambient"
    region.processing_state = "review"
    region.review_reasons = ["class_conflict"]
    region.render["post_ocr_classification"] = {"clear_prose": True}

    assert translate.translation_candidate_regions(page) == [region]
    assert not translate.render_processing_enabled_for_target(region, "vi")

    region.source_text = "BOOM"
    region.render["post_ocr_classification"] = {"clear_prose": False}
    assert translate.translation_candidate_regions(page) == []


def test_invalid_geometry_mask_does_not_block_non_destructive_translation():
    page = _page()
    region = page.regions[0]
    region.processing_state = "review"
    region.review_reasons = ["mask_invalid"]

    assert translate.translation_candidate_regions(page) == [region]
    assert not translate.render_processing_enabled_for_target(region, "vi")


def test_v1_complete_cache_is_backward_compatible(monkeypatch):
    page = _two_region_page()
    first, second = page.regions
    cached = {
        "schema": "structured-translation-v1",
        "translations": [
            _translation_entry(first, "Xin chào"),
            _translation_entry(second, "Đi thôi"),
        ],
    }
    monkeypatch.setattr(translate, "_cache_get", lambda _key: cached)

    outcome = translate.translate_regions_structured(
        page,
        ChapterContext(),
        requester=lambda _prompt: (_ for _ in ()).throw(
            AssertionError("provider must not be called on a complete v1 cache hit")
        ),
        use_cache=True,
    )

    assert outcome.status == "ok"
    assert outcome.cache_hit
    assert outcome.attempts == 0
    assert all(result.stage == "cache" for result in outcome.region_results.values())


def test_stable_v1_cache_includes_reviewed_prose_translation_candidates(monkeypatch):
    page = _two_region_page()
    first, blocked = page.regions
    blocked.add_review_reason("mask_incomplete")
    cached = {
        "schema": "structured-translation-v1",
        "translations": [
            _translation_entry(first, "Xin chào"),
            _translation_entry(blocked, "Đi thôi"),
        ],
    }
    written: list[dict[str, object]] = []
    monkeypatch.setattr(translate, "_cache_get", lambda _key: cached)
    monkeypatch.setattr(
        translate, "_cache_set", lambda _key, payload: written.append(payload)
    )

    outcome = translate.translate_regions_structured(
        page,
        ChapterContext(),
        requester=lambda _prompt: (_ for _ in ()).throw(
            AssertionError("provider must not run for cached safe candidates")
        ),
        use_cache=True,
    )

    assert outcome.status == "ok"
    assert outcome.cache_hit
    assert set(outcome.translations) == {first.id, blocked.id}
    assert outcome.region_results[blocked.id].stage == "cache"
    assert written[-1]["schema"] == "structured-translation-v1"
    assert {item["id"] for item in written[-1]["translations"]} == {
        first.id,
        blocked.id,
    }


def test_stable_partial_cache_preserves_blocked_results_and_later_requests_only_missing(
    monkeypatch,
):
    page = _two_region_page()
    blocked, ready = page.regions
    blocked.add_review_reason("ambient_sfx_ambiguous")
    stored: dict[str, object] = {}
    prompts: list[str] = []
    monkeypatch.setattr(translate, "_cache_get", lambda _key: stored.get("payload"))
    monkeypatch.setattr(
        translate, "_cache_set", lambda _key, payload: stored.update(payload=payload)
    )

    first = translate.translate_regions_structured(
        page,
        ChapterContext(),
        requester=lambda prompt: (
            prompts.append(prompt) or _payload_for((ready, "Đi thôi"))
        ),
        use_cache=True,
    )

    assert first.status == "ok"
    assert stored["payload"]["schema"] == "structured-translation-v2"
    assert [item["id"] for item in stored["payload"]["translations"]] == [ready.id]

    blocked.clear_review()
    second = translate.translate_regions_structured(
        page,
        ChapterContext(),
        requester=lambda prompt: (
            prompts.append(prompt) or _payload_for((blocked, "Xin chào"))
        ),
        use_cache=True,
    )

    requested_ids = [
        item["id"] for item in _payload_from_prompt(prompts[-1])["current_page_regions"]
    ]
    assert requested_ids == [blocked.id]
    assert second.status == "ok"
    assert set(second.translations) == {blocked.id, ready.id}
    assert stored["payload"]["schema"] == "structured-translation-v1"


def test_v2_partial_cache_requests_only_missing_regions_and_upgrades_to_v1(
    monkeypatch,
):
    page = _two_region_page()
    first, second = page.regions
    cached = {
        "schema": "structured-translation-v2",
        "complete": False,
        "translations": [_translation_entry(first, "Xin chào")],
    }
    written: list[dict[str, object]] = []
    prompts: list[str] = []
    monkeypatch.setattr(translate, "_cache_get", lambda _key: cached)
    monkeypatch.setattr(
        translate, "_cache_set", lambda _key, payload: written.append(payload)
    )

    def requester(prompt: str) -> str:
        prompts.append(prompt)
        return _payload_for((second, "Đi thôi"))

    outcome = translate.translate_regions_structured(
        page,
        ChapterContext(),
        requester=requester,
        use_cache=True,
    )

    assert outcome.status == "ok"
    assert outcome.attempts == 1
    assert outcome.region_results[first.id].stage == "cache"
    assert outcome.region_results[first.id].cache_hit
    assert outcome.region_results[second.id].stage == "initial"
    assert [item["id"] for item in _payload_from_prompt(prompts[0])["current_page_regions"]] == [
        second.id
    ]
    assert written[-1]["schema"] == "structured-translation-v1"
    assert {item["id"] for item in written[-1]["translations"]} == {
        first.id,
        second.id,
    }


def test_partial_result_writes_v2_cache_with_only_accepted_regions(monkeypatch):
    page = _two_region_page()
    first, second = page.regions
    responses = iter([_payload_for((first, "Xin chào")), '{"translations":[]}'])
    written: list[dict[str, object]] = []
    monkeypatch.setattr(translate, "_cache_get", lambda _key: None)
    monkeypatch.setattr(
        translate, "_cache_set", lambda _key, payload: written.append(payload)
    )

    outcome = translate.translate_regions_structured(
        page,
        ChapterContext(),
        requester=lambda _prompt: next(responses),
        use_cache=True,
    )

    assert outcome.status == "partial"
    assert written == [outcome.to_partial_cache_payload()]
    assert written[0]["schema"] == "structured-translation-v2"
    assert written[0]["complete"] is False
    assert [item["id"] for item in written[0]["translations"]] == [first.id]
    assert second.id not in outcome.structured


def test_compact_rewrite_calls_once_and_revalidates_semantics():
    region = _region()
    original = translate.StructuredRegionTranslation(
        region_id=region.id,
        full_translation="Mika hoàn toàn không thể đến đây đủ 3 lần",
        segments=(
            translate.SemanticSegment(
                "Mika hoàn toàn không thể đến đây đủ 3 lần",
                (f"{region.id}:span:0",),
            ),
        ),
    )
    calls = 0

    def requester(_prompt: str) -> str:
        nonlocal calls
        calls += 1
        span_id = translate.source_spans_for_region(region)[0].id
        return _valid_payload(span_id=span_id)

    outcome = translate.compact_rewrite_region(
        region,
        original,
        _context(),
        max_chars=24,
        requester=requester,
    )

    assert calls == 1
    assert outcome.valid
    assert outcome.attempts == 1
    assert outcome.translations[region.id] == "Mika không đến 3 lần"


def test_compact_rewrite_never_repairs_semantically_invalid_result():
    region = _region()
    original = translate.StructuredRegionTranslation(
        region_id=region.id,
        full_translation="Mika không đến đây đủ 3 lần",
        segments=(
            translate.SemanticSegment(
                "Mika không đến đây đủ 3 lần", (f"{region.id}:span:0",)
            ),
        ),
    )
    calls = 0

    def requester(_prompt: str) -> str:
        nonlocal calls
        calls += 1
        return json.dumps(
            {
                "translations": [
                    {
                        "id": region.id,
                        "full_translation": "Cô ấy đến",
                        "segments": [
                            {
                                "text": "Cô ấy đến",
                                "source_span_ids": [f"{region.id}:span:0"],
                            }
                        ],
                    }
                ]
            },
            ensure_ascii=False,
        )

    outcome = translate.compact_rewrite_region(
        region, original, _context(), requester=requester
    )

    assert calls == 1
    assert not outcome.valid
    assert outcome.translations == {}
    assert outcome.region_results[region.id].status == "translation_invalid"
    assert region.translations["vi"] == "stale translation"
    assert region.review_reasons == []


@pytest.mark.parametrize(
    "source",
    [
        "ま志願者にヒーローの何たるかを伝えるにはいい機会かもしれないしね",
        "目一杯伝えなくちゃ",
        "急いで帰らないと．．",
        "やるしかない",
        "帰らなければ",
        "何となく分かる",
    ],
)
def test_modal_and_obligation_forms_are_not_source_negations(source):
    assert not translate._has_source_negation(source, "ja")


@pytest.mark.parametrize(
    "source",
    ["ミカは来ない", "行きません", "分からなかった", "человекではない", "遠慮なく"],
)
def test_real_japanese_negations_still_detected(source):
    assert translate._has_source_negation(source, "ja")


def _soft_page(source: str, *, confidence: float = 0.9) -> PageMetadata:
    page = _page(text=source)
    region = page.regions[0]
    region.confidence = confidence
    region.spans = (
        TextSpan(
            id=f"{region.id}:span:001",
            bbox=(10, 10, 90, 70),
            text=source,
            confidence=confidence,
        ),
    )
    return page


def test_negation_heuristic_miss_keeps_translation_and_flags_unverified():
    # かもしれない is modal, so a faithful VI rendering has no negator.  Force the
    # regex to fire by using a real negation the response deliberately drops.
    page = _soft_page("ミカは来ない")
    region = page.regions[0]
    responses = iter([_payload_for((region, "Mika sẽ đến")) for _ in range(2)])
    calls = {"count": 0}

    def requester(_prompt: str) -> str:
        calls["count"] += 1
        return next(responses)

    outcome = translate.translate_regions_structured(
        page,
        ChapterContext(source_language="ja", target_language="vi"),
        requester=requester,
        use_cache=False,
    )

    assert calls["count"] == 2
    assert outcome.status == "ok"
    assert outcome.translations == {region.id: "Mika sẽ đến"}
    assert f"negation_missing:{region.id}" in outcome.errors
    assert outcome.region_results[region.id].status == "translated"
    assert "translation_unverified" in region.review_reasons
    assert "translation_invalid" not in region.review_reasons

    assert translate.apply_structured_outcome(page, outcome) == 1
    assert region.translations["vi"] == "Mika sẽ đến"
    diagnostics = region.translation_diagnostics["vi"]
    assert diagnostics["status"] == "translated"
    assert diagnostics["errors"] == [f"negation_missing:{region.id}"]
    assert region.render.get("status") != "preserved"


def test_low_confidence_source_skips_number_and_negation_checks():
    # OCR garbage from a footer ad: the digits were never on the page.
    page = _soft_page("＞＞１の人気連載作を１話！１月５０日", confidence=0.658)
    region = page.regions[0]
    calls = {"count": 0}

    def requester(_prompt: str) -> str:
        calls["count"] += 1
        return _payload_for((region, "Quảng cáo"))

    outcome = translate.translate_regions_structured(
        page,
        ChapterContext(source_language="ja", target_language="vi"),
        requester=requester,
        use_cache=False,
    )

    assert calls["count"] == 1
    assert outcome.status == "ok"
    assert outcome.errors == ()
    assert "translation_unverified" not in region.review_reasons


def test_structural_failure_still_preserves_source_after_repair():
    page = _soft_page("ミカは来ない")
    region = page.regions[0]

    def requester(_prompt: str) -> str:
        return _payload_for((region, ""))

    outcome = translate.translate_regions_structured(
        page,
        ChapterContext(source_language="ja", target_language="vi"),
        requester=requester,
        use_cache=False,
    )

    assert outcome.status == "translation_invalid"
    assert outcome.translations == {}
    assert f"empty_translation:{region.id}" in outcome.errors
    assert outcome.preserve_source[region.id] == "ミカは来ない"
    assert "vi" not in region.translations
    assert "translation_invalid" in region.review_reasons
    assert "translation_unverified" not in region.review_reasons


def test_soft_failure_is_not_cached_as_a_clean_hit():
    page = _soft_page("ミカは来ない")
    region = page.regions[0]
    translations = [
        translate.StructuredRegionTranslation.from_dict(
            _translation_entry(region, "Mika sẽ đến")
        )
    ]

    validation = translate.validate_structured_translations(
        [region],
        translations,
        ChapterContext(source_language="ja", target_language="vi"),
        target_lang="vi",
    )

    assert not validation.valid
    assert validation.accepted == {}
    assert set(validation.soft_accepted) == {region.id}


def test_mixed_hard_and_soft_errors_stay_hard():
    page = _soft_page("ミカは来ない")
    region = page.regions[0]
    translations = translate._parse_structured_region_response(
        {
            "translations": [
                {
                    "id": region.id,
                    "full_translation": "Mika sẽ đến",
                    "segments": [
                        {"text": "Mika sẽ đến", "source_span_ids": []},
                    ],
                }
            ]
        }
    )

    validation = translate.validate_structured_translations(
        [region],
        translations,
        ChapterContext(source_language="ja", target_language="vi"),
        target_lang="vi",
    )

    assert validation.accepted == {}
    assert validation.soft_accepted == {}
