from types import SimpleNamespace

from pipeline.diagnostics import build_page_diagnostics
from pipeline.models import PageMetadata, Region


def _region(region_id: str, *, kind: str = "dialogue", state: str = "ready", reasons=()):
    return Region(
        id=region_id,
        numeric_id=1,
        type=kind,
        bbox=(0, 0, 40, 40),
        text_boxes=((5, 5, 35, 35),),
        source_text="source",
        processing_state=state,
        review_reasons=list(reasons),
    )


def test_page_diagnostics_reports_partial_translation_without_double_counting():
    translated = _region("translated")
    translated.translations["vi"] = "Đã dịch"
    translated.render["status"] = "rendered"
    invalid = _region(
        "invalid", state="review", reasons=("translation_invalid",)
    )
    sfx = _region("sfx", kind="sfx")
    sfx.translations["vi"] = "stale translation must not count"
    safety_review = _region(
        "mask", state="review", reasons=("mask_incomplete",)
    )
    metadata = PageMetadata(
        page_id="001",
        image_path="source.png",
        clean_image_path="clean.png",
        regions=[translated, invalid, sfx, safety_review],
    )
    outcome = SimpleNamespace(
        status="partial",
        attempts=2,
        cache_hit=False,
        errors=("number_missing:invalid:4",),
        region_results={
            "invalid": SimpleNamespace(status="translation_invalid")
        },
        preserve_source={"invalid": "source"},
    )

    diagnostics = build_page_diagnostics(
        metadata,
        "vi",
        rendered_count=1,
        structured_outcome=outcome,
    ).to_dict()

    assert diagnostics["quality"] == "partial"
    assert diagnostics["counts"] == {
        "total": 4,
        "eligible": 3,
        "translated": 1,
        "rendered": 1,
        "preserved": 3,
        "review": 2,
        "sfx_excluded": 1,
        "translation_invalid": 1,
    }
    assert diagnostics["skip_reason_counts"] == {
        "review_blocked": 1,
        "sfx_excluded": 1,
        "translation_invalid": 1,
    }
    assert diagnostics["validation"]["affected_region_ids"] == ["invalid"]
    assert diagnostics["validation"]["error_codes"] == [
        "number_missing:invalid:4"
    ]


def test_empty_page_diagnostics_are_ok_and_backward_safe():
    metadata = PageMetadata("empty", "source.png", "clean.png", [])

    diagnostics = build_page_diagnostics(metadata, "vi").to_dict()

    assert diagnostics["quality"] == "ok"
    assert diagnostics["counts"]["total"] == 0
    assert diagnostics["validation"]["status"] == "not_run"


def test_translation_eligibility_is_stable_after_layout_failure():
    region = _region("layout", state="review", reasons=("layout_unfit",))
    region.translations["vi"] = "Đã dịch nhưng chưa vừa"
    metadata = PageMetadata("layout", "source.png", "clean.png", [region])

    diagnostics = build_page_diagnostics(metadata, "vi").to_dict()

    assert diagnostics["counts"]["eligible"] == 1
    assert diagnostics["counts"]["translated"] == 1


def test_legacy_renderer_success_does_not_report_render_failed():
    region = _region("legacy")
    region.translations["vi"] = "Đã dịch"
    metadata = PageMetadata("legacy", "source.png", "clean.png", [region])

    diagnostics = build_page_diagnostics(
        metadata,
        "vi",
        rendered_count=1,
    ).to_dict()

    assert diagnostics["counts"]["rendered"] == 1
    assert diagnostics["skip_reason_counts"] == {}


def test_stale_rendered_status_does_not_hide_translation_invalid():
    region = _region(
        "invalid", state="review", reasons=("translation_invalid",)
    )
    region.render["status"] = "rendered"
    metadata = PageMetadata("invalid", "source.png", "clean.png", [region])

    diagnostics = build_page_diagnostics(metadata, "vi").to_dict()

    assert diagnostics["skip_reason_counts"] == {"translation_invalid": 1}


def test_translation_diagnostics_and_quality_are_scoped_to_selected_target():
    region = _region(
        "cross-target", state="review", reasons=("translation_invalid",)
    )
    region.translations["en"] = "Translated"
    region.render["status"] = "rendered"
    region.translation_diagnostics["fr"] = {
        "status": "translation_invalid",
        "stage": "repair",
        "errors": ["negation_missing"],
        "attempts": 2,
    }
    metadata = PageMetadata("cross-target", "source.png", "clean.png", [region])

    english = build_page_diagnostics(metadata, "en", rendered_count=1).to_dict()
    french = build_page_diagnostics(metadata, "fr", rendered_count=0).to_dict()

    assert english["quality"] == "ok"
    assert english["counts"]["review"] == 0
    assert english["counts"]["translation_invalid"] == 0
    assert english["review_reason_counts"] == {}
    assert english["skip_reason_counts"] == {}
    assert french["quality"] == "preserved"
    assert french["counts"]["review"] == 1
    assert french["counts"]["translation_invalid"] == 1
    assert french["review_reason_counts"] == {"translation_invalid": 1}
    assert french["skip_reason_counts"] == {"translation_invalid": 1}
