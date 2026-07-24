from dataclasses import replace

import cv2
import numpy as np
import pytest
from PIL import ImageFont

from pipeline.models import Region
from pipeline import render
from pipeline.font_registry import discover_fonts
from pipeline.mask_codec import encode_mask
from pipeline.render import _wrap_text


def test_selected_font_has_full_vietnamese_coverage():
    font_path = render._find_font()
    if font_path is None:
        pytest.skip("No font available for coverage test")

    assert render._font_supports_vietnamese(font_path)


def test_wrap_text_splits_long_word_to_fit_width():
    font_path = render._find_font()
    if font_path is None:
        pytest.skip("No font available for wrap test")
    font = ImageFont.truetype(str(font_path), 16)

    lines = _wrap_text("supercalifragilistic", font, 40)

    assert len(lines) > 1
    assert all((font.getbbox(line)[2] - font.getbbox(line)[0]) <= 40 for line in lines)


def test_region_render_box_prefers_bubble_bbox():
    region = Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(0, 0, 100, 100),
        bubble_bbox=(10, 20, 70, 90),
        source_text="待って",
        translations={"vi": "Khoan đã"},
    )

    assert render._region_render_box(region) == (10, 20, 60, 70)


def test_region_render_box_falls_back_to_bbox():
    region = Region(
        id="p001_s001",
        numeric_id=2,
        type="sfx",
        bbox=(5, 6, 25, 36),
        source_text="ドカッ",
        translations={"vi": "Rầm"},
    )

    assert render._region_render_box(region) == (5, 6, 20, 30)


def test_region_render_box_prefers_safe_render_polygon():
    region = Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(0, 0, 100, 100),
        bubble_bbox=(10, 20, 90, 90),
        render_polygon=((30, 35), (70, 35), (70, 75), (30, 75)),
    )

    assert render._region_render_box(region) == (30, 35, 41, 41)


def test_exact_region_render_box_uses_authoritative_mask():
    mask = np.zeros((120, 120), dtype=np.uint8)
    mask[20:100, 20:100] = 255
    mask[20:100, 55:65] = 0
    region = Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(0, 0, 120, 120),
        bubble_bbox=(10, 10, 110, 110),
        render_polygon=((10, 10), (110, 10), (110, 110), (10, 110)),
        render_mask=encode_mask(mask),
    )

    assert render._exact_region_render_box(region, mask.shape) == (20, 20, 35, 80)


def test_legacy_renderer_places_text_from_exact_mask_not_preview_polygon(
    monkeypatch,
):
    profile = next(font for font in discover_fonts() if font.origin == "bundled")
    settings = {
        "dialogue_font_id": profile.id,
        "narration_font_id": profile.id,
        "case_mode": "preserve",
        "layout_engine_v2": False,
        "min_font_ratio": 0.05,
        "max_font_ratio": 0.05,
        "target_height_occupancy": 0.65,
    }
    monkeypatch.setattr(render._config, "load", lambda: {"rendering": settings})
    image = np.full((200, 200, 3), 255, dtype=np.uint8)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    mask[20:90, 30:170] = 255
    region = Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(10, 10, 191, 191),
        bubble_bbox=(10, 10, 191, 191),
        render_polygon=((10, 10), (190, 10), (190, 190), (10, 190)),
        render_mask=encode_mask(mask),
        text_boxes=((70, 40, 130, 70),),
        source_text="HELLO",
        translations={"vi": "Xin chào"},
    )

    result = render.render_regions(image, [region], "vi")
    changed = np.any(result != image, axis=2)

    assert region.render["status"] == "rendered"
    assert region.render["layout_box_source"] == "exact_mask"
    assert region.render["blocks"][0]["box"] == [30, 20, 140, 70]
    assert np.any(changed)
    assert not np.any(changed & (mask == 0))


def test_legacy_renderer_keeps_valid_preview_layout_before_exact_fallback(
    monkeypatch,
):
    profile = next(font for font in discover_fonts() if font.origin == "bundled")
    settings = {
        "dialogue_font_id": profile.id,
        "narration_font_id": profile.id,
        "case_mode": "preserve",
        "layout_engine_v2": False,
        "min_font_ratio": 0.05,
        "max_font_ratio": 0.05,
        "target_height_occupancy": 0.65,
    }
    monkeypatch.setattr(render._config, "load", lambda: {"rendering": settings})
    image = np.full((200, 200, 3), 255, dtype=np.uint8)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    mask[10:190, 30:170] = 255
    region = Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(20, 20, 181, 181),
        bubble_bbox=(20, 20, 181, 181),
        render_polygon=((20, 20), (180, 20), (180, 180), (20, 180)),
        render_mask=encode_mask(mask),
        text_boxes=((70, 80, 130, 110),),
        source_text="HELLO",
        translations={"vi": "Xin chào"},
    )

    render.render_regions(image, [region], "vi")

    assert region.render["status"] == "rendered"
    assert region.render["layout_box_source"] == "preview"
    assert region.render["candidate_slots"] == 1
    assert region.render["blocks"][0]["box"] == [20, 20, 161, 161]


def test_region_render_box_is_largest_rectangle_inside_notched_polygon():
    polygon = (
        (10, 10),
        (110, 10),
        (110, 110),
        (10, 110),
        (10, 75),
        (70, 75),
        (70, 45),
        (10, 45),
    )
    region = Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(10, 10, 111, 111),
        polygon=polygon,
        render_polygon=polygon,
        text_boxes=((75, 25, 95, 95),),
        source_text="待って",
        translations={"vi": "Ồ"},
    )

    x, y, width, height = render._region_render_box(region)
    mask = np.zeros((121, 121), dtype=np.uint8)
    cv2.fillPoly(mask, [np.asarray(polygon, dtype=np.int32)], 255)

    assert (width, height) != (101, 101)
    assert np.all(mask[y : y + height, x : x + width] > 0)


def test_rendered_glyphs_need_no_polygon_clipping(monkeypatch):
    polygon = (
        (10, 10),
        (110, 10),
        (110, 110),
        (10, 110),
        (10, 75),
        (70, 75),
        (70, 45),
        (10, 45),
    )
    region = Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(10, 10, 111, 111),
        polygon=polygon,
        render_polygon=polygon,
        text_boxes=((75, 25, 95, 95),),
        source_text="待って",
        translations={"vi": "Ồ"},
    )
    image = np.full((121, 121, 3), 255, dtype=np.uint8)
    observed = {"ink": 0, "outside": 0}

    def capture_unclipped_layer(base, layer, active_region):
        alpha = np.asarray(layer.getchannel("A")) > 0
        mask = np.zeros(alpha.shape, dtype=np.uint8)
        cv2.fillPoly(
            mask,
            [np.asarray(active_region.render_polygon, dtype=np.int32)],
            255,
        )
        observed["ink"] = int(np.count_nonzero(alpha))
        observed["outside"] = int(np.count_nonzero(alpha & (mask == 0)))
        base.alpha_composite(layer)

    monkeypatch.setattr(render, "_composite_region_text", capture_unclipped_layer)

    render.render_regions(image, [region], "vi")

    assert observed["ink"] > 0
    assert observed["outside"] == 0


@pytest.mark.parametrize(
    ("processing_state", "review_reasons"),
    [
        ("ready", ["mask_incomplete"]),
        ("ready", ["low_confidence"]),
        ("review", []),
    ],
)
def test_renderer_keeps_safety_review_regions_pixel_identical(
    processing_state: str,
    review_reasons: list[str],
):
    region = Region(
        id="unsafe",
        numeric_id=1,
        type="dialogue",
        bbox=(5, 5, 75, 75),
        bubble_bbox=(5, 5, 75, 75),
        text_boxes=((20, 20, 60, 60),),
        source_text="待って",
        translations={"vi": "Khoan đã"},
        processing_state=processing_state,
        review_reasons=review_reasons,
    )
    image = np.full((80, 80, 3), 255, dtype=np.uint8)

    result = render.render_regions(image, [region], "vi")

    assert np.array_equal(result, image)


def test_fit_font_avoids_splitting_name_when_smaller_size_fits():
    font_path = render._find_font()
    if font_path is None:
        pytest.skip("No font available for fit test")

    font, lines = render._fit_font_size(
        "Ph-Folgen, cậu đi đâu vậy!?",
        106,
        273,
        font_path,
        max_size=28,
        min_size=8,
    )

    assert font.size >= int(28 * (1.0 - render._WORD_INTEGRITY_REDUCTION_LIMIT))
    assert any("Ph-Folgen," in line for line in lines)


def test_fit_font_prefers_fewer_lines_within_size_reduction_limit():
    font_path = render._find_font()
    if font_path is None:
        pytest.skip("No font available for fit test")
    text = (
        "Các kỵ sĩ sẽ dựng lá chắn, xin Quốc vương và Đại giám mục -sama "
        "hãy nấp sau đó rồi rút lui khỏi đây."
    )
    max_font = ImageFont.truetype(str(font_path), 28)
    max_size_lines = _wrap_text(text, max_font, 150)

    selected_font, selected_lines = render._fit_font_size(
        text,
        162,
        416,
        font_path,
        max_size=28,
        min_size=8,
    )

    assert selected_font.size >= int(28 * (1.0 - render._SIZE_REDUCTION_LIMIT))
    assert len(selected_lines) < len(max_size_lines)


def test_wrap_text_preserves_explicit_newline():
    font_path = render._find_font()
    if font_path is None:
        pytest.skip("No font available for wrap test")
    font = ImageFont.truetype(str(font_path), 16)

    lines = _wrap_text("Dòng thứ nhất\nDòng thứ hai", font, 1000)

    assert lines == ["Dòng thứ nhất", "Dòng thứ hai"]


def test_page_font_size_bounds_apply_configured_ratios_and_profile_scale():
    profile = next(font for font in discover_fonts() if font.origin == "bundled")
    scaled = replace(profile, size_scale=1.25)

    minimum, maximum = render._page_font_size_bounds(
        1600,
        scaled,
        {"min_font_ratio": 0.01, "max_font_ratio": 0.02},
    )

    assert (minimum, maximum) == (20, 40)


def test_legacy_renderer_uses_page_relative_size_and_records_diagnostics(monkeypatch):
    profile = next(font for font in discover_fonts() if font.origin == "bundled")
    settings = {
        "dialogue_font_id": profile.id,
        "narration_font_id": profile.id,
        "case_mode": "preserve",
        "layout_engine_v2": False,
        "min_font_ratio": 0.0125,
        "max_font_ratio": 0.035,
        "target_height_occupancy": 0.65,
    }
    monkeypatch.setattr(render._config, "load", lambda: {"rendering": settings})
    image = np.full((1000, 800, 3), 255, dtype=np.uint8)
    region = Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(100, 150, 700, 650),
        text_boxes=((250, 300, 550, 400),),
        source_text="こんにちは",
        translations={"vi": "Xin chào!"},
    )

    result = render.render_regions(image, [region], "vi")

    assert np.count_nonzero(result != image) > 0
    assert region.render["status"] == "rendered"
    assert region.render["engine"] == "legacy"
    assert region.render["font_size_min_px"] == 12
    assert region.render["font_size_max_px"] == 35
    assert region.render["font_size"] >= 32
    assert 0 < region.render["occupancy"] <= 1
    assert region.render["outside_pixels"] == 0
    assert region.render["obstacle_collision_pixels"] == 0
    assert region.render["blocks"][0]["font_size"] == region.render["font_size"]


def test_legacy_renderer_marks_unfit_instead_of_drawing_below_minimum(monkeypatch):
    profile = next(font for font in discover_fonts() if font.origin == "bundled")
    settings = {
        "dialogue_font_id": profile.id,
        "narration_font_id": profile.id,
        "case_mode": "preserve",
        "layout_engine_v2": False,
        "min_font_ratio": 0.025,
        "max_font_ratio": 0.04,
        "target_height_occupancy": 0.65,
    }
    monkeypatch.setattr(render._config, "load", lambda: {"rendering": settings})
    image = np.full((800, 800, 3), 255, dtype=np.uint8)
    region = Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(5, 5, 16, 16),
        text_boxes=((6, 6, 15, 15),),
        source_text="待って",
        translations={"vi": "Một câu không thể vừa"},
    )

    result = render.render_regions(image, [region], "vi")

    assert np.array_equal(result, image)
    assert region.render["status"] == "layout_unfit"
    assert region.render["font_size_min_px"] == 20
    assert region.render["font_size"] is None
    assert region.render["occupancy"] == 0
    assert region.render["blocks"] == []
    assert region.processing_state == "review"
    assert "layout_unfit" in region.review_reasons


def test_render_regions_skips_missing_translation(monkeypatch):
    image = np.full((80, 80, 3), 255, dtype=np.uint8)
    regions = [
        Region(
            id="p001_b001",
            numeric_id=1,
            type="dialogue",
            bbox=(0, 0, 60, 60),
            source_text="待って",
            translations={},
        )
    ]

    called = {"fit": False}

    def fake_fit_font_size(*args, **kwargs):
        called["fit"] = True
        raise AssertionError("should not fit missing translation")

    monkeypatch.setattr(render, "_fit_font_size", fake_fit_font_size)

    out = render.render_regions(image, regions, "vi")

    assert out.shape == image.shape
    assert np.array_equal(out, image)
    assert called["fit"] is False


def test_render_regions_skips_whitespace_translation(monkeypatch):
    image = np.full((80, 80, 3), 255, dtype=np.uint8)
    regions = [
        Region(
            id="p001_b001",
            numeric_id=1,
            type="dialogue",
            bbox=(0, 0, 60, 60),
            source_text="待って",
            translations={"vi": "  \t\n  "},
        )
    ]

    called = {"fit": False}

    def fake_fit_font_size(*args, **kwargs):
        called["fit"] = True
        raise AssertionError("should not fit whitespace translation")

    monkeypatch.setattr(render, "_fit_font_size", fake_fit_font_size)

    out = render.render_regions(image, regions, "vi")

    assert np.array_equal(out, image)
    assert called["fit"] is False


def test_render_regions_skips_empty_source_text_even_with_stale_translation(monkeypatch):
    image = np.full((80, 80, 3), 255, dtype=np.uint8)
    regions = [
        Region(
            id="p001_b001",
            numeric_id=1,
            type="dialogue",
            bbox=(0, 0, 60, 60),
            source_text="",
            translations={"vi": "Cũ"},
        )
    ]

    called = {"fit": False}

    def fake_fit_font_size(*args, **kwargs):
        called["fit"] = True
        raise AssertionError("should not fit empty source text candidate")

    monkeypatch.setattr(render, "_fit_font_size", fake_fit_font_size)

    out = render.render_regions(image, regions, "vi")

    assert np.array_equal(out, image)
    assert called["fit"] is False


def test_render_regions_skips_sfx_by_default(monkeypatch):
    image = np.full((80, 80, 3), 255, dtype=np.uint8)
    regions = [
        Region(
            id="p001_s001",
            numeric_id=1,
            type="sfx",
            bbox=(0, 0, 60, 60),
            source_text="ドカッ",
            translations={"vi": "Rầm"},
        )
    ]

    called = {"fit": False}

    def fake_fit_font_size(*args, **kwargs):
        called["fit"] = True
        raise AssertionError("should not fit sfx translation")

    monkeypatch.setattr(render, "_fit_font_size", fake_fit_font_size)

    out = render.render_regions(image, regions, "vi")

    assert np.array_equal(out, image)
    assert called["fit"] is False
