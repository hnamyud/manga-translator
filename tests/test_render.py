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

    def capture_unclipped_layer(base, layer, active_region, page_ink=None):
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
    assert region.render["fallback_fonts"] == []
    assert region.render["fallback_glyph_map"] == {}
    assert region.render["blocks"][0]["font_size"] == region.render["font_size"]
    assert region.render["blocks"][0]["fallback_fonts"] == []


@pytest.mark.parametrize("layout_engine_v2", [False, True])
@pytest.mark.parametrize(
    ("region_type", "background", "expected_color"),
    [
        ("ambient", 0, "#ffffff"),
        ("dialogue", 255, "#000000"),
    ],
)
def test_renderer_chooses_local_contrast_for_dark_banners_and_white_bubbles(
    monkeypatch,
    layout_engine_v2: bool,
    region_type: str,
    background: int,
    expected_color: str,
):
    profile = next(font for font in discover_fonts() if font.origin == "bundled")
    settings = {
        "dialogue_font_id": profile.id,
        "narration_font_id": profile.id,
        "case_mode": "preserve",
        "layout_engine_v2": layout_engine_v2,
        "min_font_ratio": 0.04,
        "max_font_ratio": 0.06,
        "target_height_occupancy": 0.65,
    }
    monkeypatch.setattr(render._config, "load", lambda: {"rendering": settings})
    image = np.full((220, 360, 3), background, dtype=np.uint8)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    mask[30:190, 30:330] = 255
    region = Region(
        id=f"contrast-{region_type}",
        numeric_id=1,
        type=region_type,
        bbox=(30, 30, 330, 190),
        bubble_bbox=(30, 30, 330, 190),
        render_polygon=((30, 30), (329, 30), (329, 189), (30, 189)),
        render_mask=encode_mask(mask),
        text_boxes=((120, 85, 240, 135),),
        source_text="オンエア",
        translations={"vi": "Lên sóng"},
        geometry_verified=True,
    )

    result = render.render_regions(image, [region], "vi")
    changed = np.any(result != image, axis=2)

    assert region.render["status"] == "rendered"
    assert region.render["text_color"] == expected_color
    assert region.render["blocks"][0]["text_color"] == expected_color
    assert region.render["text_contrast_ratio"] >= 20.0
    assert np.count_nonzero(changed) > 0
    if expected_color == "#ffffff":
        assert int(np.max(result[changed])) == 255
    else:
        assert int(np.min(result[changed])) == 0


@pytest.mark.parametrize("layout_engine_v2", [False, True])
@pytest.mark.parametrize(
    ("text", "symbol"),
    [
        ("...ta sẽ xoắn cậu đấy☆", "☆"),
        (
            "Hãy khiến ta phải run rẩy bằng trái tim nhiệt huyết "
            "của các ngươi đi nhé♡",
            "♡",
        ),
    ],
)
def test_renderer_uses_symbol_font_only_for_missing_glyphs(
    monkeypatch,
    layout_engine_v2: bool,
    text: str,
    symbol: str,
):
    primary = next(
        font
        for font in discover_fonts()
        if font.path.name == "Yuki-CCMarianChurchlandJournal.ttf"
    )
    settings = {
        "dialogue_font_id": primary.id,
        "narration_font_id": primary.id,
        "case_mode": "preserve",
        "layout_engine_v2": layout_engine_v2,
        "min_font_ratio": 0.025,
        "max_font_ratio": 0.045,
        "target_height_occupancy": 0.65,
    }
    monkeypatch.setattr(render._config, "load", lambda: {"rendering": settings})
    image = np.full((500, 700, 3), 255, dtype=np.uint8)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    mask[50:450, 50:650] = 255
    region = Region(
        id="p007_b004" if symbol == "☆" else "p007_b002",
        numeric_id=1,
        type="dialogue",
        bbox=(50, 50, 650, 450),
        bubble_bbox=(50, 50, 650, 450),
        render_polygon=((50, 50), (649, 50), (649, 449), (50, 449)),
        render_mask=encode_mask(mask),
        text_boxes=((220, 180, 480, 270),),
        source_text="原文",
        translations={"vi": text},
        geometry_verified=True,
    )

    result = render.render_regions(image, [region], "vi")

    assert not np.array_equal(result, image)
    assert region.render["status"] == "rendered"
    assert region.render["font_id"] == primary.id
    assert region.render["font_file"] == primary.path.name
    assert region.render["missing_glyphs"] == []
    assert region.render["fallback_glyph_map"] == {
        symbol: region.render["fallback_fonts"][0]["font_id"]
    }
    assert region.render["fallback_fonts"][0]["font_file"] == (
        "NotoSansSymbols2-Regular.ttf"
    )
    assert region.render["fallback_fonts"][0]["glyphs"] == [symbol]
    assert region.render["blocks"][0]["fallback_glyph_map"] == (
        region.render["fallback_glyph_map"]
    )
    assert "font_unavailable" not in region.review_reasons


def test_renderer_still_fails_closed_when_no_font_covers_a_glyph(monkeypatch):
    primary = next(font for font in discover_fonts() if font.origin == "bundled")
    settings = {
        "dialogue_font_id": primary.id,
        "narration_font_id": primary.id,
        "case_mode": "preserve",
        "layout_engine_v2": False,
    }
    monkeypatch.setattr(render._config, "load", lambda: {"rendering": settings})
    monkeypatch.setattr(
        render,
        "_fallback_plan",
        lambda _text, _profile, *, role: ({}, ("\U0010ffff",)),
    )
    image = np.full((240, 320, 3), 255, dtype=np.uint8)
    region = Region(
        id="unresolved",
        numeric_id=1,
        type="dialogue",
        bbox=(20, 20, 300, 220),
        bubble_bbox=(20, 20, 300, 220),
        text_boxes=((100, 90, 220, 150),),
        source_text="原文",
        translations={"vi": f"Không hỗ trợ \U0010ffff"},
    )

    result = render.render_regions(image, [region], "vi")

    assert np.array_equal(result, image)
    assert region.render["status"] == "font_unavailable"
    assert region.render["reject_reason"] == "font_missing_glyphs"
    assert region.render["missing_glyphs"] == ["\U0010ffff"]
    assert region.render["fallback_fonts"] == []
    assert region.render["fallback_glyph_map"] == {}
    assert "font_unavailable" in region.review_reasons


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


def test_explicit_bypass_tries_smaller_font_without_overflow(monkeypatch):
    profile = next(font for font in discover_fonts() if font.origin == "bundled")
    monkeypatch.setattr(render._config, "load", lambda: {"rendering": {
        "dialogue_font_id": profile.id,
        "narration_font_id": profile.id,
        "case_mode": "preserve",
        "layout_engine_v2": False,
        "min_font_ratio": 0.025,
        "max_font_ratio": 0.04,
    }})
    image = np.full((800, 800, 3), 255, dtype=np.uint8)

    def region(bbox):
        x1, y1, x2, y2 = bbox
        return Region(
            id="p001_b001",
            numeric_id=1,
            type="dialogue",
            bbox=bbox,
            text_boxes=((x1 + 5, y1 + 5, x2 - 5, y2 - 5),),
            source_text="待って",
            translations={"vi": "Một câu dịch khá dài và còn dài nữa để thử"},
        )

    normal = region((100, 100, 200, 160))
    normal_result = render.render_regions(image, [normal], "vi")
    assert normal.render["status"] == "layout_unfit"
    assert np.array_equal(normal_result, image)

    smaller = region((100, 100, 200, 160))
    smaller_result = render.render_regions(
        image, [smaller], "vi", allow_smaller_font=True,
    )
    assert smaller.render["status"] == "rendered"
    assert 10 <= smaller.render["font_size"] < 20
    assert smaller.render["outside_pixels"] == 0
    assert smaller.render["obstacle_collision_pixels"] == 0
    assert np.count_nonzero(smaller_result != image) > 0

    impossible = region((5, 5, 16, 16))
    impossible_result = render.render_regions(
        image, [impossible], "vi", allow_smaller_font=True,
    )
    assert impossible.render["status"] == "layout_unfit"
    assert np.array_equal(impossible_result, image)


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


def test_duplicate_detections_of_one_text_box_render_once(monkeypatch):
    """A bubble Region and a free-text Region over the same source text may not
    both draw glyphs: detection can emit both for one physical text box, and
    each validates only against its own mask."""
    profile = next(font for font in discover_fonts() if font.origin == "bundled")
    settings = {
        "dialogue_font_id": profile.id,
        "narration_font_id": profile.id,
        "case_mode": "preserve",
        "layout_engine_v2": False,
        "min_font_ratio": 0.03,
        "max_font_ratio": 0.05,
        "target_height_occupancy": 0.65,
    }
    monkeypatch.setattr(render._config, "load", lambda: {"rendering": settings})
    image = np.full((400, 400, 3), 255, dtype=np.uint8)
    bubble_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    bubble_mask[40:360, 60:340] = 255
    text_box = (150, 120, 250, 280)
    dialogue = Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(50, 30, 350, 370),
        bubble_bbox=(50, 30, 350, 370),
        render_polygon=((60, 40), (340, 40), (340, 360), (60, 360)),
        render_mask=encode_mask(bubble_mask),
        text_boxes=(text_box,),
        source_text="ならどっか行け",
        translations={"vi": "Vậy thì biến đi chỗ khác"},
    )
    ambient = Region(
        id="p001_t001",
        numeric_id=2,
        type="ambient",
        bbox=text_box,
        render_polygon=(
            (text_box[0] - 6, text_box[1] - 6),
            (text_box[2] + 6, text_box[1] - 6),
            (text_box[2] + 6, text_box[3] + 6),
            (text_box[0] - 6, text_box[3] + 6),
        ),
        text_boxes=(text_box,),
        source_text="ならどっか行け",
        translations={"vi": "Vậy thì biến đi chỗ khác"},
    )

    result = render.render_regions(image, [dialogue, ambient], "vi")

    drawn = [
        region
        for region in (dialogue, ambient)
        if region.render.get("status") == "rendered"
    ]
    assert len(drawn) == 1, [region.id for region in drawn]
    assert drawn[0].id == "p001_b001"
    skipped = ambient
    assert skipped.render["status"] == "layout_unfit"
    # The text fits its own mask; only another region's committed glyphs
    # blocked it.  Diagnostics must say so, and phase B must not spend a
    # provider call shortening a translation that was never too long.
    assert skipped.render["reject_reason"] == render.DUPLICATE_INK_REJECT_REASON
    assert "layout_unfit" in skipped.review_reasons
    assert skipped.processing_state == "review"
    assert np.any(np.any(result != image, axis=2))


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


def test_classify_bubble_style_variants():
    # Spiky star-like contour -> shout
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    spiky_pts = tuple(
        (
            int(100 + (80 if i % 2 == 0 else 35) * np.cos(a)),
            int(100 + (80 if i % 2 == 0 else 35) * np.sin(a)),
        )
        for i, a in enumerate(angles)
    )
    spiky = Region(id="spiky", numeric_id=1, type="dialogue", bbox=(20, 20, 180, 180), polygon=spiky_pts, geometry_verified=True)
    assert render.classify_bubble_style(spiky, (200, 200, 3), "Chạy đi").style == "shout"

    # Intense punctuation -> shout; single exclamation -> normal
    plain = Region(id="plain", numeric_id=2, type="dialogue", bbox=(10, 10, 100, 100), source_text="こんにちは")
    assert render.classify_bubble_style(plain, (200, 200, 3), "Xin chào!").style == "normal"
    assert render.classify_bubble_style(plain, (200, 200, 3), "Cái gì!?").style == "shout"
    shout_src = Region(id="ss", numeric_id=3, type="dialogue", bbox=(10, 10, 100, 100), source_text="なんだと！！")
    assert render.classify_bubble_style(shout_src, (200, 200, 3), "Gì thế").style == "shout"

    # Explicit narration_box override -> narration_box
    narr = Region(
        id="narr",
        numeric_id=4,
        type="dialogue",
        bbox=(20, 20, 180, 120),
        geometry_verified=True,
        source_text="翌日",
        render={"bubble_style": "narration_box"},
    )
    assert render.classify_bubble_style(narr, (200, 200, 3), "Hôm sau").style == "narration_box"

    # Parenthesized thought bubble -> thought
    thought = Region(id="th", numeric_id=5, type="dialogue", bbox=(10, 10, 150, 120), source_text="（どうしよう）")
    assert render.classify_bubble_style(thought, (200, 200, 3), "(Làm sao đây)").style == "thought"

    # Ambient -> narration_box
    amb = Region(id="amb", numeric_id=6, type="ambient", bbox=(10, 10, 150, 80), source_text="表")
    assert render.classify_bubble_style(amb, (200, 200, 3), "Ngoài trời").style == "narration_box"


def test_render_shout_and_thought_styles(monkeypatch):
    profile = next(font for font in discover_fonts() if font.origin == "bundled")
    settings = {
        "dialogue_font_id": profile.id,
        "narration_font_id": profile.id,
        "case_mode": "preserve",
        "layout_engine_v2": False,
        "min_font_ratio": 0.03,
        "max_font_ratio": 0.07,
        "target_height_occupancy": 0.65,
    }
    monkeypatch.setattr(render._config, "load", lambda: {"rendering": settings})
    image = np.full((300, 400, 3), 255, dtype=np.uint8)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    mask[20:280, 20:380] = 255

    shout = Region(
        id="shout-1",
        numeric_id=1,
        type="dialogue",
        bbox=(20, 20, 380, 280),
        bubble_bbox=(20, 20, 380, 280),
        render_polygon=((20, 20), (379, 20), (379, 279), (20, 279)),
        render_mask=encode_mask(mask),
        text_boxes=((100, 100, 300, 180),),
        source_text="やめて！！",
        translations={"vi": "Dừng lại đi!!"},
        geometry_verified=True,
    )
    render.render_regions(image.copy(), [shout], "vi")
    assert shout.render["status"] == "rendered"
    assert shout.render["bubble_style"] == "shout"
    assert shout.render["stroke_width"] >= 1
    assert shout.render["blocks"][0]["text"] == "DỪNG LẠI ĐI!!"

    thought = Region(
        id="thought-1",
        numeric_id=2,
        type="dialogue",
        bbox=(20, 20, 380, 280),
        bubble_bbox=(20, 20, 380, 280),
        render_polygon=((20, 20), (379, 20), (379, 279), (20, 279)),
        render_mask=encode_mask(mask),
        text_boxes=((100, 100, 300, 180),),
        source_text="（そうか）",
        translations={"vi": "(Ra vậy)"},
        geometry_verified=True,
    )
    out = render.render_regions(image.copy(), [thought], "vi")
    changed = np.any(out != image, axis=2)
    assert thought.render["status"] == "rendered"
    assert thought.render["bubble_style"] == "thought"
    assert thought.render["italic_shear"] is True
    assert not np.any(changed & (mask == 0))


def test_render_busy_background_ambient_applies_halo(monkeypatch):
    profile = next(font for font in discover_fonts() if font.origin == "bundled")
    settings = {
        "dialogue_font_id": profile.id,
        "narration_font_id": profile.id,
        "case_mode": "preserve",
        "layout_engine_v2": False,
        "min_font_ratio": 0.05,
        "max_font_ratio": 0.08,
        "target_height_occupancy": 0.65,
    }
    monkeypatch.setattr(render._config, "load", lambda: {"rendering": settings})
    # High-contrast alternating stripes simulate busy manga artwork
    image = np.full((240, 400, 3), 255, dtype=np.uint8)
    for col in range(0, 400, 12):
        image[:, col:col + 6] = 15
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    mask[30:210, 30:370] = 255
    ambient = Region(
        id="busy-amb",
        numeric_id=1,
        type="ambient",
        bbox=(30, 30, 370, 210),
        bubble_bbox=(30, 30, 370, 210),
        render_polygon=((30, 30), (369, 30), (369, 209), (30, 209)),
        render_mask=encode_mask(mask),
        text_boxes=((100, 90, 300, 150),),
        source_text="街中",
        translations={"vi": "Giữa phố"},
        geometry_verified=True,
    )
    render.render_regions(image.copy(), [ambient], "vi")
    assert ambient.render["status"] == "rendered"
    assert ambient.render["halo_applied"] is True
    assert ambient.render["stroke_width"] >= 2


def test_detect_text_angle_and_rotated_rendering(monkeypatch):
    # Flat horizontal text -> 0.0
    flat_img = np.full((200, 400, 3), 255, dtype=np.uint8)
    cv2.rectangle(flat_img, (60, 80), (340, 120), (0, 0, 0), -1)
    flat_region = Region(id="flat", numeric_id=1, type="ambient", bbox=(50, 70, 350, 130), text_boxes=((50, 70, 350, 130),))
    assert render.detect_text_angle(flat_img, flat_region) == 0.0

    # Tilted bar at ~20 degrees -> detects non-zero angle close to 20 deg
    tilted_img = np.full((260, 400, 3), 255, dtype=np.uint8)
    rect = ((200.0, 130.0), (240.0, 32.0), 20.0)
    pts = cv2.boxPoints(rect).astype(np.int32)
    cv2.fillPoly(tilted_img, [pts], (0, 0, 0))
    tilted_region = Region(id="tilt", numeric_id=2, type="ambient", bbox=(60, 50, 340, 210), text_boxes=((60, 50, 340, 210),))
    detected = render.detect_text_angle(tilted_img, tilted_region)
    assert 15.0 <= detected <= 25.0

    # Rendering with explicit rotation_deg stays inside safe mask
    profile = next(font for font in discover_fonts() if font.origin == "bundled")
    settings = {
        "dialogue_font_id": profile.id,
        "narration_font_id": profile.id,
        "case_mode": "preserve",
        "layout_engine_v2": False,
        "min_font_ratio": 0.03,
        "max_font_ratio": 0.06,
        "target_height_occupancy": 0.65,
    }
    monkeypatch.setattr(render._config, "load", lambda: {"rendering": settings})
    canvas = np.full((300, 400, 3), 255, dtype=np.uint8)
    mask = np.zeros(canvas.shape[:2], dtype=np.uint8)
    mask[20:280, 20:380] = 255
    rotated_region = Region(
        id="rot-1",
        numeric_id=3,
        type="ambient",
        bbox=(20, 20, 380, 280),
        bubble_bbox=(20, 20, 380, 280),
        render_polygon=((20, 20), (379, 20), (379, 279), (20, 279)),
        render_mask=encode_mask(mask),
        text_boxes=((100, 100, 300, 180),),
        source_text="看板",
        translations={"vi": "Biển hiệu"},
        geometry_verified=True,
        render={"rotation_deg": 18.0},
    )
    out = render.render_regions(canvas.copy(), [rotated_region], "vi")
    changed = np.any(out != canvas, axis=2)
    assert rotated_region.render["status"] == "rendered"
    assert rotated_region.render["rotation_deg"] == 18.0
    assert not np.any(changed & (mask == 0))
