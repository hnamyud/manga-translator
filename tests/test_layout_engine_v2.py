from __future__ import annotations

import cv2
import numpy as np

from pipeline import render
from pipeline.font_registry import discover_fonts
from pipeline.mask_codec import encode_mask
from pipeline.models import Region, TextSpan, TranslationSegment


def _settings(font_id: str) -> dict:
    return {
        "rendering": {
            "dialogue_font_id": font_id,
            "narration_font_id": font_id,
            "case_mode": "preserve",
            "layout_engine_v2": True,
            "min_font_ratio": 0.0125,
            "max_font_ratio": 0.035,
            "target_height_occupancy": 0.65,
        }
    }


def _ellipse_region(mask: np.ndarray, region_id: str = "r") -> Region:
    span = TextSpan(f"{region_id}:span:1", (150, 155, 250, 205), "待って", 0.99, 1)
    return Region(
        id=region_id,
        numeric_id=1,
        type="dialogue",
        bbox=(55, 80, 345, 300),
        geometry_mask=encode_mask(mask),
        render_mask=encode_mask(mask),
        text_boxes=(span.bbox,),
        spans=(span,),
        source_text="待って",
        confidence=0.99,
        geometry_verified=True,
        translations={"vi": "Khoan đã, chúng ta cần nói chuyện ngay bây giờ!"},
        render={"layout_engine": "v2"},
    )


def test_v2_exact_raster_is_contained_and_persists_diagnostics(monkeypatch):
    profile = next(font for font in discover_fonts() if font.origin == "bundled")
    monkeypatch.setattr(render._config, "load", lambda: _settings(profile.id))
    image = np.full((400, 400, 3), 255, np.uint8)
    mask = np.zeros((400, 400), np.uint8)
    cv2.ellipse(mask, (200, 190), (140, 105), 0, 0, 360, 255, -1)
    region = _ellipse_region(mask)

    result = render.render_regions(image, [region])
    changed = np.any(result != image, axis=2)

    assert np.count_nonzero(changed) > 0
    assert np.count_nonzero(changed & (mask == 0)) == 0
    assert region.render["status"] == "rendered"
    assert region.render["font_source"] == "settings"
    assert region.render["outside_pixels"] == 0
    assert region.render["obstacle_collision_pixels"] == 0
    assert region.render["planner_ms"] >= 0
    assert region.render["fallback_fonts"] == []
    assert region.render["fallback_glyph_map"] == {}
    assert region.render["blocks"]


def test_joint_multi_block_solver_avoids_sfx_obstacle(monkeypatch):
    profile = next(font for font in discover_fonts() if font.origin == "bundled")
    monkeypatch.setattr(render._config, "load", lambda: _settings(profile.id))
    image = np.full((420, 500, 3), 255, np.uint8)
    mask = np.zeros((420, 500), np.uint8)
    cv2.rectangle(mask, (60, 70), (440, 350), 255, -1)
    region = _ellipse_region(mask, "dialogue")
    region.bbox = (60, 70, 441, 351)
    region.translation_segments["vi"] = [
        TranslationSegment("left", "Chạy sang bên trái!", (region.spans[0].id,)),
        TranslationSegment("right", "Tôi sẽ lo phần còn lại.", (region.spans[0].id,)),
    ]
    sfx = Region(
        id="sfx",
        numeric_id=2,
        type="sfx",
        bbox=(225, 130, 285, 300),
        text_boxes=((225, 130, 285, 300),),
        source_text="ドン",
    )
    cv2.putText(image, "SFX", (228, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 5)
    source = image.copy()

    result = render.render_regions(image, [region], obstacle_regions=[region, sfx])
    changed = np.any(result != source, axis=2)

    assert region.render["status"] == "rendered"
    assert len(region.render["blocks"]) == 2
    assert np.count_nonzero(changed[130:300, 225:285]) == 0


def _legacy_settings(font_id: str) -> dict:
    settings = _settings(font_id)
    settings["rendering"]["layout_engine_v2"] = False
    return settings


def test_multi_speaker_segments_render_as_separate_blocks(monkeypatch):
    """Two speakers merged into one Region may not share a single text block.

    ``_merge_same_bubble_dialogue_regions`` merges adjacent bubbles, so one
    Region can carry a question and its answer.  Legacy reads the joined
    ``translations`` string and draws one block, which reads as two bubbles
    running together (observed on JA page 010).  The per-segment translations
    already separate them, so the renderer must too.
    """
    profile = next(font for font in discover_fonts() if font.origin == "bundled")
    monkeypatch.setattr(render._config, "load", lambda: _legacy_settings(profile.id))
    image = np.full((500, 500, 3), 255, np.uint8)
    mask = np.zeros((500, 500), np.uint8)
    mask[60:440, 60:440] = 255
    asker = TextSpan("m:span:1", (100, 100, 200, 380), "なんで", 0.99, 1)
    answerer = TextSpan("m:span:2", (300, 100, 400, 380), "ですわ", 0.99, 2)
    region = Region(
        id="m",
        numeric_id=1,
        type="dialogue",
        bbox=(60, 60, 441, 441),
        geometry_mask=encode_mask(mask),
        render_mask=encode_mask(mask),
        text_boxes=(asker.bbox, answerer.bbox),
        spans=(asker, answerer),
        source_text="なんで/ですわ",
        confidence=0.99,
        geometry_verified=True,
        translations={"vi": "Tại sao thế hả! Vì cô đã mời tôi mà."},
        translation_segments={
            "vi": [
                TranslationSegment("s1", "Tại sao thế hả!", (asker.id,)),
                TranslationSegment("s2", "Vì cô đã mời tôi mà.", (answerer.id,)),
            ]
        },
    )

    render.render_regions(image, [region])

    assert region.render["status"] == "rendered"
    blocks = region.render["blocks"]
    assert len(blocks) == 2, [block.get("text") for block in blocks]
    by_span = {
        block["source_span_ids"][0]: block["box"]
        for block in blocks
        if block.get("source_span_ids")
    }
    assert set(by_span) == {asker.id, answerer.id}
    # Each block belongs beside the source column it translates.
    assert by_span[asker.id][0] < by_span[answerer.id][0]


def test_unseatable_multi_segment_region_still_renders_joined(monkeypatch):
    """The multi-segment opt-in may not cost a bubble its render.

    Not every multi-segment translation is two speakers: one sentence wrapped
    across two OCR columns produces segments too (``p008_b002`` on JA page 012).
    A bubble only wide enough for a single column cannot seat separate blocks,
    and joined text still reads correctly there, so failing to split must fall
    back to the legacy single block instead of sending the region to review.
    """
    profile = next(font for font in discover_fonts() if font.origin == "bundled")
    monkeypatch.setattr(render._config, "load", lambda: _legacy_settings(profile.id))
    # The real bubble's slots all nest inside one another, so every pair the
    # beam could pick disjointly is too small for either segment.  Forcing the
    # solver to fail reproduces that outcome without hand-fitting geometry.
    monkeypatch.setattr(render, "_solve_block_beam", lambda *args, **kwargs: None)
    image = np.full((400, 400, 3), 255, np.uint8)
    mask = np.zeros((400, 400), np.uint8)
    mask[60:340, 60:340] = 255
    first = TextSpan("n:span:1", (100, 90, 180, 300), "まだ", 0.99, 1)
    second = TextSpan("n:span:2", (200, 90, 280, 300), "よね", 0.99, 2)
    region = Region(
        id="n",
        numeric_id=1,
        type="dialogue",
        bbox=(60, 60, 341, 341),
        geometry_mask=encode_mask(mask),
        render_mask=encode_mask(mask),
        text_boxes=(first.bbox, second.bbox),
        spans=(first, second),
        source_text="まだ/よね",
        confidence=0.99,
        geometry_verified=True,
        translations={"vi": "Đến giờ vẫn chưa ghé thăm ai phải không?"},
        translation_segments={
            "vi": [
                TranslationSegment("s1", "Đến giờ vẫn chưa", (first.id,)),
                TranslationSegment("s2", "ghé thăm ai phải không?", (second.id,)),
            ]
        },
    )

    result = render.render_regions(image, [region])

    assert region.render["status"] == "rendered"
    assert region.render["engine"] == "legacy"
    assert len(region.render["blocks"]) == 1
    assert "layout_unfit" not in region.review_reasons
    assert np.any(np.any(result != image, axis=2))
    # The opt-in marker is internal and must not reach persisted metadata.
    assert render.MULTI_SEGMENT_OPT_IN_KEY not in region.render


def test_obstacle_aware_candidates_offer_a_wall_free_slot():
    """A candidate slot must exclude obstacle ink, not merely bound it.

    ``_top_rectangles_in_mask`` returns each component's *bounding box*, so an
    open divider wall inside the safe mask still ends up inside every slot even
    after the obstacle pixels are removed.  At least one slot has to be truly
    free, otherwise hard validation rejects every layout for the region.
    """
    shape = (400, 400, 3)
    mask = np.zeros(shape[:2], np.uint8)
    mask[50:350, 50:350] = 255
    region = Region(
        id="wall",
        numeric_id=1,
        type="dialogue",
        bbox=(50, 50, 351, 351),
        render_mask=encode_mask(mask),
        text_boxes=((80, 80, 160, 320),),
        source_text="x",
    )
    obstacle = np.zeros(shape[:2], np.uint8)
    # Two hollow bubble outlines side by side, as measured on JA page 010: each
    # one *surrounds* a text column instead of separating them with a straight
    # wall, so every component bounding box still contains outline ink.  The
    # outlines stay open at the bottom, keeping safe-minus-obstacle connected.
    cv2.rectangle(obstacle, (60, 60), (190, 330), 255, 3)
    cv2.rectangle(obstacle, (210, 60), (340, 330), 255, 3)
    obstacle[326:334, 100:150] = 0
    obstacle[326:334, 250:300] = 0

    boxes = render._candidate_boxes_with_obstacles(region, shape, obstacle, limit=8)

    assert boxes
    free = [
        box
        for box in boxes
        if not np.any(obstacle[box[1] : box[1] + box[3], box[0] : box[0] + box[2]])
    ]
    assert free, [
        (box, int(np.count_nonzero(obstacle[box[1] : box[1] + box[3], box[0] : box[0] + box[2]])))
        for box in boxes
    ]


def test_v2_layout_failure_drops_blocks_from_an_earlier_render(monkeypatch):
    """A region that drew nothing may not keep the previous run's blocks.

    ``blocks`` is what diagnostics and the workbench read to say what landed on
    the page, so leaving a prior run's entry behind reports drawn text for a
    region the renderer just rejected.
    """
    profile = next(font for font in discover_fonts() if font.origin == "bundled")
    monkeypatch.setattr(render._config, "load", lambda: _settings(profile.id))
    image = np.full((400, 400, 3), 255, np.uint8)
    mask = np.zeros((400, 400), np.uint8)
    # Far too small for the configured minimum font size, so layout fails.
    mask[190:205, 190:205] = 255
    region = _ellipse_region(mask)
    region.bbox = (190, 190, 205, 205)
    region.render["blocks"] = [{"id": "stale:block:0", "text": "từ lần chạy trước"}]

    result = render.render_regions(image, [region])

    assert np.array_equal(result, image)
    assert region.render["status"] == "layout_unfit"
    assert region.render["blocks"] == []


def test_missing_explicit_font_fails_closed(monkeypatch):
    profile = next(font for font in discover_fonts() if font.origin == "bundled")
    monkeypatch.setattr(render._config, "load", lambda: _settings(profile.id))
    image = np.full((400, 400, 3), 255, np.uint8)
    mask = np.zeros((400, 400), np.uint8)
    mask[80:300, 55:345] = 255
    region = _ellipse_region(mask)
    region.render["font_id"] = "user:removed"

    result = render.render_regions(image, [region])

    assert np.array_equal(result, image)
    assert region.processing_state == "review"
    assert "font_unavailable" in region.review_reasons


def test_resolved_settings_font_does_not_become_a_stale_region_override():
    profiles = discover_fonts()
    old_profile = profiles[0]
    new_profile = next(profile for profile in profiles if profile.id != old_profile.id)
    mask = np.zeros((400, 400), np.uint8)
    region = _ellipse_region(mask)
    region.render.update({
        "font_id": old_profile.id,
        "font_source": "settings",
    })

    resolved, configured_id = render._resolve_region_profile(
        region,
        {"dialogue_font_id": new_profile.id},
    )

    assert resolved is not None
    assert resolved.id == new_profile.id
    assert configured_id == new_profile.id


def test_explicit_region_font_override_still_wins_over_settings():
    profiles = discover_fonts()
    override = profiles[0]
    settings_profile = next(profile for profile in profiles if profile.id != override.id)
    mask = np.zeros((400, 400), np.uint8)
    region = _ellipse_region(mask)
    region.render.update({
        "font_id": override.id,
        "font_source": "override",
    })

    resolved, configured_id = render._resolve_region_profile(
        region,
        {"dialogue_font_id": settings_profile.id},
    )

    assert resolved is not None
    assert resolved.id == override.id
    assert configured_id == override.id


def test_missing_primary_glyph_uses_discovered_symbol_fallback(monkeypatch):
    profile = next(font for font in discover_fonts() if font.origin == "bundled")
    monkeypatch.setattr(render._config, "load", lambda: _settings(profile.id))
    image = np.full((400, 400, 3), 255, np.uint8)
    mask = np.zeros((400, 400), np.uint8)
    mask[80:300, 55:345] = 255
    region = _ellipse_region(mask)
    region.translations["vi"] = "Xin chào☆"

    result = render.render_regions(image, [region])

    assert not np.array_equal(result, image)
    assert region.render["status"] == "rendered"
    assert region.render["font_id"] == profile.id
    assert region.render["missing_glyphs"] == []
    assert region.render["fallback_glyph_map"]["☆"] != profile.id
    assert region.render["fallback_fonts"][0]["glyphs"] == ["☆"]
    assert "font_unavailable" not in region.review_reasons
