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
    assert region.render["outside_pixels"] == 0
    assert region.render["obstacle_collision_pixels"] == 0
    assert region.render["planner_ms"] >= 0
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
