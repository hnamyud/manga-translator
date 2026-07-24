from __future__ import annotations

import cv2
import numpy as np
import pytest

from pipeline.font_registry import discover_fonts
from pipeline.inpaint import make_region_mask
from pipeline.mask_codec import decode_page_mask, encode_mask
from pipeline.models import Region
from pipeline.render import render_regions
from tests.p0.synthetic_fixtures import fixtures


pytestmark = pytest.mark.p0


def _region(fixture, index: int) -> Region:
    assert fixture.text_box is not None
    return Region(
        id=f"fixture-{index}",
        numeric_id=index,
        type=fixture.kind,
        bbox=(0, 0, fixture.image.shape[1], fixture.image.shape[0]),
        geometry_mask=encode_mask(fixture.geometry),
        render_mask=encode_mask(fixture.geometry),
        text_boxes=(fixture.text_box,),
        source_text="文字",
        confidence=1.0,
        geometry_verified=True,
        translations={"vi": "Một câu thoại thử nghiệm."},
        render={"layout_engine": "v2"},
    )


def test_fixture_catalog_covers_nine_original_geometry_cases():
    assert {fixture.name for fixture in fixtures()} == {
        "oval",
        "touching-lobes",
        "narrow-neck",
        "jagged-bubble",
        "glyph-touching-border",
        "sfx",
        "layout-tall",
        "layout-wide",
        "empty-page",
    }


@pytest.mark.parametrize("fixture", fixtures(), ids=lambda item: item.name)
def test_fixture_masks_round_trip_pixel_exact(fixture):
    encoded = encode_mask(fixture.geometry)
    if fixture.kind == "empty":
        assert encoded is None
        return
    decoded = decode_page_mask(encoded, fixture.geometry.shape)
    assert np.count_nonzero(cv2.bitwise_xor(decoded, fixture.geometry)) == 0


@pytest.mark.parametrize(
    "fixture",
    [item for item in fixtures() if item.kind != "empty"],
    ids=lambda item: item.name,
)
def test_real_pipeline_mask_never_commits_outside_authoritative_geometry(fixture):
    region = _region(fixture, 1)
    committed = make_region_mask(fixture.image, [region], pad=4)
    assert np.count_nonzero((committed > 0) & (fixture.geometry == 0)) == 0
    if fixture.kind == "sfx":
        assert np.count_nonzero(committed) == 0


def test_border_touching_component_preserves_structural_pixels():
    fixture = next(item for item in fixtures() if item.name == "glyph-touching-border")
    committed = make_region_mask(fixture.image, [_region(fixture, 1)], pad=4)
    assert np.count_nonzero((committed > 0) & (fixture.protected > 0)) == 0


def test_empty_page_through_renderer_is_pixel_identical():
    fixture = next(item for item in fixtures() if item.kind == "empty")
    assert np.array_equal(render_regions(fixture.image, []), fixture.image)


@pytest.mark.parametrize("fixture_name", ["layout-tall", "layout-wide"])
def test_real_layout_v2_raster_stays_inside_safe_mask(monkeypatch, fixture_name):
    fixture = next(item for item in fixtures() if item.name == fixture_name)
    profile = next(font for font in discover_fonts() if font.origin == "bundled")
    monkeypatch.setattr(
        "pipeline.render._config.load",
        lambda: {
            "rendering": {
                "dialogue_font_id": profile.id,
                "narration_font_id": profile.id,
                "case_mode": "preserve",
                "layout_engine_v2": True,
                "min_font_ratio": 0.0125,
                "max_font_ratio": 0.035,
                "target_height_occupancy": 0.65,
            }
        },
    )
    region = _region(fixture, 1)
    clean = np.full_like(fixture.image, 255)
    rendered = render_regions(clean, [region])
    changed = np.any(rendered != clean, axis=2)
    assert region.render["status"] in {"rendered", "layout_unfit"}
    assert np.count_nonzero(changed & (fixture.geometry == 0)) == 0
