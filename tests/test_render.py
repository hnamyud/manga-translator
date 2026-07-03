import numpy as np
import pytest
from PIL import ImageFont

from pipeline.models import Region
from pipeline import render
from pipeline.render import _wrap_text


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
