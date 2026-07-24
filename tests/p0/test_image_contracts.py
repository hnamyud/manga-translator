from pathlib import Path

from PIL import Image, ImageDraw
import pytest

from benchmarks.image_contracts import compare_image_safety


pytestmark = pytest.mark.p0


def _save(image: Image.Image, path: Path) -> Path:
    image.save(path, format="PNG")
    return path


def test_empty_page_contract_is_pixel_exact(tmp_path: Path):
    source = Image.new("RGB", (24, 20), "white")
    source_path = _save(source, tmp_path / "source.png")
    unchanged_path = _save(source.copy(), tmp_path / "unchanged.png")

    unchanged = compare_image_safety(source_path, unchanged_path)

    assert unchanged.pixel_identical
    assert unchanged.changed_pixels == 0

    changed = source.copy()
    changed.putpixel((7, 8), (254, 255, 255))
    changed_path = _save(changed, tmp_path / "changed.png")
    changed_metrics = compare_image_safety(source_path, changed_path)

    assert not changed_metrics.pixel_identical
    assert changed_metrics.changed_pixels == 1


def test_owned_mask_protected_outline_and_residual_contracts(tmp_path: Path):
    source = Image.new("RGB", (32, 32), "white")
    source_draw = ImageDraw.Draw(source)
    source_draw.rectangle((12, 12, 15, 15), fill="black")
    source_draw.rectangle((6, 6, 25, 25), outline="black", width=1)

    cleaned = source.copy()
    ImageDraw.Draw(cleaned).rectangle((12, 12, 15, 15), fill="white")

    allowed = Image.new("L", source.size, 0)
    ImageDraw.Draw(allowed).rectangle((10, 10, 17, 17), fill=255)
    protected = Image.new("L", source.size, 0)
    ImageDraw.Draw(protected).rectangle((6, 6, 25, 25), outline=255, width=1)
    glyph = Image.new("L", source.size, 0)
    ImageDraw.Draw(glyph).rectangle((12, 12, 15, 15), fill=255)

    metrics = compare_image_safety(
        _save(source, tmp_path / "source.png"),
        _save(cleaned, tmp_path / "cleaned.png"),
        allowed_change_mask=_save(allowed, tmp_path / "allowed.png"),
        protected_mask=_save(protected, tmp_path / "protected.png"),
        residual_glyph_mask=_save(glyph, tmp_path / "glyph.png"),
    )

    assert metrics.changed_pixels == 16
    assert metrics.changed_outside_allowed == 0
    assert metrics.protected_changed == 0
    assert metrics.residual_dark_pixels == 0
    assert metrics.residual_ratio == 0.0


def test_safety_contract_detects_one_pixel_gouge(tmp_path: Path):
    source = Image.new("RGB", (16, 16), "white")
    source.putpixel((2, 2), (0, 0, 0))
    output = source.copy()
    output.putpixel((2, 2), (255, 255, 255))

    allowed = Image.new("L", source.size, 0)
    protected = Image.new("L", source.size, 0)
    protected.putpixel((2, 2), 255)
    metrics = compare_image_safety(
        _save(source, tmp_path / "source.png"),
        _save(output, tmp_path / "output.png"),
        allowed_change_mask=_save(allowed, tmp_path / "allowed.png"),
        protected_mask=_save(protected, tmp_path / "protected.png"),
    )

    assert metrics.changed_pixels == 1
    assert metrics.changed_outside_allowed == 1
    assert metrics.protected_changed == 1


def test_contract_rejects_shape_mismatch(tmp_path: Path):
    source = _save(Image.new("RGB", (10, 10), "white"), tmp_path / "source.png")
    output = _save(Image.new("RGB", (11, 10), "white"), tmp_path / "output.png")

    with pytest.raises(ValueError, match="does not match source size"):
        compare_image_safety(source, output)
