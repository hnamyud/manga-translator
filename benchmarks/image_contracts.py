"""Pixel-level safety contracts shared by P0 and external benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops


ImageInput = Image.Image | Path | str


@dataclass(frozen=True)
class ImageSafetyMetrics:
    width: int
    height: int
    total_pixels: int
    changed_pixels: int
    allowed_change_pixels: int | None
    changed_outside_allowed: int | None
    protected_pixels: int | None
    protected_changed: int | None
    residual_mask_pixels: int | None
    residual_dark_pixels: int | None
    residual_ratio: float | None

    @property
    def pixel_identical(self) -> bool:
        return self.changed_pixels == 0

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["pixel_identical"] = self.pixel_identical
        return result


def _load_image(image: ImageInput, mode: str) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert(mode)
    with Image.open(Path(image)) as loaded:
        return loaded.convert(mode)


def _require_same_size(reference: Image.Image, candidate: Image.Image, label: str) -> None:
    if reference.size != candidate.size:
        raise ValueError(
            f"{label} size {candidate.size} does not match source size {reference.size}"
        )


def binary_mask(mask: ImageInput, size: tuple[int, int] | None = None) -> Image.Image:
    loaded = _load_image(mask, "L")
    if size is not None and loaded.size != size:
        raise ValueError(f"mask size {loaded.size} does not match source size {size}")
    return loaded.point(lambda value: 255 if value else 0, mode="L")


def changed_pixel_mask(source: ImageInput, output: ImageInput) -> Image.Image:
    before = _load_image(source, "RGBA")
    after = _load_image(output, "RGBA")
    _require_same_size(before, after, "output")
    difference_bands = ImageChops.difference(before, after).split()
    maximum = difference_bands[0]
    for band in difference_bands[1:]:
        maximum = ImageChops.lighter(maximum, band)
    return maximum.point(lambda value: 255 if value else 0, mode="L")


def _count_mask(mask: Image.Image) -> int:
    histogram = mask.histogram()
    return sum(histogram[1:])


def _intersection_count(first: Image.Image, second: Image.Image) -> int:
    return _count_mask(ImageChops.multiply(first, second))


def compare_image_safety(
    source: ImageInput,
    output: ImageInput,
    *,
    allowed_change_mask: ImageInput | None = None,
    protected_mask: ImageInput | None = None,
    residual_glyph_mask: ImageInput | None = None,
    dark_threshold: int = 96,
) -> ImageSafetyMetrics:
    """Measure immutable-pixel, protected-structure, and residual-ink contracts.

    Masks are binary by convention; every non-zero value is considered owned.
    Residual darkness is measured only inside ``residual_glyph_mask``.
    """

    if not 0 <= dark_threshold <= 255:
        raise ValueError("dark_threshold must be between 0 and 255")
    before = _load_image(source, "RGBA")
    after = _load_image(output, "RGBA")
    _require_same_size(before, after, "output")
    changed = changed_pixel_mask(before, after)
    changed_pixels = _count_mask(changed)

    allowed_pixels: int | None = None
    changed_outside: int | None = None
    if allowed_change_mask is not None:
        allowed = binary_mask(allowed_change_mask, before.size)
        allowed_pixels = _count_mask(allowed)
        changed_inside = _intersection_count(changed, allowed)
        changed_outside = changed_pixels - changed_inside

    protected_pixels: int | None = None
    protected_changed: int | None = None
    if protected_mask is not None:
        protected = binary_mask(protected_mask, before.size)
        protected_pixels = _count_mask(protected)
        protected_changed = _intersection_count(changed, protected)

    residual_pixels: int | None = None
    residual_dark: int | None = None
    residual_ratio: float | None = None
    if residual_glyph_mask is not None:
        residual = binary_mask(residual_glyph_mask, before.size)
        residual_pixels = _count_mask(residual)
        luminance = after.convert("L")
        dark = luminance.point(
            lambda value: 255 if value < dark_threshold else 0,
            mode="L",
        )
        residual_dark = _intersection_count(dark, residual)
        residual_ratio = residual_dark / residual_pixels if residual_pixels else 0.0

    width, height = before.size
    return ImageSafetyMetrics(
        width=width,
        height=height,
        total_pixels=width * height,
        changed_pixels=changed_pixels,
        allowed_change_pixels=allowed_pixels,
        changed_outside_allowed=changed_outside,
        protected_pixels=protected_pixels,
        protected_changed=protected_changed,
        residual_mask_pixels=residual_pixels,
        residual_dark_pixels=residual_dark,
        residual_ratio=residual_ratio,
    )
