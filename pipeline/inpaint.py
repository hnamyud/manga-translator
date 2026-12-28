"""
inpaint.py — Remove original text from manga pages.

Primary path: IOPaint (LaMa model) via its local HTTP API.
Fallback: simple white-fill using OpenCV — good enough for white bubbles.
"""

from __future__ import annotations

import copy
import base64
import io
import logging
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image

from pipeline.bubble_segmentation import region_geometry_mask, region_render_mask
from pipeline.mask_codec import encode_mask
from pipeline.models import Region
from pipeline.ocr import BubbleBox
from pipeline.state import get_iopaint_url
from pipeline import config as _config
from pipeline.aot_inpaint import aot_inpaint
from pipeline.translate import (
    record_forced_review_override,
    visual_review_override_candidate,
)

logger = logging.getLogger(__name__)

_RESIDUAL_THRESHOLD = 0.08
_EXCLUDED_INK_REVIEW_THRESHOLD = 0.08
_INITIAL_MASK_PAD = 4
_RETRY_MASK_PAD = 6
_MASK_CONTEXT = 2
_BUBBLE_EDGE_GUARD = 3
_RETRYABLE_RENDER_REVIEW_REASONS = frozenset(
    {"font_unavailable", "layout_unfit"}
)


@dataclass(frozen=True, slots=True)
class InpaintResult:
    """Transactional result for region-based text removal.

    ``attempted_mask`` records every pixel handed to an inpainting pass, while
    ``committed_mask`` contains only pixels whose region group passed residual
    validation.  Consumers must use ``image`` as the cleaned page; the small
    ndarray compatibility surface keeps older read-only callers working while
    they migrate to the explicit result object.
    """

    image: np.ndarray
    attempted_mask: np.ndarray
    committed_mask: np.ndarray
    succeeded_region_ids: tuple[str, ...]
    rejected_region_ids: tuple[str, ...]
    residual_ratios: dict[str, float]

    @property
    def shape(self) -> tuple[int, ...]:
        return self.image.shape

    @property
    def succeeded_ids(self) -> tuple[str, ...]:
        return self.succeeded_region_ids

    @property
    def failed_region_ids(self) -> tuple[str, ...]:
        return self.rejected_region_ids

    def __getitem__(self, key):
        return self.image[key]

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        array = np.asarray(self.image, dtype=dtype)
        if copy:
            return array.copy()
        return array


@dataclass(frozen=True, slots=True)
class _MaskFootprint:
    """Compact non-zero crop of a page-sized mask."""

    x1: int
    y1: int
    x2: int
    y2: int
    pixels: np.ndarray


@dataclass(frozen=True, slots=True)
class _GlyphMaskSelection:
    pixels: np.ndarray
    owned_ink_pixels: int = 0
    ambiguous_excluded_pixels: int = 0

# ──────────────────────────────────────────────
# Mask generation
# ──────────────────────────────────────────────

def _make_mask(img_shape: tuple[int, int], boxes: list[BubbleBox],
               pad: int = 4) -> np.ndarray:
    """
    Create a binary mask (H×W, uint8, 0/255) with white rectangles
    where text should be removed.  Slight padding helps LaMa fill edges.
    """
    h, w = img_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for b in boxes:
        x1 = max(b.x - pad, 0)
        y1 = max(b.y - pad, 0)
        x2 = min(b.x + b.w + pad, w)
        y2 = min(b.y + b.h + pad, h)
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, thickness=-1)
    return mask


# ──────────────────────────────────────────────
# IOPaint HTTP inpaint
# ──────────────────────────────────────────────

def _iopaint_inpaint(img_bgr: np.ndarray, mask: np.ndarray,
                     base_url: str) -> np.ndarray | None:
    """
    Call IOPaint's REST API to inpaint the masked regions.
    Returns the inpainted image (BGR numpy array), or None on failure.
    """
    try:
        # Encode image & mask as PNG, then base64 — IOPaint 1.6.0's
        # /api/v1/inpaint takes an InpaintRequest JSON body, not multipart.
        _, img_buf = cv2.imencode(".png", img_bgr)
        _, mask_buf = cv2.imencode(".png", mask)

        resp = requests.post(
            f"{base_url}/api/v1/inpaint",
            json={
                "image": "data:image/png;base64,"
                + base64.b64encode(img_buf.tobytes()).decode("ascii"),
                "mask": "data:image/png;base64,"
                + base64.b64encode(mask_buf.tobytes()).decode("ascii"),
            },
            timeout=120,
        )

        if resp.status_code != 200:
            logger.warning("IOPaint returned status %d", resp.status_code)
            return None

        # Response is the inpainted image bytes
        result = Image.open(io.BytesIO(resp.content)).convert("RGB")
        return cv2.cvtColor(np.array(result), cv2.COLOR_RGB2BGR)

    except Exception as exc:
        logger.warning("IOPaint call failed: %s", exc)
        return None


# ──────────────────────────────────────────────
# Fallback: white fill
# ──────────────────────────────────────────────

def _fallback_fill(img_bgr: np.ndarray, boxes: list[BubbleBox]) -> np.ndarray:
    """
    Fill bubble regions with white — works for the ~80 % of manga pages
    that have white speech bubbles.
    """
    out = img_bgr.copy()
    for b in boxes:
        cv2.rectangle(out, (b.x, b.y), (b.x + b.w, b.y + b.h),
                       (255, 255, 255), thickness=-1)
    return out


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────

def _region_should_inpaint(region: Region) -> bool:
    return region.automatic_processing_enabled and bool((region.source_text or "").strip())


def _region_selected_for_inpaint(
    region: Region,
    *,
    include_inactive: bool,
) -> bool:
    if not include_inactive:
        return _region_should_inpaint(region)
    # ``include_inactive`` is reserved for a caller that already applied the
    # target-aware destructive safety gate.  Retain the invariant checks here
    # so it can never turn SFX or geometry-free metadata into an erase request.
    return (
        region.type != "sfx"
        and bool(region.text_boxes)
        and bool((region.source_text or "").strip())
    )


def _region_decoration_exclusion_boxes(
    region: Region,
) -> tuple[tuple[int, int, int, int], ...]:
    """Return explicit OCR/classifier-owned art boxes that must be preserved."""

    render = dict(region.render or {})
    candidates = [
        *(render.get("decoration_exclusion_boxes") or ()),
        # Compatibility with early metadata written while the decoration
        # contract was being introduced.
        *(render.get("inpaint_exclusion_boxes") or ()),
    ]
    for item in render.get("preserved_decorations") or ():
        if not isinstance(item, dict) or item.get("excluded_from_inpaint") is False:
            continue
        candidates.append(item.get("bbox"))
    boxes: list[tuple[int, int, int, int]] = []
    for value in candidates:
        if not isinstance(value, (list, tuple)) or len(value) != 4:
            continue
        try:
            x1, y1, x2, y2 = (int(component) for component in value)
        except (TypeError, ValueError):
            continue
        if x1 >= x2 or y1 >= y2:
            continue
        box = (x1, y1, x2, y2)
        if box not in boxes:
            boxes.append(box)
    return tuple(boxes)


def _decoration_exclusion_mask(
    shape: tuple[int, int],
    regions: list[Region],
) -> np.ndarray:
    height, width = shape
    exclusion = np.zeros((height, width), dtype=np.uint8)
    for region in regions:
        for x1, y1, x2, y2 in _region_decoration_exclusion_boxes(region):
            # Preserve a one-pixel anti-alias envelope around the exact
            # classifier bbox.  Metadata remains exact; only the destructive
            # mask receives this bounded guard.
            xa, ya = max(0, x1 - 1), max(0, y1 - 1)
            xb, yb = min(width, x2 + 1), min(height, y2 + 1)
            if xa < xb and ya < yb:
                exclusion[ya:yb, xa:xb] = 255
    return exclusion


def make_region_mask(img_shape: tuple[int, int, int] | np.ndarray,
                     regions: list[Region],
                     pad: int = 4,
                     *,
                     include_inactive: bool = False,
                     diagnostics: dict[str, float] | None = None) -> np.ndarray:
    image = img_shape if isinstance(img_shape, np.ndarray) else None
    h, w = img_shape.shape[:2] if image is not None else img_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    decoration_exclusion = _decoration_exclusion_mask((h, w), regions)
    for region in regions:
        region_mask = np.zeros_like(mask)
        owned_ink_pixels = 0
        ambiguous_excluded_pixels = 0
        if include_inactive:
            # Phase B uses this mode to reserve source pixels for review,
            # untranslated and SFX regions.  Those masks must exist even
            # though the regions are intentionally ineligible for inpainting.
            if not region.text_boxes:
                continue
        elif not _region_should_inpaint(region):
            continue
        # Keep the final removal mask away from the balloon outline.  Dilation
        # happens before this intersection, so the outline guard represents
        # stroke thickness and intentionally stays independent of ``pad``.
        protects_bubble_outline = (
            image is not None
            and region.type == "dialogue"
            and bool(region.geometry_verified)
        )
        clip_inset = (
            _normalized_bubble_edge_guard((h, w))
            if protects_bubble_outline
            else 2
        )
        region_clip = _region_clip_mask(region, w, h, inset=clip_inset)
        for box in region.text_boxes:
            x1, y1, x2, y2 = box
            xa = max(int(x1), 0)
            ya = max(int(y1), 0)
            xb = min(int(x2) + 1, w)
            yb = min(int(y2) + 1, h)
            if xa >= xb or ya >= yb:
                continue
            if image is None:
                box_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.rectangle(box_mask, (max(xa - pad, 0), max(ya - pad, 0)),
                              (min(xb + pad, w), min(yb + pad, h)), 255, thickness=-1)
                if region_clip is not None:
                    box_mask = cv2.bitwise_and(box_mask, region_clip)
                region_mask = np.maximum(region_mask, box_mask)
                continue

            # Read context around the detector box before dilation.  Besides
            # avoiding clipped glyph edges, that context lets us reject long
            # panel/bubble strokes which merely pass through the OCR box.
            context = max(pad, _MASK_CONTEXT)
            crop_x1 = max(xa - context, 0)
            crop_y1 = max(ya - context, 0)
            crop_x2 = min(xb + context, w)
            crop_y2 = min(yb + context, h)
            crop = image[crop_y1:crop_y2, crop_x1:crop_x2]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            core_box = (
                xa - crop_x1,
                ya - crop_y1,
                xb - crop_x1,
                yb - crop_y1,
            )
            local_clip = (
                region_clip[crop_y1:crop_y2, crop_x1:crop_x2]
                if protects_bubble_outline and region_clip is not None
                else None
            )
            selection = _source_glyph_mask(
                gray,
                core_box,
                allowed_mask=local_clip,
            )
            glyph_mask = selection.pixels
            owned_ink_pixels += selection.owned_ink_pixels
            ambiguous_excluded_pixels += selection.ambiguous_excluded_pixels
            if pad > 0:
                kernel_size = pad * 2 + 1
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
                glyph_mask = cv2.dilate(glyph_mask, kernel, iterations=1)
            if region_clip is not None:
                glyph_mask = cv2.bitwise_and(glyph_mask, region_clip[crop_y1:crop_y2, crop_x1:crop_x2])
            region_mask[crop_y1:crop_y2, crop_x1:crop_x2] = np.maximum(
                region_mask[crop_y1:crop_y2, crop_x1:crop_x2], glyph_mask
            )
        if image is not None:
            region_mask, recovered_flat_banner = _expand_flat_ambient_banner_mask(
                image,
                region_mask,
                region,
                pad=pad,
            )
            if recovered_flat_banner:
                # Long/thin strokes excluded by the generic structural-line
                # heuristic are no longer ambiguous once every substantial
                # foreground component was recovered under the stricter flat
                # banner contract below.
                ambiguous_excluded_pixels = 0
        # Apply explicit art exclusions after every glyph dilation and banner
        # recovery step.  A nearby text mask must never grow back over a
        # classifier-confirmed decoration.
        region_exclusion = _decoration_exclusion_mask((h, w), [region])
        if np.any(region_exclusion):
            region_mask[region_exclusion > 0] = 0
            if image is not None and ambiguous_excluded_pixels:
                gray_page = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                explicit_dark_ink = int(
                    np.count_nonzero(
                        (gray_page < 180) & (region_exclusion > 0)
                    )
                )
                ambiguous_excluded_pixels = max(
                    0,
                    ambiguous_excluded_pixels - explicit_dark_ink,
                )
        mask = np.maximum(mask, region_mask)
        if diagnostics is not None:
            diagnostics[region.id] = (
                ambiguous_excluded_pixels / max(owned_ink_pixels, 1)
            )
    # A second Region can overlap the owning Region.  Subtract the union only
    # after all Region masks have been merged so overlap cannot reintroduce a
    # destructive pixel inside an explicit decoration exclusion.
    mask[decoration_exclusion > 0] = 0
    return mask


def _source_glyph_mask(
    gray: np.ndarray,
    core_box: tuple[int, int, int, int],
    *,
    allowed_mask: np.ndarray | None = None,
) -> _GlyphMaskSelection:
    """Select ink components owned by an OCR box, excluding crossing borders.

    OCR rectangles occasionally include a balloon outline, a panel rule or a
    neighbour's separator.  Thresholding every dark pixel therefore turns a
    thin line into a wide white gouge after dilation.  Source glyphs should be
    contained by the detector box; structural strokes commonly enter through
    the surrounding context crop.  Only long/thin or mostly external edge
    components are excluded.  When an authoritative bubble mask is supplied,
    any whole ink component that crosses its protected boundary is excluded
    regardless of shape.  This preserves compact tails/ornaments that a pure
    aspect-ratio heuristic mistakes for punctuation.
    """

    x1, y1, x2, y2 = core_box
    x1 = max(0, min(int(x1), gray.shape[1]))
    y1 = max(0, min(int(y1), gray.shape[0]))
    x2 = max(0, min(int(x2), gray.shape[1]))
    y2 = max(0, min(int(y2), gray.shape[0]))
    if x1 >= x2 or y1 >= y2:
        return _GlyphMaskSelection(np.zeros_like(gray, dtype=np.uint8))

    bright_ink = _bright_glyph_candidate(gray, (x1, y1, x2, y2))
    bright_polarity = bool(np.any(bright_ink))
    if bright_polarity:
        # White/outlined display text on dark artwork.  The candidate starts
        # from local top-hat highlights and grows only a bounded distance into
        # its outline, always clipped to the exact OCR line rectangle.
        ink = bright_ink
    elif float(np.median(gray)) > 200:
        ink = np.where(gray < 180, 255, 0).astype(np.uint8)
    else:
        # On shaded/black artwork an absolute ``< 180`` threshold selects the
        # whole OCR crop.  Otsu instead isolates ink darker than that local
        # background.
        _, ink = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
        )
    if not np.any(ink):
        return _GlyphMaskSelection(ink)

    _count, labels, stats, _ = cv2.connectedComponentsWithStats(
        ink,
        connectivity=8,
    )
    if allowed_mask is not None:
        allowed_mask = np.asarray(allowed_mask)
        if allowed_mask.shape != ink.shape:
            raise ValueError("allowed_mask must match the glyph context crop")
        allowed_pixels = allowed_mask > 0
    else:
        allowed_pixels = None

    owned_labels = set(int(label) for label in np.unique(labels[y1:y2, x1:x2]) if label)
    selected = np.zeros_like(ink)
    owned_ink_pixels = 0
    ambiguous_excluded_pixels = 0
    crop_h, crop_w = ink.shape[:2]
    core_long_side = max(x2 - x1, y2 - y1)
    for label in owned_labels:
        left = int(stats[label, cv2.CC_STAT_LEFT])
        top = int(stats[label, cv2.CC_STAT_TOP])
        width = int(stats[label, cv2.CC_STAT_WIDTH])
        height = int(stats[label, cv2.CC_STAT_HEIGHT])
        touches_context_edge = (
            left <= 0
            or top <= 0
            or left + width >= crop_w
            or top + height >= crop_h
        )
        short_side = max(1, min(width, height))
        long_side = max(width, height)
        aspect = long_side / short_side
        component_area = max(1, int(stats[label, cv2.CC_STAT_AREA]))
        owned_area = int(np.count_nonzero(labels[y1:y2, x1:x2] == label))
        owned_ink_pixels += owned_area
        component_pixels = labels == label
        crosses_allowed_boundary = (
            allowed_pixels is not None
            and bool(np.any(component_pixels & ~allowed_pixels))
        )
        if crosses_allowed_boundary:
            ambiguous_excluded_pixels += owned_area
            continue
        owned_ratio = owned_area / component_area
        core_margin = max(2, int(round(min(x2 - x1, y2 - y1) * 0.05)))
        near_core_edge = (
            left <= x1 + core_margin
            or top <= y1 + core_margin
            or left + width >= x2 - core_margin
            or top + height >= y2 - core_margin
        )
        long_thin = (
            aspect >= 6.0
            and long_side >= max(32, int(round(core_long_side * 0.30)))
        )
        mostly_external_stroke = (
            touches_context_edge
            and owned_ratio < 0.20
            and long_side >= max(32, int(round(core_long_side * 0.25)))
        )
        structural_line = long_thin and (
            touches_context_edge or near_core_edge
        )
        if structural_line or mostly_external_stroke:
            if structural_line and owned_ratio >= 0.20:
                ambiguous_excluded_pixels += owned_area
            continue
        selected[labels == label] = 255
    if bright_polarity:
        core_clip = np.zeros_like(selected)
        core_clip[y1:y2, x1:x2] = 255
        selected = cv2.bitwise_and(selected, core_clip)
    return _GlyphMaskSelection(
        selected,
        owned_ink_pixels=owned_ink_pixels,
        ambiguous_excluded_pixels=ambiguous_excluded_pixels,
    )


def _bright_glyph_candidate(
    gray: np.ndarray,
    core_box: tuple[int, int, int, int],
) -> np.ndarray:
    """Extract bright glyph cores and a tightly bounded dark outline.

    A local top-hat rejects broad light backgrounds, while the median/high
    percentile gate ensures this polarity is only selected for genuinely
    bright lettering on a dark crop.  Growth is geodesic within a two-pixel
    band and the OCR line box, so it cannot degrade into a whole-bbox mask.
    """

    result = np.zeros_like(gray, dtype=np.uint8)
    x1, y1, x2, y2 = core_box
    core = gray[y1:y2, x1:x2]
    if not core.size:
        return result
    median = float(np.median(core))
    high = float(np.percentile(core, 98.0))
    if median > 165.0 or high < 210.0 or high - median < 45.0:
        return result

    short_side = max(1, min(x2 - x1, y2 - y1))
    kernel_size = max(5, min(15, int(round(short_side * 0.25))))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size),
    )
    top_hat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    core_top_hat = top_hat[y1:y2, x1:x2]
    otsu_threshold, _binary = cv2.threshold(
        core_top_hat,
        0,
        255,
        cv2.THRESH_BINARY | cv2.THRESH_OTSU,
    )
    threshold = max(10.0, float(otsu_threshold))
    bright_floor = max(190.0, median + 45.0)
    core_seeds = (
        (core_top_hat >= threshold)
        & (core.astype(np.float32) >= bright_floor)
    ).astype(np.uint8) * 255

    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        core_seeds,
        connectivity=8,
    )
    cleaned = np.zeros_like(core_seeds)
    minimum_area = max(2, int(round(core_seeds.size * 0.0005)))
    for label in range(1, count):
        if int(stats[label, cv2.CC_STAT_AREA]) >= minimum_area:
            cleaned[labels == label] = 255
    seed_fraction = np.count_nonzero(cleaned) / max(cleaned.size, 1)
    if seed_fraction < 0.002 or seed_fraction > 0.45:
        return result

    result[y1:y2, x1:x2] = cleaned
    core_clip = np.zeros_like(result)
    core_clip[y1:y2, x1:x2] = 255
    growth_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    growth_limit = cv2.bitwise_and(
        cv2.dilate(result, growth_kernel, iterations=2),
        core_clip,
    )
    grown = result.copy()
    for _iteration in range(2):
        grown = cv2.bitwise_and(
            cv2.dilate(grown, growth_kernel, iterations=1),
            growth_limit,
        )
    return grown


def _region_clip_mask(
    region: Region,
    width: int,
    height: int,
    *,
    inset: int = _BUBBLE_EDGE_GUARD,
) -> np.ndarray | None:
    clip = region_geometry_mask((height, width), region)
    if clip is None:
        return None
    if inset <= 0:
        return clip
    points = cv2.findNonZero(clip)
    if points is None:
        return clip
    x, y, bw, bh = cv2.boundingRect(points)
    x1 = max(0, x - inset)
    y1 = max(0, y - inset)
    x2 = min(width, x + bw + inset)
    y2 = min(height, y + bh + inset)
    kernel_size = inset * 2 + 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size),
    )
    eroded = np.zeros_like(clip)
    eroded[y1:y2, x1:x2] = cv2.erode(clip[y1:y2, x1:x2], kernel, iterations=1)
    # Very small verified regions should fail closed rather than silently
    # falling back to the unguarded outline.
    return eroded


def _expand_flat_ambient_banner_mask(
    image: np.ndarray,
    initial_mask: np.ndarray,
    region: Region,
    *,
    pad: int,
) -> tuple[np.ndarray, bool]:
    """Recover bright/dark glyph strokes on a verified flat title banner.

    The general glyph selector deliberately rejects long, thin components
    near an OCR-box edge because they are often panel rules.  Japanese title
    glyphs on a flat banner can contain the same geometry, leaving isolated
    white strokes behind after an otherwise successful fill.

    Recovery is intentionally narrow: the region must be a verified
    horizontal ambient banner with a strongly dominant local colour.  Only
    high-contrast components connected to the already accepted glyph mask are
    added, and components touching the protected search boundary are skipped.
    This keeps unrelated decorations and panel/bubble outlines out of the
    destructive mask.
    """

    if (
        region.type != "ambient"
        or not region.geometry_verified
        or not region.text_boxes
        or not np.any(initial_mask)
    ):
        return initial_mask, False

    x1, y1, x2, y2 = (int(value) for value in region.bbox)
    region_width = max(1, x2 - x1)
    region_height = max(1, y2 - y1)
    if region_width / region_height < 2.0:
        return initial_mask, False

    h, w = initial_mask.shape[:2]
    clip = _region_clip_mask(region, w, h, inset=2)
    if clip is None or not np.any(clip):
        return initial_mask, False

    text_envelope = np.zeros_like(initial_mask)
    for box in region.text_boxes:
        box_x1, box_y1, box_x2, box_y2 = (int(value) for value in box)
        xa = max(0, min(box_x1, w))
        ya = max(0, min(box_y1, h))
        xb = max(0, min(box_x2 + 1, w))
        yb = max(0, min(box_y2 + 1, h))
        if xa < xb and ya < yb:
            text_envelope[ya:yb, xa:xb] = 255
    search_area = cv2.bitwise_and(text_envelope, clip)
    existing = cv2.bitwise_and(initial_mask, search_area)
    sample_values = image[search_area > 0]
    if not np.any(existing) or len(sample_values) < 64:
        return initial_mask, False

    sample_values_float = sample_values.astype(np.float32)
    background = np.median(sample_values_float, axis=0)
    sample_distance = np.max(
        np.abs(sample_values_float - background),
        axis=1,
    )
    # A title may occupy about one sixth of its detector rectangle.  Requiring
    # 80% near-identical background accepts that layout while rejecting manga
    # artwork and textured signage.
    if float(np.mean(sample_distance <= 12.0)) < 0.80:
        return initial_mask, False

    page_distance = np.max(
        np.abs(image.astype(np.float32) - background),
        axis=2,
    )
    foreground = np.where(
        (page_distance >= 64.0) & (search_area > 0),
        255,
        0,
    ).astype(np.uint8)
    component_count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        foreground,
        connectivity=8,
    )
    if component_count <= 1:
        return initial_mask, False

    inner_search = cv2.erode(
        search_area,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1,
    )
    search_boundary = (search_area > 0) & (inner_search == 0)
    recovered = np.zeros_like(initial_mask)
    has_unresolved_foreground = False
    for label in range(1, component_count):
        component_area = int(stats[label, cv2.CC_STAT_AREA])
        if component_area < 2:
            continue
        component = labels == label
        accepted_pixels = int(np.count_nonzero(component & (existing > 0)))
        if bool(np.any(component & search_boundary)):
            continue
        if accepted_pixels == 0:
            has_unresolved_foreground = True
            continue
        # Fail closed if a tiny glyph seed opens into a much larger connected
        # object.  Real anti-aliased strokes on the banner remain well below
        # this bounded growth ratio.
        if component_area > max(accepted_pixels * 3, accepted_pixels + 64):
            has_unresolved_foreground = True
            continue
        recovered[component] = 255

    if not np.any(recovered):
        return initial_mask, False
    if pad > 0:
        kernel_size = pad * 2 + 1
        recovered = cv2.dilate(
            recovered,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (kernel_size, kernel_size),
            ),
            iterations=1,
        )
    recovered = cv2.bitwise_and(recovered, search_area)
    return (
        np.maximum(initial_mask, recovered),
        not has_unresolved_foreground,
    )


def _normalized_bubble_edge_guard(page_shape: tuple[int, int]) -> int:
    """Page-normalized contour guard from the schema-v2 safety contract."""

    short_side = max(1, min(int(page_shape[0]), int(page_shape[1])))
    return max(2, min(5, int(round(short_side * 0.0025))))


def _mask_footprint(mask: np.ndarray) -> _MaskFootprint | None:
    points = cv2.findNonZero(mask)
    if points is None:
        return None
    x, y, width, height = cv2.boundingRect(points)
    return _MaskFootprint(
        x1=x,
        y1=y,
        x2=x + width,
        y2=y + height,
        pixels=mask[y:y + height, x:x + width].copy(),
    )


def _merge_footprints(
    left: _MaskFootprint | None,
    right: _MaskFootprint | None,
) -> _MaskFootprint | None:
    if left is None:
        return right
    if right is None:
        return left
    x1 = min(left.x1, right.x1)
    y1 = min(left.y1, right.y1)
    x2 = max(left.x2, right.x2)
    y2 = max(left.y2, right.y2)
    merged = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    for footprint in (left, right):
        ys = slice(footprint.y1 - y1, footprint.y2 - y1)
        xs = slice(footprint.x1 - x1, footprint.x2 - x1)
        merged[ys, xs] = np.maximum(merged[ys, xs], footprint.pixels)
    return _MaskFootprint(x1=x1, y1=y1, x2=x2, y2=y2, pixels=merged)


def _footprints_overlap(left: _MaskFootprint, right: _MaskFootprint) -> bool:
    x1 = max(left.x1, right.x1)
    y1 = max(left.y1, right.y1)
    x2 = min(left.x2, right.x2)
    y2 = min(left.y2, right.y2)
    if x1 >= x2 or y1 >= y2:
        return False
    left_crop = left.pixels[
        y1 - left.y1:y2 - left.y1,
        x1 - left.x1:x2 - left.x1,
    ]
    right_crop = right.pixels[
        y1 - right.y1:y2 - right.y1,
        x1 - right.x1:x2 - right.x1,
    ]
    return bool(np.any((left_crop > 0) & (right_crop > 0)))


def _add_footprint_to_mask(mask: np.ndarray, footprint: _MaskFootprint) -> None:
    target = mask[footprint.y1:footprint.y2, footprint.x1:footprint.x2]
    target[:] = np.maximum(target, footprint.pixels)


def _overlap_groups(
    footprints: dict[str, _MaskFootprint],
) -> list[set[str]]:
    """Return connected components for regions whose attempted masks overlap."""
    remaining = set(footprints)
    groups: list[set[str]] = []
    while remaining:
        root = remaining.pop()
        group = {root}
        queue = [root]
        while queue:
            current = queue.pop()
            neighbours = [
                candidate
                for candidate in remaining
                if _footprints_overlap(footprints[current], footprints[candidate])
            ]
            for candidate in neighbours:
                remaining.remove(candidate)
                group.add(candidate)
                queue.append(candidate)
        groups.append(group)
    return groups


def _fallback_fill_regions(img_bgr: np.ndarray,
                            regions: list[Region],
                            pad: int = 4) -> np.ndarray:
    mask = make_region_mask(img_bgr, regions, pad=pad)
    filled, remaining_mask = _fill_flat_dialogue_regions(img_bgr, mask, regions)
    if not np.any(remaining_mask):
        return filled
    return cv2.inpaint(filled, remaining_mask, 3, cv2.INPAINT_TELEA)


def _fill_flat_dialogue_regions(
    image: np.ndarray,
    mask: np.ndarray,
    regions: list[Region],
    region_footprints: dict[str, _MaskFootprint] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fill source glyphs directly when their local background is flat.

    White speech bubbles and flat title banners do not benefit from generative
    inpainting. Filling from a narrow surrounding ring is deterministic and
    cannot rewrite pixels outside the precise glyph mask.
    """
    out = image.copy()
    remaining = mask.copy()
    h, w = mask.shape[:2]
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    for region in regions:
        region_width = max(1, int(region.bbox[2]) - int(region.bbox[0]))
        region_height = max(1, int(region.bbox[3]) - int(region.bbox[1]))
        is_flat_banner_candidate = (
            region.type == "ambient"
            and region_width / region_height >= 2.0
        )
        if (
            not (region.type == "dialogue" or is_flat_banner_candidate)
            or (
                region.geometry_mask is None
                and len(region.polygon) < 3
            )
        ):
            continue
        clip = _region_clip_mask(region, w, h)
        if clip is None:
            continue
        if region_footprints is not None:
            footprint = region_footprints.get(region.id)
            if footprint is None:
                continue
            owned_mask = np.zeros_like(remaining)
            _add_footprint_to_mask(owned_mask, footprint)
            local_mask = cv2.bitwise_and(remaining, owned_mask)
            local_mask = cv2.bitwise_and(local_mask, clip)
        else:
            local_mask = cv2.bitwise_and(remaining, clip)
        if not np.any(local_mask):
            continue
        ring = cv2.subtract(cv2.dilate(local_mask, ring_kernel, iterations=1), local_mask)
        ring = cv2.bitwise_and(ring, clip)
        samples = image[ring > 0]
        if len(samples) < 20:
            continue
        sample_values = samples.astype(np.float32)
        fill = np.median(sample_values, axis=0)
        distance_from_fill = np.max(
            np.abs(sample_values - fill),
            axis=1,
        )
        dominant_background_ratio = float(
            np.mean(distance_from_fill <= 12.0)
        )
        # Anti-aliased glyph edges can make standard deviation look high even
        # on a flat banner. Require a strongly dominant local color instead;
        # textured/illustrated areas still stay on IOPaint/Telea.
        if (
            float(np.mean(np.std(sample_values, axis=0))) > 10.0
            and dominant_background_ratio < 0.85
        ):
            continue
        out[local_mask > 0] = fill.astype(np.uint8)
        remaining[local_mask > 0] = 0
    return out, remaining


def _composite_masked(original: np.ndarray, edited: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if edited.shape != original.shape:
        logger.warning(
            "Ignoring inpaint result with unexpected shape %s (expected %s)",
            edited.shape,
            original.shape,
        )
        return original.copy()
    out = original.copy()
    out[mask > 0] = edited[mask > 0]
    return out


def _record_inpaint_diagnostics(
    region: Region,
    *,
    residual_ratio: float,
    ambiguity_score: float,
    committed: bool,
    reject_reason: str | None,
) -> None:
    """Persist the safety decision beside the Region's render diagnostics."""
    diagnostics = dict(region.render or {})
    diagnostics.update(
        {
            "mask_provenance": "rle" if region.geometry_mask is not None else "preview",
            "inpaint_engine": str(
                (_config.load().get("inpaint") or {}).get("engine", "iopaint_lama")
            ),
            "inpaint_residual_ratio": round(float(residual_ratio), 6),
            "inpaint_ambiguity_score": round(float(ambiguity_score), 6),
            "inpaint_committed": bool(committed),
            "inpaint_reject_reason": reject_reason,
        }
    )
    if not committed:
        forced_override = diagnostics.get("forced_review_override")
        if isinstance(forced_override, dict):
            forced_override = dict(forced_override)
            forced_override.update(
                {
                    "inpaint_committed": False,
                    "resolved": False,
                    "superseded": True,
                }
            )
            diagnostics["forced_review_override"] = forced_override
        diagnostics["status"] = "preserved"
        diagnostics["reject_reason"] = reject_reason or "mask_incomplete"
    region.render = diagnostics


def _inpaint_mask(
    image: np.ndarray,
    mask: np.ndarray,
    regions: list[Region],
    iopaint_url: str | None,
    region_footprints: dict[str, _MaskFootprint] | None = None,
) -> np.ndarray:
    if not np.any(mask):
        return image.copy()
    flat_filled, remaining_mask = _fill_flat_dialogue_regions(
        image,
        mask,
        regions,
        region_footprints,
    )
    if not np.any(remaining_mask):
        return flat_filled
    engine = str((_config.load().get("inpaint") or {}).get("engine", "iopaint_lama"))
    if engine == "aot":
        edited = aot_inpaint(flat_filled, remaining_mask)
        if edited is not None:
            return _composite_masked(flat_filled, edited, remaining_mask)
    elif iopaint_url:
        edited = _iopaint_inpaint(flat_filled, remaining_mask, iopaint_url)
        if edited is not None:
            return _composite_masked(flat_filled, edited, remaining_mask)
    edited = cv2.inpaint(flat_filled, remaining_mask, 3, cv2.INPAINT_TELEA)
    return _composite_masked(flat_filled, edited, remaining_mask)


def inpaint_custom_mask(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    iopaint_url: str | None = None,
) -> np.ndarray:
    """Inpaint an explicit user-painted binary mask using the active engine."""
    if image is None or mask is None or not np.any(mask):
        return image.copy()
    binary = (mask > 0).astype(np.uint8) * 255
    engine = str((_config.load().get("inpaint") or {}).get("engine", "iopaint_lama"))
    if engine == "aot":
        edited = aot_inpaint(image, binary)
        if edited is not None:
            return _composite_masked(image, edited, binary)
    else:
        url = iopaint_url
        if url is None and engine == "iopaint_lama":
            try:
                url = get_iopaint_url()
            except Exception:
                url = None
        if url:
            edited = _iopaint_inpaint(image, binary, url)
            if edited is not None:
                return _composite_masked(image, edited, binary)
    edited = cv2.inpaint(image, binary, 3, cv2.INPAINT_TELEA)
    return _composite_masked(image, edited, binary)


def _residual_ratio(
    original: np.ndarray,
    cleaned: np.ndarray,
    source_ink_mask: np.ndarray,
    *,
    original_gray: np.ndarray | None = None,
    cleaned_gray: np.ndarray | None = None,
) -> float:
    points = cv2.findNonZero(source_ink_mask)
    if points is None:
        return 0.0
    h, w = source_ink_mask.shape[:2]
    ring_pad = 3
    x, y, bw, bh = cv2.boundingRect(points)
    bx1 = max(0, x - ring_pad)
    by1 = max(0, y - ring_pad)
    bx2 = min(w, x + bw + ring_pad)
    by2 = min(h, y + bh + ring_pad)

    mask_crop = source_ink_mask[by1:by2, bx1:bx2]
    source_pixels = mask_crop > 0
    if not np.any(source_pixels):
        return 0.0
    orig_gray_crop = (
        original_gray[by1:by2, bx1:bx2]
        if original_gray is not None
        else cv2.cvtColor(original[by1:by2, bx1:bx2], cv2.COLOR_BGR2GRAY)
    )
    clean_gray_crop = (
        cleaned_gray[by1:by2, bx1:bx2]
        if cleaned_gray is not None
        else cv2.cvtColor(cleaned[by1:by2, bx1:bx2], cv2.COLOR_BGR2GRAY)
    )
    # Select contrast-bearing source pixels component-by-component.  This is
    # polarity-neutral: black dialogue on white and white/outlined signage on
    # dark artwork are both measured, while dilation-only background pixels
    # are excluded from the residual denominator.
    contrast_pixels = np.zeros_like(source_pixels)
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_crop.astype(np.uint8),
        connectivity=8,
    )
    crop_h, crop_w = mask_crop.shape[:2]
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    for label in range(1, component_count):
        left = int(stats[label, cv2.CC_STAT_LEFT])
        top = int(stats[label, cv2.CC_STAT_TOP])
        cw = int(stats[label, cv2.CC_STAT_WIDTH])
        ch = int(stats[label, cv2.CC_STAT_HEIGHT])
        lx1 = max(0, left - ring_pad)
        ly1 = max(0, top - ring_pad)
        lx2 = min(crop_w, left + cw + ring_pad)
        ly2 = min(crop_h, top + ch + ring_pad)
        comp = labels[ly1:ly2, lx1:lx2] == label
        comp_u8 = comp.astype(np.uint8) * 255
        ring = (
            cv2.dilate(comp_u8, ring_kernel, iterations=1) > 0
        ) & ~source_pixels[ly1:ly2, lx1:lx2]
        local_orig = orig_gray_crop[ly1:ly2, lx1:lx2]
        ring_values = local_orig[ring]
        if ring_values.size:
            background = float(np.median(ring_values))
            component_contrast = comp & (
                np.abs(local_orig.astype(np.float32) - background) >= 25.0
            )
        else:
            component_contrast = comp
        if not np.any(component_contrast):
            component_contrast = comp
        contrast_pixels[ly1:ly2, lx1:lx2] |= component_contrast

    contrast_count = int(np.count_nonzero(contrast_pixels))
    if contrast_count == 0:
        return 0.0
    unchanged = contrast_pixels & (
        cv2.absdiff(orig_gray_crop, clean_gray_crop) < 20
    )
    return float(np.count_nonzero(unchanged) / contrast_count)


def _regions_with_residual(
    original: np.ndarray,
    cleaned: np.ndarray,
    regions: list[Region],
    *,
    include_inactive: bool = False,
    source_ink_by_id: dict[str, np.ndarray] | None = None,
    original_gray: np.ndarray | None = None,
    cleaned_gray: np.ndarray | None = None,
) -> dict[str, float]:
    ratios = _region_residual_ratios(
        original,
        cleaned,
        regions,
        include_inactive=include_inactive,
        source_ink_by_id=source_ink_by_id,
        original_gray=original_gray,
        cleaned_gray=cleaned_gray,
    )
    return {
        region_id: ratio
        for region_id, ratio in ratios.items()
        if ratio > _RESIDUAL_THRESHOLD
    }


def _region_residual_ratios(
    original: np.ndarray,
    cleaned: np.ndarray,
    regions: list[Region],
    *,
    include_inactive: bool = False,
    source_ink_by_id: dict[str, np.ndarray] | None = None,
    original_gray: np.ndarray | None = None,
    cleaned_gray: np.ndarray | None = None,
) -> dict[str, float]:
    orig_gray = (
        original_gray
        if original_gray is not None
        else cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    )
    clean_gray = (
        cleaned_gray
        if cleaned_gray is not None
        else cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY)
    )
    ratios: dict[str, float] = {}
    for region in regions:
        if not _region_selected_for_inpaint(
            region, include_inactive=include_inactive
        ):
            continue
        source_ink = (
            source_ink_by_id[region.id]
            if source_ink_by_id is not None and region.id in source_ink_by_id
            else make_region_mask(
                original,
                [region],
                pad=0,
                include_inactive=include_inactive,
            )
        )
        ratios[region.id] = _residual_ratio(
            original,
            cleaned,
            source_ink,
            original_gray=orig_gray,
            cleaned_gray=clean_gray,
        )
    return ratios


def _scale_regions(
    regions: list[Region],
    scale: float,
    *,
    source_shape: tuple[int, ...] | None = None,
    target_shape: tuple[int, ...] | None = None,
) -> list[Region]:
    if scale == 1.0:
        return regions
    scaled: list[Region] = []
    for region in regions:
        scaled_boxes = tuple(
            (int(x1 * scale), int(y1 * scale),
             int(x2 * scale), int(y2 * scale))
            for (x1, y1, x2, y2) in (region.text_boxes or ())
        )
        def scale_bbox(bbox):
            if bbox is None:
                return None
            return tuple(int(value * scale) for value in bbox)

        def scale_render_bbox(value):
            if not isinstance(value, (list, tuple)) or len(value) != 4:
                return copy.deepcopy(value)
            try:
                return [int(component * scale) for component in value]
            except (TypeError, ValueError):
                return copy.deepcopy(value)

        scaled_region = copy.deepcopy(region)
        scaled_region.bbox = scale_bbox(region.bbox)
        scaled_region.polygon = tuple(
            (int(px * scale), int(py * scale)) for (px, py) in region.polygon
        )
        scaled_region.render_polygon = tuple(
            (int(px * scale), int(py * scale)) for (px, py) in region.render_polygon
        )
        if source_shape is not None and target_shape is not None:
            target_height, target_width = target_shape[:2]
            exact_geometry = region_geometry_mask(
                source_shape,
                region,
                allow_legacy_polygon=False,
            )
            if exact_geometry is not None:
                scaled_geometry = cv2.resize(
                    exact_geometry,
                    (target_width, target_height),
                    interpolation=cv2.INTER_NEAREST,
                )
                scaled_region.geometry_mask = encode_mask(scaled_geometry)
            exact_render = region_render_mask(
                source_shape,
                region,
                allow_legacy_polygon=False,
            )
            if exact_render is not None:
                scaled_render = cv2.resize(
                    exact_render,
                    (target_width, target_height),
                    interpolation=cv2.INTER_NEAREST,
                )
                scaled_region.render_mask = encode_mask(scaled_render)
        scaled_region.text_boxes = scaled_boxes
        scaled_region.bubble_bbox = scale_bbox(region.bubble_bbox)
        scaled_render = dict(scaled_region.render or {})
        for key in (
            "decoration_exclusion_boxes",
            "inpaint_exclusion_boxes",
            "obstacle_boxes",
        ):
            values = scaled_render.get(key)
            if isinstance(values, (list, tuple)):
                scaled_render[key] = [
                    scale_render_bbox(value)
                    for value in values
                ]
        decorations = scaled_render.get("preserved_decorations")
        if isinstance(decorations, (list, tuple)):
            scaled_decorations = []
            for value in decorations:
                if not isinstance(value, dict):
                    scaled_decorations.append(copy.deepcopy(value))
                    continue
                item = copy.deepcopy(value)
                if "bbox" in item:
                    item["bbox"] = scale_render_bbox(item["bbox"])
                scaled_decorations.append(item)
            scaled_render["preserved_decorations"] = scaled_decorations
        scaled_region.render = scaled_render
        scaled.append(scaled_region)
    return scaled


def remove_text_regions(
    image_path: str | Path,
    regions: list[Region],
    *,
    include_inactive: bool = False,
    ignore_review_warnings: bool = False,
    force_region_ids: Collection[str] | None = None,
) -> InpaintResult:
    """Remove source glyphs with per-overlap-group transactional semantics.

    A residual failure rejects the whole connected mask group.  Rejected
    groups are never composited onto the returned image and every member is
    moved to review, preventing Phase B from rendering over source artwork.

    ``include_inactive`` may only be used with a Region list already filtered
    by the target-aware destructive safety gate.  It bypasses stale/global
    processing state, but still rejects SFX, missing text boxes and empty text.

    ``ignore_review_warnings`` is an explicit unsafe override.  A rejected
    inpaint group is committed only when it produced a non-empty attempted
    mask.  Empty masks remain blocked because there are no known pixels to
    erase safely.
    """
    image_path = Path(image_path)
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    # Work on independent geometry/state while propagating only final review
    # decisions to the caller's Region objects.
    scoped_force_ids = (
        None
        if force_region_ids is None
        else {str(region_id) for region_id in force_region_ids}
    )
    selected_regions = (
        [
            region
            for region in regions
            if (
                region.automatic_processing_enabled
                and not region.review_reasons
            )
            or (
                region.type != "sfx"
                and bool(region.text_boxes)
                and bool((region.source_text or "").strip())
                and bool(region.review_reasons)
                and set(region.review_reasons)
                <= _RETRYABLE_RENDER_REVIEW_REASONS
            )
            or (
                visual_review_override_candidate(region)
                and (
                    scoped_force_ids is None
                    or str(region.id) in scoped_force_ids
                )
            )
        ]
        if ignore_review_warnings
        else regions
    )
    safe_regions = copy.deepcopy(selected_regions)
    for region in safe_regions:
        region.text_boxes = tuple(region.text_boxes or ())

    has_text = any(
        _region_selected_for_inpaint(
            region, include_inactive=include_inactive
        )
        for region in safe_regions
    )
    if not safe_regions or not has_text:
        empty_mask = np.zeros(img_bgr.shape[:2], dtype=np.uint8)
        return InpaintResult(
            image=img_bgr,
            attempted_mask=empty_mask,
            committed_mask=empty_mask.copy(),
            succeeded_region_ids=(),
            rejected_region_ids=(),
            residual_ratios={},
        )

    # Resize very large images to avoid VRAM issues (mirrors legacy remove_text()).
    h, w = img_bgr.shape[:2]
    max_dim = 2000
    scale = 1.0
    work_img = img_bgr
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        work_img = cv2.resize(img_bgr, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_AREA)
        work_regions = _scale_regions(
            safe_regions,
            scale,
            source_shape=img_bgr.shape,
            target_shape=work_img.shape,
        )
    else:
        work_regions = safe_regions

    eligible_regions = [
        region
        for region in work_regions
        if _region_selected_for_inpaint(
            region, include_inactive=include_inactive
        )
    ]
    regions_by_id = {region.id: region for region in eligible_regions}
    original_regions_by_id = {region.id: region for region in selected_regions}

    attempted_work = np.zeros(work_img.shape[:2], dtype=np.uint8)
    footprints: dict[str, _MaskFootprint] = {}
    empty_mask_region_ids: set[str] = set()
    excluded_ink_ratios: dict[str, float] = {}
    for region in eligible_regions:
        region_mask = make_region_mask(
            work_img,
            [region],
            pad=_INITIAL_MASK_PAD,
            include_inactive=include_inactive,
            diagnostics=excluded_ink_ratios,
        )
        footprint = _mask_footprint(region_mask)
        if footprint is None:
            empty_mask_region_ids.add(region.id)
            continue
        footprints[region.id] = footprint
        _add_footprint_to_mask(attempted_work, footprint)

    if not footprints:
        for region_id in empty_mask_region_ids:
            original_region = original_regions_by_id[region_id]
            original_region.add_review_reason("mask_incomplete")
            _record_inpaint_diagnostics(
                original_region,
                residual_ratio=1.0,
                ambiguity_score=excluded_ink_ratios.get(region_id, 0.0),
                committed=False,
                reject_reason="mask_incomplete",
            )
        empty_full = np.zeros(img_bgr.shape[:2], dtype=np.uint8)
        rejected = tuple(region.id for region in safe_regions if region.id in empty_mask_region_ids)
        return InpaintResult(
            image=img_bgr,
            attempted_mask=empty_full,
            committed_mask=empty_full.copy(),
            succeeded_region_ids=(),
            rejected_region_ids=rejected,
            residual_ratios={region_id: 1.0 for region_id in rejected},
        )

    inpaint_engine = str((_config.load().get("inpaint") or {}).get("engine", "iopaint_lama"))
    iopaint_url = None if inpaint_engine == "aot" else get_iopaint_url()
    result = _inpaint_mask(
        work_img,
        attempted_work,
        eligible_regions,
        iopaint_url,
        footprints,
    )

    work_orig_gray = cv2.cvtColor(work_img, cv2.COLOR_BGR2GRAY)
    source_ink_by_id = {
        region.id: make_region_mask(
            work_img,
            [region],
            pad=0,
            include_inactive=include_inactive,
        )
        for region in eligible_regions
    }
    first_ratios = _region_residual_ratios(
        work_img,
        result,
        eligible_regions,
        include_inactive=include_inactive,
        source_ink_by_id=source_ink_by_id,
        original_gray=work_orig_gray,
    )
    first_residual = {
        region_id: ratio
        for region_id, ratio in first_ratios.items()
        if ratio > _RESIDUAL_THRESHOLD
    }
    if first_residual:
        retry_regions = [regions_by_id[region_id] for region_id in first_residual]
        retry_mask = np.zeros(work_img.shape[:2], dtype=np.uint8)
        retry_footprints: dict[str, _MaskFootprint] = {}
        for region in retry_regions:
            retry_region_mask = make_region_mask(
                work_img,
                [region],
                pad=_RETRY_MASK_PAD,
                include_inactive=include_inactive,
            )
            retry_footprint = _mask_footprint(retry_region_mask)
            if retry_footprint is None:
                continue
            retry_footprints[region.id] = retry_footprint
            _add_footprint_to_mask(retry_mask, retry_footprint)
        logger.info("Retrying inpaint once for %d residual text regions", len(retry_regions))
        result = _inpaint_mask(
            result,
            retry_mask,
            retry_regions,
            iopaint_url,
            retry_footprints,
        )
        attempted_work = np.maximum(attempted_work, retry_mask)
        for region in retry_regions:
            footprints[region.id] = _merge_footprints(
                footprints.get(region.id),
                retry_footprints.get(region.id),
            )
        residual_ratios = _region_residual_ratios(
            work_img,
            result,
            eligible_regions,
            include_inactive=include_inactive,
            source_ink_by_id=source_ink_by_id,
            original_gray=work_orig_gray,
        )
    else:
        residual_ratios = first_ratios
    ambiguous_excluded_region_ids = {
        region_id
        for region_id, ratio in excluded_ink_ratios.items()
        if ratio > _EXCLUDED_INK_REVIEW_THRESHOLD
    }
    failed_region_ids = {
        region_id
        for region_id, ratio in residual_ratios.items()
        if ratio > _RESIDUAL_THRESHOLD
    } | empty_mask_region_ids | ambiguous_excluded_region_ids

    rejected_region_ids = set(empty_mask_region_ids)
    for group in _overlap_groups(footprints):
        if group & failed_region_ids:
            rejected_region_ids.update(group)

    force_committed_region_ids = set()
    if ignore_review_warnings:
        force_committed_region_ids = rejected_region_ids - empty_mask_region_ids
        if scoped_force_ids is not None:
            force_committed_region_ids = {
                region_id
                for region_id in force_committed_region_ids
                if str(region_id) in scoped_force_ids
            }
    effective_rejected_region_ids = (
        rejected_region_ids - force_committed_region_ids
    )
    rejected_work = np.zeros_like(attempted_work)
    for region_id in rejected_region_ids:
        footprint = footprints.get(region_id)
        if footprint is not None and region_id in effective_rejected_region_ids:
            _add_footprint_to_mask(rejected_work, footprint)
        original_region = original_regions_by_id.get(region_id)
        if original_region is not None:
            ratio = residual_ratios.get(region_id, 0.0)
            logger.warning(
                "Rejecting inpaint region %s (residual %.1f%%, excluded ink %.1f%%)",
                region_id,
                ratio * 100,
                excluded_ink_ratios.get(region_id, 0.0) * 100,
            )
            original_region.add_review_reason("mask_incomplete")

    for region in eligible_regions:
        original_region = original_regions_by_id.get(region.id)
        if original_region is None:
            continue
        residual_ratio = residual_ratios.get(region.id, 1.0)
        ambiguity_score = excluded_ink_ratios.get(region.id, 0.0)
        reject_reason: str | None = None
        if region.id in rejected_region_ids:
            if region.id in empty_mask_region_ids:
                reject_reason = "mask_incomplete"
            elif region.id in ambiguous_excluded_region_ids:
                reject_reason = "protected_component_ambiguous"
            elif region.id in failed_region_ids:
                reject_reason = "residual_glyph"
            else:
                reject_reason = "overlap_group_rollback"
        forced_commit = region.id in force_committed_region_ids
        _record_inpaint_diagnostics(
            original_region,
            residual_ratio=residual_ratio,
            ambiguity_score=ambiguity_score,
            committed=region.id not in effective_rejected_region_ids,
            reject_reason=reject_reason,
        )
        if forced_commit:
            record_forced_review_override(
                original_region,
                ("mask_incomplete",),
                inpaint_committed=True,
                validation_reason=reject_reason,
            )

    committed_work = attempted_work.copy()
    committed_work[rejected_work > 0] = 0

    if scale < 1.0:
        edited_full = cv2.resize(result, (w, h), interpolation=cv2.INTER_LANCZOS4)
        attempted_full = cv2.resize(
            attempted_work, (w, h), interpolation=cv2.INTER_NEAREST
        )
        committed_full = cv2.resize(
            committed_work, (w, h), interpolation=cv2.INTER_NEAREST
        )
    else:
        edited_full = result
        attempted_full = attempted_work
        committed_full = committed_work

    # This final masked composite is the transaction commit.  It also guards
    # against resize interpolation modifying pixels outside accepted masks.
    final_image = img_bgr.copy()
    final_image[committed_full > 0] = edited_full[committed_full > 0]

    ordered_attempted_ids = [region.id for region in safe_regions if region.id in footprints]
    succeeded_region_ids = tuple(
        region_id
        for region_id in ordered_attempted_ids
        if region_id not in effective_rejected_region_ids
    )
    rejected_ordered = tuple(
        region.id
        for region in safe_regions
        if region.id in effective_rejected_region_ids
    )
    for region_id in empty_mask_region_ids:
        residual_ratios[region_id] = 1.0

    return InpaintResult(
        image=final_image,
        attempted_mask=attempted_full,
        committed_mask=committed_full,
        succeeded_region_ids=succeeded_region_ids,
        rejected_region_ids=rejected_ordered,
        residual_ratios=residual_ratios,
    )


def remove_text(image_path: str | Path,
                boxes: list[BubbleBox]) -> np.ndarray:
    """
    Remove text from *image_path* at the given bounding boxes.

    Returns the cleaned image as a BGR numpy array.
    """
    image_path = Path(image_path)
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    if not boxes:
        return img_bgr  # nothing to remove

    # Resize very large images to avoid VRAM issues
    h, w = img_bgr.shape[:2]
    max_dim = 2000
    scale = 1.0
    work_img = img_bgr
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        work_img = cv2.resize(img_bgr, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_AREA)
        scaled_boxes = [
            BubbleBox(id=b.id,
                      x=int(b.x * scale), y=int(b.y * scale),
                      w=int(b.w * scale), h=int(b.h * scale),
                      text_jp=b.text_jp)
            for b in boxes
        ]
    else:
        scaled_boxes = boxes

    mask = _make_mask(work_img.shape, scaled_boxes)

    # Try IOPaint first
    inpaint_engine = str((_config.load().get("inpaint") or {}).get("engine", "iopaint_lama"))
    iopaint_url = None if inpaint_engine == "aot" else get_iopaint_url()
    result = None
    if iopaint_url:
        result = _iopaint_inpaint(work_img, mask, iopaint_url)

    # Fallback
    if result is None:
        logger.info("Using white-fill fallback for inpainting")
        result = _fallback_fill(work_img, scaled_boxes)

    # Scale back if needed
    if scale < 1.0:
        result = cv2.resize(result, (w, h), interpolation=cv2.INTER_LANCZOS4)

    return result
