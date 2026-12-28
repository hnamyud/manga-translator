"""
render.py — Draw translated Vietnamese text onto inpainted manga pages.

Auto-fits balanced multiline text inside a polygon-safe render rectangle.
"""

from __future__ import annotations

import logging
import time
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

from pipeline import config as _config
from pipeline.font_registry import (
    FontProfile,
    font_supports_vietnamese,
    resolve_fallback_fonts,
    resolve_font_profile,
)
from pipeline.ocr import BubbleBox
from pipeline.translate import render_processing_enabled_for_target

logger = logging.getLogger(__name__)

def _font_supports_vietnamese(path: Path) -> bool:
    """Compatibility wrapper around the registry's complete validator."""
    return font_supports_vietnamese(path)


def _find_font() -> Path | None:
    settings = _config.load().get("rendering", {})
    profile = resolve_font_profile(str(settings.get("dialogue_font_id") or ""))
    return None if profile is None else profile.path


# ──────────────────────────────────────────────
# Text fitting
# ──────────────────────────────────────────────

_SIZE_REDUCTION_LIMIT = 0.25
_WORD_INTEGRITY_REDUCTION_LIMIT = 0.35

# A layout can fail because the text is genuinely too large for its bubble, or
# only because another region already committed glyphs to those pixels.  Both
# fail closed as ``layout_unfit``, but the second is a duplicate detection
# rather than an overlong translation, so shortening the text cannot help.
DUPLICATE_INK_REJECT_REASON = "duplicate_ink"

# Marks a region routed to V2 only because its translation has several segments.
# Unlike a configured ``layout_engine: v2``, this opt-in must not cost the region
# its render: if the planner cannot seat every segment separately, the legacy
# path draws the joined text as before.
MULTI_SEGMENT_OPT_IN_KEY = "multi_segment_opt_in"

_VALID_BUBBLE_STYLES = frozenset({"normal", "shout", "thought", "narration_box"})
_INTENSE_SHOUT_MARKERS = ("!!", "!?", "?!", "！？", "？！", "！！")


@dataclass(frozen=True, slots=True)
class BubbleStyleSpec:
    style: Literal["normal", "shout", "thought", "narration_box"]
    preferred_role: Literal["dialogue", "narration"]
    extra_stroke_em: float = 0.0
    shear_x: float = 0.0
    uppercase_emphasis: bool = False
    target_occupancy: float | None = None


_STYLE_SPECS: dict[str, BubbleStyleSpec] = {
    "normal": BubbleStyleSpec("normal", "dialogue"),
    "shout": BubbleStyleSpec(
        "shout",
        "dialogue",
        extra_stroke_em=0.032,
        uppercase_emphasis=True,
        target_occupancy=0.76,
    ),
    "thought": BubbleStyleSpec(
        "thought",
        "dialogue",
        shear_x=0.14,
    ),
    "narration_box": BubbleStyleSpec("narration_box", "narration"),
}


def _largest_region_contour(region, image_shape: tuple[int, ...]) -> tuple[np.ndarray | None, bool]:
    """Return (largest_contour, from_authoritative_mask) for bubble style analysis."""
    if getattr(region, "geometry_mask", None) is not None:
        try:
            from pipeline.bubble_segmentation import region_geometry_mask

            mask = region_geometry_mask(image_shape, region, allow_legacy_polygon=False)
            if mask is not None and np.any(mask):
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    return max(contours, key=cv2.contourArea), True
        except Exception:
            pass
    polygon = tuple(getattr(region, "polygon", ()) or ())
    if bool(getattr(region, "geometry_verified", False)) and len(polygon) >= 5:
        contour = np.asarray(polygon, dtype=np.int32).reshape((-1, 1, 2))
        if cv2.contourArea(contour) > 0:
            return contour, False
    return None, False


def _is_parenthesized_thought(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < 3:
        return False
    return (
        (stripped.startswith("(") and stripped.endswith(")"))
        or (stripped.startswith("（") and stripped.endswith("）"))
        or (stripped.startswith("『") and stripped.endswith("』"))
    )


def classify_bubble_style(
    region,
    image_shape: tuple[int, ...],
    text: str = "",
) -> BubbleStyleSpec:
    """Classify dialogue bubble emotion/geometry for typography emphasis."""
    render_meta = getattr(region, "render", {}) or {}
    override = str(render_meta.get("bubble_style") or "").strip().lower()
    if override in _VALID_BUBBLE_STYLES:
        return _STYLE_SPECS[override]

    if getattr(region, "type", "dialogue") == "ambient":
        return _STYLE_SPECS["narration_box"]

    contour, from_auth_mask = _largest_region_contour(region, image_shape)
    solidity = 1.0
    perimeter_ratio = 1.0
    is_spiky = False
    is_scalloped = False
    is_rect_box = False
    if contour is not None:
        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, True))
        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull))
        hull_perimeter = float(cv2.arcLength(hull, True))
        if area > 0 and hull_area > 0 and hull_perimeter > 0:
            solidity = area / hull_area
            # Smooth pixel-staircase noise on rasterized masks before comparing
            # perimeter ratios so calm oval bubbles are not misread as spiky.
            smoothed = cv2.approxPolyDP(contour, 0.015 * perimeter, True)
            smoothed_perimeter = float(cv2.arcLength(smoothed, True))
            perimeter_ratio = smoothed_perimeter / hull_perimeter
            is_spiky = solidity < 0.82 or perimeter_ratio > 1.28
            is_scalloped = (1.08 <= perimeter_ratio <= 1.28) and solidity >= 0.85
            is_rect_box = False

    source_text = str(getattr(region, "source_text", "") or "").strip()
    target_text = str(text or "").strip()
    combined = f"{source_text} {target_text}"
    has_intense_shout = any(marker in combined for marker in _INTENSE_SHOUT_MARKERS)
    has_excl_or_q = any(ch in combined for ch in ("!", "！", "?", "？", "☆", "♡"))
    trailing_ellipsis = (
        target_text.endswith(("...", "…"))
        or source_text.endswith(("...", "…", "．．．"))
    )
    is_thought_text = (
        not has_intense_shout
        and (
            _is_parenthesized_thought(source_text)
            or _is_parenthesized_thought(target_text)
            or (trailing_ellipsis and not has_excl_or_q and len(target_text or source_text) >= 6)
        )
    )

    if is_spiky or has_intense_shout:
        return _STYLE_SPECS["shout"]
    if is_rect_box:
        return _STYLE_SPECS["narration_box"]
    if is_thought_text or (is_scalloped and not has_excl_or_q):
        return _STYLE_SPECS["thought"]
    return _STYLE_SPECS["normal"]


def detect_text_angle(image: np.ndarray, region) -> float:
    """Estimate tilt angle (degrees) for tilted ambient signage; returns 0.0 if flat."""
    if image is None or image.size == 0 or getattr(region, "type", "") != "ambient":
        return 0.0
    boxes = tuple(getattr(region, "text_boxes", ()) or ())
    if not boxes:
        return 0.0
    h, w = image.shape[:2]
    x1 = max(0, min(int(b[0]) for b in boxes))
    y1 = max(0, min(int(b[1]) for b in boxes))
    x2 = min(w, max(int(b[2]) for b in boxes))
    y2 = min(h, max(int(b[3]) for b in boxes))
    if x2 - x1 < 12 or y2 - y1 < 12:
        return 0.0
    crop = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    median = float(np.median(gray))
    p98 = float(np.percentile(gray, 98.0))
    if median < 140.0 and p98 - median >= 45.0:
        ink = np.where(gray >= max(190.0, median + 45.0), 255, 0).astype(np.uint8)
    elif median > 200.0:
        ink = np.where(gray < 180, 255, 0).astype(np.uint8)
    else:
        _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    pts = cv2.findNonZero(ink)
    if pts is None or len(pts) < 40:
        return 0.0
    (_cx, _cy), (rw, rh), raw_angle = cv2.minAreaRect(pts)
    long_side = max(float(rw), float(rh))
    short_side = max(1.0, min(float(rw), float(rh)))
    if long_side / short_side < 1.6:
        return 0.0
    angle = float(raw_angle)
    if rw < rh:
        angle += 90.0
    while angle > 90.0:
        angle -= 180.0
    while angle <= -90.0:
        angle += 180.0
    if not (6.0 <= abs(angle) <= 45.0):
        return 0.0
    aabb_area = float((x2 - x1) * (y2 - y1))
    min_rect_area = float(rw * rh)
    if min_rect_area >= 0.78 * aabb_area:
        return 0.0
    return round(angle, 2)


@dataclass(frozen=True, slots=True)
class _WrapResult:
    lines: tuple[str, ...]
    hard_splits: int = 0


@dataclass(frozen=True, slots=True)
class _FitCandidate:
    size: int
    font: ImageFont.FreeTypeFont
    lines: tuple[str, ...]
    hard_splits: int
    bbox: tuple[float, float, float, float]
    raggedness: float
    mode: str = "legacy"
    occupancy: float = 0.0
    width_factor: float = 1.0


@dataclass(frozen=True, slots=True)
class LayoutFit:
    font: ImageFont.FreeTypeFont
    lines: tuple[str, ...]
    box: tuple[int, int, int, int]
    mode: str
    occupancy: float
    raggedness: float
    font_profile_id: str
    outside_pixels: int = 0
    obstacle_pixels: int = 0


@dataclass(frozen=True, slots=True)
class _LegacyFitSearch:
    """Result of the benchmark-gated legacy layout search.

    Keeping the configured bounds next to the result makes failures
    diagnosable without duplicating the size calculation in each caller.
    """

    fit: LayoutFit | None
    candidate_count: int
    min_size: int
    max_size: int
    candidates: tuple[LayoutFit, ...] = ()


def _normalize_text(text: str) -> str:
    return unicodedata.normalize(
        "NFC",
        text.replace("\r\n", "\n").replace("\r", "\n"),
    )


def _line_spacing(font: ImageFont.FreeTypeFont, line_gap_em: float = 0.08) -> int:
    """Return scale-aware extra spacing shared by measurement and drawing."""
    return max(1, int(round(getattr(font, "size", 10) * line_gap_em)))


def _multiline_bbox(
    draw: ImageDraw.ImageDraw,
    lines: tuple[str, ...] | list[str],
    font: ImageFont.FreeTypeFont,
    line_gap_em: float = 0.08,
    fallback_by_glyph: dict[str, FontProfile] | None = None,
) -> tuple[float, float, float, float]:
    if fallback_by_glyph:
        return _mixed_multiline_bbox(
            draw,
            lines,
            font,
            fallback_by_glyph,
            line_gap_em=line_gap_em,
        )
    return draw.multiline_textbbox(
        (0, 0),
        "\n".join(lines),
        font=font,
        spacing=_line_spacing(font, line_gap_em),
        align="center",
    )


def _text_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    fallback_by_glyph: dict[str, FontProfile] | None = None,
) -> float:
    if not text:
        return 0
    if fallback_by_glyph:
        bbox, _advance = _mixed_line_bbox(
            draw,
            text,
            font,
            fallback_by_glyph,
        )
        return bbox[2] - bbox[0]
    if "\n" not in text and hasattr(font, "getbbox"):
        bbox = font.getbbox(text)
        return 0.0 if bbox is None else float(bbox[2] - bbox[0])
    left, _top, right, _bottom = draw.multiline_textbbox(
        (0, 0), text, font=font, spacing=_line_spacing(font), align="center"
    )
    return right - left


def _text_clusters(text: str) -> list[str]:
    """Group combining marks with their base for an emergency hard split."""
    clusters: list[str] = []
    for char in text:
        if clusters and (unicodedata.combining(char) or char == "\ufe0f"):
            clusters[-1] += char
        else:
            clusters.append(char)
    return clusters


def _split_oversized_word(
    word: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
    draw: ImageDraw.ImageDraw,
    fallback_by_glyph: dict[str, FontProfile] | None = None,
) -> list[str]:
    chunks: list[str] = []
    current = ""
    for cluster in _text_clusters(word):
        trial = f"{current}{cluster}"
        if (
            current
            and _text_width(
                draw,
                trial,
                font,
                fallback_by_glyph,
            )
            > max_width
        ):
            chunks.append(current)
            current = cluster
        else:
            current = trial
    if current:
        chunks.append(current)
    return chunks or [word]


def _wrap_text_result(
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
    draw: ImageDraw.ImageDraw | None = None,
    fallback_by_glyph: dict[str, FontProfile] | None = None,
    *,
    width_cache: dict[str, float] | None = None,
) -> _WrapResult:
    """Wrap words while preserving user-supplied line breaks."""
    normalized = _normalize_text(text)
    if max_width <= 0:
        return _WrapResult(tuple(normalized.split("\n")))

    measure = draw or ImageDraw.Draw(Image.new("L", (1, 1), 0))
    if width_cache is None:
        width_cache = {}

    def width_of(value: str) -> float:
        cached = width_cache.get(value)
        if cached is None:
            cached = _text_width(
                measure,
                value,
                font,
                fallback_by_glyph,
            )
            width_cache[value] = cached
        return cached

    lines: list[str] = []
    hard_splits = 0

    for paragraph in normalized.split("\n"):
        words = paragraph.split()
        if not words:
            lines.append("")
            continue

        current = ""
        for word in words:
            trial = f"{current} {word}".strip()
            if width_of(trial) <= max_width:
                current = trial
                continue

            if current:
                lines.append(current)
                current = ""

            if width_of(word) <= max_width:
                current = word
                continue

            chunks = _split_oversized_word(
                word,
                font,
                max_width,
                measure,
                fallback_by_glyph,
            )
            if len(chunks) > 1:
                hard_splits += 1
            lines.extend(chunks[:-1])
            current = chunks[-1]

        if current:
            lines.append(current)

    return _WrapResult(tuple(lines or [normalized]), hard_splits)


def _wrap_text(text: str, font: ImageFont.FreeTypeFont,
               max_width: int) -> list[str]:
    """Compatibility wrapper returning only the selected text lines."""
    return list(_wrap_text_result(text, font, max_width).lines)


def _fit_font_size(text: str, box_w: int, box_h: int,
                   font_path: Path,
                   max_size: int = 28, min_size: int = 8) -> tuple[ImageFont.FreeTypeFont, list[str]]:
    """
    Select a readable layout within the box.

    Normal balancing may shrink by at most 25 percent from the largest fitting
    size.  Only when every candidate in that band breaks a word may the search
    extend to 35 percent, which keeps names such as ``Ph-Folgen`` intact.
    Within the active band, fewer lines take priority over maximizing size.
    """
    padding = 6
    usable_w = box_w - padding * 2
    usable_h = box_h - padding * 2

    measure = ImageDraw.Draw(Image.new("L", (1, 1), 0))
    candidates: list[_FitCandidate] = []
    for size in range(max_size, min_size - 1, -1):
        font = ImageFont.truetype(str(font_path), size)
        wrapped = _wrap_text_result(text, font, usable_w, measure)
        bbox = _multiline_bbox(measure, wrapped.lines, font)
        block_w = bbox[2] - bbox[0]
        block_h = bbox[3] - bbox[1]
        if block_w > usable_w or block_h > usable_h:
            continue
        widths = [_text_width(measure, line, font) for line in wrapped.lines]
        widest = max(widths, default=0)
        raggedness = sum((widest - width) ** 2 for width in widths)
        candidates.append(
            _FitCandidate(
                size=size,
                font=font,
                lines=wrapped.lines,
                hard_splits=wrapped.hard_splits,
                bbox=bbox,
                raggedness=raggedness,
            )
        )

    if candidates:
        largest_size = max(candidate.size for candidate in candidates)
        size_floor = max(
            min_size,
            int(largest_size * (1.0 - _SIZE_REDUCTION_LIMIT)),
        )
        balanced = [candidate for candidate in candidates if candidate.size >= size_floor]
        if not any(candidate.hard_splits == 0 for candidate in balanced):
            word_floor = max(
                min_size,
                int(largest_size * (1.0 - _WORD_INTEGRITY_REDUCTION_LIMIT)),
            )
            word_safe = [
                candidate
                for candidate in candidates
                if candidate.size >= word_floor and candidate.hard_splits == 0
            ]
            if word_safe:
                balanced = word_safe
        best = min(
            balanced,
            key=lambda candidate: (
                candidate.hard_splits > 0,
                candidate.hard_splits,
                len(candidate.lines),
                -candidate.size,
                candidate.raggedness,
            ),
        )
        return best.font, list(best.lines)

    fallback_font = ImageFont.truetype(str(font_path), min_size)
    fallback = _wrap_text_result(text, fallback_font, max(usable_w, 1), measure)
    return fallback_font, list(fallback.lines)


def _page_font_size_bounds(
    page_height: int,
    profile: FontProfile,
    settings: dict | None = None,
) -> tuple[int, int]:
    """Return the shared page-relative font-size range for both engines."""
    cfg = settings or {}
    try:
        min_ratio = float(cfg.get("min_font_ratio", 0.0125))
    except (TypeError, ValueError):
        min_ratio = 0.0125
    try:
        max_ratio = float(cfg.get("max_font_ratio", 0.035))
    except (TypeError, ValueError):
        max_ratio = 0.035
    try:
        size_scale = float(profile.size_scale)
    except (TypeError, ValueError):
        size_scale = 1.0

    if not np.isfinite(min_ratio) or min_ratio <= 0:
        min_ratio = 0.0125
    if not np.isfinite(max_ratio) or max_ratio <= 0:
        max_ratio = 0.035
    if not np.isfinite(size_scale) or size_scale <= 0:
        size_scale = 1.0

    height = max(1, int(page_height))
    min_size = max(10, min(96, int(round(height * min_ratio * size_scale))))
    max_size = max(
        min_size,
        max(10, min(96, int(round(height * max_ratio * size_scale)))),
    )
    return min_size, max_size


def _fit_font_size_legacy(
    text: str,
    box: tuple[int, int, int, int],
    profile: FontProfile,
    *,
    page_height: int,
    settings: dict | None = None,
    fallback_by_glyph: dict[str, FontProfile] | None = None,
    size_range: tuple[int, int] | None = None,
    stop_below_near_largest: bool = False,
) -> _LegacyFitSearch:
    """Fit legacy centered text with the configured page-relative scale.

    Unlike :func:`_fit_font_size`, this production path has no overflowing
    fallback.  If the configured minimum size cannot fit, ``fit`` is ``None``
    and the caller must preserve the source region.
    """
    cfg = settings or {}
    x, y, box_w, box_h = box
    min_size, max_size = _page_font_size_bounds(page_height, profile, cfg)
    if box_w <= 0 or box_h <= 0:
        return _LegacyFitSearch(None, 0, min_size, max_size)

    try:
        target = float(cfg.get("target_height_occupancy", 0.65))
    except (TypeError, ValueError):
        target = 0.65
    if not np.isfinite(target):
        target = 0.65
    target = min(1.0, max(0.0, target))

    start_size, end_size = size_range if size_range is not None else (max_size, min_size)
    if start_size < end_size:
        return _LegacyFitSearch(None, 0, min_size, max_size)
    measure = ImageDraw.Draw(Image.new("L", (1, 1), 0))
    candidates: list[_FitCandidate] = []
    near_floor: int | None = None
    for size in range(start_size, end_size - 1, -1):
        font = _load_fallback_font(str(profile.path), size, profile.sha256)
        stroke_width = max(0, int(round(size * profile.stroke_em)))
        # Reserve the same 0.15 em boundary clearance used by the exact
        # raster validator.  This also scales the old fixed six-pixel padding
        # on high-resolution pages.
        padding = max(6, int(np.ceil(size * 0.15)) + stroke_width)
        usable_w = box_w - padding * 2
        usable_h = box_h - padding * 2
        if usable_w <= 0 or usable_h <= 0:
            continue

        size_width_cache: dict[str, float] = {}
        wrapped = _wrap_text_result(
            text,
            font,
            usable_w,
            measure,
            fallback_by_glyph,
            width_cache=size_width_cache,
        )
        if fallback_by_glyph:
            bbox = _mixed_multiline_bbox(
                measure,
                wrapped.lines,
                font,
                fallback_by_glyph,
                line_gap_em=profile.line_gap_em,
                stroke_width=stroke_width,
            )
        else:
            bbox = measure.multiline_textbbox(
                (0, 0),
                "\n".join(wrapped.lines),
                font=font,
                spacing=_line_spacing(font, profile.line_gap_em),
                align="center",
                stroke_width=stroke_width,
            )
        block_w = bbox[2] - bbox[0]
        block_h = bbox[3] - bbox[1]
        if block_w <= usable_w and block_h <= usable_h:
            widths = [
                size_width_cache[line] if line in size_width_cache else _text_width(
                    measure,
                    line,
                    font,
                    fallback_by_glyph,
                )
                for line in wrapped.lines
            ]
            widest = max(widths, default=0.0)
            raggedness = sum((widest - width) ** 2 for width in widths) / max(
                usable_w * usable_w, 1
            )
            candidates.append(
                _FitCandidate(
                    size=size,
                    font=font,
                    lines=wrapped.lines,
                    hard_splits=wrapped.hard_splits,
                    bbox=bbox,
                    raggedness=raggedness,
                    mode="legacy_horizontal",
                    occupancy=block_h / max(usable_h, 1),
                )
            )
            if stop_below_near_largest and near_floor is None:
                near_floor = max(end_size, int(np.ceil(size * 0.90)))
        if near_floor is not None and size <= near_floor:
            break

    if not candidates:
        return _LegacyFitSearch(None, 0, min_size, max_size)

    largest = max(candidate.size for candidate in candidates)
    near_largest = [
        candidate
        for candidate in candidates
        if candidate.size >= max(min_size, int(np.ceil(largest * 0.90)))
    ]
    best = min(
        near_largest,
        key=lambda candidate: (
            candidate.hard_splits > 0,
            candidate.hard_splits,
            abs(candidate.occupancy - target),
            candidate.raggedness,
            -candidate.size,
            len(candidate.lines),
        ),
    )
    ordered = [best]
    ordered.extend(
        candidate
        for candidate in sorted(
            candidates,
            key=lambda candidate: (
                candidate.hard_splits > 0,
                candidate.hard_splits,
                -candidate.size,
                abs(candidate.occupancy - target),
                candidate.raggedness,
                len(candidate.lines),
            ),
        )
        if candidate is not best
    )
    layout_candidates = tuple(
        LayoutFit(
            font=candidate.font,
            lines=candidate.lines,
            box=(x, y, box_w, box_h),
            mode=candidate.mode,
            occupancy=candidate.occupancy,
            raggedness=candidate.raggedness,
            font_profile_id=profile.id,
        )
        for candidate in ordered
    )
    return _LegacyFitSearch(
        layout_candidates[0],
        len(candidates),
        min_size,
        max_size,
        layout_candidates,
    )


_ORPHAN_LINE_START = set(",.;:!?…)]}”’")


def _wrap_paragraph_dp(
    words: list[str],
    font: ImageFont.FreeTypeFont,
    max_width: int,
    draw: ImageDraw.ImageDraw,
    width_cache: dict[tuple[int, str], float] | None = None,
    fallback_by_glyph: dict[str, FontProfile] | None = None,
) -> tuple[str, ...] | None:
    """Balanced word wrapping without ever splitting a word or punctuation."""
    if not words:
        return ("",)
    cache = width_cache if width_cache is not None else {}

    def width_of(value: str) -> float:
        key = (font.size, value)
        measured = cache.get(key)
        if measured is None:
            measured = _text_width(
                draw,
                value,
                font,
                fallback_by_glyph,
            )
            cache[key] = measured
        return measured

    widths = [width_of(word) for word in words]
    if any(width > max_width for width in widths):
        return None

    count = len(words)
    costs = [float("inf")] * (count + 1)
    previous = [-1] * (count + 1)
    costs[0] = 0.0
    for start in range(count):
        if costs[start] == float("inf"):
            continue
        for end in range(start + 1, count + 1):
            line = " ".join(words[start:end])
            width = width_of(line)
            if width > max_width:
                break
            # Leading punctuation is valid at the start of the paragraph
            # (for example an intentional Vietnamese hesitation "...ta").
            # It is only an orphan when wrapping would move it to a later line.
            if start > 0 and line and line[0] in _ORPHAN_LINE_START:
                continue
            slack = max_width - width
            # The final line is allowed to be shorter, but not free: a small
            # penalty avoids a single orphan word when a balanced alternative
            # exists at the same font size.
            weight = 0.18 if end == count else 1.0
            orphan_penalty = max_width * max_width if end - start == 1 and start > 0 else 0.0
            candidate = costs[start] + weight * slack * slack + 0.15 * orphan_penalty
            if candidate < costs[end]:
                costs[end] = candidate
                previous[end] = start

    if previous[count] < 0:
        return None
    lines: list[str] = []
    cursor = count
    while cursor > 0:
        start = previous[cursor]
        if start < 0:
            return None
        lines.append(" ".join(words[start:cursor]))
        cursor = start
    lines.reverse()
    return tuple(lines)


def _wrap_text_dp(
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
    draw: ImageDraw.ImageDraw,
    width_cache: dict[tuple[int, str], float] | None = None,
    fallback_by_glyph: dict[str, FontProfile] | None = None,
) -> tuple[str, ...] | None:
    lines: list[str] = []
    for paragraph in _normalize_text(text).split("\n"):
        wrapped = _wrap_paragraph_dp(
            paragraph.split(),
            font,
            max_width,
            draw,
            width_cache,
            fallback_by_glyph,
        )
        if wrapped is None:
            return None
        lines.extend(wrapped)
    return tuple(lines or ("",))


def _layout_modes_for_box(width: int, height: int, override: str = "") -> tuple[str, ...]:
    if override in {"horizontal_wide", "horizontal_columnar"}:
        return (override,)
    aspect = width / max(height, 1)
    if aspect >= 1.25:
        return ("horizontal_wide",)
    if aspect <= 0.65:
        return ("horizontal_columnar",)
    return ("horizontal_wide", "horizontal_columnar")


def _fit_font_size_v2(
    text: str,
    box: tuple[int, int, int, int],
    profile: FontProfile,
    *,
    page_height: int,
    mode_override: str = "",
    settings: dict | None = None,
    fallback_by_glyph: dict[str, FontProfile] | None = None,
) -> LayoutFit | None:
    """Fit one block using page-normalized size and balanced DP wrapping."""
    cfg = settings or {}
    x, y, box_w, box_h = box
    padding = max(4, int(round(page_height * 0.00375)))
    usable_w = max(1, box_w - padding * 2)
    usable_h = max(1, box_h - padding * 2)
    min_size, max_size = _page_font_size_bounds(page_height, profile, cfg)
    target = float(cfg.get("target_height_occupancy", 0.65))

    measure = ImageDraw.Draw(Image.new("L", (1, 1), 0))
    candidates: list[tuple[_FitCandidate, tuple[int, int, int, int]]] = []
    font_cache: dict[int, ImageFont.FreeTypeFont] = {}
    width_cache: dict[tuple[int, str], float] = {}
    for mode in _layout_modes_for_box(box_w, box_h, mode_override):
        width_factors = (
            (1.0, 0.84)
            if mode == "horizontal_wide"
            else (0.68, 0.82)
        )
        for width_factor in width_factors:
            layout_width = max(1, int(round(usable_w * width_factor)))
            evaluation_cache: dict[int, _FitCandidate | None] = {}

            def evaluate(size: int) -> _FitCandidate | None:
                if size in evaluation_cache:
                    return evaluation_cache[size]
                font = font_cache.get(size)
                if font is None:
                    font = _load_fallback_font(str(profile.path), size, profile.sha256)
                    font_cache[size] = font
                lines = _wrap_text_dp(
                    text,
                    font,
                    layout_width,
                    measure,
                    width_cache,
                    fallback_by_glyph,
                )
                if lines is None:
                    evaluation_cache[size] = None
                    return None
                bbox = _multiline_bbox(
                    measure,
                    lines,
                    font,
                    profile.line_gap_em,
                    fallback_by_glyph,
                )
                block_w = bbox[2] - bbox[0]
                block_h = bbox[3] - bbox[1]
                if block_w > layout_width or block_h > usable_h:
                    evaluation_cache[size] = None
                    return None
                widths = []
                for line in lines:
                    key = (font.size, line)
                    if key not in width_cache:
                        width_cache[key] = _text_width(
                            measure,
                            line,
                            font,
                            fallback_by_glyph,
                        )
                    widths.append(width_cache[key])
                widest = max(widths, default=0.0)
                raggedness = sum((widest - width) ** 2 for width in widths) / max(layout_width * layout_width, 1)
                occupancy = block_h / max(usable_h, 1)
                result = _FitCandidate(
                    size=size,
                    font=font,
                    lines=lines,
                    hard_splits=0,
                    bbox=bbox,
                    raggedness=raggedness,
                    mode=mode,
                    occupancy=occupancy,
                    width_factor=width_factor,
                )
                evaluation_cache[size] = result
                return result

            # Fit is monotonic enough for a bounded binary search: decreasing
            # the font cannot make a previously fitting word wider.  Evaluate
            # only three sizes inside the final 10% balancing band.
            if evaluate(min_size) is None:
                continue
            low, high = min_size, max_size
            largest_fitting = min_size
            while low <= high:
                midpoint = (low + high) // 2
                if evaluate(midpoint) is not None:
                    largest_fitting = midpoint
                    low = midpoint + 1
                else:
                    high = midpoint - 1
            sizes = {
                largest_fitting,
                max(min_size, int(round(largest_fitting * 0.95))),
                max(min_size, int(np.ceil(largest_fitting * 0.90))),
            }
            slot_x = x + padding + (usable_w - layout_width) // 2
            slot = (slot_x, y + padding, layout_width, usable_h)
            for size in sorted(sizes, reverse=True):
                candidate = evaluate(size)
                if candidate is not None:
                    candidates.append((candidate, slot))

    if not candidates:
        return None
    largest = max(candidate.size for candidate, _slot in candidates)
    balanced = [item for item in candidates if item[0].size >= max(min_size, int(largest * 0.90))]
    candidate, slot = min(
        balanced,
        key=lambda item: (
            abs(item[0].occupancy - target),
            item[0].raggedness,
            -item[0].size,
            len(item[0].lines),
            -item[0].width_factor,
        ),
    )
    return LayoutFit(
        font=candidate.font,
        lines=candidate.lines,
        box=slot,
        mode=candidate.mode,
        occupancy=candidate.occupancy,
        raggedness=candidate.raggedness,
        font_profile_id=profile.id,
    )


def _largest_rectangle_in_mask(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return the largest axis-aligned non-zero rectangle in a binary mask."""
    if mask.ndim != 2:
        return None
    binary = mask > 0
    row_has = np.any(binary, axis=1)
    if not np.any(row_has):
        return None
    col_has = np.any(binary, axis=0)
    y0 = int(np.argmax(row_has))
    y1 = int(binary.shape[0] - np.argmax(row_has[::-1]))
    x0 = int(np.argmax(col_has))
    x1 = int(binary.shape[1] - np.argmax(col_has[::-1]))
    cropped = binary[y0:y1, x0:x1]

    height, width = cropped.shape
    histogram = np.zeros(width, dtype=np.int32)
    best: tuple[int, int, int, int] | None = None
    best_key = (0, 0, 0, 0)

    for row in range(height):
        histogram = np.where(cropped[row], histogram + 1, 0)
        row_vals = histogram.tolist()
        stack: list[tuple[int, int]] = []
        prev_height = 0
        for column, current_height in enumerate(row_vals):
            if current_height == prev_height:
                continue
            start = column
            while stack and stack[-1][1] > current_height:
                rect_start, rect_height = stack.pop()
                rect_width = column - rect_start
                rect_y = row - rect_height + 1
                area = rect_width * rect_height
                # For equal areas, prefer a wider rectangle; horizontal target
                # text benefits more from width than from additional height.
                key = (area, rect_width, -rect_y, -rect_start)
                if key > best_key:
                    best_key = key
                    best = (rect_start, rect_y, rect_width, rect_height)
                start = rect_start
            if current_height > 0 and (
                not stack or stack[-1][1] < current_height
            ):
                stack.append((start, current_height))
            prev_height = current_height
        # Sentinel column = width with height = 0 to flush remaining stack.
        while stack:
            rect_start, rect_height = stack.pop()
            rect_width = width - rect_start
            rect_y = row - rect_height + 1
            area = rect_width * rect_height
            key = (area, rect_width, -rect_y, -rect_start)
            if key > best_key:
                best_key = key
                best = (rect_start, rect_y, rect_width, rect_height)

    if best is None:
        return None
    rx, ry, rw, rh = best
    return x0 + rx, y0 + ry, rw, rh


def _rectangle_iou(
    left: tuple[int, int, int, int], right: tuple[int, int, int, int]
) -> float:
    lx, ly, lw, lh = left
    rx, ry, rw, rh = right
    ix1, iy1 = max(lx, rx), max(ly, ry)
    ix2, iy2 = min(lx + lw, rx + rw), min(ly + lh, ry + rh)
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = lw * lh + rw * rh - intersection
    return intersection / max(union, 1)


def _top_rectangles_in_mask(
    mask: np.ndarray,
    *,
    limit: int = 8,
    min_width: int = 8,
    min_height: int = 8,
) -> list[tuple[int, int, int, int]]:
    """Return diverse slots derived from safe-mask distance level sets.

    The former Python maximal-rectangle scan was exact but cost multiple
    seconds on a 1125x1600 page.  OpenCV's distance transform and connected
    components produce equivalent planner seeds in a few milliseconds; exact
    glyph containment remains enforced later against the authoritative mask.
    """
    if mask.ndim != 2 or not np.any(mask):
        return []
    binary = (mask > 0).astype(np.uint8)
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    maximum = float(distance.max())
    thresholds = sorted(
        {
            0.5,
            max(1.0, maximum * 0.04),
            max(1.0, maximum * 0.10),
            max(1.0, maximum * 0.18),
            max(1.0, maximum * 0.28),
        }
    )
    candidates: list[tuple[int, int, int, int]] = []
    for threshold in thresholds:
        interior = (distance >= threshold).astype(np.uint8)
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
            interior, 8
        )
        for label in range(1, count):
            x = int(stats[label, cv2.CC_STAT_LEFT])
            y = int(stats[label, cv2.CC_STAT_TOP])
            width = int(stats[label, cv2.CC_STAT_WIDTH])
            height = int(stats[label, cv2.CC_STAT_HEIGHT])
            if width < min_width or height < min_height:
                continue
            candidates.append((x, y, width, height))
            # Seed opposite sides of a wide/tall area so beam search can put
            # semantic blocks around a central SFX or protected component.
            if width >= min_width * 2:
                half = max(min_width, int(width * 0.48))
                candidates.append((x, y, half, height))
                candidates.append((x + width - half, y, half, height))
            if height >= min_height * 2:
                half = max(min_height, int(height * 0.48))
                candidates.append((x, y, width, half))
                candidates.append((x, y + height - half, width, half))

    candidates.sort(key=lambda rect: (rect[2] * rect[3], rect[2], rect[3]), reverse=True)
    selected: list[tuple[int, int, int, int]] = []
    for candidate in candidates:
        if any(_rectangle_iou(candidate, existing) > 0.90 for existing in selected):
            continue
        selected.append(candidate)
        if len(selected) >= limit:
            break
    return selected


def _region_render_mask(region, image_shape: tuple[int, ...]) -> np.ndarray:
    """Return the exact safe mask when available, with polygon compatibility."""
    encoded = getattr(region, "render_mask", None)
    if encoded is not None:
        try:
            from pipeline.mask_codec import decode_page_mask

            return decode_page_mask(encoded, image_shape)
        except (ValueError, TypeError) as exc:
            logger.warning("Invalid render mask for %s: %s", getattr(region, "id", "?"), exc)
    height, width = image_shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    polygon = getattr(region, "render_polygon", ())
    if len(polygon) >= 3:
        cv2.fillPoly(mask, [np.asarray(polygon, dtype=np.int32)], 255)
    else:
        x1, y1, x2, y2 = region.bubble_bbox or region.bbox
        cv2.rectangle(mask, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)), 255, -1)
    return mask


def _candidate_region_boxes(region, image_shape: tuple[int, ...], limit: int = 8) -> list[tuple[int, int, int, int]]:
    mask = _region_render_mask(region, image_shape)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return []
    x1, y1 = int(xs.min()), int(ys.min())
    x2, y2 = int(xs.max()) + 1, int(ys.max()) + 1
    local = mask[y1:y2, x1:x2]
    rectangles = _top_rectangles_in_mask(local, limit=limit)
    return [(x1 + x, y1 + y, width, height) for x, y, width, height in rectangles]


def _largest_inscribed_rect(
    polygon: tuple[tuple[int, int], ...] | list[tuple[int, int]],
) -> tuple[int, int, int, int] | None:
    points = np.asarray(polygon, dtype=np.int32)
    if len(points) < 3:
        return None
    x, y, width, height = cv2.boundingRect(points)
    if width <= 0 or height <= 0:
        return None
    local = points - np.array((x, y), dtype=np.int32)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [local], 255)
    rectangle = _largest_rectangle_in_mask(mask)
    if rectangle is None:
        return None
    rx, ry, rw, rh = rectangle
    return x + rx, y + ry, rw, rh


def _exact_region_render_box(
    region,
    image_shape: tuple[int, ...],
) -> tuple[int, int, int, int] | None:
    """Return the largest rectangle from the authoritative tight RLE mask."""

    encoded = getattr(region, "render_mask", None)
    if encoded is None:
        return None
    try:
        from pipeline.mask_codec import MaskRLE, decode_crop

        mask = MaskRLE.from_dict(encoded)
        page_height, page_width = int(image_shape[0]), int(image_shape[1])
        x1, y1 = mask.origin
        mask_height, mask_width = mask.size
        if (
            page_height <= 0
            or page_width <= 0
            or x1 + mask_width > page_width
            or y1 + mask_height > page_height
        ):
            raise ValueError("render mask crop lies outside the page")
        rectangle = _largest_rectangle_in_mask(decode_crop(mask))
    except (TypeError, ValueError) as exc:
        logger.warning(
            "Invalid render mask for %s: %s",
            getattr(region, "id", "?"),
            exc,
        )
        return None
    if rectangle is None:
        return None
    x, y, width, height = rectangle
    return x1 + x, y1 + y, width, height


def _region_render_box(region) -> tuple[int, int, int, int]:
    if len(getattr(region, "render_polygon", ())) >= 3:
        rectangle = _largest_inscribed_rect(region.render_polygon)
        if rectangle is not None:
            return rectangle
    x1, y1, x2, y2 = region.bubble_bbox or region.bbox
    return x1, y1, x2 - x1, y2 - y1


def _fallback_diagnostics(
    fallback_by_glyph: dict[str, FontProfile],
) -> dict[str, object]:
    """Return stable JSON diagnostics for a glyph-level fallback plan."""
    grouped: dict[str, dict[str, object]] = {}
    chain: list[dict[str, object]] = []
    glyph_map: dict[str, str] = {}
    for glyph, profile in fallback_by_glyph.items():
        glyph_map[glyph] = profile.id
        item = grouped.get(profile.id)
        if item is None:
            item = {
                "font_id": profile.id,
                "font_file": profile.path.name,
                "glyphs": [],
            }
            grouped[profile.id] = item
            chain.append(item)
        glyphs = item["glyphs"]
        if isinstance(glyphs, list):
            glyphs.append(glyph)
    return {
        "fallback_fonts": chain,
        "fallback_glyph_map": glyph_map,
    }


def _fallback_plan(
    text: str,
    profile: FontProfile,
    *,
    role: str,
) -> tuple[dict[str, FontProfile], tuple[str, ...]]:
    """Resolve the exact secondary fonts used by the rasterizer."""
    return resolve_fallback_fonts(text, profile, role=role)


@lru_cache(maxsize=512)
def _load_fallback_font(
    path: str,
    size: int,
    sha256: str,
) -> ImageFont.FreeTypeFont:
    del sha256  # Part of the cache key so replacing a user font invalidates it.
    return ImageFont.truetype(path, size)


def _font_runs(
    text: str,
    primary_font: ImageFont.FreeTypeFont,
    fallback_by_glyph: dict[str, FontProfile],
    fallback_fonts: dict[str, ImageFont.FreeTypeFont] | None = None,
) -> list[tuple[ImageFont.FreeTypeFont, str]]:
    """Split a line only where the selected font changes.

    Keeping supported Vietnamese characters in contiguous primary-font runs
    preserves shaping and kerning.  Only the missing symbol itself is handed
    to a fallback font.
    """
    loaded_fallbacks = (
        fallback_fonts
        if fallback_fonts is not None
        else {
            profile.id: _load_fallback_font(
                str(profile.path),
                primary_font.size,
                profile.sha256,
            )
            for profile in dict.fromkeys(fallback_by_glyph.values())
        }
    )
    runs: list[tuple[ImageFont.FreeTypeFont, str]] = []
    for char in text:
        profile = fallback_by_glyph.get(char)
        if profile is None:
            selected = primary_font
        else:
            selected = loaded_fallbacks[profile.id]

        # A variation selector belongs to the preceding base glyph even when
        # the registry reports no standalone glyph for the selector.
        if char == "\ufe0f" and runs:
            prior_font, prior_text = runs[-1]
            runs[-1] = (prior_font, prior_text + char)
        elif runs and runs[-1][0] is selected:
            prior_font, prior_text = runs[-1]
            runs[-1] = (prior_font, prior_text + char)
        else:
            runs.append((selected, char))
    return runs


def _mixed_line_bbox(
    draw: ImageDraw.ImageDraw,
    text: str,
    primary_font: ImageFont.FreeTypeFont,
    fallback_by_glyph: dict[str, FontProfile],
    *,
    fallback_fonts: dict[str, ImageFont.FreeTypeFont] | None = None,
    baseline: float = 0,
    stroke_width: int = 0,
) -> tuple[tuple[float, float, float, float], float]:
    """Measure the same mixed-font line later handed to ``draw.text``."""
    loaded_fallbacks = (
        fallback_fonts
        if fallback_fonts is not None
        else {
            profile.id: _load_fallback_font(
                str(profile.path),
                primary_font.size,
                profile.sha256,
            )
            for profile in dict.fromkeys(fallback_by_glyph.values())
        }
    )
    cursor = 0.0
    left = float("inf")
    top = float("inf")
    right = float("-inf")
    bottom = float("-inf")
    for run_font, run_text in _font_runs(
        text,
        primary_font,
        fallback_by_glyph,
        loaded_fallbacks,
    ):
        run_box = draw.textbbox(
            (cursor, baseline),
            run_text,
            font=run_font,
            anchor="ls",
            stroke_width=stroke_width,
        )
        left = min(left, float(run_box[0]))
        top = min(top, float(run_box[1]))
        right = max(right, float(run_box[2]))
        bottom = max(bottom, float(run_box[3]))
        cursor += float(draw.textlength(run_text, font=run_font))
    if left == float("inf"):
        return (0.0, baseline, 0.0, baseline), 0.0
    return (left, top, right, bottom), cursor


def _mixed_multiline_bbox(
    draw: ImageDraw.ImageDraw,
    lines: tuple[str, ...] | list[str],
    primary_font: ImageFont.FreeTypeFont,
    fallback_by_glyph: dict[str, FontProfile],
    *,
    line_gap_em: float,
    stroke_width: int = 0,
) -> tuple[float, float, float, float]:
    """Measure a multiline fallback block using its real fonts and baselines."""
    fallback_fonts = {
        profile.id: _load_fallback_font(
            str(profile.path),
            primary_font.size,
            profile.sha256,
        )
        for profile in dict.fromkeys(fallback_by_glyph.values())
    }
    all_fonts = (primary_font, *fallback_fonts.values())
    max_ascent = max(font.getmetrics()[0] for font in all_fonts)
    max_descent = max(font.getmetrics()[1] for font in all_fonts)
    line_step = max_ascent + max_descent + _line_spacing(
        primary_font,
        line_gap_em,
    )
    left = float("inf")
    top = float("inf")
    right = float("-inf")
    bottom = float("-inf")
    for line_index, line in enumerate(lines):
        line_box, _advance = _mixed_line_bbox(
            draw,
            line,
            primary_font,
            fallback_by_glyph,
            fallback_fonts=fallback_fonts,
            baseline=line_index * line_step,
            stroke_width=stroke_width,
        )
        if not line:
            continue
        left = min(left, line_box[0])
        top = min(top, line_box[1])
        right = max(right, line_box[2])
        bottom = max(bottom, line_box[3])
    if left == float("inf"):
        return (0.0, 0.0, 0.0, 0.0)
    return left, top, right, bottom


def _draw_multiline_with_fallbacks(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    primary_font: ImageFont.FreeTypeFont,
    lines: tuple[str, ...] | list[str],
    fill,
    fallback_by_glyph: dict[str, FontProfile],
    *,
    line_gap_em: float,
    stroke_width: int,
    stroke_fill=None,
) -> None:
    """Draw a centered multiline block with a shared baseline per line."""
    x, y, width, height = box
    fallback_fonts = {
        profile.id: _load_fallback_font(
            str(profile.path),
            primary_font.size,
            profile.sha256,
        )
        for profile in dict.fromkeys(fallback_by_glyph.values())
    }
    all_fonts = (primary_font, *fallback_fonts.values())
    max_ascent = max(font.getmetrics()[0] for font in all_fonts)
    max_descent = max(font.getmetrics()[1] for font in all_fonts)
    line_step = max_ascent + max_descent + _line_spacing(
        primary_font,
        line_gap_em,
    )

    measured_lines: list[
        tuple[list[tuple[ImageFont.FreeTypeFont, str, float]], float, int]
    ] = []
    block_top = float("inf")
    block_bottom = float("-inf")
    for line_index, line in enumerate(lines):
        baseline = line_index * line_step
        cursor = 0.0
        positioned_runs: list[tuple[ImageFont.FreeTypeFont, str, float]] = []
        for run_font, run_text in _font_runs(
            line,
            primary_font,
            fallback_by_glyph,
            fallback_fonts,
        ):
            positioned_runs.append((run_font, run_text, cursor))
            run_box = draw.textbbox(
                (cursor, baseline),
                run_text,
                font=run_font,
                anchor="ls",
                stroke_width=stroke_width,
            )
            block_top = min(block_top, float(run_box[1]))
            block_bottom = max(block_bottom, float(run_box[3]))
            cursor += float(draw.textlength(run_text, font=run_font))
        measured_lines.append((positioned_runs, cursor, baseline))

    if block_top == float("inf"):
        return

    # Each line is independently centered, matching Pillow's multiline
    # ``align="center"`` behavior.  Vertical centering uses the union of the
    # real mixed-font glyph bounds, which is also the alpha later validated.
    block_height = block_bottom - block_top
    shift_y = y + (height - block_height) / 2 - block_top
    for positioned_runs, line_width, baseline in measured_lines:
        shift_x = x + (width - line_width) / 2
        for run_font, run_text, cursor in positioned_runs:
            draw.text(
                (shift_x + cursor, shift_y + baseline),
                run_text,
                fill=fill,
                font=run_font,
                anchor="ls",
                stroke_width=stroke_width,
                stroke_fill=fill if stroke_fill is None else stroke_fill,
            )


def _draw_multiline_centered(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    font: ImageFont.FreeTypeFont,
    lines: tuple[str, ...] | list[str],
    fill,
    *,
    line_gap_em: float = 0.08,
    stroke_width: int = 0,
    stroke_fill=None,
    fallback_by_glyph: dict[str, FontProfile] | None = None,
) -> None:
    """Measure and draw the exact same multiline block, centered in *box*."""
    if fallback_by_glyph:
        _draw_multiline_with_fallbacks(
            draw,
            box,
            font,
            lines,
            fill,
            fallback_by_glyph,
            line_gap_em=line_gap_em,
            stroke_width=stroke_width,
            stroke_fill=stroke_fill,
        )
        return

    x, y, width, height = box
    rendered_text = "\n".join(lines)
    spacing = _line_spacing(font, line_gap_em)
    bbox = draw.multiline_textbbox(
        (0, 0),
        rendered_text,
        font=font,
        spacing=spacing,
        align="center",
        stroke_width=stroke_width,
    )
    block_w = bbox[2] - bbox[0]
    block_h = bbox[3] - bbox[1]
    origin = (
        int(round(x + (width - block_w) / 2 - bbox[0])),
        int(round(y + (height - block_h) / 2 - bbox[1])),
    )
    draw.multiline_text(
        origin,
        rendered_text,
        fill=fill,
        font=font,
        spacing=spacing,
        align="center",
        stroke_width=stroke_width,
        stroke_fill=fill if stroke_fill is None else stroke_fill,
    )


def _composite_region_text(
    base: Image.Image,
    layer: Image.Image,
    region,
    page_ink: np.ndarray | None = None,
) -> np.ndarray:
    """Composite a text layer, constrained to the region's safe render area.

    Returns the clipped glyph coverage so the caller can accumulate a
    page-level ink map.  When *page_ink* is supplied the glyphs are also
    recorded in it, which is what lets a later region detect that another
    region already occupies those pixels.
    """
    width, height = base.size
    clip_array = _region_render_mask(region, (height, width))
    clip = Image.fromarray(clip_array, mode="L")
    alpha = ImageChops.multiply(layer.getchannel("A"), clip)
    layer.putalpha(alpha)
    base.alpha_composite(layer)
    coverage = np.asarray(alpha, dtype=np.uint8)
    if page_ink is not None:
        np.maximum(page_ink, coverage, out=page_ink)
    return coverage


def _apply_case_mode(text: str, mode: str) -> str:
    if mode == "uppercase":
        return text.upper()
    if mode == "lowercase":
        return text.lower()
    return text


def _mark_review(region, reason: str) -> None:
    """Fail a region closed without requiring a concrete Region subclass."""
    if hasattr(region, "add_review_reason"):
        region.add_review_reason(reason)
        return
    reasons = list(getattr(region, "review_reasons", ()) or ())
    if reason not in reasons:
        reasons.append(reason)
    region.review_reasons = reasons
    region.processing_state = "review"


def _clear_render_review(region) -> None:
    reasons = [
        reason
        for reason in (getattr(region, "review_reasons", ()) or ())
        if reason not in {"font_unavailable", "layout_unfit"}
    ]
    region.review_reasons = reasons
    if not reasons:
        region.processing_state = "ready"


def _source_anchor(region) -> tuple[float, float]:
    boxes = tuple(getattr(region, "text_boxes", ()) or ())
    if boxes:
        weights = [max(1, (x2 - x1) * (y2 - y1)) for x1, y1, x2, y2 in boxes]
        total = sum(weights)
        return (
            sum(((x1 + x2) / 2) * weight for (x1, _y1, x2, _y2), weight in zip(boxes, weights)) / total,
            sum(((y1 + y2) / 2) * weight for (_x1, y1, _x2, y2), weight in zip(boxes, weights)) / total,
        )
    x1, y1, x2, y2 = getattr(region, "bubble_bbox", None) or region.bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def _obstacle_mask(region, image_shape: tuple[int, ...]) -> np.ndarray:
    """Decode a persisted obstacle mask when the detector/group solver has one."""
    height, width = image_shape[:2]
    result = np.zeros((height, width), dtype=np.uint8)
    render = getattr(region, "render", {}) or {}
    encoded = render.get("obstacle_mask")
    if encoded:
        try:
            from pipeline.mask_codec import decode_page_mask

            result = decode_page_mask(encoded, image_shape)
        except (TypeError, ValueError) as exc:
            logger.warning("Invalid obstacle mask for %s: %s", getattr(region, "id", "?"), exc)
    for box in render.get("obstacle_boxes", ()) or ():
        try:
            x1, y1, x2, y2 = (int(value) for value in box)
        except (TypeError, ValueError):
            continue
        cv2.rectangle(result, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)), 255, -1)
    return result


def _rasterize_fit(
    canvas_size: tuple[int, int],
    fit: LayoutFit,
    profile: FontProfile,
    *,
    fill: str = "black",
    role: str = "dialogue",
    fallback_by_glyph: dict[str, FontProfile] | None = None,
    extra_stroke_em: float = 0.0,
    stroke_fill: str | None = None,
    shear_x: float = 0.0,
    rotation_deg: float = 0.0,
) -> tuple[Image.Image, np.ndarray, int]:
    layer = Image.new("RGBA", canvas_size, (0, 0, 0, 0))
    base_stroke = max(0, int(round(fit.font.size * (profile.stroke_em + max(0.0, extra_stroke_em)))))
    if stroke_fill is not None and stroke_fill != fill:
        stroke_width = max(base_stroke, max(2, int(round(fit.font.size * 0.09))))
    else:
        stroke_width = base_stroke
    if fallback_by_glyph is None:
        fallback_by_glyph, _unresolved = _fallback_plan(
            "\n".join(fit.lines),
            profile,
            role=role,
        )
    has_shear = abs(shear_x) > 1e-3
    has_rotation = abs(rotation_deg) >= 3.0
    if not has_shear and not has_rotation:
        draw = ImageDraw.Draw(layer)
        _draw_multiline_centered(
            draw,
            fit.box,
            fit.font,
            fit.lines,
            fill,
            line_gap_em=profile.line_gap_em,
            stroke_width=stroke_width,
            stroke_fill=stroke_fill,
            fallback_by_glyph=fallback_by_glyph,
        )
    else:
        bx, by, bw, bh = fit.box
        pad = max(16, int(round(max(bw, bh) * 0.30)) + stroke_width * 2)
        local_w = max(1, bw + pad * 2)
        local_h = max(1, bh + pad * 2)
        local = Image.new("RGBA", (local_w, local_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(local)
        _draw_multiline_centered(
            draw,
            (pad, pad, bw, bh),
            fit.font,
            fit.lines,
            fill,
            line_gap_em=profile.line_gap_em,
            stroke_width=stroke_width,
            stroke_fill=stroke_fill,
            fallback_by_glyph=fallback_by_glyph,
        )
        if has_shear:
            cy = local_h / 2.0
            local = local.transform(
                (local_w, local_h),
                Image.Transform.AFFINE,
                (1.0, shear_x, -shear_x * cy, 0.0, 1.0, 0.0),
                resample=Image.Resampling.BICUBIC,
            )
        if has_rotation:
            local = local.rotate(
                -rotation_deg,
                resample=Image.Resampling.BICUBIC,
                expand=True,
            )
        paste_x = int(round(bx + bw / 2.0 - local.width / 2.0))
        paste_y = int(round(by + bh / 2.0 - local.height / 2.0))
        layer.alpha_composite(local, dest=(paste_x, paste_y))
    alpha = np.asarray(layer.getchannel("A"), dtype=np.uint8)
    return layer, alpha, stroke_width


@dataclass(frozen=True, slots=True)
class _TextPaint:
    """Contrast diagnostics for one rendered text block."""

    fill: str
    color: str
    background_luminance: float
    contrast_ratio: float
    stroke_fill: str | None = None
    needs_halo: bool = False


def _contrast_text_paint(
    image_bgr: np.ndarray,
    alpha: np.ndarray,
    region,
    *,
    font_size: int,
) -> _TextPaint:
    """Choose black or white from the cleaned pixels local to the glyphs.

    Manga dialogue is usually black on white, while narration and ambient
    captions are commonly placed on solid black banners.  Region type is not
    a reliable color signal, so sample the actual inpainted background.  A
    small dilation makes the estimate robust to antialiasing and a few
    surviving source-glyph pixels.
    """
    support = np.asarray(alpha, dtype=np.uint8) > 0
    if support.shape != image_bgr.shape[:2] or not np.any(support):
        return _TextPaint("black", "#000000", 1.0, 21.0)

    radius = max(1, min(9, int(round(max(1, font_size) * 0.08))))
    kernel_size = radius * 2 + 1
    local = cv2.dilate(
        support.astype(np.uint8),
        np.ones((kernel_size, kernel_size), dtype=np.uint8),
        iterations=1,
    ) > 0
    if region is not None:
        safe = _region_render_mask(region, image_bgr.shape) > 0
        constrained = local & safe
        if np.any(constrained):
            local = constrained

    pixels = image_bgr[local]
    if not len(pixels):
        return _TextPaint("black", "#000000", 1.0, 21.0)

    # OpenCV images are BGR. Convert sRGB channels to linear light before
    # applying the WCAG relative-luminance contrast calculation.
    rgb = pixels[:, ::-1].astype(np.float32) / 255.0
    linear = np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055) ** 2.4,
    )
    luminance = (
        0.2126 * linear[:, 0]
        + 0.7152 * linear[:, 1]
        + 0.0722 * linear[:, 2]
    )
    background = float(np.median(luminance))
    black_contrast = (luminance + 0.05) / 0.05
    white_contrast = 1.05 / (luminance + 0.05)
    black_typical = float(np.median(black_contrast))
    white_typical = float(np.median(white_contrast))
    # Report a conservative lower-quintile score. The median selects the
    # foreground, so residual source pixels can occupy a meaningful minority
    # of the sample without making a dark banner choose black again.
    black_score = float(np.percentile(black_contrast, 20))
    white_score = float(np.percentile(white_contrast, 20))
    luminance_spread = float(np.percentile(luminance, 90) - np.percentile(luminance, 10))
    if white_typical > black_typical:
        fill, color, score = "white", "#ffffff", white_score
    else:
        fill, color, score = "black", "#000000", black_score
    needs_halo = (
        region is not None
        and getattr(region, "type", "") == "ambient"
        and (score < 4.5 or luminance_spread > 0.28)
    )
    stroke_fill = ("black" if fill == "white" else "white") if needs_halo else None
    return _TextPaint(fill, color, background, score, stroke_fill=stroke_fill, needs_halo=needs_halo)


def _rasterize_contrast_fit(
    image_bgr: np.ndarray,
    region,
    fit: LayoutFit,
    profile: FontProfile,
    *,
    role: str = "dialogue",
    fallback_by_glyph: dict[str, FontProfile] | None = None,
    extra_stroke_em: float = 0.0,
    shear_x: float = 0.0,
    rotation_deg: float = 0.0,
) -> tuple[Image.Image, int, _TextPaint]:
    """Rasterize a fit with a foreground visible on its local background."""
    layer, alpha, stroke_width = _rasterize_fit(
        (image_bgr.shape[1], image_bgr.shape[0]),
        fit,
        profile,
        role=role,
        fallback_by_glyph=fallback_by_glyph,
        extra_stroke_em=extra_stroke_em,
        shear_x=shear_x,
        rotation_deg=rotation_deg,
    )
    paint = _contrast_text_paint(
        image_bgr,
        alpha,
        region,
        font_size=fit.font.size,
    )
    if paint.fill != "black" or paint.needs_halo:
        layer, _alpha, stroke_width = _rasterize_fit(
            (image_bgr.shape[1], image_bgr.shape[0]),
            fit,
            profile,
            fill=paint.fill,
            role=role,
            fallback_by_glyph=fallback_by_glyph,
            extra_stroke_em=extra_stroke_em,
            stroke_fill=paint.stroke_fill,
            shear_x=shear_x,
            rotation_deg=rotation_deg,
        )
    return layer, stroke_width, paint


def _validate_fit(
    fit: LayoutFit,
    profile: FontProfile,
    region,
    canvas_size: tuple[int, int],
    image_shape: tuple[int, ...],
    extra_obstacle: np.ndarray | None = None,
    *,
    role: str = "dialogue",
    fallback_by_glyph: dict[str, FontProfile] | None = None,
    extra_stroke_em: float = 0.0,
    shear_x: float = 0.0,
    rotation_deg: float = 0.0,
) -> tuple[Image.Image, int, int, int]:
    """Validate the exact raster glyphs against clearance and obstacles."""
    layer, alpha, stroke_width = _rasterize_fit(
        canvas_size,
        fit,
        profile,
        role=role,
        fallback_by_glyph=fallback_by_glyph,
        extra_stroke_em=extra_stroke_em,
        shear_x=shear_x,
        rotation_deg=rotation_deg,
    )
    glyph = alpha > 0
    safe = _region_render_mask(region, image_shape) > 0
    clearance = max(1, int(np.ceil(fit.font.size * 0.15)))
    kernel_size = clearance * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    clearance_safe = cv2.erode(safe.astype(np.uint8), kernel, iterations=1) > 0
    outside = int(np.count_nonzero(glyph & ~clearance_safe))
    obstacle = _obstacle_mask(region, image_shape) > 0
    if extra_obstacle is not None:
        obstacle |= extra_obstacle > 0
    collisions = int(np.count_nonzero(glyph & obstacle))
    return layer, outside, collisions, stroke_width


def _blocked_only_by_page_ink(
    fit: LayoutFit,
    profile: FontProfile,
    region,
    canvas_size: tuple[int, int],
    image_shape: tuple[int, ...],
    page_ink: np.ndarray | None,
    collisions: int,
    *,
    role: str = "dialogue",
    fallback_by_glyph: dict[str, FontProfile] | None = None,
) -> bool:
    """True when *fit* validates once already-drawn glyphs stop counting.

    A layout rejected only by another region's committed ink is a duplicate
    detection, not an overlong translation, so the caller must not ask the
    provider to shorten it.  Re-validating costs a second raster, so skip that
    work whenever the page carries no ink or the fit failed for other reasons.
    """
    if not collisions or page_ink is None or not np.any(page_ink):
        return False
    _layer, outside, remaining, _stroke = _validate_fit(
        fit,
        profile,
        region,
        canvas_size,
        image_shape,
        None,
        role=role,
        fallback_by_glyph=fallback_by_glyph,
    )
    return not outside and not remaining


def _plan_region_v2(
    region,
    text: str,
    profile: FontProfile,
    image_shape: tuple[int, ...],
    canvas_size: tuple[int, int],
    settings: dict,
    *,
    role: str = "dialogue",
    fallback_by_glyph: dict[str, FontProfile] | None = None,
    page_ink: np.ndarray | None = None,
    extra_stroke_em: float = 0.0,
    shear_x: float = 0.0,
    rotation_deg: float = 0.0,
) -> tuple[LayoutFit, Image.Image, int] | None:
    """Generate at most eight slots and return the best hard-valid layout."""
    boxes = _candidate_region_boxes(region, image_shape, limit=8)
    if not boxes:
        return None
    render_meta = getattr(region, "render", {}) or {}
    mode_override = str(render_meta.get("mode") or "")
    page_height = image_shape[0]
    anchor_x, anchor_y = _source_anchor(region)
    valid: list[tuple[LayoutFit, Image.Image, int, float]] = []
    for box in boxes:
        fit = _fit_font_size_v2(
            text,
            box,
            profile,
            page_height=page_height,
            mode_override=mode_override,
            settings=settings,
            fallback_by_glyph=fallback_by_glyph,
        )
        if fit is None:
            continue
        layer, outside, collisions, stroke_width = _validate_fit(
            fit,
            profile,
            region,
            canvas_size,
            image_shape,
            page_ink,
            role=role,
            fallback_by_glyph=fallback_by_glyph,
            extra_stroke_em=extra_stroke_em,
            shear_x=shear_x,
            rotation_deg=rotation_deg,
        )
        if outside or collisions:
            continue
        x, y, width, height = fit.box
        displacement = ((x + width / 2 - anchor_x) ** 2 + (y + height / 2 - anchor_y) ** 2) ** 0.5
        valid.append((fit, layer, stroke_width, displacement))
    if not valid:
        return None

    largest = max(item[0].font.size for item in valid)
    balanced = [item for item in valid if item[0].font.size >= max(1, int(largest * 0.90))]
    target = float(settings.get("target_height_occupancy", 0.65))
    return min(
        balanced,
        key=lambda item: (
            abs(item[0].occupancy - target),
            item[0].raggedness,
            item[3],
            -item[0].font.size,
            item[0].box,
        ),
    )[:3]


@dataclass(slots=True)
class _BlockRequest:
    region: object
    block_id: str
    text: str
    source_span_ids: tuple[str, ...]
    profile: FontProfile
    fallback_by_glyph: dict[str, FontProfile]
    unresolved_glyphs: tuple[str, ...]
    anchor: tuple[float, float]
    role: str = "dialogue"
    locked: bool = False
    locked_box: tuple[int, int, int, int] | None = None


@dataclass(slots=True)
class _BlockCandidate:
    request: _BlockRequest
    fit: LayoutFit
    glyph_mask: np.ndarray
    stroke_width: int
    displacement: float


def _rasterize_fit_local(
    fit: LayoutFit,
    profile: FontProfile,
    *,
    role: str = "dialogue",
    fallback_by_glyph: dict[str, FontProfile] | None = None,
) -> tuple[np.ndarray, int]:
    _x, _y, width, height = fit.box
    layer = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(layer)
    stroke_width = max(0, int(round(fit.font.size * profile.stroke_em)))
    if fallback_by_glyph is None:
        fallback_by_glyph, _unresolved = _fallback_plan(
            "\n".join(fit.lines),
            profile,
            role=role,
        )
    _draw_multiline_centered(
        draw,
        (0, 0, width, height),
        fit.font,
        fit.lines,
        255,
        line_gap_em=profile.line_gap_em,
        stroke_width=stroke_width,
        fallback_by_glyph=fallback_by_glyph,
    )
    return np.asarray(layer, dtype=np.uint8) > 0, stroke_width


def _region_processable(region, target_lang: str) -> bool:
    return render_processing_enabled_for_target(region, target_lang)


def _render_font_source(render_meta: dict) -> str:
    source = str(render_meta.get("font_source") or "")
    if source in {"settings", "override"}:
        return source
    # Legacy metadata did not distinguish a user override from the resolved
    # font diagnostic. Preserve an existing ID as an override; newly rendered
    # regions are stamped explicitly below so future Settings changes work.
    return "override" if render_meta.get("font_id") else "settings"


def _resolve_region_profile(region, settings: dict) -> tuple[FontProfile | None, str]:
    render_meta = getattr(region, "render", {}) or {}
    role = "narration" if getattr(region, "type", "dialogue") == "ambient" else "dialogue"
    font_source = _render_font_source(render_meta)
    configured_id = str(
        (
            render_meta.get("font_id")
            if font_source == "override"
            else settings.get(f"{role}_font_id")
        )
        or ""
    )
    profile = resolve_font_profile(configured_id, role=role)
    if profile is None or (configured_id and profile.id != configured_id):
        return None, configured_id
    return profile, configured_id


def _span_anchor(region, source_span_ids: tuple[str, ...]) -> tuple[float, float]:
    wanted = set(source_span_ids)
    spans = [
        span
        for span in (getattr(region, "spans", ()) or ())
        if not wanted or getattr(span, "id", "") in wanted
    ]
    if not spans:
        return _source_anchor(region)
    boxes = [span.bbox for span in spans]
    weights = [max(1, (x2 - x1) * (y2 - y1)) for x1, y1, x2, y2 in boxes]
    total = sum(weights)
    return (
        sum(((x1 + x2) / 2) * weight for (x1, _y1, x2, _y2), weight in zip(boxes, weights)) / total,
        sum(((y1 + y2) / 2) * weight for (_x1, y1, _x2, y2), weight in zip(boxes, weights)) / total,
    )


def _translation_segment_values(region, target_lang: str) -> list[tuple[str, tuple[str, ...], str]]:
    values = []
    for index, segment in enumerate(
        (getattr(region, "translation_segments", {}) or {}).get(target_lang, ()) or ()
    ):
        if isinstance(segment, dict):
            text = str(segment.get("text") or "").strip()
            source_ids = tuple(str(value) for value in segment.get("source_span_ids", ()))
            segment_id = str(segment.get("id") or f"segment:{index}")
        else:
            text = str(getattr(segment, "text", "") or "").strip()
            source_ids = tuple(str(value) for value in getattr(segment, "source_span_ids", ()))
            segment_id = str(getattr(segment, "id", "") or f"segment:{index}")
        if text:
            values.append((text, source_ids, segment_id))
    return values


def _block_requests_for_region(
    region,
    target_lang: str,
    profile: FontProfile,
    case_mode: str,
) -> list[_BlockRequest]:
    render_meta = getattr(region, "render", {}) or {}
    role = (
        "narration"
        if getattr(region, "type", "dialogue") == "ambient"
        else "dialogue"
    )
    locked_blocks = [
        block
        for block in (render_meta.get("blocks", ()) or ())
        if isinstance(block, dict) and bool(block.get("locked"))
    ]
    requests: list[_BlockRequest] = []
    if locked_blocks:
        for index, block in enumerate(locked_blocks):
            explicit_lines = block.get("lines")
            raw_text = (
                "\n".join(str(line) for line in explicit_lines)
                if isinstance(explicit_lines, list) and explicit_lines
                else str(block.get("text") or "")
            )
            text = _apply_case_mode(raw_text.strip(), case_mode)
            box_value = block.get("box")
            if not text or not isinstance(box_value, (list, tuple)) or len(box_value) != 4:
                continue
            box = tuple(int(value) for value in box_value)
            source_ids = tuple(str(value) for value in block.get("source_span_ids", ()))
            fallback_by_glyph, unresolved_glyphs = _fallback_plan(
                text,
                profile,
                role=role,
            )
            requests.append(
                _BlockRequest(
                    region=region,
                    block_id=str(block.get("id") or f"{region.id}:block:{index}"),
                    text=text,
                    source_span_ids=source_ids,
                    profile=profile,
                    fallback_by_glyph=fallback_by_glyph,
                    unresolved_glyphs=unresolved_glyphs,
                    anchor=(box[0] + box[2] / 2, box[1] + box[3] / 2),
                    role=role,
                    locked=True,
                    locked_box=box,
                )
            )
        if requests:
            return requests

    segments = _translation_segment_values(region, target_lang)
    if len(segments) > 1:
        for index, (text, source_ids, segment_id) in enumerate(segments):
            rendered_text = _apply_case_mode(text, case_mode)
            fallback_by_glyph, unresolved_glyphs = _fallback_plan(
                rendered_text,
                profile,
                role=role,
            )
            requests.append(
                _BlockRequest(
                    region=region,
                    block_id=f"{region.id}:block:{index}:{segment_id}",
                    text=rendered_text,
                    source_span_ids=source_ids,
                    profile=profile,
                    fallback_by_glyph=fallback_by_glyph,
                    unresolved_glyphs=unresolved_glyphs,
                    anchor=_span_anchor(region, source_ids),
                    role=role,
                )
            )
        return requests

    text = str((getattr(region, "translations", {}) or {}).get(target_lang, "")).strip()
    if text:
        rendered_text = _apply_case_mode(text, case_mode)
        fallback_by_glyph, unresolved_glyphs = _fallback_plan(
            rendered_text,
            profile,
            role=role,
        )
        requests.append(
            _BlockRequest(
                region=region,
                block_id=f"{region.id}:block:0",
                text=rendered_text,
                source_span_ids=tuple(
                    span.id
                    for span in (getattr(region, "spans", ()) or ())
                    if (span.text or "").strip()
                ),
                profile=profile,
                fallback_by_glyph=fallback_by_glyph,
                unresolved_glyphs=unresolved_glyphs,
                anchor=_source_anchor(region),
                role=role,
            )
        )
    return requests


def _static_obstacle_mask(
    image_bgr: np.ndarray,
    renderable_regions: list,
    all_regions: list,
) -> np.ndarray:
    """Build SFX, protected-ink and persisted obstacle geometry."""
    height, width = image_bgr.shape[:2]
    obstacle = np.zeros((height, width), dtype=np.uint8)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    for region in all_regions:
        if getattr(region, "type", "") != "sfx":
            continue
        x1, y1, x2, y2 = getattr(region, "bbox", (0, 0, 0, 0))
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        # The detector's SFX Region is authoritative.  Protecting only its
        # currently dark glyph pixels would still allow translated text to
        # crowd the effect or cross its antialias/outline envelope.
        obstacle[y1:y2, x1:x2] = 255

    for region in renderable_regions:
        safe = _region_render_mask(region, image_bgr.shape)
        # Ink surviving well inside the clean bubble is content, not outline.
        interior = cv2.erode(
            (safe > 0).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1
        )
        dark = ((gray < 105) & (interior > 0)).astype(np.uint8)
        count, labels, stats, _centroids = cv2.connectedComponentsWithStats(dark, 8)
        safe_area = max(1, int(np.count_nonzero(safe)))
        for label in range(1, count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if 4 <= area <= max(4, int(safe_area * 0.20)):
                obstacle[labels == label] = 255
        obstacle = np.maximum(obstacle, _obstacle_mask(region, image_bgr.shape))
    return obstacle


def _candidate_boxes_with_obstacles(
    region,
    image_shape: tuple[int, ...],
    obstacle: np.ndarray,
    limit: int = 8,
) -> list[tuple[int, int, int, int]]:
    available = (_region_render_mask(region, image_shape) > 0).astype(np.uint8) * 255
    expanded_obstacle = cv2.dilate(
        (obstacle > 0).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1
    )
    available[expanded_obstacle > 0] = 0
    ys, xs = np.nonzero(available)
    if len(xs) == 0:
        return []
    x1, y1 = int(xs.min()), int(ys.min())
    x2, y2 = int(xs.max()) + 1, int(ys.max()) + 1
    local = available[y1:y2, x1:x2]
    slots = _top_rectangles_in_mask(local, limit=limit)
    # ``_top_rectangles_in_mask`` returns each component's bounding box, so a
    # divider wall inside the bubble stays inside every slot even though its
    # pixels were just cleared.  Greedy maximal rectangles are the only slots
    # guaranteed to hold no obstacle ink at all, which is what hard validation
    # demands.  Three passes keep the Python scan bounded to the region crop.
    work = local.copy()
    for _ in range(3):
        rectangle = _largest_rectangle_in_mask(work)
        if rectangle is None:
            break
        rx, ry, rwidth, rheight = rectangle
        if rwidth < 8 or rheight < 8:
            break
        slots.append(rectangle)
        work[ry : ry + rheight, rx : rx + rwidth] = 0
    return [(x1 + x, y1 + y, width, height) for x, y, width, height in slots]


def _block_candidates(
    request: _BlockRequest,
    image_shape: tuple[int, ...],
    canvas_size: tuple[int, int],
    obstacle: np.ndarray,
    safe_distance: np.ndarray,
    settings: dict,
) -> list[_BlockCandidate]:
    region = request.region
    render_meta = getattr(region, "render", {}) or {}
    mode_override = str(render_meta.get("mode") or "")
    boxes = (
        [request.locked_box]
        if request.locked and request.locked_box is not None
        else _candidate_boxes_with_obstacles(region, image_shape, obstacle, limit=8)
    )
    candidates: list[_BlockCandidate] = []
    for box in boxes:
        fit = _fit_font_size_v2(
            request.text,
            box,
            request.profile,
            page_height=image_shape[0],
            mode_override=mode_override,
            settings=settings,
            fallback_by_glyph=request.fallback_by_glyph,
        )
        if fit is None:
            continue
        glyph, stroke_width = _rasterize_fit_local(
            fit,
            request.profile,
            role=request.role,
            fallback_by_glyph=request.fallback_by_glyph,
        )
        x, y, width, height = fit.box
        clearance = max(1, int(np.ceil(fit.font.size * 0.15)))
        distance_crop = safe_distance[y : y + height, x : x + width]
        obstacle_crop = obstacle[y : y + height, x : x + width] > 0
        if distance_crop.shape != glyph.shape or obstacle_crop.shape != glyph.shape:
            continue
        outside = int(np.count_nonzero(glyph & (distance_crop < clearance)))
        collisions = int(np.count_nonzero(glyph & obstacle_crop))
        if outside or collisions:
            continue
        displacement = (
            (x + width / 2 - request.anchor[0]) ** 2
            + (y + height / 2 - request.anchor[1]) ** 2
        ) ** 0.5
        candidates.append(
            _BlockCandidate(
                request=request,
                fit=fit,
                glyph_mask=glyph,
                stroke_width=stroke_width,
                displacement=displacement,
            )
        )
    candidates.sort(
        key=lambda candidate: (
            -candidate.fit.font.size,
            abs(candidate.fit.occupancy - float(settings.get("target_height_occupancy", 0.65))),
            candidate.fit.raggedness,
            candidate.displacement,
            candidate.fit.box,
        )
    )
    return candidates[:8]


def _block_candidates_collide(left: _BlockCandidate, right: _BlockCandidate) -> bool:
    lx, ly, lw, lh = left.fit.box
    rx, ry, rw, rh = right.fit.box
    x1, y1 = max(lx, rx), max(ly, ry)
    x2, y2 = min(lx + lw, rx + rw), min(ly + lh, ry + rh)
    if x2 <= x1 or y2 <= y1:
        return False
    left_crop = left.glyph_mask[y1 - ly : y2 - ly, x1 - lx : x2 - lx]
    right_crop = right.glyph_mask[y1 - ry : y2 - ry, x1 - rx : x2 - rx]
    return bool(np.any(left_crop & right_crop))


def _solve_block_beam(
    candidate_sets: list[list[_BlockCandidate]],
    *,
    beam_width: int = 32,
    target_occupancy: float = 0.65,
) -> list[_BlockCandidate] | None:
    if not candidate_sets or any(not candidates for candidates in candidate_sets):
        return None
    # selected, minimum size, occupancy penalty, displacement,
    # smallest size, largest size
    beam = [([], 10**9, 0.0, 0.0, 10**9, 0)]
    for candidates in candidate_sets:
        expanded = []
        for selected, min_size, occupancy_penalty, displacement, low, high in beam:
            for candidate in candidates:
                if any(
                    _block_candidates_collide(candidate, prior)
                    for prior in selected
                ):
                    continue
                size = candidate.fit.font.size
                expanded.append(
                    (
                        selected + [candidate],
                        min(min_size, size),
                        occupancy_penalty + abs(candidate.fit.occupancy - target_occupancy),
                        displacement + candidate.displacement,
                        min(low, size),
                        max(high, size),
                    )
                )
        if not expanded:
            return None
        expanded.sort(
            key=lambda state: (
                -state[1],
                state[2],
                state[3],
                state[5] - state[4],
                tuple(candidate.fit.box for candidate in state[0]),
            )
        )
        beam = expanded[:beam_width]
    return beam[0][0]


def _render_v2_groups(
    pil_img: Image.Image,
    image_bgr: np.ndarray,
    regions: list,
    all_regions: list,
    target_lang: str,
    settings: dict,
    page_ink: np.ndarray | None = None,
) -> set[int]:
    """Plan layout groups jointly and persist deterministic render blocks."""
    handled: set[int] = set()
    eligible: list[tuple[object, FontProfile]] = []
    case_default = str(settings.get("case_mode") or "preserve")
    for region in regions:
        if not _region_processable(region, target_lang):
            continue
        if not (getattr(region, "source_text", "") or "").strip():
            continue
        if not ((getattr(region, "translations", {}) or {}).get(target_lang, "") or "").strip():
            continue
        render_meta = dict(getattr(region, "render", {}) or {})
        render_meta["font_source"] = _render_font_source(render_meta)
        use_v2 = bool(
            render_meta.get("layout_engine") == "v2"
            or settings.get("layout_engine_v2", False)
        )
        if not use_v2:
            continue
        handled.add(id(region))
        profile, configured_id = _resolve_region_profile(region, settings)
        if profile is None:
            render_meta.update(
                {
                    "status": "font_unavailable",
                    "font_id": configured_id,
                    "reject_reason": "font_unavailable",
                }
            )
            region.render = render_meta
            _mark_review(region, "font_unavailable")
            continue
        translated_text = str(
            (getattr(region, "translations", {}) or {}).get(target_lang, "")
            or ""
        )
        translated_text = _apply_case_mode(
            translated_text,
            str(render_meta.get("case_mode") or case_default),
        )
        role = (
            "narration"
            if getattr(region, "type", "dialogue") == "ambient"
            else "dialogue"
        )
        fallback_by_glyph, unresolved_glyphs = _fallback_plan(
            translated_text,
            profile,
            role=role,
        )
        render_meta.update(_fallback_diagnostics(fallback_by_glyph))
        if unresolved_glyphs:
            render_meta.update(
                {
                    "status": "font_unavailable",
                    "font_id": profile.id,
                    "font_file": profile.path.name,
                    "reject_reason": "font_missing_glyphs",
                    "missing_glyphs": list(unresolved_glyphs),
                }
            )
            region.render = render_meta
            _mark_review(region, "font_unavailable")
            continue
        render_meta["missing_glyphs"] = []
        region.render = render_meta
        eligible.append((region, profile))

    if not eligible:
        return handled
    page_obstacle = _static_obstacle_mask(
        image_bgr, [region for region, _profile in eligible], all_regions
    )
    # Keep the ink-free obstacle so a failed group can be replanned without the
    # committed glyphs, which is what separates a duplicate detection from a
    # translation that is genuinely too long for its bubble.
    static_obstacle = (
        page_obstacle
        if page_ink is None
        else np.maximum(page_obstacle, page_ink)
    )
    distance_maps = {
        id(region): cv2.distanceTransform(
            (_region_render_mask(region, image_bgr.shape) > 0).astype(np.uint8),
            cv2.DIST_L2,
            5,
        )
        for region, _profile in eligible
    }
    groups: dict[str, list[tuple[object, FontProfile]]] = {}
    for region, profile in eligible:
        group_id = str(getattr(region, "layout_group_id", None) or f"layout:{region.id}")
        groups.setdefault(group_id, []).append((region, profile))

    for group_id in sorted(groups):
        planner_started = time.perf_counter()
        members = sorted(groups[group_id], key=lambda item: (getattr(item[0], "reading_order", 0), str(item[0].id)))
        requests: list[_BlockRequest] = []
        for region, profile in members:
            render_meta = getattr(region, "render", {}) or {}
            case_mode = str(render_meta.get("case_mode") or case_default)
            requests.extend(
                _block_requests_for_region(region, target_lang, profile, case_mode)
            )
        invalid_region_ids = {
            id(request.region)
            for request in requests
            if request.unresolved_glyphs
        }
        if invalid_region_ids:
            for region, profile in members:
                if id(region) not in invalid_region_ids:
                    continue
                affected = [
                    request
                    for request in requests
                    if request.region is region
                ]
                unresolved = tuple(
                    dict.fromkeys(
                        glyph
                        for request in affected
                        for glyph in request.unresolved_glyphs
                    )
                )
                fallback_by_glyph = {
                    glyph: fallback_profile
                    for request in affected
                    for glyph, fallback_profile
                    in request.fallback_by_glyph.items()
                }
                render_meta = dict(getattr(region, "render", {}) or {})
                render_meta.update(_fallback_diagnostics(fallback_by_glyph))
                render_meta.update(
                    {
                        "status": "font_unavailable",
                        "font_id": profile.id,
                        "font_file": profile.path.name,
                        "reject_reason": "font_missing_glyphs",
                        "missing_glyphs": list(unresolved),
                    }
                )
                region.render = render_meta
                _mark_review(region, "font_unavailable")
            members = [
                member
                for member in members
                if id(member[0]) not in invalid_region_ids
            ]
            requests = [
                request
                for request in requests
                if id(request.region) not in invalid_region_ids
            ]
            if not requests:
                continue
        candidate_sets = [
            _block_candidates(
                request,
                image_bgr.shape,
                pil_img.size,
                static_obstacle,
                distance_maps[id(request.region)],
                settings,
            )
            for request in requests
        ]
        selected = _solve_block_beam(
            candidate_sets,
            beam_width=32,
            target_occupancy=float(settings.get("target_height_occupancy", 0.65)),
        )
        planner_ms = (time.perf_counter() - planner_started) * 1000.0
        if selected is None:
            # Replanning without the committed glyphs costs a second pass over
            # the group, so only pay it when there is ink that could be the
            # cause.
            ink_free_fits = bool(page_ink is not None and np.any(page_ink)) and (
                _solve_block_beam(
                    [
                        _block_candidates(
                            request,
                            image_bgr.shape,
                            pil_img.size,
                            page_obstacle,
                            distance_maps[id(request.region)],
                            settings,
                        )
                        for request in requests
                    ],
                    beam_width=32,
                    target_occupancy=float(
                        settings.get("target_height_occupancy", 0.65)
                    ),
                )
                is not None
            )
            reject_reason = (
                DUPLICATE_INK_REJECT_REASON if ink_free_fits else "layout_unfit"
            )
            for region, profile in members:
                render_meta = dict(getattr(region, "render", {}) or {})
                if render_meta.pop(MULTI_SEGMENT_OPT_IN_KEY, False):
                    # This region only came here to try separate blocks per
                    # segment.  Seating them needs separate slots, and a bubble
                    # narrow enough to hold one column still reads fine with the
                    # joined text, so let the legacy path draw it as before
                    # rather than sending a renderable bubble to review.
                    render_meta.pop("layout_engine", None)
                    region.render = render_meta
                    handled.discard(id(region))
                    continue
                render_meta.update(
                    {
                        "status": "layout_unfit",
                        "engine": "v2",
                        "font_id": profile.id,
                        "layout_group_id": group_id,
                        "beam_width": 32,
                        "planner_ms": round(planner_ms, 3),
                        "reject_reason": reject_reason,
                        # Nothing was drawn, so blocks from an earlier engine or
                        # run must not survive as evidence that it was.
                        "blocks": [],
                    }
                )
                region.render = render_meta
                _mark_review(region, "layout_unfit")
            continue

        by_region: dict[int, list[_BlockCandidate]] = {}
        paint_by_candidate: dict[int, _TextPaint] = {}
        for candidate in selected:
            by_region.setdefault(id(candidate.request.region), []).append(candidate)
            layer, _stroke, paint = _rasterize_contrast_fit(
                image_bgr,
                candidate.request.region,
                candidate.fit,
                candidate.request.profile,
                role=candidate.request.role,
                fallback_by_glyph=candidate.request.fallback_by_glyph,
            )
            paint_by_candidate[id(candidate)] = paint
            _composite_region_text(
                pil_img,
                layer,
                candidate.request.region,
                page_ink,
            )

        for region, profile in members:
            chosen = by_region.get(id(region), [])
            render_meta = dict(getattr(region, "render", {}) or {})
            local_obstacle = np.zeros_like(static_obstacle)
            safe = _region_render_mask(region, image_bgr.shape) > 0
            local_obstacle[safe & (static_obstacle > 0)] = 255
            try:
                from pipeline.mask_codec import encode_mask

                encoded_obstacle = encode_mask(local_obstacle)
                obstacle_payload = None if encoded_obstacle is None else encoded_obstacle.to_dict()
            except (TypeError, ValueError):
                obstacle_payload = None
            blocks = []
            for candidate in chosen:
                blocks.append({
                    "id": candidate.request.block_id,
                    "text": candidate.request.text,
                    "source_span_ids": list(candidate.request.source_span_ids),
                    "box": list(candidate.fit.box),
                    "lines": list(candidate.fit.lines),
                    "font_size": candidate.fit.font.size,
                    "mode": candidate.fit.mode,
                    "occupancy": round(candidate.fit.occupancy, 6),
                    "raggedness": round(candidate.fit.raggedness, 6),
                    "text_color": paint_by_candidate[id(candidate)].color,
                    "background_luminance": round(
                        paint_by_candidate[id(candidate)].background_luminance,
                        6,
                    ),
                    "text_contrast_ratio": round(
                        paint_by_candidate[id(candidate)].contrast_ratio,
                        3,
                    ),
                    "locked": candidate.request.locked,
                    **_fallback_diagnostics(
                        candidate.request.fallback_by_glyph
                    ),
                })
            chosen_paints = [
                paint_by_candidate[id(candidate)]
                for candidate in chosen
            ]
            text_colors = {paint.color for paint in chosen_paints}
            render_meta.update(
                {
                    "status": "rendered",
                    "engine": "v2",
                    "layout_group_id": group_id,
                    "font_id": profile.id,
                    "font_file": profile.path.name,
                    "font_size": min((candidate.fit.font.size for candidate in chosen), default=0),
                    "mode": chosen[0].fit.mode if len(chosen) == 1 else "multi_block",
                    "lines": [line for candidate in chosen for line in candidate.fit.lines],
                    "occupancy": round(sum(candidate.fit.occupancy for candidate in chosen), 6),
                    "boundary_clearance_px": min(
                        (max(1, int(np.ceil(candidate.fit.font.size * 0.15))) for candidate in chosen),
                        default=0,
                    ),
                    "outside_pixels": 0,
                    "obstacle_collision_pixels": 0,
                    "mask_provenance": "rle" if getattr(region, "render_mask", None) else "preview",
                    "candidate_slots": sum(len(values) for values in candidate_sets),
                    "beam_width": 32,
                    "planner_ms": round(planner_ms, 3),
                    "obstacle_mask": obstacle_payload,
                    "blocks": blocks,
                    "text_color": (
                        next(iter(text_colors))
                        if len(text_colors) == 1
                        else "mixed"
                    ),
                    "background_luminance": round(
                        float(
                            np.median(
                                [
                                    paint.background_luminance
                                    for paint in chosen_paints
                                ]
                            )
                        ),
                        6,
                    ),
                    "text_contrast_ratio": round(
                        min(
                            (
                                paint.contrast_ratio
                                for paint in chosen_paints
                            ),
                            default=0.0,
                        ),
                        3,
                    ),
                    "reject_reason": None,
                    "missing_glyphs": [],
                }
            )
            # The opt-in marker is routing state for this call only; persisting
            # it would put an internal flag into the page metadata on disk.
            render_meta.pop(MULTI_SEGMENT_OPT_IN_KEY, None)
            region.render = render_meta
            _clear_render_review(region)
    return handled


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────

def render_text(
    inpainted_bgr: np.ndarray,
    translations: dict[int, str],
    boxes: list[BubbleBox],
) -> np.ndarray:
    """
    Draw translated text onto the inpainted image.

    Parameters
    ----------
    inpainted_bgr : cleaned image (BGR numpy array)
    translations  : {bubble_id: vietnamese_text}
    boxes         : original bubble bounding boxes from OCR

    Returns
    -------
    Final image as BGR numpy array with Vietnamese text rendered.
    """
    # Convert BGR → PIL (RGB) for text drawing
    pil_img = Image.fromarray(cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    settings = _config.load().get("rendering", {})
    profile = resolve_font_profile(str(settings.get("dialogue_font_id") or ""))
    if profile is None:
        logger.error("No validated dialogue font is available; preserving the clean image")
        return inpainted_bgr.copy()
    font_path = profile.path
    logger.info("Using font: %s (%s)", font_path.name, profile.id)

    for box in boxes:
        text_vi = translations.get(box.id)
        if not text_vi:
            continue

        text_vi = _apply_case_mode(text_vi, str(settings.get("case_mode") or "preserve"))
        fallback_by_glyph, unresolved_glyphs = _fallback_plan(
            text_vi,
            profile,
            role="dialogue",
        )
        if unresolved_glyphs:
            logger.warning(
                "Skipping box %s: no font covers %s",
                box.id,
                "".join(unresolved_glyphs),
            )
            continue
        search = _fit_font_size_legacy(
            text_vi,
            (box.x, box.y, box.w, box.h),
            profile,
            page_height=inpainted_bgr.shape[0],
            settings=settings,
            fallback_by_glyph=fallback_by_glyph,
        )
        if search.fit is None:
            logger.warning(
                "Skipping box %s: text does not fit at configured minimum %spx",
                box.id,
                search.min_size,
            )
            continue
        fit = search.fit
        _draw_multiline_centered(
            draw,
            fit.box,
            fit.font,
            fit.lines,
            "black",
            line_gap_em=profile.line_gap_em,
            stroke_width=max(0, int(round(fit.font.size * profile.stroke_em))),
            fallback_by_glyph=fallback_by_glyph,
        )

    # Convert back to BGR
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def render_regions(
    inpainted_bgr: np.ndarray,
    regions: list,
    target_lang: str = "vi",
    *,
    obstacle_regions: list | None = None,
    allow_smaller_font: bool = False,
) -> np.ndarray:
    """
    Draw translated text, optionally retrying down to half the configured
    minimum font size without relaxing the fit or collision checks.
    """
    pil_img = Image.fromarray(cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")

    settings = dict(_config.load().get("rendering", {}) or {})
    if allow_smaller_font:
        try:
            configured_min_ratio = float(settings.get("min_font_ratio", 0.0125))
        except (TypeError, ValueError):
            configured_min_ratio = 0.0125
        if not np.isfinite(configured_min_ratio) or configured_min_ratio <= 0:
            configured_min_ratio = 0.0125
        settings["min_font_ratio"] = configured_min_ratio * 0.5
    case_mode = str(settings.get("case_mode") or "preserve")
    image_shape = inpainted_bgr.shape
    # Duplicate detections of one physical text box can survive as two Regions
    # (a bubble-owned dialogue and a free-text ambient); each validates only
    # against its own safe mask, so nothing stopped them drawing the same
    # sentence twice in one bubble.  Glyphs already committed to the page are
    # an obstacle for every later region.
    page_ink = np.zeros(image_shape[:2], dtype=np.uint8)
    # Detection can merge two adjacent bubbles into one Region, so a single
    # Region may hold two speakers' lines.  The legacy path draws the joined
    # ``translations`` string as one block, which reads as two bubbles running
    # together.  Only the V2 planner places one block per translated segment,
    # so opt those regions in even while V2 stays off by default.  The opt-in is
    # a best effort: separate blocks need separate slots, and a bubble that only
    # fits one column of text still renders better joined than not at all, so
    # ``_render_v2_groups`` hands these back to the legacy path on failure.
    for region in regions:
        if len(_translation_segment_values(region, target_lang)) < 2:
            continue
        render_meta = dict(getattr(region, "render", {}) or {})
        if render_meta.get("layout_engine"):
            continue
        render_meta["layout_engine"] = "v2"
        render_meta[MULTI_SEGMENT_OPT_IN_KEY] = True
        region.render = render_meta
    v2_handled = _render_v2_groups(
        pil_img,
        inpainted_bgr,
        regions,
        obstacle_regions if obstacle_regions is not None else regions,
        target_lang,
        settings,
        page_ink=page_ink,
    )

    # A region carrying an exact RLE mask owns real bubble geometry, so it must
    # claim its pixels before a bbox-derived duplicate can.
    ordered_regions = sorted(
        regions,
        key=lambda item: (
            0 if getattr(item, "render_mask", None) is not None else 1,
            getattr(item, "reading_order", 0),
            str(getattr(item, "id", "")),
        ),
    )
    for region in ordered_regions:
        if id(region) in v2_handled:
            continue
        if not _region_processable(region, target_lang):
            continue
        if not (region.source_text or "").strip():
            continue
        text_vi = region.translations.get(target_lang, "").strip()
        if not text_vi:
            continue

        render_meta = dict(getattr(region, "render", {}) or {})
        font_source = _render_font_source(render_meta)
        render_meta["font_source"] = font_source
        style_spec = classify_bubble_style(region, image_shape, text_vi)
        default_role = "narration" if getattr(region, "type", "dialogue") == "ambient" else "dialogue"
        role = default_role if font_source == "override" else style_spec.preferred_role
        configured_id = str(
            (
                render_meta.get("font_id")
                if font_source == "override"
                else settings.get(f"{role}_font_id")
            )
            or ""
        )
        profile = resolve_font_profile(configured_id, role=role)
        if profile is None and role != default_role and font_source != "override":
            role = default_role
            configured_id = str(settings.get(f"{role}_font_id") or "")
            profile = resolve_font_profile(configured_id, role=role)
        if profile is None or (configured_id and profile.id != configured_id):
            render_meta.update(
                {
                    "status": "font_unavailable",
                    "font_id": configured_id,
                    "mask_provenance": "rle" if getattr(region, "render_mask", None) else "preview",
                    "reject_reason": "font_unavailable",
                }
            )
            region.render = render_meta
            _mark_review(region, "font_unavailable")
            continue

        effective_case_mode = str(render_meta.get("case_mode") or case_mode)
        if style_spec.uppercase_emphasis and effective_case_mode == "preserve":
            effective_case_mode = "uppercase"
        text_vi = _apply_case_mode(text_vi, effective_case_mode)
        region_settings = (
            {**settings, "target_height_occupancy": style_spec.target_occupancy}
            if style_spec.target_occupancy is not None
            else settings
        )
        try:
            raw_rotation = float(render_meta.get("rotation_deg") or 0.0)
        except (TypeError, ValueError):
            raw_rotation = 0.0
        if not np.isfinite(raw_rotation):
            raw_rotation = 0.0
        requested_rotation = max(-45.0, min(45.0, raw_rotation)) if abs(raw_rotation) >= 3.0 else 0.0
        has_styled_transform = (
            style_spec.extra_stroke_em > 0.0
            or abs(style_spec.shear_x) > 1e-3
            or abs(requested_rotation) >= 3.0
        )
        applied_extra_stroke = style_spec.extra_stroke_em
        applied_shear_x = style_spec.shear_x
        applied_rotation_deg = requested_rotation
        fallback_by_glyph, unresolved_glyphs = _fallback_plan(
            text_vi,
            profile,
            role=role,
        )
        render_meta.update(_fallback_diagnostics(fallback_by_glyph))
        if unresolved_glyphs:
            render_meta.update(
                {
                    "status": "font_unavailable",
                    "font_id": profile.id,
                    "font_file": profile.path.name,
                    "mask_provenance": "rle" if getattr(region, "render_mask", None) else "preview",
                    "reject_reason": "font_missing_glyphs",
                    "missing_glyphs": list(unresolved_glyphs),
                }
            )
            region.render = render_meta
            _mark_review(region, "font_unavailable")
            continue
        render_meta["missing_glyphs"] = []

        use_v2 = bool(
            render_meta.get("layout_engine") == "v2"
            or settings.get("layout_engine_v2", False)
        )
        if use_v2:
            planner_started = time.perf_counter()
            planned = _plan_region_v2(
                region,
                text_vi,
                profile,
                image_shape,
                pil_img.size,
                region_settings,
                role=role,
                fallback_by_glyph=fallback_by_glyph,
                page_ink=page_ink,
                extra_stroke_em=applied_extra_stroke,
                shear_x=applied_shear_x,
                rotation_deg=applied_rotation_deg,
            )
            if planned is None and has_styled_transform:
                applied_extra_stroke = 0.0
                applied_shear_x = 0.0
                applied_rotation_deg = 0.0
                planned = _plan_region_v2(
                    region,
                    text_vi,
                    profile,
                    image_shape,
                    pil_img.size,
                    region_settings,
                    role=role,
                    fallback_by_glyph=fallback_by_glyph,
                    page_ink=page_ink,
                )
            planner_ms = (time.perf_counter() - planner_started) * 1000.0
            if planned is None:
                # The planner already rejected every slot.  Re-planning without
                # the page ink tells us whether another region's glyphs were the
                # only obstacle, which phase B needs to skip a pointless rewrite.
                blocked_by_ink = bool(
                    page_ink is not None
                    and np.any(page_ink)
                    and _plan_region_v2(
                        region,
                        text_vi,
                        profile,
                        image_shape,
                        pil_img.size,
                        settings,
                        role=role,
                        fallback_by_glyph=fallback_by_glyph,
                    )
                )
                render_meta.update(
                    {
                        "status": "layout_unfit",
                        "font_id": profile.id,
                        "engine": "v2",
                        "mask_provenance": "rle" if getattr(region, "render_mask", None) else "preview",
                        "candidate_slots": len(_candidate_region_boxes(region, image_shape, limit=8)),
                        "planner_ms": round(planner_ms, 3),
                        "reject_reason": (
                            DUPLICATE_INK_REJECT_REASON
                            if blocked_by_ink
                            else "layout_unfit"
                        ),
                        # Nothing was drawn, so a previous run's blocks would
                        # report glyphs this page does not contain.
                        "blocks": [],
                    }
                )
                region.render = render_meta
                _mark_review(region, "layout_unfit")
                continue

            fit, _text_layer, stroke_width = planned
            text_layer, stroke_width, paint = _rasterize_contrast_fit(
                inpainted_bgr,
                region,
                fit,
                profile,
                role=role,
                fallback_by_glyph=fallback_by_glyph,
                extra_stroke_em=applied_extra_stroke,
                shear_x=applied_shear_x,
                rotation_deg=applied_rotation_deg,
            )
            _composite_region_text(pil_img, text_layer, region, page_ink)
            clearance = max(1, int(np.ceil(fit.font.size * 0.15)))
            block = {
                "id": f"{getattr(region, 'id', 'region')}:block:0",
                "text": text_vi,
                "box": list(fit.box),
                "lines": list(fit.lines),
                "font_size": fit.font.size,
                "mode": fit.mode,
                "text_color": paint.color,
                "background_luminance": round(paint.background_luminance, 6),
                "text_contrast_ratio": round(paint.contrast_ratio, 3),
                "bubble_style": style_spec.style,
                "rotation_deg": round(applied_rotation_deg, 2),
                "italic_shear": abs(applied_shear_x) > 1e-3,
                "halo_applied": bool(paint.needs_halo),
                "locked": False,
                **_fallback_diagnostics(fallback_by_glyph),
            }
            render_meta.update(
                {
                    "status": "rendered",
                    "engine": "v2",
                    "bubble_style": style_spec.style,
                    "rotation_deg": round(applied_rotation_deg, 2),
                    "italic_shear": abs(applied_shear_x) > 1e-3,
                    "halo_applied": bool(paint.needs_halo),
                    "font_id": profile.id,
                    "font_file": profile.path.name,
                    "font_size": fit.font.size,
                    "mode": fit.mode,
                    "lines": list(fit.lines),
                    "occupancy": round(fit.occupancy, 6),
                    "raggedness": round(fit.raggedness, 6),
                    "boundary_clearance_px": clearance,
                    "stroke_width": stroke_width,
                    "outside_pixels": 0,
                    "obstacle_collision_pixels": 0,
                    "mask_provenance": "rle" if getattr(region, "render_mask", None) else "preview",
                    "candidate_slots": len(_candidate_region_boxes(region, image_shape, limit=8)),
                    "planner_ms": round(planner_ms, 3),
                    "blocks": [block],
                    "text_color": paint.color,
                    "background_luminance": round(
                        paint.background_luminance,
                        6,
                    ),
                    "text_contrast_ratio": round(
                        paint.contrast_ratio,
                        3,
                    ),
                    "reject_reason": None,
                    "missing_glyphs": [],
                }
            )
            region.render = render_meta
            _clear_render_review(region)
            continue

        # Legacy rendering remains available while V2 is benchmark-gated, but
        # it uses the same deterministic registry and exact mask clipping.  We
        # keep the established preview-polygon layout whenever it validates;
        # the exact RLE rectangle is a fallback for polygon/mask drift and
        # internal holes that the preview contour cannot represent.
        preview_box = _region_render_box(region)

        planner_started = time.perf_counter()
        transform_passes: list[tuple[float, float, float]] = [(applied_extra_stroke, applied_shear_x, applied_rotation_deg)]
        if has_styled_transform:
            transform_passes.append((0.0, 0.0, 0.0))
        search_attempts: list[tuple[str, _LegacyFitSearch]] = []
        validated_candidates = []
        valid_candidate = None
        for pass_extra_stroke, pass_shear_x, pass_rotation_deg in transform_passes:
            pass_attempts: list[tuple[str, _LegacyFitSearch]] = []
            pass_validated = []
            for box_source in ("preview", "exact_mask"):
                if box_source == "preview":
                    box = preview_box
                else:
                    exact_box = _exact_region_render_box(region, image_shape)
                    if exact_box is None or exact_box == preview_box:
                        continue
                    box = exact_box
                search = _fit_font_size_legacy(
                    text_vi,
                    box,
                    profile,
                    page_height=image_shape[0],
                    settings=region_settings,
                    fallback_by_glyph=fallback_by_glyph,
                    stop_below_near_largest=True,
                )
                pass_attempts.append((box_source, search))
                if search.fit is None:
                    continue
                for candidate in search.candidates or (search.fit,):
                    if candidate is None:
                        continue
                    layer, candidate_outside, candidate_collisions, candidate_stroke = (
                        _validate_fit(
                            candidate,
                            profile,
                            region,
                            pil_img.size,
                            image_shape,
                            page_ink,
                            role=role,
                            fallback_by_glyph=fallback_by_glyph,
                            extra_stroke_em=pass_extra_stroke,
                            shear_x=pass_shear_x,
                            rotation_deg=pass_rotation_deg,
                        )
                    )
                    item = (
                        candidate,
                        layer,
                        candidate_outside,
                        candidate_collisions,
                        candidate_stroke,
                        search,
                        box_source,
                    )
                    pass_validated.append(item)
                    if not candidate_outside and not candidate_collisions:
                        valid_candidate = item
                        break
                if valid_candidate is None and search.candidates:
                    largest_checked = max(c.font.size for c in search.candidates)
                    near_floor = max(search.min_size, int(np.ceil(largest_checked * 0.90)))
                    if near_floor > search.min_size:
                        fallback_search = _fit_font_size_legacy(
                            text_vi,
                            box,
                            profile,
                            page_height=image_shape[0],
                            settings=region_settings,
                            fallback_by_glyph=fallback_by_glyph,
                            size_range=(near_floor - 1, search.min_size),
                        )
                        if fallback_search.candidate_count:
                            pass_attempts[-1] = (
                                box_source,
                                _LegacyFitSearch(
                                    search.fit,
                                    search.candidate_count + fallback_search.candidate_count,
                                    search.min_size,
                                    search.max_size,
                                    (*search.candidates, *fallback_search.candidates),
                                ),
                            )
                            for candidate in fallback_search.candidates:
                                layer, candidate_outside, candidate_collisions, candidate_stroke = (
                                    _validate_fit(
                                        candidate,
                                        profile,
                                        region,
                                        pil_img.size,
                                        image_shape,
                                        page_ink,
                                        role=role,
                                        fallback_by_glyph=fallback_by_glyph,
                                        extra_stroke_em=pass_extra_stroke,
                                        shear_x=pass_shear_x,
                                        rotation_deg=pass_rotation_deg,
                                    )
                                )
                                item = (
                                    candidate,
                                    layer,
                                    candidate_outside,
                                    candidate_collisions,
                                    candidate_stroke,
                                    pass_attempts[-1][1],
                                    box_source,
                                )
                                pass_validated.append(item)
                                if not candidate_outside and not candidate_collisions:
                                    valid_candidate = item
                                    break
                if valid_candidate is not None:
                    break
            search_attempts = pass_attempts
            validated_candidates = pass_validated
            if valid_candidate is not None:
                applied_extra_stroke = pass_extra_stroke
                applied_shear_x = pass_shear_x
                applied_rotation_deg = pass_rotation_deg
                break
        planner_ms = (time.perf_counter() - planner_started) * 1000.0
        candidate_count = sum(
            attempt.candidate_count for _source, attempt in search_attempts
        )
        candidate_slots = len(search_attempts)

        if valid_candidate is None and not validated_candidates:
            box_source, search = search_attempts[-1]
            render_meta.update(
                {
                    "status": "layout_unfit",
                    "engine": "legacy",
                    "font_id": profile.id,
                    "font_file": profile.path.name,
                    "font_size": None,
                    "font_size_min_px": search.min_size,
                    "font_size_max_px": search.max_size,
                    "font_size_scale": profile.size_scale,
                    "mode": "legacy_horizontal",
                    "lines": [],
                    "occupancy": 0.0,
                    "raggedness": 0.0,
                    "outside_pixels": 0,
                    "obstacle_collision_pixels": 0,
                    "mask_provenance": "rle" if getattr(region, "render_mask", None) else "preview",
                    "layout_box_source": box_source,
                    "candidate_slots": candidate_slots,
                    "candidate_count": candidate_count,
                    "validated_candidate_count": 0,
                    "planner_ms": round(planner_ms, 3),
                    "blocks": [],
                    "reject_reason": "layout_unfit",
                }
            )
            region.render = render_meta
            _mark_review(region, "layout_unfit")
            continue
        if valid_candidate is None:
            failed = min(
                validated_candidates,
                key=lambda item: (item[2] + item[3], -item[0].font.size),
            )
            (
                fit,
                _text_layer,
                outside,
                collisions,
                stroke_width,
                search,
                box_source,
            ) = failed
            reject_reason = (
                DUPLICATE_INK_REJECT_REASON
                if _blocked_only_by_page_ink(
                    fit,
                    profile,
                    region,
                    pil_img.size,
                    image_shape,
                    page_ink,
                    collisions,
                    role=role,
                    fallback_by_glyph=fallback_by_glyph,
                )
                else "layout_unfit"
            )
            render_meta.update(
                {
                    "status": "layout_unfit",
                    "engine": "legacy",
                    "font_id": profile.id,
                    "font_file": profile.path.name,
                    "font_size": fit.font.size,
                    "font_size_min_px": search.min_size,
                    "font_size_max_px": search.max_size,
                    "font_size_scale": profile.size_scale,
                    "mode": fit.mode,
                    "lines": list(fit.lines),
                    "occupancy": round(fit.occupancy, 6),
                    "raggedness": round(fit.raggedness, 6),
                    "boundary_clearance_px": max(1, int(np.ceil(fit.font.size * 0.15))),
                    "stroke_width": stroke_width,
                    "outside_pixels": outside,
                    "obstacle_collision_pixels": collisions,
                    "mask_provenance": "rle" if getattr(region, "render_mask", None) else "preview",
                    "layout_box_source": box_source,
                    "candidate_slots": candidate_slots,
                    "candidate_count": candidate_count,
                    "validated_candidate_count": len(validated_candidates),
                    "planner_ms": round(planner_ms, 3),
                    "blocks": [],
                    "reject_reason": reject_reason,
                }
            )
            region.render = render_meta
            _mark_review(region, "layout_unfit")
            continue

        (
            fit,
            _text_layer,
            outside,
            collisions,
            stroke_width,
            search,
            box_source,
        ) = valid_candidate

        text_layer, stroke_width, paint = _rasterize_contrast_fit(
            inpainted_bgr,
            region,
            fit,
            profile,
            role=role,
            fallback_by_glyph=fallback_by_glyph,
            extra_stroke_em=applied_extra_stroke,
            shear_x=applied_shear_x,
            rotation_deg=applied_rotation_deg,
        )
        _composite_region_text(pil_img, text_layer, region, page_ink)
        block = {
            "id": f"{getattr(region, 'id', 'region')}:block:0",
            "text": text_vi,
            "box": list(fit.box),
            "lines": list(fit.lines),
            "font_size": fit.font.size,
            "mode": fit.mode,
            "text_color": paint.color,
            "background_luminance": round(paint.background_luminance, 6),
            "text_contrast_ratio": round(paint.contrast_ratio, 3),
            "bubble_style": style_spec.style,
            "rotation_deg": round(applied_rotation_deg, 2),
            "italic_shear": abs(applied_shear_x) > 1e-3,
            "halo_applied": bool(paint.needs_halo),
            "locked": False,
            **_fallback_diagnostics(fallback_by_glyph),
        }
        render_meta.update(
            {
                "status": "rendered",
                "engine": "legacy",
                "bubble_style": style_spec.style,
                "rotation_deg": round(applied_rotation_deg, 2),
                "italic_shear": abs(applied_shear_x) > 1e-3,
                "halo_applied": bool(paint.needs_halo),
                "font_id": profile.id,
                "font_file": profile.path.name,
                "font_size": fit.font.size,
                "font_size_min_px": search.min_size,
                "font_size_max_px": search.max_size,
                "font_size_scale": profile.size_scale,
                "mode": fit.mode,
                "lines": list(fit.lines),
                "occupancy": round(fit.occupancy, 6),
                "raggedness": round(fit.raggedness, 6),
                "boundary_clearance_px": max(1, int(np.ceil(fit.font.size * 0.15))),
                "stroke_width": stroke_width,
                "outside_pixels": 0,
                "obstacle_collision_pixels": 0,
                "mask_provenance": "rle" if getattr(region, "render_mask", None) else "preview",
                "layout_box_source": box_source,
                "candidate_slots": candidate_slots,
                "candidate_count": candidate_count,
                "validated_candidate_count": len(validated_candidates),
                "planner_ms": round(planner_ms, 3),
                "blocks": [block],
                "text_color": paint.color,
                "background_luminance": round(
                    paint.background_luminance,
                    6,
                ),
                "text_contrast_ratio": round(
                    paint.contrast_ratio,
                    3,
                ),
                "reject_reason": None,
                "missing_glyphs": [],
            }
        )
        region.render = render_meta
        _clear_render_review(region)

    return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
