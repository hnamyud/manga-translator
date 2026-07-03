"""
render.py — Draw translated Vietnamese text onto inpainted manga pages.

Auto-fits font size to each bubble bounding box using binary search,
with word wrapping and center alignment.
"""

from __future__ import annotations

import logging
import textwrap
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pipeline.ocr import BubbleBox

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Font discovery
# ──────────────────────────────────────────────

_FONT_SEARCH_PATHS = [
    Path(__file__).resolve().parent.parent / "assets" / "fonts" / "NotoSansCJK-Regular.ttf",
    Path(__file__).resolve().parent.parent / "assets" / "fonts" / "NotoSans-Regular.ttf",
    # Common system paths
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("C:/Windows/Fonts/segoeui.ttf"),
]


def _find_font() -> Path | None:
    for p in _FONT_SEARCH_PATHS:
        if p.exists():
            return p
    return None


# ──────────────────────────────────────────────
# Text fitting
# ──────────────────────────────────────────────

def _wrap_text(text: str, font: ImageFont.FreeTypeFont,
               max_width: int) -> list[str]:
    """
    Word-wrap *text* so each line fits within *max_width* pixels.
    Vietnamese words are space-separated, so simple splitting works well.
    """
    if max_width <= 0:
        return [text]

    words = text.split()
    lines: list[str] = []
    current = ""

    for word in words:
        trial = f"{current} {word}".strip()
        bbox = font.getbbox(trial)
        tw = bbox[2] - bbox[0]
        if tw <= max_width:
            current = trial
        else:
            if current:
                lines.append(current)
            if (font.getbbox(word)[2] - font.getbbox(word)[0]) <= max_width:
                current = word
            else:
                chunk = ""
                for char in word:
                    trial_chunk = f"{chunk}{char}"
                    if (font.getbbox(trial_chunk)[2] - font.getbbox(trial_chunk)[0]) <= max_width:
                        chunk = trial_chunk
                    else:
                        if chunk:
                            lines.append(chunk)
                        chunk = char
                current = chunk
    if current:
        lines.append(current)
    return lines or [text]


def _fit_font_size(text: str, box_w: int, box_h: int,
                   font_path: Path,
                   max_size: int = 28, min_size: int = 8) -> tuple[ImageFont.FreeTypeFont, list[str]]:
    """
    Binary-search for the largest font size where the wrapped text fits
    inside the bounding box, with some padding.
    """
    padding = 6
    usable_w = box_w - padding * 2
    usable_h = box_h - padding * 2

    best_font = None
    best_lines = [text]

    for size in range(max_size, min_size - 1, -1):
        font = ImageFont.truetype(str(font_path), size)
        lines = _wrap_text(text, font, usable_w)

        # Measure total height
        line_height = font.getbbox("Áy")[3] - font.getbbox("Áy")[1]
        total_h = line_height * len(lines) + (len(lines) - 1) * 2  # 2px line spacing

        # Check all lines fit width
        all_fit_w = all(
            (font.getbbox(line)[2] - font.getbbox(line)[0]) <= usable_w
            for line in lines
        )

        if total_h <= usable_h and all_fit_w:
            best_font = font
            best_lines = lines
            break

    if best_font is None:
        best_font = ImageFont.truetype(str(font_path), min_size)
        best_lines = _wrap_text(text, best_font, usable_w)

    return best_font, best_lines


def _region_render_box(region) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = region.bubble_bbox or region.bbox
    return x1, y1, x2 - x1, y2 - y1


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

    font_path = _find_font()
    if font_path is None:
        logger.error(
            "No suitable font found! Place NotoSansCJK-Regular.ttf in "
            "assets/fonts/ for proper Vietnamese rendering."
        )
        # Use PIL default — will mangle diacritics but won't crash
        font_path_fallback = True
    else:
        font_path_fallback = False
        logger.info("Using font: %s", font_path.name)

    for box in boxes:
        text_vi = translations.get(box.id)
        if not text_vi:
            continue

        if font_path_fallback:
            # Crude fallback with default font
            draw.text((box.x + 4, box.y + 4), text_vi, fill="black")
            continue

        font, lines = _fit_font_size(text_vi, box.w, box.h, font_path)

        # Calculate total text block height for centering
        line_height = font.getbbox("Áy")[3] - font.getbbox("Áy")[1]
        line_spacing = 2
        total_h = line_height * len(lines) + line_spacing * (len(lines) - 1)

        start_y = box.y + (box.h - total_h) // 2

        for i, line in enumerate(lines):
            lw = font.getbbox(line)[2] - font.getbbox(line)[0]
            lx = box.x + (box.w - lw) // 2  # center horizontally
            ly = start_y + i * (line_height + line_spacing)
            draw.text((lx, ly), line, fill="black", font=font)

    # Convert back to BGR
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def render_regions(
    inpainted_bgr: np.ndarray,
    regions: list,
    target_lang: str = "vi",
) -> np.ndarray:
    """
    Draw text from each region's translations metadata onto the inpainted image.
    """
    pil_img = Image.fromarray(cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    font_path = _find_font()
    if font_path is None:
        logger.error(
            "No suitable font found! Place NotoSansCJK-Regular.ttf in "
            "assets/fonts/ for proper Vietnamese rendering."
        )
        font_path_fallback = True
    else:
        font_path_fallback = False
        logger.info("Using font: %s", font_path.name)

    for region in regions:
        if not (region.source_text or "").strip():
            continue
        if region.type == "sfx":
            continue
        text_vi = region.translations.get(target_lang, "").strip()
        if not text_vi:
            continue

        x, y, w, h = _region_render_box(region)

        if font_path_fallback:
            draw.text((x + 4, y + 4), text_vi, fill="black")
            continue

        font, lines = _fit_font_size(text_vi, w, h, font_path)

        line_height = font.getbbox("Áy")[3] - font.getbbox("Áy")[1]
        line_spacing = 2
        total_h = line_height * len(lines) + line_spacing * (len(lines) - 1)

        start_y = y + (h - total_h) // 2

        for i, line in enumerate(lines):
            lw = font.getbbox(line)[2] - font.getbbox(line)[0]
            lx = x + (w - lw) // 2
            ly = start_y + i * (line_height + line_spacing)
            draw.text((lx, ly), line, fill="black", font=font)

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
