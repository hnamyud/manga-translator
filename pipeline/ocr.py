"""
ocr.py — Detect speech bubbles and extract Japanese text via manga-ocr.

Strategy
--------
1.  Convert to grayscale → adaptive threshold → find contours.
2.  Filter contours by area & aspect-ratio to keep likely speech bubbles.
3.  Crop each region, run manga-ocr to get the Japanese text.
4.  Fallback: if no contours found, run OCR on the full page and return
    a single bounding box covering the entire image.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from pipeline.models import Region
from pipeline.state import get_ocr_model

logger = logging.getLogger(__name__)


def _get_recognizer(source_lang: str):
    if source_lang == "ja":
        return get_ocr_model()

    from pipeline.state import get_easyocr_reader

    reader = get_easyocr_reader(source_lang, detector=False)

    def recognize(crop: Image.Image) -> str:
        lines = reader.readtext(np.array(crop), detail=0, paragraph=True)
        return " ".join(line.strip() for line in lines if line.strip())

    return recognize

# ──────────────────────────────────────────────
# Data class
# ──────────────────────────────────────────────

@dataclass
class BubbleBox:
    """A detected speech bubble with its position and original text."""
    id: int
    x: int
    y: int
    w: int
    h: int
    text_jp: str = ""

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)


# ──────────────────────────────────────────────
# Contour-based bubble detection
# ──────────────────────────────────────────────

def _detect_bubbles(img_bgr: np.ndarray,
                    min_area: int = 800,
                    max_area_ratio: float = 0.5) -> list[tuple[int, int, int, int]]:
    """
    Return a list of (x, y, w, h) bounding boxes for likely speech bubbles.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Adaptive threshold — works well for manga with white bubbles on varied BG
    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=51,
        C=10,
    )

    # Morphological close to merge nearby text lines inside the same bubble
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    img_h, img_w = img_bgr.shape[:2]
    img_area = img_h * img_w

    boxes: list[tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h

        # Skip too small
        if area < min_area:
            continue
        # Skip too large (>50 % of image probably isn't a bubble)
        if area > img_area * max_area_ratio:
            continue
        # Skip very elongated shapes (aspect ratio sanity check)
        aspect = max(w, h) / max(min(w, h), 1)
        if aspect > 8:
            continue
        # Skip very tiny boxes that won't contain readable text
        if w < 20 or h < 20:
            continue

        boxes.append((x, y, w, h))

    # Sort top-to-bottom, right-to-left (typical manga reading order)
    boxes.sort(key=lambda b: (b[1], -b[0]))
    return boxes


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────

def extract_text(image_path: str | Path) -> list[BubbleBox]:
    """
    Detect speech bubbles in *image_path* and OCR each one.

    Returns a list of ``BubbleBox`` objects sorted in reading order.
    Empty-text bubbles are filtered out.
    """
    image_path = Path(image_path)
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    ocr = get_ocr_model()
    bboxes = _detect_bubbles(img_bgr)

    if not bboxes:
        # Fallback: OCR the whole page
        logger.warning("No bubbles detected in %s — running full-page OCR", image_path.name)
        pil_img = Image.open(image_path).convert("RGB")
        text = ocr(pil_img)
        if text.strip():
            h, w = img_bgr.shape[:2]
            return [BubbleBox(id=1, x=0, y=0, w=w, h=h, text_jp=text.strip())]
        return []

    results: list[BubbleBox] = []
    pil_img = Image.open(image_path).convert("RGB")

    for idx, (x, y, w, h) in enumerate(bboxes, start=1):
        crop = pil_img.crop((x, y, x + w, y + h))
        text = ocr(crop)
        if not text or not text.strip():
            continue
        results.append(BubbleBox(id=idx, x=x, y=y, w=w, h=h, text_jp=text.strip()))

    logger.info("OCR %s → %d bubbles found", image_path.name, len(results))
    return results


def recognize_regions(
    image_path: str | Path,
    regions: list[Region],
    source_lang: str = "ja",
    recognizer=None,
) -> list[Region]:
    image_path = Path(image_path)
    ocr = recognizer or _get_recognizer(source_lang)

    with Image.open(image_path) as image:
        pil_img = image.convert("RGB")
        recognized = []
        for region in regions:
            boxes = region.text_boxes or (region.bbox,)
            parts = []
            for x1, y1, x2, y2 in boxes:
                crop = pil_img.crop((x1, y1, x2, y2))
                part = ocr(crop).strip()
                if part:
                    parts.append(part)
            text = " ".join(parts)
            recognized.append(
                replace(
                    region,
                    source_text=text,
                    confidence=1.0 if text else 0.0,
                )
            )

    return recognized
