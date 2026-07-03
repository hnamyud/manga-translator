"""
inpaint.py — Remove original text from manga pages.

Primary path: IOPaint (LaMa model) via its local HTTP API.
Fallback: simple white-fill using OpenCV — good enough for white bubbles.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image

from pipeline.models import Region
from pipeline.ocr import BubbleBox
from pipeline.state import get_iopaint_url

logger = logging.getLogger(__name__)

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
        # Encode image & mask as PNG bytes
        _, img_buf = cv2.imencode(".png", img_bgr)
        _, mask_buf = cv2.imencode(".png", mask)

        resp = requests.post(
            f"{base_url}/api/v1/inpaint",
            files={
                "image": ("image.png", img_buf.tobytes(), "image/png"),
                "mask": ("mask.png", mask_buf.tobytes(), "image/png"),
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
    return region.type != "sfx" and bool((region.source_text or "").strip())


def make_region_mask(img_shape: tuple[int, int, int] | np.ndarray,
                     regions: list[Region],
                     pad: int = 4) -> np.ndarray:
    image = img_shape if isinstance(img_shape, np.ndarray) else None
    h, w = img_shape.shape[:2] if image is not None else img_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for region in regions:
        if not _region_should_inpaint(region):
            continue
        for box in region.text_boxes:
            x1, y1, x2, y2 = box
            xa = max(int(x1), 0)
            ya = max(int(y1), 0)
            xb = min(int(x2) + 1, w)
            yb = min(int(y2) + 1, h)
            if xa >= xb or ya >= yb:
                continue
            if image is None:
                cv2.rectangle(mask, (max(xa - pad, 0), max(ya - pad, 0)),
                              (min(xb + pad, w), min(yb + pad, h)), 255,
                              thickness=-1)
                continue

            crop = image[ya:yb, xa:xb]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            glyph_mask = np.where(gray < 180, 255, 0).astype(np.uint8)
            if pad > 0:
                kernel_size = pad * 2 + 1
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
                glyph_mask = cv2.dilate(glyph_mask, kernel, iterations=1)
            mask[ya:yb, xa:xb] = np.maximum(mask[ya:yb, xa:xb], glyph_mask)
    return mask


def _fallback_fill_regions(img_bgr: np.ndarray,
                           regions: list[Region],
                           pad: int = 4) -> np.ndarray:
    mask = make_region_mask(img_bgr, regions, pad=pad)
    if not np.any(mask):
        return img_bgr
    return cv2.inpaint(img_bgr, mask, 3, cv2.INPAINT_TELEA)


def _scale_regions(regions: list[Region],
                   scale: float) -> list[Region]:
    if scale == 1.0:
        return regions
    scaled: list[Region] = []
    for region in regions:
        scaled_boxes = tuple(
            (int(x1 * scale), int(y1 * scale),
             int(x2 * scale), int(y2 * scale))
            for (x1, y1, x2, y2) in (region.text_boxes or ())
        )
        scaled.append(Region(
            id=region.id,
            numeric_id=region.numeric_id,
            type=region.type,
            bbox=region.bbox,
            polygon=tuple((int(px), int(py)) for (px, py) in region.polygon),
            text_boxes=scaled_boxes,
            source_text=region.source_text,
            confidence=region.confidence,
            reading_order=region.reading_order,
            bubble_bbox=region.bubble_bbox,
        ))
    return scaled


def remove_text_regions(image_path: str | Path,
                         regions: list[Region]) -> np.ndarray:
    image_path = Path(image_path)
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    # Tolerate missing text_boxes: treat region as having none.
    safe_regions = [
        Region(
            id=r.id,
            numeric_id=r.numeric_id,
            type=r.type,
            bbox=r.bbox,
            polygon=r.polygon,
            text_boxes=tuple(r.text_boxes or ()),
            source_text=r.source_text,
            confidence=r.confidence,
            reading_order=r.reading_order,
            bubble_bbox=r.bubble_bbox,
        )
        for r in regions
    ]

    has_text = any(r.text_boxes and _region_should_inpaint(r) for r in safe_regions)
    if not safe_regions or not has_text:
        return img_bgr

    # Resize very large images to avoid VRAM issues (mirrors legacy remove_text()).
    h, w = img_bgr.shape[:2]
    max_dim = 2000
    scale = 1.0
    work_img = img_bgr
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        work_img = cv2.resize(img_bgr, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_AREA)
        work_regions = _scale_regions(safe_regions, scale)
    else:
        work_regions = safe_regions

    mask = make_region_mask(work_img, work_regions)

    iopaint_url = get_iopaint_url()
    result = None
    if iopaint_url:
        result = _iopaint_inpaint(work_img, mask, iopaint_url)

    if result is None:
        logger.info("Using white-fill fallback for inpainting (text boxes)")
        result = _fallback_fill_regions(work_img, work_regions)

    if scale < 1.0:
        result = cv2.resize(result, (w, h), interpolation=cv2.INTER_LANCZOS4)

    return result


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
    iopaint_url = get_iopaint_url()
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
