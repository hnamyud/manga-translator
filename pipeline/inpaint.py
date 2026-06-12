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
