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
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from pipeline.config import load
from pipeline.models import Region, TextSpan
from pipeline.state import get_ocr_model

logger = logging.getLogger(__name__)


_ENGLISH_SFX_WORDS = {
    "bam", "bang", "boom", "bump", "chirp", "clack", "click", "cough",
    "crack", "crash", "gasp", "gulp", "ha", "haa", "hiss", "kaboom",
    "knock", "pow", "ring", "rumble", "sha", "slam", "slap", "smack",
    "snap", "sniff", "sob", "splash", "splosh", "swoosh", "thud", "tick",
    "tock", "wham", "whump", "whoosh", "yawn", "zap",
}
_ENGLISH_NARRATION_LABELS = {
    "chapter", "end", "episode", "epilogue", "later", "meanwhile", "part",
    "prologue", "volume",
}
_ENGLISH_SHORT_DIALOGUE = {
    "hello", "hey", "huh", "no", "okay", "ok", "please", "sorry", "thanks",
    "wait", "what", "why", "yes",
}
_ENGLISH_DIALOGUE_PHRASES = {"thank you", "thanks a lot", "excuse me"}


@dataclass(frozen=True, slots=True)
class OcrRecognition:
    text: str
    confidence: float | None = None
    engine: str | None = None
    model: str | None = None
    runtime: str | None = None
    fallback_reason: str | None = None


def _region_text_bbox(region: Region) -> tuple[int, int, int, int]:
    boxes = region.text_boxes or (region.bbox,)
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def _normalise_recognition(value) -> OcrRecognition:
    if isinstance(value, OcrRecognition):
        return value
    if hasattr(value, "text"):
        confidence = getattr(value, "confidence", None)
        return OcrRecognition(
            str(getattr(value, "text", "") or ""),
            None if confidence is None else float(confidence),
        )
    if (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and isinstance(value[0], str)
    ):
        confidence = None if value[1] is None else float(value[1])
        return OcrRecognition(value[0], confidence)
    return OcrRecognition(str(value or ""), None)


def _expanded_bbox_polygon(
    bbox: tuple[int, int, int, int],
    width: int,
    height: int,
    padding: int = 6,
) -> tuple[tuple[int, int], ...]:
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1 - padding), max(0, y1 - padding)
    x2, y2 = min(width, x2 + padding), min(height, y2 + padding)
    return ((x1, y1), (x2, y1), (x2, y2), (x1, y2))


def _english_role_scores(
    image: np.ndarray,
    region: Region,
) -> tuple[float, float]:
    text = (region.source_text or "").strip()
    tokens = re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)?", text)
    normalized = [token.casefold().replace("’", "'") for token in tokens]
    letter_count = sum(char.isalpha() for char in text)

    prose_score = 0.0
    if len(tokens) >= 3:
        prose_score = 1.0
    elif len(tokens) >= 2 and letter_count >= 10 and re.search(r"[.!?…]", text):
        prose_score = 0.88
    elif (
        1 <= len(tokens) <= 2
        and any(token in _ENGLISH_NARRATION_LABELS for token in normalized)
    ):
        prose_score = 0.90

    x1, y1, x2, y2 = _region_text_bbox(region)
    height, width = image.shape[:2]
    crop = image[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
    if crop.size:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        ink = float(np.count_nonzero(gray < 120) / max(gray.size, 1))
    else:
        ink = 0.0
    area_ratio = (
        max(0, x2 - x1) * max(0, y2 - y1) / max(width * height, 1)
    )
    box_width, box_height = max(x2 - x1, 1), max(y2 - y1, 1)
    aspect = max(box_width, box_height) / max(min(box_width, box_height), 1)

    large_or_irregular = (
        area_ratio >= 0.12
        or (area_ratio >= 0.04 and aspect < 2.0 and ink >= 0.45)
        or (0.003 <= area_ratio <= 0.01 and aspect < 2.0 and ink >= 0.22)
        or (area_ratio >= 0.05 and aspect >= 3.5 and ink >= 0.13)
    )
    alphanumeric_count = sum(char.isalnum() for char in text)
    sfx_eligible = len(tokens) <= 2 and alphanumeric_count <= 12 and large_or_irregular
    sfx_score = 0.0
    if sfx_eligible:
        if normalized and all(token in _ENGLISH_SFX_WORDS for token in normalized):
            sfx_score = 1.0
        elif re.search(r"([A-Za-z])\1{2,}", text, re.IGNORECASE):
            sfx_score = 0.90
        else:
            sfx_score = 0.80
    return prose_score, sfx_score


def _looks_like_short_spoken_utterance(text: str) -> bool:
    tokens = re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)?", text.casefold())
    collapsed = [re.sub(r"([a-z])\1+", r"\1", token) for token in tokens]
    phrase = " ".join(collapsed)
    return (
        phrase in _ENGLISH_DIALOGUE_PHRASES
        or (len(collapsed) == 1 and collapsed[0] in _ENGLISH_SHORT_DIALOGUE)
    )


def _region_ocr_confidence(region: Region) -> float:
    weighted = 0.0
    total_weight = 0
    for span in region.spans:
        if span.ocr_confidence is None:
            continue
        weight = max(len((span.text or "").strip()), 1)
        weighted += min(max(float(span.ocr_confidence), 0.0), 1.0) * weight
        total_weight += weight
    return weighted / total_weight if total_weight else 0.0


def _ambient_evidence_ready(region: Region) -> bool:
    evidence = region.render.get("detection_evidence") or {}
    if not isinstance(evidence, dict):
        return False
    onnx = float(evidence.get("onnx", 0.0) or 0.0)
    easyocr = float(evidence.get("easyocr", 0.0) or 0.0)
    paddleocr = float(evidence.get("paddleocr", 0.0) or 0.0)
    secondary_ocr = max(easyocr, paddleocr)
    ocr = _region_ocr_confidence(region)
    return (
        onnx >= 0.70 and ocr >= 0.60
    ) or (
        onnx >= 0.55 and secondary_ocr >= 0.75
    )


def classify_recognized_regions(
    image: np.ndarray,
    regions: list[Region],
    source_lang: str = "ja",
) -> list[Region]:
    """Classify English free text after OCR, before destructive processing.

    Geometry alone is not allowed to turn a multi-word sentence into SFX.
    Conversely, an uncertain short free-text region is retained for review
    rather than being automatically inpainted.
    """

    if source_lang.strip().lower() not in {"en", "eng", "english"}:
        return regions
    english_profile = str(
        load().get("text_detection", {}).get("english_profile", "quality")
    ).strip().lower()
    if english_profile != "quality":
        return regions
    if image.ndim < 2:
        raise ValueError("classify_recognized_regions expects a page image")

    page_height, page_width = image.shape[:2]
    classified: list[Region] = []
    for region in regions:
        if region.type not in {"ambient", "dialogue", "sfx"} or not (region.source_text or "").strip():
            classified.append(region)
            continue

        prose_score, sfx_score = _english_role_scores(image, region)
        reasons = [
            reason
            for reason in region.review_reasons
            if reason != "ambient_sfx_ambiguous"
        ]
        render = dict(region.render)
        render["post_ocr_role_scores"] = {
            "ambient": round(prose_score, 4),
            "sfx": round(sfx_score, 4),
        }

        prose = prose_score >= 0.88 and prose_score > sfx_score
        ambient_ready = prose and _ambient_evidence_ready(region)
        render["post_ocr_classification"] = {
            "role": (
                "prose"
                if prose
                else "sfx"
                if sfx_score >= 0.78 and sfx_score > prose_score
                else "ambiguous"
            ),
            # Additive signal for the translation layer: semantically clear
            # prose may be translated for review even when destructive image
            # processing remains blocked by confidence/mask reasons.
            "clear_prose": bool(prose),
            "review_translation_candidate": bool(prose),
            "evidence_ready": bool(ambient_ready),
            "destructive_processing_ready": bool(
                ambient_ready
                and not [
                    reason
                    for reason in reasons
                    if reason != "low_confidence"
                ]
            ),
        }
        if region.type == "dialogue":
            # Bubble-owned text needs lexical/repetition evidence as well as
            # dense display geometry.  Generic short utterances such as "NO"
            # or "THANK YOU" must not lose their dialogue bubble.
            spoken_utterance = _looks_like_short_spoken_utterance(
                region.source_text or ""
            )
            if (
                sfx_score >= 0.90
                and sfx_score > prose_score
                and not spoken_utterance
            ):
                text_bbox = _region_text_bbox(region)
                result = replace(
                    region,
                    type="sfx",
                    bbox=text_bbox,
                    polygon=(
                        (text_bbox[0], text_bbox[1]),
                        (text_bbox[2], text_bbox[1]),
                        (text_bbox[2], text_bbox[3]),
                        (text_bbox[0], text_bbox[3]),
                    ),
                    render_polygon=(),
                    geometry_mask=None,
                    render_mask=None,
                    bubble_bbox=None,
                    geometry_verified=False,
                    processing_state="review" if reasons else "ready",
                    review_reasons=reasons,
                    render=render,
                )
            elif (
                sfx_score >= 0.78
                and sfx_score > prose_score
                and not spoken_utterance
            ):
                if "class_conflict" not in reasons:
                    reasons.append("class_conflict")
                result = replace(
                    region,
                    type="dialogue",
                    processing_state="review",
                    review_reasons=reasons,
                    render=render,
                )
            else:
                # Bubble ownership is useful evidence in its own right.  Keep
                # ordinary short dialogue unchanged; only a positive dense-SFX
                # decision is allowed to discard the bubble geometry.
                result = replace(
                    region,
                    type="dialogue",
                    processing_state="review" if reasons else "ready",
                    review_reasons=reasons,
                    render=render,
                )
        elif ambient_ready:
            # The post-OCR evidence gate supersedes the provisional aggregate
            # detector threshold.  Keep semantic/safety reasons, but clear the
            # detector-only low-confidence marker at the exact gate boundary.
            reasons = [reason for reason in reasons if reason != "low_confidence"]
            result = replace(
                region,
                type="ambient",
                render_polygon=(
                    region.render_polygon
                    or _expanded_bbox_polygon(region.bbox, page_width, page_height)
                ),
                geometry_verified=True,
                processing_state="review" if reasons else "ready",
                review_reasons=reasons,
                render=render,
            )
        elif prose:
            # The text is semantically clear prose, but the detector/OCR
            # evidence is not strong enough for destructive processing.
            # Keep the role unambiguous and expose the real gating reason.
            if "low_confidence" not in reasons:
                reasons.append("low_confidence")
            result = replace(
                region,
                type="ambient",
                render_polygon=(
                    region.render_polygon
                    or _expanded_bbox_polygon(region.bbox, page_width, page_height)
                ),
                render_mask=None,
                geometry_verified=True,
                processing_state="review",
                review_reasons=reasons,
                render=render,
            )
        elif sfx_score >= 0.78 and sfx_score > prose_score:
            result = replace(
                region,
                type="sfx",
                render_polygon=(),
                render_mask=None,
                geometry_verified=False,
                processing_state="review" if reasons else "ready",
                review_reasons=reasons,
                render=render,
            )
        else:
            if "ambient_sfx_ambiguous" not in reasons:
                reasons.append("ambient_sfx_ambiguous")
            result = replace(
                region,
                type="ambient",
                render_polygon=(
                    region.render_polygon
                    or _expanded_bbox_polygon(region.bbox, page_width, page_height)
                ),
                render_mask=None,
                geometry_verified=True,
                processing_state="review",
                review_reasons=reasons,
                render=render,
            )
        classified.append(result)
    return classified


def _get_easyocr_recognizer(source_lang: str):
    from pipeline.state import get_easyocr_reader

    # A detector-produced text box may still contain several dialogue lines.
    # EasyOCR's recognition-only mode cannot segment those lines (and its
    # ``readtext`` API still invokes detection), so detect lines again inside
    # the already-cropped text area.
    easyocr_language = (
        "en"
        if source_lang.strip().lower() in {"en", "eng", "english"}
        else source_lang
    )
    reader = get_easyocr_reader(easyocr_language, detector=True)

    def recognize(crop: Image.Image) -> OcrRecognition:
        lines = reader.readtext(np.array(crop), detail=1, paragraph=False)
        positioned: list[
            tuple[tuple[int, int, int, int], str, float | None, int]
        ] = []
        unpositioned: list[tuple[str, float | None, int]] = []
        for index, line in enumerate(lines or ()):
            if isinstance(line, str):
                text, confidence, bbox = line, None, None
            elif isinstance(line, (list, tuple)) and len(line) >= 3:
                text = str(line[1] or "")
                try:
                    confidence = float(line[2])
                except (TypeError, ValueError):
                    confidence = None
                try:
                    points = np.asarray(line[0], dtype=np.float32).reshape(-1, 2)
                    bbox = (
                        int(np.floor(points[:, 0].min())),
                        int(np.floor(points[:, 1].min())),
                        int(np.ceil(points[:, 0].max())),
                        int(np.ceil(points[:, 1].max())),
                    )
                except (TypeError, ValueError, IndexError):
                    bbox = None
            else:
                continue
            text = text.strip()
            if not text:
                continue
            if bbox is None:
                unpositioned.append((text, confidence, index))
            else:
                positioned.append((bbox, text, confidence, index))

        ordered: list[tuple[str, float | None]] = []
        if positioned:
            remaining = list(positioned)
            for box in _horizontal_text_order(
                tuple(entry[0] for entry in positioned)
            ):
                matching_index = next(
                    index
                    for index, entry in enumerate(remaining)
                    if entry[0] == box
                )
                _box, text, confidence, _index = remaining.pop(matching_index)
                ordered.append((text, confidence))
        ordered.extend(
            (text, confidence)
            for text, confidence, _index in sorted(
                unpositioned,
                key=lambda entry: entry[2],
            )
        )

        parts: list[str] = []
        weighted_confidence = 0.0
        confidence_weight = 0
        for text, confidence in ordered:
            parts.append(text)
            if confidence is not None:
                weight = max(len(text), 1)
                weighted_confidence += min(max(confidence, 0.0), 1.0) * weight
                confidence_weight += weight
        return OcrRecognition(
            " ".join(parts),
            (
                weighted_confidence / confidence_weight
                if confidence_weight
                else None
            ),
            engine="easyocr",
            model=f"{easyocr_language}_g2",
            runtime="torch",
        )

    return recognize


def _ocr_error_message(exc: BaseException) -> str:
    detail = " ".join(str(exc).split())
    if len(detail) > 240:
        detail = f"{detail[:237]}..."
    return f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__


def _get_english_paddle_recognizer(settings: dict) -> object:
    """Return Paddle English OCR with exception-only EasyOCR fallback."""

    from pipeline.paddle_ocr import PaddleOcrError
    from pipeline.state import get_paddle_ocr_runtime

    detector_model = str(
        settings.get("detector_model", "PP-OCRv5_mobile_det")
    ).strip() or "PP-OCRv5_mobile_det"
    model = str(
        settings.get("recognizer_model", "en_PP-OCRv5_mobile_rec")
    ).strip() or "en_PP-OCRv5_mobile_rec"
    runtime_name = str(settings.get("runtime", "onnxruntime")).strip() or "onnxruntime"
    device = str(settings.get("device", "cpu")).strip() or "cpu"
    fallback_provider = str(settings.get("fallback_provider", "easyocr")).strip().lower()

    try:
        runtime = get_paddle_ocr_runtime(
            detector_model_name=detector_model,
            recognizer_model_name=model,
            engine=runtime_name,
            device=device,
        )
        initialization_error: str | None = None
    except PaddleOcrError as exc:
        runtime = None
        initialization_error = _ocr_error_message(exc)
        logger.exception("Could not initialize PaddleOCR English recognizer")

    fallback = None
    fallback_initialization_error: str | None = None

    def get_fallback():
        nonlocal fallback, fallback_initialization_error
        if fallback_provider != "easyocr":
            return None
        if fallback is None and fallback_initialization_error is None:
            try:
                fallback = _get_easyocr_recognizer("en")
            except Exception as exc:
                fallback_initialization_error = _ocr_error_message(exc)
                logger.exception("Could not initialize EasyOCR English fallback")
        return fallback

    def unavailable(reason: str) -> OcrRecognition:
        fallback_error = fallback_initialization_error
        if fallback_error:
            reason = f"{reason}; EasyOCR fallback failed: {fallback_error}"
        return OcrRecognition(
            "",
            None,
            engine="unavailable",
            model=model,
            runtime=runtime_name,
            fallback_reason=reason,
        )

    def run_fallback(crop: Image.Image, reason: str) -> OcrRecognition:
        fallback_recognizer = get_fallback()
        if fallback_recognizer is None:
            return unavailable(reason)
        try:
            value = _normalise_recognition(fallback_recognizer(crop))
        except Exception as exc:
            fallback_error = _ocr_error_message(exc)
            logger.exception("EasyOCR English fallback inference failed")
            return unavailable(f"{reason}; EasyOCR fallback failed: {fallback_error}")
        return replace(
            value,
            engine="easyocr",
            model=value.model or "en_g2",
            runtime=value.runtime or "torch",
            fallback_reason=reason,
        )

    def recognize(crop: Image.Image) -> OcrRecognition:
        if runtime is None:
            return run_fallback(
                crop,
                f"PaddleOCR initialization failed: {initialization_error or 'unknown error'}",
            )
        try:
            value = _normalise_recognition(runtime.recognize(crop))
        except PaddleOcrError as exc:
            reason = f"PaddleOCR inference failed: {_ocr_error_message(exc)}"
            logger.exception("PaddleOCR English recognition failed; trying EasyOCR")
            return run_fallback(crop, reason)
        # An empty/low-confidence Paddle result is authoritative.  Falling
        # back here would silently reintroduce the English omissions that this
        # provider migration is intended to expose for review.
        return replace(
            value,
            engine="paddleocr",
            model=model,
            runtime=runtime_name,
        )

    return recognize


def _get_recognizer(source_lang: str):
    language = source_lang.strip().lower()
    if language == "ja":
        return get_ocr_model()
    if language in {"en", "eng", "english"}:
        settings = load().get("ocr", {}).get("english", {})
        provider = str(settings.get("provider", "paddleocr")).strip().lower()
        if provider == "easyocr":
            return _get_easyocr_recognizer("en")
        if provider != "paddleocr":
            raise ValueError(f"Unsupported English OCR provider: {provider!r}")
        return _get_english_paddle_recognizer(settings)
    return _get_easyocr_recognizer(language)


def _japanese_vertical_order(
    boxes: tuple[tuple[int, int, int, int], ...],
) -> tuple[tuple[int, int, int, int], ...]:
    """Order vertical manga columns right-to-left, then top-to-bottom."""

    if len(boxes) < 2:
        return boxes
    widths = [max(1, box[2] - box[0]) for box in boxes]
    median_width = float(np.median(widths))
    columns: list[list[tuple[int, int, int, int]]] = []
    column_bounds: list[tuple[int, int]] = []
    for box in sorted(boxes, key=lambda item: -((item[0] + item[2]) / 2.0)):
        center_x = (box[0] + box[2]) / 2.0
        matches: list[tuple[float, int]] = []
        for index, (left, right) in enumerate(column_bounds):
            overlap = max(0, min(right, box[2]) - max(left, box[0]))
            min_width = max(1, min(right - left, box[2] - box[0]))
            column_center = (left + right) / 2.0
            if overlap / min_width >= 0.25 or abs(center_x - column_center) <= median_width * 0.60:
                matches.append((abs(center_x - column_center), index))
        if not matches:
            columns.append([box])
            column_bounds.append((box[0], box[2]))
            continue
        _, index = min(matches)
        columns[index].append(box)
        column_bounds[index] = (
            min(column_bounds[index][0], box[0]),
            max(column_bounds[index][1], box[2]),
        )

    ordered_columns = sorted(
        zip(column_bounds, columns),
        key=lambda item: -item[0][1],
    )
    return tuple(
        box
        for _bound, column in ordered_columns
        for box in sorted(column, key=lambda item: (item[1], -item[0]))
    )


def _horizontal_text_order(
    boxes: tuple[tuple[int, int, int, int], ...],
) -> tuple[tuple[int, int, int, int], ...]:
    """Order horizontal text rows top-to-bottom and left-to-right."""
    if len(boxes) < 2:
        return boxes
    heights = [max(1, box[3] - box[1]) for box in boxes]
    row_tolerance = max(4.0, float(np.median(heights)) * 0.50)
    rows: list[list[tuple[int, int, int, int]]] = []
    row_centers: list[float] = []
    for box in sorted(boxes, key=lambda item: ((item[1] + item[3]) / 2.0, item[0])):
        center_y = (box[1] + box[3]) / 2.0
        matches = [
            (abs(center_y - row_center), index)
            for index, row_center in enumerate(row_centers)
            if abs(center_y - row_center) <= row_tolerance
        ]
        if not matches:
            rows.append([box])
            row_centers.append(center_y)
            continue
        _, index = min(matches)
        rows[index].append(box)
        row_centers[index] = sum(
            (item[1] + item[3]) / 2.0 for item in rows[index]
        ) / len(rows[index])
    ordered_rows = sorted(zip(row_centers, rows), key=lambda item: item[0])
    return tuple(
        box
        for _center, row in ordered_rows
        for box in sorted(row, key=lambda item: (item[0], item[1]))
    )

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
    # Avoid loading MangaOCR/EasyOCR for pages where the detector found no
    # text boxes.  The recognizer is initialized on the first usable region.
    ocr = recognizer

    with Image.open(image_path) as image:
        pil_img = image.convert("RGB")
        recognized = []
        for region in regions:
            boxes = region.text_boxes
            if not boxes and bool(region.render.get("allow_bbox_ocr", False)):
                boxes = (region.bbox,)
            if not boxes:
                recognized.append(replace(region, source_text=""))
                continue
            if ocr is None:
                ocr = _get_recognizer(source_lang)
            if source_lang == "ja":
                boxes = _japanese_vertical_order(boxes)
            else:
                boxes = _horizontal_text_order(boxes)
            parts = []
            spans = []
            recognitions: list[OcrRecognition] = []
            for span_index, (x1, y1, x2, y2) in enumerate(boxes, start=1):
                crop = pil_img.crop((x1, y1, x2, y2))
                recognition = _normalise_recognition(ocr(crop))
                recognitions.append(recognition)
                part = recognition.text.strip()
                spans.append(
                    TextSpan(
                        id=f"{region.id}:span:{span_index:03d}",
                        bbox=(x1, y1, x2, y2),
                        text=part,
                        confidence=region.confidence,
                        ocr_confidence=recognition.confidence,
                        reading_order=span_index,
                    )
                )
                if part:
                    parts.append(part)
            text = ("" if source_lang == "ja" else " ").join(parts)
            render = dict(region.render)
            engines = tuple(dict.fromkeys(
                recognition.engine
                for recognition in recognitions
                if recognition.engine
            ))
            models = tuple(dict.fromkeys(
                recognition.model
                for recognition in recognitions
                if recognition.model
            ))
            runtimes = tuple(dict.fromkeys(
                recognition.runtime
                for recognition in recognitions
                if recognition.runtime
            ))
            fallback_reasons = tuple(dict.fromkeys(
                recognition.fallback_reason
                for recognition in recognitions
                if recognition.fallback_reason
            ))
            if engines or models or runtimes or fallback_reasons:
                render["ocr"] = {
                    "engine": engines[0] if len(engines) == 1 else "mixed",
                    "model": models[0] if len(models) == 1 else list(models),
                    "runtime": runtimes[0] if len(runtimes) == 1 else list(runtimes),
                    "language": source_lang,
                }
                if fallback_reasons:
                    render["ocr"]["fallback_reason"] = "; ".join(fallback_reasons)
            result = replace(
                region,
                source_text=text,
                spans=tuple(spans),
                review_reasons=list(region.review_reasons),
                render=render,
            )
            if fallback_reasons:
                result.add_review_reason("ocr_fallback")
            if not text:
                result.add_review_reason("ocr_empty")
            recognized.append(result)

    return recognized
