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
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from pipeline.models import Region, TextSpan
from pipeline.state import get_ocr_model
from pipeline.text_normalization import canonicalize_decorative_symbols
from pipeline import config as _config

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


def _bbox_area(bbox: tuple[int, int, int, int]) -> int:
    return max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1])


def _axis_overlap_ratio(
    left: tuple[int, int, int, int],
    right: tuple[int, int, int, int],
    *,
    vertical: bool,
) -> float:
    left_start, left_end = (left[0], left[2]) if vertical else (left[1], left[3])
    right_start, right_end = (
        (right[0], right[2]) if vertical else (right[1], right[3])
    )
    overlap = max(0, min(left_end, right_end) - max(left_start, right_start))
    return overlap / max(1, min(left_end - left_start, right_end - right_start))


def _axis_center_distance(
    left: tuple[int, int, int, int],
    right: tuple[int, int, int, int],
    *,
    vertical: bool,
) -> float:
    if vertical:
        return abs((left[0] + left[2] - right[0] - right[2]) / 2.0)
    return abs((left[1] + left[3] - right[1] - right[3]) / 2.0)


def _axis_size(
    bbox: tuple[int, int, int, int],
    *,
    vertical: bool,
) -> int:
    return max(1, bbox[2] - bbox[0] if vertical else bbox[3] - bbox[1])


def _decoration_like_span_text(value: str) -> bool:
    """Conservatively reject prose/ruby from geometry-only decoration rules."""

    text = canonicalize_decorative_symbols(value).strip()
    if not text:
        return True
    if len(text) > 2:
        return False
    return all(
        char in {"\u2606", "\u2661"}
        or unicodedata.category(char).startswith(("P", "S"))
        for char in text
    )


def _span_decoration_candidates(
    region: Region,
    source_lang: str,
) -> tuple[list[TextSpan], list[dict[str, object]]]:
    """Split only detector-owned child spans with strong decoration geometry.

    The OCR adapter has no character-level geometry inside one coarse span, so
    this function never invents substring boxes.  A candidate must be a
    compact symbol/punctuation span, unusually small versus the main text,
    and outside every main row/vertical lane.
    """

    spans = list(region.spans or ())
    if len(spans) < 2:
        return spans, []
    areas = [_bbox_area(span.bbox) for span in spans]
    largest_area = max(areas, default=0)
    if largest_area <= 0:
        return spans, []
    largest_index = max(range(len(spans)), key=areas.__getitem__)
    largest_box = spans[largest_index].bbox
    largest_width = max(1, largest_box[2] - largest_box[0])
    largest_height = max(1, largest_box[3] - largest_box[1])
    if largest_height >= largest_width * 1.35:
        vertical = True
    elif largest_width >= largest_height * 1.35:
        vertical = False
    else:
        vertical = source_lang.strip().lower() in {"ja", "jpn", "japanese"}

    main_indices = [
        index for index, area in enumerate(areas) if area >= largest_area * 0.35
    ]
    excluded: set[int] = set()
    decorations: list[dict[str, object]] = []
    for index, span in enumerate(spans):
        if index in main_indices:
            continue
        width = max(1, span.bbox[2] - span.bbox[0])
        height = max(1, span.bbox[3] - span.bbox[1])
        compactness = max(width, height) / max(1, min(width, height))
        if (
            areas[index] > largest_area * 0.24
            or compactness > 2.20
            or not _decoration_like_span_text(span.text)
        ):
            continue

        lane_aligned = False
        for main_index in main_indices:
            main_box = spans[main_index].bbox
            overlap = _axis_overlap_ratio(
                span.bbox,
                main_box,
                vertical=vertical,
            )
            center_distance = _axis_center_distance(
                span.bbox,
                main_box,
                vertical=vertical,
            )
            lane_scale = max(
                _axis_size(span.bbox, vertical=vertical),
                _axis_size(main_box, vertical=vertical),
            )
            if overlap >= 0.30 or center_distance <= lane_scale * 0.55:
                lane_aligned = True
                break
        if lane_aligned:
            # Terminal ☆/♡ punctuation in the same row/vertical column is part
            # of the dialogue, even when its detector box is much smaller.
            continue

        excluded.add(index)
        decorations.append(
            {
                "id": f"{region.id}:decoration:{len(decorations) + 1:03d}",
                "source_span_id": span.id,
                "bbox": list(span.bbox),
                "source_text": span.text,
                "classification": "ambient_decoration",
                "reason": "isolated_small_off_lane_span",
                "origin": "detector_span",
                "preserve_source_pixels": True,
                "excluded_from_ocr": True,
                "excluded_from_inpaint": True,
            }
        )
    return [span for index, span in enumerate(spans) if index not in excluded], decorations


def _rectangle_gap(
    left: tuple[int, int, int, int],
    right: tuple[int, int, int, int],
) -> float:
    horizontal = max(left[0] - right[2], right[0] - left[2], 0)
    vertical = max(left[1] - right[3], right[1] - left[3], 0)
    return float(np.hypot(horizontal, vertical))


def _component_decoration_candidates(
    image: np.ndarray,
    region: Region,
) -> list[dict[str, object]]:
    """Find only tiny detached corner components in a coarse OCR box.

    This narrow fallback protects structural/art fragments accidentally
    included by a coarse detector without pretending to know which OCR
    substring they produced.  It is intentionally limited to high-key manga
    text boxes and components touching two orthogonal detector boundaries.
    """

    if image.ndim < 2:
        return []
    page_height, page_width = image.shape[:2]
    decorations: list[dict[str, object]] = []
    for text_box_index, text_box in enumerate(region.text_boxes or (), start=1):
        x1 = max(0, min(int(text_box[0]), page_width))
        y1 = max(0, min(int(text_box[1]), page_height))
        x2 = max(0, min(int(text_box[2]), page_width))
        y2 = max(0, min(int(text_box[3]), page_height))
        if x2 - x1 < 12 or y2 - y1 < 12:
            continue
        crop = image[y1:y2, x1:x2]
        gray = (
            cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            if crop.ndim == 3
            else np.asarray(crop)
        )
        # Restrict this fallback to dark ink on a substantially white manga
        # background.  Display lettering on artwork needs polarity-aware
        # segmentation and must not be classified from this coarse geometry.
        if not gray.size or float(np.median(gray)) < 220.0:
            continue
        ink = np.where(gray < 180, 255, 0).astype(np.uint8)
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
            ink,
            connectivity=8,
        )
        components: list[tuple[int, int, int, int, int]] = []
        for label in range(1, count):
            left = int(stats[label, cv2.CC_STAT_LEFT])
            top = int(stats[label, cv2.CC_STAT_TOP])
            width = int(stats[label, cv2.CC_STAT_WIDTH])
            height = int(stats[label, cv2.CC_STAT_HEIGHT])
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area >= 3:
                components.append((left, top, width, height, area))
        if len(components) < 3:
            continue
        ranked = sorted(components, key=lambda item: item[4], reverse=True)
        reference = ranked[: max(2, (len(ranked) + 1) // 2)]
        reference_area = float(np.median([item[4] for item in reference]))
        reference_short_side = float(
            np.median([min(item[2], item[3]) for item in reference])
        )
        if reference_area <= 0 or reference_short_side <= 0:
            continue
        reference_boxes = [
            (item[0], item[1], item[0] + item[2], item[1] + item[3])
            for item in reference
        ]
        crop_height, crop_width = gray.shape[:2]
        for left, top, width, height, area in components:
            touches_horizontal_edge = left <= 1 or left + width >= crop_width - 1
            touches_vertical_edge = top <= 1 or top + height >= crop_height - 1
            short_side = min(width, height)
            aspect = max(width, height) / max(1, short_side)
            local_box = (left, top, left + width, top + height)
            detached = min(
                (
                    _rectangle_gap(local_box, reference_box)
                    for reference_box in reference_boxes
                    if reference_box != local_box
                ),
                default=0.0,
            )
            if not (
                touches_horizontal_edge
                and touches_vertical_edge
                and area <= reference_area * 0.30
                and short_side <= reference_short_side * 0.45
                and aspect >= 2.25
                and detached >= max(3.0, reference_short_side * 0.35)
            ):
                continue
            bbox = (x1 + left, y1 + top, x1 + left + width, y1 + top + height)
            decorations.append(
                {
                    "id": f"{region.id}:decoration:component:{len(decorations) + 1:03d}",
                    "source_span_id": None,
                    "bbox": list(bbox),
                    "source_text": "",
                    "classification": "ambient_decoration",
                    "reason": "isolated_small_corner_component_off_lane",
                    "origin": "connected_component",
                    "text_box_index": text_box_index,
                    "preserve_source_pixels": True,
                    # Coarse OCR provides no character-to-component mapping.
                    "excluded_from_ocr": False,
                    "ocr_exclusion": "not_feasible_for_coarse_span",
                    "excluded_from_inpaint": True,
                }
            )
    return decorations


def _classify_preserved_decorations(
    image: np.ndarray,
    region: Region,
    source_lang: str,
) -> Region:
    retained_spans, span_decorations = _span_decoration_candidates(
        region,
        source_lang,
    )
    component_decorations = _component_decoration_candidates(image, region)
    decorations = [*span_decorations, *component_decorations]
    if not decorations:
        return region

    render = dict(region.render)
    existing = [
        dict(item)
        for item in (render.get("preserved_decorations") or ())
        if isinstance(item, dict)
    ]
    seen = {
        (
            tuple(item.get("bbox") or ()),
            str(item.get("source_span_id") or ""),
            str(item.get("origin") or ""),
        )
        for item in existing
    }
    for item in decorations:
        key = (
            tuple(item.get("bbox") or ()),
            str(item.get("source_span_id") or ""),
            str(item.get("origin") or ""),
        )
        if key not in seen:
            existing.append(item)
            seen.add(key)
    render["preserved_decorations"] = existing

    exclusion_boxes = [
        list(box)
        for box in (render.get("decoration_exclusion_boxes") or ())
        if isinstance(box, (list, tuple)) and len(box) == 4
    ]
    exclusion_keys = {tuple(box) for box in exclusion_boxes}
    for item in existing:
        bbox = item.get("bbox")
        if (
            item.get("excluded_from_inpaint") is True
            and isinstance(bbox, (list, tuple))
            and len(bbox) == 4
            and tuple(bbox) not in exclusion_keys
        ):
            exclusion_boxes.append(list(bbox))
            exclusion_keys.add(tuple(bbox))
    render["decoration_exclusion_boxes"] = exclusion_boxes
    obstacle_boxes = [
        list(box)
        for box in (render.get("obstacle_boxes") or ())
        if isinstance(box, (list, tuple)) and len(box) == 4
    ]
    obstacle_keys = {tuple(box) for box in obstacle_boxes}
    for box in exclusion_boxes:
        if tuple(box) not in obstacle_keys:
            obstacle_boxes.append(list(box))
            obstacle_keys.add(tuple(box))
    # ``obstacle_boxes`` is the renderer's existing protected-art contract.
    # The dedicated exclusion list independently tells destructive mask
    # builders that these pixels must never be inpainted.
    render["obstacle_boxes"] = obstacle_boxes
    render["post_ocr_decoration_classification"] = {
        "policy": "isolated_small_off_lane_v1",
        "preserved_count": len(existing),
        "ocr_excluded_span_count": sum(
            item.get("excluded_from_ocr") is True for item in existing
        ),
        "inpaint_exclusion_count": len(exclusion_boxes),
    }

    retained_ids = {span.id for span in retained_spans}
    spans_changed = len(retained_spans) != len(region.spans or ())
    if not spans_changed:
        return replace(region, render=render)
    joiner = (
        ""
        if source_lang.strip().lower() in {"ja", "jpn", "japanese"}
        else " "
    )
    source_text = joiner.join(
        span.text.strip()
        for span in retained_spans
        if span.id in retained_ids and span.text.strip()
    )
    return replace(
        region,
        spans=tuple(retained_spans),
        text_boxes=tuple(span.bbox for span in retained_spans),
        source_text=source_text,
        render=render,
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

    regions = [
        _classify_preserved_decorations(image, region, source_lang)
        for region in regions
    ]
    if source_lang.strip().lower() not in {"en", "eng", "english"}:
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
    language = source_lang.strip().lower()
    language_map = {
        "en": ("en", "english_g2"),
        "eng": ("en", "english_g2"),
        "english": ("en", "english_g2"),
        "ko": ("ko", "korean_g2"),
        "kor": ("ko", "korean_g2"),
        "korean": ("ko", "korean_g2"),
        "zh": ("zh", "zh_sim_g2"),
        "ch_sim": ("zh", "zh_sim_g2"),
        "chinese": ("zh", "zh_sim_g2"),
    }
    try:
        easyocr_language, model_name = language_map[language]
    except KeyError as exc:
        raise ValueError(f"Unsupported EasyOCR source language: {source_lang!r}") from exc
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
            model=model_name,
            runtime="torch",
        )

    return recognize


_CJK_CHAR = r"[\u4e00-\u9fff\u3040-\u30ff\u3400-\u4dbf\uac00-\ud7af]"
_CJK_SPACE = re.compile(f"({_CJK_CHAR})\\s+({_CJK_CHAR})")


def _normalize_hayai_text(value: str) -> str:
    """NFKC + strip whitespace between CJK characters (Hayai model-card policy)."""
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = re.sub(r"[\r\n\t]+", " ", text)
    # Overlapping CJK pairs need repeated passes ("こ ん に" is not one match).
    while _CJK_SPACE.search(text):
        text = _CJK_SPACE.sub(r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


def _get_hayai_recognizer():
    """Build a crop recognizer backed by the Hayai OCR VLM."""
    from pipeline.state import get_hayai_model

    model, tokenizer, processor, device = get_hayai_model()

    def recognize(crop: Image.Image) -> OcrRecognition:
        import torch

        inputs = processor(images=[crop], max_num_patches=384, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        generate_kwargs = dict(
            pixel_values=inputs["pixel_values"],
            pixel_attention_mask=inputs["pixel_attention_mask"],
            spatial_shapes=inputs["spatial_shapes"],
            tokenizer=tokenizer,
            max_new_tokens=128,
            repetition_penalty=1.0,
        )
        if device == "cuda":
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                texts = model.generate(**generate_kwargs)
        else:
            with torch.no_grad():
                texts = model.generate(**generate_kwargs)
        return OcrRecognition(
            _normalize_hayai_text(texts[0]),
            None,
            engine="hayai",
            model="hayai-ocr-v2.5-nova",
            runtime="torch",
        )

    return recognize


def _get_auto_recognizer(source_lang: str):
    language = source_lang.strip().lower()
    if language == "ja":
        return get_ocr_model()
    return _get_easyocr_recognizer(language)


def _get_recognizer(source_lang: str):
    language = source_lang.strip().lower()
    engine = str((_config.load().get("ocr") or {}).get("engine", "auto"))
    if engine == "hayai":
        try:
            return _get_hayai_recognizer()
        except Exception as exc:
            logger.warning(
                "Hayai OCR unavailable (%s) — falling back to the auto engine.", exc
            )
            fallback = _get_auto_recognizer(source_lang)

            def recognize_with_fallback(crop: Image.Image) -> OcrRecognition:
                recognition = _normalise_recognition(fallback(crop))
                return replace(
                    recognition,
                    fallback_reason=(
                        recognition.fallback_reason or "hayai_unavailable"
                    ),
                )

            return recognize_with_fallback
    if engine == "easyocr":
        return _get_easyocr_recognizer(language)
    return _get_auto_recognizer(source_lang)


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


def _is_real_manga_ocr(ocr) -> bool:
    return (
        type(ocr).__name__ == "MangaOcr"
        and hasattr(ocr, "model")
        and hasattr(ocr, "feature_extractor")
        and hasattr(ocr, "tokenizer")
    )


def _recognize_manga_ocr_batch(
    ocr,
    crops: list[Image.Image],
    batch_size: int = 16,
) -> list[str]:
    import torch
    from manga_ocr.ocr import post_process

    results: list[str] = []
    device = ocr.model.device
    use_fp16 = getattr(device, "type", "") == "cuda"
    rgb_crops = [crop.convert("L").convert("RGB") for crop in crops]
    for start in range(0, len(rgb_crops), batch_size):
        chunk = rgb_crops[start:start + batch_size]
        pixel_values = ocr.feature_extractor(chunk, return_tensors="pt").pixel_values.to(device)
        if use_fp16:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                ids = ocr.model.generate(pixel_values, max_length=300)
        else:
            with torch.no_grad():
                ids = ocr.model.generate(pixel_values, max_length=300)
        texts = ocr.tokenizer.batch_decode(ids.cpu(), skip_special_tokens=True)
        results.extend(post_process(text) for text in texts)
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
        prepared: list[tuple[Region, tuple[tuple[int, int, int, int], ...], list[Image.Image]]] = []
        all_crops: list[Image.Image] = []
        for region in regions:
            boxes = region.text_boxes
            if not boxes and bool(region.render.get("allow_bbox_ocr", False)):
                boxes = (region.bbox,)
            if not boxes:
                prepared.append((region, (), []))
                continue
            if ocr is None:
                ocr = _get_recognizer(source_lang)
            if source_lang == "ja":
                boxes = _japanese_vertical_order(boxes)
            else:
                boxes = _horizontal_text_order(boxes)
            crops = [pil_img.crop((x1, y1, x2, y2)) for x1, y1, x2, y2 in boxes]
            prepared.append((region, boxes, crops))
            all_crops.extend(crops)

        batch_recognitions: list[OcrRecognition] | None = None
        if ocr is not None and all_crops and _is_real_manga_ocr(ocr):
            try:
                batch_texts = _recognize_manga_ocr_batch(ocr, all_crops)
                if len(batch_texts) == len(all_crops):
                    batch_recognitions = [
                        _normalise_recognition(text) for text in batch_texts
                    ]
            except Exception as exc:
                logger.warning(
                    "Batched MangaOCR failed (%s) — falling back to per-crop OCR.",
                    exc,
                )

        recognized = []
        crop_offset = 0
        for region, boxes, crops in prepared:
            if not boxes:
                recognized.append(replace(region, source_text=""))
                continue
            parts = []
            spans = []
            recognitions: list[OcrRecognition] = []
            symbol_normalizations: list[dict[str, str]] = []
            for span_index, ((x1, y1, x2, y2), crop) in enumerate(zip(boxes, crops), start=1):
                if batch_recognitions is not None:
                    recognition = batch_recognitions[crop_offset]
                else:
                    recognition = _normalise_recognition(ocr(crop))
                crop_offset += 1
                recognitions.append(recognition)
                raw_part = recognition.text.strip()
                part = canonicalize_decorative_symbols(raw_part)
                span_id = f"{region.id}:span:{span_index:03d}"
                if part != raw_part:
                    symbol_normalizations.append(
                        {
                            "span_id": span_id,
                            "raw": raw_part,
                            "canonical": part,
                        }
                    )
                spans.append(
                    TextSpan(
                        id=span_id,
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
            ocr_diagnostics = dict(render.get("ocr") or {})
            if engines or models or runtimes or fallback_reasons:
                ocr_diagnostics.update(
                    {
                        "engine": engines[0] if len(engines) == 1 else "mixed",
                        "model": models[0] if len(models) == 1 else list(models),
                        "runtime": runtimes[0] if len(runtimes) == 1 else list(runtimes),
                        "language": source_lang,
                    }
                )
                if fallback_reasons:
                    ocr_diagnostics["fallback_reason"] = "; ".join(fallback_reasons)
            if symbol_normalizations:
                ocr_diagnostics["symbol_normalization"] = {
                    "policy": "canonical_star_heart_v1",
                    "changes": symbol_normalizations,
                }
            if ocr_diagnostics:
                render["ocr"] = ocr_diagnostics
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
