from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from pipeline.bubble_segmentation import (
    BubbleSegment,
    partition_overlapping_render_zones,
    refine_bubble_geometry,
    region_geometry_mask,
    safe_render_mask,
    safe_render_polygon,
    segment_bubbles,
)
from pipeline.config import load
from pipeline.mask_codec import encode_mask
from pipeline.models import BBox, Region, TextSpan
from pipeline.text_detection import (
    DetectedTextBlock,
    DetectionBox,
    EasyOcrTextDetector,
    PageDetections,
    TextDetector,
    create_text_detector,
    fuse_page_detections,
)


def _clamp_bbox(bbox: BBox, width: int, height: int) -> BBox:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(int(x1), width))
    y1 = max(0, min(int(y1), height))
    x2 = max(0, min(int(x2), width))
    y2 = max(0, min(int(y2), height))
    return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))


def _bbox_polygon(bbox: BBox) -> tuple[tuple[int, int], ...]:
    x1, y1, x2, y2 = bbox
    return ((x1, y1), (x2, y1), (x2, y2), (x1, y2))


def _rect_mask(width: int, height: int, bbox: BBox) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    x1, y1, x2, y2 = bbox
    cv2.rectangle(
        mask,
        (x1, y1),
        (max(x1, x2 - 1), max(y1, y2 - 1)),
        255,
        thickness=-1,
    )
    return mask


def _inset_rect_polygon(bbox: BBox, inset: int = 6) -> tuple[tuple[int, int], ...]:
    x1, y1, x2, y2 = bbox
    if x2 - x1 <= inset * 2 or y2 - y1 <= inset * 2:
        return _bbox_polygon(bbox)
    return _bbox_polygon((x1 + inset, y1 + inset, x2 - inset, y2 - inset))


def _expand_rect_polygon(
    bbox: BBox,
    width: int,
    height: int,
    padding: int = 6,
) -> tuple[tuple[int, int], ...]:
    x1, y1, x2, y2 = bbox
    return _bbox_polygon((
        max(0, x1 - padding),
        max(0, y1 - padding),
        min(width, x2 + padding),
        min(height, y2 + padding),
    ))


def _bbox_area(bbox: BBox) -> int:
    x1, y1, x2, y2 = bbox
    return max(0, x2 - x1) * max(0, y2 - y1)


def _merge_bbox(left: BBox, right: BBox) -> BBox:
    return (
        min(left[0], right[0]),
        min(left[1], right[1]),
        max(left[2], right[2]),
        max(left[3], right[3]),
    )


def _manga_reading_order_key(bbox: BBox) -> tuple[int, int]:
    return (bbox[1], -bbox[0])


def normalize_easyocr_boxes(raw) -> list[BBox]:
    if not raw:
        return []

    def _is_horizontal_box(item) -> bool:
        if not isinstance(item, (list, tuple)):
            return False
        return len(item) == 4 and not isinstance(item[0], (list, tuple))

    def _is_polygon_box(item) -> bool:
        if not isinstance(item, (list, tuple)):
            return False
        return bool(item) and isinstance(item[0], (list, tuple)) and len(item[0]) == 2

    if len(raw) == 1 and isinstance(raw[0], (list, tuple)) and raw[0]:
        first = raw[0][0]
        if _is_horizontal_box(first) or _is_polygon_box(first):
            raw = raw[0]

    boxes: list[BBox] = []
    for item in raw:
        if not item:
            continue
        if _is_horizontal_box(item):
            x1, x2, y1, y2 = item
            boxes.append((int(x1), int(y1), int(x2), int(y2)))
            continue

        if not _is_polygon_box(item):
            continue

        xs = [int(point[0]) for point in item]
        ys = [int(point[1]) for point in item]
        boxes.append((min(xs), min(ys), max(xs), max(ys)))
    return boxes


def _find_bubble_boxes(image: np.ndarray) -> list[BBox]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY)
    contours = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]

    height, width = image.shape[:2]
    image_area = width * height
    boxes: list[BBox] = []
    seen: set[BBox] = set()
    min_area = max(3500, int(image_area * 0.006))
    max_area = int(image_area * 0.45)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < min_area or area > max_area:
            continue
        if w < 40 or h < 40:
            continue

        aspect = max(w, h) / max(min(w, h), 1)
        if aspect > 3.6:
            continue

        contour_area = cv2.contourArea(contour)
        fill_ratio = contour_area / max(area, 1)
        if fill_ratio < 0.58:
            continue

        perimeter = cv2.arcLength(contour, closed=True)
        if perimeter <= 0:
            continue
        circularity = (4 * np.pi * contour_area) / (perimeter * perimeter)
        if circularity < 0.55:
            continue

        epsilon = 0.025 * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, closed=True)
        if len(approx) < 6:
            continue

        bbox = (x, y, x + w, y + h)
        if bbox in seen or any(_contains(existing, bbox) or _contains(bbox, existing) or _nearly_same_bbox(existing, bbox) for existing in boxes):
            continue
        seen.add(bbox)
        boxes.append(bbox)

    boxes.sort(key=_manga_reading_order_key)
    return boxes


def _contains(outer: BBox, inner: BBox) -> bool:
    ox1, oy1, ox2, oy2 = outer
    ix1, iy1, ix2, iy2 = inner
    return ox1 <= ix1 and oy1 <= iy1 and ox2 >= ix2 and oy2 >= iy2


def _intersection(left: BBox, right: BBox) -> BBox | None:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    if x1 >= x2 or y1 >= y2:
        return None
    return (x1, y1, x2, y2)


def _overlap_ratio(left: BBox, right: BBox) -> float:
    clipped = _intersection(left, right)
    if clipped is None:
        return 0.0
    return _bbox_area(clipped) / max(_bbox_area(right), 1)


def _bbox_iou(left: BBox, right: BBox) -> float:
    clipped = _intersection(left, right)
    if clipped is None:
        return 0.0
    intersection_area = _bbox_area(clipped)
    return intersection_area / max(_bbox_area(left) + _bbox_area(right) - intersection_area, 1)


def _mask_overlap_ratio(mask: np.ndarray, bbox: BBox) -> float:
    h, w = mask.shape[:2]
    clipped = _intersection((0, 0, w, h), bbox)
    if clipped is None:
        return 0.0
    x1, y1, x2, y2 = clipped
    return float(np.count_nonzero(mask[y1:y2, x1:x2]) / max(_bbox_area(bbox), 1))


def _external_border_dark_ratio(image: np.ndarray, mask: np.ndarray) -> float:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    contour = max(contours, key=cv2.contourArea)
    border = np.zeros(mask.shape, dtype=np.uint8)
    cv2.drawContours(border, [contour], -1, 255, thickness=3)
    pixels = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[border > 0]
    if not len(pixels):
        return 0.0
    return float(np.count_nonzero(pixels < 210) / len(pixels))


def _bubble_review_reasons(
    image: np.ndarray,
    segment: BubbleSegment,
    assigned_boxes: list[BBox],
) -> list[str]:
    height, width = image.shape[:2]
    image_area = max(width * height, 1)
    bubble_area = max(_bbox_area(segment.bbox), 1)
    reasons: list[str] = []
    if not assigned_boxes:
        reasons.append("missing_text_boxes")

    x1, y1, x2, y2 = segment.bbox
    touches = sum((x1 <= 1, y1 <= 1, x2 >= width - 1, y2 >= height - 1))
    text_area_ratio = sum(_bbox_area(box) for box in assigned_boxes) / bubble_area
    geometry_unverified = not segment.geometry_verified and (
        bubble_area / image_area > 0.25
        or touches >= 2
        or (bool(assigned_boxes) and not 0.01 <= text_area_ratio <= 0.72)
        or _external_border_dark_ratio(image, segment.mask) < 0.12
    )
    if geometry_unverified:
        reasons.append("bubble_unverified")
    return reasons


def _nearly_same_bbox(left: BBox, right: BBox, tolerance: int = 8) -> bool:
    return all(abs(a - b) <= tolerance for a, b in zip(left, right))


def _text_boxes_in_reading_order(boxes: tuple[BBox, ...]) -> tuple[BBox, ...]:
    return tuple(sorted(boxes, key=_manga_reading_order_key))


def _boxes_close_enough(left: BBox, right: BBox, gap: int) -> bool:
    lx1, ly1, lx2, ly2 = left
    rx1, ry1, rx2, ry2 = right
    horizontal_gap = max(rx1 - lx2, lx1 - rx2, 0)
    vertical_gap = max(ry1 - ly2, ly1 - ry2, 0)
    x_overlaps = lx1 <= rx2 and rx1 <= lx2
    y_overlaps = ly1 <= ry2 and ry1 <= ly2
    return (
        (x_overlaps and vertical_gap <= gap)
        or (y_overlaps and horizontal_gap <= gap)
        or (horizontal_gap <= gap and vertical_gap <= gap)
    )


def _cluster_ambient_boxes(boxes: list[BBox], width: int, height: int) -> list[tuple[BBox, tuple[BBox, ...]]]:
    if not boxes:
        return []

    gap = max(10, int(max(width, height) * 0.01))
    clusters: list[list[BBox]] = []
    cluster_bounds: list[BBox] = []

    for bbox in sorted(boxes, key=_manga_reading_order_key):
        matching_indexes = [
            index
            for index, bound in enumerate(cluster_bounds)
            if _boxes_close_enough(bound, bbox, gap)
        ]
        if not matching_indexes:
            clusters.append([bbox])
            cluster_bounds.append(bbox)
            continue

        first = matching_indexes[0]
        clusters[first].append(bbox)
        cluster_bounds[first] = _merge_bbox(cluster_bounds[first], bbox)
        for index in reversed(matching_indexes[1:]):
            clusters[first].extend(clusters.pop(index))
            cluster_bounds[first] = _merge_bbox(cluster_bounds[first], cluster_bounds.pop(index))

    image_area = width * height
    min_cluster_area = max(1200, int(image_area * 0.0007))
    kept: list[tuple[BBox, tuple[BBox, ...]]] = []
    for bound, cluster in zip(cluster_bounds, clusters):
        if _bbox_area(bound) < min_cluster_area:
            continue
        kept.append((bound, _text_boxes_in_reading_order(tuple(cluster))))

    kept.sort(key=lambda item: _manga_reading_order_key(item[0]))
    return kept


def _cluster_bubble_text_boxes(boxes: list[BBox], bubble_bbox: BBox) -> list[tuple[BBox, tuple[BBox, ...]]]:
    if not boxes:
        return []

    glyph_sizes = [max(1, min(box[2] - box[0], box[3] - box[1])) for box in boxes]
    glyph_size = int(np.median(glyph_sizes))
    # Keep grouping tied to character scale, not the size of a possibly merged
    # white bubble component.
    gap = max(6, min(18, int(glyph_size * 0.8)))
    clusters: list[list[BBox]] = []
    cluster_bounds: list[BBox] = []

    for bbox in sorted(boxes, key=_manga_reading_order_key):
        matching_indexes = [
            index
            for index, bound in enumerate(cluster_bounds)
            if _boxes_close_enough(bound, bbox, gap)
        ]
        if not matching_indexes:
            clusters.append([bbox])
            cluster_bounds.append(bbox)
            continue

        first = matching_indexes[0]
        clusters[first].append(bbox)
        cluster_bounds[first] = _merge_bbox(cluster_bounds[first], bbox)
        for index in reversed(matching_indexes[1:]):
            clusters[first].extend(clusters.pop(index))
            cluster_bounds[first] = _merge_bbox(cluster_bounds[first], cluster_bounds.pop(index))

    kept = [
        (bound, _text_boxes_in_reading_order(tuple(cluster)))
        for bound, cluster in zip(cluster_bounds, clusters)
    ]
    kept.sort(key=lambda item: _manga_reading_order_key(item[0]))
    return kept


def _is_vertical_text_cluster(bbox: BBox) -> bool:
    width = max(bbox[2] - bbox[0], 1)
    height = max(bbox[3] - bbox[1], 1)
    return height / width >= 2.0


def _ink_ratio(image: np.ndarray, bbox: BBox) -> float:
    x1, y1, x2, y2 = bbox
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(np.count_nonzero(gray < 120) / max(gray.size, 1))


def _looks_like_sfx(
    image: np.ndarray,
    bbox: BBox,
    text_boxes: tuple[BBox, ...] | list[BBox] = (),
) -> bool:
    height, width = image.shape[:2]
    image_area = max(width * height, 1)
    text_area_ratio = _bbox_area(bbox) / image_area
    box_w = max(bbox[2] - bbox[0], 1)
    box_h = max(bbox[3] - bbox[1], 1)
    aspect = max(box_w, box_h) / max(min(box_w, box_h), 1)
    if text_area_ratio >= 0.12:
        return True
    ink = _ink_ratio(image, bbox)
    if text_area_ratio >= 0.04 and aspect < 2.0 and ink >= 0.45:
        return True
    # This is deliberately only a provisional visual decision.  English prose
    # is reclassified after OCR, so ordinary multi-line narration must not be
    # excluded merely because the detector returned one large box.
    if 0.003 <= text_area_ratio <= 0.01 and aspect < 2.0 and ink >= 0.22:
        return True
    return False


def _looks_like_bubble_sfx(image: np.ndarray, bbox: BBox) -> bool:
    """Conservative SFX guard for a model result labelled text_bubble."""

    height, width = image.shape[:2]
    area_ratio = _bbox_area(bbox) / max(height * width, 1)
    box_width = max(bbox[2] - bbox[0], 1)
    box_height = max(bbox[3] - bbox[1], 1)
    aspect = max(box_width, box_height) / max(min(box_width, box_height), 1)
    ink = _ink_ratio(image, bbox)
    return (
        area_ratio >= 0.10
        or (area_ratio >= 0.05 and aspect >= 3.5 and ink >= 0.13)
    )


def _recover_white_bubble_bbox(image: np.ndarray, text_bbox: BBox) -> BBox | None:
    if not _is_vertical_text_cluster(text_bbox):
        return None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    white = np.where(gray >= 245, 255, 0).astype(np.uint8)
    kernel_size = max(9, min(31, int(max(text_bbox[2] - text_bbox[0], text_bbox[3] - text_bbox[1]) * 0.25)))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, kernel)

    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
    height, width = image.shape[:2]
    image_area = max(width * height, 1)
    tx1, ty1, tx2, ty2 = text_bbox
    best: BBox | None = None
    best_area = 0
    for label in range(1, component_count):
        x, y, w, h, area = stats[label]
        bbox = (int(x), int(y), int(x + w), int(y + h))
        bbox_area = _bbox_area(bbox)
        if bbox_area < max(_bbox_area(text_bbox) * 3, image_area * 0.01):
            continue
        if bbox_area > image_area * 0.60:
            continue
        if not _contains(bbox, text_bbox):
            continue
        if tx1 - x < 4 or ty1 - y < 4 or (x + w) - tx2 < 4 or (y + h) - ty2 < 4:
            continue
        fill_ratio = area / max(bbox_area, 1)
        if fill_ratio < 0.45:
            continue
        if bbox_area > best_area:
            best = bbox
            best_area = bbox_area

    return best


def _legacy_segments(image: np.ndarray, bubble_boxes: list[BBox]) -> list[BubbleSegment]:
    height, width = image.shape[:2]
    return [
        BubbleSegment(
            bbox=bubble_bbox,
            polygon=_bbox_polygon(bubble_bbox),
            mask=_rect_mask(width, height, bubble_bbox),
            geometry_verified=True,
        )
        for bubble_bbox in bubble_boxes
    ]


def _bbox_center(bbox: BBox) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def _containment_ratio(outer: BBox, inner: BBox) -> float:
    clipped = _intersection(outer, inner)
    if clipped is None:
        return 0.0
    return _bbox_area(clipped) / max(_bbox_area(inner), 1)


def _center_inside(outer: BBox, inner: BBox) -> bool:
    center_x, center_y = _bbox_center(inner)
    return (
        outer[0] <= center_x <= outer[2]
        and outer[1] <= center_y <= outer[3]
    )


def _center_distance(left: BBox, right: BBox) -> float:
    left_x, left_y = _bbox_center(left)
    right_x, right_y = _bbox_center(right)
    return float(np.hypot(left_x - right_x, left_y - right_y))


def _text_already_owned_by_bubble(
    text_boxes: tuple[BBox, ...],
    bubble_regions: list[Region],
    containment_threshold: float,
) -> bool:
    """True when one bubble Region already owns every one of *text_boxes*.

    The detector can report a single physical text box as both ``text_bubble``
    and ``text_free``.  Cross-class fusion collapses that pair, but it only
    runs for the English quality profile, so elsewhere the ``text_free`` twin
    survived into a second Region that drew the same sentence into the same
    bubble.  The same containment gate used to assign text to a bubble decides
    ownership here, so a box that was assigned is also the box that is dropped.
    """
    if not text_boxes:
        return False
    for region in bubble_regions:
        owner = region.bubble_bbox
        if region.type != "dialogue" or owner is None:
            continue
        if all(
            _containment_ratio(owner, box) >= containment_threshold
            and _center_inside(owner, box)
            for box in text_boxes
        ):
            return True
    return False


def _is_page_number_candidate(image: np.ndarray, bubble_bbox: BBox) -> bool:
    """Reject tiny corner/footline boxes commonly produced by page numbers."""

    height, width = image.shape[:2]
    image_area = max(width * height, 1)
    if _bbox_area(bubble_bbox) / image_area >= 0.02:
        return False
    x1, y1, x2, y2 = bubble_bbox
    near_bottom = y2 >= int(height * 0.97)
    near_side = x1 <= int(width * 0.03) or x2 >= int(width * 0.97)
    bottom_corner = y2 >= int(height * 0.92) and near_side
    return near_bottom or bottom_corner


def _combined_confidence(bubble_score: float, text_boxes: list[DetectionBox]) -> float:
    if not text_boxes:
        return float(bubble_score)
    return float((bubble_score + np.mean([box.score for box in text_boxes])) / 2.0)


def _detection_review_reasons(
    detections: tuple[DetectionBox, ...] | list[DetectionBox],
) -> list[str]:
    return list(
        dict.fromkeys(
            reason
            for detection in detections
            for reason in detection.review_reasons
        )
    )


def _detection_render_metadata(
    detections: tuple[DetectionBox, ...] | list[DetectionBox],
) -> dict[str, object]:
    sources = list(
        dict.fromkeys(
            source
            for detection in detections
            for source in detection.provenance
        )
    )
    evidence: dict[str, float] = {}
    for detection in detections:
        scored_sources = detection.evidence_scores or tuple(
            (source, detection.score) for source in detection.provenance
        )
        for source, score in scored_sources:
            if source.startswith("onnx"):
                engine = "onnx"
            elif source.startswith("paddleocr"):
                engine = "paddleocr"
            elif source.startswith("easyocr"):
                engine = "easyocr"
            else:
                engine = source
            evidence[engine] = max(evidence.get(engine, 0.0), float(score))
    metadata: dict[str, object] = {
        "detection_sources": sources,
        "detection_support": sum(detection.support_count for detection in detections),
        "detection_evidence": evidence,
    }
    detected_text = " ".join(
        dict.fromkeys(
            detection.text.strip()
            for detection in detections
            if detection.text and detection.text.strip()
        )
    )
    if detected_text:
        metadata["detection_text"] = detected_text
    return metadata


def _detection_text_boxes(
    detection: DetectionBox,
    width: int,
    height: int,
) -> tuple[BBox, ...]:
    """Return exact child glyph boxes, falling back to the semantic block."""

    boxes: list[BBox] = []
    for raw_box in detection.text_boxes or (detection.bbox,):
        box = _clamp_bbox(raw_box, width, height)
        if _bbox_area(box) > 0 and box not in boxes:
            boxes.append(box)
    return tuple(boxes)


def _overlap_over_smaller_bbox(left: BBox, right: BBox) -> float:
    clipped = _intersection(left, right)
    if clipped is None:
        return 0.0
    return _bbox_area(clipped) / max(min(_bbox_area(left), _bbox_area(right)), 1)


def _assign_text_to_raw_bubbles(
    bubbles: tuple[DetectionBox, ...] | list[DetectionBox],
    texts: tuple[DetectionBox, ...] | list[DetectionBox],
    containment_threshold: float,
    ambiguity_margin: float,
) -> tuple[dict[int, list[DetectionBox]], set[int], list[DetectionBox]]:
    """Assign each text once, before any duplicate bubble suppression."""

    assigned: dict[int, list[DetectionBox]] = {index: [] for index in range(len(bubbles))}
    ambiguous_owners: set[int] = set()
    unmatched: list[DetectionBox] = []
    for text in texts:
        candidates: list[tuple[float, float, float, int]] = []
        for index, bubble in enumerate(bubbles):
            containment = _containment_ratio(bubble.bbox, text.bbox)
            if containment < containment_threshold or not _center_inside(bubble.bbox, text.bbox):
                continue
            candidates.append(
                (containment, -_center_distance(bubble.bbox, text.bbox), bubble.score, index)
            )
        if not candidates:
            unmatched.append(text)
            continue
        candidates.sort(reverse=True)
        owner = candidates[0][3]
        assigned[owner].append(text)
        if (
            len(candidates) > 1
            and candidates[0][0] - candidates[1][0] < ambiguity_margin
        ):
            # Retain ambiguity on both original candidates.  If one is later
            # suppressed as a strong duplicate, the owner still carries the
            # review reason.
            ambiguous_owners.update((candidates[0][3], candidates[1][3]))
    return assigned, ambiguous_owners, unmatched


def _dedupe_raw_bubbles(
    bubbles: tuple[DetectionBox, ...] | list[DetectionBox],
    assigned: dict[int, list[DetectionBox]],
    iou_threshold: float,
    containment_threshold: float,
) -> list[int]:
    """Greedily suppress only strong duplicate boxes without unioning them."""

    ranked = sorted(
        range(len(bubbles)),
        key=lambda index: (bool(assigned.get(index)), bubbles[index].score),
        reverse=True,
    )
    kept: list[int] = []
    for candidate_index in ranked:
        candidate_texts = set(assigned.get(candidate_index, ()))
        duplicate = False
        for representative_index in kept:
            representative_texts = set(assigned.get(representative_index, ()))
            # Separate text owners are separate semantic regions even when
            # their balloon lobes overlap substantially.
            if (
                candidate_texts
                and representative_texts
                and candidate_texts != representative_texts
            ):
                continue
            candidate_bbox = bubbles[candidate_index].bbox
            representative_bbox = bubbles[representative_index].bbox
            if (
                _bbox_iou(candidate_bbox, representative_bbox) >= iou_threshold
                or _overlap_over_smaller_bbox(candidate_bbox, representative_bbox)
                >= containment_threshold
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate_index)
    return kept


def _polygon_mask(
    image_shape: tuple[int, ...],
    polygon: tuple[tuple[int, int], ...],
) -> np.ndarray:
    height, width = image_shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    if len(polygon) < 3:
        return mask
    points = np.asarray(polygon, dtype=np.int32).copy()
    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)
    cv2.fillPoly(mask, [points], 255)
    return mask


def _polygon_bounds(polygon: tuple[tuple[int, int], ...]) -> BBox:
    points = np.asarray(polygon, dtype=np.int32)
    return (
        int(np.min(points[:, 0])),
        int(np.min(points[:, 1])),
        int(np.max(points[:, 0])) + 1,
        int(np.max(points[:, 1])) + 1,
    )


def _mask_bounds(mask: np.ndarray) -> BBox | None:
    points = cv2.findNonZero(mask)
    if points is None:
        return None
    x, y, width, height = cv2.boundingRect(points)
    return (int(x), int(y), int(x + width), int(y + height))


def _same_physical_bubble(
    image: np.ndarray,
    left: Region,
    right: Region,
    *,
    min_overlap: float,
    max_separator_ink: float,
) -> bool:
    """Return true for two partial detections of one white speech bubble.

    Joint detectors sometimes emit one bubble box per vertical Japanese text
    column.  A real pair of touching balloons has a dark separator in the mask
    overlap; duplicate partial boxes from one balloon do not.  Source text
    rectangles are excluded from that separator measurement so legitimate
    glyph ink cannot block a merge.
    """

    if any(
        (
            region.type != "dialogue"
            or not region.geometry_verified
            or region.processing_state != "ready"
            or (
                region.geometry_mask is None
                and len(region.polygon) < 3
            )
            or not region.text_boxes
        )
        for region in (left, right)
    ):
        return False
    # Strongly overlapping detector boxes with distinct owners are treated as
    # two lobes/bubbles by the existing ownership safety contract.  The merge
    # targets offset partial-column detections whose raw boxes overlap only a
    # little even though their refined white masks share one bubble.
    if _bbox_iou(left.bbox, right.bbox) >= 0.35:
        return False

    left_mask = region_geometry_mask(image.shape, left)
    right_mask = region_geometry_mask(image.shape, right)
    if left_mask is None or right_mask is None:
        return False
    overlap = (left_mask > 0) & (right_mask > 0)
    overlap_area = int(np.count_nonzero(overlap))
    smaller_area = min(
        int(np.count_nonzero(left_mask)),
        int(np.count_nonzero(right_mask)),
    )
    if overlap_area / max(smaller_area, 1) < min_overlap:
        return False

    separator_sample = overlap.astype(np.uint8) * 255
    for region in (left, right):
        for x1, y1, x2, y2 in region.text_boxes:
            cv2.rectangle(
                separator_sample,
                (max(0, x1 - 6), max(0, y1 - 6)),
                (min(image.shape[1] - 1, x2 + 6), min(image.shape[0] - 1, y2 + 6)),
                0,
                thickness=-1,
            )
    sample_pixels = separator_sample > 0
    sample_count = int(np.count_nonzero(sample_pixels))
    if sample_count < 128:
        return False
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    separator_ink = int(np.count_nonzero(sample_pixels & (gray < 180)))
    return separator_ink / sample_count <= max_separator_ink


def _merge_dialogue_pair(
    image_shape: tuple[int, ...],
    left: Region,
    right: Region,
) -> Region:
    left_mask = region_geometry_mask(image_shape, left)
    right_mask = region_geometry_mask(image_shape, right)
    if left_mask is None or right_mask is None:
        raise ValueError("Cannot merge dialogue Regions without usable geometry masks")
    union_mask = np.maximum(left_mask, right_mask)
    union_render_mask = safe_render_mask(union_mask)
    polygon = safe_render_polygon(union_mask, inset=0)
    merged_bbox = _merge_bbox(left.bbox, right.bbox)
    merged_bubble_bbox = _merge_bbox(
        left.bubble_bbox or left.bbox,
        right.bubble_bbox or right.bbox,
    )
    text_boxes = _text_boxes_in_reading_order(
        tuple(left.text_boxes) + tuple(right.text_boxes)
    )
    span_by_box = {
        span.bbox: span for span in tuple(left.spans) + tuple(right.spans)
    }
    spans = tuple(
        TextSpan(
            id=span_by_box[box].id,
            bbox=box,
            text=span_by_box[box].text,
            confidence=span_by_box[box].confidence,
            reading_order=index,
        )
        for index, box in enumerate(text_boxes, start=1)
        if box in span_by_box
    )
    review_reasons = list(dict.fromkeys(left.review_reasons + right.review_reasons))
    return Region(
        id=left.id,
        numeric_id=left.numeric_id,
        type="dialogue",
        bbox=merged_bbox,
        polygon=polygon,
        render_polygon=safe_render_polygon(union_mask),
        geometry_mask=encode_mask(union_mask),
        render_mask=encode_mask(union_render_mask),
        text_boxes=text_boxes,
        spans=spans,
        layout_group_id=left.layout_group_id or right.layout_group_id,
        source_text=f"{left.source_text or ''}{right.source_text or ''}",
        confidence=float((left.confidence + right.confidence) / 2.0),
        reading_order=min(left.reading_order, right.reading_order),
        bubble_bbox=merged_bubble_bbox,
        geometry_verified=True,
        processing_state="review" if review_reasons else "ready",
        review_reasons=review_reasons,
        translations={**right.translations, **left.translations},
        translation_segments={
            language: list(left.translation_segments.get(language, ()))
            + list(right.translation_segments.get(language, ()))
            for language in set(left.translation_segments) | set(right.translation_segments)
        },
    )


def _merge_same_bubble_dialogue_regions(
    image: np.ndarray,
    regions: list[Region],
    *,
    min_overlap: float = 0.15,
    max_separator_ink: float = 0.02,
) -> list[Region]:
    """Merge conservative same-bubble partial detections before OCR."""

    merged = list(regions)
    changed = True
    while changed:
        changed = False
        for left_index, left in enumerate(merged):
            for right_index in range(left_index + 1, len(merged)):
                right = merged[right_index]
                if not _same_physical_bubble(
                    image,
                    left,
                    right,
                    min_overlap=min_overlap,
                    max_separator_ink=max_separator_ink,
                ):
                    continue
                merged[left_index] = _merge_dialogue_pair(
                    image.shape,
                    left,
                    right,
                )
                merged.pop(right_index)
                changed = True
                break
            if changed:
                break
    return merged


def _partition_overlapping_dialogue_render_zones(
    image_shape: tuple[int, ...],
    regions: list[Region],
) -> None:
    """Make touching dialogue render polygons disjoint without changing masks.

    Bubble ``polygon`` values continue to describe the independently refined
    inpaint masks.  Only ``render_polygon`` is partitioned, and an unusable
    result disables automatic processing for that Region.
    """

    eligible = [
        index
        for index, region in enumerate(regions)
        if (
            region.type == "dialogue"
            and bool(region.geometry_verified)
            and (
                region.geometry_mask is not None
                or len(region.polygon) >= 3
            )
            and bool(region.text_boxes)
        )
    ]
    if len(eligible) < 2:
        return
    masks = {
        index: region_geometry_mask(image_shape, regions[index])
        for index in eligible
    }
    eligible = [index for index in eligible if masks[index] is not None]
    if len(eligible) < 2:
        return
    bounds = {index: _mask_bounds(masks[index]) for index in eligible}
    eligible = [index for index in eligible if bounds[index] is not None]
    if len(eligible) < 2:
        return
    neighbours: dict[int, set[int]] = {index: set() for index in eligible}
    for position, left_index in enumerate(eligible):
        for right_index in eligible[position + 1 :]:
            if _intersection(bounds[left_index], bounds[right_index]) is None:
                continue
            if np.any((masks[left_index] > 0) & (masks[right_index] > 0)):
                neighbours[left_index].add(right_index)
                neighbours[right_index].add(left_index)

    visited: set[int] = set()
    for start in eligible:
        if start in visited or not neighbours[start]:
            continue
        component: list[int] = []
        frontier = [start]
        visited.add(start)
        while frontier:
            current = frontier.pop()
            component.append(current)
            for neighbour in neighbours[current]:
                if neighbour not in visited:
                    visited.add(neighbour)
                    frontier.append(neighbour)

        crop_x1 = min(bounds[index][0] for index in component)
        crop_y1 = min(bounds[index][1] for index in component)
        crop_x2 = max(bounds[index][2] for index in component)
        crop_y2 = max(bounds[index][3] for index in component)
        local_text_boxes = [
            [
                (
                    x1 - crop_x1,
                    y1 - crop_y1,
                    x2 - crop_x1,
                    y2 - crop_y1,
                )
                for x1, y1, x2, y2 in regions[index].text_boxes
            ]
            for index in component
        ]
        zones = partition_overlapping_render_zones(
            [
                masks[index][crop_y1:crop_y2, crop_x1:crop_x2]
                for index in component
            ],
            local_text_boxes,
        )
        for index, zone in zip(component, zones):
            region = regions[index]
            if zone.valid:
                full_render_mask = np.zeros(image_shape[:2], dtype=np.uint8)
                full_render_mask[crop_y1:crop_y2, crop_x1:crop_x2] = zone.render_mask
                region.render_mask = encode_mask(full_render_mask)
                region.render_polygon = tuple(
                    (x + crop_x1, y + crop_y1) for x, y in zone.polygon
                )
                continue
            region.render_polygon = ()
            region.render_mask = None
            region.geometry_verified = False
            region.add_review_reason("bubble_unverified")


def _assign_layout_groups(image_shape: tuple[int, ...], regions: list[Region]) -> None:
    """Group touching physical bubbles while preserving distinct Regions."""
    eligible = [
        index
        for index, region in enumerate(regions)
        if region.type == "dialogue" and region_geometry_mask(image_shape, region) is not None
    ]
    masks = {
        index: region_geometry_mask(image_shape, regions[index]) for index in eligible
    }
    neighbours: dict[int, set[int]] = {index: set() for index in eligible}
    kernel = np.ones((3, 3), dtype=np.uint8)
    dilated = {
        index: cv2.dilate((masks[index] > 0).astype(np.uint8), kernel, iterations=1)
        for index in eligible
    }
    for position, left_index in enumerate(eligible):
        for right_index in eligible[position + 1 :]:
            if np.any((dilated[left_index] > 0) & (dilated[right_index] > 0)):
                neighbours[left_index].add(right_index)
                neighbours[right_index].add(left_index)

    visited: set[int] = set()
    for start in eligible:
        if start in visited:
            continue
        component: list[int] = []
        frontier = [start]
        visited.add(start)
        while frontier:
            current = frontier.pop()
            component.append(current)
            for neighbour in neighbours[current]:
                if neighbour not in visited:
                    visited.add(neighbour)
                    frontier.append(neighbour)
        group_id = f"layout:{min(regions[index].id for index in component)}"
        for index in component:
            regions[index].layout_group_id = group_id

    for region in regions:
        if region.type != "sfx" and not region.layout_group_id:
            region.layout_group_id = f"layout:{region.id}"


def _joint_regions(
    image: np.ndarray,
    page_id: str,
    detections: PageDetections,
    source_lang: str = "ja",
) -> list[Region]:
    """Build safe Regions from a joint bubble/text detector result."""

    height, width = image.shape[:2]
    settings = load().get("text_detection", {})
    containment_threshold = float(settings.get("text_containment_threshold", 0.60))
    ambiguity_margin = float(settings.get("ownership_ambiguity_margin", 0.10))
    duplicate_iou = float(
        settings.get(
            "bubble_duplicate_iou",
            settings.get("bubble_duplicate_iou_threshold", 0.50),
        )
    )
    duplicate_containment = float(
        settings.get(
            "bubble_duplicate_containment",
            settings.get("bubble_duplicate_containment_threshold", 0.85),
        )
    )
    ready_threshold = float(settings.get("ready_confidence_threshold", 0.65))
    free_ready_threshold = float(settings.get("text_free_ready_threshold", 0.65))
    english_quality_profile = (
        source_lang.strip().lower() in {"en", "eng", "english"}
        and str(settings.get("english_profile", "quality")).strip().lower()
        == "quality"
    )

    raw_bubbles = detections.bubbles
    assigned, ambiguous_owners, unmatched = _assign_text_to_raw_bubbles(
        raw_bubbles,
        detections.text_bubbles,
        containment_threshold,
        ambiguity_margin,
    )
    kept_bubble_indexes = _dedupe_raw_bubbles(
        raw_bubbles,
        assigned,
        duplicate_iou,
        duplicate_containment,
    )
    # Dedupe is score-greedy, but Region ids and OCR order should stay tied to
    # manga reading order rather than detector confidence.
    kept_bubble_indexes.sort(
        key=lambda index: _manga_reading_order_key(raw_bubbles[index].bbox)
    )

    regions: list[Region] = []
    bubble_counter = 1
    for index in kept_bubble_indexes:
        bubble = raw_bubbles[index]
        owned = assigned[index]
        if not owned:
            continue
        # Safety policy: a tiny model bubble at a page edge is overwhelmingly
        # likely to be a printed page number, not dialogue.
        if _is_page_number_candidate(image, bubble.bbox):
            continue

        ordered_boxes = _text_boxes_in_reading_order(
            tuple(
                dict.fromkeys(
                    child_box
                    for detection in owned
                    for child_box in _detection_text_boxes(detection, width, height)
                )
            )
        )
        text_bound = ordered_boxes[0]
        for text_bbox in ordered_boxes[1:]:
            text_bound = _merge_bbox(text_bound, text_bbox)
        confidence = _combined_confidence(bubble.score, owned)

        # A giant/dense display-glyph detection can carry the model's
        # text_bubble label.  Keep it as SFX so it can never be inpainted.
        if not english_quality_profile and _looks_like_bubble_sfx(image, text_bound):
            sfx_reasons = _detection_review_reasons(owned)
            if confidence < ready_threshold:
                sfx_reasons.append("low_confidence")
            regions.append(
                Region(
                    id=f"p{page_id}_b{bubble_counter:03d}",
                    numeric_id=0,
                    type="sfx",
                    bbox=text_bound,
                    polygon=_bbox_polygon(text_bound),
                    render_polygon=(),
                    text_boxes=ordered_boxes,
                    confidence=confidence,
                    bubble_bbox=None,
                    geometry_verified=False,
                    processing_state="review" if sfx_reasons else "ready",
                    review_reasons=list(dict.fromkeys(sfx_reasons)),
                    render=_detection_render_metadata(owned),
                )
            )
            bubble_counter += 1
            continue

        segment = refine_bubble_geometry(image, bubble.bbox, ordered_boxes)
        segment_render_mask = safe_render_mask(segment.mask)
        reasons = _detection_review_reasons(owned)
        if not segment.geometry_verified:
            reasons.append("bubble_unverified")
        if index in ambiguous_owners:
            reasons.append("ambiguous_owner")
        if confidence < ready_threshold:
            reasons.append("low_confidence")
        regions.append(
            Region(
                id=f"p{page_id}_b{bubble_counter:03d}",
                numeric_id=0,
                type="dialogue",
                bbox=bubble.bbox,
                polygon=segment.polygon,
                render_polygon=safe_render_polygon(segment.mask),
                geometry_mask=(
                    encode_mask(segment.mask) if segment.geometry_verified else None
                ),
                render_mask=(
                    encode_mask(segment_render_mask)
                    if segment.geometry_verified
                    else None
                ),
                text_boxes=ordered_boxes,
                confidence=confidence,
                bubble_bbox=bubble.bbox,
                geometry_verified=segment.geometry_verified,
                processing_state="review" if reasons else "ready",
                review_reasons=list(dict.fromkeys(reasons)),
                render=_detection_render_metadata(owned),
            )
        )
        bubble_counter += 1

    regions = _merge_same_bubble_dialogue_regions(
        image,
        regions,
        min_overlap=float(settings.get("same_bubble_overlap_threshold", 0.15)),
        max_separator_ink=float(
            settings.get("same_bubble_separator_ink_threshold", 0.02)
        ),
    )

    # A text_bubble with no bubble owner remains visible and OCR-able, but it
    # is review-only and therefore cannot erase the page.
    for text in unmatched:
        child_boxes = _text_boxes_in_reading_order(
            _detection_text_boxes(text, width, height)
        )
        reasons = [*_detection_review_reasons([text]), "bubble_unverified"]
        if text.score < ready_threshold:
            reasons.append("low_confidence")
        regions.append(
            Region(
                id=f"p{page_id}_b{bubble_counter:03d}",
                numeric_id=0,
                type="dialogue",
                bbox=text.bbox,
                polygon=_bbox_polygon(text.bbox),
                text_boxes=child_boxes,
                confidence=text.score,
                bubble_bbox=None,
                geometry_verified=False,
                processing_state="review",
                review_reasons=list(dict.fromkeys(reasons)),
                render=_detection_render_metadata([text]),
            )
        )
        bubble_counter += 1

    text_counter = 1
    for text in detections.text_free:
        bbox = _clamp_bbox(text.bbox, width, height)
        if _bbox_area(bbox) == 0:
            continue
        child_boxes = _text_boxes_in_reading_order(
            _detection_text_boxes(text, width, height)
        )
        if _text_already_owned_by_bubble(
            child_boxes or (bbox,),
            regions,
            containment_threshold,
        ):
            continue
        region_type = "sfx" if _looks_like_sfx(image, bbox, child_boxes) else "ambient"
        reasons = _detection_review_reasons([text])
        if text.score < free_ready_threshold:
            reasons.append("low_confidence")
        regions.append(
            Region(
                id=f"p{page_id}_t{text_counter:03d}",
                numeric_id=0,
                type=region_type,
                bbox=bbox,
                polygon=_bbox_polygon(bbox),
                render_polygon=(
                    _expand_rect_polygon(bbox, width, height)
                ),
                text_boxes=child_boxes,
                confidence=text.score,
                bubble_bbox=None,
                geometry_verified=region_type == "ambient",
                processing_state="review" if reasons else "ready",
                review_reasons=list(dict.fromkeys(reasons)),
                render=_detection_render_metadata([text]),
            )
        )
        text_counter += 1

    _partition_overlapping_dialogue_render_zones(image.shape, regions)
    _assign_layout_groups(image.shape, regions)
    regions.sort(key=lambda region: _manga_reading_order_key(region.bbox))
    for numeric_id, region in enumerate(regions, start=1):
        region.numeric_id = numeric_id
        region.reading_order = numeric_id
    return regions


def detect_regions(
    image_path: str | Path,
    page_id: str,
    reader=None,
    source_lang: str = "ja",
    detector: TextDetector | None = None,
) -> list[Region]:
    image_path = Path(image_path)
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    height, width = image.shape[:2]
    # ``reader`` is an explicit dependency-injection hook retained for tests
    # and legacy callers.  Normal production calls have reader=None and use
    # the configured joint detector.
    active_detector = detector or (
        EasyOcrTextDetector(source_lang, reader=reader)
        if reader is not None
        else create_text_detector(source_lang)
    )
    detector_output = active_detector.detect(image)
    if isinstance(detector_output, PageDetections) and detector_output.joint:
        settings = load().get("text_detection", {})
        english_quality_profile = (
            source_lang.strip().lower() in {"en", "eng", "english"}
            and str(settings.get("english_profile", "quality")).strip().lower()
            == "quality"
        )
        if english_quality_profile:
            detector_output = fuse_page_detections(
                detector_output,
                iou_threshold=float(settings.get("text_fusion_iou", 0.60)),
                containment_threshold=float(
                    settings.get("text_fusion_containment", 0.80)
                ),
                strong_bubble_threshold=float(
                    settings.get("strong_bubble_owner_threshold", 0.65)
                ),
            )
        return _joint_regions(image, page_id, detector_output, source_lang=source_lang)
    if isinstance(detector_output, PageDetections):
        detected_blocks = [
            DetectedTextBlock(
                bbox=block.bbox,
                polygon=_bbox_polygon(block.bbox),
                confidence=block.score,
            )
            for block in detector_output.all_text
        ]
    else:
        detected_blocks = list(detector_output)
    text_boxes = [_clamp_bbox(block.bbox, width, height) for block in detected_blocks]
    score_by_box = {
        _clamp_bbox(block.bbox, width, height): float(block.confidence)
        for block in detected_blocks
    }
    text_boxes.sort(key=_manga_reading_order_key)
    bubble_boxes = [_clamp_bbox(bbox, width, height) for bbox in _find_bubble_boxes(image)]
    bubble_segments = segment_bubbles(image, text_boxes)
    if not bubble_segments:
        bubble_segments = _legacy_segments(image, bubble_boxes)

    bubble_text_boxes: dict[int, list[BBox]] = {index: [] for index in range(len(bubble_segments))}
    ambient_boxes: list[BBox] = []
    for bbox in text_boxes:
        candidates: list[tuple[float, int]] = []
        for index, segment in enumerate(bubble_segments):
            ratio = _mask_overlap_ratio(segment.mask, bbox)
            if bbox in segment.text_boxes:
                candidates.append((1.0, index))
            elif ratio >= 0.25:
                candidates.append((ratio, index))

        if not candidates:
            ambient_boxes.append(bbox)
            continue

        # A source glyph must have exactly one owner.  Duplicating an OCR box
        # across touching bubbles is worse than leaving an ambiguous box for
        # manual review.
        candidates.sort(reverse=True)
        best_score, index = candidates[0]
        if len(candidates) > 1 and best_score - candidates[1][0] < 0.05:
            ambient_boxes.append(bbox)
            continue
        segment = bubble_segments[index]
        clipped = _intersection(segment.bbox, bbox)
        bubble_text_boxes[index].append(clipped or bbox)

    regions: list[Region] = []
    bubble_index = 1
    text_index = 1
    for segment_index, segment in enumerate(bubble_segments):
        bubble_bbox = segment.bbox
        assigned_boxes = bubble_text_boxes[segment_index]
        review_reasons = _bubble_review_reasons(image, segment, assigned_boxes)
        strong_empty_candidate = any(_bbox_iou(bubble_bbox, candidate) >= 0.65 for candidate in bubble_boxes)
        # White shapes without an owned text box and without credible bubble
        # geometry are scene components, not useful review candidates.
        if not assigned_boxes and not (segment.geometry_verified or strong_empty_candidate):
            continue
        region_id = f"p{page_id}_b{bubble_index:03d}"
        bubble_index += 1
        ordered_boxes = _text_boxes_in_reading_order(tuple(assigned_boxes))
        confidence = float(np.mean([score_by_box.get(box, 1.0) for box in ordered_boxes])) if ordered_boxes else 0.0
        segment_render_mask = safe_render_mask(segment.mask)
        regions.append(
            Region(
                id=region_id,
                numeric_id=0,
                type="dialogue",
                bbox=bubble_bbox,
                polygon=segment.polygon,
                render_polygon=safe_render_polygon(segment.mask),
                geometry_mask=(
                    encode_mask(segment.mask) if segment.geometry_verified else None
                ),
                render_mask=(
                    encode_mask(segment_render_mask)
                    if segment.geometry_verified
                    else None
                ),
                text_boxes=ordered_boxes,
                confidence=confidence,
                bubble_bbox=bubble_bbox,
                geometry_verified=segment.geometry_verified,
                processing_state="review" if review_reasons else "ready",
                review_reasons=review_reasons,
            )
        )

    for bbox, text_boxes in _cluster_ambient_boxes(ambient_boxes, width, height):
        region_id = f"p{page_id}_t{text_index:03d}"
        text_index += 1
        recovered_bubble = _recover_white_bubble_bbox(image, bbox)
        if recovered_bubble is not None and not _looks_like_sfx(image, bbox, text_boxes):
            recovered_segment = refine_bubble_geometry(
                image,
                recovered_bubble,
                text_boxes,
            )
            recovered_render_mask = safe_render_mask(recovered_segment.mask)
            recovered_reasons = (
                [] if recovered_segment.geometry_verified else ["bubble_unverified"]
            )
            regions.append(
                Region(
                    id=region_id,
                    numeric_id=0,
                    type="dialogue",
                    bbox=recovered_segment.bbox,
                    polygon=recovered_segment.polygon,
                    render_polygon=safe_render_polygon(recovered_segment.mask),
                    geometry_mask=(
                        encode_mask(recovered_segment.mask)
                        if recovered_segment.geometry_verified
                        else None
                    ),
                    render_mask=(
                        encode_mask(recovered_render_mask)
                        if recovered_segment.geometry_verified
                        else None
                    ),
                    text_boxes=text_boxes,
                    confidence=float(np.mean([score_by_box.get(box, 1.0) for box in text_boxes])),
                    bubble_bbox=recovered_bubble,
                    geometry_verified=recovered_segment.geometry_verified,
                    processing_state="review" if recovered_reasons else "ready",
                    review_reasons=recovered_reasons,
                )
            )
            continue

        region_type = "sfx" if _looks_like_sfx(image, bbox, text_boxes) else "ambient"
        regions.append(
            Region(
                id=region_id,
                numeric_id=0,
                type=region_type,
                bbox=bbox,
                polygon=_bbox_polygon(bbox),
                render_polygon=_expand_rect_polygon(bbox, width, height),
                text_boxes=text_boxes,
                confidence=float(np.mean([score_by_box.get(box, 1.0) for box in text_boxes])),
                bubble_bbox=None,
                geometry_verified=region_type == "ambient",
            )
        )

    _partition_overlapping_dialogue_render_zones(image.shape, regions)
    _assign_layout_groups(image.shape, regions)
    regions.sort(key=lambda region: _manga_reading_order_key(region.bbox))
    for index, region in enumerate(regions, start=1):
        region.numeric_id = index
        region.reading_order = index

    return regions
