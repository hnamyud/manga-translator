from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from pipeline.models import BBox, Region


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

    bubble_width = bubble_bbox[2] - bubble_bbox[0]
    bubble_height = bubble_bbox[3] - bubble_bbox[1]
    gap = max(12, int(min(bubble_width, bubble_height) * 0.12))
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


def _looks_like_sfx(image: np.ndarray, bbox: BBox) -> bool:
    height, width = image.shape[:2]
    image_area = max(width * height, 1)
    text_area_ratio = _bbox_area(bbox) / image_area
    box_w = max(bbox[2] - bbox[0], 1)
    box_h = max(bbox[3] - bbox[1], 1)
    aspect = max(box_w, box_h) / max(min(box_w, box_h), 1)
    if text_area_ratio >= 0.12:
        return True
    return text_area_ratio >= 0.04 and aspect < 2.0 and _ink_ratio(image, bbox) >= 0.45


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


def _reader_detect(reader, image: np.ndarray):
    return reader.detect(image)


def detect_regions(image_path: str | Path, page_id: str, reader=None, source_lang: str = "ja") -> list[Region]:
    image_path = Path(image_path)
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    if reader is None:
        from pipeline.state import get_easyocr_reader

        reader = get_easyocr_reader(source_lang, detector=True)

    height, width = image.shape[:2]
    detected = _reader_detect(reader, image)
    if isinstance(detected, tuple):
        raw_text_boxes = normalize_easyocr_boxes(detected[0] if len(detected) > 0 else [])
        raw_text_boxes += normalize_easyocr_boxes(detected[1] if len(detected) > 1 else [])
    else:
        raw_text_boxes = normalize_easyocr_boxes(detected)

    text_boxes = [_clamp_bbox(bbox, width, height) for bbox in raw_text_boxes]
    text_boxes.sort(key=_manga_reading_order_key)
    bubble_boxes = [_clamp_bbox(bbox, width, height) for bbox in _find_bubble_boxes(image)]

    bubble_text_boxes: dict[BBox, list[BBox]] = {bubble_bbox: [] for bubble_bbox in bubble_boxes}
    ambient_boxes: list[BBox] = []
    for bbox in text_boxes:
        assigned = False
        for bubble_bbox in bubble_boxes:
            if _contains(bubble_bbox, bbox):
                bubble_text_boxes[bubble_bbox].append(bbox)
                assigned = True
                break

            clipped = _intersection(bubble_bbox, bbox)
            if clipped is None:
                continue
            if _overlap_ratio(bubble_bbox, bbox) < 0.25:
                continue

            bubble_text_boxes[bubble_bbox].append(clipped)
            assigned = True

        if not assigned:
            ambient_boxes.append(bbox)

    regions: list[Region] = []
    bubble_index = 1
    text_index = 1
    for bubble_bbox in bubble_boxes:
        clustered_text_boxes = _cluster_bubble_text_boxes(bubble_text_boxes[bubble_bbox], bubble_bbox)
        region_id = f"p{page_id}_b{bubble_index:03d}"
        bubble_index += 1
        if len(clustered_text_boxes) <= 1:
            regions.append(
                Region(
                    id=region_id,
                    numeric_id=0,
                    type="dialogue",
                    bbox=bubble_bbox,
                    polygon=_bbox_polygon(bubble_bbox),
                    text_boxes=_text_boxes_in_reading_order(tuple(bubble_text_boxes[bubble_bbox])),
                    bubble_bbox=bubble_bbox,
                )
            )
            continue

        for cluster_index, (cluster_bbox, cluster_text_boxes) in enumerate(clustered_text_boxes, start=1):
            regions.append(
                Region(
                    id=f"{region_id}c{cluster_index}",
                    numeric_id=0,
                    type="dialogue",
                    bbox=cluster_bbox,
                    polygon=_bbox_polygon(cluster_bbox),
                    text_boxes=cluster_text_boxes,
                    bubble_bbox=None,
                )
            )

    for bbox, text_boxes in _cluster_ambient_boxes(ambient_boxes, width, height):
        region_id = f"p{page_id}_t{text_index:03d}"
        text_index += 1
        recovered_bubble = _recover_white_bubble_bbox(image, bbox)
        if recovered_bubble is not None and not _looks_like_sfx(image, bbox):
            regions.append(
                Region(
                    id=region_id,
                    numeric_id=0,
                    type="dialogue",
                    bbox=recovered_bubble,
                    polygon=_bbox_polygon(recovered_bubble),
                    text_boxes=text_boxes,
                    bubble_bbox=recovered_bubble,
                )
            )
            continue

        region_type = "sfx" if _looks_like_sfx(image, bbox) else "ambient"
        regions.append(
            Region(
                id=region_id,
                numeric_id=0,
                type=region_type,
                bbox=bbox,
                polygon=_bbox_polygon(bbox),
                text_boxes=text_boxes,
                bubble_bbox=None,
            )
        )

    regions.sort(key=lambda region: _manga_reading_order_key(region.bbox))
    for index, region in enumerate(regions, start=1):
        region.numeric_id = index
        region.reading_order = index

    return regions
