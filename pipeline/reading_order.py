from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import cv2
import numpy as np

from pipeline.models import BBox, Region


def _center_y(region: Region) -> float:
    return (region.bbox[1] + region.bbox[3]) / 2


def _center_x(region: Region) -> float:
    return (region.bbox[0] + region.bbox[2]) / 2


def _find_gutter_runs(gutter_1d: np.ndarray, min_gap: int) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, is_gutter in enumerate(gutter_1d):
        if is_gutter and start is None:
            start = index
        elif not is_gutter and start is not None:
            if index - start >= min_gap:
                runs.append((start, index))
            start = None
    if start is not None and len(gutter_1d) - start >= min_gap:
        runs.append((start, len(gutter_1d)))
    return runs


def detect_panels(image: np.ndarray, direction: str = "rtl") -> list[BBox]:
    """Detect panel bounding boxes in reading order using recursive XY-cut."""
    normalized_direction = direction.lower()
    if normalized_direction not in {"rtl", "ltr"}:
        raise ValueError(f"Unsupported reading direction: {direction}")
    if image is None or image.size == 0:
        return []

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    height, width = gray.shape[:2]
    if height <= 0 or width <= 0:
        return []

    border_pixels = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    page_is_dark = float(np.median(border_pixels)) < 60.0

    def is_gutter(sub: np.ndarray) -> np.ndarray:
        return sub <= 30 if page_is_dark else sub >= 235

    def trim_box(x1: int, y1: int, x2: int, y2: int) -> BBox | None:
        sub = gray[y1:y2, x1:x2]
        if sub.size == 0:
            return None
        content = ~is_gutter(sub)
        row_has = np.mean(content, axis=1) > 0.015
        col_has = np.mean(content, axis=0) > 0.015
        if not np.any(row_has) or not np.any(col_has):
            return None
        ry1 = int(np.argmax(row_has))
        ry2 = int(len(row_has) - np.argmax(row_has[::-1]))
        rx1 = int(np.argmax(col_has))
        rx2 = int(len(col_has) - np.argmax(col_has[::-1]))
        return (x1 + rx1, y1 + ry1, x1 + rx2, y1 + ry2)

    min_w = max(32, int(width * 0.12))
    min_h = max(32, int(height * 0.10))
    min_gap_h = max(6, int(height * 0.008))
    min_gap_v = max(6, int(width * 0.008))

    def valid_size(box: BBox | None) -> bool:
        return box is not None and (box[2] - box[0]) >= min_w and (box[3] - box[1]) >= min_h

    def select_axis_pieces(
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        runs: list[tuple[int, int]],
        *,
        horizontal: bool,
    ) -> list[BBox]:
        if not runs:
            return []
        axis_len = (y2 - y1) if horizontal else (x2 - x1)
        valid_cuts: list[tuple[int, int]] = []
        last_start = 0
        for s, e in runs:
            head = (
                trim_box(x1, y1 + last_start, x2, y1 + s)
                if horizontal
                else trim_box(x1 + last_start, y1, x1 + s, y2)
            )
            tail = (
                trim_box(x1, y1 + e, x2, y2)
                if horizontal
                else trim_box(x1 + e, y1, x2, y2)
            )
            if valid_size(head) and valid_size(tail):
                valid_cuts.append((s, e))
                last_start = e
        if not valid_cuts:
            return []
        pieces: list[BBox] = []
        prev = 0
        for s, e in valid_cuts:
            raw = (
                (x1, y1 + prev, x2, y1 + s)
                if horizontal
                else (x1 + prev, y1, x1 + s, y2)
            )
            trimmed = trim_box(*raw)
            if valid_size(trimmed):
                pieces.append(trimmed)  # type: ignore[arg-type]
            prev = e
        last_raw = (
            (x1, y1 + prev, x2, y2)
            if horizontal
            else (x1 + prev, y1, x2, y2)
        )
        if prev < axis_len:
            trimmed = trim_box(*last_raw)
            if valid_size(trimmed):
                pieces.append(trimmed)  # type: ignore[arg-type]
        return pieces if len(pieces) >= 2 else []

    def split_recursive(box: BBox, depth: int = 0) -> list[BBox]:
        trimmed = trim_box(*box)
        if trimmed is None:
            return []
        x1, y1, x2, y2 = trimmed
        bw, bh = x2 - x1, y2 - y1
        if bw < min_w or bh < min_h or depth >= 6:
            return [trimmed]

        gmask = is_gutter(gray[y1:y2, x1:x2])

        # Split horizontal gutters first (rows top-to-bottom).
        row_gutter = np.mean(gmask, axis=1) >= 0.96
        h_runs = _find_gutter_runs(row_gutter, min_gap_h)
        h_pieces = select_axis_pieces(x1, y1, x2, y2, h_runs, horizontal=True)
        if h_pieces:
            result: list[BBox] = []
            for piece in h_pieces:
                result.extend(split_recursive(piece, depth + 1))
            return result

        # Split vertical gutters next (columns RTL or LTR).
        col_gutter = np.mean(gmask, axis=0) >= 0.96
        v_runs = _find_gutter_runs(col_gutter, min_gap_v)
        v_pieces = select_axis_pieces(x1, y1, x2, y2, v_runs, horizontal=False)
        if v_pieces:
            if normalized_direction == "rtl":
                v_pieces.reverse()
            result = []
            for piece in v_pieces:
                result.extend(split_recursive(piece, depth + 1))
            return result

        return [trimmed]

    return split_recursive((0, 0, width, height))


def _sort_row_buckets(
    regions: list[Region],
    direction: str,
    row_tolerance: int,
) -> list[Region]:
    rows: list[list[Region]] = []

    for region in sorted(regions, key=_center_y):
        center_y = _center_y(region)
        for row in rows:
            if abs(_center_y(row[0]) - center_y) <= row_tolerance:
                row.append(region)
                break
        else:
            rows.append([region])

    reverse_x = direction == "rtl"
    ordered_regions: list[Region] = []
    for row in rows:
        ordered_regions.extend(sorted(row, key=_center_x, reverse=reverse_x))
    return ordered_regions


def _intersection_area(left: BBox, right: BBox) -> int:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    return max(0, x2 - x1) * max(0, y2 - y1)


def _panel_area(panel: BBox) -> int:
    return max(1, (panel[2] - panel[0]) * (panel[3] - panel[1]))


def _assign_region_to_panel(region: Region, panels: Sequence[BBox]) -> int:
    cx, cy = _center_x(region), _center_y(region)
    region_area = max(1, (region.bbox[2] - region.bbox[0]) * (region.bbox[3] - region.bbox[1]))

    containing = [
        index
        for index, panel in enumerate(panels)
        if panel[0] <= cx <= panel[2] and panel[1] <= cy <= panel[3]
    ]
    if containing:
        return max(
            containing,
            key=lambda index: (
                _intersection_area(region.bbox, panels[index]) / region_area,
                -_panel_area(panels[index]),
                -index,
            ),
        )

    overlapping = [
        (index, _intersection_area(region.bbox, panel))
        for index, panel in enumerate(panels)
    ]
    overlapping = [(index, area) for index, area in overlapping if area > 0]
    if overlapping:
        return max(overlapping, key=lambda item: (item[1], -_panel_area(panels[item[0]]), -item[0]))[0]

    def distance_sq(panel: BBox) -> float:
        px = min(max(cx, panel[0]), panel[2])
        py = min(max(cy, panel[1]), panel[3])
        return (cx - px) ** 2 + (cy - py) ** 2

    return min(range(len(panels)), key=lambda index: (distance_sq(panels[index]), _panel_area(panels[index]), index))


def apply_reading_order(
    regions: list[Region],
    direction: str = "rtl",
    row_tolerance: int = 50,
    *,
    image: np.ndarray | None = None,
    panels: Sequence[BBox] | None = None,
) -> list[Region]:
    normalized_direction = direction.lower()
    if normalized_direction not in {"rtl", "ltr"}:
        raise ValueError(f"Unsupported reading direction: {direction}")

    resolved_panels: Sequence[BBox] = ()
    if panels is not None:
        resolved_panels = tuple(panels)
    elif image is not None:
        resolved_panels = detect_panels(image, direction=normalized_direction)

    if len(resolved_panels) >= 2 and len(regions) >= 2:
        buckets: list[list[Region]] = [[] for _ in resolved_panels]
        for region in regions:
            buckets[_assign_region_to_panel(region, resolved_panels)].append(region)
        ordered_regions: list[Region] = []
        for bucket in buckets:
            if bucket:
                ordered_regions.extend(
                    _sort_row_buckets(bucket, normalized_direction, row_tolerance)
                )
    else:
        ordered_regions = _sort_row_buckets(regions, normalized_direction, row_tolerance)

    return [
        replace(region, reading_order=index)
        for index, region in enumerate(ordered_regions, start=1)
    ]
