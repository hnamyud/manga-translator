from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from pipeline.mask_codec import decode_page_mask
from pipeline.models import BBox, Point


@dataclass(frozen=True, slots=True)
class BubbleSegment:
    bbox: BBox
    polygon: tuple[Point, ...]
    mask: np.ndarray
    text_boxes: tuple[BBox, ...] = ()
    geometry_verified: bool = False


@dataclass(frozen=True, slots=True)
class PartitionedRenderZone:
    """One bubble's overlap-safe rendering area.

    ``partition_mask`` preserves every non-overlap pixel from the input mask
    and owns only the overlap pixels assigned to this bubble. ``render_mask``
    is the safely inset subset represented by ``polygon``.  An invalid zone
    always has an empty render mask/polygon so callers fail closed while the
    original bubble mask remains available and untouched for inpainting.
    """

    partition_mask: np.ndarray
    render_mask: np.ndarray
    polygon: tuple[Point, ...]
    valid: bool
    failure_reason: str | None = None


def _bbox_area(bbox: BBox) -> int:
    return max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1])


def _intersection(left: BBox, right: BBox) -> BBox | None:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    if x1 >= x2 or y1 >= y2:
        return None
    return (x1, y1, x2, y2)


def _box_center(bbox: BBox) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)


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


def _cluster_text_boxes(boxes: list[BBox], component_bbox: BBox) -> list[list[BBox]]:
    if not boxes:
        return []

    # A bubble-sized gap makes two nearby bubbles merge simply because their
    # common white component happens to be large.  Character scale is a much
    # safer signal for deciding whether two detected lines belong together.
    glyph_sizes = [max(1, min(box[2] - box[0], box[3] - box[1])) for box in boxes]
    glyph_size = int(np.median(glyph_sizes))
    gap = max(6, min(18, int(glyph_size * 0.8)))
    clusters: list[list[BBox]] = []
    bounds: list[BBox] = []
    for bbox in sorted(boxes, key=lambda box: (box[1], box[0])):
        matches = [index for index, bound in enumerate(bounds) if _boxes_close_enough(bound, bbox, gap)]
        if not matches:
            clusters.append([bbox])
            bounds.append(bbox)
            continue

        first = matches[0]
        clusters[first].append(bbox)
        bounds[first] = (
            min(bounds[first][0], bbox[0]),
            min(bounds[first][1], bbox[1]),
            max(bounds[first][2], bbox[2]),
            max(bounds[first][3], bbox[3]),
        )
        for index in reversed(matches[1:]):
            clusters[first].extend(clusters.pop(index))
            bounds[first] = (
                min(bounds[first][0], bounds[index][0]),
                min(bounds[first][1], bounds[index][1]),
                max(bounds[first][2], bounds[index][2]),
                max(bounds[first][3], bounds[index][3]),
            )
            bounds.pop(index)
    return clusters


def _polygon_from_mask(mask: np.ndarray) -> tuple[Point, ...]:
    """Preserve the exact component contour used later as an inpaint clip.

    A coarse perimeter-relative approximation can bridge narrow notches and
    internal seams on touching balloons.  ``CHAIN_APPROX_SIMPLE`` already
    removes redundant collinear pixels while retaining those safety-critical
    turns, so no additional ``approxPolyDP`` pass is applied here.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return ()
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 3 or cv2.contourArea(contour) <= 0:
        return ()
    return tuple((int(point[0][0]), int(point[0][1])) for point in contour)


def _bbox_from_mask(mask: np.ndarray) -> BBox | None:
    coords = cv2.findNonZero(mask)
    if coords is None:
        return None
    x, y, w, h = cv2.boundingRect(coords)
    return (int(x), int(y), int(x + w), int(y + h))


def _build_segment(mask: np.ndarray, text_boxes: list[BBox]) -> BubbleSegment | None:
    bbox = _bbox_from_mask(mask)
    if bbox is None:
        return None
    polygon = _polygon_from_mask(mask)
    if not polygon:
        return None
    return BubbleSegment(bbox=bbox, polygon=polygon, mask=mask, text_boxes=tuple(text_boxes))


def _split_component_mask(
    component_mask: np.ndarray,
    clusters: list[list[BBox]],
    image: np.ndarray,
) -> list[np.ndarray]:
    if len(clusters) <= 1:
        return [component_mask]

    # Marker-controlled watershed keeps a separating ink edge (or a narrow
    # neck) between two text seeds.  The previous nearest-centre partition was
    # a pure Voronoi split and could freely cross a bubble outline.
    markers = np.zeros(component_mask.shape, dtype=np.int32)
    markers[component_mask == 0] = 1
    h, w = component_mask.shape[:2]
    for index, cluster in enumerate(clusters, start=2):
        seed = np.zeros_like(component_mask)
        for x1, y1, x2, y2 in cluster:
            cv2.rectangle(seed, (max(0, x1), max(0, y1)), (min(w - 1, x2), min(h - 1, y2)), 255, -1)
        seed = cv2.bitwise_and(seed, component_mask)
        if not np.any(seed):
            cx, cy = _box_center(cluster[0])
            seed[int(round(cy)), int(round(cx))] = 255
        markers[seed > 0] = index

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), dtype=np.uint8))
    watershed_image = cv2.cvtColor(gradient, cv2.COLOR_GRAY2BGR)
    cv2.watershed(watershed_image, markers)

    masks: list[np.ndarray] = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for index in range(2, len(clusters) + 2):
        split = np.where(markers == index, 255, 0).astype(np.uint8)
        split = cv2.morphologyEx(split, cv2.MORPH_CLOSE, kernel, iterations=1)
        masks.append(cv2.bitwise_and(split, component_mask))
    return masks


def _component_text_boxes(mask: np.ndarray, text_boxes: list[BBox]) -> list[BBox]:
    matched: list[BBox] = []
    h, w = mask.shape[:2]
    component_bbox = _bbox_from_mask(mask)
    if component_bbox is None:
        return matched
    for bbox in text_boxes:
        clipped = _intersection((0, 0, w, h), bbox)
        if clipped is None:
            continue
        cx, cy = _box_center(bbox)
        if not (
            component_bbox[0] <= cx <= component_bbox[2]
            and component_bbox[1] <= cy <= component_bbox[3]
        ):
            continue
        if _bbox_area(component_bbox) < _bbox_area(bbox) * 2:
            continue
        x1, y1, x2, y2 = clipped
        overlap = int(np.count_nonzero(mask[y1:y2, x1:x2]))
        if overlap == 0:
            ix = max(0, min(int(cx), w - 1))
            iy = max(0, min(int(cy), h - 1))
            if mask[iy, ix] == 0:
                continue
        matched.append(bbox)
    return matched


def refine_bubble_geometry(
    image: np.ndarray,
    bubble_bbox: BBox,
    text_boxes: list[BBox] | tuple[BBox, ...],
    padding: int = 4,
) -> BubbleSegment:
    """Verify a model bubble box with a strictly local white-area component.

    Failure deliberately returns an unverified rectangular segment.  Callers
    can expose it for review, but must not use it for automatic inpainting.
    """

    height, width = image.shape[:2]
    x1 = max(0, bubble_bbox[0] - padding)
    y1 = max(0, bubble_bbox[1] - padding)
    x2 = min(width, bubble_bbox[2] + padding)
    y2 = min(height, bubble_bbox[3] + padding)
    crop_bbox = (x1, y1, x2, y2)
    fallback_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(
        fallback_mask,
        (bubble_bbox[0], bubble_bbox[1]),
        (max(bubble_bbox[0], bubble_bbox[2] - 1), max(bubble_bbox[1], bubble_bbox[3] - 1)),
        255,
        thickness=-1,
    )
    fallback = BubbleSegment(
        bbox=bubble_bbox,
        polygon=(
            (bubble_bbox[0], bubble_bbox[1]),
            (bubble_bbox[2], bubble_bbox[1]),
            (bubble_bbox[2], bubble_bbox[3]),
            (bubble_bbox[0], bubble_bbox[3]),
        ),
        mask=fallback_mask,
        text_boxes=tuple(text_boxes),
        geometry_verified=False,
    )
    if x1 >= x2 or y1 >= y2 or not text_boxes:
        return fallback

    gray = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    if np.count_nonzero(gray < 245) / max(gray.size, 1) < 0.002:
        return fallback
    white = np.where(gray >= 245, 255, 0).astype(np.uint8)
    clipped_text_area = 0
    centers: list[tuple[int, int]] = []
    for tx1, ty1, tx2, ty2 in text_boxes:
        lx1, ly1 = max(0, tx1 - x1), max(0, ty1 - y1)
        lx2, ly2 = min(x2 - x1, tx2 - x1), min(y2 - y1, ty2 - y1)
        if lx1 >= lx2 or ly1 >= ly2:
            return fallback
        clipped_text_area += (lx2 - lx1) * (ly2 - ly1)
        cv2.rectangle(white, (lx1, ly1), (lx2 - 1, ly2 - 1), 255, thickness=-1)
        centers.append(((lx1 + lx2) // 2, (ly1 + ly2) // 2))
    white = cv2.morphologyEx(
        white,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    # Never let a white panel outside the model box become the selected local
    # component merely because the crop padding touches it.
    white[[0, -1], :] = 0
    white[:, [0, -1]] = 0

    count, labels, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
    crop_area = max((x2 - x1) * (y2 - y1), 1)
    minimum_area = max(1, int(round(clipped_text_area * 1.2)))
    maximum_area = int(crop_area * 0.99)
    candidates: list[tuple[int, int]] = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if not minimum_area <= area <= maximum_area:
            continue
        if not all(labels[cy, cx] == label for cx, cy in centers):
            continue
        candidates.append((area, label))
    if not candidates:
        return fallback

    _, selected = max(candidates)
    full_mask = np.zeros((height, width), dtype=np.uint8)
    full_mask[y1:y2, x1:x2] = np.where(labels == selected, 255, 0).astype(np.uint8)
    refined_bbox = _bbox_from_mask(full_mask)
    polygon = _polygon_from_mask(full_mask)
    if refined_bbox is None or len(polygon) < 3:
        return fallback
    return BubbleSegment(
        bbox=refined_bbox,
        polygon=polygon,
        mask=full_mask,
        text_boxes=tuple(text_boxes),
        geometry_verified=True,
    )


def segment_bubbles(image: np.ndarray, text_boxes: list[BBox] | tuple[BBox, ...] = ()) -> list[BubbleSegment]:
    boxes = list(text_boxes or ())
    # Without a text seed, connected white components are indistinguishable
    # from sky, clothing, panels, and highlights.  Strong contour candidates
    # are handled separately by the detector as review-only bubbles.
    if not boxes:
        return []
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    white = np.where(gray >= 245, 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, kernel, iterations=1)

    height, width = white.shape[:2]
    image_area = max(width * height, 1)
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
    segments: list[BubbleSegment] = []

    for label in range(1, component_count):
        x, y, w, h, area = stats[label]
        bbox = (int(x), int(y), int(x + w), int(y + h))
        bbox_area = _bbox_area(bbox)
        if bbox_area < max(600, int(image_area * 0.0002)):
            continue
        # A white comic panel can legitimately contain a bubble whose outer
        # boundary is not closed after thresholding.  Keep candidates below
        # three quarters of the page; a full-page component is still rejected.
        if bbox_area > image_area * 0.75:
            continue

        component_mask = np.where(labels == label, 255, 0).astype(np.uint8)
        matched_boxes = _component_text_boxes(component_mask, boxes)
        if boxes and not matched_boxes:
            continue

        clusters = _cluster_text_boxes(matched_boxes, bbox)
        split_masks = _split_component_mask(component_mask, clusters, image)
        split_clusters = clusters or [matched_boxes]
        for split_mask, cluster in zip(split_masks, split_clusters):
            segment = _build_segment(split_mask, cluster)
            if segment is not None:
                segments.append(segment)

    segments.sort(key=lambda segment: (segment.bbox[1], -segment.bbox[0]))
    return segments


def make_bubble_mask(img_shape: tuple[int, int, int] | np.ndarray, regions) -> np.ndarray:
    h, w = img_shape.shape[:2] if hasattr(img_shape, "shape") else img_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for region in regions:
        if (
            getattr(region, "type", None) != "dialogue"
            or not bool(getattr(region, "geometry_verified", False))
            or (
                getattr(region, "geometry_mask", None) is None
                and len(getattr(region, "polygon", ())) < 3
            )
        ):
            continue
        region_mask = region_geometry_mask((h, w), region)
        if region_mask is not None:
            mask = np.maximum(mask, region_mask)
    return mask


def _legacy_polygon_mask(
    image_shape: tuple[int, ...],
    polygon: Sequence[Point],
) -> np.ndarray | None:
    height, width = image_shape[:2]
    if len(polygon) < 3:
        return None
    points = np.asarray(polygon, dtype=np.int32).copy()
    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [points], 255)
    return mask


def region_geometry_mask(
    image_shape: tuple[int, ...],
    region,
    *,
    allow_legacy_polygon: bool = True,
) -> np.ndarray | None:
    """Return a Region's authoritative bubble mask when available.

    Polygon fallback exists only for schema-v1/direct-constructor
    compatibility.  Persisted schema-v2 metadata marks a missing or corrupt
    mask review-only before it reaches automatic processing.
    """

    encoded = getattr(region, "geometry_mask", None)
    if encoded is not None:
        try:
            return decode_page_mask(encoded, image_shape)
        except ValueError:
            return None
    if not allow_legacy_polygon:
        return None
    return _legacy_polygon_mask(image_shape, getattr(region, "polygon", ()))


def region_render_mask(
    image_shape: tuple[int, ...],
    region,
    *,
    allow_legacy_polygon: bool = True,
) -> np.ndarray | None:
    encoded = getattr(region, "render_mask", None)
    if encoded is not None:
        try:
            return decode_page_mask(encoded, image_shape)
        except ValueError:
            return None
    if not allow_legacy_polygon:
        return None
    return _legacy_polygon_mask(image_shape, getattr(region, "render_polygon", ()))


def safe_render_mask(mask: np.ndarray, inset: int | None = None) -> np.ndarray:
    """Return the exact inset component used for translated-text placement."""

    binary = np.where(np.asarray(mask) > 0, 255, 0).astype(np.uint8)
    bbox = _bbox_from_mask(binary)
    if inset is None:
        short_side = min(bbox[2] - bbox[0], bbox[3] - bbox[1]) if bbox else 0
        inset = max(6, int(round(short_side * 0.03)))
    if inset <= 0 or bbox is None:
        return binary
    h, w = binary.shape[:2]
    x1 = max(0, bbox[0] - inset)
    y1 = max(0, bbox[1] - inset)
    x2 = min(w, bbox[2] + inset)
    y2 = min(h, bbox[3] + inset)
    kernel_size = max(3, inset * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    inset_mask = np.zeros_like(binary)
    inset_mask[y1:y2, x1:x2] = cv2.erode(binary[y1:y2, x1:x2], kernel, iterations=1)
    return inset_mask if np.any(inset_mask) else binary


def safe_render_polygon(mask: np.ndarray, inset: int | None = None) -> tuple[Point, ...]:
    """Return an inset bubble polygon suitable for placing translated text."""
    render_mask = safe_render_mask(mask, inset)
    return _polygon_from_mask(render_mask) or _polygon_from_mask(mask)


def _render_seed_mask(mask: np.ndarray, text_boxes: Sequence[BBox]) -> np.ndarray:
    """Build Euclidean-distance seeds from owned text boxes, clipped to mask."""
    height, width = mask.shape[:2]
    seeds = np.zeros((height, width), dtype=np.uint8)
    for x1, y1, x2, y2 in text_boxes:
        x1 = max(0, min(int(x1), width))
        y1 = max(0, min(int(y1), height))
        x2 = max(0, min(int(x2), width))
        y2 = max(0, min(int(y2), height))
        if x1 >= x2 or y1 >= y2:
            continue
        cv2.rectangle(seeds, (x1, y1), (x2 - 1, y2 - 1), 255, thickness=-1)
    return cv2.bitwise_and(seeds, mask)


def _strict_polygon_from_mask(mask: np.ndarray) -> tuple[Point, ...]:
    """Return the exact largest contour without approximation across notches."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return ()
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 3 or cv2.contourArea(contour) <= 0:
        return ()
    return tuple((int(point[0][0]), int(point[0][1])) for point in contour)


def _selected_seed_component(
    eroded_mask: np.ndarray,
    seed_mask: np.ndarray,
) -> tuple[np.ndarray | None, str | None]:
    """Keep the single eroded component containing all surviving text seeds."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        eroded_mask, connectivity=8
    )
    if count <= 1:
        return None, "empty_after_inset"
    seed_labels = set(int(label) for label in np.unique(labels[seed_mask > 0]) if label)
    if not seed_labels:
        return None, "seed_outside_render_zone"
    if len(seed_labels) > 1:
        return None, "disconnected_seed_zone"
    selected = next(iter(seed_labels))
    if int(stats[selected, cv2.CC_STAT_AREA]) <= 0:
        return None, "empty_after_inset"
    component = np.where(labels == selected, 255, 0).astype(np.uint8)
    return component, None


def partition_overlapping_render_zones(
    region_masks: Sequence[np.ndarray],
    text_boxes_by_region: Sequence[Sequence[BBox]],
    *,
    inset: int | None = None,
    min_zone_area: int = 256,
    min_short_side: int = 12,
) -> tuple[PartitionedRenderZone, ...]:
    """Partition overlapping bubble masks without changing their source masks.

    Pixels covered by exactly one input mask retain that owner.  Only pixels
    in an overlap are reassigned, using Euclidean distance to each candidate
    region's owned text-box seed.  If any participant in an overlap has no
    usable seed, that overlap is left unassigned rather than given to another
    bubble.  The resulting disjoint masks are eroded independently before
    exact render polygons are produced.

    Invalid or too-small zones return ``valid=False`` with an empty
    ``render_mask`` and ``polygon``.  Callers should mark the corresponding
    bubble ``bubble_unverified`` and keep its original render/inpaint data
    unchanged.
    """
    if len(region_masks) != len(text_boxes_by_region):
        raise ValueError("region_masks and text_boxes_by_region must have equal length")
    if not region_masks:
        return ()
    if inset is not None and inset < 0:
        raise ValueError("inset must be non-negative")
    if min_zone_area < 1 or min_short_side < 1:
        raise ValueError("minimum render-zone dimensions must be positive")

    shape = np.asarray(region_masks[0]).shape
    if len(shape) != 2:
        raise ValueError("render-zone masks must be 2D")
    masks: list[np.ndarray] = []
    for mask in region_masks:
        array = np.asarray(mask)
        if array.ndim != 2 or array.shape != shape:
            raise ValueError("all render-zone masks must be 2D with the same shape")
        masks.append(np.where(array > 0, 255, 0).astype(np.uint8))

    mask_stack = np.stack([mask > 0 for mask in masks], axis=0)
    coverage = np.count_nonzero(mask_stack, axis=0)
    partition_masks = [
        np.where((mask > 0) & (coverage == 1), 255, 0).astype(np.uint8)
        for mask in masks
    ]
    seed_masks = [
        _render_seed_mask(mask, text_boxes)
        for mask, text_boxes in zip(masks, text_boxes_by_region)
    ]
    has_seed = np.array([bool(np.any(seed_mask)) for seed_mask in seed_masks])

    overlap = coverage > 1
    if np.any(overlap):
        # An overlap with an unseeded participant is deliberately reserved for
        # nobody.  This prevents a valid neighbour from rendering over a bubble
        # that must be preserved/reviewed.
        all_participants_seeded = np.all(
            (~mask_stack) | has_seed[:, None, None], axis=0
        )
        assignable = overlap & all_participants_seeded
        if np.any(assignable):
            distances = []
            for seed_mask, seeded in zip(seed_masks, has_seed):
                if not seeded:
                    distances.append(np.full(shape, np.inf, dtype=np.float32))
                    continue
                distance_input = np.where(seed_mask > 0, 0, 1).astype(np.uint8)
                distances.append(
                    cv2.distanceTransform(distance_input, cv2.DIST_L2, 5)
                )
            distance_stack = np.stack(distances, axis=0)
            candidate_distances = np.where(mask_stack, distance_stack, np.inf)
            owners = np.argmin(candidate_distances, axis=0)
            for index, partition_mask in enumerate(partition_masks):
                partition_mask[assignable & (owners == index)] = 255

    results: list[PartitionedRenderZone] = []
    empty_mask = np.zeros(shape, dtype=np.uint8)
    for partition_mask, seed_mask, seeded in zip(
        partition_masks, seed_masks, has_seed
    ):
        if not seeded:
            results.append(
                PartitionedRenderZone(
                    partition_mask=partition_mask,
                    render_mask=empty_mask.copy(),
                    polygon=(),
                    valid=False,
                    failure_reason="missing_text_seed",
                )
            )
            continue

        zone_inset = inset
        if zone_inset is None:
            bbox = _bbox_from_mask(partition_mask)
            short_side = (
                min(bbox[2] - bbox[0], bbox[3] - bbox[1]) if bbox else 0
            )
            zone_inset = max(6, int(round(short_side * 0.03)))
        if zone_inset:
            kernel_size = max(3, zone_inset * 2 + 1)
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
            )
            eroded = cv2.erode(partition_mask, kernel, iterations=1)
        else:
            eroded = partition_mask.copy()

        component, failure = _selected_seed_component(eroded, seed_mask)
        if component is None:
            results.append(
                PartitionedRenderZone(
                    partition_mask=partition_mask,
                    render_mask=empty_mask.copy(),
                    polygon=(),
                    valid=False,
                    failure_reason=failure,
                )
            )
            continue

        bbox = _bbox_from_mask(component)
        area = int(np.count_nonzero(component))
        short_side = min(bbox[2] - bbox[0], bbox[3] - bbox[1]) if bbox else 0
        if area < min_zone_area or short_side < min_short_side:
            results.append(
                PartitionedRenderZone(
                    partition_mask=partition_mask,
                    render_mask=empty_mask.copy(),
                    polygon=(),
                    valid=False,
                    failure_reason="zone_too_small",
                )
            )
            continue

        polygon = _strict_polygon_from_mask(component)
        if len(polygon) < 3:
            results.append(
                PartitionedRenderZone(
                    partition_mask=partition_mask,
                    render_mask=empty_mask.copy(),
                    polygon=(),
                    valid=False,
                    failure_reason="polygon_invalid",
                )
            )
            continue
        results.append(
            PartitionedRenderZone(
                partition_mask=partition_mask,
                render_mask=component,
                polygon=polygon,
                valid=True,
            )
        )
    return tuple(results)
