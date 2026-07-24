import cv2
import numpy as np

from pipeline.bubble_segmentation import partition_overlapping_render_zones


def _rect_mask(shape, x1, y1, x2, y2):
    mask = np.zeros(shape, dtype=np.uint8)
    mask[y1:y2, x1:x2] = 255
    return mask


def _polygon_mask(shape, polygon):
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(polygon, dtype=np.int32)], 255)
    return mask


def test_overlap_is_partitioned_by_nearest_text_seed_only():
    shape = (80, 120)
    left = _rect_mask(shape, 10, 10, 75, 70)
    right = _rect_mask(shape, 45, 10, 110, 70)
    left_before = left.copy()
    right_before = right.copy()

    zones = partition_overlapping_render_zones(
        [left, right],
        [[(20, 25, 30, 55)], [(90, 25, 100, 55)]],
        inset=2,
        min_zone_area=100,
        min_short_side=8,
    )

    assert all(zone.valid for zone in zones)
    assert np.array_equal(left, left_before)
    assert np.array_equal(right, right_before)

    inputs = np.stack([left > 0, right > 0])
    partitions = np.stack([zone.partition_mask > 0 for zone in zones])
    unique = np.count_nonzero(inputs, axis=0) == 1
    overlap = np.count_nonzero(inputs, axis=0) > 1

    # Pixels with one original owner are never reassigned.
    assert np.array_equal(partitions[:, unique], inputs[:, unique])
    # Every fully seeded overlap pixel gets exactly one owner.
    assert np.all(np.count_nonzero(partitions, axis=0)[overlap] == 1)
    assert zones[0].partition_mask[40, 50] == 255
    assert zones[1].partition_mask[40, 50] == 0
    assert zones[0].partition_mask[40, 70] == 0
    assert zones[1].partition_mask[40, 70] == 255

    # Insets and exact contours remain disjoint as masks and as polygons.
    assert not np.any((zones[0].render_mask > 0) & (zones[1].render_mask > 0))
    polygon_masks = [_polygon_mask(shape, zone.polygon) for zone in zones]
    assert not np.any((polygon_masks[0] > 0) & (polygon_masks[1] > 0))
    for zone in zones:
        assert np.all(zone.render_mask[zone.partition_mask == 0] == 0)


def test_unseeded_overlap_is_reserved_and_invalid_zone_fails_closed():
    shape = (80, 120)
    left = _rect_mask(shape, 10, 10, 75, 70)
    right = _rect_mask(shape, 45, 10, 110, 70)

    left_zone, right_zone = partition_overlapping_render_zones(
        [left, right],
        [[(20, 25, 30, 55)], []],
        inset=2,
        min_zone_area=100,
        min_short_side=8,
    )

    overlap = (left > 0) & (right > 0)
    assert left_zone.valid is True
    assert right_zone.valid is False
    assert right_zone.failure_reason == "missing_text_seed"
    assert right_zone.polygon == ()
    assert np.count_nonzero(right_zone.render_mask) == 0
    # The valid neighbour may not consume pixels belonging to an invalid one.
    assert np.count_nonzero(left_zone.partition_mask[overlap]) == 0
    assert np.count_nonzero(right_zone.partition_mask[overlap]) == 0
    # Non-overlap ownership is still represented without mutating source masks.
    assert np.all(right_zone.partition_mask[(right > 0) & ~overlap] == 255)


def test_too_small_eroded_zone_returns_no_render_polygon():
    shape = (40, 40)
    mask = _rect_mask(shape, 10, 10, 30, 30)

    (zone,) = partition_overlapping_render_zones(
        [mask],
        [[(14, 14, 26, 26)]],
        inset=1,
        min_zone_area=500,
        min_short_side=4,
    )

    assert np.array_equal(zone.partition_mask, mask)
    assert zone.valid is False
    assert zone.failure_reason == "zone_too_small"
    assert zone.polygon == ()
    assert np.count_nonzero(zone.render_mask) == 0


def test_empty_after_large_inset_fails_closed():
    shape = (30, 30)
    mask = _rect_mask(shape, 10, 10, 20, 20)

    (zone,) = partition_overlapping_render_zones(
        [mask],
        [[(12, 12, 18, 18)]],
        inset=8,
        min_zone_area=1,
        min_short_side=1,
    )

    assert zone.valid is False
    assert zone.failure_reason in {"empty_after_inset", "seed_outside_render_zone"}
    assert zone.polygon == ()
    assert np.count_nonzero(zone.render_mask) == 0
