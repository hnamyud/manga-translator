import cv2
import numpy as np

from pipeline.bubble_segmentation import (
    _polygon_from_mask,
    make_bubble_mask,
    refine_bubble_geometry,
    segment_bubbles,
)
from pipeline.models import Region
from pipeline.mask_codec import encode_mask


def test_segment_bubbles_requires_text_seed():
    image = np.full((120, 160, 3), 255, dtype=np.uint8)
    cv2.ellipse(image, (80, 60), (45, 30), 0, 0, 360, (255, 255, 255), thickness=-1)

    assert segment_bubbles(image, []) == []


def test_polygon_from_mask_preserves_narrow_boundary_notch():
    mask = np.zeros((220, 220), dtype=np.uint8)
    cv2.rectangle(mask, (20, 20), (200, 200), 255, thickness=-1)
    # A small seam-like notch would be bridged by a 1%-of-perimeter polygon
    # approximation even though it is important for protecting bubble ink.
    cv2.rectangle(mask, (20, 96), (31, 104), 0, thickness=-1)

    polygon = _polygon_from_mask(mask)
    rebuilt = np.zeros_like(mask)
    cv2.fillPoly(rebuilt, [np.asarray(polygon, dtype=np.int32)], 255)

    assert rebuilt[100, 25] == 0
    assert np.array_equal(rebuilt, mask)


def test_segment_bubbles_returns_oval_interior_polygon():
    image = np.full((120, 160, 3), 40, dtype=np.uint8)
    cv2.ellipse(image, (80, 60), (45, 30), 0, 0, 360, (255, 255, 255), thickness=-1)
    text_boxes = [(70, 50, 90, 70)]

    segments = segment_bubbles(image, text_boxes)

    assert len(segments) == 1
    segment = segments[0]
    assert segment.bbox[0] < 45
    assert segment.bbox[1] < 35
    assert segment.bbox[2] > 115
    assert segment.bbox[3] > 85
    assert len(segment.polygon) >= 8
    assert segment.mask[60, 80] == 255
    assert segment.mask[30, 30] == 0


def test_segment_bubbles_keeps_jagged_scroll_shape():
    image = np.full((120, 120, 3), 20, dtype=np.uint8)
    points = np.array(
        [
            [35, 18],
            [82, 18],
            [88, 30],
            [82, 38],
            [92, 50],
            [82, 62],
            [88, 76],
            [75, 96],
            [38, 96],
            [28, 78],
            [34, 62],
            [26, 48],
            [34, 34],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(image, [points], (255, 255, 255))

    segments = segment_bubbles(image, [(48, 36, 68, 76)])

    assert len(segments) == 1
    assert len(segments[0].polygon) >= 8
    assert segments[0].mask[50, 90] == 255
    assert segments[0].mask[25, 25] == 0


def test_segment_bubbles_splits_touching_component_by_text_instances():
    image = np.full((120, 220, 3), 35, dtype=np.uint8)
    cv2.ellipse(image, (70, 60), (45, 36), 0, 0, 360, (255, 255, 255), thickness=-1)
    cv2.ellipse(image, (145, 60), (45, 36), 0, 0, 360, (255, 255, 255), thickness=-1)
    cv2.rectangle(image, (105, 48), (111, 72), (255, 255, 255), thickness=-1)

    segments = segment_bubbles(image, [(55, 45, 75, 75), (135, 45, 155, 75)])
    left, right = sorted(segments, key=lambda segment: segment.bbox[0])

    assert len(segments) == 2
    assert left.bbox[2] <= 115
    assert right.bbox[0] >= 100
    assert left.mask[60, 70] == 255
    assert left.mask[60, 145] == 0
    assert right.mask[60, 145] == 255
    assert right.mask[60, 70] == 0


def test_segment_bubbles_ignores_tiny_white_marks_inside_large_text_box():
    image = np.full((120, 160, 3), 20, dtype=np.uint8)
    cv2.circle(image, (70, 55), 6, (255, 255, 255), thickness=-1)
    cv2.circle(image, (90, 70), 5, (255, 255, 255), thickness=-1)

    segments = segment_bubbles(image, [(45, 35, 115, 90)])

    assert segments == []


def test_segment_bubbles_recovers_bubble_inside_large_white_panel():
    image = np.full((140, 180, 3), 30, dtype=np.uint8)
    cv2.rectangle(image, (0, 0), (179, 139), (255, 255, 255), thickness=-1)
    cv2.rectangle(image, (0, 95), (179, 139), (30, 30, 30), thickness=-1)
    points = np.array([[55, 20], [125, 20], [135, 35], [128, 88], [55, 88], [45, 35]], dtype=np.int32)
    cv2.fillPoly(image, [points], (255, 255, 255))
    cv2.polylines(image, [points], isClosed=True, color=(0, 0, 0), thickness=2)
    cv2.rectangle(image, (78, 38), (100, 70), (0, 0, 0), thickness=-1)

    segments = segment_bubbles(image, [(78, 38, 100, 70)])

    assert len(segments) == 1
    assert segments[0].bbox[0] <= 55
    assert segments[0].bbox[2] >= 125
    assert segments[0].bbox[3] < 100


def test_local_refinement_fills_text_ink_and_verifies_bubble():
    image = np.full((120, 160, 3), 30, dtype=np.uint8)
    cv2.ellipse(image, (80, 60), (45, 32), 0, 0, 360, (255, 255, 255), -1)
    cv2.rectangle(image, (68, 42), (92, 78), (0, 0, 0), -1)

    segment = refine_bubble_geometry(image, (30, 20, 130, 100), [(68, 42, 93, 79)])

    assert segment.geometry_verified is True
    assert segment.mask[60, 80] == 255
    assert len(segment.polygon) >= 3


def test_local_refinement_fails_closed_on_unbounded_white_crop():
    image = np.full((120, 160, 3), 255, dtype=np.uint8)

    segment = refine_bubble_geometry(image, (30, 20, 130, 100), [(68, 42, 93, 79)])

    assert segment.geometry_verified is False
    assert segment.bbox == (30, 20, 130, 100)


def test_debug_bubble_mask_only_contains_verified_dialogue():
    regions = [
        Region(
            id="dialogue",
            numeric_id=1,
            type="dialogue",
            bbox=(10, 10, 40, 40),
            polygon=((10, 10), (40, 10), (40, 40), (10, 40)),
            geometry_verified=True,
        ),
        Region(
            id="ambient",
            numeric_id=2,
            type="ambient",
            bbox=(50, 10, 80, 40),
            polygon=((50, 10), (80, 10), (80, 40), (50, 40)),
            geometry_verified=True,
        ),
        Region(
            id="review",
            numeric_id=3,
            type="dialogue",
            bbox=(90, 10, 120, 40),
            polygon=((90, 10), (120, 10), (120, 40), (90, 40)),
            geometry_verified=False,
        ),
    ]

    mask = make_bubble_mask((60, 140, 3), regions)

    assert mask[20, 20] == 255
    assert mask[20, 60] == 0
    assert mask[20, 100] == 0


def test_debug_bubble_mask_prefers_lossless_geometry_over_polygon_fill():
    exact = np.zeros((60, 80), dtype=np.uint8)
    exact[10:51, 10:71] = 255
    cv2.circle(exact, (40, 30), 8, 0, thickness=-1)
    region = Region(
        id="dialogue",
        numeric_id=1,
        type="dialogue",
        bbox=(10, 10, 71, 51),
        # The preview deliberately cannot describe the internal hole.
        polygon=((10, 10), (70, 10), (70, 50), (10, 50)),
        geometry_mask=encode_mask(exact),
        text_boxes=((20, 20, 28, 35),),
        source_text="待",
        geometry_verified=True,
    )

    mask = make_bubble_mask(exact.shape, [region])

    assert mask[20, 20] == 255
    assert mask[30, 40] == 0
    assert np.array_equal(mask, exact)
