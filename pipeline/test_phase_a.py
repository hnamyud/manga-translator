import numpy as np

from pipeline.models import Region
from pipeline.phase_a import _detect_overlay


def test_detect_overlay_draws_region_bbox_and_text_boxes():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    region = Region(
        id="p001_t001",
        numeric_id=1,
        type="ambient",
        bbox=(10, 10, 90, 90),
        polygon=((10, 10), (90, 10), (90, 90), (10, 90)),
        text_boxes=((30, 30, 50, 50),),
        bubble_bbox=None,
    )

    overlay = _detect_overlay(image, [region])

    assert tuple(overlay[10, 10]) == (0, 0, 255)
    assert tuple(overlay[30, 30]) == (0, 255, 0)
