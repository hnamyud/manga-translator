from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import detect


class DummyReader:
    def detect(self, image):
        return [[[(10, 20), (90, 20), (90, 60), (10, 60)]]]


class BoxesReader:
    def __init__(self, boxes):
        self._boxes = boxes

    def detect(self, image):
        return [self._boxes]


def test_merged_text_box_is_clipped_into_intersecting_bubbles(monkeypatch, tmp_path):
    image_path = tmp_path / "page.png"
    image = np.full((100, 120, 3), 255, dtype=np.uint8)
    import cv2

    cv2.imwrite(str(image_path), image)
    monkeypatch.setattr(detect, "_find_bubble_boxes", lambda image: [(0, 10, 50, 70), (60, 10, 110, 70)])

    regions = detect.detect_regions(image_path, "001", reader=DummyReader())

    assert [region.type for region in regions] == ["dialogue", "dialogue"]
    assert {region.bbox: region.text_boxes for region in regions} == {
        (0, 10, 50, 70): ((10, 20, 50, 60),),
        (60, 10, 110, 70): ((60, 20, 90, 60),),
    }


def test_far_apart_text_groups_inside_one_bubble_are_split(monkeypatch, tmp_path):
    image_path = tmp_path / "page.png"
    image = np.full((160, 220, 3), 255, dtype=np.uint8)
    import cv2

    cv2.imwrite(str(image_path), image)
    bubble_bbox = (20, 20, 200, 140)
    monkeypatch.setattr(detect, "_find_bubble_boxes", lambda image: [bubble_bbox])
    reader = BoxesReader(
        [
            [(30, 30), (60, 30), (60, 60), (30, 60)],
            [(140, 80), (170, 80), (170, 110), (140, 110)],
        ]
    )

    regions = detect.detect_regions(image_path, "001", reader=reader)

    assert len(regions) == 2
    assert [region.type for region in regions] == ["dialogue", "dialogue"]
    assert [(region.bbox, region.bubble_bbox, region.text_boxes) for region in regions] == [
        ((30, 30, 60, 60), None, ((30, 30, 60, 60),)),
        ((140, 80, 170, 110), None, ((140, 80, 170, 110),)),
    ]


def test_close_vertical_columns_inside_one_bubble_stay_one_region(monkeypatch, tmp_path):
    image_path = tmp_path / "page.png"
    image = np.full((180, 180, 3), 255, dtype=np.uint8)
    import cv2

    cv2.imwrite(str(image_path), image)
    bubble_bbox = (20, 20, 160, 160)
    monkeypatch.setattr(detect, "_find_bubble_boxes", lambda image: [bubble_bbox])
    reader = BoxesReader(
        [
            [(50, 35), (70, 35), (70, 125), (50, 125)],
            [(82, 35), (102, 35), (102, 125), (82, 125)],
        ]
    )

    regions = detect.detect_regions(image_path, "001", reader=reader)

    assert len(regions) == 1
    assert regions[0].type == "dialogue"
    assert regions[0].bbox == bubble_bbox
    assert regions[0].bubble_bbox == bubble_bbox
    assert regions[0].text_boxes == (
        (82, 35, 102, 125),
        (50, 35, 70, 125),
    )


def test_text_box_with_tiny_bubble_overlap_stays_ambient(monkeypatch, tmp_path):
    image_path = tmp_path / "page.png"
    image = np.full((120, 180, 3), 255, dtype=np.uint8)
    import cv2

    cv2.imwrite(str(image_path), image)
    bubble_bbox = (20, 20, 70, 70)
    monkeypatch.setattr(detect, "_find_bubble_boxes", lambda image: [bubble_bbox])
    reader = BoxesReader(
        [
            [(60, 10), (120, 10), (120, 40), (60, 40)],
        ]
    )

    regions = detect.detect_regions(image_path, "001", reader=reader)

    assert len(regions) == 2
    assert {
        (region.type, region.bbox): (region.text_boxes, region.bubble_bbox)
        for region in regions
    } == {
        ("dialogue", bubble_bbox): ((), bubble_bbox),
        ("ambient", (60, 10, 120, 40)): (((60, 10, 120, 40),), None),
    }


def test_unassigned_vertical_text_recovers_surrounding_white_bubble(monkeypatch, tmp_path):
    image_path = tmp_path / "page.png"
    image = np.full((180, 180, 3), 40, dtype=np.uint8)
    import cv2

    cv2.ellipse(image, (90, 90), (45, 60), 0, 0, 360, (255, 255, 255), thickness=-1)
    cv2.rectangle(image, (82, 45), (98, 135), (0, 0, 0), thickness=-1)
    cv2.imwrite(str(image_path), image)
    monkeypatch.setattr(detect, "_find_bubble_boxes", lambda image: [])
    reader = BoxesReader([[(82, 45), (98, 45), (98, 135), (82, 135)]])

    regions = detect.detect_regions(image_path, "001", reader=reader)

    assert len(regions) == 1
    assert regions[0].type == "dialogue"
    assert regions[0].text_boxes == ((82, 45, 98, 135),)
    assert regions[0].bubble_bbox is not None
    assert regions[0].bubble_bbox[0] < 60
    assert regions[0].bubble_bbox[1] < 40
    assert regions[0].bubble_bbox[2] > 120
    assert regions[0].bubble_bbox[3] > 140


def test_large_ink_heavy_unassigned_text_is_sfx_not_dialogue(monkeypatch, tmp_path):
    image_path = tmp_path / "page.png"
    image = np.full((220, 220, 3), 255, dtype=np.uint8)
    import cv2

    cv2.rectangle(image, (35, 35), (185, 185), (0, 0, 0), thickness=-1)
    cv2.imwrite(str(image_path), image)
    monkeypatch.setattr(detect, "_find_bubble_boxes", lambda image: [])
    reader = BoxesReader([[(35, 35), (185, 35), (185, 185), (35, 185)]])

    regions = detect.detect_regions(image_path, "001", reader=reader)

    assert len(regions) == 1
    assert regions[0].type == "sfx"
    assert regions[0].bubble_bbox is None
