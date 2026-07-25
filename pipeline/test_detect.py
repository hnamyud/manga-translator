from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import detect
from pipeline.mask_codec import decode_page_mask, encode_mask
from pipeline.models import Region
from pipeline.ocr import classify_recognized_regions, recognize_regions
from pipeline.text_detection import DetectedTextBlock, DetectionBox, PageDetections


class DummyReader:
    def detect(self, image):
        return [[[(10, 20), (90, 20), (90, 60), (10, 60)]]]


class BoxesReader:
    def __init__(self, boxes):
        self._boxes = boxes

    def detect(self, image):
        return [self._boxes]


class StaticDetector:
    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, image):
        return [DetectedTextBlock(box, ()) for box in self.boxes]


class JointDetector:
    def __init__(self, detections):
        self.detections = detections

    def detect(self, image):
        return self.detections


def test_detection_metadata_normalizes_paddle_and_legacy_easyocr_evidence():
    metadata = detect._detection_render_metadata(
        [
            DetectionBox(
                "text_free",
                (10, 10, 40, 30),
                0.70,
                provenance=("onnx_full", "paddleocr_secondary:onnxruntime"),
                evidence_scores=(("onnx_full", 0.70), ("paddleocr", 0.88)),
            ),
            DetectionBox(
                "text_free",
                (50, 10, 80, 30),
                0.65,
                provenance=("easyocr_secondary:easyocr",),
                evidence_scores=(("easyocr", 0.76),),
            ),
        ]
    )

    assert metadata["detection_sources"] == [
        "onnx_full",
        "paddleocr_secondary:onnxruntime",
        "easyocr_secondary:easyocr",
    ]
    assert metadata["detection_evidence"] == {
        "onnx": 0.70,
        "paddleocr": 0.88,
        "easyocr": 0.76,
    }


def _ready_dialogue(
    region_id: str,
    bbox: tuple[int, int, int, int],
    text_box: tuple[int, int, int, int],
) -> Region:
    x1, y1, x2, y2 = bbox
    return Region(
        id=region_id,
        numeric_id=1,
        type="dialogue",
        bbox=bbox,
        polygon=((x1, y1), (x2, y1), (x2, y2), (x1, y2)),
        render_polygon=((x1 + 3, y1 + 3), (x2 - 3, y1 + 3),
                        (x2 - 3, y2 - 3), (x1 + 3, y2 - 3)),
        text_boxes=(text_box,),
        geometry_verified=True,
    )


def test_same_white_bubble_partial_detections_are_merged():
    image = np.full((150, 190, 3), 30, dtype=np.uint8)
    image[20:121, 20:161] = 255
    left = _ready_dialogue("left", (20, 20, 105, 120), (45, 45, 65, 95))
    right = _ready_dialogue("right", (80, 20, 160, 120), (120, 45, 140, 95))

    merged = detect._merge_same_bubble_dialogue_regions(image, [left, right])

    assert len(merged) == 1
    assert merged[0].text_boxes == ((120, 45, 140, 95), (45, 45, 65, 95))
    assert merged[0].bbox == (20, 20, 160, 120)


def test_dark_separator_keeps_touching_bubbles_as_separate_regions():
    import cv2

    image = np.full((150, 190, 3), 30, dtype=np.uint8)
    image[20:121, 20:161] = 255
    cv2.line(image, (92, 20), (92, 120), (0, 0, 0), thickness=3)
    left = _ready_dialogue("left", (20, 20, 105, 120), (45, 45, 65, 95))
    right = _ready_dialogue("right", (80, 20, 160, 120), (120, 45, 140, 95))

    regions = detect._merge_same_bubble_dialogue_regions(image, [left, right])

    assert [region.id for region in regions] == ["left", "right"]


def test_dialogue_merge_unions_lossless_masks_without_filling_shared_hole():
    shape = (90, 130, 3)
    left_mask = np.zeros(shape[:2], dtype=np.uint8)
    right_mask = np.zeros(shape[:2], dtype=np.uint8)
    left_mask[10:80, 10:75] = 255
    right_mask[10:80, 55:120] = 255
    # Both physical supports exclude this structural island.  A largest
    # external polygon would silently fill it during reconstruction.
    left_mask[38:53, 60:71] = 0
    right_mask[38:53, 60:71] = 0
    left = _ready_dialogue("left", (10, 10, 75, 80), (25, 25, 40, 60))
    right = _ready_dialogue("right", (55, 10, 120, 80), (88, 25, 103, 60))
    left.geometry_mask = encode_mask(left_mask)
    right.geometry_mask = encode_mask(right_mask)

    merged = detect._merge_dialogue_pair(shape, left, right)
    exact = decode_page_mask(merged.geometry_mask, shape)
    render = decode_page_mask(merged.render_mask, shape)

    assert exact[30, 30] == 255
    assert exact[30, 100] == 255
    assert exact[45, 65] == 0
    assert render[45, 65] == 0


def test_detect_regions_accepts_pluggable_text_detector(monkeypatch, tmp_path):
    image_path = tmp_path / "page.png"
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    import cv2

    cv2.imwrite(str(image_path), image)
    monkeypatch.setattr(detect, "_find_bubble_boxes", lambda image: [(10, 10, 90, 90)])

    regions = detect.detect_regions(
        image_path,
        "001",
        detector=StaticDetector([(30, 30, 60, 60)]),
    )

    assert len(regions) == 1
    assert regions[0].text_boxes == ((30, 30, 60, 60),)


def test_ambiguous_text_box_is_assigned_to_only_one_bubble(monkeypatch, tmp_path):
    image_path = tmp_path / "page.png"
    image = np.full((100, 120, 3), 255, dtype=np.uint8)
    import cv2

    cv2.imwrite(str(image_path), image)
    monkeypatch.setattr(detect, "_find_bubble_boxes", lambda image: [(0, 10, 50, 70), (60, 10, 110, 70)])

    regions = detect.detect_regions(image_path, "001", reader=DummyReader())

    assert [region.type for region in regions] == ["dialogue", "dialogue"]
    assert {region.bbox: region.text_boxes for region in regions} == {
        (0, 10, 50, 70): ((10, 20, 50, 60),),
        (60, 10, 110, 70): (),
    }
    empty_region = next(region for region in regions if not region.text_boxes)
    assert empty_region.processing_state == "review"
    assert empty_region.review_reasons == ["missing_text_boxes"]


def test_far_apart_text_groups_inside_one_physical_bubble_stay_one_region(monkeypatch, tmp_path):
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

    assert len(regions) == 1
    assert regions[0].type == "dialogue"
    assert (regions[0].bbox, regions[0].bubble_bbox) == (bubble_bbox, bubble_bbox)
    assert set(regions[0].text_boxes) == {
        (30, 30, 60, 60),
        (140, 80, 170, 110),
    }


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


def test_joint_detector_suppresses_strong_duplicate_without_unioning_bbox(tmp_path):
    import cv2

    image_path = tmp_path / "joint.png"
    image = np.full((120, 160, 3), 35, dtype=np.uint8)
    cv2.ellipse(image, (80, 60), (50, 40), 0, 0, 360, (255, 255, 255), -1)
    cv2.rectangle(image, (65, 40), (95, 80), (0, 0, 0), -1)
    cv2.imwrite(str(image_path), image)
    detector = JointDetector(
        PageDetections(
            bubbles=(
                DetectionBox("bubble", (28, 18, 132, 102), 0.91),
                DetectionBox("bubble", (30, 20, 130, 100), 0.82),
            ),
            text_bubbles=(
                DetectionBox("text_bubble", (65, 40, 96, 81), 0.83),
            ),
        )
    )

    regions = detect.detect_regions(image_path, "001", detector=detector)

    assert len(regions) == 1
    assert regions[0].type == "dialogue"
    assert regions[0].bbox == (28, 18, 132, 102)
    assert regions[0].bubble_bbox == regions[0].bbox
    assert regions[0].text_boxes == ((65, 40, 96, 81),)
    assert regions[0].geometry_verified is True
    assert regions[0].processing_state == "review"
    assert regions[0].review_reasons == ["ambiguous_owner"]
    assert 0.86 < regions[0].confidence < 0.88


def test_joint_detector_never_dedupes_bubbles_with_distinct_text_owners(tmp_path):
    import cv2

    image_path = tmp_path / "touching.png"
    image = np.full((160, 180, 3), 30, dtype=np.uint8)
    cv2.ellipse(image, (70, 75), (50, 55), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(image, (120, 75), (50, 55), 0, 0, 360, (255, 255, 255), -1)
    cv2.rectangle(image, (25, 45), (54, 95), (0, 0, 0), -1)
    cv2.rectangle(image, (116, 45), (145, 95), (0, 0, 0), -1)
    cv2.imwrite(str(image_path), image)
    left_text = DetectionBox("text_bubble", (25, 45, 55, 96), 0.91)
    right_text = DetectionBox("text_bubble", (116, 45, 146, 96), 0.90)
    detector = JointDetector(
        PageDetections(
            # IoU is above 0.50, but each bubble has a different exclusive text.
            bubbles=(
                DetectionBox("bubble", (20, 20, 120, 130), 0.94),
                DetectionBox("bubble", (50, 20, 150, 130), 0.93),
            ),
            text_bubbles=(left_text, right_text),
        )
    )

    regions = detect.detect_regions(image_path, "001", detector=detector)

    assert len(regions) == 2
    assert {region.bbox for region in regions} == {
        (20, 20, 120, 130),
        (50, 20, 150, 130),
    }
    assert {region.text_boxes for region in regions} == {
        ((25, 45, 55, 96),),
        ((116, 45, 146, 96),),
    }
    assert all(region.processing_state == "ready" for region in regions)
    assert all(region.geometry_verified is True for region in regions)

    render_masks = []
    for region in regions:
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [np.asarray(region.render_polygon, dtype=np.int32)], 255)
        render_masks.append(mask)
    assert not np.any((render_masks[0] > 0) & (render_masks[1] > 0))

    ocr_parts = iter(("A", "B"))
    recognized = recognize_regions(
        image_path,
        regions,
        recognizer=lambda _crop: next(ocr_parts),
    )
    assert [region.source_text for region in recognized] == ["A", "B"]
    assert all(region.source_text != "AB" for region in recognized)


def test_joint_detector_keeps_multiple_columns_from_one_raw_bubble(tmp_path):
    import cv2

    image_path = tmp_path / "two-columns.png"
    image = np.full((400, 400, 3), 30, dtype=np.uint8)
    cv2.ellipse(image, (200, 200), (140, 150), 0, 0, 360, (255, 255, 255), -1)
    cv2.rectangle(image, (140, 120), (165, 280), (0, 0, 0), -1)
    cv2.rectangle(image, (190, 120), (215, 280), (0, 0, 0), -1)
    cv2.imwrite(str(image_path), image)
    detector = JointDetector(
        PageDetections(
            bubbles=(DetectionBox("bubble", (60, 50, 340, 350), 0.94),),
            text_bubbles=(
                DetectionBox("text_bubble", (140, 120, 166, 281), 0.89),
                DetectionBox("text_bubble", (190, 120, 216, 281), 0.91),
            ),
        )
    )

    regions = detect.detect_regions(image_path, "001", detector=detector)

    assert len(regions) == 1
    assert regions[0].text_boxes == (
        (190, 120, 216, 281),
        (140, 120, 166, 281),
    )
    assert regions[0].geometry_verified is True
    assert regions[0].processing_state == "ready"


def test_owner_bearing_duplicate_beats_higher_score_empty_box(tmp_path):
    import cv2

    image_path = tmp_path / "owner-first.png"
    image = np.full((150, 170, 3), 30, dtype=np.uint8)
    cv2.ellipse(image, (80, 75), (55, 55), 0, 0, 360, (255, 255, 255), -1)
    cv2.rectangle(image, (70, 55), (90, 95), (0, 0, 0), -1)
    cv2.imwrite(str(image_path), image)
    detector = JointDetector(
        PageDetections(
            bubbles=(
                DetectionBox("bubble", (30, 25, 130, 125), 0.70),
                DetectionBox("bubble", (15, 15, 155, 135), 0.96),
            ),
            text_bubbles=(DetectionBox("text_bubble", (70, 55, 91, 96), 0.90),),
        )
    )

    regions = detect.detect_regions(image_path, "001", detector=detector)

    assert len(regions) == 1
    assert regions[0].bbox == (30, 25, 130, 125)
    assert regions[0].bubble_bbox == (30, 25, 130, 125)


def test_raw_ownership_marks_both_close_candidates_ambiguous():
    bubbles = (
        DetectionBox("bubble", (10, 10, 100, 100), 0.90),
        DetectionBox("bubble", (12, 12, 102, 102), 0.80),
    )
    text = DetectionBox("text_bubble", (35, 35, 65, 65), 0.90)

    assigned, ambiguous, unmatched = detect._assign_text_to_raw_bubbles(
        bubbles,
        (text,),
        containment_threshold=0.60,
        ambiguity_margin=0.10,
    )

    assert sum(len(items) for items in assigned.values()) == 1
    assert ambiguous == {0, 1}
    assert unmatched == []


def test_greedy_duplicate_suppression_is_not_transitive():
    bubbles = (
        DetectionBox("bubble", (0, 0, 100, 100), 0.90),
        DetectionBox("bubble", (20, 0, 120, 100), 0.80),
        DetectionBox("bubble", (40, 0, 140, 100), 0.70),
    )
    assigned = {0: [], 1: [], 2: []}

    kept = detect._dedupe_raw_bubbles(
        bubbles,
        assigned,
        iou_threshold=0.50,
        containment_threshold=0.85,
    )

    assert kept == [0, 2]


def test_joint_detector_low_aggregate_confidence_is_review_only(tmp_path):
    import cv2

    image_path = tmp_path / "low.png"
    image = np.full((120, 160, 3), 35, dtype=np.uint8)
    cv2.ellipse(image, (80, 60), (50, 40), 0, 0, 360, (255, 255, 255), -1)
    cv2.rectangle(image, (65, 40), (95, 80), (0, 0, 0), -1)
    cv2.imwrite(str(image_path), image)
    detector = JointDetector(
        PageDetections(
            bubbles=(DetectionBox("bubble", (28, 18, 132, 102), 0.58),),
            text_bubbles=(DetectionBox("text_bubble", (65, 40, 96, 81), 0.56),),
        )
    )

    region = detect.detect_regions(image_path, "001", detector=detector)[0]

    assert region.processing_state == "review"
    assert "low_confidence" in region.review_reasons
    assert region.automatic_processing_enabled is False


def test_joint_detector_drops_tiny_bottom_corner_page_number(tmp_path):
    import cv2

    image_path = tmp_path / "page-number.png"
    image = np.full((200, 120, 3), 255, dtype=np.uint8)
    cv2.imwrite(str(image_path), image)
    detector = JointDetector(
        PageDetections(
            bubbles=(DetectionBox("bubble", (100, 180, 119, 199), 0.90),),
            text_bubbles=(DetectionBox("text_bubble", (105, 184, 116, 197), 0.80),),
        )
    )

    assert detect.detect_regions(image_path, "001", detector=detector) == []


def test_joint_cross_class_text_duplicate_becomes_one_free_text_region(tmp_path):
    import cv2

    image_path = tmp_path / "cross-class.png"
    image = np.full((200, 220, 3), 255, dtype=np.uint8)
    cv2.imwrite(str(image_path), image)
    bbox = (80, 50, 180, 90)
    detector = JointDetector(
        PageDetections(
            bubbles=(DetectionBox("bubble", (70, 40, 190, 100), 0.59),),
            text_bubbles=(DetectionBox("text_bubble", bbox, 0.58),),
            text_free=(DetectionBox("text_free", bbox, 0.72),),
        )
    )

    regions = detect.detect_regions(
        image_path, "001", detector=detector, source_lang="en"
    )

    assert len(regions) == 1
    assert regions[0].id == "p001_t001"
    assert regions[0].type == "ambient"
    assert regions[0].bbox == bbox
    assert "class_conflict" not in regions[0].review_reasons


def test_non_english_duplicate_of_owned_text_box_yields_one_region(tmp_path):
    """A text_free twin of an already-owned text box is not a second Region.

    Cross-class fusion stays disabled outside the English quality profile, so
    the detector still reports the same physical text box as both
    ``text_bubble`` and ``text_free``.  Keeping both produced two Regions that
    rendered the same sentence twice into one bubble (observed on JA page 007).
    """
    import cv2

    image_path = tmp_path / "cross-class-ja.png"
    image = np.full((200, 220, 3), 255, dtype=np.uint8)
    cv2.imwrite(str(image_path), image)
    bbox = (80, 50, 180, 90)
    detector = JointDetector(
        PageDetections(
            bubbles=(DetectionBox("bubble", (70, 40, 190, 100), 0.59),),
            text_bubbles=(DetectionBox("text_bubble", bbox, 0.58),),
            text_free=(DetectionBox("text_free", bbox, 0.72),),
        )
    )

    regions = detect.detect_regions(
        image_path, "001", detector=detector, source_lang="ja"
    )

    assert len(regions) == 1
    assert regions[0].type == "dialogue"
    assert regions[0].bubble_bbox == (70, 40, 190, 100)


def test_non_english_free_text_outside_a_bubble_stays_its_own_region(tmp_path):
    """The duplicate guard may only drop text a bubble Region already owns."""
    import cv2

    image_path = tmp_path / "cross-class-ja-separate.png"
    image = np.full((200, 220, 3), 255, dtype=np.uint8)
    cv2.imwrite(str(image_path), image)
    owned_bbox = (80, 30, 180, 70)
    free_bbox = (20, 120, 120, 170)
    detector = JointDetector(
        PageDetections(
            bubbles=(DetectionBox("bubble", (70, 20, 190, 80), 0.59),),
            text_bubbles=(DetectionBox("text_bubble", owned_bbox, 0.58),),
            text_free=(DetectionBox("text_free", free_bbox, 0.72),),
        )
    )

    regions = detect.detect_regions(
        image_path, "001", detector=detector, source_lang="ja"
    )

    assert len(regions) == 2
    assert {region.type for region in regions} == {"ambient", "dialogue"}


def test_english_legacy_profile_resolves_cross_class_duplicate_without_fusion(
    tmp_path,
    monkeypatch,
):
    """The legacy profile still skips fusion, so the bubble keeps the text.

    Under the quality profile fusion collapses the pair at detection level and
    the surviving candidate is the ``text_free`` one, producing an ambient
    ``p001_t001``.  With fusion off the bubble owns its ``text_bubble`` and the
    duplicate is dropped later, producing a dialogue ``p001_b001`` instead.
    Either way one physical text box may only become one Region.
    """
    import cv2

    image_path = tmp_path / "cross-class-en-legacy.png"
    image = np.full((200, 220, 3), 255, dtype=np.uint8)
    cv2.imwrite(str(image_path), image)
    bbox = (80, 50, 180, 90)
    detector = JointDetector(
        PageDetections(
            bubbles=(DetectionBox("bubble", (70, 40, 190, 100), 0.59),),
            text_bubbles=(DetectionBox("text_bubble", bbox, 0.58),),
            text_free=(DetectionBox("text_free", bbox, 0.72),),
        )
    )
    monkeypatch.setattr(
        "pipeline.detect.load",
        lambda: {"text_detection": {"english_profile": "legacy"}},
    )

    regions = detect.detect_regions(
        image_path, "001", detector=detector, source_lang="en"
    )

    assert len(regions) == 1
    assert regions[0].id == "p001_b001"
    assert regions[0].type == "dialogue"
    assert regions[0].bubble_bbox == (70, 40, 190, 100)


def test_english_owned_dense_text_defers_sfx_decision_until_ocr(tmp_path):
    import cv2

    image_path = tmp_path / "owned-english.png"
    image = np.full((180, 220, 3), 255, dtype=np.uint8)
    image[45:135, 55:165] = 0
    cv2.imwrite(str(image_path), image)
    detector = JointDetector(
        PageDetections(
            bubbles=(DetectionBox("bubble", (25, 20, 195, 160), 0.94),),
            text_bubbles=(DetectionBox("text_bubble", (55, 45, 165, 135), 0.90),),
        )
    )

    regions = detect.detect_regions(
        image_path, "001", detector=detector, source_lang="en"
    )

    assert len(regions) == 1
    assert regions[0].type == "dialogue"
    assert regions[0].bubble_bbox == (25, 20, 195, 160)


def test_japanese_owned_dense_text_keeps_legacy_pre_ocr_sfx_decision(tmp_path):
    import cv2

    image_path = tmp_path / "owned-japanese.png"
    image = np.full((180, 220, 3), 255, dtype=np.uint8)
    image[45:135, 55:165] = 0
    cv2.imwrite(str(image_path), image)
    detector = JointDetector(
        PageDetections(
            bubbles=(DetectionBox("bubble", (25, 20, 195, 160), 0.94),),
            text_bubbles=(DetectionBox("text_bubble", (55, 45, 165, 135), 0.90),),
        )
    )

    regions = detect.detect_regions(
        image_path, "001", detector=detector, source_lang="ja"
    )

    assert len(regions) == 1
    assert regions[0].type == "sfx"
    assert regions[0].bubble_bbox is None


def test_joint_free_text_keeps_easyocr_child_boxes_and_detection_text(tmp_path):
    import cv2

    image_path = tmp_path / "ambient-lines.png"
    image = np.full((300, 300, 3), 255, dtype=np.uint8)
    cv2.imwrite(str(image_path), image)
    child_boxes = ((40, 45, 150, 65), (42, 75, 160, 95))
    detector = JointDetector(
        PageDetections(
            text_free=(
                DetectionBox(
                    "text_free",
                    (38, 40, 162, 100),
                    0.84,
                    provenance=("onnx_full", "easyocr_secondary:easyocr"),
                    evidence_scores=(("onnx_full", 0.76), ("easyocr", 0.90)),
                    text_boxes=child_boxes,
                    text="WE ARE STILL HERE",
                ),
            ),
        )
    )

    regions = detect.detect_regions(image_path, "001", detector=detector)

    assert len(regions) == 1
    assert regions[0].type == "ambient"
    assert regions[0].text_boxes == child_boxes
    assert regions[0].render["detection_text"] == "WE ARE STILL HERE"


def test_adjacent_bubble_dialogue_and_cough_finish_as_separate_regions(tmp_path):
    import cv2

    image_path = tmp_path / "dialogue-cough.png"
    image = np.full((1500, 1000, 3), 255, dtype=np.uint8)
    dialogue_boxes = (
        (492, 606, 566, 630),
        (484, 628, 576, 652),
        (494, 650, 564, 674),
    )
    cough_boxes = ((525, 696, 647, 757), (511, 749, 629, 793))
    for x1, y1, x2, y2 in (*dialogue_boxes, *cough_boxes):
        cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), (0, 0, 0), -1)
    cv2.imwrite(str(image_path), image)
    detector = JointDetector(
        PageDetections(
            bubbles=(DetectionBox("bubble", (469, 535, 584, 725), 0.93),),
            text_bubbles=(
                DetectionBox(
                    "text_bubble",
                    (482, 602, 579, 678),
                    0.92,
                    provenance=("onnx_full", "easyocr_secondary:easyocr"),
                    evidence_scores=(("onnx_full", 0.92), ("easyocr", 0.90)),
                    text_boxes=dialogue_boxes,
                    text="WHERE'D THAT COME FROM?",
                ),
            ),
            text_free=(
                DetectionBox(
                    "text_free",
                    (507, 707, 645, 800),
                    0.79,
                    provenance=("onnx_full", "easyocr_secondary:easyocr"),
                    evidence_scores=(("onnx_full", 0.71), ("easyocr", 0.83)),
                    text_boxes=cough_boxes,
                    text="COUGH COUGH",
                ),
            ),
        )
    )
    recognized_parts = iter(("WHERE'D", "THAT COME", "FROM?", "COUGH", "COUGH"))

    detected = detect.detect_regions(
        image_path, "001", detector=detector, source_lang="en"
    )
    recognized = recognize_regions(
        image_path,
        detected,
        "en",
        recognizer=lambda _crop: next(recognized_parts),
    )
    classified = classify_recognized_regions(image, recognized, "en")

    assert len(classified) == 2
    dialogue = next(region for region in classified if region.type == "dialogue")
    cough = next(region for region in classified if region.type == "sfx")
    assert dialogue.source_text == "WHERE'D THAT COME FROM?"
    assert dialogue.text_boxes == dialogue_boxes
    assert cough.source_text == "COUGH COUGH"
    assert cough.text_boxes == cough_boxes
    assert cough.bubble_bbox is None
