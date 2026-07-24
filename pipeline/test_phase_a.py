import numpy as np
import cv2

from pipeline.models import Region
from pipeline.ocr import recognize_regions
from pipeline.phase_a import _detect_overlay


def test_detect_overlay_draws_region_bbox_and_text_boxes():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    region = Region(
        id="p001_t001",
        numeric_id=1,
        type="ambient",
        bbox=(10, 10, 90, 90),
        polygon=((10, 10), (90, 10), (90, 90), (10, 90)),
        render_polygon=((20, 20), (80, 20), (80, 80), (20, 80)),
        text_boxes=((30, 30, 50, 50),),
        bubble_bbox=None,
    )

    overlay = _detect_overlay(image, [region])

    assert tuple(overlay[10, 10]) == (0, 215, 255)
    assert tuple(overlay[20, 20]) == (255, 255, 0)
    assert tuple(overlay[30, 30]) == (0, 215, 255)


def test_recognize_regions_does_not_load_ocr_for_empty_page(tmp_path, monkeypatch):
    image_path = tmp_path / "empty.png"
    cv2.imwrite(str(image_path), np.full((20, 20, 3), 255, dtype=np.uint8))
    monkeypatch.setattr(
        "pipeline.ocr._get_recognizer",
        lambda _lang: (_ for _ in ()).throw(AssertionError("OCR should stay lazy")),
    )

    assert recognize_regions(image_path, [], source_lang="ja") == []
