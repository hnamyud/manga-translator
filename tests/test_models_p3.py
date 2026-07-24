from __future__ import annotations

import cv2
import numpy as np

from pipeline.detect import _assign_layout_groups, _merge_dialogue_pair
from pipeline.mask_codec import encode_mask
from pipeline.models import Region, TextSpan, TranslationSegment


def _region(region_id: str, mask: np.ndarray, box, span_text: str) -> Region:
    span = TextSpan(f"{region_id}:source", box, span_text, 0.9, 1)
    return Region(
        id=region_id,
        numeric_id=1,
        type="dialogue",
        bbox=(0, 0, mask.shape[1], mask.shape[0]),
        geometry_mask=encode_mask(mask),
        render_mask=encode_mask(mask),
        text_boxes=(box,),
        spans=(span,),
        source_text=span_text,
        geometry_verified=True,
    )


def test_text_spans_and_semantic_segments_round_trip():
    mask = np.zeros((40, 60), np.uint8)
    mask[5:35, 5:55] = 255
    region = _region("r1", mask, (10, 10, 20, 25), "一")
    region.layout_group_id = "layout:r1"
    region.translation_segments["vi"] = [
        TranslationSegment("seg-1", "Một", ("r1:source",))
    ]
    region.spans = (
        TextSpan(
            id="r1:source",
            bbox=(10, 10, 20, 25),
            text="一",
            confidence=0.9,
            reading_order=1,
            ocr_confidence=0.87,
        ),
    )
    region.translation_diagnostics["vi"] = {
        "status": "translated",
        "stage": "initial",
        "attempts": 1,
        "errors": [],
    }

    restored = Region.from_dict(region.to_dict())

    assert restored.spans == region.spans
    assert restored.text_boxes == tuple(span.bbox for span in restored.spans)
    assert restored.layout_group_id == "layout:r1"
    assert restored.translation_segments["vi"] == region.translation_segments["vi"]
    assert restored.spans[0].ocr_confidence == 0.87
    assert restored.translation_diagnostics == region.translation_diagnostics


def test_remove_review_reason_preserves_other_safety_reasons():
    region = Region(
        id="r-review",
        numeric_id=1,
        type="dialogue",
        bbox=(0, 0, 20, 20),
        text_boxes=((2, 2, 18, 18),),
        processing_state="review",
        review_reasons=["translation_invalid", "mask_incomplete"],
    )

    region.remove_review_reason("translation_invalid")

    assert region.processing_state == "review"
    assert region.review_reasons == ["mask_incomplete"]


def test_same_physical_bubble_union_keeps_child_span_ids():
    left_mask = np.zeros((50, 80), np.uint8)
    right_mask = np.zeros_like(left_mask)
    cv2.circle(left_mask, (28, 25), 20, 255, -1)
    cv2.circle(right_mask, (50, 25), 20, 255, -1)
    left = _region("left", left_mask, (16, 15, 26, 30), "一")
    right = _region("right", right_mask, (48, 15, 58, 30), "二")

    merged = _merge_dialogue_pair(left_mask.shape, left, right)

    assert {span.id for span in merged.spans} == {"left:source", "right:source"}
    assert np.array_equal(
        cv2.bitwise_or(left_mask, right_mask),
        __import__("pipeline.mask_codec", fromlist=["decode_page_mask"]).decode_page_mask(
            merged.geometry_mask, left_mask.shape
        ),
    )


def test_touching_bubbles_remain_distinct_but_share_layout_group():
    first_mask = np.zeros((60, 100), np.uint8)
    second_mask = np.zeros_like(first_mask)
    first_mask[10:50, 10:50] = 255
    second_mask[10:50, 51:91] = 255
    first = _region("a", first_mask, (20, 20, 30, 30), "一")
    second = _region("b", second_mask, (65, 20, 75, 30), "二")

    _assign_layout_groups(first_mask.shape, [first, second])

    assert first.id != second.id
    assert first.layout_group_id == second.layout_group_id
