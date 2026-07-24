import numpy as np
import pytest

from pipeline.mask_codec import MaskRLE, decode_page_mask, encode_mask
from pipeline.models import PageMetadata, Region


def test_cropped_rle_round_trip_preserves_holes_notches_and_islands():
    mask = np.zeros((40, 55), dtype=np.uint8)
    mask[4:34, 6:48] = 255
    mask[12:24, 18:31] = 0
    mask[18:21, 6:14] = 0
    mask[37:39, 51:54] = 255

    encoded = encode_mask(mask)

    assert encoded is not None
    assert encoded.origin == (6, 4)
    assert encoded.size == (35, 48)
    assert np.array_equal(decode_page_mask(encoded, mask.shape), mask)
    assert MaskRLE.from_dict(encoded.to_dict()) == encoded


def test_randomized_cropped_rle_round_trip_is_bit_exact():
    rng = np.random.default_rng(20260715)
    for _ in range(100):
        height = int(rng.integers(1, 80))
        width = int(rng.integers(1, 80))
        mask = (rng.random((height, width)) > 0.78).astype(np.uint8) * 255
        mask[int(rng.integers(0, height)), int(rng.integers(0, width))] = 255

        encoded = encode_mask(mask)

        assert encoded is not None
        decoded = decode_page_mask(encoded, mask.shape)
        assert np.count_nonzero(np.bitwise_xor(decoded, mask)) == 0


@pytest.mark.parametrize(
    "payload",
    [
        {"encoding": "unknown", "origin": [0, 0], "size": [1, 1], "counts": [0, 1]},
        {"encoding": "rle-row-major-v1", "origin": [-1, 0], "size": [1, 1], "counts": [0, 1]},
        {"encoding": "rle-row-major-v1", "origin": [0, 0], "size": [1, 2], "counts": [0, 1]},
        {"encoding": "rle-row-major-v1", "origin": [0, 0], "size": [1, 2], "counts": [0, 1, 0, 1]},
    ],
)
def test_cropped_rle_rejects_malformed_payloads(payload):
    with pytest.raises(ValueError):
        MaskRLE.from_dict(payload)


def test_schema_v2_round_trip_keeps_lossless_region_masks():
    mask = np.zeros((30, 40), dtype=np.uint8)
    mask[5:25, 7:34] = 255
    mask[12:18, 16:23] = 0
    encoded = encode_mask(mask)
    region = Region(
        id="r1",
        numeric_id=1,
        type="dialogue",
        bbox=(7, 5, 34, 25),
        polygon=((7, 5), (34, 5), (34, 25), (7, 25)),
        geometry_mask=encoded,
        render_mask=encoded,
        text_boxes=((12, 9, 20, 15),),
        source_text="待",
        geometry_verified=True,
    )
    page = PageMetadata("001", "work.png", "clean.png", [region])

    restored = PageMetadata.from_dict(page.to_dict())

    assert page.schema_version == 2
    assert restored.schema_version == 2
    assert restored.regions[0].processing_state == "ready"
    assert np.array_equal(
        decode_page_mask(restored.regions[0].geometry_mask, mask.shape),
        mask,
    )


def test_schema_v2_missing_mask_fails_closed_but_v1_remains_legacy_compatible():
    payload = {
        "schema_version": 2,
        "page_id": "001",
        "image_path": "work.png",
        "clean_image_path": "clean.png",
        "regions": [
            {
                "id": "r1",
                "numeric_id": 1,
                "type": "dialogue",
                "bbox": [5, 5, 25, 25],
                "polygon": [[5, 5], [25, 5], [25, 25], [5, 25]],
                "text_boxes": [[10, 10, 20, 20]],
                "source_text": "待",
                "geometry_verified": True,
            }
        ],
    }

    v2 = PageMetadata.from_dict(payload)
    payload.pop("schema_version")
    v1 = PageMetadata.from_dict(payload)

    assert v2.regions[0].processing_state == "review"
    assert "mask_incomplete" in v2.regions[0].review_reasons
    assert v1.schema_version == 1
    assert v1.regions[0].processing_state == "ready"


def test_invalid_mask_metadata_marks_region_for_review():
    region = Region.from_dict(
        {
            "id": "r1",
            "numeric_id": 1,
            "type": "dialogue",
            "bbox": [5, 5, 25, 25],
            "polygon": [[5, 5], [25, 5], [25, 25], [5, 25]],
            "geometry_mask": {
                "encoding": "rle-row-major-v1",
                "origin": [5, 5],
                "size": [20, 20],
                "counts": [0, 10],
            },
            "text_boxes": [[10, 10, 20, 20]],
            "geometry_verified": True,
        }
    )

    assert region.geometry_mask is None
    assert region.processing_state == "review"
    assert "mask_invalid" in region.review_reasons
