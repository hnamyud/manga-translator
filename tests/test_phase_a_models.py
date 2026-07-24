from pathlib import Path

from pipeline.models import PageMetadata, Region


def test_page_metadata_round_trips_json(tmp_path: Path):
    page = PageMetadata(
        page_id="001",
        image_path="input/001.png",
        clean_image_path="output/chapter/clean_pages/001.png",
        regions=[
            Region(
                id="p001_b001",
                numeric_id=1,
                type="dialogue",
                bbox=(100, 80, 300, 220),
                polygon=((100, 80), (300, 80), (300, 220), (100, 220)),
                render_polygon=((112, 92), (288, 92), (288, 208), (112, 208)),
                text_boxes=((130, 110, 270, 170),),
                source_text="お前…本気か？",
                confidence=0.91,
                reading_order=1,
                bubble_bbox=(100, 80, 300, 220),
            )
        ],
    )

    out = tmp_path / "001.json"
    page.write_json(out)

    loaded = PageMetadata.read_json(out)

    assert loaded == page
    assert loaded.to_dict()["regions"][0]["bbox"] == [100, 80, 300, 220]
    assert loaded.to_dict()["regions"][0]["render_polygon"] == [[112, 92], [288, 92], [288, 208], [112, 208]]


def test_region_converts_to_legacy_bubble_box():
    region = Region(
        id="p001_b001",
        numeric_id=7,
        type="dialogue",
        bbox=(10, 20, 60, 80),
        polygon=((10, 20), (60, 20), (60, 80), (10, 80)),
        text_boxes=((15, 25, 55, 70),),
        source_text="待って",
        confidence=1.0,
        reading_order=1,
        bubble_bbox=None,
    )

    bubble = region.to_legacy_bubble()

    assert bubble.id == 7
    assert bubble.bbox == (10, 20, 50, 60)
    assert bubble.text_jp == "待って"


def test_region_allows_minimal_construction_with_defaults():
    region = Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(100, 80, 300, 220),
    )

    assert region.polygon == ()
    assert region.render_polygon == ()
    assert region.text_boxes == ()
    assert region.source_text == ""
    assert region.confidence == 0.0
    assert region.reading_order == 0
    assert region.bubble_bbox is None
    assert region.translations == {}
    assert region.render == {}


def test_region_from_dict_rejects_null_required_bbox():
    data = {
        "id": "p001_b001",
        "numeric_id": 1,
        "type": "dialogue",
        "bbox": None,
        "polygon": (),
    }

    try:
        Region.from_dict(data)
    except ValueError as exc:
        assert str(exc) == "Region bbox is required"
    else:
        raise AssertionError("Expected Region.from_dict() to reject null bbox")


def test_region_from_dict_uses_default_empty_polygon_when_omitted():
    region = Region.from_dict(
        {
            "id": "p001_b001",
            "numeric_id": 1,
            "type": "dialogue",
            "bbox": (100, 80, 300, 220),
        }
    )

    assert region.polygon == ()


def test_legacy_region_without_text_boxes_migrates_to_review():
    region = Region.from_dict(
        {
            "id": "p006_b001",
            "numeric_id": 1,
            "type": "dialogue",
            "bbox": (0, 0, 428, 1600),
        }
    )

    assert region.processing_state == "review"
    assert region.review_reasons == ["missing_text_boxes"]
    assert region.automatic_processing_enabled is False


def test_legacy_bbox_ocr_opt_in_stays_ready_but_cannot_render_automatically():
    region = Region.from_dict(
        {
            "id": "p006_b001",
            "numeric_id": 1,
            "type": "dialogue",
            "bbox": (0, 0, 428, 1600),
            "render": {"allow_bbox_ocr": True},
        }
    )

    assert region.processing_state == "ready"
    assert region.review_reasons == []
    assert region.automatic_processing_enabled is False


def test_region_review_lifecycle_helpers():
    region = Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(0, 0, 40, 40),
        text_boxes=((5, 5, 35, 35),),
    )

    region.add_review_reason("mask_incomplete")
    assert region.processing_state == "review"
    assert region.review_reasons == ["mask_incomplete"]
    assert region.automatic_processing_enabled is False

    region.clear_review()
    assert region.processing_state == "ready"
    assert region.review_reasons == []
    assert region.automatic_processing_enabled is True


def test_region_from_dict_rejects_null_text_box_entry():
    data = {
        "id": "p001_b001",
        "numeric_id": 1,
        "type": "dialogue",
        "bbox": (100, 80, 300, 220),
        "polygon": (),
        "text_boxes": [None],
    }

    try:
        Region.from_dict(data)
    except ValueError as exc:
        assert str(exc) == "Region text_boxes entries must be non-null bboxes"
    else:
        raise AssertionError("Expected Region.from_dict() to reject null text_boxes entries")


def test_region_from_dict_rejects_unknown_type():
    data = {
        "id": "p001_b001",
        "numeric_id": 1,
        "type": "caption",
        "bbox": (100, 80, 300, 220),
    }

    try:
        Region.from_dict(data)
    except ValueError as exc:
        assert str(exc) == "Region type must be one of: dialogue, sfx, ambient"
    else:
        raise AssertionError("Expected Region.from_dict() to reject unknown type")


def test_region_from_dict_treats_null_optional_maps_as_empty_dicts():
    region = Region.from_dict(
        {
            "id": "p001_b001",
            "numeric_id": 1,
            "type": "dialogue",
            "bbox": (100, 80, 300, 220),
            "translations": None,
            "render": None,
        }
    )

    assert region.translations == {}
    assert region.render == {}


def test_region_direct_init_normalizes_like_from_dict():
    region = Region(
        id="p001_b001",
        numeric_id="1",
        type="dialogue",
        bbox=[100, 80, 300, 220],
        polygon=[[100, 80], [300, 80]],
        text_boxes=[[130, 110, 270, 170]],
        confidence="0.5",
        reading_order="2",
        bubble_bbox=[100, 80, 300, 220],
        translations={"en": "Hi"},
        render={"font_size": 12},
    )

    assert region.numeric_id == 1
    assert region.bbox == (100, 80, 300, 220)
    assert region.polygon == ((100, 80), (300, 80))
    assert region.text_boxes == ((130, 110, 270, 170),)
    assert region.confidence == 0.5
    assert region.reading_order == 2
    assert region.bubble_bbox == (100, 80, 300, 220)
    assert region.translations == {"en": "Hi"}
    assert region.render == {"font_size": 12}


def test_region_direct_init_rejects_invalid_values_like_from_dict():
    cases = [
        (
            {"id": "p001_b001", "numeric_id": 1, "type": "caption", "bbox": (1, 2, 3, 4)},
            "Region type must be one of: dialogue, sfx, ambient",
        ),
        (
            {"id": "p001_b001", "numeric_id": 1, "type": "dialogue", "bbox": None},
            "Region bbox is required",
        ),
        (
            {
                "id": "p001_b001",
                "numeric_id": 1,
                "type": "dialogue",
                "bbox": (1, 2, 3, 4),
                "text_boxes": [None],
            },
            "Region text_boxes entries must be non-null bboxes",
        ),
    ]

    for kwargs, expected in cases:
        try:
            Region(**kwargs)
        except ValueError as exc:
            assert str(exc) == expected
        else:
            raise AssertionError(f"Expected Region(**{kwargs!r}) to raise ValueError")


def test_region_to_dict_returns_detached_optional_maps():
    region = Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(100, 80, 300, 220),
        translations={"en": "Hello"},
        render={"font_size": 12},
    )

    data = region.to_dict()
    data["translations"]["en"] = "Changed"
    data["render"]["font_size"] = 20

    assert region.translations == {"en": "Hello"}
    assert region.render == {"font_size": 12}
