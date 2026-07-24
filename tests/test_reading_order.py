import pytest

from pipeline.models import Region
from pipeline.reading_order import apply_reading_order


def make_region(region_id: str, numeric_id: int, bbox):
    return Region(
        id=region_id,
        numeric_id=numeric_id,
        type="dialogue",
        bbox=bbox,
        polygon=((bbox[0], bbox[1]), (bbox[2], bbox[1]), (bbox[2], bbox[3]), (bbox[0], bbox[3])),
        text_boxes=(bbox,),
    )


def test_apply_reading_order_sorts_rows_rtl():
    regions = [
        make_region("left_top", 1, (10, 10, 30, 30)),
        make_region("right_top", 2, (100, 12, 130, 32)),
        make_region("bottom", 3, (80, 100, 120, 140)),
    ]

    ordered = apply_reading_order(regions, direction="rtl")

    assert [region.id for region in ordered] == ["right_top", "left_top", "bottom"]
    assert [region.numeric_id for region in ordered] == [2, 1, 3]
    assert [region.reading_order for region in ordered] == [1, 2, 3]


def test_apply_reading_order_sorts_rows_ltr():
    regions = [
        make_region("right_top", 1, (100, 12, 130, 32)),
        make_region("left_top", 2, (10, 10, 30, 30)),
    ]

    ordered = apply_reading_order(regions, direction="ltr")

    assert [region.id for region in ordered] == ["left_top", "right_top"]


def test_apply_reading_order_preserves_numeric_id_and_sets_reading_order():
    regions = [
        make_region("left_top", 10, (10, 10, 30, 30)),
        make_region("right_top", 20, (100, 12, 130, 32)),
        make_region("bottom", 30, (80, 100, 120, 140)),
    ]

    ordered = apply_reading_order(regions, direction="rtl")

    assert [region.id for region in ordered] == ["right_top", "left_top", "bottom"]
    assert [region.numeric_id for region in ordered] == [20, 10, 30]
    assert [region.reading_order for region in ordered] == [1, 2, 3]


def test_apply_reading_order_groups_rows_within_tolerance():
    regions = [
        make_region("left", 1, (10, 10, 30, 30)),
        make_region("right", 2, (100, 30, 130, 50)),
        make_region("bottom", 3, (80, 100, 120, 140)),
    ]

    ordered = apply_reading_order(regions, direction="rtl", row_tolerance=30)

    assert [region.id for region in ordered] == ["right", "left", "bottom"]


def test_apply_reading_order_accepts_case_insensitive_direction():
    regions = [
        make_region("right_top", 1, (100, 12, 130, 32)),
        make_region("left_top", 2, (10, 10, 30, 30)),
    ]

    ordered = apply_reading_order(regions, direction="RTL")

    assert [region.id for region in ordered] == ["right_top", "left_top"]


def test_apply_reading_order_rejects_invalid_direction():
    regions = [make_region("only", 1, (10, 10, 30, 30))]

    with pytest.raises(ValueError, match="Unsupported reading direction"):
        apply_reading_order(regions, direction="down")


def test_apply_reading_order_returns_replaced_regions_without_mutating_input():
    regions = [
        make_region("left_top", 10, (10, 10, 30, 30)),
        make_region("right_top", 20, (100, 12, 130, 32)),
    ]
    original_numeric_ids = [region.numeric_id for region in regions]
    original_reading_orders = [region.reading_order for region in regions]

    ordered = apply_reading_order(regions, direction="rtl")

    assert ordered[0] is not regions[1]
    assert ordered[1] is not regions[0]
    assert [region.numeric_id for region in regions] == original_numeric_ids
    assert [region.reading_order for region in regions] == original_reading_orders
    assert [region.reading_order for region in ordered] == [1, 2]
