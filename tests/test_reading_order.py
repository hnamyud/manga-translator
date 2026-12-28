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


def test_detect_panels_two_column_white_and_dark_gutters():
    import numpy as np
    from pipeline.reading_order import detect_panels

    # White gutters: 2 side-by-side tall panels
    white_page = np.full((600, 500, 3), 255, dtype=np.uint8)
    white_page[40:560, 30:230] = 120
    white_page[40:560, 270:470] = 120
    # Add a thin horizontal noise sliver that must NOT split into a fake panel
    white_page[290:295, 270:470] = 255

    rtl_panels = detect_panels(white_page, direction="rtl")
    ltr_panels = detect_panels(white_page, direction="ltr")
    assert len(rtl_panels) == 2
    assert rtl_panels[0][0] > rtl_panels[1][0]
    assert ltr_panels[0][0] < ltr_panels[1][0]

    # Dark (flashback) gutters: 2 side-by-side tall panels
    dark_page = np.full((600, 500, 3), 10, dtype=np.uint8)
    dark_page[40:560, 30:230] = 180
    dark_page[40:560, 270:470] = 180
    dark_rtl = detect_panels(dark_page, direction="rtl")
    assert len(dark_rtl) == 2
    assert dark_rtl[0][0] > dark_rtl[1][0]


def test_apply_reading_order_panel_aware_rtl_keeps_tall_panel_together():
    import numpy as np
    from pipeline.reading_order import apply_reading_order

    page = np.full((600, 500, 3), 255, dtype=np.uint8)
    page[30:570, 30:230] = 140   # left panel
    page[30:570, 270:470] = 140  # right tall panel

    right_top = make_region("right_top", 1, (320, 80, 420, 150))
    left_mid = make_region("left_mid", 2, (80, 220, 180, 290))
    right_bottom = make_region("right_bottom", 3, (320, 360, 420, 430))

    # Row-only reading order would jump right_top -> left_mid -> right_bottom.
    # Panel-aware RTL MUST read right_top -> right_bottom -> left_mid.
    ordered = apply_reading_order([left_mid, right_bottom, right_top], direction="rtl", image=page)
    assert [region.id for region in ordered] == ["right_top", "right_bottom", "left_mid"]
    assert [region.reading_order for region in ordered] == [1, 2, 3]

    # Explicit panels parameter (LTR) reads left panel first.
    ordered_ltr = apply_reading_order(
        [right_top, right_bottom, left_mid],
        direction="ltr",
        panels=((30, 30, 230, 570), (270, 30, 470, 570)),
    )
    assert [region.id for region in ordered_ltr] == ["left_mid", "right_top", "right_bottom"]
