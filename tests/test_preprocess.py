from pathlib import Path

from PIL import Image, ImageDraw

from pipeline.preprocess import preprocess_image


def test_preprocess_outputs_rgb_png_and_upscales_small_page(tmp_path: Path):
    src = tmp_path / "small.webp"
    Image.new("RGB", (400, 600), "white").save(src)

    pages = preprocess_image(src, tmp_path / "work", page_index=1)

    assert len(pages) == 1
    assert pages[0].page_id == "001"
    with Image.open(pages[0].image_path) as image:
        assert image.mode == "RGB"
        assert image.size == (667, 1000)
        assert Path(pages[0].image_path).suffix == ".png"


def test_preprocess_splits_double_page_spread(tmp_path: Path):
    src = tmp_path / "spread.png"
    Image.new("RGB", (2200, 1000), "white").save(src)

    pages = preprocess_image(
        src,
        tmp_path / "work",
        page_index=3,
        spread_mode="always",
    )

    assert [page.page_id for page in pages] == ["003a", "003b"]
    assert [Path(page.image_path).name for page in pages] == ["003a.png", "003b.png"]
    with Image.open(pages[0].image_path) as left, Image.open(pages[1].image_path) as right:
        assert left.size == (1100, 1000)
        assert right.size == (1100, 1000)


def test_preprocess_upscales_small_spread_halves_individually(tmp_path: Path):
    src = tmp_path / "small-spread.png"
    Image.new("RGB", (1400, 900), "white").save(src)

    pages = preprocess_image(
        src,
        tmp_path / "work",
        page_index=4,
        spread_mode="always",
    )

    assert [page.page_id for page in pages] == ["004a", "004b"]
    with Image.open(pages[0].image_path) as left, Image.open(pages[1].image_path) as right:
        assert left.size == (778, 1000)
        assert right.size == (778, 1000)


def test_preprocess_does_not_upscale_borderline_spread_halves(tmp_path: Path):
    src = tmp_path / "borderline-spread.png"
    Image.new("RGB", (2000, 1000), "white").save(src)

    pages = preprocess_image(
        src,
        tmp_path / "work",
        page_index=5,
        spread_mode="always",
    )

    assert [page.page_id for page in pages] == ["005a", "005b"]
    with Image.open(pages[0].image_path) as left, Image.open(pages[1].image_path) as right:
        assert left.size == (1000, 1000)
        assert right.size == (1000, 1000)


def _landscape_with_art(*, gutter: bool) -> Image.Image:
    image = Image.new("RGB", (1600, 900), "white")
    draw = ImageDraw.Draw(image)
    for x in range(40, 760, 55):
        draw.rectangle((x, 40, x + 28, 860), fill=(20, 20, 20))
    for x in range(840, 1560, 55):
        draw.rectangle((x, 40, x + 28, 860), fill=(30, 30, 30))
    if not gutter:
        # Continuous artwork through the midpoint: landscape illustration,
        # not a two-page scan.
        draw.rectangle((740, 0, 860, 900), fill=(70, 70, 70))
        for y in range(0, 900, 35):
            draw.line((740, y, 860, min(899, y + 24)), fill=(220, 220, 220), width=8)
    return image


def test_preprocess_auto_keeps_landscape_page_without_clear_gutter(tmp_path: Path):
    src = tmp_path / "illustration.png"
    _landscape_with_art(gutter=False).save(src)

    pages = preprocess_image(src, tmp_path / "work", page_index=7)

    assert [page.page_id for page in pages] == ["007"]
    with Image.open(pages[0].image_path) as page:
        assert page.size == (1600, 900)


def test_preprocess_auto_splits_only_clear_gutter_with_content_on_both_sides(tmp_path: Path):
    src = tmp_path / "true-spread.png"
    _landscape_with_art(gutter=True).save(src)

    pages = preprocess_image(src, tmp_path / "work", page_index=8)

    assert [page.page_id for page in pages] == ["008a", "008b"]
    with Image.open(pages[0].image_path) as first, Image.open(pages[1].image_path) as second:
        assert first.size == (889, 1000)
        assert second.size == (889, 1000)


def test_preprocess_spread_parts_follow_reading_direction(tmp_path: Path):
    src = tmp_path / "direction.png"
    image = _landscape_with_art(gutter=True)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 20, 20), fill=(255, 0, 0))
    draw.rectangle((1580, 0, 1599, 20), fill=(0, 0, 255))
    image.save(src)

    pages = preprocess_image(
        src,
        tmp_path / "work",
        page_index=9,
        reading_direction="rtl",
    )

    with Image.open(pages[0].image_path) as first, Image.open(pages[1].image_path) as second:
        assert first.getpixel((first.width - 1, 0)) == (0, 0, 255)
        assert second.getpixel((0, 0)) == (255, 0, 0)


def test_preprocess_never_mode_preserves_even_a_clear_spread(tmp_path: Path):
    src = tmp_path / "never.png"
    _landscape_with_art(gutter=True).save(src)

    pages = preprocess_image(
        src,
        tmp_path / "work",
        page_index=10,
        spread_mode="never",
    )

    assert [page.page_id for page in pages] == ["010"]
