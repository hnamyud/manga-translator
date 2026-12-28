from pathlib import Path

import cv2
import numpy as np
import pytest

import pipeline.inpaint as inpaint
from pipeline.mask_codec import encode_mask
from pipeline.models import PageMetadata, Region
from pipeline.phase_b import run_phase_b_for_page


@pytest.fixture(autouse=True)
def _default_iopaint_engine(monkeypatch):
    monkeypatch.setattr(
        inpaint._config,
        "load",
        lambda: {"inpaint": {"engine": "iopaint_lama"}},
    )


def _write(path: Path, image: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), image)
    return path


def _region(
    region_id: str,
    numeric_id: int,
    bbox: tuple[int, int, int, int],
    text_box: tuple[int, int, int, int],
    *,
    state: str = "ready",
) -> Region:
    x1, y1, x2, y2 = bbox
    reasons = ["mask_incomplete"] if state == "review" else []
    return Region(
        id=region_id,
        numeric_id=numeric_id,
        type="ambient",
        bbox=bbox,
        polygon=((x1, y1), (x2, y1), (x2, y2), (x1, y2)),
        text_boxes=(text_box,),
        source_text="待って",
        processing_state=state,
        review_reasons=reasons,
    )


def test_region_mask_excludes_structural_stroke_crossing_ocr_box():
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    # A compact source glyph fully owned by the OCR box.
    cv2.line(image, (45, 35), (45, 65), (0, 0, 0), thickness=3)
    cv2.line(image, (38, 50), (52, 50), (0, 0, 0), thickness=3)
    # A neighbouring bubble separator passes through the same detector box,
    # but continues into the surrounding context and must never be inpainted.
    cv2.line(image, (68, 8), (68, 92), (0, 0, 0), thickness=2)
    # The same safeguard must recognize a long, thin seam even when the model
    # bbox happens to contain the whole segment and it does not touch context.
    cv2.line(image, (62, 23), (62, 77), (0, 0, 0), thickness=2)
    region = Region(
        id="r1",
        numeric_id=1,
        type="dialogue",
        bbox=(10, 10, 90, 90),
        polygon=((10, 10), (90, 10), (90, 90), (10, 90)),
        text_boxes=((30, 20, 72, 80),),
        source_text="待",
        geometry_verified=True,
    )

    diagnostics = {}
    mask = inpaint.make_region_mask(
        image,
        [region],
        pad=4,
        diagnostics=diagnostics,
    )

    assert mask[50, 45] == 255
    assert np.count_nonzero(mask[:, 68]) == 0
    assert np.count_nonzero(mask[:, 62]) == 0
    assert diagnostics["r1"] > inpaint._EXCLUDED_INK_REVIEW_THRESHOLD


def test_region_mask_keeps_compact_glyph_touching_context_edge():
    image = np.full((80, 80, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (26, 35), (32, 41), (0, 0, 0), thickness=-1)
    region = Region(
        id="r1",
        numeric_id=1,
        type="dialogue",
        bbox=(10, 10, 70, 70),
        polygon=((10, 10), (70, 10), (70, 70), (10, 70)),
        text_boxes=((30, 20, 60, 60),),
        source_text="。",
        geometry_verified=True,
    )

    mask = inpaint.make_region_mask(image, [region], pad=4)

    assert mask[38, 30] == 255


def test_region_mask_keeps_dilation_away_from_bubble_outline():
    image = np.full((80, 80, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (10, 10), (70, 70), (0, 0, 0), thickness=2)
    cv2.line(image, (18, 25), (18, 55), (0, 0, 0), thickness=2)
    region = Region(
        id="r1",
        numeric_id=1,
        type="dialogue",
        bbox=(10, 10, 70, 70),
        polygon=((10, 10), (70, 10), (70, 70), (10, 70)),
        text_boxes=((14, 20, 28, 60),),
        source_text="待",
        geometry_verified=True,
    )

    mask = inpaint.make_region_mask(image, [region], pad=4)

    assert np.count_nonzero(mask[8:17, :]) == 0
    assert np.count_nonzero(mask[:, 8:13]) == 0
    assert mask[40, 18] == 255


def test_region_mask_rejects_compact_component_crossing_lossless_boundary():
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    # A compact source glyph wholly owned by the safe bubble interior.
    cv2.line(image, (50, 40), (50, 60), (0, 0, 0), thickness=3)
    cv2.line(image, (44, 50), (56, 50), (0, 0, 0), thickness=3)
    # A compact tail/ornament overlaps the OCR box but crosses the physical
    # bubble support.  Aspect-based filtering alone would treat it as glyphs.
    cv2.circle(image, (79, 72), 6, (0, 0, 0), thickness=2)
    geometry = np.zeros(image.shape[:2], dtype=np.uint8)
    geometry[20:81, 20:81] = 255
    region = Region(
        id="r1",
        numeric_id=1,
        type="dialogue",
        bbox=(20, 20, 81, 81),
        polygon=((20, 20), (81, 20), (81, 81), (20, 81)),
        geometry_mask=encode_mask(geometry),
        text_boxes=((38, 30, 88, 82),),
        source_text="待。",
        geometry_verified=True,
    )
    diagnostics = {}

    mask = inpaint.make_region_mask(
        image,
        [region],
        pad=0,
        diagnostics=diagnostics,
    )

    assert mask[50, 50] == 255
    assert np.count_nonzero(mask[65:80, 72:90]) == 0
    assert diagnostics["r1"] > 0


def test_boundary_component_ambiguity_rolls_back_inpaint_transaction(
    tmp_path,
    monkeypatch,
):
    source = np.full((100, 100, 3), 255, dtype=np.uint8)
    cv2.line(source, (50, 40), (50, 60), (0, 0, 0), thickness=3)
    cv2.line(source, (44, 50), (56, 50), (0, 0, 0), thickness=3)
    cv2.circle(source, (79, 72), 7, (0, 0, 0), thickness=3)
    source_path = _write(tmp_path / "boundary.png", source)
    geometry = np.zeros(source.shape[:2], dtype=np.uint8)
    geometry[20:81, 20:81] = 255
    region = Region(
        id="r1",
        numeric_id=1,
        type="dialogue",
        bbox=(20, 20, 81, 81),
        polygon=((20, 20), (81, 20), (81, 81), (20, 81)),
        geometry_mask=encode_mask(geometry),
        text_boxes=((38, 30, 89, 83),),
        source_text="待。",
        geometry_verified=True,
    )
    monkeypatch.setattr(inpaint, "get_iopaint_url", lambda: None)

    result = inpaint.remove_text_regions(source_path, [region])

    assert result.rejected_region_ids == ("r1",)
    assert np.count_nonzero(result.committed_mask) == 0
    assert np.array_equal(result.image, source)
    assert "mask_incomplete" in region.review_reasons


def test_flat_fill_uses_each_regions_owned_mask_in_polygon_overlap():
    image = np.full((80, 100, 3), 255, dtype=np.uint8)
    image[5:71, 5:61] = 240
    image[5:71, 40:96] = 200
    first = Region(
        id="r1",
        numeric_id=1,
        type="dialogue",
        bbox=(5, 5, 60, 70),
        polygon=((5, 5), (60, 5), (60, 70), (5, 70)),
        text_boxes=((18, 30, 24, 38),),
        source_text="一",
        geometry_verified=True,
    )
    second = Region(
        id="r2",
        numeric_id=2,
        type="dialogue",
        bbox=(40, 5, 95, 70),
        polygon=((40, 5), (95, 5), (95, 70), (40, 70)),
        text_boxes=((48, 30, 54, 38),),
        source_text="二",
        geometry_verified=True,
    )
    first_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    second_mask = np.zeros_like(first_mask)
    cv2.rectangle(first_mask, (18, 30), (24, 38), 255, thickness=-1)
    cv2.rectangle(second_mask, (48, 30), (54, 38), 255, thickness=-1)
    union = np.maximum(first_mask, second_mask)
    footprints = {
        "r1": inpaint._mask_footprint(first_mask),
        "r2": inpaint._mask_footprint(second_mask),
    }

    filled, remaining = inpaint._fill_flat_dialogue_regions(
        image,
        union,
        [first, second],
        footprints,
    )

    assert np.count_nonzero(remaining) == 0
    assert tuple(filled[34, 21]) == (240, 240, 240)
    assert tuple(filled[34, 51]) == (200, 200, 200)


def test_failed_inpaint_rolls_back_entire_overlapping_group(tmp_path, monkeypatch):
    source = np.full((80, 90, 3), 255, dtype=np.uint8)
    cv2.line(source, (35, 25), (35, 55), (0, 0, 0), thickness=2)
    cv2.line(source, (45, 25), (45, 55), (0, 0, 0), thickness=2)
    source_path = _write(tmp_path / "page.png", source)
    calls = {"count": 0}

    def partially_clean(image, mask, _url):
        calls["count"] += 1
        result = image.copy()
        if calls["count"] == 1:
            columns = np.arange(image.shape[1])[None, :]
            result[(mask > 0) & (columns >= 40)] = 255
        return result

    monkeypatch.setattr(inpaint, "_iopaint_inpaint", partially_clean)
    monkeypatch.setattr(inpaint, "get_iopaint_url", lambda: "http://iopaint")
    first = _region("r1", 1, (25, 18, 43, 62), (28, 20, 42, 60))
    second = _region("r2", 2, (37, 18, 55, 62), (38, 20, 52, 60))

    result = inpaint.remove_text_regions(source_path, [first, second])

    assert calls["count"] == 2
    assert result.rejected_region_ids == ("r1", "r2")
    assert result.succeeded_region_ids == ()
    assert np.count_nonzero(result.committed_mask) == 0
    assert np.array_equal(result.image, source)
    assert first.review_reasons == ["mask_incomplete"]
    assert second.review_reasons == ["mask_incomplete"]


def test_large_inpaint_preserves_every_pixel_outside_committed_mask(tmp_path, monkeypatch):
    source = np.full((300, 2100, 3), (30, 40, 50), dtype=np.uint8)
    cv2.line(source, (100, 100), (100, 180), (0, 0, 0), thickness=3)
    source[20, 2000] = (1, 2, 3)
    source_path = _write(tmp_path / "large.png", source)
    seen = {}

    def clean_everything(image, mask, _url):
        seen["shape"] = image.shape
        return np.full_like(image, 220)

    monkeypatch.setattr(inpaint, "_iopaint_inpaint", clean_everything)
    monkeypatch.setattr(inpaint, "get_iopaint_url", lambda: "http://iopaint")
    region = _region("r1", 1, (70, 70, 130, 210), (90, 90, 110, 190))

    result = inpaint.remove_text_regions(source_path, [region])

    assert max(seen["shape"][:2]) <= 2000
    outside = result.committed_mask == 0
    assert np.array_equal(result.image[outside], source[outside])
    assert tuple(result.image[20, 2000]) == (1, 2, 3)


def test_phase_b_preserves_untranslated_region_from_source(tmp_path, monkeypatch):
    chapter_dir = tmp_path / "chapter"
    source = np.full((80, 80, 3), 255, dtype=np.uint8)
    cv2.line(source, (20, 20), (20, 40), (0, 0, 0), thickness=2)
    cv2.line(source, (60, 40), (60, 60), (0, 0, 0), thickness=2)
    clean = source.copy()
    cv2.rectangle(clean, (15, 15), (25, 45), (255, 255, 255), thickness=-1)
    cv2.rectangle(clean, (55, 35), (65, 65), (255, 255, 255), thickness=-1)
    source_path = _write(tmp_path / "input" / "page.png", source)
    clean_path = _write(chapter_dir / "clean_pages" / "page.png", clean)
    first = _region("r1", 1, (10, 10, 30, 50), (15, 15, 25, 45))
    second = _region("r2", 2, (50, 30, 70, 70), (55, 35, 65, 65))
    second.translations["vi"] = "stale"
    metadata = PageMetadata("page", str(source_path), str(clean_path), [first, second])
    monkeypatch.setattr(
        "pipeline.phase_b.translate_regions",
        lambda *args, **kwargs: {"r1": "Một"},
    )
    monkeypatch.setattr(
        "pipeline.phase_b.render_regions",
        lambda image, regions, target_lang: cv2.rectangle(
            image.copy(), (29, 28), (43, 44), (0, 0, 0), thickness=-1
        ),
    )

    result = run_phase_b_for_page(metadata, chapter_dir)
    final = cv2.imread(str(result.output_path))

    assert tuple(final[30, 20]) == (255, 255, 255)
    assert tuple(final[50, 60]) == (0, 0, 0)
    assert result.rendered_count == 1
    assert result.preserved_count == 1
    assert "vi" not in second.translations


def test_phase_b_preserved_mask_wins_when_it_overlaps_renderable_mask(
    tmp_path, monkeypatch
):
    chapter_dir = tmp_path / "chapter"
    source = np.full((70, 70, 3), 255, dtype=np.uint8)
    cv2.line(source, (20, 20), (20, 50), (0, 0, 0), thickness=2)
    cv2.line(source, (33, 20), (33, 50), (0, 0, 0), thickness=2)
    clean = np.full_like(source, 255)
    source_path = _write(tmp_path / "input" / "overlap.png", source)
    clean_path = _write(chapter_dir / "clean_pages" / "overlap.png", clean)
    renderable = _region("r1", 1, (10, 10, 40, 60), (15, 15, 38, 55))
    preserved = _region(
        "r2",
        2,
        (28, 10, 50, 60),
        (29, 15, 45, 55),
        state="review",
    )
    metadata = PageMetadata(
        "overlap",
        str(source_path),
        str(clean_path),
        [renderable, preserved],
    )
    monkeypatch.setattr(
        "pipeline.phase_b.translate_regions",
        lambda *args, **kwargs: {"r1": "Một"},
    )
    monkeypatch.setattr(
        "pipeline.phase_b.render_regions",
        lambda image, regions, target_lang: image,
    )

    result = run_phase_b_for_page(metadata, chapter_dir)
    final = cv2.imread(str(result.output_path))

    # Renderable-only glyph is cleaned.
    assert tuple(final[35, 20]) == (255, 255, 255)
    # The renderer deliberately painted across the overlapping review Region.
    # Its complete protection mask (including the white glyph envelope), not
    # only the original black pixels, must still be byte-identical to source.
    preserved_mask = inpaint.make_region_mask(
        source,
        [preserved],
        pad=6,
        include_inactive=True,
    )
    assert np.array_equal(final[preserved_mask > 0], source[preserved_mask > 0])
    assert result.rendered_count == 1
    assert result.preserved_count == 1


def test_phase_b_no_renderable_region_writes_source_not_clean(tmp_path, monkeypatch):
    chapter_dir = tmp_path / "chapter"
    source = np.full((40, 40, 3), 30, dtype=np.uint8)
    clean = np.full((40, 40, 3), 220, dtype=np.uint8)
    source_path = _write(tmp_path / "input" / "review.png", source)
    clean_path = _write(chapter_dir / "clean_pages" / "review.png", clean)
    review = _region("r1", 1, (5, 5, 35, 35), (10, 10, 30, 30), state="review")
    metadata = PageMetadata("review", str(source_path), str(clean_path), [review])
    monkeypatch.setattr(
        "pipeline.phase_b.translate_regions",
        lambda *args, **kwargs: {"r1": "Bản dịch để review"},
    )

    result = run_phase_b_for_page(metadata, chapter_dir)

    assert np.array_equal(cv2.imread(str(result.output_path)), source)
    assert review.translations["vi"] == "Bản dịch để review"
    assert result.rendered_count == 0
    assert result.review_count == 1


def test_phase_b_shape_mismatch_keeps_existing_final(tmp_path):
    chapter_dir = tmp_path / "chapter"
    source_path = _write(
        tmp_path / "input" / "shape.png",
        np.full((40, 40, 3), 10, dtype=np.uint8),
    )
    clean_path = _write(
        chapter_dir / "clean_pages" / "shape.png",
        np.full((30, 40, 3), 200, dtype=np.uint8),
    )
    previous = np.full((20, 20, 3), 77, dtype=np.uint8)
    output_path = _write(chapter_dir / "vi" / "shape.png", previous)
    metadata = PageMetadata("shape", str(source_path), str(clean_path), [])

    with pytest.raises(ValueError, match="Kích thước source/clean không khớp"):
        run_phase_b_for_page(metadata, chapter_dir)

    assert np.array_equal(cv2.imread(str(output_path)), previous)
