import numpy as np
import cv2
import pytest
from pathlib import Path
from PIL import Image

import pipeline.inpaint as pipeline_inpaint
from pipeline.inpaint import make_region_mask, remove_text_regions
from pipeline.models import Region
from pipeline import state as pipeline_state


@pytest.fixture(autouse=True)
def _default_iopaint_engine(monkeypatch):
    monkeypatch.setattr(
        pipeline_inpaint._config,
        "load",
        lambda: {"inpaint": {"engine": "iopaint_lama"}},
    )


def _write_test_image(tmp_path: Path, w: int = 100, h: int = 100, color=(0, 0, 0)) -> Path:
    img = np.full((h, w, 3), color, dtype=np.uint8)
    path = tmp_path / "page.png"
    cv2.imwrite(str(path), img)
    return path


def test_make_region_mask_masks_glyph_pixels_not_whole_text_box():
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    cv2.line(image, (35, 30), (35, 40), (0, 0, 0), thickness=1)
    region = Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(10, 10, 90, 90),
        polygon=((10, 10), (90, 10), (90, 90), (10, 90)),
        text_boxes=((30, 30, 40, 40),),
        source_text="待って",
        confidence=1.0,
        reading_order=1,
        bubble_bbox=(10, 10, 90, 90),
    )

    mask = make_region_mask(image, [region], pad=0)

    assert mask[35, 35] == 255
    assert mask[15, 15] == 0
    assert mask[32, 32] == 0
    assert np.count_nonzero(mask[30:41, 30:41]) < 40


def test_make_region_mask_never_erases_explicit_decoration_exclusion_after_padding():
    exclusion = (60, 60, 70, 70)
    owner = Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(10, 10, 90, 90),
        text_boxes=((20, 20, 80, 80),),
        source_text="本文",
        render={
            "decoration_exclusion_boxes": [list(exclusion)],
            "obstacle_boxes": [list(exclusion)],
            "preserved_decorations": [
                {
                    "bbox": list(exclusion),
                    "classification": "ambient_decoration",
                    "excluded_from_inpaint": True,
                }
            ],
        },
    )
    # An overlapping Region must not be able to reintroduce destructive pixels
    # after the owner's exclusion was applied.
    overlap = Region(
        id="p001_b002",
        numeric_id=2,
        type="dialogue",
        bbox=(40, 40, 90, 90),
        text_boxes=((50, 50, 85, 85),),
        source_text="重なり",
    )

    mask = make_region_mask((100, 100, 3), [owner, overlap], pad=6)

    assert mask[30, 30] == 255
    assert np.count_nonzero(mask[59:71, 59:71]) == 0


def test_make_region_mask_skips_sfx_regions():
    image = np.full((80, 80, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (10, 10), (60, 60), (0, 0, 0), thickness=-1)
    region = Region(
        id="p001_s001",
        numeric_id=1,
        type="sfx",
        bbox=(10, 10, 60, 60),
        polygon=((10, 10), (60, 10), (60, 60), (10, 60)),
        text_boxes=((10, 10, 60, 60),),
        source_text="ドカッ",
        confidence=1.0,
        reading_order=1,
    )

    mask = make_region_mask(image, [region], pad=2)

    assert np.count_nonzero(mask) == 0


def test_make_region_mask_clips_glyphs_to_region_polygon():
    image = np.full((120, 160, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (18, 18), (142, 102), (30, 30, 30), thickness=-1)
    cv2.ellipse(image, (80, 60), (45, 30), 0, 0, 360, (255, 255, 255), thickness=-1)
    cv2.line(image, (80, 48), (80, 72), (0, 0, 0), thickness=2)
    cv2.line(image, (25, 25), (35, 35), (0, 0, 0), thickness=2)
    polygon = tuple((int(x), int(y)) for [[x, y]] in cv2.ellipse2Poly((80, 60), (45, 30), 0, 0, 360, 15).reshape(-1, 1, 2))
    region = Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(35, 30, 125, 90),
        polygon=polygon,
        text_boxes=((20, 20, 140, 100),),
        source_text="待って",
        confidence=1.0,
        reading_order=1,
        bubble_bbox=(35, 30, 125, 90),
    )

    mask = make_region_mask(image, [region], pad=0)

    assert mask[60, 80] == 255
    assert mask[30, 30] == 0
    assert mask[60, 36] == 0


def test_make_region_mask_detects_white_outlined_glyphs_without_bbox_fallback():
    image = np.full((110, 150, 3), 45, dtype=np.uint8)
    cv2.putText(
        image,
        "A",
        (42, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.0,
        (0, 0, 0),
        thickness=9,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        image,
        "A",
        (42, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.0,
        (255, 255, 255),
        thickness=3,
        lineType=cv2.LINE_AA,
    )
    region = Region(
        id="p001_t001",
        numeric_id=1,
        type="ambient",
        bbox=(30, 18, 105, 92),
        polygon=((30, 18), (105, 18), (105, 92), (30, 92)),
        text_boxes=((34, 20, 100, 90),),
        source_text="I WILL TEACH",
    )

    mask = make_region_mask(image, [region], pad=0)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    assert np.count_nonzero((gray >= 230) & (mask > 0)) > 20
    assert np.count_nonzero((gray <= 10) & (mask > 0)) > 0
    assert mask[10, 10] == 0
    box_area = (100 - 34) * (90 - 20)
    assert np.count_nonzero(mask) < box_area * 0.40


@pytest.mark.parametrize("provider_removes_glyph", [False, True])
def test_white_outlined_glyph_residual_gate_is_polarity_neutral(
    tmp_path,
    monkeypatch,
    provider_removes_glyph: bool,
):
    image = np.full((110, 150, 3), 45, dtype=np.uint8)
    cv2.putText(
        image,
        "A",
        (42, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.0,
        (0, 0, 0),
        thickness=9,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        image,
        "A",
        (42, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.0,
        (255, 255, 255),
        thickness=3,
        lineType=cv2.LINE_AA,
    )
    image_path = tmp_path / "white-glyph.png"
    assert cv2.imwrite(str(image_path), image)
    region = Region(
        id="white-glyph",
        numeric_id=1,
        type="ambient",
        bbox=(30, 18, 105, 92),
        polygon=((30, 18), (105, 18), (105, 92), (30, 92)),
        text_boxes=((34, 20, 100, 90),),
        source_text="A",
    )
    calls = {"count": 0}

    def fake_iopaint(img_bgr, mask, base_url):
        calls["count"] += 1
        return (
            np.full_like(img_bgr, 45)
            if provider_removes_glyph
            else img_bgr.copy()
        )

    monkeypatch.setattr(pipeline_inpaint, "_iopaint_inpaint", fake_iopaint)
    monkeypatch.setattr(
        pipeline_inpaint,
        "get_iopaint_url",
        lambda: "http://127.0.0.1:8081",
    )

    result = remove_text_regions(image_path, [region])

    if provider_removes_glyph:
        assert calls["count"] == 1
        assert result.succeeded_region_ids == (region.id,)
        assert np.count_nonzero(result.committed_mask) > 0
        assert not np.array_equal(result.image, image)
    else:
        assert calls["count"] == 2
        assert result.rejected_region_ids == (region.id,)
        assert np.count_nonzero(result.committed_mask) == 0
        assert np.array_equal(result.image, image)
        assert "mask_incomplete" in region.review_reasons


def test_remove_text_regions_white_fill_only_blanks_text_boxes(tmp_path, monkeypatch):
    """When IOPaint is unavailable, fallback must blank ONLY text-box pixels.

    Regression guard: an earlier version filled the bubble_bbox rectangle and
    obliterated the bubble outline/whitespace surrounding the text box.
    """
    monkeypatch.setattr(pipeline_inpaint, "get_iopaint_url",
                        lambda: None, raising=False)

    # White page with a small black text box plus an unrelated black marker
    # placed inside the bubble bbox but OUTSIDE the text box.
    image_path = _write_test_image(tmp_path, w=100, h=100, color=(255, 255, 255))
    img_bgr = cv2.imread(str(image_path))
    cv2.rectangle(img_bgr, (30, 30), (40, 40), (0, 0, 0), thickness=-1)
    cv2.rectangle(img_bgr, (60, 60), (70, 70), (0, 0, 0), thickness=-1)
    cv2.imwrite(str(image_path), img_bgr)

    region = Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(10, 10, 90, 90),
        polygon=((10, 10), (90, 10), (90, 90), (10, 90)),
        text_boxes=((30, 30, 40, 40),),
        source_text="待って",
        confidence=1.0,
        reading_order=1,
        bubble_bbox=(10, 10, 90, 90),
    )

    result = remove_text_regions(image_path, [region])

    # Pixel inside the text box is blanked to white (BGR).
    assert tuple(int(v) for v in result[35, 35]) == (255, 255, 255)
    # Pixel inside the bubble bbox but OUTSIDE the text box is preserved.
    assert tuple(int(v) for v in result[15, 15]) == (255, 255, 255)
    # Marker inside bubble_bbox (not in text_boxes) is NOT painted over.
    assert tuple(int(v) for v in result[65, 65]) == (0, 0, 0)
    # Pixel outside the bubble bbox entirely is untouched.
    assert tuple(int(v) for v in result[5, 5]) == (255, 255, 255)


def test_remove_text_regions_uses_local_fill_for_flat_dialogue_bubble(tmp_path, monkeypatch):
    image_path = _write_test_image(tmp_path, w=80, h=80, color=(245, 245, 245))
    image = cv2.imread(str(image_path))
    cv2.line(image, (40, 30), (40, 50), (0, 0, 0), thickness=2)
    cv2.imwrite(str(image_path), image)
    called = {"iopaint": False}

    def fake_iopaint(*args):
        called["iopaint"] = True
        return np.zeros_like(args[0])

    monkeypatch.setattr(pipeline_inpaint, "_iopaint_inpaint", fake_iopaint)
    monkeypatch.setattr(pipeline_inpaint, "get_iopaint_url", lambda: "http://127.0.0.1:8081")
    region = Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(10, 10, 70, 70),
        polygon=((10, 10), (70, 10), (70, 70), (10, 70)),
        text_boxes=((35, 25, 45, 55),),
        source_text="待って",
    )

    result = remove_text_regions(image_path, [region])

    assert called["iopaint"] is False
    assert tuple(int(v) for v in result[40, 40]) == (245, 245, 245)


def test_prefiltered_layout_retry_removes_source_glyphs_without_global_state_bypass(
    tmp_path, monkeypatch
):
    image_path = _write_test_image(tmp_path, w=80, h=80, color=(255, 255, 255))
    image = cv2.imread(str(image_path))
    cv2.line(image, (40, 25), (40, 55), (0, 0, 0), thickness=2)
    cv2.imwrite(str(image_path), image)
    monkeypatch.setattr(pipeline_inpaint, "get_iopaint_url", lambda: None)
    region = Region(
        id="layout-retry",
        numeric_id=1,
        type="dialogue",
        bbox=(10, 10, 70, 70),
        polygon=((10, 10), (70, 10), (70, 70), (10, 70)),
        text_boxes=((35, 20, 45, 60),),
        source_text="待って",
        processing_state="review",
        review_reasons=["layout_unfit"],
    )

    blocked = remove_text_regions(image_path, [region])
    forced = remove_text_regions(
        image_path,
        [region],
        include_inactive=True,
    )
    forced_with_scoped_peer_override = remove_text_regions(
        image_path,
        [region],
        include_inactive=True,
        ignore_review_warnings=True,
        force_region_ids={"another-region"},
    )

    assert np.count_nonzero(blocked.attempted_mask) == 0
    assert tuple(int(value) for value in blocked.image[40, 40]) == (0, 0, 0)
    assert np.count_nonzero(forced.committed_mask) > 0
    assert tuple(int(value) for value in forced.image[40, 40]) == (255, 255, 255)
    assert np.count_nonzero(forced_with_scoped_peer_override.committed_mask) > 0
    assert region.review_reasons == ["layout_unfit"]


def test_remove_text_regions_empty_regions_returns_image_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline_inpaint, "get_iopaint_url",
                        lambda: None, raising=False)

    image_path = _write_test_image(tmp_path, w=80, h=60, color=(123, 45, 200))
    original = cv2.imread(str(image_path))

    result = remove_text_regions(image_path, [])

    assert result.shape == original.shape
    assert np.array_equal(result, original)


def test_remove_text_regions_downscales_large_image_before_iopaint(tmp_path, monkeypatch):
    """Large images must be downscaled before calling IOPaint to protect VRAM."""
    captured = {}

    def fake_iopaint(img_bgr, mask, base_url):
        captured["shape"] = img_bgr.shape[:2]
        # Echo back slightly modified image so we can detect post-resize result.
        return np.full_like(img_bgr, 200)

    monkeypatch.setattr(pipeline_inpaint, "_iopaint_inpaint", fake_iopaint)
    monkeypatch.setattr(pipeline_inpaint, "get_iopaint_url",
                        lambda: "http://127.0.0.1:8081", raising=False)

    # 3000x1500 page — triggers legacy max_dim=2000 downscale path.
    image_path = _write_test_image(tmp_path, w=3000, h=1500, color=(255, 255, 255))
    page = cv2.imread(str(image_path))
    cv2.line(page, (550, 510), (550, 590), (0, 0, 0), thickness=8)
    cv2.imwrite(str(image_path), page)

    result = remove_text_regions(image_path, [
        Region(
            id="p001_b001",
            numeric_id=1,
                type="ambient",
                bbox=(100, 100, 200, 200),
                polygon=(),
            text_boxes=((500, 500, 600, 600),),
            source_text="x",
            confidence=1.0,
            reading_order=1,
        ),
    ])

    # IOPaint received a downscaled image whose max dim is the legacy cap.
    h_seen, w_seen = captured["shape"]
    assert max(h_seen, w_seen) <= 2000
    assert max(h_seen, w_seen) > 1000  # actually downscaled, not no-op

    # Result is back to original resolution.
    assert result.shape == (1500, 3000, 3)
    original = cv2.imread(str(image_path))
    outside_commit = result.committed_mask == 0
    assert np.array_equal(result.image[outside_commit], original[outside_commit])


def test_downscaled_inpaint_scales_decoration_exclusion_before_masking(
    tmp_path,
    monkeypatch,
):
    image_path = _write_test_image(
        tmp_path,
        w=3000,
        h=1500,
        color=(255, 255, 255),
    )
    image = cv2.imread(str(image_path))
    cv2.line(image, (550, 520), (550, 590), (0, 0, 0), thickness=8)
    decoration_bbox = (620, 620, 630, 640)
    cv2.rectangle(
        image,
        (decoration_bbox[0], decoration_bbox[1]),
        (decoration_bbox[2] - 1, decoration_bbox[3] - 1),
        (0, 0, 0),
        thickness=-1,
    )
    cv2.imwrite(str(image_path), image)
    monkeypatch.setattr(
        pipeline_inpaint,
        "_iopaint_inpaint",
        lambda img_bgr, _mask, _base_url: np.full_like(img_bgr, 255),
    )
    monkeypatch.setattr(
        pipeline_inpaint,
        "get_iopaint_url",
        lambda: "http://127.0.0.1:8081",
        raising=False,
    )
    region = Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(480, 480, 680, 680),
        text_boxes=((500, 500, 650, 650),),
        source_text="本文",
        render={
            "decoration_exclusion_boxes": [list(decoration_bbox)],
            "obstacle_boxes": [list(decoration_bbox)],
            "preserved_decorations": [
                {
                    "bbox": list(decoration_bbox),
                    "excluded_from_inpaint": True,
                }
            ],
        },
    )

    result = remove_text_regions(image_path, [region])

    assert np.count_nonzero(result.attempted_mask[515:595, 540:560]) > 0
    assert np.count_nonzero(result.attempted_mask[619:641, 619:631]) == 0
    original = cv2.imread(str(image_path))
    assert np.array_equal(
        result.image[620:640, 620:630],
        original[620:640, 620:630],
    )


def test_scale_regions_scales_every_geometry_field():
    region = Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(20, 30, 120, 150),
        polygon=((20, 30), (120, 30), (120, 150)),
        render_polygon=((30, 40), (110, 40), (110, 140)),
        text_boxes=((40, 50, 80, 100),),
        source_text="待って",
        bubble_bbox=(20, 30, 120, 150),
        render={
            "decoration_exclusion_boxes": [[44, 60, 52, 72]],
            "inpaint_exclusion_boxes": [[46, 62, 54, 74]],
            "obstacle_boxes": [[48, 64, 56, 76]],
            "preserved_decorations": [
                {
                    "bbox": [44, 60, 52, 72],
                    "classification": "ambient_decoration",
                }
            ],
        },
    )

    scaled = pipeline_inpaint._scale_regions([region], 0.5)[0]

    assert scaled.bbox == (10, 15, 60, 75)
    assert scaled.bubble_bbox == (10, 15, 60, 75)
    assert scaled.polygon == ((10, 15), (60, 15), (60, 75))
    assert scaled.render_polygon == ((15, 20), (55, 20), (55, 70))
    assert scaled.text_boxes == ((20, 25, 40, 50),)
    assert scaled.render["decoration_exclusion_boxes"] == [[22, 30, 26, 36]]
    assert scaled.render["inpaint_exclusion_boxes"] == [[23, 31, 27, 37]]
    assert scaled.render["obstacle_boxes"] == [[24, 32, 28, 38]]
    assert scaled.render["preserved_decorations"][0]["bbox"] == [
        22,
        30,
        26,
        36,
    ]
    # Scaling operates on the deep-copied work Region only.
    assert region.render["decoration_exclusion_boxes"] == [[44, 60, 52, 72]]


def test_remove_text_regions_keeps_iopaint_changes_inside_mask_only(tmp_path, monkeypatch):
    image_path = _write_test_image(tmp_path, w=80, h=80, color=(255, 255, 255))
    image = cv2.imread(str(image_path))
    cv2.line(image, (35, 30), (35, 45), (0, 0, 0), thickness=2)
    image[5, 5] = (10, 20, 30)
    cv2.imwrite(str(image_path), image)

    def fake_iopaint(img_bgr, mask, base_url):
        return np.zeros_like(img_bgr)

    monkeypatch.setattr(pipeline_inpaint, "_iopaint_inpaint", fake_iopaint)
    monkeypatch.setattr(
        pipeline_inpaint,
        "get_iopaint_url",
        lambda: "http://127.0.0.1:8081",
        raising=False,
    )
    region = Region(
        id="p001_b001",
        numeric_id=1,
            type="ambient",
            bbox=(10, 10, 70, 70),
            polygon=(),
        text_boxes=((30, 30, 45, 50),),
        source_text="待って",
        confidence=1.0,
        reading_order=1,
        bubble_bbox=(10, 10, 70, 70),
    )

    result = remove_text_regions(image_path, [region])

    assert tuple(int(v) for v in result[5, 5]) == (10, 20, 30)
    assert tuple(int(v) for v in result[36, 35]) == (0, 0, 0)


def test_remove_text_regions_retries_residual_once(tmp_path, monkeypatch):
    image_path = _write_test_image(tmp_path, w=80, h=80, color=(255, 255, 255))
    image = cv2.imread(str(image_path))
    cv2.line(image, (40, 25), (40, 55), (0, 0, 0), thickness=2)
    cv2.imwrite(str(image_path), image)
    seen_masks = []

    def fake_iopaint(img_bgr, mask, base_url):
        seen_masks.append(mask.copy())
        if len(seen_masks) == 1:
            return img_bgr.copy()
        return np.full_like(img_bgr, 255)

    monkeypatch.setattr(pipeline_inpaint, "_iopaint_inpaint", fake_iopaint)
    monkeypatch.setattr(pipeline_inpaint, "get_iopaint_url", lambda: "http://127.0.0.1:8081")
    region = Region(
        id="p001_t001",
        numeric_id=1,
        type="ambient",
        bbox=(30, 20, 50, 60),
        polygon=((30, 20), (50, 20), (50, 60), (30, 60)),
        text_boxes=((35, 20, 45, 60),),
        source_text="待って",
    )

    result = remove_text_regions(image_path, [region])

    assert len(seen_masks) == 2
    assert np.count_nonzero(seen_masks[1]) >= np.count_nonzero(seen_masks[0])
    assert region.processing_state == "ready"
    assert region.render["inpaint_committed"] is True
    assert region.render["inpaint_residual_ratio"] <= 0.08
    assert region.render["inpaint_reject_reason"] is None
    assert tuple(int(v) for v in result[40, 40]) == (255, 255, 255)


def test_remove_text_regions_marks_review_after_single_failed_retry(tmp_path, monkeypatch):
    image_path = _write_test_image(tmp_path, w=80, h=80, color=(255, 255, 255))
    image = cv2.imread(str(image_path))
    cv2.line(image, (40, 25), (40, 55), (0, 0, 0), thickness=2)
    cv2.imwrite(str(image_path), image)
    calls = {"count": 0}

    def unchanged_iopaint(img_bgr, mask, base_url):
        calls["count"] += 1
        return img_bgr.copy()

    monkeypatch.setattr(pipeline_inpaint, "_iopaint_inpaint", unchanged_iopaint)
    monkeypatch.setattr(pipeline_inpaint, "get_iopaint_url", lambda: "http://127.0.0.1:8081")
    region = Region(
        id="p001_t001",
        numeric_id=1,
        type="ambient",
        bbox=(30, 20, 50, 60),
        polygon=((30, 20), (50, 20), (50, 60), (30, 60)),
        text_boxes=((35, 20, 45, 60),),
        source_text="待って",
    )

    original = cv2.imread(str(image_path))
    result = remove_text_regions(image_path, [region])

    assert calls["count"] == 2
    assert region.processing_state == "review"
    assert region.review_reasons == ["mask_incomplete"]
    assert result.rejected_region_ids == (region.id,)
    assert np.count_nonzero(result.attempted_mask) > 0
    assert np.count_nonzero(result.committed_mask) == 0
    assert np.array_equal(result.image, original)
    assert region.render["inpaint_committed"] is False
    assert region.render["inpaint_residual_ratio"] > 0.08
    assert region.render["inpaint_reject_reason"] == "residual_glyph"


def test_ignore_review_warnings_force_commits_nonempty_failed_mask_with_audit(
    tmp_path,
    monkeypatch,
):
    image_path = _write_test_image(tmp_path, w=80, h=80, color=(255, 255, 255))
    image = cv2.imread(str(image_path))
    cv2.line(image, (40, 25), (40, 55), (0, 0, 0), thickness=2)
    cv2.imwrite(str(image_path), image)

    monkeypatch.setattr(
        pipeline_inpaint,
        "_iopaint_inpaint",
        lambda img_bgr, mask, base_url: img_bgr.copy(),
    )
    monkeypatch.setattr(
        pipeline_inpaint,
        "get_iopaint_url",
        lambda: "http://127.0.0.1:8081",
    )
    monkeypatch.setattr(
        pipeline_inpaint,
        "_fill_flat_dialogue_regions",
        lambda img, mask, regions, region_footprints=None: (
            img.copy(),
            mask.copy(),
        ),
    )
    region = Region(
        id="p001_t001",
        numeric_id=1,
        type="ambient",
        bbox=(30, 20, 50, 60),
        polygon=((30, 20), (50, 20), (50, 60), (30, 60)),
        text_boxes=((35, 20, 45, 60),),
        source_text="待って",
    )

    result = remove_text_regions(
        image_path,
        [region],
        include_inactive=True,
        ignore_review_warnings=True,
    )

    assert result.succeeded_region_ids == (region.id,)
    assert result.rejected_region_ids == ()
    assert np.count_nonzero(result.attempted_mask) > 0
    assert np.array_equal(result.committed_mask, result.attempted_mask)
    assert region.processing_state == "review"
    assert region.review_reasons == ["mask_incomplete"]
    assert region.render["inpaint_committed"] is True
    assert region.render["inpaint_reject_reason"] == "residual_glyph"
    override = region.render["forced_review_override"]
    assert override["inpaint_committed"] is True
    assert override["reasons"] == ["mask_incomplete"]
    assert override["inpaint_validation_reason"] == "residual_glyph"


def test_flat_ambient_banner_uses_dominant_background_fill():
    image = np.zeros((90, 240, 3), dtype=np.uint8)
    cv2.putText(
        image,
        "ON AIR",
        (25, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.8,
        (255, 255, 255),
        thickness=4,
        lineType=cv2.LINE_AA,
    )
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = np.where(gray >= 245, 255, 0).astype(np.uint8)
    mask = cv2.dilate(
        mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
        iterations=1,
    )
    region = Region(
        id="p001_t001",
        numeric_id=1,
        type="ambient",
        bbox=(10, 10, 225, 80),
        polygon=((10, 10), (225, 10), (225, 80), (10, 80)),
        text_boxes=((20, 20, 220, 75),),
        source_text="ON AIR",
    )

    filled, remaining = pipeline_inpaint._fill_flat_dialogue_regions(
        image,
        mask,
        [region],
    )

    assert np.count_nonzero(remaining) == 0
    assert np.count_nonzero(filled[mask > 0]) == 0


def test_flat_ambient_banner_mask_recovers_only_connected_glyph_remnants():
    image = np.zeros((100, 260, 3), dtype=np.uint8)
    # One title glyph whose long horizontal stroke extends well beyond the
    # already accepted vertical stroke.
    cv2.rectangle(image, (40, 24), (54, 72), (255, 255, 255), thickness=-1)
    cv2.rectangle(image, (40, 24), (124, 38), (255, 255, 255), thickness=-1)
    # A disconnected bright decoration in the same detector rectangle must
    # not be treated as source text.
    cv2.rectangle(image, (180, 36), (194, 50), (255, 255, 255), thickness=-1)
    region = Region(
        id="p001_t001",
        numeric_id=1,
        type="ambient",
        bbox=(10, 10, 245, 90),
        polygon=((10, 10), (245, 10), (245, 90), (10, 90)),
        text_boxes=((20, 15, 235, 85),),
        source_text="TITLE",
    )
    initial = np.zeros(image.shape[:2], dtype=np.uint8)
    initial[20:77, 35:60] = 255

    expanded, fully_recovered = pipeline_inpaint._expand_flat_ambient_banner_mask(
        image,
        initial,
        region,
        pad=2,
    )

    assert fully_recovered is False
    assert initial[30, 110] == 0
    assert expanded[30, 110] == 255
    assert expanded[42, 187] == 0
    assert np.count_nonzero(expanded) > np.count_nonzero(initial)
    assert np.count_nonzero(expanded[:10]) == 0


def test_flat_ambient_banner_mask_does_not_expand_on_textured_artwork():
    rows, columns = np.indices((100, 260))
    texture = np.where((rows + columns) % 2 == 0, 20, 90).astype(np.uint8)
    image = np.repeat(texture[:, :, None], 3, axis=2)
    cv2.rectangle(image, (40, 24), (54, 72), (255, 255, 255), thickness=-1)
    cv2.rectangle(image, (40, 24), (124, 38), (255, 255, 255), thickness=-1)
    region = Region(
        id="p001_t001",
        numeric_id=1,
        type="ambient",
        bbox=(10, 10, 245, 90),
        polygon=((10, 10), (245, 10), (245, 90), (10, 90)),
        text_boxes=((20, 15, 235, 85),),
        source_text="TITLE",
    )
    initial = np.zeros(image.shape[:2], dtype=np.uint8)
    initial[20:77, 35:60] = 255

    expanded, fully_recovered = pipeline_inpaint._expand_flat_ambient_banner_mask(
        image,
        initial,
        region,
        pad=2,
    )

    assert fully_recovered is False
    assert np.array_equal(expanded, initial)


def test_flat_banner_recovery_clears_excluded_ink_diagnostic_and_commits(
    tmp_path,
    monkeypatch,
):
    image = np.zeros((100, 260, 3), dtype=np.uint8)
    cv2.rectangle(image, (40, 24), (54, 72), (255, 255, 255), thickness=-1)
    cv2.rectangle(image, (40, 24), (124, 38), (255, 255, 255), thickness=-1)
    image_path = tmp_path / "flat-banner.png"
    assert cv2.imwrite(str(image_path), image)
    region = Region(
        id="p001_t001",
        numeric_id=1,
        type="ambient",
        bbox=(10, 10, 245, 90),
        polygon=((10, 10), (245, 10), (245, 90), (10, 90)),
        text_boxes=((20, 15, 235, 85),),
        source_text="TITLE",
    )

    def partially_excluded_selection(gray, core_box, *, allowed_mask=None):
        selected = np.where(gray >= 200, 255, 0).astype(np.uint8)
        core_x1, _core_y1, core_x2, _core_y2 = core_box
        selected[:, core_x1 + (core_x2 - core_x1) // 2:] = 0
        return pipeline_inpaint._GlyphMaskSelection(
            selected,
            owned_ink_pixels=100,
            ambiguous_excluded_pixels=30,
        )

    monkeypatch.setattr(
        pipeline_inpaint,
        "_source_glyph_mask",
        partially_excluded_selection,
    )
    monkeypatch.setattr(pipeline_inpaint, "get_iopaint_url", lambda: None)
    diagnostics = {}

    mask = make_region_mask(image, [region], pad=2, diagnostics=diagnostics)
    result = remove_text_regions(image_path, [region])

    assert mask[30, 116] == 255
    assert diagnostics[region.id] == 0.0
    assert result.succeeded_region_ids == (region.id,)
    assert result.rejected_region_ids == ()
    assert region.review_reasons == []
    assert region.render["inpaint_ambiguity_score"] == 0.0
    assert np.count_nonzero(result.image[20:76, 30:132]) == 0


def test_ignore_review_warnings_still_preserves_region_without_erasable_mask(
    tmp_path,
    monkeypatch,
):
    image_path = _write_test_image(tmp_path, w=80, h=80, color=(255, 255, 255))
    calls = {"count": 0}

    def should_not_inpaint(img_bgr, mask, base_url):
        calls["count"] += 1
        return np.full_like(img_bgr, 255)

    monkeypatch.setattr(pipeline_inpaint, "_iopaint_inpaint", should_not_inpaint)
    monkeypatch.setattr(
        pipeline_inpaint,
        "get_iopaint_url",
        lambda: "http://127.0.0.1:8081",
    )
    region = Region(
        id="p001_t001",
        numeric_id=1,
        type="ambient",
        bbox=(20, 20, 60, 60),
        text_boxes=((25, 25, 55, 55),),
        source_text="待って",
        processing_state="review",
        review_reasons=["ambient_sfx_ambiguous"],
    )

    result = remove_text_regions(
        image_path,
        [region],
        include_inactive=True,
        ignore_review_warnings=True,
    )

    assert calls["count"] == 0
    assert np.count_nonzero(result.attempted_mask) == 0
    assert region.review_reasons == ["ambient_sfx_ambiguous", "mask_incomplete"]
    assert "forced_review_override" not in region.render


def test_ambient_without_exact_glyph_mask_is_preserved(tmp_path, monkeypatch):
    """Free text must never fall back to erasing its whole detector bbox."""
    image_path = _write_test_image(tmp_path, w=80, h=80, color=(40, 40, 40))
    original = cv2.imread(str(image_path))
    calls = {"count": 0}

    def should_not_inpaint(img_bgr, mask, base_url):
        calls["count"] += 1
        return np.full_like(img_bgr, 255)

    monkeypatch.setattr(pipeline_inpaint, "_iopaint_inpaint", should_not_inpaint)
    monkeypatch.setattr(
        pipeline_inpaint,
        "get_iopaint_url",
        lambda: "http://127.0.0.1:8081",
        raising=False,
    )
    region = Region(
        id="p001_t001",
        numeric_id=1,
        type="ambient",
        bbox=(20, 20, 60, 60),
        polygon=((20, 20), (60, 20), (60, 60), (20, 60)),
        text_boxes=((25, 25, 55, 55),),
        source_text="MEANWHILE",
    )

    result = remove_text_regions(image_path, [region])
    forced = remove_text_regions(
        image_path,
        [region],
        include_inactive=True,
        ignore_review_warnings=True,
    )

    assert calls["count"] == 0
    assert region.processing_state == "review"
    assert region.review_reasons == ["mask_incomplete"]
    assert result.rejected_region_ids == (region.id,)
    assert np.count_nonzero(result.attempted_mask) == 0
    assert np.count_nonzero(result.committed_mask) == 0
    assert np.array_equal(result.image, original)
    assert forced.rejected_region_ids == (region.id,)
    assert np.count_nonzero(forced.attempted_mask) == 0
    assert "forced_review_override" not in region.render


def test_remove_text_regions_rolls_back_whole_overlapping_group(tmp_path, monkeypatch):
    image_path = _write_test_image(tmp_path, w=90, h=80, color=(255, 255, 255))
    image = cv2.imread(str(image_path))
    cv2.line(image, (35, 25), (35, 55), (0, 0, 0), thickness=2)
    cv2.line(image, (45, 25), (45, 55), (0, 0, 0), thickness=2)
    cv2.imwrite(str(image_path), image)
    calls = {"count": 0}

    def partially_clean(img_bgr, mask, base_url):
        calls["count"] += 1
        out = img_bgr.copy()
        if calls["count"] == 1:
            columns = np.arange(img_bgr.shape[1])[None, :]
            accepted = (mask > 0) & (columns >= 40)
            out[accepted] = 255
        return out

    monkeypatch.setattr(pipeline_inpaint, "_iopaint_inpaint", partially_clean)
    monkeypatch.setattr(
        pipeline_inpaint,
        "get_iopaint_url",
        lambda: "http://127.0.0.1:8081",
    )
    first = Region(
        id="p001_t001",
        numeric_id=1,
        type="ambient",
        bbox=(25, 18, 43, 62),
        text_boxes=((28, 20, 42, 60),),
        source_text="一",
    )
    second = Region(
        id="p001_t002",
        numeric_id=2,
        type="ambient",
        bbox=(37, 18, 55, 62),
        text_boxes=((38, 20, 52, 60),),
        source_text="二",
    )

    result = remove_text_regions(image_path, [first, second])

    assert calls["count"] == 2
    assert result.rejected_region_ids == (first.id, second.id)
    assert result.succeeded_region_ids == ()
    assert np.count_nonzero(result.committed_mask) == 0
    assert np.array_equal(result.image, image)
    assert first.review_reasons == ["mask_incomplete"]
    assert second.review_reasons == ["mask_incomplete"]
    assert first.render["inpaint_committed"] is False
    assert second.render["inpaint_committed"] is False
    assert {
        first.render["inpaint_reject_reason"],
        second.render["inpaint_reject_reason"],
    } <= {"residual_glyph", "overlap_group_rollback"}


def test_iopaint_inpaint_sends_json_base64(monkeypatch):
    import base64
    import io

    captured: dict = {}

    class FakeResp:
        status_code = 200
        content = b""

    def fake_post(url, json=None, timeout=None):
        captured["url"] = url
        captured["body"] = json
        buf = io.BytesIO()
        Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8)).save(buf, format="PNG")
        FakeResp.content = buf.getvalue()
        return FakeResp

    monkeypatch.setattr(pipeline_inpaint.requests, "post", fake_post)

    img = np.full((4, 4, 3), 255, dtype=np.uint8)
    mask = np.zeros((4, 4), dtype=np.uint8)
    out = pipeline_inpaint._iopaint_inpaint(img, mask, "http://test")

    assert out is not None
    assert captured["url"] == "http://test/api/v1/inpaint"
    body = captured["body"]
    assert body["image"].startswith("data:image/png;base64,")
    assert body["mask"].startswith("data:image/png;base64,")
    # Payload decodes back to the exact PNG bytes we encoded.
    img_b64 = body["image"].split(",", 1)[1]
    _, png_buf = cv2.imencode(".png", img)
    assert base64.b64decode(img_b64) == png_buf.tobytes()
