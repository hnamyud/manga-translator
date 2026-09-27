from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from pipeline.models import Region
from pipeline.inpaint import InpaintResult
from pipeline.phase_a import run_phase_a_for_image


def test_run_phase_a_for_image_writes_clean_page_metadata_and_debug(tmp_path: Path, monkeypatch):
    src = tmp_path / "chapter" / "001.png"
    src.parent.mkdir()
    cv2.imwrite(str(src), np.full((100, 80, 3), 255, dtype=np.uint8))

    region = Region(
        id="p001_t001",
        numeric_id=1,
        type="ambient",
        bbox=(100, 250, 600, 700),
        polygon=((100, 250), (600, 250), (600, 700), (100, 700)),
        text_boxes=((100, 250, 600, 700),),
    )

    monkeypatch.setattr("pipeline.phase_a.detect_regions", lambda path, page_id, source_lang="ja": [region])
    monkeypatch.setattr(
        "pipeline.phase_a.recognize_regions",
        lambda path, regions, source_lang="ja": [
            replace(regions[0], source_text="待って", confidence=1.0)
        ],
    )
    monkeypatch.setattr(
        "pipeline.phase_a.remove_text_regions",
        lambda path, regions: np.zeros((1000, 800, 3), dtype=np.uint8),
    )

    metadata_pages = run_phase_a_for_image(
        src, tmp_path / "output" / "chapter", page_index=1
    )
    metadata = metadata_pages[0]

    assert metadata.page_id == "001"
    assert metadata.regions[0].source_text == "待って"
    assert Path(metadata.clean_image_path).exists()
    assert (tmp_path / "output" / "chapter" / "metadata" / "001.json").exists()
    assert (tmp_path / "output" / "chapter" / "debug" / "001_detect.png").exists()
    assert (tmp_path / "output" / "chapter" / "debug" / "001_bubble_mask.png").exists()
    assert (tmp_path / "output" / "chapter" / "debug" / "001_clean.png").exists()


def test_run_phase_a_for_image_returns_two_metadata_pages_for_spread(
    tmp_path: Path, monkeypatch
):
    src = tmp_path / "chapter" / "spread.png"
    src.parent.mkdir()
    spread = np.full((100, 220, 3), 255, dtype=np.uint8)
    for x in range(8, 98, 12):
        cv2.rectangle(spread, (x, 5), (x + 6, 94), (0, 0, 0), thickness=-1)
    for x in range(122, 212, 12):
        cv2.rectangle(spread, (x, 5), (x + 6, 94), (0, 0, 0), thickness=-1)
    cv2.imwrite(str(src), spread)

    monkeypatch.setattr("pipeline.phase_a.detect_regions", lambda path, page_id, source_lang="ja": [])
    monkeypatch.setattr(
        "pipeline.phase_a.recognize_regions",
        lambda path, regions, source_lang="ja": regions,
    )
    monkeypatch.setattr(
        "pipeline.phase_a.remove_text_regions",
        lambda path, regions: np.zeros((100, 110, 3), dtype=np.uint8),
    )

    metadata_pages = run_phase_a_for_image(
        src, tmp_path / "output" / "chapter", page_index=2
    )

    assert [metadata.page_id for metadata in metadata_pages] == ["002a", "002b"]
    assert (tmp_path / "output" / "chapter" / "metadata" / "002a.json").exists()
    assert (tmp_path / "output" / "chapter" / "metadata" / "002b.json").exists()


def test_run_phase_a_for_image_keeps_empty_text_candidates_for_review_and_writes_mask(
    tmp_path: Path, monkeypatch
):
    src = tmp_path / "chapter" / "001.png"
    src.parent.mkdir()
    cv2.imwrite(str(src), np.full((100, 80, 3), 255, dtype=np.uint8))

    region_keep = Region(
        id="p001_t001",
        numeric_id=1,
        type="dialogue",
        bbox=(100, 250, 600, 700),
        polygon=((100, 250), (600, 250), (600, 700), (100, 700)),
        text_boxes=((100, 250, 600, 700),),
    )
    region_drop = Region(
        id="p001_t002",
        numeric_id=2,
        type="sfx",
        bbox=(0, 0, 50, 50),
        polygon=((0, 0), (50, 0), (50, 50), (0, 50)),
        text_boxes=((0, 0, 50, 50),),
    )

    monkeypatch.setattr(
        "pipeline.phase_a.detect_regions",
        lambda path, page_id, source_lang="ja": [region_keep, region_drop],
    )
    monkeypatch.setattr(
        "pipeline.phase_a.recognize_regions",
        lambda path, regions, source_lang="ja": [
            replace(regions[0], source_text="こんにちは", confidence=0.9),
            replace(regions[1], source_text="   ", confidence=0.1),
        ],
    )
    monkeypatch.setattr(
        "pipeline.phase_a.remove_text_regions",
        lambda path, regions: np.full((1000, 800, 3), 200, dtype=np.uint8),
    )

    metadata_pages = run_phase_a_for_image(
        src, tmp_path / "output" / "chapter", page_index=1
    )
    metadata = metadata_pages[0]

    assert len(metadata.regions) == 2
    regions_by_id = {region.id: region for region in metadata.regions}
    assert regions_by_id["p001_t001"].source_text == "こんにちは"
    assert regions_by_id["p001_t002"].source_text == ""
    # OCR emptiness is represented by source_text/review state; detector
    # confidence remains available for diagnostics instead of being erased.
    assert regions_by_id["p001_t002"].confidence == 0.1

    json_path = tmp_path / "output" / "chapter" / "metadata" / "001.json"
    import json

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    payload_by_id = {region["id"]: region for region in payload["regions"]}
    assert set(payload_by_id) == {"p001_t001", "p001_t002"}
    assert payload_by_id["p001_t002"]["source_text"] == ""

    debug_dir = tmp_path / "output" / "chapter" / "debug"
    assert (debug_dir / "001_mask.png").exists()


def test_run_phase_a_for_image_clean_image_matches_preprocessed_shape(
    tmp_path: Path, monkeypatch
):
    src = tmp_path / "chapter" / "001.png"
    src.parent.mkdir()
    cv2.imwrite(str(src), np.full((100, 80, 3), 255, dtype=np.uint8))

    region = Region(
        id="p001_t001",
        numeric_id=1,
        type="dialogue",
        bbox=(100, 250, 600, 700),
        polygon=((100, 250), (600, 250), (600, 700), (100, 700)),
        text_boxes=((100, 250, 600, 700),),
    )

    captured_clean_shape = {}

    def fake_remove(path, regions):
        clean = np.zeros((1000, 800, 3), dtype=np.uint8)
        captured_clean_shape["shape"] = clean.shape
        return clean

    monkeypatch.setattr("pipeline.phase_a.detect_regions", lambda path, page_id, source_lang="ja": [region])
    monkeypatch.setattr(
        "pipeline.phase_a.recognize_regions",
        lambda path, regions, source_lang="ja": [
            replace(regions[0], source_text="テスト", confidence=1.0)
        ],
    )
    monkeypatch.setattr("pipeline.phase_a.remove_text_regions", fake_remove)

    metadata_pages = run_phase_a_for_image(
        src, tmp_path / "output" / "chapter", page_index=1
    )
    metadata = metadata_pages[0]

    preprocessed_image = cv2.imread(metadata.image_path)
    assert preprocessed_image is not None
    assert captured_clean_shape["shape"] == preprocessed_image.shape


def test_run_phase_a_for_image_writes_mask_from_page_pixels(tmp_path: Path, monkeypatch):
    src = tmp_path / "chapter" / "001.png"
    src.parent.mkdir()
    cv2.imwrite(str(src), np.full((100, 80, 3), 255, dtype=np.uint8))

    region = Region(
        id="p001_t001",
        numeric_id=1,
        type="dialogue",
        bbox=(10, 10, 60, 60),
        polygon=((10, 10), (60, 10), (60, 60), (10, 60)),
        text_boxes=((20, 20, 40, 40),),
        source_text="待って",
    )
    seen = {}

    monkeypatch.setattr("pipeline.phase_a.detect_regions", lambda path, page_id, source_lang="ja": [region])
    monkeypatch.setattr("pipeline.phase_a.recognize_regions", lambda path, regions, source_lang="ja": regions)
    monkeypatch.setattr("pipeline.phase_a.remove_text_regions", lambda path, regions: np.zeros((1000, 800, 3), dtype=np.uint8))

    def fake_make_mask(image_or_shape, regions):
        seen["has_pixels"] = hasattr(image_or_shape, "shape")
        seen["shape"] = image_or_shape.shape if hasattr(image_or_shape, "shape") else image_or_shape
        return np.zeros(seen["shape"][:2], dtype=np.uint8)

    monkeypatch.setattr("pipeline.phase_a.make_region_mask", fake_make_mask)

    metadata_pages = run_phase_a_for_image(src, tmp_path / "output" / "chapter", page_index=1)
    preprocessed = cv2.imread(metadata_pages[0].image_path)
    assert preprocessed is not None

    assert seen["has_pixels"] is True
    assert seen["shape"] == preprocessed.shape


def test_run_phase_a_for_image_passes_source_lang_to_detector(tmp_path: Path, monkeypatch):
    src = tmp_path / "chapter" / "001.png"
    src.parent.mkdir()
    cv2.imwrite(str(src), np.full((100, 80, 3), 255, dtype=np.uint8))
    seen = {}

    def fake_detect(path, page_id, source_lang="ja"):
        seen["source_lang"] = source_lang
        return []

    monkeypatch.setattr("pipeline.phase_a.detect_regions", fake_detect)
    monkeypatch.setattr("pipeline.phase_a.recognize_regions", lambda path, regions, source_lang="ja": regions)
    monkeypatch.setattr("pipeline.phase_a.remove_text_regions", lambda path, regions: np.zeros((1000, 800, 3), dtype=np.uint8))

    run_phase_a_for_image(src, tmp_path / "output" / "chapter", page_index=1, source_lang="en")

    assert seen["source_lang"] == "en"


def test_phase_a_ignore_review_warnings_attempts_semantic_review_regions(
    tmp_path: Path,
    monkeypatch,
):
    src = tmp_path / "chapter" / "001.png"
    src.parent.mkdir()
    cv2.imwrite(str(src), np.full((100, 80, 3), 255, dtype=np.uint8))
    low_confidence = Region(
        id="p001_t001",
        numeric_id=1,
        type="ambient",
        bbox=(10, 10, 40, 40),
        text_boxes=((15, 15, 35, 35),),
        source_text="待って",
        processing_state="review",
        review_reasons=["low_confidence"],
    )
    semantic_block = Region(
        id="p001_t002",
        numeric_id=2,
        type="ambient",
        bbox=(40, 10, 70, 40),
        text_boxes=((45, 15, 65, 35),),
        source_text="ドン",
        processing_state="review",
        review_reasons=["ambient_sfx_ambiguous"],
    )
    seen = {}

    monkeypatch.setattr(
        "pipeline.phase_a.detect_regions",
        lambda path, page_id, source_lang="ja": [
            low_confidence,
            semantic_block,
        ],
    )
    monkeypatch.setattr(
        "pipeline.phase_a.recognize_regions",
        lambda path, regions, source_lang="ja": regions,
    )

    def fake_remove(
        path,
        regions,
        *,
        include_inactive=False,
        ignore_review_warnings=False,
    ):
        image = cv2.imread(str(path))
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        mask[15:35, 15:35] = 255
        seen["ids"] = [region.id for region in regions]
        seen["include_inactive"] = include_inactive
        seen["ignore_review_warnings"] = ignore_review_warnings
        return InpaintResult(
            image=image,
            attempted_mask=mask,
            committed_mask=mask.copy(),
            succeeded_region_ids=(low_confidence.id,),
            rejected_region_ids=(),
            residual_ratios={low_confidence.id: 0.0},
        )

    monkeypatch.setattr("pipeline.phase_a.remove_text_regions", fake_remove)

    metadata = run_phase_a_for_image(
        src,
        tmp_path / "output" / "chapter",
        page_index=1,
        ignore_review_warnings=True,
    )[0]

    assert seen == {
        "ids": [semantic_block.id, low_confidence.id],
        "include_inactive": True,
        "ignore_review_warnings": True,
    }
    by_id = {region.id: region for region in metadata.regions}
    override = by_id[low_confidence.id].render["forced_review_override"]
    assert override == {
        "enabled": True,
        "reasons": ["low_confidence"],
        "inpaint_committed": True,
        "resolved": False,
}
    assert by_id[low_confidence.id].render["inpaint_committed"] is True
    assert by_id[semantic_block.id].review_reasons == [
        "ambient_sfx_ambiguous"
    ]
    assert by_id[semantic_block.id].render["forced_review_override"] == {
        "enabled": True,
        "reasons": ["ambient_sfx_ambiguous"],
        "inpaint_committed": False,
        "resolved": False,
    }


def _two_region_page(tmp_path: Path, monkeypatch):
    src = tmp_path / "chapter" / "001.png"
    src.parent.mkdir()
    cv2.imwrite(str(src), np.full((100, 80, 3), 255, dtype=np.uint8))
    kept = Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(10, 10, 40, 40),
        text_boxes=((10, 10, 40, 40),),
    )
    skipped = Region(
        id="p001_b002",
        numeric_id=2,
        type="dialogue",
        bbox=(50, 10, 70, 40),
        text_boxes=((50, 10, 70, 40),),
    )
    monkeypatch.setattr(
        "pipeline.phase_a.detect_regions",
        lambda path, page_id, source_lang="ja": [kept, skipped],
    )
    monkeypatch.setattr(
        "pipeline.phase_a.recognize_regions",
        lambda path, regions, source_lang="ja": [
            replace(region, source_text="text", confidence=1.0)
            for region in regions
        ],
    )
    seen = {}

    def fake_remove(path, regions, **kwargs):
        seen["ids"] = sorted(region.id for region in regions)
        return np.zeros((100, 80, 3), dtype=np.uint8)

    monkeypatch.setattr("pipeline.phase_a.remove_text_regions", fake_remove)
    return src, seen


def test_focus_limits_inpaint_to_focus_region_ids(tmp_path: Path, monkeypatch):
    src, seen = _two_region_page(tmp_path, monkeypatch)

    run_phase_a_for_image(
        src,
        tmp_path / "output" / "chapter",
        page_index=1,
        focus_region_ids={"p001_b001"},
    )

    assert seen["ids"] == ["p001_b001"]


def test_focus_skips_page_without_matching_regions(tmp_path: Path, monkeypatch):
    src, seen = _two_region_page(tmp_path, monkeypatch)

    metadata_pages = run_phase_a_for_image(
        src,
        tmp_path / "output" / "chapter",
        page_index=1,
        focus_region_ids={"p999_b001"},
    )

    assert metadata_pages == []
    assert "ids" not in seen
