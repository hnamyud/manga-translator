from pathlib import Path

import cv2
import numpy as np
import pytest

from pipeline.models import PageMetadata, Region


def test_phase_b_renderer_forwards_bypass_font_policy(monkeypatch):
    from pipeline.phase_b import _render_with_obstacles

    observed = []

    def fake_render(image, regions, target_lang, *, obstacle_regions=None, allow_smaller_font=False):
        observed.append((obstacle_regions, allow_smaller_font))
        return image

    monkeypatch.setattr("pipeline.phase_b.render_regions", fake_render)
    image = np.full((8, 8, 3), 255, dtype=np.uint8)
    _render_with_obstacles(image, [], "vi", [], ignore_review_warnings=False)
    _render_with_obstacles(image, [], "vi", [], ignore_review_warnings=True)

    assert observed == [([], False), ([], True)]


def _write_test_image(path: Path, shape: tuple[int, int, int]) -> None:
    assert cv2.imwrite(str(path), np.full(shape, 255, dtype=np.uint8))


def _write_source(tmp_path: Path, name: str, shape: tuple[int, int, int]) -> Path:
    source_path = tmp_path / "input" / name
    source_path.parent.mkdir(parents=True, exist_ok=True)
    _write_test_image(source_path, shape)
    return source_path


def _structured_outcome_for(regions: list[Region], *, attempts: int):
    from pipeline.translate import (
        SemanticSegment,
        StructuredRegionResult,
        StructuredRegionTranslation,
        StructuredTranslationOutcome,
    )

    structured = {}
    results = {}
    for region in regions:
        text = f"translated {region.id}"
        item = StructuredRegionTranslation(
            region_id=region.id,
            full_translation=text,
            segments=(
                SemanticSegment(
                    text=text,
                    source_span_ids=(f"{region.id}:span:001",),
                    id=f"{region.id}:segment:001",
                ),
            ),
        )
        structured[region.id] = item
        results[region.id] = StructuredRegionResult(
            region_id=region.id,
            status="translated",
            stage="initial",
            attempts=attempts,
        )
    return StructuredTranslationOutcome(
        status="ok",
        translations={key: value.full_translation for key, value in structured.items()},
        structured=structured,
        attempts=attempts,
        region_results=results,
        provider="anthropic",
        model="test-model",
    )


def test_run_phase_b_for_page_writes_vi_output_and_updates_metadata(tmp_path: Path, monkeypatch):
    from pipeline.phase_b import run_phase_b_for_page

    chapter_dir = tmp_path / "output" / "chapter"
    clean_path = chapter_dir / "clean_pages" / "001.png"
    metadata_path = chapter_dir / "metadata" / "001.json"
    clean_path.parent.mkdir(parents=True)
    metadata_path.parent.mkdir(parents=True)

    _write_test_image(clean_path, (80, 80, 3))
    source_path = _write_source(tmp_path, "001.png", (80, 80, 3))

    metadata = PageMetadata(
        page_id="001",
        image_path=str(source_path),
        clean_image_path=str(clean_path),
        regions=[
            Region(
                id="p001_b001",
                numeric_id=1,
                type="dialogue",
                bbox=(0, 0, 60, 60),
                text_boxes=((10, 10, 50, 50),),
                source_text="待って",
                confidence=1.0,
                reading_order=1,
            )
        ],
    )
    metadata.write_json(metadata_path)

    monkeypatch.setattr(
        "pipeline.phase_b.translate_regions",
        lambda metadata, target_lang, style, provider: {"p001_b001": "Khoan đã"},
    )
    monkeypatch.setattr(
        "pipeline.phase_b.render_regions",
        lambda image, regions, target_lang: np.zeros((80, 80, 3), dtype=np.uint8),
    )

    result = run_phase_b_for_page(metadata, chapter_dir, "vi", "scanlation", "anthropic")

    assert result.output_path == chapter_dir / "vi" / "001.png"
    assert result.output_path.exists()
    assert metadata.regions[0].translations["vi"] == "Khoan đã"
    assert len(result.bubbles) == 1
    assert result.bubbles[0].id == 1
    assert result.bubbles[0].text_jp == "待って"
    assert result.bubbles[0].text_vi == "Khoan đã"

    persisted = PageMetadata.read_json(metadata_path)
    assert persisted.regions[0].translations["vi"] == "Khoan đã"


def test_phase_b_force_success_resolves_active_visual_review_with_audit(
    tmp_path: Path,
    monkeypatch,
):
    from pipeline.phase_b import run_phase_b_for_page
    from pipeline.translate import (
        record_forced_review_override,
        render_processing_enabled_for_target,
    )

    chapter_dir = tmp_path / "output" / "chapter"
    clean_path = chapter_dir / "clean_pages" / "forced.png"
    metadata_path = chapter_dir / "metadata" / "forced.json"
    clean_path.parent.mkdir(parents=True)
    metadata_path.parent.mkdir(parents=True)
    source_path = _write_source(tmp_path, "forced.png", (80, 80, 3))
    _write_test_image(clean_path, (80, 80, 3))
    region = Region(
        id="forced",
        numeric_id=1,
        type="ambient",
        bbox=(10, 10, 60, 60),
        text_boxes=((15, 15, 55, 55),),
        source_text="待って",
        processing_state="review",
        review_reasons=["low_confidence", "layout_unfit"],
    )
    record_forced_review_override(
        region,
        region.review_reasons,
        inpaint_committed=True,
    )
    metadata = PageMetadata(
        page_id="forced",
        image_path=str(source_path),
        clean_image_path=str(clean_path),
        regions=[region],
    )
    metadata.write_json(metadata_path)
    monkeypatch.setattr(
        "pipeline.phase_b.translate_regions",
        lambda *args, **kwargs: {region.id: "Khoan đã"},
    )
    render_calls = {"count": 0}

    def render(image, regions, target_lang):
        render_calls["count"] += 1
        for rendered_region in regions:
            assert rendered_region.processing_state == "ready"
            assert rendered_region.review_reasons == []
            rendered_region.render["status"] = "rendered"
        return image

    monkeypatch.setattr("pipeline.phase_b.render_regions", render)

    normal = run_phase_b_for_page(metadata, chapter_dir)

    assert normal.rendered_count == 0
    assert normal.review_count == 1
    assert render_calls["count"] == 0

    forced = run_phase_b_for_page(
        metadata,
        chapter_dir,
        ignore_review_warnings=True,
    )

    assert forced.rendered_count == 1
    assert forced.review_count == 0
    assert forced.diagnostics.counts["review"] == 0
    assert render_calls["count"] == 1
    assert region.review_reasons == []
    assert region.processing_state == "ready"
    assert render_processing_enabled_for_target(region, "vi")
    override = region.render["forced_review_override"]
    assert override["resolved"] is True
    assert override["resolved_reasons"] == ["layout_unfit", "low_confidence"]
    persisted = PageMetadata.read_json(metadata_path)
    assert persisted.regions[0].review_reasons == []
    assert persisted.regions[0].processing_state == "ready"


def test_phase_b_ignore_review_warnings_applies_semantic_qa_translation(
    tmp_path: Path,
    monkeypatch,
):
    from pipeline.phase_b import run_phase_b_for_page

    chapter_dir = tmp_path / "output" / "chapter"
    clean_path = chapter_dir / "clean_pages" / "qa.png"
    clean_path.parent.mkdir(parents=True)
    source_path = _write_source(tmp_path, "qa.png", (80, 80, 3))
    _write_test_image(clean_path, (80, 80, 3))
    region = Region(
        id="qa",
        numeric_id=1,
        type="dialogue",
        bbox=(10, 10, 60, 60),
        text_boxes=((15, 15, 55, 55),),
        source_text="待って",
        render={"inpaint_committed": True},
        translation_diagnostics={
            "vi": {"status": "translated", "errors": ["semantic_qa_failed:qa"]}
        },
    )
    metadata = PageMetadata(
        page_id="qa", image_path=str(source_path),
        clean_image_path=str(clean_path), regions=[region],
    )
    monkeypatch.setattr(
        "pipeline.phase_b.translate_regions", lambda *_args, **_kwargs: {"qa": "Đợi đã"},
    )

    def fake_render(image, regions, _target_lang):
        assert [item.id for item in regions] == ["qa"]
        regions[0].render["status"] = "rendered"
        return image

    monkeypatch.setattr("pipeline.phase_b.render_regions", fake_render)
    normal = run_phase_b_for_page(metadata, chapter_dir)
    assert normal.rendered_count == 0
    assert normal.review_count == 1

    forced = run_phase_b_for_page(
        metadata, chapter_dir, ignore_review_warnings=True,
    )
    assert forced.rendered_count == 1
    assert forced.review_count == 0
    assert region.render["manual_review_approved_targets"] == ["vi"]
    assert region.translation_diagnostics["vi"]["errors"] == ["semantic_qa_failed:qa"]


def test_phase_b_force_flag_cannot_render_uncommitted_override(
    tmp_path: Path,
    monkeypatch,
):
    from pipeline.phase_b import run_phase_b_for_page
    from pipeline.translate import record_forced_review_override

    chapter_dir = tmp_path / "output" / "chapter"
    clean_path = chapter_dir / "clean_pages" / "uncommitted.png"
    clean_path.parent.mkdir(parents=True)
    source_path = _write_source(tmp_path, "uncommitted.png", (60, 60, 3))
    _write_test_image(clean_path, (60, 60, 3))
    region = Region(
        id="uncommitted",
        numeric_id=1,
        type="ambient",
        bbox=(5, 5, 50, 50),
        text_boxes=((10, 10, 45, 45),),
        source_text="待って",
        processing_state="review",
        review_reasons=["mask_incomplete"],
    )
    record_forced_review_override(
        region,
        region.review_reasons,
        inpaint_committed=False,
    )
    metadata = PageMetadata(
        "uncommitted",
        str(source_path),
        str(clean_path),
        [region],
    )
    monkeypatch.setattr(
        "pipeline.phase_b.translate_regions",
        lambda *args, **kwargs: {region.id: "Khoan đã"},
    )
    monkeypatch.setattr(
        "pipeline.phase_b.render_regions",
        lambda *args, **kwargs: pytest.fail("uncommitted mask must not render"),
    )

    result = run_phase_b_for_page(
        metadata,
        chapter_dir,
        ignore_review_warnings=True,
    )

    assert result.rendered_count == 0
    assert result.review_count == 1


def test_run_phase_b_for_page_with_no_regions_copies_clean_page(tmp_path: Path, monkeypatch):
    from pipeline.phase_b import run_phase_b_for_page

    chapter_dir = tmp_path / "output" / "chapter"
    clean_path = chapter_dir / "clean_pages" / "empty.png"
    clean_path.parent.mkdir(parents=True)
    _write_test_image(clean_path, (50, 50, 3))
    source_path = _write_source(tmp_path, "empty.png", (50, 50, 3))
    clean_image = np.full((50, 50, 3), 210, dtype=np.uint8)
    source_image = np.full((50, 50, 3), 35, dtype=np.uint8)
    assert cv2.imwrite(str(clean_path), clean_image)
    assert cv2.imwrite(str(source_path), source_image)

    metadata = PageMetadata(
        page_id="empty",
        image_path=str(source_path),
        clean_image_path=str(clean_path),
        regions=[],
    )

    def fail_translate(*args, **kwargs):
        raise AssertionError("translate should not run for empty page")

    monkeypatch.setattr("pipeline.phase_b.translate_regions", fail_translate)

    result = run_phase_b_for_page(metadata, chapter_dir, "vi", "scanlation", "anthropic")

    assert result.output_path == chapter_dir / "vi" / "empty.png"
    assert result.output_path.exists()
    assert result.bubbles == []
    assert result.rendered_count == 0
    assert result.preserved_count == 0
    assert np.array_equal(cv2.imread(str(result.output_path)), source_image)


def test_run_phase_b_for_page_clears_stale_translation_when_no_translatable_regions(tmp_path: Path, monkeypatch):
    from pipeline.phase_b import run_phase_b_for_page

    chapter_dir = tmp_path / "output" / "chapter"
    clean_path = chapter_dir / "clean_pages" / "blank.png"
    metadata_path = chapter_dir / "metadata" / "blank.json"
    clean_path.parent.mkdir(parents=True)
    metadata_path.parent.mkdir(parents=True)
    _write_test_image(clean_path, (50, 50, 3))
    source_path = _write_source(tmp_path, "blank.png", (50, 50, 3))

    metadata = PageMetadata(
        page_id="blank",
        image_path=str(source_path),
        clean_image_path=str(clean_path),
        regions=[
            Region(
                id="pblank_b001",
                numeric_id=1,
                type="dialogue",
                bbox=(0, 0, 40, 40),
                source_text="   ",
                translations={"vi": "old"},
            )
        ],
    )
    metadata.write_json(metadata_path)

    def fail_translate(*args, **kwargs):
        raise AssertionError("translate should not run for blank page")

    monkeypatch.setattr("pipeline.phase_b.translate_regions", fail_translate)

    result = run_phase_b_for_page(metadata, chapter_dir, "vi", "scanlation", "anthropic")

    assert "vi" not in metadata.regions[0].translations
    assert len(result.bubbles) == 1
    assert result.bubbles[0].id == 1
    assert result.bubbles[0].text_jp == "   "
    assert result.bubbles[0].text_vi == ""

    persisted = PageMetadata.read_json(metadata_path)
    assert "vi" not in persisted.regions[0].translations


def test_run_phase_b_for_page_with_missing_clean_image_raises_for_empty_page(tmp_path: Path, monkeypatch):
    from pipeline.phase_b import run_phase_b_for_page

    chapter_dir = tmp_path / "output" / "chapter"
    clean_path = chapter_dir / "clean_pages" / "missing.png"
    source_path = _write_source(tmp_path, "missing.png", (50, 50, 3))
    metadata = PageMetadata(
        page_id="missing",
        image_path=str(source_path),
        clean_image_path=str(clean_path),
        regions=[],
    )

    def fail_translate(*args, **kwargs):
        raise AssertionError("translate should not run for empty page")

    monkeypatch.setattr("pipeline.phase_b.translate_regions", fail_translate)

    with pytest.raises(ValueError) as exc_info:
        run_phase_b_for_page(metadata, chapter_dir, "vi", "scanlation", "anthropic")

    assert str(exc_info.value) == f"Không đọc được clean image: {clean_path}"


def test_run_phase_b_for_page_clears_stale_translation_from_partial_response(tmp_path: Path, monkeypatch):
    from pipeline.phase_b import run_phase_b_for_page

    chapter_dir = tmp_path / "output" / "chapter"
    clean_path = chapter_dir / "clean_pages" / "002.png"
    metadata_path = chapter_dir / "metadata" / "002.json"
    clean_path.parent.mkdir(parents=True)
    metadata_path.parent.mkdir(parents=True)
    _write_test_image(clean_path, (80, 80, 3))
    source_path = _write_source(tmp_path, "002.png", (80, 80, 3))

    metadata = PageMetadata(
        page_id="002",
        image_path=str(source_path),
        clean_image_path=str(clean_path),
        regions=[
            Region(
                id="p002_b001",
                numeric_id=1,
                type="dialogue",
                bbox=(0, 0, 40, 40),
                text_boxes=((5, 5, 35, 35),),
                source_text="待って",
                translations={"vi": "Cũ 1"},
            ),
            Region(
                id="p002_b002",
                numeric_id=2,
                type="dialogue",
                bbox=(40, 40, 80, 80),
                text_boxes=((45, 45, 75, 75),),
                source_text="行こう",
                translations={"vi": "Cũ 2"},
            ),
        ],
    )
    metadata.write_json(metadata_path)

    monkeypatch.setattr(
        "pipeline.phase_b.translate_regions",
        lambda metadata, target_lang, style, provider: {"p002_b001": "Khoan đã"},
    )

    def fake_render(image, regions, target_lang):
        assert [region.id for region in regions] == ["p002_b001"]
        assert regions[0].translations["vi"] == "Khoan đã"
        return np.zeros((80, 80, 3), dtype=np.uint8)

    monkeypatch.setattr("pipeline.phase_b.render_regions", fake_render)

    result = run_phase_b_for_page(metadata, chapter_dir, "vi", "scanlation", "anthropic")

    assert metadata.regions[0].translations["vi"] == "Khoan đã"
    assert "vi" not in metadata.regions[1].translations
    assert len(result.bubbles) == 2
    assert result.bubbles[0].id == 1
    assert result.bubbles[0].text_jp == "待って"
    assert result.bubbles[0].text_vi == "Khoan đã"
    assert result.bubbles[1].id == 2
    assert result.bubbles[1].text_jp == "行こう"
    assert result.bubbles[1].text_vi == ""

    persisted = PageMetadata.read_json(metadata_path)
    assert persisted.regions[0].translations["vi"] == "Khoan đã"
    assert "vi" not in persisted.regions[1].translations


def test_run_phase_b_for_page_clears_stale_translation_for_blank_region_before_render(tmp_path: Path, monkeypatch):
    from pipeline.phase_b import run_phase_b_for_page

    chapter_dir = tmp_path / "output" / "chapter"
    clean_path = chapter_dir / "clean_pages" / "004.png"
    clean_path.parent.mkdir(parents=True)
    _write_test_image(clean_path, (80, 80, 3))
    source_path = _write_source(tmp_path, "004.png", (80, 80, 3))

    metadata = PageMetadata(
        page_id="004",
        image_path=str(source_path),
        clean_image_path=str(clean_path),
        regions=[
            Region(
                id="p004_b001",
                numeric_id=1,
                type="dialogue",
                bbox=(0, 0, 40, 40),
                text_boxes=((5, 5, 35, 35),),
                source_text="待って",
                translations={"vi": "Cũ 1"},
            ),
            Region(
                id="p004_b002",
                numeric_id=2,
                type="dialogue",
                bbox=(40, 40, 80, 80),
                text_boxes=((45, 45, 75, 75),),
                source_text="  ",
                translations={"vi": "old"},
            ),
        ],
    )

    monkeypatch.setattr(
        "pipeline.phase_b.translate_regions",
        lambda metadata, target_lang, style, provider: {"p004_b001": "Khoan đã"},
    )

    def fake_render(image, regions, target_lang):
        assert [region.id for region in regions] == ["p004_b001"]
        assert regions[0].translations["vi"] == "Khoan đã"
        return np.zeros((80, 80, 3), dtype=np.uint8)

    monkeypatch.setattr("pipeline.phase_b.render_regions", fake_render)

    result = run_phase_b_for_page(metadata, chapter_dir, "vi", "scanlation", "anthropic")

    assert metadata.regions[0].translations["vi"] == "Khoan đã"
    assert "vi" not in metadata.regions[1].translations
    assert len(result.bubbles) == 2
    assert result.bubbles[0].text_vi == "Khoan đã"
    assert result.bubbles[1].id == 2
    assert result.bubbles[1].text_jp == "  "
    assert result.bubbles[1].text_vi == ""


def test_run_phase_b_for_page_skips_sfx_translation_by_default(tmp_path: Path, monkeypatch):
    from pipeline.phase_b import run_phase_b_for_page

    chapter_dir = tmp_path / "output" / "chapter"
    clean_path = chapter_dir / "clean_pages" / "sfx.png"
    clean_path.parent.mkdir(parents=True)
    _write_test_image(clean_path, (80, 80, 3))
    source_path = _write_source(tmp_path, "sfx.png", (80, 80, 3))

    metadata = PageMetadata(
        page_id="sfx",
        image_path=str(source_path),
        clean_image_path=str(clean_path),
        regions=[
            Region(
                id="psfx_s001",
                numeric_id=1,
                type="sfx",
                bbox=(0, 0, 40, 40),
                source_text="ドカッ",
                translations={"vi": "old"},
            ),
            Region(
                id="psfx_b001",
                numeric_id=2,
                type="dialogue",
                bbox=(40, 40, 80, 80),
                text_boxes=((45, 45, 75, 75),),
                source_text="待って",
            ),
        ],
    )

    def fake_translate(page_metadata, target_lang, style, provider):
        assert [region.id for region in page_metadata.regions if region.type != "sfx"] == ["psfx_b001"]
        return {"psfx_b001": "Khoan đã"}

    monkeypatch.setattr("pipeline.phase_b.translate_regions", fake_translate)
    monkeypatch.setattr(
        "pipeline.phase_b.render_regions",
        lambda image, regions, target_lang: np.zeros((80, 80, 3), dtype=np.uint8),
    )

    result = run_phase_b_for_page(metadata, chapter_dir, "vi", "scanlation", "anthropic")

    assert metadata.regions[0].translations["vi"] == "old"
    assert metadata.regions[1].translations["vi"] == "Khoan đã"
    assert result.bubbles[0].text_vi == "old"
    assert result.bubbles[1].text_vi == "Khoan đã"


def test_run_phase_b_for_page_imwrite_failure_raises_without_persisting_metadata(tmp_path: Path, monkeypatch):
    from pipeline.phase_b import run_phase_b_for_page

    chapter_dir = tmp_path / "output" / "chapter"
    clean_path = chapter_dir / "clean_pages" / "003.png"
    metadata_path = chapter_dir / "metadata" / "003.json"
    clean_path.parent.mkdir(parents=True)
    metadata_path.parent.mkdir(parents=True)
    _write_test_image(clean_path, (80, 80, 3))
    source_path = _write_source(tmp_path, "003.png", (80, 80, 3))

    metadata = PageMetadata(
        page_id="003",
        image_path=str(source_path),
        clean_image_path=str(clean_path),
        regions=[
            Region(
                id="p003_b001",
                numeric_id=1,
                type="dialogue",
                bbox=(0, 0, 60, 60),
                text_boxes=((10, 10, 50, 50),),
                source_text="待って",
            )
        ],
    )
    metadata.write_json(metadata_path)

    monkeypatch.setattr(
        "pipeline.phase_b.translate_regions",
        lambda metadata, target_lang, style, provider: {"p003_b001": "Khoan đã"},
    )
    monkeypatch.setattr(
        "pipeline.phase_b.render_regions",
        lambda image, regions, target_lang: np.zeros((80, 80, 3), dtype=np.uint8),
    )
    monkeypatch.setattr("pipeline.phase_b.cv2.imwrite", lambda path, image: False)

    output_path = chapter_dir / "vi" / "003.png"
    with pytest.raises(ValueError) as exc_info:
        run_phase_b_for_page(metadata, chapter_dir, "vi", "scanlation", "anthropic")

    assert str(exc_info.value) == f"Không ghi được ảnh Phase B: {output_path}"
    persisted = PageMetadata.read_json(metadata_path)
    assert "vi" not in persisted.regions[0].translations


def test_phase_b_composites_clean_pixels_only_for_translated_regions(tmp_path: Path, monkeypatch):
    from pipeline.phase_b import run_phase_b_for_page

    chapter_dir = tmp_path / "output" / "chapter"
    clean_path = chapter_dir / "clean_pages" / "partial.png"
    clean_path.parent.mkdir(parents=True)
    source_path = tmp_path / "input" / "partial.png"
    source_path.parent.mkdir(parents=True)

    source = np.full((80, 80, 3), 255, dtype=np.uint8)
    cv2.line(source, (20, 20), (20, 40), (0, 0, 0), thickness=2)
    cv2.line(source, (60, 40), (60, 60), (0, 0, 0), thickness=2)
    clean = source.copy()
    cv2.rectangle(clean, (15, 15), (25, 45), (255, 255, 255), thickness=-1)
    cv2.rectangle(clean, (55, 35), (65, 65), (255, 255, 255), thickness=-1)
    assert cv2.imwrite(str(source_path), source)
    assert cv2.imwrite(str(clean_path), clean)

    metadata = PageMetadata(
        page_id="partial",
        image_path=str(source_path),
        clean_image_path=str(clean_path),
        regions=[
            Region(
                id="p_partial_1",
                numeric_id=1,
                type="dialogue",
                bbox=(10, 10, 30, 50),
                text_boxes=((15, 15, 25, 45),),
                source_text="一",
            ),
            Region(
                id="p_partial_2",
                numeric_id=2,
                type="dialogue",
                bbox=(50, 30, 70, 70),
                text_boxes=((55, 35, 65, 65),),
                source_text="二",
                translations={"vi": "stale"},
            ),
        ],
    )
    monkeypatch.setattr(
        "pipeline.phase_b.translate_regions",
        lambda *args, **kwargs: {"p_partial_1": "Một"},
    )
    monkeypatch.setattr(
        "pipeline.phase_b.render_regions",
        lambda image, regions, target_lang: image,
    )

    result = run_phase_b_for_page(metadata, chapter_dir)
    final = cv2.imread(str(result.output_path))

    assert tuple(final[30, 20]) == (255, 255, 255)
    assert tuple(final[50, 60]) == (0, 0, 0)
    assert result.rendered_count == 1
    assert result.preserved_count == 1
    assert "vi" not in metadata.regions[1].translations


@pytest.mark.parametrize("safety_reason", ["mask_incomplete", "mask_invalid"])
def test_phase_b_translates_reviewed_prose_but_preserves_source_pixels(
    tmp_path: Path,
    monkeypatch,
    safety_reason: str,
):
    from pipeline.phase_b import run_phase_b_for_page

    chapter_dir = tmp_path / "output" / "chapter"
    clean_path = chapter_dir / "clean_pages" / "review.png"
    clean_path.parent.mkdir(parents=True)
    source_path = tmp_path / "input" / "review.png"
    source_path.parent.mkdir(parents=True)
    source = np.full((50, 50, 3), 255, dtype=np.uint8)
    cv2.rectangle(source, (20, 20), (30, 30), (0, 0, 0), thickness=-1)
    clean = np.full_like(source, 255)
    assert cv2.imwrite(str(source_path), source)
    assert cv2.imwrite(str(clean_path), clean)
    region = Region(
        id="review_1",
        numeric_id=1,
        type="dialogue",
        bbox=(10, 10, 40, 40),
        text_boxes=((20, 20, 30, 30),),
        source_text="待って",
        processing_state="review",
        review_reasons=[safety_reason],
        translations={"vi": "Khoan đã"},
    )
    metadata = PageMetadata("review", str(source_path), str(clean_path), [region])
    monkeypatch.setattr(
        "pipeline.phase_b.translate_regions",
        lambda *args, **kwargs: {region.id: "Bản dịch mới"},
    )
    monkeypatch.setattr(
        "pipeline.phase_b.render_regions",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("reviewed mask must not auto-render")
        ),
    )

    result = run_phase_b_for_page(metadata, chapter_dir)

    assert np.array_equal(cv2.imread(str(result.output_path)), source)
    assert region.translations["vi"] == "Bản dịch mới"
    assert region.review_reasons == [safety_reason]
    assert result.review_count == 1
    assert result.rendered_count == 0
    assert result.warnings


def test_phase_b_retries_invalid_reviewed_prose_but_still_preserves_source_pixels(
    tmp_path: Path, monkeypatch
):
    from pipeline.phase_b import run_phase_b_for_page

    chapter_dir = tmp_path / "output" / "chapter"
    clean_path = chapter_dir / "clean_pages" / "blocked-invalid.png"
    clean_path.parent.mkdir(parents=True)
    source_path = _write_source(tmp_path, "blocked-invalid.png", (60, 60, 3))
    _write_test_image(clean_path, (60, 60, 3))
    region = Region(
        id="blocked-invalid",
        numeric_id=1,
        type="ambient",
        bbox=(5, 5, 50, 50),
        text_boxes=((10, 10, 45, 45),),
        source_text="Narration continues here",
        processing_state="review",
        review_reasons=["translation_invalid", "mask_incomplete"],
        translations={"vi": "stale"},
        translation_segments={
            "vi": [
                {"id": "stale", "text": "stale", "source_span_ids": []}
            ]
        },
    )
    metadata = PageMetadata(
        "blocked-invalid", str(source_path), str(clean_path), [region]
    )
    outcome = _structured_outcome_for([region], attempts=1)
    monkeypatch.setattr(
        "pipeline.phase_b.translate_regions_structured",
        lambda *args, **kwargs: outcome,
    )
    monkeypatch.setattr(
        "pipeline.phase_b.render_regions",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("reviewed mask must not auto-render")
        ),
    )

    from pipeline.chapter_context import ChapterContext

    result = run_phase_b_for_page(
        metadata,
        chapter_dir,
        chapter_context=ChapterContext(),
    )

    assert region.translations["vi"] == "translated blocked-invalid"
    assert region.translation_segments["vi"]
    assert region.translation_diagnostics["vi"]["status"] == "translated"
    assert region.review_reasons == ["mask_incomplete"]
    assert np.array_equal(cv2.imread(str(result.output_path)), cv2.imread(str(source_path)))
    assert result.diagnostics.counts["translation_invalid"] == 0


def test_phase_b_does_not_clear_or_block_translation_valid_for_another_target(
    tmp_path: Path, monkeypatch
):
    from pipeline.phase_b import run_phase_b_for_page

    chapter_dir = tmp_path / "output" / "chapter"
    clean_path = chapter_dir / "clean_pages" / "cross-target.png"
    clean_path.parent.mkdir(parents=True)
    source_path = _write_source(tmp_path, "cross-target.png", (60, 60, 3))
    source = cv2.imread(str(source_path))
    cv2.line(source, (30, 15), (30, 40), (0, 0, 0), thickness=2)
    assert cv2.imwrite(str(source_path), source)
    _write_test_image(clean_path, (60, 60, 3))
    region = Region(
        id="cross-target",
        numeric_id=1,
        type="dialogue",
        bbox=(5, 5, 50, 50),
        text_boxes=((10, 10, 45, 45),),
        source_text="Wait for me",
        processing_state="review",
        review_reasons=["translation_invalid"],
        translations={"en": "Wait for me"},
        translation_diagnostics={
            "fr": {
                "status": "translation_invalid",
                "stage": "repair",
                "errors": ["negation_missing"],
                "attempts": 2,
            }
        },
    )
    metadata = PageMetadata(
        "cross-target", str(source_path), str(clean_path), [region]
    )
    rendered_targets: list[str] = []
    monkeypatch.setattr(
        "pipeline.phase_b.translate_regions",
        lambda *args, **kwargs: {region.id: "Wait for me"},
    )

    def render(image, regions, target_lang):
        rendered_targets.append(target_lang)
        assert regions == [region]
        assert tuple(int(value) for value in image[30, 30]) == (255, 255, 255)
        return image

    monkeypatch.setattr("pipeline.phase_b.render_regions", render)

    result = run_phase_b_for_page(metadata, chapter_dir, target_lang="en")

    assert region.translations["en"] == "Wait for me"
    assert region.translation_diagnostics["fr"]["status"] == "translation_invalid"
    assert rendered_targets == ["en"]
    assert result.rendered_count == 1
    assert result.review_count == 0
    assert result.diagnostics.counts["translation_invalid"] == 0
    assert result.diagnostics.quality == "ok"
    assert tuple(
        int(value) for value in cv2.imread(str(result.output_path))[30, 30]
    ) == (255, 255, 255)


def test_phase_b_shape_mismatch_does_not_overwrite_existing_final(tmp_path: Path):
    from pipeline.phase_b import run_phase_b_for_page

    chapter_dir = tmp_path / "output" / "chapter"
    source_path = tmp_path / "input" / "shape.png"
    clean_path = chapter_dir / "clean_pages" / "shape.png"
    output_path = chapter_dir / "vi" / "shape.png"
    source_path.parent.mkdir(parents=True)
    clean_path.parent.mkdir(parents=True)
    output_path.parent.mkdir(parents=True)
    source = np.full((40, 40, 3), 10, dtype=np.uint8)
    clean = np.full((30, 40, 3), 200, dtype=np.uint8)
    previous = np.full((20, 20, 3), 77, dtype=np.uint8)
    assert cv2.imwrite(str(source_path), source)
    assert cv2.imwrite(str(clean_path), clean)
    assert cv2.imwrite(str(output_path), previous)
    metadata = PageMetadata("shape", str(source_path), str(clean_path), [])

    with pytest.raises(ValueError, match="Kích thước source/clean không khớp"):
        run_phase_b_for_page(metadata, chapter_dir)

    assert np.array_equal(cv2.imread(str(output_path)), previous)


def test_phase_b_missing_source_does_not_overwrite_existing_final(tmp_path: Path):
    from pipeline.phase_b import run_phase_b_for_page

    chapter_dir = tmp_path / "output" / "chapter"
    clean_path = chapter_dir / "clean_pages" / "missing_source.png"
    output_path = chapter_dir / "vi" / "missing_source.png"
    clean_path.parent.mkdir(parents=True)
    output_path.parent.mkdir(parents=True)
    clean = np.full((30, 30, 3), 200, dtype=np.uint8)
    previous = np.full((20, 20, 3), 77, dtype=np.uint8)
    assert cv2.imwrite(str(clean_path), clean)
    assert cv2.imwrite(str(output_path), previous)
    missing_source = tmp_path / "input" / "does-not-exist.png"
    metadata = PageMetadata("missing_source", str(missing_source), str(clean_path), [])

    with pytest.raises(ValueError, match="Không đọc được source image"):
        run_phase_b_for_page(metadata, chapter_dir)

    assert np.array_equal(cv2.imread(str(output_path)), previous)


def test_phase_b_does_not_exceed_two_provider_calls_after_repair(
    tmp_path: Path, monkeypatch
):
    from pipeline.chapter_context import ChapterContext
    from pipeline.phase_b import run_phase_b_for_page

    chapter_dir = tmp_path / "output" / "chapter"
    clean_path = chapter_dir / "clean_pages" / "budget.png"
    clean_path.parent.mkdir(parents=True)
    source_path = _write_source(tmp_path, "budget.png", (80, 80, 3))
    _write_test_image(clean_path, (80, 80, 3))
    regions = [
        Region(
            id=f"budget-{index}",
            numeric_id=index,
            type="ambient",
            bbox=(5 + index * 30, 5, 30 + index * 30, 50),
            text_boxes=((10 + index * 30, 10, 25 + index * 30, 40),),
            source_text=f"source text number {index}",
        )
        for index in (0, 1)
    ]
    metadata = PageMetadata("budget", str(source_path), str(clean_path), regions)
    outcome = _structured_outcome_for(regions, attempts=2)
    compact_calls = {"count": 0}

    monkeypatch.setattr(
        "pipeline.phase_b.translate_regions_structured",
        lambda *args, **kwargs: outcome,
    )

    def layout_fails(image, rendered_regions, target_lang):
        for region in rendered_regions:
            region.render["status"] = "layout_unfit"
            region.add_review_reason("layout_unfit")
        return image

    def compact_must_not_run(*args, **kwargs):
        compact_calls["count"] += 1
        raise AssertionError("initial + repair already exhausted the page call budget")

    monkeypatch.setattr("pipeline.phase_b.render_regions", layout_fails)
    monkeypatch.setattr("pipeline.phase_b.compact_rewrite_regions", compact_must_not_run)

    result = run_phase_b_for_page(
        metadata,
        chapter_dir,
        chapter_context=ChapterContext(),
    )

    assert compact_calls["count"] == 0
    assert result.rendered_count == 0
    assert result.diagnostics.validation["attempts"] == 2


def test_phase_b_uses_only_remaining_page_call_budget_for_compact_rewrites(
    tmp_path: Path, monkeypatch
):
    from pipeline.chapter_context import ChapterContext
    from pipeline.phase_b import run_phase_b_for_page
    from pipeline.translate import _valid_structured_outcome

    chapter_dir = tmp_path / "output" / "chapter"
    clean_path = chapter_dir / "clean_pages" / "compact-budget.png"
    clean_path.parent.mkdir(parents=True)
    source_path = _write_source(tmp_path, "compact-budget.png", (80, 80, 3))
    _write_test_image(clean_path, (80, 80, 3))
    regions = [
        Region(
            id=f"compact-{index}",
            numeric_id=index,
            type="ambient",
            bbox=(5 + index * 30, 5, 30 + index * 30, 50),
            text_boxes=((10 + index * 30, 10, 25 + index * 30, 40),),
            source_text=f"source text number {index}",
        )
        for index in (0, 1)
    ]
    metadata = PageMetadata(
        "compact-budget", str(source_path), str(clean_path), regions
    )
    outcome = _structured_outcome_for(regions, attempts=1)
    compact_batches: list[list[str]] = []
    render_calls = {"count": 0}

    monkeypatch.setattr(
        "pipeline.phase_b.translate_regions_structured",
        lambda *args, **kwargs: outcome,
    )

    def render(image, rendered_regions, target_lang):
        render_calls["count"] += 1
        if render_calls["count"] == 1:
            for region in rendered_regions:
                region.render["status"] = "layout_unfit"
                region.add_review_reason("layout_unfit")
        else:
            for region in rendered_regions:
                region.render["status"] = "rendered"
                region.remove_review_reason("layout_unfit")
        return image

    def compact(rewrite_regions, originals, *args, **kwargs):
        compact_batches.append([region.id for region in rewrite_regions])
        rewritten = []
        for region in rewrite_regions:
            original = originals[region.id]
            rewritten.append(type(original)(
                region_id=original.region_id,
                full_translation="short",
                segments=(
                    type(original.segments[0])(
                        text="short",
                        source_span_ids=original.segments[0].source_span_ids,
                        id=original.segments[0].id,
                    ),
                ),
            ))
        return _valid_structured_outcome(
            rewritten, attempts=1, stage="compact_rewrite"
        )

    monkeypatch.setattr("pipeline.phase_b.render_regions", render)
    monkeypatch.setattr("pipeline.phase_b.compact_rewrite_regions", compact)

    result = run_phase_b_for_page(
        metadata,
        chapter_dir,
        chapter_context=ChapterContext(),
    )

    assert compact_batches == [[region.id for region in regions]]
    assert result.rendered_count == 2
    assert result.diagnostics.validation["attempts"] == 2


def test_duplicate_ink_layout_failure_skips_compact_rewrite(
    tmp_path: Path, monkeypatch
):
    """A region blocked by another region's glyphs is not too long to fit.

    Shortening its translation cannot help — the pixels are taken — so the
    provider call would spend page budget and degrade the text for nothing.
    """
    from pipeline.chapter_context import ChapterContext
    from pipeline.phase_b import run_phase_b_for_page
    from pipeline.render import DUPLICATE_INK_REJECT_REASON

    chapter_dir = tmp_path / "output" / "chapter"
    clean_path = chapter_dir / "clean_pages" / "duplicate-ink.png"
    clean_path.parent.mkdir(parents=True)
    source_path = _write_source(tmp_path, "duplicate-ink.png", (80, 80, 3))
    _write_test_image(clean_path, (80, 80, 3))
    regions = [
        Region(
            id=f"ink-{index}",
            numeric_id=index,
            type="ambient",
            bbox=(5 + index * 30, 5, 30 + index * 30, 50),
            text_boxes=((10 + index * 30, 10, 25 + index * 30, 40),),
            source_text=f"source text number {index}",
        )
        for index in (0, 1)
    ]
    metadata = PageMetadata("duplicate-ink", str(source_path), str(clean_path), regions)
    outcome = _structured_outcome_for(regions, attempts=1)
    compact_batches: list[list[str]] = []

    monkeypatch.setattr(
        "pipeline.phase_b.translate_regions_structured",
        lambda *args, **kwargs: outcome,
    )

    def duplicate_ink_blocks_second(image, rendered_regions, target_lang):
        for index, region in enumerate(rendered_regions):
            region.render["status"] = "layout_unfit"
            region.render["reject_reason"] = (
                DUPLICATE_INK_REJECT_REASON if index else "layout_unfit"
            )
            region.add_review_reason("layout_unfit")
        return image

    def compact(rewrite_regions, originals, *args, **kwargs):
        compact_batches.append([region.id for region in rewrite_regions])
        raise AssertionError("stop after recording the batch")

    monkeypatch.setattr(
        "pipeline.phase_b.render_regions", duplicate_ink_blocks_second
    )
    monkeypatch.setattr("pipeline.phase_b.compact_rewrite_regions", compact)

    with pytest.raises(AssertionError, match="stop after recording"):
        run_phase_b_for_page(
            metadata,
            chapter_dir,
            chapter_context=ChapterContext(),
        )

    # Only the genuinely-oversized region is worth a rewrite call.
    assert compact_batches == [["ink-0"]]


def test_invalid_compact_rewrite_updates_page_validation_diagnostics(
    tmp_path: Path, monkeypatch
):
    from pipeline.chapter_context import ChapterContext
    from pipeline.phase_b import run_phase_b_for_page
    from pipeline.translate import _invalid_structured_outcome

    chapter_dir = tmp_path / "output" / "chapter"
    clean_path = chapter_dir / "clean_pages" / "compact-invalid.png"
    clean_path.parent.mkdir(parents=True)
    source_path = _write_source(tmp_path, "compact-invalid.png", (60, 60, 3))
    _write_test_image(clean_path, (60, 60, 3))
    region = Region(
        id="compact-invalid",
        numeric_id=1,
        type="ambient",
        bbox=(5, 5, 50, 50),
        text_boxes=((10, 10, 45, 45),),
        source_text="source text number 4",
    )
    metadata = PageMetadata(
        "compact-invalid", str(source_path), str(clean_path), [region]
    )
    outcome = _structured_outcome_for([region], attempts=1)
    monkeypatch.setattr(
        "pipeline.phase_b.translate_regions_structured",
        lambda *args, **kwargs: outcome,
    )

    def layout_fails(image, rendered_regions, target_lang):
        for item in rendered_regions:
            item.render["status"] = "layout_unfit"
            item.add_review_reason("layout_unfit")
        return image

    monkeypatch.setattr("pipeline.phase_b.render_regions", layout_fails)
    monkeypatch.setattr(
        "pipeline.phase_b.compact_rewrite_regions",
        lambda *args, **kwargs: _invalid_structured_outcome(
            [region],
            "vi",
            ["number_missing:compact-invalid:4"],
            attempts=1,
            stage="compact_rewrite",
            mutate_regions=False,
        ),
    )

    result = run_phase_b_for_page(
        metadata,
        chapter_dir,
        chapter_context=ChapterContext(),
    )
    diagnostics = result.diagnostics.to_dict()

    assert result.rendered_count == 0
    assert diagnostics["quality"] == "review"
    assert diagnostics["counts"]["translation_invalid"] == 0
    assert diagnostics["validation"]["status"] == "ok"
    assert diagnostics["validation"]["attempts"] == 2
    assert diagnostics["validation"]["affected_region_ids"] == []
    assert diagnostics["validation"]["error_codes"] == []
    assert region.translations["vi"] == "translated compact-invalid"
    assert region.review_reasons == ["layout_unfit"]
    assert region.render["compact_rewrite"] == {
        "status": "failed",
        "attempts": 1,
        "errors": ["number_missing:compact-invalid:4"],
        "provider": "",
        "model": "",
    }


def _focus_metadata(tmp_path: Path, region_ids: list[str]):
    from pipeline.models import PageMetadata, Region

    chapter_dir = tmp_path / "output" / "chapter"
    clean_path = chapter_dir / "clean_pages" / "focus.png"
    clean_path.parent.mkdir(parents=True)
    source_path = _write_source(tmp_path, "focus.png", (80, 80, 3))
    _write_test_image(clean_path, (80, 80, 3))
    regions = [
        Region(
            id=region_id,
            numeric_id=index + 1,
            type="dialogue",
            bbox=(x, 0, x + 30, 40),
            text_boxes=((x, 0, x + 30, 40),),
            source_text="待って",
            confidence=1.0,
            reading_order=index + 1,
        )
        for index, (region_id, x) in enumerate(zip(region_ids, (5, 45)))
    ]
    metadata = PageMetadata(
        page_id="focus",
        image_path=str(source_path),
        clean_image_path=str(clean_path),
        regions=regions,
    )
    return metadata, chapter_dir


def test_focus_skips_page_without_matching_region(tmp_path: Path, monkeypatch):
    from pipeline.phase_b import run_phase_b_for_page

    metadata, chapter_dir = _focus_metadata(tmp_path, ["p001_b001", "p001_b002"])
    called = {"translate": 0, "render": 0}

    def fake_translate(*args, **kwargs):
        called["translate"] += 1
        return {}

    def fake_render(image, regions, target_lang, *args, **kwargs):
        called["render"] += 1
        return np.zeros((80, 80, 3), dtype=np.uint8)

    monkeypatch.setattr("pipeline.phase_b.translate_regions", fake_translate)
    monkeypatch.setattr("pipeline.phase_b.render_regions", fake_render)

    result = run_phase_b_for_page(
        metadata,
        chapter_dir,
        "vi",
        "scanlation",
        "anthropic",
        focus_region_ids={"p999_b999"},
    )

    assert result.rendered_count == 0
    assert called == {"translate": 0, "render": 0}
    written = cv2.imread(str(result.output_path))
    assert np.all(written == 255)


def test_focus_only_translates_and_renders_focused_regions(tmp_path: Path, monkeypatch):
    from pipeline.phase_b import run_phase_b_for_page

    metadata, chapter_dir = _focus_metadata(tmp_path, ["p001_b001", "p001_b002"])
    translated_ids: list[str] = []
    rendered_ids: list[list[str]] = []

    def fake_translate(metadata_arg, target_lang, style, provider):
        ids = {region.id for region in metadata_arg.regions}
        translated_ids.extend(sorted(ids))
        return {region_id: "text" for region_id in ids}

    def fake_render(image, regions, target_lang, *args, **kwargs):
        rendered_ids.append(sorted(region.id for region in regions))
        return np.zeros((80, 80, 3), dtype=np.uint8)

    monkeypatch.setattr("pipeline.phase_b.translate_regions", fake_translate)
    monkeypatch.setattr("pipeline.phase_b.render_regions", fake_render)

    run_phase_b_for_page(
        metadata,
        chapter_dir,
        "vi",
        "scanlation",
        "anthropic",
        focus_region_ids={"p001_b002"},
    )

    assert translated_ids == ["p001_b002"]
    assert rendered_ids == [["p001_b002"]]
    assert "vi" not in metadata.regions[0].translations
