import zipfile
import shutil
from pathlib import Path

import pytest

from backend.jobs import scan_images, export_archive, export_archive_with_summary


class EventList:
    def __init__(self) -> None:
        self.items: list = []

    def put(self, event) -> None:
        self.items.append(event)

    def empty(self) -> bool:
        return not self.items

    def get(self):
        return self.items.pop(0) if self.items else None


def bubble_tuples(bubbles):
    return [(bubble.id, bubble.text_jp, bubble.text_vi) for bubble in bubbles]


def _prove_legacy_output(source: Path, output_root: Path) -> None:
    """Old fixture outputs are adoptable only with matching originals."""
    original = output_root / source.parent.name / ".original" / source.name
    original.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, original)


def test_aggregate_page_diagnostics_sums_chapter_payloads():
    from backend.jobs import _aggregate_page_diagnostics

    diagnostics = _aggregate_page_diagnostics(
        [
            {
                "schema_version": 1,
                "page_id": "001",
                "target_language": "en",
                "quality": "ok",
                "counts": {
                    "total": 2,
                    "eligible": 2,
                    "translated": 2,
                    "rendered": 2,
                    "preserved": 0,
                    "review": 0,
                    "sfx_excluded": 0,
                    "translation_invalid": 0,
                    "future_count": 1,
                },
                "skip_reason_counts": {"sfx_excluded": 1},
                "review_reason_counts": {},
                "validation": {
                    "status": "ok",
                    "attempts": 1,
                    "cache_hit": True,
                    "error_codes": [],
                    "affected_region_ids": [],
                },
            },
            {
                "schema_version": 2,
                "page_id": "002",
                "target_language": "en",
                "quality": "preserved",
                "counts": {
                    "total": 3,
                    "eligible": 2,
                    "translated": 0,
                    "rendered": 0,
                    "preserved": 3,
                    "review": 1,
                    "sfx_excluded": 1,
                    "translation_invalid": 1,
                    "future_count": 2,
                },
                "skip_reason_counts": {
                    "sfx_excluded": 1,
                    "translation_invalid": 1,
                },
                "review_reason_counts": {"translation_invalid": 1},
                "validation": {
                    "status": "translation_invalid",
                    "attempts": 2,
                    "cache_hit": False,
                    "error_codes": {
                        "missing_id": 2,
                        "segment_mismatch": 1,
                    },
                    "affected_region_ids": ["p002_r002", "p002_r001"],
                },
            },
        ]
    )

    assert diagnostics is not None
    assert diagnostics["scope"] == "chapter"
    assert diagnostics["page_count"] == 2
    assert diagnostics["schema_version"] == 2
    assert diagnostics["page_id"] == ""
    assert diagnostics["target_language"] == "en"
    assert diagnostics["quality"] == "partial"
    assert diagnostics["counts"] == {
        "total": 5,
        "eligible": 4,
        "translated": 2,
        "rendered": 2,
        "preserved": 3,
        "review": 1,
        "sfx_excluded": 1,
        "translation_invalid": 1,
        "future_count": 3,
    }
    assert diagnostics["skip_reason_counts"] == {
        "sfx_excluded": 2,
        "translation_invalid": 1,
    }
    assert diagnostics["review_reason_counts"] == {"translation_invalid": 1}
    assert diagnostics["validation"] == {
        "status": "partial",
        "attempts": 3,
        "cache_hit": True,
        "error_codes": {"missing_id": 2, "segment_mismatch": 1},
        "affected_region_ids": ["p002_r001", "p002_r002"],
    }


def test_aggregate_page_diagnostics_ignores_absent_legacy_payloads():
    from backend.jobs import _aggregate_page_diagnostics

    assert _aggregate_page_diagnostics([]) is None
    assert _aggregate_page_diagnostics([None, object()]) is None


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ({"total": 0}, "ok"),
        (
            {
                "total": 1,
                "translated": 0,
                "translation_invalid": 1,
            },
            "preserved",
        ),
        ({"total": 1, "rendered": 0, "review": 1}, "review"),
        (
            {"total": 2, "eligible": 2, "translated": 2, "rendered": 1},
            "partial",
        ),
        ({"total": 1, "eligible": 1, "rendered": 1}, "ok"),
    ],
)
def test_aggregate_diagnostic_quality_matches_page_semantics(counts, expected):
    from backend.jobs import _aggregate_diagnostic_quality

    assert _aggregate_diagnostic_quality(counts) == expected


def test_scan_images_returns_supported_files_sorted(tmp_path: Path):
    (tmp_path / "002.png").write_bytes(b"x")
    (tmp_path / "001.jpg").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("skip", encoding="utf-8")

    files = scan_images(str(tmp_path))

    assert [p.name for p in files] == ["001.jpg", "002.png"]


def test_scan_images_rejects_missing_folder(tmp_path: Path):
    with pytest.raises(ValueError, match="Thư mục không tồn tại"):
        scan_images(str(tmp_path / "missing"))


def test_export_archive_creates_cbz_from_output(tmp_path: Path, monkeypatch):
    output_root = tmp_path / "output"
    chapter_dir = output_root / "chapter"
    chapter_dir.mkdir(parents=True)
    (chapter_dir / "001.png").write_bytes(b"page")
    (chapter_dir / "notes.txt").write_text("skip", encoding="utf-8")

    monkeypatch.setattr("backend.jobs.get_output_dir", lambda: output_root)

    archive = export_archive(str(tmp_path / "chapter"), "CBZ")

    assert archive.suffix == ".cbz"
    assert archive.exists()


def test_export_archive_excludes_original_subfolder(tmp_path, monkeypatch):
    output_root = tmp_path / "output"
    chapter = output_root / "chapter"
    chapter.mkdir(parents=True)
    (chapter / "001.png").write_bytes(b"page")
    original_dir = chapter / ".original"
    original_dir.mkdir()
    (original_dir / "001.png").write_bytes(b"original")

    monkeypatch.setattr("backend.jobs.get_output_dir", lambda: output_root)

    archive = export_archive(str(tmp_path / "chapter"), "CBZ")

    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
    assert names == {"001.png"}


@pytest.mark.parametrize("with_summary", [False, True])
def test_export_archive_natural_sorts_page_names(
    tmp_path, monkeypatch, with_summary
):
    output_root = tmp_path / "output"
    chapter = output_root / "chapter"
    chapter.mkdir(parents=True)
    for name in ("1.png", "10.png", "2.png"):
        (chapter / name).write_bytes(name.encode("ascii"))

    monkeypatch.setattr("backend.jobs.get_output_dir", lambda: output_root)

    if with_summary:
        archive = export_archive_with_summary(
            str(tmp_path / "chapter"), "CBZ"
        ).archive_path
    else:
        archive = export_archive(str(tmp_path / "chapter"), "CBZ")

    with zipfile.ZipFile(archive) as zf:
        assert zf.namelist() == ["1.png", "2.png", "10.png"]


def test_manifest_scopes_export_images_metadata_and_diagnostics(tmp_path, monkeypatch):
    import cv2
    import numpy as np

    from backend.jobs import _write_page_manifest
    from pipeline.models import PageMetadata, Region

    output_root = tmp_path / "output"
    chapter = output_root / "chapter"
    metadata_dir = chapter / "metadata"
    work_dir = chapter / "work"
    clean_dir = chapter / "clean_pages"
    metadata_dir.mkdir(parents=True)
    work_dir.mkdir()
    clean_dir.mkdir()
    current_image = np.full((30, 30, 3), 255, dtype=np.uint8)
    for directory in (chapter, work_dir, clean_dir):
        assert cv2.imwrite(str(directory / "current.png"), current_image)
    assert cv2.imwrite(str(chapter / "stale.png"), current_image)
    PageMetadata(
        "001",
        str(work_dir / "current.png"),
        str(clean_dir / "current.png"),
        [],
    ).write_json(metadata_dir / "001.json")
    PageMetadata(
        "stale",
        str(work_dir / "current.png"),
        str(clean_dir / "current.png"),
        [
            Region(
                id="stale-review",
                numeric_id=1,
                type="dialogue",
                bbox=(0, 0, 20, 20),
                text_boxes=((2, 2, 18, 18),),
                source_text="stale",
                processing_state="review",
                review_reasons=["mask_incomplete"],
            )
        ],
    ).write_json(metadata_dir / "stale.json")
    _write_page_manifest(
        chapter,
        str(tmp_path / "chapter"),
        [
            {
                "page_id": "001",
                "input_page": 1,
                "source_filename": "current.png",
                "source_stem": "current",
                "split_part": None,
                "output_name": "current.png",
            }
        ],
    )
    monkeypatch.setattr("backend.jobs.get_output_dir", lambda: output_root)

    summary = export_archive_with_summary(str(tmp_path / "chapter"), "CBZ")
    legacy = export_archive(str(tmp_path / "chapter"), "CBZ")

    assert summary.review_count == 0
    assert summary.preserved_count == 0
    with zipfile.ZipFile(summary.archive_path) as archive:
        assert archive.namelist() == ["current.png"]
    with zipfile.ZipFile(legacy) as archive:
        assert archive.namelist() == ["current.png"]

    (chapter / "current.png").unlink()
    rebuilt = export_archive_with_summary(str(tmp_path / "chapter"), "CBZ")
    with zipfile.ZipFile(rebuilt.archive_path) as archive:
        assert archive.namelist() == ["current.png"]
    with pytest.raises(ValueError, match="Thiếu kết quả của page_manifest"):
        export_archive(str(tmp_path / "chapter"), "CBZ")

    assert cv2.imwrite(str(chapter / "missing.png"), current_image)
    _write_page_manifest(
        chapter,
        str(tmp_path / "chapter"),
        [
            {"page_id": "001", "output_name": "current.png"},
            {"page_id": "missing", "output_name": "missing.png"},
        ],
    )
    with pytest.raises(ValueError, match="không thể dựng export an toàn"):
        export_archive_with_summary(
            str(tmp_path / "chapter"),
            "CBZ",
            target_lang="fr",
        )


def test_export_archive_rejects_original_only_output(tmp_path, monkeypatch):
    output_root = tmp_path / "output"
    chapter = output_root / "chapter"
    original_dir = chapter / ".original"
    original_dir.mkdir(parents=True)
    (original_dir / "001.png").write_bytes(b"original")

    monkeypatch.setattr("backend.jobs.get_output_dir", lambda: output_root)

    with pytest.raises(ValueError, match="Chưa có kết quả dịch"):
        export_archive(str(tmp_path / "chapter"), "CBZ")


def test_export_archive_summary_warns_and_keeps_export_available(tmp_path, monkeypatch):
    import cv2
    import numpy as np

    from pipeline.models import PageMetadata, Region

    output_root = tmp_path / "output"
    chapter = output_root / "chapter"
    metadata_dir = chapter / "metadata"
    metadata_dir.mkdir(parents=True)
    (chapter / "001.png").write_bytes(b"page")
    source_path = chapter / "work" / "001.png"
    clean_path = chapter / "clean_pages" / "001.png"
    source_path.parent.mkdir()
    clean_path.parent.mkdir()
    assert cv2.imwrite(str(source_path), np.full((40, 40, 3), 255, dtype=np.uint8))
    assert cv2.imwrite(str(clean_path), np.full((40, 40, 3), 255, dtype=np.uint8))
    PageMetadata(
        page_id="001",
        image_path=str(source_path),
        clean_image_path=str(clean_path),
        regions=[
            Region(
                id="p001_b001",
                numeric_id=1,
                type="dialogue",
                bbox=(0, 0, 10, 10),
                text_boxes=((1, 1, 5, 5),),
                source_text="翻訳済み",
                translations={"vi": "Đã dịch"},
            ),
            Region(
                id="p001_b002",
                numeric_id=2,
                type="dialogue",
                bbox=(10, 10, 20, 20),
                text_boxes=((11, 11, 15, 15),),
                source_text="確認",
                processing_state="review",
                review_reasons=["ambiguous_owner"],
            ),
        ],
    ).write_json(metadata_dir / "001.json")
    monkeypatch.setattr("backend.jobs.get_output_dir", lambda: output_root)
    monkeypatch.setattr(
        "pipeline.render.render_regions",
        lambda image, regions, target_lang: np.zeros_like(image),
    )

    result = export_archive_with_summary(str(tmp_path / "chapter"), "CBZ")

    assert result.archive_path.exists()
    assert result.rendered_count == 1
    assert result.preserved_count == 1
    assert result.review_count == 1
    assert result.warnings
    with zipfile.ZipFile(result.archive_path) as archive:
        exported = cv2.imdecode(
            np.frombuffer(archive.read("001.png"), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
    assert np.array_equal(exported[15, 15], np.array([255, 255, 255], dtype=np.uint8))


def test_export_preserves_only_layout_failures_and_keeps_successful_regions(tmp_path, monkeypatch):
    import cv2
    import numpy as np

    from pipeline.models import PageMetadata, Region

    output_root = tmp_path / "output"
    chapter = output_root / "chapter"
    metadata_dir = chapter / "metadata"
    metadata_dir.mkdir(parents=True)
    (chapter / "001.png").write_bytes(b"placeholder")
    source_path = chapter / "work" / "001.png"
    clean_path = chapter / "clean_pages" / "001.png"
    source_path.parent.mkdir()
    clean_path.parent.mkdir()
    source = np.full((40, 40, 3), 255, dtype=np.uint8)
    clean = np.full((40, 40, 3), 180, dtype=np.uint8)
    assert cv2.imwrite(str(source_path), source)
    assert cv2.imwrite(str(clean_path), clean)
    regions = [
        Region(
            id="success",
            numeric_id=1,
            type="dialogue",
            bbox=(0, 0, 18, 18),
            text_boxes=((2, 2, 14, 14),),
            source_text="一",
            translations={"vi": "Một"},
        ),
        Region(
            id="failure",
            numeric_id=2,
            type="dialogue",
            bbox=(22, 22, 40, 40),
            text_boxes=((24, 24, 36, 36),),
            source_text="二",
            translations={"vi": "Hai"},
        ),
    ]
    PageMetadata("001", str(source_path), str(clean_path), regions).write_json(
        metadata_dir / "001.json"
    )

    def fake_mask(image_or_shape, selected, pad=4, **_kwargs):
        shape = image_or_shape.shape if hasattr(image_or_shape, "shape") else image_or_shape
        mask = np.zeros(shape[:2], dtype=np.uint8)
        for region in selected:
            x1, y1, x2, y2 = region.bbox
            mask[y1:y2, x1:x2] = 255
        return mask

    def fake_render(image, selected, target_lang, *, obstacle_regions=None):
        rendered = image.copy()
        for region in selected:
            if region.id == "success":
                region.render = {**region.render, "status": "rendered"}
                rendered[8, 8] = (0, 0, 255)
            else:
                region.render = {**region.render, "status": "layout_unfit"}
                region.add_review_reason("layout_unfit")
        return rendered

    monkeypatch.setattr("backend.jobs.get_output_dir", lambda: output_root)
    monkeypatch.setattr("pipeline.inpaint.make_region_mask", fake_mask)
    monkeypatch.setattr("pipeline.render.render_regions", fake_render)

    result = export_archive_with_summary(str(tmp_path / "chapter"), "CBZ")

    assert result.rendered_count == 1
    assert result.preserved_count == 1
    assert any("1 vùng" in warning for warning in result.warnings)
    with zipfile.ZipFile(result.archive_path) as archive:
        exported = cv2.imdecode(
            np.frombuffer(archive.read("001.png"), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
    assert tuple(int(value) for value in exported[8, 8]) == (0, 0, 255)
    assert np.array_equal(exported[30, 30], source[30, 30])


def test_run_translation_job_emits_bubbles_and_source_path(tmp_path, monkeypatch):
    output_root = tmp_path / "output"
    monkeypatch.setattr("backend.jobs.get_output_dir", lambda: output_root)

    import cv2
    import numpy as np
    from backend.schemas import BubbleTranslation
    from pipeline.diagnostics import build_page_diagnostics
    from pipeline.models import PageMetadata, Region
    from pipeline.phase_b import PhaseBResult

    src = tmp_path / "chapter" / "001.png"
    src.parent.mkdir(parents=True)
    cv2.imwrite(str(src), np.full((100, 100, 3), 255, dtype=np.uint8))
    _prove_legacy_output(src, output_root)

    bubble_region = Region(
        id="p001_t001",
        numeric_id=1,
        type="ambient",
        bbox=(0, 0, 100, 100),
        polygon=((0, 0), (100, 0), (100, 100), (0, 100)),
        text_boxes=((0, 0, 100, 100),),
        source_text="こんにちは",
        confidence=1.0,
        reading_order=1,
    )
    clean_path = output_root / "chapter" / "clean_pages" / "001.png"
    clean_path.parent.mkdir(parents=True)
    cv2.imwrite(str(clean_path), np.zeros((100, 100, 3), dtype=np.uint8))
    metadata_with_bubble = PageMetadata(
        page_id="001",
        image_path=str(src),
        clean_image_path=str(clean_path),
        regions=[bubble_region],
    )
    bubble_region.translations["vi"] = "Xin chào"
    vi_path = output_root / "chapter" / "vi" / "001.png"
    vi_path.parent.mkdir(parents=True)
    cv2.imwrite(str(vi_path), np.zeros((100, 100, 3), dtype=np.uint8))

    monkeypatch.setattr("backend.jobs.scan_images", lambda folder: [src])
    monkeypatch.setattr("pipeline.phase_a.run_phase_a_for_image", lambda img, out_dir, page_index: [metadata_with_bubble])
    monkeypatch.setattr(
        "pipeline.phase_b.run_phase_b_for_page",
        lambda metadata, chapter_dir, target_lang, style, provider: PhaseBResult(
            output_path=vi_path,
            bubbles=[BubbleTranslation(id=1, text_jp="こんにちは", text_vi="Xin chào")],
            diagnostics=build_page_diagnostics(
                metadata,
                target_lang,
                rendered_count=1,
            ),
        ),
    )

    fake = type("J", (), {"job_id": "x", "cancelled": False, "done": False, "error": None})()
    fake.events = EventList()

    from backend.jobs import run_translation_job
    run_translation_job(fake, str(src.parent), "scanlation", "anthropic")

    captured = fake.events.items
    assert captured
    assert all(event.target_language == "vi" for event in captured)
    assert all(event.job_kind == "translate" for event in captured)
    translate_done = next(e for e in captured if e.type == "translate_done")
    page_done = next(e for e in captured if e.type == "page_done")
    completed = next(e for e in captured if e.type == "completed")
    assert translate_done.diagnostics is not None
    assert "1/1 đủ điều kiện · 0 review · 0 giữ gốc" in translate_done.message
    assert page_done.image_path is not None
    assert page_done.source_image_path is not None
    assert bubble_tuples(page_done.bubbles) == [(1, "こんにちは", "Xin chào")]
    assert page_done.diagnostics is not None
    assert page_done.diagnostics.quality == "ok"
    assert page_done.diagnostics.counts.translated == 1
    assert page_done.model_dump()["diagnostics"]["counts"]["rendered"] == 1
    assert completed.message == "Hoàn tất: 1/1 trang"
    assert completed.diagnostics is not None
    assert completed.diagnostics.quality == "ok"
    assert completed.diagnostics.target_language == "vi"
    assert completed.diagnostics.counts.total == 1
    assert completed.model_dump()["diagnostics"]["scope"] == "chapter"
    assert completed.model_dump()["diagnostics"]["page_count"] == 1

    orig_copy = output_root / "chapter" / ".original" / "001.png"
    assert orig_copy.exists()


def test_run_translation_job_uses_phase_a_metadata(tmp_path, monkeypatch):
    output_root = tmp_path / "output"
    monkeypatch.setattr("backend.jobs.get_output_dir", lambda: output_root)

    import cv2
    import numpy as np
    from backend.schemas import BubbleTranslation
    from pipeline.models import PageMetadata, Region
    from pipeline.phase_b import PhaseBResult

    src = tmp_path / "chapter" / "001.png"
    src.parent.mkdir(parents=True)
    cv2.imwrite(str(src), np.full((100, 100, 3), 255, dtype=np.uint8))
    _prove_legacy_output(src, output_root)

    region = Region(
        id="p001_t001",
        numeric_id=1,
        type="ambient",
        bbox=(0, 0, 100, 100),
        polygon=((0, 0), (100, 0), (100, 100), (0, 100)),
        text_boxes=((10, 10, 90, 90),),
        source_text="こんにちは",
        confidence=1.0,
        reading_order=1,
    )
    clean_path = output_root / "chapter" / "clean_pages" / "001.png"
    clean_path.parent.mkdir(parents=True)
    cv2.imwrite(str(clean_path), np.zeros((100, 100, 3), dtype=np.uint8))
    metadata = PageMetadata(
        page_id="001",
        image_path=str(src),
        clean_image_path=str(clean_path),
        regions=[region],
    )
    vi_path = output_root / "chapter" / "vi" / "001.png"
    vi_path.parent.mkdir(parents=True)
    cv2.imwrite(str(vi_path), np.zeros((100, 100, 3), dtype=np.uint8))

    monkeypatch.setattr("backend.jobs.scan_images", lambda folder: [src])
    monkeypatch.setattr("pipeline.phase_a.run_phase_a_for_image", lambda img, out_dir, page_index: [metadata])
    monkeypatch.setattr(
        "pipeline.phase_b.run_phase_b_for_page",
        lambda metadata, chapter_dir, target_lang, style, provider: PhaseBResult(
            output_path=vi_path,
            bubbles=[BubbleTranslation(id=1, text_jp="こんにちは", text_vi="Xin chào")],
        ),
    )

    fake = type("J", (), {"job_id": "x", "cancelled": False, "done": False, "error": None})()
    fake.events = EventList()

    from backend.jobs import run_translation_job
    run_translation_job(fake, str(src.parent), "scanlation", "anthropic")

    page_done = next(e for e in fake.events.items if e.type == "page_done")
    assert bubble_tuples(page_done.bubbles) == [(1, "こんにちは", "Xin chào")]
    assert (output_root / "chapter" / "001.png").exists()


def test_run_translation_job_uses_phase_b_and_writes_root_compat_copy(tmp_path, monkeypatch):
    output_root = tmp_path / "output"
    monkeypatch.setattr("backend.jobs.get_output_dir", lambda: output_root)

    import cv2
    import numpy as np
    from pipeline.models import PageMetadata, Region
    from pipeline.phase_b import PhaseBResult
    from backend.schemas import BubbleTranslation

    src = tmp_path / "chapter" / "001.png"
    src.parent.mkdir(parents=True)
    assert cv2.imwrite(str(src), np.full((100, 100, 3), 255, dtype=np.uint8))
    _prove_legacy_output(src, output_root)

    clean_path = output_root / "chapter" / "clean_pages" / "001.png"
    clean_path.parent.mkdir(parents=True)
    assert cv2.imwrite(str(clean_path), np.full((100, 100, 3), 255, dtype=np.uint8))

    metadata = PageMetadata(
        page_id="001",
        image_path=str(src),
        clean_image_path=str(clean_path),
        regions=[
            Region(
                id="p001_b001",
                numeric_id=1,
                type="dialogue",
                bbox=(0, 0, 80, 80),
                text_boxes=((0, 0, 80, 80),),
                source_text="待って",
                confidence=1.0,
                reading_order=1,
            )
        ],
    )

    vi_path = output_root / "chapter" / "vi" / "001.png"
    vi_path.parent.mkdir(parents=True)
    assert cv2.imwrite(str(vi_path), np.zeros((100, 100, 3), dtype=np.uint8))

    monkeypatch.setattr("backend.jobs.scan_images", lambda folder: [src])
    monkeypatch.setattr("pipeline.phase_a.run_phase_a_for_image", lambda img, out_dir, page_index: [metadata])
    monkeypatch.setattr(
        "pipeline.phase_b.run_phase_b_for_page",
        lambda metadata, chapter_dir, target_lang, style, provider: PhaseBResult(
            output_path=vi_path,
            bubbles=[BubbleTranslation(id=1, text_jp="待って", text_vi="Khoan đã")],
        ),
    )

    fake = type("J", (), {"job_id": "x", "cancelled": False, "done": False, "error": None})()
    fake.events = EventList()

    from backend.jobs import run_translation_job

    run_translation_job(fake, str(src.parent), "scanlation", "anthropic")

    page_done = next(e for e in fake.events.items if e.type == "page_done")
    assert page_done.image_path == str(output_root / "chapter" / "001.png")
    assert len(page_done.bubbles) == 1
    assert page_done.bubbles[0].id == 1
    assert page_done.bubbles[0].text_jp == "待って"
    assert page_done.bubbles[0].text_vi == "Khoan đã"
    assert (output_root / "chapter" / "001.png").exists()


def test_run_translation_job_jpg_input_writes_png_root_compat_copy(tmp_path, monkeypatch):
    output_root = tmp_path / "output"
    monkeypatch.setattr("backend.jobs.get_output_dir", lambda: output_root)

    import cv2
    import numpy as np
    from pipeline.models import PageMetadata
    from pipeline.phase_b import PhaseBResult

    src = tmp_path / "chapter" / "001.jpg"
    src.parent.mkdir(parents=True)
    assert cv2.imwrite(str(src), np.full((100, 100, 3), 255, dtype=np.uint8))
    _prove_legacy_output(src, output_root)

    clean_path = output_root / "chapter" / "clean_pages" / "001.png"
    clean_path.parent.mkdir(parents=True)
    assert cv2.imwrite(str(clean_path), np.full((100, 100, 3), 255, dtype=np.uint8))

    metadata = PageMetadata(page_id="001", image_path=str(src), clean_image_path=str(clean_path), regions=[])
    vi_path = output_root / "chapter" / "vi" / "001.png"
    vi_path.parent.mkdir(parents=True)
    assert cv2.imwrite(str(vi_path), np.zeros((100, 100, 3), dtype=np.uint8))

    monkeypatch.setattr("backend.jobs.scan_images", lambda folder: [src])
    monkeypatch.setattr("pipeline.phase_a.run_phase_a_for_image", lambda img, out_dir, page_index: [metadata])
    monkeypatch.setattr(
        "pipeline.phase_b.run_phase_b_for_page",
        lambda metadata, chapter_dir, target_lang, style, provider: PhaseBResult(output_path=vi_path, bubbles=[]),
    )

    fake = type("J", (), {"job_id": "x", "cancelled": False, "done": False, "error": None})()
    fake.events = EventList()

    from backend.jobs import run_translation_job

    run_translation_job(fake, str(src.parent), "scanlation", "anthropic")

    page_done = next(e for e in fake.events.items if e.type == "page_done")
    assert page_done.page_name == "001.png"
    assert page_done.image_path == str(output_root / "chapter" / "001.png")
    assert (output_root / "chapter" / "001.png").exists()
    assert not (output_root / "chapter" / "001.jpg").exists()


def test_run_translation_job_translate_done_counts_only_non_empty_translations(tmp_path, monkeypatch):
    output_root = tmp_path / "output"
    monkeypatch.setattr("backend.jobs.get_output_dir", lambda: output_root)

    import cv2
    import numpy as np
    from backend.schemas import BubbleTranslation
    from pipeline.models import PageMetadata, Region
    from pipeline.phase_b import PhaseBResult

    src = tmp_path / "chapter" / "001.png"
    src.parent.mkdir(parents=True)
    assert cv2.imwrite(str(src), np.full((100, 100, 3), 255, dtype=np.uint8))

    clean_path = output_root / "chapter" / "clean_pages" / "001.png"
    clean_path.parent.mkdir(parents=True)
    assert cv2.imwrite(str(clean_path), np.full((100, 100, 3), 255, dtype=np.uint8))

    metadata = PageMetadata(
        page_id="001",
        image_path=str(src),
        clean_image_path=str(clean_path),
        regions=[
            Region(
                id="p001_b001",
                numeric_id=1,
                type="dialogue",
                bbox=(0, 0, 80, 80),
                text_boxes=((0, 0, 80, 80),),
                source_text="待って",
                confidence=1.0,
                reading_order=1,
            ),
            Region(
                id="p001_b002",
                numeric_id=2,
                type="dialogue",
                bbox=(0, 0, 80, 80),
                text_boxes=((0, 0, 80, 80),),
                source_text="行くぞ",
                confidence=1.0,
                reading_order=2,
            ),
        ],
    )
    vi_path = output_root / "chapter" / "vi" / "001.png"
    vi_path.parent.mkdir(parents=True)
    assert cv2.imwrite(str(vi_path), np.zeros((100, 100, 3), dtype=np.uint8))

    monkeypatch.setattr("backend.jobs.scan_images", lambda folder: [src])
    monkeypatch.setattr("pipeline.phase_a.run_phase_a_for_image", lambda img, out_dir, page_index: [metadata])
    monkeypatch.setattr(
        "pipeline.phase_b.run_phase_b_for_page",
        lambda metadata, chapter_dir, target_lang, style, provider: PhaseBResult(
            output_path=vi_path,
            bubbles=[
                BubbleTranslation(id=1, text_jp="待って", text_vi="Khoan đã"),
                BubbleTranslation(id=2, text_jp="行くぞ", text_vi="   "),
            ],
        ),
    )

    fake = type("J", (), {"job_id": "x", "cancelled": False, "done": False, "error": None})()
    fake.events = EventList()

    from backend.jobs import run_translation_job

    run_translation_job(fake, str(src.parent), "scanlation", "anthropic")

    translate_done = next(e for e in fake.events.items if e.type == "translate_done")
    assert "(1/2 đủ điều kiện · 0 review · 1 giữ gốc)" in translate_done.message


def test_run_translation_job_page_done_includes_page_name(tmp_path, monkeypatch):
    output_root = tmp_path / "output"
    monkeypatch.setattr("backend.jobs.get_output_dir", lambda: output_root)

    import cv2
    import numpy as np
    from pipeline.models import PageMetadata
    from pipeline.phase_b import PhaseBResult

    src = tmp_path / "chapter" / "page_42.png"
    src.parent.mkdir(parents=True)
    cv2.imwrite(str(src), np.full((100, 100, 3), 255, dtype=np.uint8))

    clean_path = output_root / "chapter" / "clean_pages" / "page_42.png"
    clean_path.parent.mkdir(parents=True)
    cv2.imwrite(str(clean_path), np.zeros((100, 100, 3), dtype=np.uint8))
    empty_metadata = PageMetadata(
        page_id="page_42",
        image_path=str(src),
        clean_image_path=str(clean_path),
        regions=[],
    )
    vi_path = output_root / "chapter" / "vi" / "page_42.png"
    vi_path.parent.mkdir(parents=True)
    cv2.imwrite(str(vi_path), np.zeros((100, 100, 3), dtype=np.uint8))

    monkeypatch.setattr("backend.jobs.scan_images", lambda folder: [src])
    monkeypatch.setattr("pipeline.phase_a.run_phase_a_for_image", lambda img, out_dir, page_index: [empty_metadata])
    monkeypatch.setattr(
        "pipeline.phase_b.run_phase_b_for_page",
        lambda metadata, chapter_dir, target_lang, style, provider: PhaseBResult(output_path=vi_path, bubbles=[]),
    )

    fake = type("J", (), {"job_id": "x", "cancelled": False, "done": False, "error": None})()
    fake.events = EventList()

    from backend.jobs import run_translation_job
    run_translation_job(fake, str(src.parent), "scanlation", "anthropic")

    captured = fake.events.items
    page_done = next(e for e in captured if e.type == "page_done")
    assert page_done.page_name == "page_42.png"
    assert page_done.bubbles == []
    assert page_done.source_image_path is None


def test_run_translation_job_no_text_then_text_pages_have_unique_page_numbers(tmp_path, monkeypatch):
    output_root = tmp_path / "output"
    monkeypatch.setattr("backend.jobs.get_output_dir", lambda: output_root)

    import cv2
    import numpy as np
    from backend.schemas import BubbleTranslation
    from pipeline.models import PageMetadata, Region
    from pipeline.phase_b import PhaseBResult

    chapter = tmp_path / "chapter"
    chapter.mkdir(parents=True)
    src_empty = chapter / "001.png"
    src_text = chapter / "002.png"
    assert cv2.imwrite(str(src_empty), np.full((100, 100, 3), 255, dtype=np.uint8))
    assert cv2.imwrite(str(src_text), np.full((100, 100, 3), 255, dtype=np.uint8))

    clean_empty = output_root / "chapter" / "clean_pages" / "001.png"
    clean_text = output_root / "chapter" / "clean_pages" / "002.png"
    vi_empty = output_root / "chapter" / "vi" / "001.png"
    vi_text = output_root / "chapter" / "vi" / "002.png"
    for path in (clean_empty, clean_text, vi_empty, vi_text):
        path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), np.zeros((100, 100, 3), dtype=np.uint8))

    empty_metadata = PageMetadata("001", str(src_empty), str(clean_empty), [])
    text_metadata = PageMetadata(
        "002",
        str(src_text),
        str(clean_text),
        [
            Region(
                id="p002_b001",
                numeric_id=1,
                type="dialogue",
                bbox=(0, 0, 80, 80),
                source_text="待って",
                confidence=1.0,
                reading_order=1,
            )
        ],
    )

    monkeypatch.setattr("backend.jobs.scan_images", lambda folder: [src_empty, src_text])
    monkeypatch.setattr(
        "pipeline.phase_a.run_phase_a_for_image",
        lambda img, out_dir, page_index: [empty_metadata if img == src_empty else text_metadata],
    )

    def fake_phase_b(metadata, chapter_dir, target_lang, style, provider):
        if metadata.regions:
            bubbles = [BubbleTranslation(id=1, text_jp="待って", text_vi="Khoan đã")]
        else:
            bubbles = []
        return PhaseBResult(output_path=output_root / "chapter" / "vi" / f"{metadata.page_id}.png", bubbles=bubbles)

    monkeypatch.setattr("pipeline.phase_b.run_phase_b_for_page", fake_phase_b)

    fake = type("J", (), {"job_id": "x", "cancelled": False, "done": False, "error": None})()
    fake.events = EventList()

    from backend.jobs import run_translation_job

    run_translation_job(fake, str(chapter), "scanlation", "anthropic")

    page_done = [event for event in fake.events.items if event.type == "page_done"]
    assert [event.page for event in page_done] == [1, 2]


def test_run_translation_job_cancelled_event_uses_one_based_page(tmp_path, monkeypatch):
    output_root = tmp_path / "output"
    monkeypatch.setattr("backend.jobs.get_output_dir", lambda: output_root)

    import cv2
    import numpy as np

    src = tmp_path / "chapter" / "001.png"
    src.parent.mkdir(parents=True)
    cv2.imwrite(str(src), np.full((100, 100, 3), 255, dtype=np.uint8))

    monkeypatch.setattr("backend.jobs.scan_images", lambda folder: [src])

    fake = type("J", (), {"job_id": "x", "cancelled": True, "done": False, "error": None})()
    fake.events = EventList()

    from backend.jobs import run_translation_job

    run_translation_job(
        fake,
        str(src.parent),
        "scanlation",
        "anthropic",
        target_lang="fr",
    )

    cancelled = next(event for event in fake.events.items if event.type == "cancelled")
    assert cancelled.page == 1
    assert all(event.target_language == "fr" for event in fake.events.items)


def test_run_translation_job_failed_event_includes_target_language(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "backend.jobs.scan_images",
        lambda _folder: (_ for _ in ()).throw(ValueError("scan failed")),
    )
    fake = type(
        "J",
        (),
        {"job_id": "x", "cancelled": False, "done": False, "error": None},
    )()
    fake.events = EventList()

    from backend.jobs import run_translation_job

    run_translation_job(
        fake,
        str(tmp_path / "chapter"),
        "scanlation",
        "anthropic",
        target_lang="de",
    )

    failed = next(event for event in fake.events.items if event.type == "failed")
    assert failed.target_language == "de"


def test_run_translation_job_uses_one_based_phase_a_page_index(tmp_path, monkeypatch):
    output_root = tmp_path / "output"
    monkeypatch.setattr("backend.jobs.get_output_dir", lambda: output_root)

    import cv2
    import numpy as np
    from pipeline.models import PageMetadata
    from pipeline.phase_b import PhaseBResult

    src = tmp_path / "chapter" / "001.png"
    src.parent.mkdir(parents=True)
    cv2.imwrite(str(src), np.full((100, 100, 3), 255, dtype=np.uint8))

    seen = {}
    clean_path = output_root / "chapter" / "clean_pages" / "001.png"
    clean_path.parent.mkdir(parents=True)
    cv2.imwrite(str(clean_path), np.zeros((100, 100, 3), dtype=np.uint8))
    metadata = PageMetadata("001", str(src), str(clean_path), [])
    vi_path = output_root / "chapter" / "vi" / "001.png"
    vi_path.parent.mkdir(parents=True)
    cv2.imwrite(str(vi_path), np.zeros((100, 100, 3), dtype=np.uint8))

    def fake_phase_a(img, out_dir, page_index):
        seen["page_index"] = page_index
        return [metadata]

    monkeypatch.setattr("backend.jobs.scan_images", lambda folder: [src])
    monkeypatch.setattr("pipeline.phase_a.run_phase_a_for_image", fake_phase_a)
    monkeypatch.setattr(
        "pipeline.phase_b.run_phase_b_for_page",
        lambda metadata, chapter_dir, target_lang, style, provider: PhaseBResult(output_path=vi_path, bubbles=[]),
    )

    fake = type("J", (), {"job_id": "x", "cancelled": False, "done": False, "error": None})()
    fake.events = EventList()

    from backend.jobs import run_translation_job
    run_translation_job(fake, str(src.parent), "scanlation", "anthropic")

    assert seen["page_index"] == 1


def test_run_translation_job_spread_halves_have_unique_page_and_split_source(tmp_path, monkeypatch):
    output_root = tmp_path / "output"
    monkeypatch.setattr("backend.jobs.get_output_dir", lambda: output_root)

    import cv2
    import numpy as np
    from pipeline.models import PageMetadata
    from pipeline.phase_b import PhaseBResult

    src = tmp_path / "chapter" / "spread.png"
    src.parent.mkdir(parents=True)
    cv2.imwrite(str(src), np.full((100, 200, 3), 255, dtype=np.uint8))

    split_a = output_root / "chapter" / "work" / "001a.png"
    split_b = output_root / "chapter" / "work" / "001b.png"
    clean_a = output_root / "chapter" / "clean_pages" / "001a.png"
    clean_b = output_root / "chapter" / "clean_pages" / "001b.png"
    vi_a = output_root / "chapter" / "vi" / "001a.png"
    vi_b = output_root / "chapter" / "vi" / "001b.png"
    for path in (split_a, split_b, clean_a, clean_b, vi_a, vi_b):
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), np.zeros((100, 100, 3), dtype=np.uint8))

    metadata_pages = [
        PageMetadata("001a", str(split_a), str(clean_a), []),
        PageMetadata("001b", str(split_b), str(clean_b), []),
    ]

    monkeypatch.setattr("backend.jobs.scan_images", lambda folder: [src])
    monkeypatch.setattr("pipeline.phase_a.run_phase_a_for_image", lambda img, out_dir, page_index: metadata_pages)

    def fake_phase_b(metadata, chapter_dir, target_lang, style, provider):
        return PhaseBResult(output_path=output_root / "chapter" / "vi" / f"{metadata.page_id}.png", bubbles=[])

    monkeypatch.setattr("pipeline.phase_b.run_phase_b_for_page", fake_phase_b)

    fake = type("J", (), {"job_id": "x", "cancelled": False, "done": False, "error": None})()
    fake.events = EventList()

    from backend.jobs import run_translation_job
    run_translation_job(fake, str(src.parent), "scanlation", "anthropic")

    page_done = [event for event in fake.events.items if event.type == "page_done"]
    assert [event.page for event in page_done] == [1, 2]
    assert [event.total for event in page_done] == [2, 2]
    assert [event.progress for event in page_done] == [1.0, 1.0]
    assert [event.page_name for event in page_done] == [
        "spreada.png",
        "spreadb.png",
    ]
    assert [event.source_image_path for event in page_done] == [str(split_a), str(split_b)]
    completed = next(event for event in fake.events.items if event.type == "completed")
    assert completed.total == 2
    assert completed.message == "Hoàn tất: 2/2 trang"
    assert completed.diagnostics is None


def test_run_translation_job_propagates_english_ltr_and_rebases_context(
    tmp_path, monkeypatch
):
    import cv2
    import numpy as np

    from pipeline.chapter_context import ChapterContext
    from pipeline.models import PageMetadata
    from pipeline.phase_b import PhaseBResult

    output_root = tmp_path / "output"
    chapter = tmp_path / "chapter"
    chapter.mkdir()
    source = chapter / "001.png"
    assert cv2.imwrite(
        str(source), np.full((60, 40, 3), 255, dtype=np.uint8)
    )
    _prove_legacy_output(source, output_root)

    output_chapter = output_root / "chapter"
    output_chapter.mkdir(parents=True, exist_ok=True)
    ChapterContext(
        source_language="ja",
        glossary={"automatic": "old", "locked": "kept"},
        locked_glossary={"locked"},
        glossary_version=3,
    ).write_json(output_chapter / "chapter_context.json")

    translated = output_chapter / "vi" / "001.png"
    translated.parent.mkdir(parents=True)
    assert cv2.imwrite(
        str(translated), np.full((60, 40, 3), 255, dtype=np.uint8)
    )
    metadata = PageMetadata(
        page_id="001",
        image_path=str(source),
        clean_image_path=str(source),
        regions=[],
    )
    observed = {}

    def fake_phase_a(
        image_path,
        chapter_dir,
        page_index,
        source_lang="ja",
        reading_direction="rtl",
        ignore_review_warnings=False,
    ):
        observed["phase_a"] = (
            source_lang,
            reading_direction,
            ignore_review_warnings,
        )
        return [metadata]

    def fake_phase_b(
        page_metadata,
        chapter_dir,
        target_lang,
        style,
        provider,
        *,
        chapter_context=None,
        previous_page=None,
        next_page=None,
        ignore_review_warnings=False,
    ):
        observed["context"] = chapter_context
        observed["phase_b_ignore_review_warnings"] = ignore_review_warnings
        return PhaseBResult(output_path=translated, bubbles=[])

    monkeypatch.setattr("backend.jobs.get_output_dir", lambda: output_root)
    monkeypatch.setattr("backend.jobs.scan_images", lambda _folder: [source])
    monkeypatch.setattr("pipeline.phase_a.run_phase_a_for_image", fake_phase_a)
    monkeypatch.setattr("pipeline.phase_b.run_phase_b_for_page", fake_phase_b)

    fake = type(
        "J",
        (),
        {"job_id": "english", "cancelled": False, "done": False, "error": None},
    )()
    fake.events = EventList()

    from backend.jobs import run_translation_job

    run_translation_job(
        fake,
        str(chapter),
        "scanlation",
        "anthropic",
        source_lang="en",
        reading_direction="ltr",
        ignore_review_warnings=True,
    )

    assert fake.error is None
    assert observed["phase_a"] == ("en", "ltr", True)
    assert observed["phase_b_ignore_review_warnings"] is True
    assert observed["context"].source_language == "en"
    assert observed["context"].glossary == {}
    persisted = ChapterContext.read_json(
        output_chapter / "contexts" / "en--vi.json"
    )
    assert persisted.source_language == "en"
    assert persisted.target_language == "vi"
    assert persisted.glossary == {}
