import zipfile
from pathlib import Path

import pytest

from backend.jobs import scan_images, export_archive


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


def test_export_archive_rejects_original_only_output(tmp_path, monkeypatch):
    output_root = tmp_path / "output"
    chapter = output_root / "chapter"
    original_dir = chapter / ".original"
    original_dir.mkdir(parents=True)
    (original_dir / "001.png").write_bytes(b"original")

    monkeypatch.setattr("backend.jobs.get_output_dir", lambda: output_root)

    with pytest.raises(ValueError, match="Chưa có kết quả dịch"):
        export_archive(str(tmp_path / "chapter"), "CBZ")


def test_run_translation_job_emits_bubbles_and_source_path(tmp_path, monkeypatch):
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
        ),
    )

    fake = type("J", (), {"job_id": "x", "cancelled": False, "done": False, "error": None})()
    fake.events = EventList()

    from backend.jobs import run_translation_job
    run_translation_job(fake, str(src.parent), "scanlation", "anthropic")

    captured = fake.events.items
    page_done = next(e for e in captured if e.type == "page_done")
    assert page_done.image_path is not None
    assert page_done.source_image_path is not None
    assert bubble_tuples(page_done.bubbles) == [(1, "こんにちは", "Xin chào")]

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
                source_text="待って",
                confidence=1.0,
                reading_order=1,
            ),
            Region(
                id="p001_b002",
                numeric_id=2,
                type="dialogue",
                bbox=(0, 0, 80, 80),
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
    assert "(1/2 bubbles)" in translate_done.message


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

    run_translation_job(fake, str(src.parent), "scanlation", "anthropic")

    cancelled = next(event for event in fake.events.items if event.type == "cancelled")
    assert cancelled.page == 1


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
    assert [event.page_name for event in page_done] == ["001a.png", "001b.png"]
    assert [event.source_image_path for event in page_done] == [str(split_a), str(split_b)]
    completed = next(event for event in fake.events.items if event.type == "completed")
    assert completed.total == 2
    assert completed.message == "Hoàn tất: 2/2 trang"
