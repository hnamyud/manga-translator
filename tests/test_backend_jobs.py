import zipfile
from pathlib import Path

import pytest

from backend.jobs import scan_images, export_archive
from pipeline.ocr import BubbleBox


class EventList:
    def __init__(self) -> None:
        self.items: list = []

    def put(self, event) -> None:
        self.items.append(event)

    def empty(self) -> bool:
        return not self.items

    def get(self):
        return self.items.pop(0) if self.items else None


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


def test_run_translation_job_emits_bubbles_and_source_path(tmp_path, monkeypatch):
    output_root = tmp_path / "output"
    monkeypatch.setattr("backend.jobs.get_output_dir", lambda: output_root)

    import cv2
    import numpy as np
    src = tmp_path / "chapter" / "001.png"
    src.parent.mkdir(parents=True)
    cv2.imwrite(str(src), np.full((100, 100, 3), 255, dtype=np.uint8))

    bubbles = [BubbleBox(id=1, x=0, y=0, w=100, h=100, text_jp="こんにちは")]
    translations = {1: "Xin chào"}

    monkeypatch.setattr("backend.jobs.scan_images", lambda folder: [src])
    monkeypatch.setattr("pipeline.ocr.extract_text", lambda p: bubbles)
    monkeypatch.setattr("pipeline.inpaint.remove_text", lambda p, boxes: np.zeros((100, 100, 3), dtype=np.uint8))
    monkeypatch.setattr("pipeline.translate.translate_page", lambda *a, **kw: translations)
    monkeypatch.setattr("pipeline.render.render_text", lambda img, t, b: np.zeros((100, 100, 3), dtype=np.uint8))

    fake = type("J", (), {"job_id": "x", "cancelled": False, "done": False, "error": None})()
    fake.events = EventList()

    from backend.jobs import run_translation_job
    run_translation_job(fake, str(src.parent), "scanlation", "anthropic")

    captured = fake.events.items
    page_done = next(e for e in captured if e.type == "page_done")
    assert page_done.image_path is not None
    assert page_done.source_image_path is not None
    assert page_done.bubbles == [{"id": 1, "text_jp": "こんにちは", "text_vi": "Xin chào"}]

    orig_copy = output_root / "chapter" / ".original" / "001.png"
    assert orig_copy.exists()


def test_run_translation_job_page_done_includes_page_name(tmp_path, monkeypatch):
    output_root = tmp_path / "output"
    monkeypatch.setattr("backend.jobs.get_output_dir", lambda: output_root)

    import cv2
    import numpy as np
    src = tmp_path / "chapter" / "page_42.png"
    src.parent.mkdir(parents=True)
    cv2.imwrite(str(src), np.full((100, 100, 3), 255, dtype=np.uint8))

    monkeypatch.setattr("backend.jobs.scan_images", lambda folder: [src])
    monkeypatch.setattr("pipeline.ocr.extract_text", lambda p: [])
    monkeypatch.setattr("pipeline.translate.translate_page", lambda *a, **kw: {})

    fake = type("J", (), {"job_id": "x", "cancelled": False, "done": False, "error": None})()
    fake.events = EventList()

    from backend.jobs import run_translation_job
    run_translation_job(fake, str(src.parent), "scanlation", "anthropic")

    captured = fake.events.items
    page_done = next(e for e in captured if e.type == "page_done")
    assert page_done.page_name == "page_42.png"
    assert page_done.bubbles == []
    assert page_done.source_image_path is None
