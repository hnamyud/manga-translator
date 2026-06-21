from pathlib import Path

import pytest

from backend.jobs import scan_images, export_archive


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
