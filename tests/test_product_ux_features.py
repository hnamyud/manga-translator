from __future__ import annotations

import base64
import io
import zipfile
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.jobs import export_archive_with_summary
from backend.main import app
from pipeline.models import PageMetadata, Region
from pipeline.translate import retranslate_single_region
from pipeline.usage import estimate_cost_usd, read_chapter_usage, record_usage, usage_scope


def _make_sample_chapter(tmp_path: Path):
    src_dir = tmp_path / "chapter_src"
    src_dir.mkdir()
    img = np.full((120, 100, 3), 255, dtype=np.uint8)
    cv2.putText(img, "JP", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    src_file = src_dir / "001.png"
    cv2.imwrite(str(src_file), img)

    out_root = tmp_path / "output"
    out_root.mkdir()
    chap_dir = out_root / "chapter_src"
    for sub in ("work", "clean_pages", "metadata", "debug", "vi"):
        (chap_dir / sub).mkdir(parents=True)

    work_file = chap_dir / "work" / "001.png"
    clean_file = chap_dir / "clean_pages" / "001.png"
    cv2.imwrite(str(work_file), img)
    cv2.imwrite(str(clean_file), img)
    cv2.imwrite(str(chap_dir / "001.png"), img)
    cv2.imwrite(str(chap_dir / "vi" / "001.png"), img)

    r1 = Region(
        id="p001_r1",
        numeric_id=1,
        type="dialogue",
        bbox=[10, 10, 90, 70],
        text_boxes=[[15, 20, 85, 60]],
        source_text="こんにちは",
        confidence=0.95,
        processing_state="review",
        review_reasons=["low_confidence"],
        translations={"vi": "Xin chào"},
    )
    r2 = Region(
        id="p001_r2",
        numeric_id=2,
        type="dialogue",
        bbox=[10, 75, 90, 115],
        text_boxes=[[15, 80, 85, 110]],
        source_text="ありがとう",
        confidence=0.99,
        processing_state="ready",
        review_reasons=[],
        translations={"vi": "Cảm ơn"},
    )
    meta = PageMetadata(
        page_id="001",
        image_path=str(work_file),
        clean_image_path=str(clean_file),
        regions=[r1, r2],
        image_width=100,
        image_height=120,
    )
    meta.write_json(chap_dir / "metadata" / "001.json")
    return src_dir, out_root, chap_dir, img


def test_usage_tracker_records_and_aggregates(tmp_path: Path):
    chap = tmp_path / "chap"
    chap.mkdir()
    assert read_chapter_usage(chap)["total_calls"] == 0
    assert estimate_cost_usd("claude-sonnet-4-20250514", 1_000_000, 1_000_000) == 18.0
    assert estimate_cost_usd("unknown-local-model", 5000, 2000) == 0.0

    with usage_scope(chapter_dir=chap, stage="context"):
        record_usage("anthropic", "claude-sonnet-4", 1000, 500)
        with usage_scope(stage="retranslate"):
            record_usage("openai", "gpt-4o-mini", 400, 100)

    data = read_chapter_usage(chap)
    assert data["total_calls"] == 2
    assert data["total_input_tokens"] == 1400
    assert data["total_output_tokens"] == 600
    assert "context" in data["by_stage"]
    assert "retranslate" in data["by_stage"]
    assert data["estimated_cost_usd"] > 0


def test_export_pdf_webp_and_jpeg(tmp_path: Path):
    src_dir, out_root, chap_dir, _ = _make_sample_chapter(tmp_path)
    with patch("backend.jobs.get_output_dir", return_value=out_root), patch(
        "backend.jobs._chapter_dir_for", return_value=chap_dir
    ):
        pdf_res = export_archive_with_summary(str(src_dir), "PDF", "vi", image_quality=85)
        assert pdf_res.archive_path.suffix == ".pdf"
        assert pdf_res.archive_path.is_file()
        assert pdf_res.archive_path.read_bytes().startswith(b"%PDF")

        webp_res = export_archive_with_summary(
            str(src_dir), "CBZ", "vi", image_format="webp", image_quality=80
        )
        assert webp_res.archive_path.suffix == ".cbz"
        with zipfile.ZipFile(webp_res.archive_path) as zf:
            names = zf.namelist()
            assert any(name.endswith(".webp") for name in names)

        jpg_res = export_archive_with_summary(
            str(src_dir), "ZIP", "vi", image_format="jpeg", image_quality=88
        )
        assert jpg_res.archive_path.suffix == ".zip"
        with zipfile.ZipFile(jpg_res.archive_path) as zf:
            names = zf.namelist()
            assert any(name.endswith(".jpg") for name in names)


def test_review_queue_and_usage_endpoints(tmp_path: Path):
    src_dir, out_root, chap_dir, _ = _make_sample_chapter(tmp_path)
    with usage_scope(chapter_dir=chap_dir, stage="translate"):
        record_usage("google", "gemini-2.5-flash", 2000, 800)

    client = TestClient(app)
    with patch("backend.main._chapter_dir_for", return_value=chap_dir):
        rq = client.get(
            "/api/chapters/review-queue",
            params={"folder_path": str(src_dir), "target_lang": "vi"},
        )
        assert rq.status_code == 200
        body = rq.json()
        assert body["total_review_regions"] == 1
        assert body["pages_with_review"] == 1
        assert body["items"][0]["region_id"] == "p001_r1"

        usage = client.get("/api/chapters/usage", params={"folder_path": str(src_dir)})
        assert usage.status_code == 200
        assert usage.json()["total_input_tokens"] == 2000


def test_import_archive_zip_pdf_and_zip_slip_guard(tmp_path: Path):
    data_dir = tmp_path / "data"
    out_root = data_dir / "output"
    out_root.mkdir(parents=True)

    # Build a safe CBZ
    img_buf = io.BytesIO()
    Image.new("RGB", (60, 80), color=(240, 240, 240)).save(img_buf, format="PNG")
    cbz_buf = io.BytesIO()
    with zipfile.ZipFile(cbz_buf, "w") as zf:
        zf.writestr("page_1.png", img_buf.getvalue())
        zf.writestr("page_2.png", img_buf.getvalue())

    # Build a malicious zip with traversal
    bad_buf = io.BytesIO()
    with zipfile.ZipFile(bad_buf, "w") as zf:
        zf.writestr("../evil.png", img_buf.getvalue())

    # Build a 2-page PDF via Pillow
    pdf_buf = io.BytesIO()
    p1 = Image.new("RGB", (60, 80), color=(255, 255, 255))
    p2 = Image.new("RGB", (60, 80), color=(220, 220, 220))
    p1.save(pdf_buf, format="PDF", save_all=True, append_images=[p2])

    client = TestClient(app)
    with patch("pipeline.config.get_data_dir", return_value=data_dir), patch(
        "backend.main.get_output_dir", return_value=out_root
    ):
        ok_cbz = client.post(
            "/api/projects/import-archive",
            files={"file": ("demo_ch1.cbz", cbz_buf.getvalue(), "application/octet-stream")},
        )
        assert ok_cbz.status_code == 200, ok_cbz.text
        assert ok_cbz.json()["page_count"] == 2

        ok_pdf = client.post(
            "/api/projects/import-archive",
            files={"file": ("demo_ch2.pdf", pdf_buf.getvalue(), "application/pdf")},
        )
        assert ok_pdf.status_code == 200, ok_pdf.text
        assert ok_pdf.json()["page_count"] == 2

        bad_zip = client.post(
            "/api/projects/import-archive",
            files={"file": ("evil.zip", bad_buf.getvalue(), "application/zip")},
        )
        assert bad_zip.status_code == 422


def test_retranslate_single_region_helper_and_endpoint(tmp_path: Path):
    src_dir, _out_root, chap_dir, _ = _make_sample_chapter(tmp_path)
    meta = PageMetadata.read_json(chap_dir / "metadata" / "001.json")
    text = retranslate_single_region(
        meta,
        "p001_r1",
        target_lang="vi",
        instruction="ngắn gọn hơn",
        request_fn=lambda _prompt: '{"text": "Chào!"}',
    )
    assert text == "Chào!"

    client = TestClient(app)
    with patch("backend.main._chapter_dir_for", return_value=chap_dir), patch(
        "backend.main._require_page_mutable", return_value=None
    ), patch(
        "pipeline.translate.create_structured_text_requester",
        return_value=lambda _prompt: '{"text": "Chào mày!"}',
    ):
        resp = client.post(
            "/api/pages/retranslate-region",
            json={
                "folder_path": str(src_dir),
                "page_id": "001",
                "region_id": "p001_r1",
                "instruction": "đổi sang mày-tao",
                "source_lang": "ja",
                "target_lang": "vi",
                "style": "scanlation",
                "provider": "anthropic",
            },
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["translated_text"] == "Chào mày!"
        saved = PageMetadata.read_json(chap_dir / "metadata" / "001.json")
        r1 = next(r for r in saved.regions if r.id == "p001_r1")
        assert r1.translations["vi"] == "Chào mày!"


def test_ocr_region_and_inpaint_custom_mask_endpoints(tmp_path: Path):
    src_dir, _out_root, chap_dir, img = _make_sample_chapter(tmp_path)

    # Create a mask PNG with a white square stroke
    mask = np.zeros((120, 100), dtype=np.uint8)
    mask[30:55, 20:60] = 255
    ok, png_bytes = cv2.imencode(".png", mask)
    assert ok
    mask_b64 = "data:image/png;base64," + base64.b64encode(png_bytes.tobytes()).decode("ascii")

    # Modify clean page so restore has a visible diff
    dirty_clean = img.copy()
    dirty_clean[30:55, 20:60] = (0, 0, 255)
    cv2.imwrite(str(chap_dir / "clean_pages" / "001.png"), dirty_clean)

    client = TestClient(app)
    with patch("backend.main._chapter_dir_for", return_value=chap_dir), patch(
        "backend.main._require_page_mutable", return_value=None
    ):
        def fake_ocr(_image, regions, source_lang="ja"):
            for r in regions:
                r.source_text = "テスト"
                r.confidence = 0.88
            return regions

        with patch("pipeline.ocr.recognize_regions", side_effect=fake_ocr):
            ocr_resp = client.post(
                "/api/pages/ocr-region",
                json={
                    "folder_path": str(src_dir),
                    "page_id": "001",
                    "bbox": [10, 10, 90, 70],
                    "source_lang": "ja",
                },
            )
            assert ocr_resp.status_code == 200, ocr_resp.text
            assert ocr_resp.json()["source_text"] == "テスト"

        restore_resp = client.post(
            "/api/pages/inpaint-mask",
            json={
                "folder_path": str(src_dir),
                "page_id": "001",
                "target_lang": "vi",
                "mask_png_base64": mask_b64,
                "mode": "restore",
            },
        )
        assert restore_resp.status_code == 200, restore_resp.text
        restored = cv2.imread(str(chap_dir / "clean_pages" / "001.png"), cv2.IMREAD_COLOR)
        assert np.array_equal(restored[30:55, 20:60], img[30:55, 20:60])

        with patch("pipeline.inpaint.inpaint_custom_mask", return_value=img.copy()):
            inp_resp = client.post(
                "/api/pages/inpaint-mask",
                json={
                    "folder_path": str(src_dir),
                    "page_id": "001",
                    "target_lang": "vi",
                    "mask_png_base64": mask_b64,
                    "mode": "inpaint",
                },
            )
            assert inp_resp.status_code == 200, inp_resp.text
