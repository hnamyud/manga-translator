from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.main import app
from pipeline.mask_codec import encode_mask
from pipeline.models import PageMetadata, Region


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_page(root: Path, *, schema_version: int = 2) -> tuple[Path, PageMetadata]:
    chapter = root / "output" / "manga"
    work = chapter / "work"
    clean = chapter / "clean_pages"
    metadata_dir = chapter / "metadata"
    work.mkdir(parents=True)
    clean.mkdir()
    metadata_dir.mkdir()
    source_path = work / "001.png"
    clean_path = clean / "001.png"
    image = np.full((64, 80, 3), 255, np.uint8)
    assert cv2.imwrite(str(source_path), image)
    assert cv2.imwrite(str(clean_path), image)
    mask = np.zeros((64, 80), np.uint8)
    mask[8:56, 10:70] = 255
    region = Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(10, 8, 70, 56),
        geometry_mask=encode_mask(mask) if schema_version == 2 else None,
        render_mask=encode_mask(mask) if schema_version == 2 else None,
        text_boxes=((25, 20, 45, 40),),
        source_text="待って",
        geometry_verified=schema_version == 2,
    )
    metadata = PageMetadata(
        page_id="001",
        image_path=str(source_path),
        clean_image_path=str(clean_path),
        regions=[region],
        schema_version=schema_version,
        image_width=80 if schema_version == 2 else None,
        image_height=64 if schema_version == 2 else None,
        source_sha256=_sha(source_path) if schema_version == 2 else None,
    )
    metadata.write_json(metadata_dir / "001.json")
    return chapter, metadata


def test_metadata_put_preserves_omitted_server_masks(monkeypatch, tmp_path):
    _chapter, metadata = _write_page(tmp_path)
    monkeypatch.setattr("backend.main.get_output_dir", lambda: tmp_path / "output")
    payload = metadata.to_dict()
    payload["regions"][0].pop("geometry_mask")
    payload["regions"][0].pop("render_mask")
    payload["regions"][0]["source_text"] = "変更"

    response = TestClient(app).put(
        "/api/pages/metadata",
        json={"folder_path": str(tmp_path / "manga"), "page_id": "001", "metadata": payload},
    )

    assert response.status_code == 200
    assert response.json()["regions"][0]["geometry_mask"] == metadata.regions[0].geometry_mask.to_dict()
    assert response.json()["regions"][0]["render_mask"] == metadata.regions[0].render_mask.to_dict()


def test_metadata_put_rejects_mask_mutation(monkeypatch, tmp_path):
    _chapter, metadata = _write_page(tmp_path)
    monkeypatch.setattr("backend.main.get_output_dir", lambda: tmp_path / "output")
    payload = metadata.to_dict()
    payload["regions"][0]["render_mask"]["counts"][-1] -= 1

    response = TestClient(app).put(
        "/api/pages/metadata",
        json={"folder_path": str(tmp_path / "manga"), "page_id": "001", "metadata": payload},
    )

    assert response.status_code == 400
    assert "server-owned" in response.text


def test_new_region_without_masks_is_review_only(monkeypatch, tmp_path):
    _chapter, metadata = _write_page(tmp_path)
    monkeypatch.setattr("backend.main.get_output_dir", lambda: tmp_path / "output")
    payload = metadata.to_dict()
    payload["regions"].append(
        {
            "id": "manual",
            "numeric_id": 2,
            "type": "dialogue",
            "bbox": [1, 1, 10, 10],
            "text_boxes": [[2, 2, 8, 8]],
            "source_text": "手動",
        }
    )

    response = TestClient(app).put(
        "/api/pages/metadata",
        json={"folder_path": str(tmp_path / "manga"), "page_id": "001", "metadata": payload},
    )

    assert response.status_code == 200
    manual = response.json()["regions"][1]
    assert manual["processing_state"] == "review"
    assert "mask_incomplete" in manual["review_reasons"]


def test_regenerate_v1_requires_redetect_before_any_write(monkeypatch, tmp_path):
    _chapter, _metadata = _write_page(tmp_path, schema_version=1)
    monkeypatch.setattr("backend.main.get_output_dir", lambda: tmp_path / "output")
    called = {"inpaint": False}
    monkeypatch.setattr(
        "backend.main.remove_text_regions",
        lambda *_args, **_kwargs: called.__setitem__("inpaint", True),
    )

    response = TestClient(app).post(
        "/api/pages/regenerate",
        json={"folder_path": str(tmp_path / "manga"), "page_id": "001"},
    )

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "redetect_required"
    assert called["inpaint"] is False


def test_regenerate_digest_mismatch_requires_redetect(monkeypatch, tmp_path):
    chapter, _metadata = _write_page(tmp_path)
    monkeypatch.setattr("backend.main.get_output_dir", lambda: tmp_path / "output")
    source_path = chapter / "work" / "001.png"
    changed = np.zeros((64, 80, 3), np.uint8)
    assert cv2.imwrite(str(source_path), changed)

    response = TestClient(app).post(
        "/api/pages/regenerate",
        json={"folder_path": str(tmp_path / "manga"), "page_id": "001"},
    )

    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "source_changed"
