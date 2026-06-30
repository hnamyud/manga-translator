from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture
def client():
    return TestClient(app)


def test_page_artifacts_returns_existing_phase_outputs(tmp_path: Path, monkeypatch, client: TestClient):
    chapter_dir = tmp_path / "output" / "manga"
    chapter_dir.mkdir(parents=True)

    meta_dir = chapter_dir / "metadata"
    meta_dir.mkdir()
    (meta_dir / "001.json").write_text("{}", encoding="utf-8")

    debug_dir = chapter_dir / "debug"
    debug_dir.mkdir()
    (debug_dir / "001_detect.png").write_bytes(b"png")
    (debug_dir / "001_mask.png").write_bytes(b"png")

    clean_dir = chapter_dir / "clean_pages"
    clean_dir.mkdir()
    (clean_dir / "001.png").write_bytes(b"png")

    vi_dir = chapter_dir / "vi"
    vi_dir.mkdir()
    (vi_dir / "001.png").write_bytes(b"png")

    original_dir = chapter_dir / ".original"
    original_dir.mkdir()
    original_path = original_dir / "custom-name.png"
    original_path.write_bytes(b"png")

    monkeypatch.setattr("backend.main.get_output_dir", lambda: tmp_path / "output")

    response = client.get(
        "/api/pages/artifacts",
        params={"folder_path": str(tmp_path / "manga"), "page_id": "001"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["page_id"] == "001"
    assert data["metadata_path"] == str(meta_dir / "001.json")
    assert data["detect_debug_path"] == str(debug_dir / "001_detect.png")
    assert data["mask_debug_path"] == str(debug_dir / "001_mask.png")
    assert data["clean_image_path"] == str(clean_dir / "001.png")
    assert data["final_image_path"] == str(vi_dir / "001.png")
    assert data["source_image_path"] == str(original_path)


def test_page_artifacts_maps_split_page_to_original_input(tmp_path: Path, monkeypatch, client: TestClient):
    chapter_dir = tmp_path / "output" / "manga"
    chapter_dir.mkdir(parents=True)

    original_dir = chapter_dir / ".original"
    original_dir.mkdir()
    first_original = original_dir / "spread-page.png"
    first_original.write_bytes(b"png")
    (original_dir / "zzz-second.png").write_bytes(b"png")

    monkeypatch.setattr("backend.main.get_output_dir", lambda: tmp_path / "output")

    response = client.get(
        "/api/pages/artifacts",
        params={"folder_path": str(tmp_path / "manga"), "page_id": "001a"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["page_id"] == "001a"
    assert data["source_image_path"] == str(first_original)


def test_page_artifacts_returns_null_for_missing(tmp_path: Path, monkeypatch, client: TestClient):
    (tmp_path / "output" / "manga").mkdir(parents=True)

    monkeypatch.setattr("backend.main.get_output_dir", lambda: tmp_path / "output")

    response = client.get(
        "/api/pages/artifacts",
        params={"folder_path": str(tmp_path / "manga"), "page_id": "999"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["page_id"] == "999"
    assert data["metadata_path"] is None
    assert data["detect_debug_path"] is None
    assert data["mask_debug_path"] is None
    assert data["clean_image_path"] is None
    assert data["final_image_path"] is None
    assert data["source_image_path"] is None
