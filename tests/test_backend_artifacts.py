from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from pipeline.models import PageMetadata, Region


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


def test_page_metadata_round_trip_endpoint(tmp_path: Path, monkeypatch, client: TestClient):
    chapter_dir = tmp_path / "output" / "manga"
    metadata_dir = chapter_dir / "metadata"
    metadata_dir.mkdir(parents=True)
    metadata = PageMetadata(
        page_id="001",
        image_path=str(chapter_dir / "work" / "001.png"),
        clean_image_path=str(chapter_dir / "clean_pages" / "001.png"),
        regions=[
            Region(
                id="p001_b001",
                numeric_id=1,
                type="dialogue",
                bbox=(10, 10, 80, 80),
                text_boxes=((20, 20, 40, 60),),
                source_text="待って",
                bubble_bbox=(10, 10, 80, 80),
            )
        ],
    )
    metadata.write_json(metadata_dir / "001.json")
    monkeypatch.setattr("backend.main.get_output_dir", lambda: tmp_path / "output")

    get_response = client.get(
        "/api/pages/metadata",
        params={"folder_path": str(tmp_path / "manga"), "page_id": "001"},
    )

    assert get_response.status_code == 200
    payload = get_response.json()
    assert payload["page_id"] == "001"
    assert payload["regions"][0]["source_text"] == "待って"

    payload["regions"][0]["source_text"] = "行こう"
    put_response = client.put(
        "/api/pages/metadata",
        json={
            "folder_path": str(tmp_path / "manga"),
            "page_id": "001",
            "metadata": payload,
        },
    )

    assert put_response.status_code == 200
    saved = PageMetadata.read_json(metadata_dir / "001.json")
    assert saved.regions[0].source_text == "行こう"


def test_regenerate_page_rebuilds_artifacts_without_translation_call(
    tmp_path: Path, monkeypatch, client: TestClient
):
    chapter_dir = tmp_path / "output" / "manga"
    work_dir = chapter_dir / "work"
    metadata_dir = chapter_dir / "metadata"
    clean_dir = chapter_dir / "clean_pages"
    work_dir.mkdir(parents=True)
    metadata_dir.mkdir()
    clean_dir.mkdir()
    image_path = work_dir / "001.png"
    import numpy as np

    original_image = np.full((24, 24, 3), 255, dtype=np.uint8)
    original_image[3, 3] = (0, 0, 0)
    assert cv2.imwrite(str(image_path), original_image)
    metadata = PageMetadata(
        page_id="001",
        image_path=str(image_path),
        clean_image_path=str(clean_dir / "001.png"),
        regions=[
            Region(
                id="p001_b001",
                numeric_id=1,
                type="dialogue",
                bbox=(0, 0, 20, 20),
                text_boxes=((2, 2, 10, 10),),
                source_text="待って",
                translations={"vi": "Khoan đã"},
            )
        ],
    )
    metadata.write_json(metadata_dir / "001.json")
    monkeypatch.setattr("backend.main.get_output_dir", lambda: tmp_path / "output")

    seen = {}

    monkeypatch.setattr(
        "backend.main.remove_text_regions",
        lambda path, regions: np.full((24, 24, 3), 200, dtype=np.uint8),
        raising=False,
    )
    monkeypatch.setattr(
        "backend.main.render_regions",
        lambda image, regions, target_lang: np.full((24, 24, 3), 100, dtype=np.uint8),
        raising=False,
    )
    monkeypatch.setattr("backend.main.cv2.imwrite", lambda path, image: Path(path).write_bytes(b"png") or True)

    def fake_make_mask(image_or_shape, regions):
        seen["has_pixels"] = hasattr(image_or_shape, "shape")
        shape = image_or_shape.shape if seen["has_pixels"] else image_or_shape
        if seen["has_pixels"]:
            seen["sample_pixel"] = tuple(int(value) for value in image_or_shape[3, 3])
        return np.zeros(shape[:2], dtype=np.uint8)

    monkeypatch.setattr("backend.main.make_region_mask", fake_make_mask, raising=False)

    response = client.post(
        "/api/pages/regenerate",
        json={
            "folder_path": str(tmp_path / "manga"),
            "page_id": "001",
            "target_lang": "vi",
            "style": "scanlation",
            "provider": "anthropic",
            "translate_missing": False,
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["artifacts"]["clean_image_path"] == str(clean_dir / "001.png")
    assert data["artifacts"]["final_image_path"] == str(chapter_dir / "vi" / "001.png")
    assert data["bubbles"] == [{"id": 1, "text_jp": "待って", "text_vi": "Khoan đã"}]
    assert (chapter_dir / "debug" / "001_mask.png").exists()
    assert seen["has_pixels"] is True
    assert seen["sample_pixel"] == (0, 0, 0)


def test_page_metadata_rejects_unsafe_page_id(tmp_path: Path, monkeypatch, client: TestClient):
    (tmp_path / "output" / "manga" / "metadata").mkdir(parents=True)
    monkeypatch.setattr("backend.main.get_output_dir", lambda: tmp_path / "output")

    response = client.get(
        "/api/pages/metadata",
        params={"folder_path": str(tmp_path / "manga"), "page_id": "../outside"},
    )

    assert response.status_code == 400


def test_regenerate_rejects_unsafe_target_lang(tmp_path: Path, monkeypatch, client: TestClient):
    chapter_dir = tmp_path / "output" / "manga"
    work_dir = chapter_dir / "work"
    metadata_dir = chapter_dir / "metadata"
    clean_dir = chapter_dir / "clean_pages"
    work_dir.mkdir(parents=True)
    metadata_dir.mkdir()
    clean_dir.mkdir()
    image_path = work_dir / "001.png"
    assert cv2.imwrite(str(image_path), np.full((24, 24, 3), 255, dtype=np.uint8))
    PageMetadata(
        page_id="001",
        image_path=str(image_path),
        clean_image_path=str(clean_dir / "001.png"),
        regions=[],
    ).write_json(metadata_dir / "001.json")
    monkeypatch.setattr("backend.main.get_output_dir", lambda: tmp_path / "output")

    response = client.post(
        "/api/pages/regenerate",
        json={
            "folder_path": str(tmp_path / "manga"),
            "page_id": "001",
            "target_lang": "../x",
            "style": "scanlation",
            "provider": "anthropic",
            "translate_missing": False,
        },
    )

    assert response.status_code == 400


def test_save_page_metadata_preserves_server_owned_paths(tmp_path: Path, monkeypatch, client: TestClient):
    chapter_dir = tmp_path / "output" / "manga"
    metadata_dir = chapter_dir / "metadata"
    work_dir = chapter_dir / "work"
    clean_dir = chapter_dir / "clean_pages"
    metadata_dir.mkdir(parents=True)
    work_dir.mkdir()
    clean_dir.mkdir()
    server_image = work_dir / "001.png"
    server_clean = clean_dir / "001.png"
    metadata = PageMetadata(
        page_id="001",
        image_path=str(server_image),
        clean_image_path=str(server_clean),
        regions=[],
    )
    metadata.write_json(metadata_dir / "001.json")
    payload = metadata.to_dict()
    payload["image_path"] = "C:/Windows/win.ini"
    payload["clean_image_path"] = "C:/Windows/system.ini"
    monkeypatch.setattr("backend.main.get_output_dir", lambda: tmp_path / "output")

    response = client.put(
        "/api/pages/metadata",
        json={"folder_path": str(tmp_path / "manga"), "page_id": "001", "metadata": payload},
    )

    assert response.status_code == 200
    saved = PageMetadata.read_json(metadata_dir / "001.json")
    assert saved.image_path == str(server_image)
    assert saved.clean_image_path == str(server_clean)
