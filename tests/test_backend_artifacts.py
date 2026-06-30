from contextlib import asynccontextmanager

from fastapi.testclient import TestClient

from backend import main


@asynccontextmanager
async def _noop_lifespan(_app):
    yield


def test_get_page_artifacts_returns_existing_paths(tmp_path, monkeypatch):
    output_root = tmp_path / "output"
    chapter_dir = output_root / "chapter"
    metadata_path = chapter_dir / "metadata" / "page-001.json"
    detect_debug_path = chapter_dir / "debug" / "page-001_detect.png"
    mask_debug_path = chapter_dir / "debug" / "page-001_mask.png"
    clean_image_path = chapter_dir / "clean_pages" / "page-001.png"
    final_image_path = chapter_dir / "vi" / "page-001.png"
    source_image_path = chapter_dir / ".original" / "page-001.jpg"

    for path in [
        metadata_path,
        detect_debug_path,
        mask_debug_path,
        clean_image_path,
        final_image_path,
        source_image_path,
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")

    monkeypatch.setattr(main, "get_output_dir", lambda: output_root)
    monkeypatch.setattr(main.app.router, "lifespan_context", _noop_lifespan)

    with TestClient(main.app) as client:
        response = client.get("/api/pages/artifacts", params={"folder_path": "C:/scan/chapter", "page_id": "page-001"})

    assert response.status_code == 200
    assert response.json() == {
        "page_id": "page-001",
        "source_image_path": str(source_image_path),
        "metadata_path": str(metadata_path),
        "detect_debug_path": str(detect_debug_path),
        "mask_debug_path": str(mask_debug_path),
        "clean_image_path": str(clean_image_path),
        "final_image_path": str(final_image_path),
    }


def test_get_page_artifacts_returns_nulls_for_missing_paths(tmp_path, monkeypatch):
    output_root = tmp_path / "output"
    (output_root / "chapter").mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(main, "get_output_dir", lambda: output_root)
    monkeypatch.setattr(main.app.router, "lifespan_context", _noop_lifespan)

    with TestClient(main.app) as client:
        response = client.get("/api/pages/artifacts", params={"folder_path": "C:/scan/chapter", "page_id": "page-002"})

    assert response.status_code == 200
    assert response.json() == {
        "page_id": "page-002",
        "source_image_path": None,
        "metadata_path": None,
        "detect_debug_path": None,
        "mask_debug_path": None,
        "clean_image_path": None,
        "final_image_path": None,
    }
