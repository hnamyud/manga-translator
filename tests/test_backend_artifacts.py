import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from pipeline.mask_codec import encode_mask
from pipeline.chapter_context import ChapterContext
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
    (debug_dir / "001_bubble_mask.png").write_bytes(b"png")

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
    assert data["target_language"] == "vi"
    assert data["metadata_path"] == str(meta_dir / "001.json")
    assert data["detect_debug_path"] == str(debug_dir / "001_detect.png")
    assert data["mask_debug_path"] == str(debug_dir / "001_mask.png")
    assert data["bubble_mask_debug_path"] == str(debug_dir / "001_bubble_mask.png")
    assert data["clean_image_path"] == str(clean_dir / "001.png")
    assert data["final_image_path"] == str(vi_dir / "001.png")
    assert data["source_image_path"] == str(original_path)

    fr_dir = chapter_dir / "fr"
    fr_dir.mkdir()
    (fr_dir / "001.png").write_bytes(b"png")
    french_response = client.get(
        "/api/pages/artifacts",
        params={
            "folder_path": str(tmp_path / "manga"),
            "page_id": "001",
            "target_lang": "fr",
        },
    )
    assert french_response.status_code == 200
    assert french_response.json()["target_language"] == "fr"
    assert french_response.json()["final_image_path"] == str(fr_dir / "001.png")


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


def test_page_artifacts_prefers_manifest_source_filename(
    tmp_path: Path, monkeypatch, client: TestClient
):
    chapter_dir = tmp_path / "output" / "manga"
    original_dir = chapter_dir / ".original"
    original_dir.mkdir(parents=True)
    first_original = original_dir / "1.png"
    manifest_original = original_dir / "10-special.png"
    first_original.write_bytes(b"first")
    manifest_original.write_bytes(b"manifest")
    (chapter_dir / "page_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "pages": [
                    {
                        "page_id": "001a",
                        "source_filename": manifest_original.name,
                        "output_name": "spread-a.png",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr("backend.main.get_output_dir", lambda: tmp_path / "output")

    response = client.get(
        "/api/pages/artifacts",
        params={"folder_path": str(tmp_path / "manga"), "page_id": "001a"},
    )

    assert response.status_code == 200
    assert response.json()["source_image_path"] == str(manifest_original)


def test_page_artifacts_uses_natural_source_order_without_manifest(
    tmp_path: Path, monkeypatch, client: TestClient
):
    chapter_dir = tmp_path / "output" / "manga"
    original_dir = chapter_dir / ".original"
    original_dir.mkdir(parents=True)
    for name in ("1.png", "10.png", "2.png"):
        (original_dir / name).write_bytes(name.encode("ascii"))

    monkeypatch.setattr("backend.main.get_output_dir", lambda: tmp_path / "output")

    response = client.get(
        "/api/pages/artifacts",
        params={"folder_path": str(tmp_path / "manga"), "page_id": "002"},
    )

    assert response.status_code == 200
    assert response.json()["source_image_path"] == str(original_dir / "2.png")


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
    region_mask = np.zeros((24, 24), dtype=np.uint8)
    region_mask[:20, :20] = 255
    metadata = PageMetadata(
        page_id="001",
        image_path=str(image_path),
        clean_image_path=str(clean_dir / "001.png"),
        schema_version=2,
        image_width=24,
        image_height=24,
        source_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
        regions=[
            Region(
                id="p001_b001",
                numeric_id=1,
                type="dialogue",
                bbox=(0, 0, 20, 20),
                text_boxes=((2, 2, 10, 10),),
                source_text="待って",
                translations={"vi": "Khoan đã"},
                geometry_mask=encode_mask(region_mask),
                render_mask=encode_mask(region_mask),
                geometry_verified=True,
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

    def fake_make_mask(image_or_shape, regions, pad=4, **_kwargs):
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
    assert data["bubbles"] == [
        {
            "id": 1,
            "text_jp": "待って",
            "text_vi": "Khoan đã",
            "source_text": "待って",
            "translated_text": "Khoan đã",
            "source_language": "ja",
            "target_language": "vi",
        }
    ]
    assert data["diagnostics"]["schema_version"] == 1
    assert data["diagnostics"]["quality"] == "ok"
    assert data["diagnostics"]["counts"] == {
        "total": 1,
        "eligible": 1,
        "translated": 1,
        "rendered": 1,
        "preserved": 0,
        "review": 0,
        "sfx_excluded": 0,
        "translation_invalid": 0,
    }
    assert data["diagnostics"]["validation"]["status"] == "not_run"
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

    assert response.status_code == 422


def test_translate_missing_loads_pair_specific_chapter_context(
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
    assert cv2.imwrite(str(image_path), np.full((24, 24, 3), 255, dtype=np.uint8))
    PageMetadata(
        page_id="001",
        image_path=str(image_path),
        clean_image_path=str(clean_dir / "001.png"),
        schema_version=2,
        image_width=24,
        image_height=24,
        source_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
        regions=[],
    ).write_json(metadata_dir / "001.json")
    ChapterContext(
        source_language="en",
        target_language="fr",
        glossary={"hello": "bonjour", "Kaiju": "Kaiju"},
        locked_glossary={"Kaiju"},
    ).write_json(chapter_dir / "contexts" / "en--fr.json")
    monkeypatch.setattr("backend.main.get_output_dir", lambda: tmp_path / "output")

    observed = {}

    def fake_phase_b(*args, chapter_context=None, **kwargs):
        observed["context"] = chapter_context
        return SimpleNamespace(bubbles=[], diagnostics=None)

    monkeypatch.setattr("pipeline.phase_b.run_phase_b_for_page", fake_phase_b)

    response = client.post(
        "/api/pages/regenerate",
        json={
            "folder_path": str(tmp_path / "manga"),
            "page_id": "001",
            "source_lang": "en",
            "target_lang": "fr",
            "style": "scanlation",
            "provider": "anthropic",
            "translate_missing": True,
        },
    )

    assert response.status_code == 200
    context = observed["context"]
    assert context.source_language == "en"
    assert context.target_language == "fr"
    assert context.glossary == {"hello": "bonjour", "Kaiju": "Kaiju"}


def test_chapter_context_api_uses_language_pair_path_and_exact_legacy_fallback(
    tmp_path: Path, monkeypatch, client: TestClient
):
    chapter_dir = tmp_path / "output" / "manga"
    chapter_dir.mkdir(parents=True)
    monkeypatch.setattr("backend.main.get_output_dir", lambda: tmp_path / "output")

    payload = ChapterContext(
        source_language="en",
        target_language="fr",
        glossary={"hero": "héros"},
    ).to_dict()
    save_response = client.put(
        "/api/chapters/context",
        json={
            "folder_path": str(tmp_path / "manga"),
            "source_lang": "en",
            "target_lang": "fr",
            "context": payload,
        },
    )

    assert save_response.status_code == 200, save_response.text
    pair_path = chapter_dir / "contexts" / "en--fr.json"
    assert pair_path.is_file()
    assert not (chapter_dir / "chapter_context.json").exists()

    get_response = client.get(
        "/api/chapters/context",
        params={
            "folder_path": str(tmp_path / "manga"),
            "source_lang": "en",
            "target_lang": "fr",
        },
    )
    assert get_response.status_code == 200
    assert get_response.json()["glossary"] == [
        {"source": "hero", "target": "héros", "locked": False}
    ]

    ChapterContext(
        source_language="ja",
        target_language="vi",
        glossary={"勇者": "dũng sĩ"},
    ).write_json(chapter_dir / "chapter_context.json")
    legacy_response = client.get(
        "/api/chapters/context",
        params={"folder_path": str(tmp_path / "manga")},
    )
    assert legacy_response.status_code == 200
    assert legacy_response.json()["glossary"] == [
        {"source": "勇者", "target": "dũng sĩ", "locked": False}
    ]

    mismatch_response = client.get(
        "/api/chapters/context",
        params={
            "folder_path": str(tmp_path / "manga"),
            "source_lang": "ja",
            "target_lang": "fr",
        },
    )
    assert mismatch_response.status_code == 200
    assert mismatch_response.json()["glossary"] == []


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


def test_redetect_page_replaces_phase_a_artifacts_atomically_and_backs_up_metadata(
    tmp_path: Path, monkeypatch, client: TestClient
):
    chapter_dir = tmp_path / "output" / "manga"
    work_dir = chapter_dir / "work"
    metadata_dir = chapter_dir / "metadata"
    original_dir = chapter_dir / ".original"
    vi_dir = chapter_dir / "vi"
    fr_dir = chapter_dir / "fr"
    for directory in (work_dir, metadata_dir, original_dir, vi_dir, fr_dir):
        directory.mkdir(parents=True, exist_ok=True)

    source_path = work_dir / "001.png"
    source = np.full((32, 24, 3), 240, dtype=np.uint8)
    source[4:8, 3:12] = 17
    assert cv2.imwrite(str(source_path), source)
    (original_dir / "chapter-page.jpg").write_bytes(b"original")
    old_final = vi_dir / "001.png"
    assert cv2.imwrite(str(old_final), np.zeros_like(source))
    french_final = fr_dir / "001.png"
    assert cv2.imwrite(str(french_final), np.zeros_like(source))
    root_final = chapter_dir / "published-page.png"
    assert cv2.imwrite(str(root_final), np.zeros_like(source))
    (chapter_dir / "page_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "pages": [
                    {
                        "page_id": "001",
                        "source_filename": "chapter-page.jpg",
                        "output_name": root_final.name,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    old_metadata = PageMetadata(
        page_id="001",
        image_path=str(source_path),
        clean_image_path=str(chapter_dir / "clean_pages" / "001.png"),
        regions=[
            Region(
                id="p001_b001",
                numeric_id=1,
                type="dialogue",
                bbox=(1, 1, 20, 20),
                text_boxes=((2, 2, 10, 10),),
                source_text="古い",
                translations={"vi": "Bản sửa tay"},
            )
        ],
    )
    old_metadata.write_json(metadata_dir / "001.json")
    monkeypatch.setattr("backend.main.get_output_dir", lambda: tmp_path / "output")

    def fake_phase_a(source, staging_chapter, page_index, source_lang, reading_direction):
        assert source == source_path
        assert page_index == 1
        assert source_lang == "ja"
        assert reading_direction == "rtl"
        for path in (
            staging_chapter / "clean_pages" / "001.png",
            staging_chapter / "debug" / "001_detect.png",
            staging_chapter / "debug" / "001_bubble_mask.png",
            staging_chapter / "debug" / "001_mask.png",
            staging_chapter / "debug" / "001_clean.png",
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(str(path), np.full_like(source_image, 180))
        return [
            PageMetadata(
                page_id="001",
                image_path=str(staging_chapter / "work" / "001.png"),
                clean_image_path=str(staging_chapter / "clean_pages" / "001.png"),
                regions=[
                    Region(
                        id="p001_b001",
                        numeric_id=1,
                        type="dialogue",
                        bbox=(2, 2, 22, 22),
                        text_boxes=((4, 4, 12, 12),),
                        source_text="新しい",
                        translations={"vi": "must be reset"},
                    ),
                    Region(
                        id="p001_b002",
                        numeric_id=2,
                        type="dialogue",
                        bbox=(3, 3, 18, 18),
                        text_boxes=((5, 5, 9, 9),),
                        source_text="要確認",
                        processing_state="review",
                        review_reasons=["ambiguous_owner"],
                    ),
                ],
            )
        ]

    source_image = source
    monkeypatch.setattr("backend.main._run_redetect_phase_a", fake_phase_a)

    response = client.post(
        "/api/pages/redetect",
        json={
            "folder_path": str(tmp_path / "manga"),
            "page_id": "001",
            "source_lang": "ja",
            "reading_direction": "rtl",
            "target_lang": "vi",
        },
    )

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["ready_count"] == 1
    assert data["review_count"] == 1
    assert data["preserved_count"] == 2
    assert data["warnings"]
    assert data["artifacts"]["bubble_mask_debug_path"].endswith("001_bubble_mask.png")
    backup = PageMetadata.read_json(data["backup_path"])
    assert backup.regions[0].translations["vi"] == "Bản sửa tay"

    saved = PageMetadata.read_json(metadata_dir / "001.json")
    assert saved.page_id == "001"
    assert saved.image_path == str(source_path)
    assert saved.clean_image_path == str(chapter_dir / "clean_pages" / "001.png")
    assert all(not region.translations for region in saved.regions)
    assert np.array_equal(cv2.imread(str(old_final)), source)
    assert np.array_equal(cv2.imread(str(french_final)), source)
    assert np.array_equal(cv2.imread(str(root_final)), source)
    assert not (chapter_dir / "es" / "001.png").exists()


def test_redetect_failure_leaves_existing_metadata_and_final_untouched(
    tmp_path: Path, monkeypatch, client: TestClient
):
    chapter_dir = tmp_path / "output" / "manga"
    work_dir = chapter_dir / "work"
    metadata_dir = chapter_dir / "metadata"
    vi_dir = chapter_dir / "vi"
    for directory in (work_dir, metadata_dir, vi_dir):
        directory.mkdir(parents=True, exist_ok=True)
    source_path = work_dir / "001.png"
    assert cv2.imwrite(str(source_path), np.full((12, 12, 3), 255, dtype=np.uint8))
    metadata = PageMetadata(
        page_id="001",
        image_path=str(source_path),
        clean_image_path=str(chapter_dir / "clean_pages" / "001.png"),
        regions=[],
    )
    metadata_path = metadata_dir / "001.json"
    metadata.write_json(metadata_path)
    old_metadata_bytes = metadata_path.read_bytes()
    final_path = vi_dir / "001.png"
    final_path.write_bytes(b"old-final")
    monkeypatch.setattr("backend.main.get_output_dir", lambda: tmp_path / "output")
    monkeypatch.setattr(
        "backend.main._run_redetect_phase_a",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("detector unavailable")),
    )

    response = client.post(
        "/api/pages/redetect",
        json={"folder_path": str(tmp_path / "manga"), "page_id": "001"},
    )

    assert response.status_code == 500
    assert "detector unavailable" in response.json()["detail"]
    assert metadata_path.read_bytes() == old_metadata_bytes
    assert final_path.read_bytes() == b"old-final"
    assert not (metadata_dir / "history" / "001").exists()


def test_redetect_commit_rolls_back_files_when_a_later_replace_fails(
    tmp_path: Path, monkeypatch
):
    from backend import main as backend_main

    stage_one = tmp_path / "stage-one"
    stage_two = tmp_path / "stage-two"
    target_one = tmp_path / "target-one"
    target_two = tmp_path / "target-two"
    stage_one.write_bytes(b"new-one")
    stage_two.write_bytes(b"new-two")
    target_one.write_bytes(b"old-one")
    target_two.write_bytes(b"old-two")
    real_replace = backend_main.os.replace

    def flaky_replace(source, target):
        if Path(source) == stage_two:
            raise OSError("simulated commit failure")
        return real_replace(source, target)

    monkeypatch.setattr(backend_main.os, "replace", flaky_replace)

    with pytest.raises(OSError, match="simulated commit failure"):
        backend_main._commit_staged_files(
            [(stage_one, target_one), (stage_two, target_two)],
            tmp_path / "rollback",
        )

    assert target_one.read_bytes() == b"old-one"
    assert target_two.read_bytes() == b"old-two"


def test_adjacent_metadata_uses_manifest_order_and_excludes_stale_split_pages(
    tmp_path: Path,
):
    from backend.jobs import _write_page_manifest
    from backend.main import _adjacent_metadata

    chapter = tmp_path / "output" / "chapter"
    metadata_dir = chapter / "metadata"
    metadata_dir.mkdir(parents=True)
    for page_id in ("007", "007a", "007b", "008"):
        PageMetadata(page_id, "source.png", "clean.png", []).write_json(
            metadata_dir / f"{page_id}.json"
        )
    _write_page_manifest(
        chapter,
        "chapter",
        [
            {"page_id": "007a", "output_name": "7a.png"},
            {"page_id": "007b", "output_name": "7b.png"},
            {"page_id": "008", "output_name": "8.png"},
        ],
    )

    previous, following = _adjacent_metadata(chapter, "007b")

    assert previous is not None and previous.page_id == "007a"
    assert following is not None and following.page_id == "008"


def _write_regenerate_page(tmp_path: Path) -> Path:
    chapter_dir = tmp_path / "output" / "manga"
    work_dir = chapter_dir / "work"
    metadata_dir = chapter_dir / "metadata"
    clean_dir = chapter_dir / "clean_pages"
    work_dir.mkdir(parents=True)
    metadata_dir.mkdir()
    clean_dir.mkdir()
    image_path = work_dir / "001.png"
    assert cv2.imwrite(str(image_path), np.full((24, 24, 3), 255, dtype=np.uint8))
    left_mask = np.zeros((24, 24), dtype=np.uint8)
    left_mask[1:19, 1:9] = 255
    right_mask = np.zeros((24, 24), dtype=np.uint8)
    right_mask[1:19, 13:21] = 255
    regions = [
        Region(
            id="p001_b001",
            numeric_id=1,
            type="dialogue",
            bbox=(0, 0, 10, 20),
            text_boxes=((1, 1, 9, 19),),
            source_text="A",
            translations={"vi": "A"},
            geometry_mask=encode_mask(left_mask),
            render_mask=encode_mask(left_mask),
            geometry_verified=True,
        ),
        Region(
            id="p001_b002",
            numeric_id=2,
            type="dialogue",
            bbox=(12, 0, 22, 20),
            text_boxes=((13, 1, 21, 19),),
            source_text="B",
            translations={"vi": "B"},
            geometry_mask=encode_mask(right_mask),
            render_mask=encode_mask(right_mask),
            geometry_verified=True,
        ),
    ]
    PageMetadata(
        page_id="001",
        image_path=str(image_path),
        clean_image_path=str(clean_dir / "001.png"),
        schema_version=2,
        image_width=24,
        image_height=24,
        source_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
        regions=regions,
    ).write_json(metadata_dir / "001.json")
    return chapter_dir


def test_regenerate_focus_limits_inpaint_and_render_to_focus_ids(
    tmp_path: Path, monkeypatch, client: TestClient
):
    chapter_dir = _write_regenerate_page(tmp_path)
    monkeypatch.setattr("backend.main.get_output_dir", lambda: tmp_path / "output")
    seen = {"inpaint": None, "render": None}

    def fake_remove(path, regions):
        seen["inpaint"] = sorted(region.id for region in regions)
        return np.full((24, 24, 3), 200, dtype=np.uint8)

    def fake_render(image, regions, target_lang):
        seen["render"] = sorted(region.id for region in regions)
        return np.full((24, 24, 3), 100, dtype=np.uint8)

    monkeypatch.setattr("backend.main.remove_text_regions", fake_remove, raising=False)
    monkeypatch.setattr("backend.main.render_regions", fake_render, raising=False)
    monkeypatch.setattr("backend.main.cv2.imwrite", lambda path, image: True)

    response = client.post(
        "/api/pages/regenerate",
        json={
            "folder_path": str(tmp_path / "manga"),
            "page_id": "001",
            "target_lang": "vi",
            "style": "scanlation",
            "provider": "anthropic",
            "translate_missing": False,
            "focus_region_ids": ["p001_b002"],
        },
    )

    assert response.status_code == 200
    assert seen["inpaint"] == ["p001_b002"]
    assert seen["render"] == ["p001_b002"]


def test_regenerate_rejects_unknown_focus_region(
    tmp_path: Path, monkeypatch, client: TestClient
):
    _write_regenerate_page(tmp_path)
    monkeypatch.setattr("backend.main.get_output_dir", lambda: tmp_path / "output")

    response = client.post(
        "/api/pages/regenerate",
        json={
            "folder_path": str(tmp_path / "manga"),
            "page_id": "001",
            "target_lang": "vi",
            "style": "scanlation",
            "provider": "anthropic",
            "translate_missing": False,
            "focus_region_ids": ["p999_b999"],
        },
    )

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "unknown_focus_region"
