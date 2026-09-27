import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from pipeline.inpaint import InpaintResult
from pipeline.mask_codec import encode_mask
from pipeline.models import PageMetadata, Region, TranslationSegment


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def _region(
    region_id: str,
    numeric_id: int,
    *,
    review_reason: str,
    x_offset: int = 0,
) -> Region:
    region_mask = np.zeros((32, 64), dtype=np.uint8)
    region_mask[0:24, x_offset : x_offset + 24] = 255
    return Region(
        id=region_id,
        numeric_id=numeric_id,
        type="dialogue",
        bbox=(x_offset, 0, x_offset + 24, 24),
        text_boxes=((x_offset + 4, 4, x_offset + 18, 18),),
        source_text=f"source-{numeric_id}",
        translations={"vi": f"dịch-{numeric_id}"},
        bubble_bbox=(x_offset, 0, x_offset + 24, 24),
        geometry_mask=encode_mask(region_mask),
        render_mask=encode_mask(region_mask),
        geometry_verified=True,
        processing_state="review",
        review_reasons=[review_reason],
    )


def _write_page(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    regions: list[Region],
) -> tuple[Path, Path]:
    chapter_dir = tmp_path / "output" / "manga"
    work_dir = chapter_dir / "work"
    metadata_dir = chapter_dir / "metadata"
    clean_dir = chapter_dir / "clean_pages"
    work_dir.mkdir(parents=True)
    metadata_dir.mkdir()
    clean_dir.mkdir()

    image_path = work_dir / "001.png"
    image = np.full((32, 64, 3), 255, dtype=np.uint8)
    assert cv2.imwrite(str(image_path), image)

    PageMetadata(
        page_id="001",
        image_path=str(image_path),
        clean_image_path=str(clean_dir / "001.png"),
        regions=regions,
        schema_version=2,
        image_width=64,
        image_height=32,
        source_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
    ).write_json(metadata_dir / "001.json")
    monkeypatch.setattr("backend.main.get_output_dir", lambda: tmp_path / "output")
    return chapter_dir, metadata_dir / "001.json"


def _regenerate_payload(
    tmp_path: Path,
    review_override_region_ids: list[str],
) -> dict:
    return {
        "folder_path": str(tmp_path / "manga"),
        "page_id": "001",
        "source_lang": "ja",
        "target_lang": "vi",
        "style": "scanlation",
        "provider": "anthropic",
        "translate_missing": False,
        "review_override_region_ids": review_override_region_ids,
    }


def test_regenerate_scopes_visual_review_override_and_resolves_active_reason(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    client: TestClient,
) -> None:
    approved_id = "p001_t001"
    peer_id = "p001_t002"
    chapter_dir, metadata_path = _write_page(
        tmp_path,
        monkeypatch,
        [
            _region(approved_id, 1, review_reason="mask_incomplete"),
            _region(peer_id, 2, review_reason="mask_incomplete", x_offset=32),
        ],
    )
    observed: dict[str, object] = {}

    def fake_remove_text_regions(
        source_path,
        regions,
        *,
        include_inactive=False,
        ignore_review_warnings=False,
        force_region_ids=None,
    ):
        observed["inpaint_region_ids"] = [str(region.id) for region in regions]
        observed["include_inactive"] = include_inactive
        observed["ignore_review_warnings"] = ignore_review_warnings
        observed["force_region_ids"] = set(force_region_ids or ())
        image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        return InpaintResult(
            image=image,
            attempted_mask=mask,
            committed_mask=mask,
            succeeded_region_ids=(approved_id,),
            rejected_region_ids=(),
            residual_ratios={approved_id: 0.01},
        )

    def fake_render_regions(image, regions, target_lang, *, obstacle_regions=None):
        observed["render_region_ids"] = [str(region.id) for region in regions]
        observed["target_lang"] = target_lang
        for region in regions:
            region.render = {**(region.render or {}), "status": "rendered"}
        return image.copy()

    monkeypatch.setattr(
        "backend.main.remove_text_regions",
        fake_remove_text_regions,
    )
    monkeypatch.setattr("backend.main.render_regions", fake_render_regions)

    response = client.post(
        "/api/pages/regenerate",
        json=_regenerate_payload(tmp_path, [approved_id]),
    )

    assert response.status_code == 200, response.text
    assert observed == {
        "inpaint_region_ids": [approved_id],
        "include_inactive": True,
        "ignore_review_warnings": True,
        "force_region_ids": {approved_id},
        "render_region_ids": [approved_id],
        "target_lang": "vi",
    }

    saved = PageMetadata.read_json(metadata_path)
    by_id = {str(region.id): region for region in saved.regions}
    approved = by_id[approved_id]
    peer = by_id[peer_id]

    assert approved.processing_state == "ready"
    assert approved.review_reasons == []
    assert approved.render["status"] == "rendered"
    assert approved.render["inpaint_committed"] is True
    audit = approved.render["forced_review_override"]
    assert audit["enabled"] is True
    assert audit["inpaint_committed"] is True
    assert audit["reasons"] == ["mask_incomplete"]
    assert audit["resolved"] is True
    assert audit["resolved_reasons"] == ["mask_incomplete"]
    assert audit["inpaint_validation_reason"] == "explicit_region_approval"

    assert peer.processing_state == "review"
    assert peer.review_reasons == ["mask_incomplete"]
    assert "forced_review_override" not in peer.render
    assert peer.render.get("status") != "rendered"

    data = response.json()
    assert data["rendered_count"] == 1
    assert data["review_count"] == 1
    assert data["diagnostics"]["counts"]["rendered"] == 1
    assert data["diagnostics"]["counts"]["review"] == 1
    assert (chapter_dir / "debug" / "001_clean.png").is_file()


def test_regenerate_renderer_forwards_smaller_font_policy(monkeypatch):
    from backend.main import _render_with_obstacles

    observed = []

    def fake_render(image, regions, target_lang, *, obstacle_regions=None, allow_smaller_font=False):
        observed.append((obstacle_regions, allow_smaller_font))
        return image

    monkeypatch.setattr("backend.main.render_regions", fake_render)
    image = np.full((8, 8, 3), 255, dtype=np.uint8)
    _render_with_obstacles(image, [], "vi", [], allow_smaller_font=False)
    _render_with_obstacles(image, [], "vi", [], allow_smaller_font=True)

    assert observed == [([], False), ([], True)]


def test_regenerate_rejects_unknown_review_override_region(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    client: TestClient,
) -> None:
    _write_page(
        tmp_path,
        monkeypatch,
        [_region("p001_t001", 1, review_reason="mask_incomplete")],
    )
    monkeypatch.setattr(
        "backend.main.remove_text_regions",
        lambda *_args, **_kwargs: pytest.fail("inpaint must not run"),
    )

    response = client.post(
        "/api/pages/regenerate",
        json=_regenerate_payload(tmp_path, ["p001_missing"]),
    )

    assert response.status_code == 422
    assert response.json()["detail"] == {
        "code": "unknown_review_override_region",
        "region_ids": ["p001_missing"],
    }


def test_regenerate_rejects_override_without_text_boxes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    client: TestClient,
) -> None:
    region_id = "p001_t001"
    region = _region(region_id, 1, review_reason="ambiguous_owner")
    region.text_boxes = ()
    region.spans = ()
    _write_page(
        tmp_path,
        monkeypatch,
        [region],
    )
    monkeypatch.setattr(
        "backend.main.remove_text_regions",
        lambda *_args, **_kwargs: pytest.fail("inpaint must not run"),
    )

    response = client.post(
        "/api/pages/regenerate",
        json=_regenerate_payload(tmp_path, [region_id]),
    )

    assert response.status_code == 422
    assert response.json()["detail"] == {
        "code": "review_override_not_allowed",
        "regions": {region_id: ["not_renderable"]},
    }


@pytest.mark.parametrize("review_reason", ["", "ambiguous_owner"])
def test_regenerate_explicitly_applies_semantic_qa_blocked_translation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    client: TestClient,
    review_reason: str,
) -> None:
    region_id = "p001_t001"
    region = _region(region_id, 1, review_reason=review_reason or "low_confidence")
    if not review_reason:
        region.processing_state = "ready"
        region.review_reasons = []
    region.translation_diagnostics["vi"] = {
        "status": "translated",
        "errors": [f"semantic_qa_failed:{region_id}"],
    }
    _, metadata_path = _write_page(tmp_path, monkeypatch, [region])

    def fake_remove(source_path, regions, **_kwargs):
        image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        mask[4:18, 4:18] = 255
        return InpaintResult(
            image=image,
            attempted_mask=mask,
            committed_mask=mask,
            succeeded_region_ids=(region_id,),
            rejected_region_ids=(),
            residual_ratios={region_id: 0.0},
        )

    def fake_render(image, regions, target_lang, **_kwargs):
        assert target_lang == "vi"
        assert [item.id for item in regions] == [region_id]
        for item in regions:
            item.render["status"] = "rendered"
        return image.copy()

    monkeypatch.setattr("backend.main.remove_text_regions", fake_remove)
    monkeypatch.setattr("backend.main.render_regions", fake_render)
    response = client.post(
        "/api/pages/regenerate",
        json=_regenerate_payload(tmp_path, [region_id]),
    )

    assert response.status_code == 200, response.text
    assert response.json()["rendered_count"] == 1
    saved = PageMetadata.read_json(metadata_path).regions[0]
    assert saved.render["status"] == "rendered"
    assert saved.render["manual_review_approved_targets"] == ["vi"]
    assert saved.review_reasons == []
    assert saved.translation_diagnostics["vi"]["errors"] == [
        f"semantic_qa_failed:{region_id}"
    ]


def test_metadata_save_revokes_server_review_approval_when_translation_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    client: TestClient,
) -> None:
    region = _region("p001_t001", 1, review_reason="low_confidence")
    region.render["manual_review_approved_targets"] = ["vi"]
    region.render["status"] = "rendered"
    region.translation_diagnostics["vi"] = {
        "status": "translation_invalid", "errors": ["old_qa_result"],
    }
    region.translation_segments["vi"] = [
        TranslationSegment("old-segment", "dịch cũ", ("old-span",)),
    ]
    region.add_review_reason("translation_invalid")
    _, metadata_path = _write_page(tmp_path, monkeypatch, [region])
    payload = PageMetadata.read_json(metadata_path).to_dict()
    payload["regions"][0]["translations"]["vi"] = "Bản dịch đã sửa"
    payload["regions"][0]["render"]["manual_review_approved_targets"] = ["vi", "en"]

    response = client.put(
        "/api/pages/metadata",
        json={
            "folder_path": str(tmp_path / "manga"),
            "page_id": "001",
            "metadata": payload,
        },
    )

    assert response.status_code == 200, response.text
    saved = PageMetadata.read_json(metadata_path).regions[0]
    assert saved.translations["vi"] == "Bản dịch đã sửa"
    assert saved.render.get("manual_review_approved_targets", []) == []
    assert saved.render["status"] == "pending_render"
    assert "vi" not in saved.translation_diagnostics
    assert "vi" not in saved.translation_segments
    assert "translation_invalid" not in saved.review_reasons
