from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend import projects
from backend.jobs import export_archive
from backend.main import app, get_settings
from pipeline.models import PageMetadata


def _write(path: Path, payload: bytes = b"image") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def test_same_basename_sources_get_distinct_persistent_outputs(tmp_path: Path):
    first = tmp_path / "one" / "chapter"
    second = tmp_path / "two" / "chapter"
    _write(first / "01.png", b"first")
    _write(second / "01.png", b"second")
    output = tmp_path / "output"

    first_dir = projects.resolve_project_dir(str(first), output)
    second_dir = projects.resolve_project_dir(str(second), output)

    assert first_dir == output / "chapter"
    assert second_dir != first_dir
    assert second_dir.name.startswith("chapter--")
    assert projects.resolve_project_dir(str(first), output) == first_dir
    assert projects.resolve_project_dir(str(second), output) == second_dir

    (tmp_path / "projects.json").unlink()
    assert projects.resolve_project_dir(str(second), output) == second_dir


def test_same_basename_exports_do_not_overwrite_each_other(tmp_path: Path, monkeypatch):
    first = tmp_path / "one" / "chapter"
    second = tmp_path / "two" / "chapter"
    _write(first / "01.png", b"first")
    _write(second / "01.png", b"second")
    output = tmp_path / "output"
    monkeypatch.setattr("backend.jobs.get_output_dir", lambda: output)
    first_dir = projects.resolve_project_dir(str(first), output)
    second_dir = projects.resolve_project_dir(str(second), output)
    _write(first_dir / "01.png", b"translated-first")
    _write(second_dir / "01.png", b"translated-second")

    assert export_archive(str(first), "CBZ") != export_archive(str(second), "CBZ")

def test_legacy_output_attaches_only_after_original_hash_match(tmp_path: Path):
    source = tmp_path / "chapter"
    output = tmp_path / "output"
    _write(source / "01.png", b"known")
    _write(output / "chapter" / ".original" / "01.png", b"known")

    assert projects.resolve_project_dir(str(source), output) == output / "chapter"
    assert json.loads((output / "chapter" / "project.json").read_text())["source_key"] == projects.source_key(str(source))


def test_unverified_legacy_output_is_preserved_and_new_project_warns(tmp_path: Path):
    source = tmp_path / "chapter"
    output = tmp_path / "output"
    _write(source / "01.png", b"new")
    _write(output / "chapter" / ".original" / "01.png", b"old")
    resolved = projects.resolve_project_dir(str(source), output)

    assert resolved != output / "chapter"
    assert (output / "chapter" / ".original" / "01.png").read_bytes() == b"old"
    assert projects.project_warning(resolved) is not None


def test_legacy_manifest_must_refer_to_real_source_and_metadata(tmp_path: Path):
    source = tmp_path / "chapter"
    legacy = tmp_path / "output" / "chapter"
    _write(source / "01.png", b"same")
    _write(legacy / ".original" / "01.png", b"same")
    (legacy / "page_manifest.json").write_text(json.dumps({
        "schema_version": 1,
        "pages": [{"page_id": "001", "source_filename": "02.png"}],
    }), encoding="utf-8")

    assert projects.resolve_project_dir(str(source), tmp_path / "output") != legacy


def test_partial_project_keeps_completed_pages_visible(tmp_path: Path):
    source = tmp_path / "chapter"
    legacy = tmp_path / "output" / "chapter"
    _write(source / "01.png", b"first")
    _write(source / "02.png", b"second")
    _write(legacy / ".original" / "01.png", b"first")
    _write(legacy / "metadata" / "001.json", b"{}")
    (legacy / "page_manifest.json").write_text(json.dumps({
        "schema_version": 1,
        "phase_a_status": "partial",
        "pages": [{"page_id": "001", "source_filename": "01.png"}],
    }), encoding="utf-8")

    assert projects.resolve_project_dir(str(source), tmp_path / "output") == legacy
    assert projects.source_matches_saved_originals(str(source), legacy)


def test_render_receipt_invalidates_after_metadata_edit(tmp_path: Path):
    chapter = tmp_path / "chapter"
    metadata = chapter / "metadata" / "001.json"
    final = chapter / "vi" / "001.png"
    _write(metadata, b"before")
    _write(final, b"rendered")
    assert projects.rendered_path(chapter, "001", "vi") == final
    assert projects.rendered_path(chapter, "001", "fr") is None

    _write(metadata, b"after")
    assert projects.rendered_path(chapter, "001", "vi") is None
    projects.record_render(chapter, "001", "vi")
    assert projects.rendered_path(chapter, "001", "vi") == final


def test_incomplete_path_never_creates_project(tmp_path: Path):
    output = tmp_path / "output"
    missing = tmp_path / "partially-typed"
    candidate = projects.resolve_project_dir(str(missing), output)
    assert not candidate.exists()
    assert not (tmp_path / "projects.json").exists()


def test_project_library_open_list_reopen_and_missing_source(tmp_path: Path, monkeypatch):
    output = tmp_path / "output"
    monkeypatch.setattr("backend.main.get_output_dir", lambda: output)
    client = TestClient(app)
    assert client.get("/api/projects").json() == {"projects": []}

    first = tmp_path / "a" / "chapter"
    second = tmp_path / "b" / "chapter"
    _write(first / "01.png", b"a")
    _write(second / "01.png", b"b")
    opened_first = client.post("/api/projects/open", json={"folder_path": str(first)})
    opened_second = client.post("/api/projects/open", json={"folder_path": str(second)})
    assert opened_first.status_code == opened_second.status_code == 200
    assert opened_first.json()["id"] != opened_second.json()["id"]
    assert client.post("/api/projects/open", json={"folder_path": str(first)}).json()["id"] == opened_first.json()["id"]
    assert len(client.get("/api/projects").json()["projects"]) == 2
    assert client.get("/api/projects").json()["projects"][0]["id"] == opened_first.json()["id"]

    chapter_dir = projects.resolve_project_dir(str(first), output)
    (chapter_dir / "page_manifest.json").write_text(json.dumps({
        "schema_version": 1, "phase_a_status": "complete", "pages": [{"page_id": "001"}],
    }), encoding="utf-8")
    (tmp_path / "projects.json").unlink()
    assert client.get("/api/projects").json()["projects"][0]["page_count"] == 1
    assert client.post("/api/projects/open", json={"folder_path": str(first)}).json()["id"] == opened_first.json()["id"]

    (first / "01.png").unlink()
    card = next(item for item in client.get("/api/projects").json()["projects"] if item["id"] == opened_first.json()["id"])
    assert not card["source_available"] and card["warning"]
    assert client.post("/api/projects/open", json={"folder_path": str(first)}).status_code == 422
    assert (chapter_dir / "project.json").is_file()


def test_project_library_rejects_invalid_source_without_mutating_output(tmp_path: Path, monkeypatch):
    output = tmp_path / "output"
    monkeypatch.setattr("backend.main.get_output_dir", lambda: output)
    client = TestClient(app)
    assert client.post("/api/projects/open", json={"folder_path": str(tmp_path / "missing")}).status_code == 404
    empty = tmp_path / "empty"
    empty.mkdir()
    assert client.post("/api/projects/open", json={"folder_path": str(empty)}).status_code == 422
    assert not output.exists()
    assert not (tmp_path / "projects.json").exists()


def test_fast_settings_does_not_scan_fonts(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("MANGA_TRANSLATOR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr("backend.main.resolve_font_profile", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("font scan")))
    assert get_settings(fast=True)["default_provider"]


def test_hydrate_prefers_rendered_target_and_falls_back_to_clean(tmp_path: Path, monkeypatch):
    source = tmp_path / "chapter"
    output = tmp_path / "output"
    _write(source / "01.png", b"same")
    chapter = projects.resolve_project_dir(str(source), output)
    _write(chapter / ".original" / "01.png", b"same")
    clean = chapter / "clean_pages" / "001.png"
    final = chapter / "vi" / "001.png"
    _write(clean)
    _write(final)
    PageMetadata(
        page_id="001",
        image_path=str(chapter / "work" / "001.png"),
        clean_image_path=str(clean),
    ).write_json(chapter / "metadata" / "001.json")
    monkeypatch.setattr("backend.main.get_output_dir", lambda: output)
    client = TestClient(app)

    vi = client.get("/api/chapters/phase-a", params={"folder_path": str(source), "target_lang": "vi"})
    assert vi.status_code == 200
    assert vi.json()["pages"][0]["image_path"] == str(final)
    assert vi.json()["pages"][0]["preview_kind"] == "rendered"

    fr = client.get("/api/chapters/phase-a", params={"folder_path": str(source), "target_lang": "fr"})
    assert fr.status_code == 200
    assert fr.json()["pages"][0]["image_path"] == str(clean)
    assert fr.json()["pages"][0]["preview_kind"] == "clean"

    _write(source / "01.png", b"changed")
    stale = client.get("/api/chapters/phase-a", params={"folder_path": str(source), "target_lang": "vi"})
    assert stale.status_code == 200
    assert stale.json()["pages"] == []
    assert stale.json()["warning"]
