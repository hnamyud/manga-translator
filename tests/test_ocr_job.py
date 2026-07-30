from __future__ import annotations

import json
from pathlib import Path
from queue import Empty

import cv2
import numpy as np
from fastapi import HTTPException

from backend.jobs import JobState, chapter_phase_a_state, run_ocr_job
from backend.main import OcrJobRequest, get_phase_a_chapter, start_ocr_job
from pipeline.models import PageMetadata, Region


def _write_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full((16, 12, 3), 220, dtype=np.uint8))


def _fake_phase_a(source: Path, staging: Path, page_index: int, **_kwargs):
    page_id = f"{page_index:03d}"
    for path in (
        staging / "work" / f"{page_id}.png",
        staging / "clean_pages" / f"{page_id}.png",
        staging / "debug" / f"{page_id}_detect.png",
        staging / "debug" / f"{page_id}_bubble_mask.png",
        staging / "debug" / f"{page_id}_mask.png",
        staging / "debug" / f"{page_id}_clean.png",
    ):
        _write_image(path)
    return [
        PageMetadata(
            page_id=page_id,
            image_path=str(staging / "work" / f"{page_id}.png"),
            clean_image_path=str(staging / "clean_pages" / f"{page_id}.png"),
            regions=[
                Region(
                    id=f"p{page_id}_b001",
                    numeric_id=1,
                    type="dialogue",
                    bbox=(1, 1, 10, 10),
                    text_boxes=((2, 2, 8, 8),),
                    source_text="待って",
                )
            ],
        )
    ]


def _events(job: JobState):
    items = []
    while True:
        try:
            items.append(job.events.get_nowait())
        except Empty:
            return items


def test_ocr_job_publishes_phase_a_only_with_blank_target_text(tmp_path: Path, monkeypatch):
    source_dir = tmp_path / "chapter"
    _write_image(source_dir / "01.png")
    monkeypatch.setattr("backend.jobs.get_output_dir", lambda: tmp_path / "output")
    monkeypatch.setattr("pipeline.phase_a.run_phase_a_for_image", _fake_phase_a)

    job = JobState(job_id="ocr")
    run_ocr_job(job, str(source_dir), target_lang="vi")

    events = _events(job)
    assert [event.type for event in events] == [
        "started", "page_started", "ocr_started", "ocr_done", "inpaint_done", "page_done", "completed"
    ]
    assert all(not event.type.startswith(("context_", "translate_", "render_")) for event in events)
    done = next(event for event in events if event.type == "page_done")
    assert done.image_path and done.image_path.endswith("clean_pages\\001.png")
    assert done.bubbles and done.bubbles[0].source_text == "待って"
    assert done.bubbles[0].translated_text == ""

    chapter = tmp_path / "output" / "chapter"
    manifest = json.loads((chapter / "page_manifest.json").read_text(encoding="utf-8"))
    assert manifest["phase_a_status"] == "complete"
    assert manifest["pages"][0]["page_id"] == "001"
    assert (chapter / "debug" / "001_mask.png").is_file()
    assert (chapter / "clean_pages" / "001.png").is_file()


def test_ocr_replace_archives_finals_and_clears_manual_translations(tmp_path: Path, monkeypatch):
    source_dir = tmp_path / "chapter"
    _write_image(source_dir / "01.png")
    monkeypatch.setattr("backend.jobs.get_output_dir", lambda: tmp_path / "output")
    monkeypatch.setattr("pipeline.phase_a.run_phase_a_for_image", _fake_phase_a)

    run_ocr_job(JobState(job_id="first"), str(source_dir), target_lang="vi")
    chapter = tmp_path / "output" / "chapter"
    metadata_path = chapter / "metadata" / "001.json"
    metadata = PageMetadata.read_json(metadata_path)
    metadata.regions[0].translations["vi"] = "Khoan đã"
    metadata.write_json(metadata_path)
    _write_image(chapter / "vi" / "001.png")

    replacement = JobState(job_id="replacement")
    run_ocr_job(replacement, str(source_dir), target_lang="vi", replace_existing=True)

    saved = PageMetadata.read_json(metadata_path)
    assert saved.regions[0].translations == {}
    assert not (chapter / "vi").exists()
    completed = next(event for event in _events(replacement) if event.type == "completed")
    assert completed.backup_path
    backup = Path(completed.backup_path)
    assert (backup / "metadata" / "001.json").is_file()
    assert (backup / "finals" / "vi" / "001.png").is_file()


def test_ocr_failure_keeps_committed_pages_and_marks_manifest_partial(tmp_path: Path, monkeypatch):
    source_dir = tmp_path / "chapter"
    _write_image(source_dir / "01.png")
    _write_image(source_dir / "02.png")
    monkeypatch.setattr("backend.jobs.get_output_dir", lambda: tmp_path / "output")

    def fail_second(source: Path, staging: Path, page_index: int, **kwargs):
        if page_index == 2:
            raise RuntimeError("detector unavailable")
        return _fake_phase_a(source, staging, page_index, **kwargs)

    monkeypatch.setattr("pipeline.phase_a.run_phase_a_for_image", fail_second)
    job = JobState(job_id="partial")
    run_ocr_job(job, str(source_dir), target_lang="vi")

    chapter = tmp_path / "output" / "chapter"
    manifest = json.loads((chapter / "page_manifest.json").read_text(encoding="utf-8"))
    assert manifest["phase_a_status"] == "partial"
    assert [entry["page_id"] for entry in manifest["pages"]] == ["001"]
    assert (chapter / "metadata" / "001.json").is_file()
    assert not (chapter / "metadata" / "002.json").exists()
    assert _events(job)[-1].type == "failed"


def test_phase_a_hydrate_and_conflict_endpoint(tmp_path: Path, monkeypatch):
    chapter = tmp_path / "output" / "chapter"
    metadata = PageMetadata(
        page_id="001",
        image_path=str(chapter / "work" / "001.png"),
        clean_image_path=str(chapter / "clean_pages" / "001.png"),
        regions=[
            Region(
                id="p001_b001",
                numeric_id=1,
                type="dialogue",
                bbox=[0, 0, 16, 16],
                source_text="待って",
            )
        ],
    )
    metadata.write_json(chapter / "metadata" / "001.json")
    _write_image(chapter / "clean_pages" / "001.png")
    _write_image(chapter / ".original" / "01.png")
    (chapter / "page_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_folder_name": "chapter",
                "phase_a_status": "partial",
                "input_total": 2,
                "completed_inputs": 1,
                "pages": [{"page_id": "001", "source_filename": "01.png", "output_name": "01.png"}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("backend.main.get_output_dir", lambda: tmp_path / "output")

    hydrated = get_phase_a_chapter(str(tmp_path / "chapter"), "vi")
    assert hydrated.state == "partial"
    assert hydrated.completed_inputs == 1
    assert hydrated.pages[0]["page_id"] == "001"
    assert hydrated.pages[0]["bubbles"][0]["translated_text"] == ""

    try:
        start_ocr_job(OcrJobRequest(folder_path=str(tmp_path / "chapter"), source_lang="ja", target_lang="vi"))
    except HTTPException as exc:
        assert exc.status_code == 409
        assert exc.detail["code"] == "phase_a_exists"
    else:
        raise AssertionError("Existing Phase A must require explicit replacement")


def test_legacy_manifest_without_phase_state_is_complete(tmp_path: Path):
    chapter = tmp_path / "chapter"
    (chapter / "page_manifest.json").parent.mkdir(parents=True)
    (chapter / "page_manifest.json").write_text(
        json.dumps({"schema_version": 1, "pages": []}), encoding="utf-8"
    )
    assert chapter_phase_a_state(chapter) == "complete"
