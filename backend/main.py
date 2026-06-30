from __future__ import annotations

import asyncio
import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Thread

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend.jobs import JobManager, export_archive
from backend.jobs import get_output_dir
from backend.jobs import run_translation_job as run_job
from backend.schemas import (
    ExportRequest,
    ExportResponse,
    SaveSettingsRequest,
    SettingsResponse,
    TranslateJobRequest,
    TranslateJobResponse,
)
from pipeline import config
from pipeline.translate import STYLE_PROMPTS

logger = logging.getLogger(__name__)

_OUTPUT_ROOT = get_output_dir().resolve()
_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff")


class PageArtifactsResponse(BaseModel):
    page_id: str
    source_image_path: str | None = None
    metadata_path: str | None = None
    detect_debug_path: str | None = None
    mask_debug_path: str | None = None
    clean_image_path: str | None = None
    final_image_path: str | None = None


def _safe_path(path_str: str) -> Path:
    candidate = Path(path_str).resolve()
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    if _OUTPUT_ROOT not in candidate.parents and candidate != _OUTPUT_ROOT:
        raise HTTPException(status_code=403, detail="Access denied")
    return candidate


def _existing_path(path: Path) -> str | None:
    return str(path) if path.is_file() else None


def _find_source_image_path(chapter_dir: Path, page_id: str) -> str | None:
    original_dir = chapter_dir / ".original"
    if not original_dir.is_dir():
        return None

    match = re.match(r"^(\d+)", page_id)
    if match is None:
        return None

    page_number = int(match.group(1))
    if page_number <= 0:
        return None

    originals = sorted(
        [path for path in original_dir.iterdir() if path.is_file() and path.suffix.lower() in _IMAGE_EXTS],
        key=lambda path: path.name,
    )
    if page_number > len(originals):
        return None

    return str(originals[page_number - 1])


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        cfg = config.load()
        from pipeline.state import start_iopaint

        start_iopaint(preferred_port=cfg.get("iopaint_port", 8081))
    except Exception:
        logger.exception("iopaint startup failed")
    yield


app = FastAPI(title="Manga Translator Backend", lifespan=lifespan)
job_manager = JobManager()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "tauri://localhost", "http://tauri.localhost"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/meta")
def meta() -> dict[str, list[str]]:
    return {
        "providers": ["anthropic", "google", "openai"],
        "styles": list(STYLE_PROMPTS.keys()),
        "image_extensions": [".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"],
        "export_formats": ["ZIP", "CBZ"],
    }


@app.get("/api/settings", response_model=SettingsResponse)
def get_settings() -> dict:
    return config.load()


@app.put("/api/settings", response_model=SettingsResponse)
def save_settings(request: SaveSettingsRequest) -> dict:
    cfg = request.model_dump()
    config.save(cfg)
    return cfg


@app.post("/api/jobs/translate", response_model=TranslateJobResponse)
def start_translation_job(request: TranslateJobRequest) -> TranslateJobResponse:
    job = job_manager.create_job()
    thread = Thread(
        target=run_job,
        args=(job, request.folder_path, request.style, request.provider),
        daemon=True,
    )
    thread.start()
    return TranslateJobResponse(job_id=job.job_id)


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict[str, bool]:
    cancelled = job_manager.cancel_job(job_id)
    if not cancelled:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"cancelled": True}


@app.websocket("/ws/progress/{job_id}")
async def progress_ws(websocket: WebSocket, job_id: str) -> None:
    await websocket.accept()
    job = job_manager.get_job(job_id)
    if job is None:
        await websocket.send_json({"type": "failed", "job_id": job_id, "message": "Job not found", "progress": 0.0})
        await websocket.close()
        return

    try:
        while True:
            while not job.events.empty():
                event = job.events.get()
                await websocket.send_json(event.model_dump())

            if job.done and job.events.empty():
                await websocket.close()
                return

            await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        return


@app.post("/api/export", response_model=ExportResponse)
def export_result(request: ExportRequest) -> ExportResponse:
    try:
        archive_path = export_archive(request.folder_path, request.format)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ExportResponse(archive_path=str(archive_path))


@app.get("/api/files/image")
def image_file(path: str) -> FileResponse:
    image_path = _safe_path(path)
    return FileResponse(str(image_path))


@app.get("/api/pages/artifacts", response_model=PageArtifactsResponse)
def get_page_artifacts(folder_path: str, page_id: str) -> PageArtifactsResponse:
    chapter_dir = get_output_dir() / Path(folder_path).name
    return PageArtifactsResponse(
        page_id=page_id,
        source_image_path=_find_source_image_path(chapter_dir, page_id),
        metadata_path=_existing_path(chapter_dir / "metadata" / f"{page_id}.json"),
        detect_debug_path=_existing_path(chapter_dir / "debug" / f"{page_id}_detect.png"),
        mask_debug_path=_existing_path(chapter_dir / "debug" / f"{page_id}_mask.png"),
        clean_image_path=_existing_path(chapter_dir / "clean_pages" / f"{page_id}.png"),
        final_image_path=_existing_path(chapter_dir / "vi" / f"{page_id}.png"),
    )


@app.get("/api/files/download")
def download_file(path: str) -> FileResponse:
    file_path = _safe_path(path)
    return FileResponse(str(file_path), filename=file_path.name)
