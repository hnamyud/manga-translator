from __future__ import annotations

import asyncio
import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Thread

import cv2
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
    RegeneratePageRequest,
    SavePageMetadataRequest,
    SaveSettingsRequest,
    SettingsResponse,
    BubbleTranslation,
    TranslateJobRequest,
    TranslateJobResponse,
)
from pipeline import config
from pipeline.inpaint import make_region_mask, remove_text_regions
from pipeline.models import PageMetadata
from pipeline.render import render_regions
from pipeline.translate import STYLE_PROMPTS

logger = logging.getLogger(__name__)

_OUTPUT_ROOT = get_output_dir().resolve()
_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff")
_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class PageArtifactsResponse(BaseModel):
    page_id: str
    source_image_path: str | None = None
    metadata_path: str | None = None
    detect_debug_path: str | None = None
    mask_debug_path: str | None = None
    clean_image_path: str | None = None
    final_image_path: str | None = None


class RegeneratePageResponse(BaseModel):
    artifacts: PageArtifactsResponse
    bubbles: list[BubbleTranslation]


def _safe_path(path_str: str) -> Path:
    candidate = Path(path_str).resolve()
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    if _OUTPUT_ROOT not in candidate.parents and candidate != _OUTPUT_ROOT:
        raise HTTPException(status_code=403, detail="Access denied")
    return candidate


def _safe_segment(value: str, label: str) -> str:
    if not value or not _SAFE_SEGMENT_RE.fullmatch(value):
        raise HTTPException(status_code=400, detail=f"Invalid {label}")
    return value


def _ensure_within(base: Path, candidate: Path) -> Path:
    resolved_base = base.resolve()
    resolved_candidate = candidate.resolve()
    if resolved_candidate != resolved_base and resolved_base not in resolved_candidate.parents:
        raise HTTPException(status_code=403, detail="Access denied")
    return resolved_candidate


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


def _chapter_dir_for(folder_path: str) -> Path:
    return get_output_dir() / Path(folder_path).name


def _metadata_path(chapter_dir: Path, page_id: str) -> Path:
    safe_page_id = _safe_segment(page_id, "page_id")
    return _ensure_within(chapter_dir / "metadata", chapter_dir / "metadata" / f"{safe_page_id}.json")


def _read_page_metadata(chapter_dir: Path, page_id: str) -> PageMetadata:
    metadata_path = _metadata_path(chapter_dir, page_id)
    if not metadata_path.is_file():
        raise HTTPException(status_code=404, detail="Metadata not found")
    return PageMetadata.read_json(metadata_path)


def _translatable_regions(metadata: PageMetadata):
    return [
        region
        for region in metadata.regions
        if region.type != "sfx" and (region.source_text or "").strip()
    ]


def _bubble_payload(metadata: PageMetadata, target_lang: str) -> list[BubbleTranslation]:
    return [
        BubbleTranslation(
            id=region.numeric_id,
            text_jp=region.source_text or "",
            text_vi=region.translations.get(target_lang, ""),
        )
        for region in metadata.regions
    ]


def _page_artifacts(
    chapter_dir: Path,
    page_id: str,
    folder_path: str,
    target_lang: str = "vi",
) -> PageArtifactsResponse:
    safe_page_id = _safe_segment(page_id, "page_id")
    safe_target_lang = _safe_segment(target_lang, "target_lang")
    return PageArtifactsResponse(
        page_id=safe_page_id,
        source_image_path=_find_source_image_path(chapter_dir, safe_page_id),
        metadata_path=_existing_path(chapter_dir / "metadata" / f"{safe_page_id}.json"),
        detect_debug_path=_existing_path(chapter_dir / "debug" / f"{safe_page_id}_detect.png"),
        mask_debug_path=_existing_path(chapter_dir / "debug" / f"{safe_page_id}_mask.png"),
        clean_image_path=_existing_path(chapter_dir / "clean_pages" / f"{safe_page_id}.png"),
        final_image_path=_existing_path(chapter_dir / safe_target_lang / f"{safe_page_id}.png"),
    )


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
    chapter_dir = _chapter_dir_for(folder_path)
    return _page_artifacts(chapter_dir, page_id, folder_path)


@app.get("/api/pages/metadata")
def get_page_metadata(folder_path: str, page_id: str) -> dict:
    chapter_dir = _chapter_dir_for(folder_path)
    return _read_page_metadata(chapter_dir, page_id).to_dict()


@app.put("/api/pages/metadata")
def save_page_metadata(request: SavePageMetadataRequest) -> dict:
    chapter_dir = _chapter_dir_for(request.folder_path)
    existing = _read_page_metadata(chapter_dir, request.page_id)
    metadata = PageMetadata.from_dict(request.metadata)
    if metadata.page_id != request.page_id:
        raise HTTPException(status_code=400, detail="Metadata page_id mismatch")
    metadata.image_path = existing.image_path
    metadata.clean_image_path = existing.clean_image_path
    metadata_path = _metadata_path(chapter_dir, request.page_id)
    metadata.write_json(metadata_path)
    return metadata.to_dict()


@app.post("/api/pages/regenerate", response_model=RegeneratePageResponse)
def regenerate_page(request: RegeneratePageRequest) -> RegeneratePageResponse:
    chapter_dir = _chapter_dir_for(request.folder_path)
    page_id = _safe_segment(request.page_id, "page_id")
    target_lang = _safe_segment(request.target_lang, "target_lang")
    metadata = _read_page_metadata(chapter_dir, request.page_id)
    if metadata.page_id != page_id:
        raise HTTPException(status_code=400, detail="Metadata page_id mismatch")
    work_dir = chapter_dir / "work"
    clean_dir = chapter_dir / "clean_pages"
    source_path = _ensure_within(work_dir, Path(metadata.image_path))
    current_clean_path = _ensure_within(clean_dir, Path(metadata.clean_image_path))

    if request.translate_missing:
        from pipeline.phase_b import run_phase_b_for_page

        metadata.image_path = str(source_path)
        metadata.clean_image_path = str(current_clean_path)
        result = run_phase_b_for_page(
            metadata,
            chapter_dir,
            target_lang,
            request.style,
            request.provider,
        )
        return RegeneratePageResponse(
            artifacts=_page_artifacts(chapter_dir, page_id, request.folder_path, target_lang),
            bubbles=result.bubbles,
        )

    regions = _translatable_regions(metadata)
    source_image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
    if source_image is None:
        raise HTTPException(status_code=500, detail="Could not read source image")

    clean_image = remove_text_regions(source_path, regions)

    clean_path = clean_dir / f"{page_id}.png"
    _ensure_within(clean_dir, clean_path)
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(clean_path), clean_image):
        raise HTTPException(status_code=500, detail="Could not write clean image")

    debug_dir = chapter_dir / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    mask = make_region_mask(source_image, regions)
    if not cv2.imwrite(str(debug_dir / f"{page_id}_mask.png"), mask):
        raise HTTPException(status_code=500, detail="Could not write mask debug image")

    metadata.clean_image_path = str(clean_path)
    rendered = render_regions(clean_image, metadata.regions, target_lang)
    final_dir = chapter_dir / target_lang
    final_path = final_dir / f"{page_id}.png"
    _ensure_within(final_dir, final_path)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(final_path), rendered):
        raise HTTPException(status_code=500, detail="Could not write final image")

    metadata.write_json(_metadata_path(chapter_dir, page_id))
    return RegeneratePageResponse(
        artifacts=_page_artifacts(chapter_dir, page_id, request.folder_path, target_lang),
        bubbles=_bubble_payload(metadata, target_lang),
    )


@app.get("/api/files/download")
def download_file(path: str) -> FileResponse:
    file_path = _safe_path(path)
    return FileResponse(str(file_path), filename=file_path.name)
