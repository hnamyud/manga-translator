from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import io
import logging
import os
import re
import shutil
import tempfile
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Thread

import cv2
from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field

from backend.jobs import (
    JobManager,
    _manifest_phase_a_state,
    _read_page_manifest,
    _export_root_name,
    _manifest_export_entries,
    _manifest_page_entry,
    _natural_name_key,
    chapter_has_phase_a,
    chapter_phase_a_state,
    export_archive_with_summary,
    run_ocr_job,
)
from backend.jobs import get_output_dir
from backend.jobs import run_translation_job as run_job
from backend import folder_picker
from backend.projects import delete_project, list_projects, open_project, project_warning, record_render, rendered_path, resolve_project_dir, source_matches_saved_originals
from backend.schemas import (
    ChapterReviewQueueResponse,
    ChapterUsageResponse,
    ExportRequest,
    ExportResponse,
    InpaintMaskRequest,
    OcrRegionRequest,
    OcrRegionResponse,
    RegeneratePageRequest,
    RetranslateRegionRequest,
    RetranslateRegionResponse,
    ReviewQueueItem,
    RedetectPageRequest,
    SavePageMetadataRequest,
    SaveChapterContextRequest,
    SaveSettingsRequest,
    SettingsResponse,
    BubbleTranslation,
    OcrJobRequest,
    PageDiagnostics,
    TranslateJobRequest,
    TranslateJobResponse,
)
from pipeline import config
from pipeline.bubble_segmentation import make_bubble_mask
from pipeline.inpaint import make_region_mask, remove_text_regions
from pipeline.font_registry import (
    compatible_font_profiles,
    discover_fonts,
    font_missing_characters,
    refresh_discovered_fonts,
    resolve_font_profile,
)
from pipeline.languages import (
    SUPPORTED_TARGET_LANGUAGE_CODES,
    canonical_source_language,
    canonical_target_language,
    chapter_context_relative_path,
    target_language_payloads,
    validate_language_pair,
)
from pipeline.models import PageMetadata
from pipeline.chapter_context import ChapterContext
from pipeline.render import render_regions
from pipeline.translate import (
    STYLE_PROMPTS,
    approve_review_for_render,
    automatic_processing_enabled_for_target,
    effective_review_reasons_for_target,
    record_forced_review_override,
    revoke_review_approval,
    render_processing_enabled_for_target,
    resolve_forced_review_override,
)

logger = logging.getLogger(__name__)

_OUTPUT_ROOT = get_output_dir().resolve()
_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff")
_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class PageArtifactsResponse(BaseModel):
    page_id: str
    target_language: str = "vi"
    source_image_path: str | None = None
    metadata_path: str | None = None
    detect_debug_path: str | None = None
    bubble_mask_debug_path: str | None = None
    mask_debug_path: str | None = None
    clean_image_path: str | None = None
    final_image_path: str | None = None


class RegeneratePageResponse(BaseModel):
    artifacts: PageArtifactsResponse
    bubbles: list[BubbleTranslation]
    rendered_count: int = 0
    preserved_count: int = 0
    review_count: int = 0
    warnings: list[str] = Field(default_factory=list)
    diagnostics: PageDiagnostics | None = None


class TargetLanguagePreferenceRequest(BaseModel):
    target_lang: str


class FolderPickerRequest(BaseModel):
    current_path: str | None = None


class ProjectOpenRequest(BaseModel):
    folder_path: str = Field(min_length=1)


class FontMatchRequest(BaseModel):
    text: str = Field(max_length=10_000)
    role: str = "dialogue"
    current_font_id: str = ""


class RedetectPageResponse(BaseModel):
    artifacts: PageArtifactsResponse
    metadata: dict
    bubbles: list[BubbleTranslation]
    backup_path: str | None = None
    ready_count: int = 0
    review_count: int = 0
    preserved_count: int = 0
    warnings: list[str] = Field(default_factory=list)


class PhaseAChapterResponse(BaseModel):
    state: str = "none"
    pages: list[dict] = Field(default_factory=list)
    input_total: int = 0
    completed_inputs: int = 0
    backup_path: str | None = None
    warning: str | None = None


def _diagnostics_payload(value: object | None):
    if value is None:
        return None
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return model_dump()
    return value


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

    manifest_entry = _manifest_page_entry(chapter_dir, page_id)
    if manifest_entry is not None:
        source_filename = str(manifest_entry.get("source_filename") or "")
        if source_filename:
            manifest_source = _ensure_within(
                original_dir, original_dir / source_filename
            )
            if manifest_source.is_file() and manifest_source.suffix.lower() in _IMAGE_EXTS:
                return str(manifest_source)

    match = re.match(r"^(\d+)", page_id)
    if match is None:
        return None

    page_number = int(match.group(1))
    if page_number <= 0:
        return None

    originals = sorted(
        [path for path in original_dir.iterdir() if path.is_file() and path.suffix.lower() in _IMAGE_EXTS],
        key=lambda path: (_natural_name_key(path), path.name.casefold()),
    )
    if page_number > len(originals):
        return None

    return str(originals[page_number - 1])


def _chapter_dir_for(folder_path: str) -> Path:
    return resolve_project_dir(folder_path, get_output_dir())


def _chapter_key(folder_path: str) -> str:
    return str(_chapter_dir_for(folder_path).resolve())


def _chapter_busy_job(folder_path: str):
    return job_manager.chapter_job(_chapter_key(folder_path))


def _require_page_mutable(folder_path: str, page_id: str) -> None:
    """Allow live OCR edits only after the worker published that page."""

    active = _chapter_busy_job(folder_path)
    if active is None:
        return
    if active.job_kind == "ocr" and active.can_edit_page(page_id):
        return
    raise HTTPException(
        status_code=409,
        detail={"code": "chapter_busy", "message": "Chapter đang được xử lý; hãy chờ trang này hoàn tất."},
    )


def _language_pair_or_422(source_lang: object, target_lang: object) -> tuple[str, str]:
    try:
        return validate_language_pair(source_lang, target_lang)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _target_language_or_422(target_lang: object) -> str:
    try:
        return canonical_target_language(target_lang)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _chapter_context_path(
    chapter_dir: Path, source_lang: str, target_lang: str
) -> Path:
    relative = chapter_context_relative_path(source_lang, target_lang)
    return _ensure_within(chapter_dir, chapter_dir / relative)


def _load_chapter_context_for_pair(
    chapter_dir: Path, source_lang: str, target_lang: str
) -> tuple[ChapterContext, Path]:
    """Load a pair context, falling back to an exactly matching legacy file."""

    source_lang, target_lang = _language_pair_or_422(source_lang, target_lang)
    context_path = _chapter_context_path(chapter_dir, source_lang, target_lang)
    if context_path.is_file():
        context = ChapterContext.read_json(context_path)
        if (
            context.source_language != source_lang
            or context.target_language != target_lang
        ):
            raise ValueError(
                "chapter context language pair does not match its pair-specific path"
            )
        return context, context_path

    legacy_path = _ensure_within(chapter_dir, chapter_dir / "chapter_context.json")
    if legacy_path.is_file():
        legacy = ChapterContext.read_json(legacy_path)
        if (
            legacy.source_language == source_lang
            and legacy.target_language == target_lang
        ):
            return legacy, context_path

    return (
        ChapterContext(
            source_language=source_lang,
            target_language=target_lang,
        ),
        context_path,
    )


def _metadata_path(chapter_dir: Path, page_id: str) -> Path:
    safe_page_id = _safe_segment(page_id, "page_id")
    return _ensure_within(chapter_dir / "metadata", chapter_dir / "metadata" / f"{safe_page_id}.json")


def _adjacent_metadata(
    chapter_dir: Path, page_id: str
) -> tuple[PageMetadata | None, PageMetadata | None]:
    metadata_dir = chapter_dir / "metadata"
    pages: list[PageMetadata] = []
    if metadata_dir.is_dir():
        try:
            manifest_entries = _manifest_export_entries(chapter_dir)
        except ValueError:
            # Never let a malformed manifest reintroduce stale metadata into
            # a translation context window.
            manifest_entries = []
        metadata_paths = (
            [
                metadata_dir / f"{entry['page_id']}.json"
                for entry in manifest_entries
            ]
            if manifest_entries is not None
            else sorted(
                metadata_dir.glob("*.json"),
                key=lambda item: (_natural_name_key(item), item.name.casefold()),
            )
        )
        for path in metadata_paths:
            try:
                pages.append(PageMetadata.read_json(path))
            except (OSError, TypeError, ValueError):
                continue
    index = next((i for i, page in enumerate(pages) if page.page_id == page_id), None)
    if index is None:
        return None, None
    return (
        pages[index - 1] if index > 0 else None,
        pages[index + 1] if index + 1 < len(pages) else None,
    )


def _chapter_metadata_pages(chapter_dir: Path) -> list[PageMetadata]:
    """Load ordered metadata safely for scene context and checkpoint invalidation."""
    metadata_dir = chapter_dir / "metadata"
    if not metadata_dir.is_dir():
        return []
    try:
        manifest_entries = _manifest_export_entries(chapter_dir)
    except ValueError:
        manifest_entries = []
    paths = (
        [metadata_dir / f"{entry['page_id']}.json" for entry in manifest_entries]
        if manifest_entries is not None
        else sorted(metadata_dir.glob("*.json"), key=lambda item: (_natural_name_key(item), item.name.casefold()))
    )
    pages: list[PageMetadata] = []
    for path in paths:
        try:
            pages.append(PageMetadata.read_json(path))
        except (OSError, TypeError, ValueError):
            continue
    return pages


def _read_page_metadata(chapter_dir: Path, page_id: str) -> PageMetadata:
    metadata_path = _metadata_path(chapter_dir, page_id)
    if not metadata_path.is_file():
        raise HTTPException(status_code=404, detail="Metadata not found")
    return PageMetadata.read_json(metadata_path)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_current_metadata(metadata: PageMetadata, source_path: Path) -> None:
    """Reject unsafe regeneration before any output file can be changed."""
    if metadata.schema_version != 2:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "redetect_required",
                "reason": "metadata_v1",
                "message": "Metadata v1 cannot be regenerated safely; run detection again.",
            },
        )
    if not source_path.is_file():
        raise HTTPException(status_code=404, detail="Source work image not found")
    source = cv2.imread(str(source_path), cv2.IMREAD_UNCHANGED)
    expected_size = (metadata.image_width, metadata.image_height)
    actual_size = None if source is None else (int(source.shape[1]), int(source.shape[0]))
    digest_matches = bool(metadata.source_sha256) and _file_sha256(source_path) == metadata.source_sha256
    if source is None or actual_size != expected_size or not digest_matches:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "redetect_required",
                "reason": "source_changed",
                "message": "Source identity no longer matches metadata; run detection again.",
            },
        )


def _translatable_regions(metadata: PageMetadata):
    return [
        region
        for region in metadata.regions
        if region.automatic_processing_enabled and (region.source_text or "").strip()
    ]


def _bubble_payload(
    metadata: PageMetadata,
    target_lang: str,
    source_lang: str = "ja",
) -> list[BubbleTranslation]:
    return [
        BubbleTranslation(
            id=region.numeric_id,
            source_text=region.source_text or "",
            translated_text=region.translations.get(target_lang, ""),
            source_language=source_lang,
            target_language=target_lang,
        )
        for region in metadata.regions
    ]


def _renderable_regions(
    metadata: PageMetadata,
    target_lang: str,
    focus_region_ids: set[str] | None = None,
):
    return [
        region
        for region in metadata.regions
        if (focus_region_ids is None or str(region.id) in focus_region_ids)
        and render_processing_enabled_for_target(region, target_lang)
        and (region.source_text or "").strip()
        and (region.translations.get(target_lang) or "").strip()
    ]


def _review_override_regions(
    metadata: PageMetadata,
    target_lang: str,
    requested_ids: set[str],
):
    """Validate and return regions explicitly approved for warning bypass."""

    if not requested_ids:
        return [], {}

    selected = []
    reasons_by_id: dict[str, set[str]] = {}
    rejected: dict[str, list[str]] = {}
    for region in metadata.regions:
        region_id = str(region.id)
        if region_id not in requested_ids:
            continue

        reasons = effective_review_reasons_for_target(region, target_lang)
        structurally_renderable = (
            region.type != "sfx"
            and bool(region.text_boxes)
            and bool((region.source_text or "").strip())
            and bool((region.translations.get(target_lang) or "").strip())
        )
        if not structurally_renderable:
            rejected[region_id] = ["not_renderable"]
            continue

        selected.append(region)
        reasons_by_id[region_id] = set(reasons)

    if rejected:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "review_override_not_allowed",
                "regions": rejected,
            },
        )
    return selected, reasons_by_id


def _processing_summary(metadata: PageMetadata, target_lang: str) -> tuple[int, int, int, list[str]]:
    renderable = _renderable_regions(metadata, target_lang)
    statuses = [str((region.render or {}).get("status") or "") for region in renderable]
    diagnosed = any(
        status in {"rendered", "layout_unfit", "font_unavailable"}
        for status in statuses
    )
    rendered_count = (
        sum(status == "rendered" for status in statuses)
        if diagnosed
        else len(renderable)
    )
    review_count = sum(
        bool(effective_review_reasons_for_target(region, target_lang))
        or (
            region.processing_state == "review"
            and not region.review_reasons
        )
        for region in metadata.regions
    )
    preserved_count = max(0, len(metadata.regions) - rendered_count)
    untranslated_count = sum(
        1
        for region in metadata.regions
        if automatic_processing_enabled_for_target(region, target_lang)
        and region.type != "sfx"
        and bool((region.source_text or "").strip())
        and not bool((region.translations.get(target_lang) or "").strip())
    )
    warnings: list[str] = []
    if review_count:
        warnings.append(
            f"{review_count} vùng đang chờ review; nội dung gốc được giữ nguyên tại các vùng này."
        )
    if untranslated_count:
        warnings.append(
            f"{untranslated_count} vùng chưa có bản dịch; nội dung gốc được giữ nguyên tại các vùng này."
        )
    return rendered_count, preserved_count, review_count, warnings


def _inpaint_image(result):
    """Accept the historical ndarray and the transactional InpaintResult API."""

    image = getattr(result, "image", result)
    if not hasattr(image, "shape"):
        raise ValueError("Inpaint did not return an image")
    return image


def _remove_prefiltered_text_regions(
    source_path: Path,
    regions,
    *,
    force_region_ids: set[str] | None = None,
):
    """Use the target-aware prefiltered path while retaining adapter support."""

    try:
        parameters = inspect.signature(remove_text_regions).parameters
    except (TypeError, ValueError):
        parameters = {}
    kwargs = {}
    if "include_inactive" in parameters:
        kwargs["include_inactive"] = True
    if (
        force_region_ids
        and "ignore_review_warnings" in parameters
        and "force_region_ids" in parameters
    ):
        kwargs["ignore_review_warnings"] = True
        kwargs["force_region_ids"] = force_region_ids
    return remove_text_regions(source_path, regions, **kwargs)


def _safe_render_base(
    source_image,
    clean_image,
    metadata: PageMetadata,
    target_lang: str,
    focus_region_ids: set[str] | None = None,
):
    renderable = _renderable_regions(metadata, target_lang, focus_region_ids)
    if not renderable:
        return source_image.copy(), renderable, None
    renderable_ids = {region.id for region in renderable}
    preserved = [
        region
        for region in metadata.regions
        if region.id not in renderable_ids
    ]
    committed_mask = make_region_mask(
        source_image,
        renderable,
        pad=6,
        include_inactive=True,
    )
    preserved_mask = None
    if preserved:
        protective_regions = copy.deepcopy(preserved)
        for region in protective_regions:
            region.processing_state = "ready"
            region.type = "dialogue"
            region.source_text = region.source_text or "__preserve__"
        preserved_mask = make_region_mask(source_image.shape, protective_regions, pad=6)
        committed_mask[preserved_mask > 0] = 0
    base = source_image.copy()
    base[committed_mask > 0] = clean_image[committed_mask > 0]
    return base, renderable, preserved_mask


def _render_with_obstacles(
    image, regions, target_lang: str, all_regions, *, allow_smaller_font: bool = False,
):
    try:
        render_parameters = inspect.signature(render_regions).parameters
    except (TypeError, ValueError):
        render_parameters = {}
    render_kwargs = {}
    if "obstacle_regions" in render_parameters:
        render_kwargs["obstacle_regions"] = all_regions
    if "allow_smaller_font" in render_parameters:
        render_kwargs["allow_smaller_font"] = allow_smaller_font
    return render_regions(image, regions, target_lang, **render_kwargs)


def _successful_render_regions(regions):
    statuses = [str((region.render or {}).get("status") or "") for region in regions]
    diagnosed = any(
        status in {"rendered", "layout_unfit", "font_unavailable"}
        for status in statuses
    )
    if not diagnosed:
        return list(regions), False
    return [region for region, status in zip(regions, statuses) if status == "rendered"], True


def _commit_staged_files(replacements: list[tuple[Path, Path]], rollback_dir: Path) -> None:
    """Replace a set of files with rollback if a later replacement fails."""

    rollback_dir.mkdir(parents=True, exist_ok=True)
    committed: list[tuple[Path, Path | None]] = []
    try:
        for index, (staged, target) in enumerate(replacements):
            if not staged.is_file():
                raise FileNotFoundError(f"Missing staged artifact: {staged}")
            target.parent.mkdir(parents=True, exist_ok=True)
            rollback_path: Path | None = None
            if target.is_file():
                rollback_path = rollback_dir / f"{index:03d}-{target.name}"
                shutil.copy2(target, rollback_path)
            os.replace(staged, target)
            committed.append((target, rollback_path))
    except Exception:
        for target, rollback_path in reversed(committed):
            try:
                if rollback_path is None:
                    target.unlink(missing_ok=True)
                else:
                    os.replace(rollback_path, target)
            except OSError:
                logger.exception("Could not roll back redetect artifact %s", target)
        raise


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
        target_language=safe_target_lang,
        source_image_path=_find_source_image_path(chapter_dir, safe_page_id),
        metadata_path=_existing_path(chapter_dir / "metadata" / f"{safe_page_id}.json"),
        detect_debug_path=_existing_path(chapter_dir / "debug" / f"{safe_page_id}_detect.png"),
        bubble_mask_debug_path=_existing_path(chapter_dir / "debug" / f"{safe_page_id}_bubble_mask.png"),
        mask_debug_path=_existing_path(chapter_dir / "debug" / f"{safe_page_id}_mask.png"),
        clean_image_path=_existing_path(chapter_dir / "clean_pages" / f"{safe_page_id}.png"),
        final_image_path=_existing_path(chapter_dir / safe_target_lang / f"{safe_page_id}.png"),
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        cfg = config.load()
        inpaint_engine = str((cfg.get("inpaint") or {}).get("engine", "iopaint_lama"))
        if inpaint_engine != "aot":
            from pipeline.state import start_iopaint_background

            start_iopaint_background(preferred_port=cfg.get("iopaint_port", 8081))
    except Exception:
        logger.exception("iopaint startup failed")
    yield


app = FastAPI(title="Manga Translator Backend", lifespan=lifespan)
job_manager = JobManager()

FRONTEND_ORIGIN = os.getenv("MANGA_FRONTEND_ORIGIN", "http://localhost:3000")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_ORIGIN],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/projects")
def projects_list() -> dict[str, list[dict]]:
    return {"projects": list_projects(get_output_dir())}


@app.post("/api/projects/open")
def projects_open(selection: ProjectOpenRequest) -> dict:
    try:
        return open_project(selection.folder_path, get_output_dir())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.delete("/api/projects/{project_id}")
def projects_delete(project_id: str) -> dict[str, str]:
    try:
        delete_project(
            project_id, get_output_dir(),
            deletion_guard=lambda directory: job_manager.idle_chapter(str(directory.resolve())),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except OSError as exc:
        logger.exception("Project deletion failed: %s", project_id)
        raise HTTPException(status_code=500, detail="Không thể xóa toàn bộ output. Đóng các file đang mở rồi thử lại.") from exc
    return {"deleted": project_id}


@app.post("/api/system/pick-folder")
def pick_folder(request: Request, selection: FolderPickerRequest | None = Body(default=None)) -> dict[str, str | None]:
    if (
        request.headers.get("origin") != FRONTEND_ORIGIN
        or request.headers.get("x-manga-ui") != "1"
    ):
        raise HTTPException(status_code=403, detail="Local UI required")
    try:
        return {"path": folder_picker.pick_folder(selection.current_path) if selection else folder_picker.pick_folder()}
    except folder_picker.FolderPickerBusy as exc:
        raise HTTPException(status_code=409, detail="Folder dialog is already open") from exc
    except folder_picker.FolderPickerUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/meta")
def meta() -> dict[str, list[str]]:
    return {
        "providers": ["anthropic", "google", "openai"],
        "styles": list(STYLE_PROMPTS.keys()),
        "image_extensions": [".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"],
        "export_formats": ["ZIP", "CBZ", "PDF"],
    }


@app.get("/api/settings", response_model=SettingsResponse)
def get_settings(fast: bool = False) -> dict:
    cfg = config.load()
    if cfg.get("ui_language") not in {"vi", "en"}:
        cfg["ui_language"] = "vi"
    try:
        cfg["default_target_language"] = canonical_target_language(
            cfg.get("default_target_language", "vi")
        )
    except ValueError:
        cfg["default_target_language"] = "vi"
    rendering = cfg.setdefault("rendering", {})
    if fast:
        return cfg
    dialogue = resolve_font_profile(str(rendering.get("dialogue_font_id") or ""), role="dialogue")
    narration = resolve_font_profile(str(rendering.get("narration_font_id") or ""), role="narration")
    if not rendering.get("dialogue_font_id") and dialogue is not None:
        rendering["dialogue_font_id"] = dialogue.id
    if not rendering.get("narration_font_id") and narration is not None:
        rendering["narration_font_id"] = narration.id
    return cfg


@app.put("/api/settings", response_model=SettingsResponse)
def save_settings(request: SaveSettingsRequest) -> dict:
    cfg = request.model_dump()
    context_settings = cfg.setdefault("context", {})
    for key in ("scene_persona_enabled", "rolling_state_enabled"):
        context_settings[key] = bool(context_settings.get(key, True))
    qa_settings = cfg.setdefault("semantic_qa", {})
    if qa_settings.get("mode", "risk_only") not in {"off", "risk_only", "all"}:
        raise HTTPException(status_code=422, detail="semantic_qa.mode must be off, risk_only or all")
    qa_settings["fail_closed"] = bool(qa_settings.get("fail_closed", True))
    try:
        qa_settings["sample_rate"] = min(1.0, max(0.0, float(qa_settings.get("sample_rate", 0.05))))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="semantic_qa.sample_rate must be numeric") from exc
    rendering = cfg.setdefault("rendering", {})
    available_ids = {font.id for font in discover_fonts()}
    for field_name in ("dialogue_font_id", "narration_font_id"):
        font_id = str(rendering.get(field_name) or "")
        if font_id and font_id not in available_ids:
            raise HTTPException(status_code=422, detail=f"Unknown or unavailable font_id: {font_id}")
    if rendering.get("case_mode", "preserve") not in {"preserve", "uppercase", "lowercase"}:
        raise HTTPException(status_code=422, detail="case_mode must be preserve, uppercase or lowercase")
    config.save(cfg)
    return cfg


@app.patch(
    "/api/settings/default-target-language",
    response_model=SettingsResponse,
)
def save_default_target_language(
    request: TargetLanguagePreferenceRequest,
) -> dict:
    """Persist only the target preference without overwriting newer settings."""

    target_lang = _target_language_or_422(request.target_lang)
    cfg = config.load()
    cfg["default_target_language"] = target_lang
    config.save(cfg)
    return get_settings()


@app.get("/api/fonts")
def get_fonts() -> dict:
    fonts = list(refresh_discovered_fonts())
    dialogue = resolve_font_profile(role="dialogue")
    narration = resolve_font_profile(role="narration")
    return {
        "fonts": [font.public_dict() for font in fonts],
        "recommended_dialogue_font_id": None if dialogue is None else dialogue.id,
        "recommended_narration_font_id": None if narration is None else narration.id,
        "accepted_extensions": [".ttf", ".otf"],
        "user_font_directory": str(config.get_data_dir() / "fonts"),
    }


@app.post("/api/fonts/match")
def match_font(request: FontMatchRequest) -> dict:
    """Find registry fonts that can render every non-space character in text."""

    role = request.role.strip().lower()
    if role not in {"dialogue", "narration"}:
        raise HTTPException(status_code=422, detail="role must be dialogue or narration")
    # Fonts are installed by copying files into the app-data directory. Refresh
    # only when that inventory changed so retries stay fast.
    refresh_discovered_fonts()

    configured_id = request.current_font_id.strip()
    if not configured_id:
        rendering = config.load().get("rendering", {})
        if isinstance(rendering, dict):
            configured_id = str(rendering.get(f"{role}_font_id") or "")

    current = resolve_font_profile(configured_id, role=role)
    required = "".join(
        dict.fromkeys(char for char in request.text if not char.isspace())
    )
    missing = (
        tuple(required)
        if current is None
        else font_missing_characters(current.path, required)
    )
    matches = compatible_font_profiles(required, role=role)
    if current is not None and not missing:
        recommended = current
    else:
        recommended = next(
            (profile for profile in matches if current is None or profile.id != current.id),
            matches[0] if matches else None,
        )
    return {
        "current_font_id": configured_id or (None if current is None else current.id),
        "missing_glyphs": list(missing),
        "fonts": [profile.public_dict() for profile in matches],
        "recommended_font_id": None if recommended is None else recommended.id,
    }


def _active_font_support(target_lang: str, cfg: dict | None = None) -> dict[str, object]:
    cfg = cfg or config.load()
    rendering = cfg.get("rendering", {})
    if not isinstance(rendering, dict):
        rendering = {}
    dialogue = resolve_font_profile(
        str(rendering.get("dialogue_font_id") or ""), role="dialogue"
    )
    narration = resolve_font_profile(
        str(rendering.get("narration_font_id") or ""), role="narration"
    )
    dialogue_supported = bool(
        dialogue is not None and dialogue.supports_target_language(target_lang)
    )
    narration_supported = bool(
        narration is not None and narration.supports_target_language(target_lang)
    )
    return {
        "dialogue": dialogue_supported,
        "narration": narration_supported,
        "ready": dialogue_supported and narration_supported,
        "dialogue_font_id": None if dialogue is None else dialogue.id,
        "narration_font_id": None if narration is None else narration.id,
    }


@app.get("/api/languages")
def get_languages() -> dict:
    cfg = config.load()
    try:
        default_target = canonical_target_language(
            cfg.get("default_target_language", "vi")
        )
    except ValueError:
        default_target = "vi"

    entries: list[dict] = []
    for payload in target_language_payloads():
        code = str(payload["code"])
        entries.append(
            {
                **payload,
                "font_support": _active_font_support(code, cfg),
            }
        )
    return {
        "target_languages": entries,
        "default_target_language": default_target,
    }


@app.get("/api/fonts/{font_id}/preview")
def preview_font(font_id: str) -> Response:
    profile = next((font for font in discover_fonts() if font.id == font_id), None)
    if profile is None:
        raise HTTPException(status_code=404, detail="Font not found")
    canvas = Image.new("RGB", (960, 180), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype(str(profile.path), 42)
        small = ImageFont.truetype(str(profile.path), 24)
    except OSError as exc:
        raise HTTPException(status_code=422, detail="Font cannot be rendered") from exc
    draw.text((28, 25), "Tâu Bệ Hạ — Người bảo vệ của trẫm đâu?!", font=font, fill="black")
    draw.text((28, 108), f"{profile.family} · {profile.style} · Ắ Ề Ỗ Ự Ỵ", font=small, fill=(75, 75, 75))
    output = io.BytesIO()
    canvas.save(output, format="PNG", optimize=True)
    return Response(
        content=output.getvalue(),
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


@app.get("/api/chapters/context")
def get_chapter_context(
    folder_path: str,
    source_lang: str = "ja",
    target_lang: str = "vi",
) -> dict:
    chapter_dir = _chapter_dir_for(folder_path)
    source_lang, target_lang = _language_pair_or_422(source_lang, target_lang)
    try:
        context, _context_path = _load_chapter_context_for_pair(
            chapter_dir, source_lang, target_lang
        )
    except (OSError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid chapter context: {exc}") from exc
    return {**context.to_dict(), "context_hash": context.context_hash}


@app.put("/api/chapters/context")
def save_chapter_context(request: SaveChapterContextRequest) -> dict:
    chapter_dir = _chapter_dir_for(request.folder_path)
    try:
        payload = dict(request.context)
        source_lang = request.source_lang or canonical_source_language(
            payload.get("source_language", "ja")
        )
        target_lang = request.target_lang or canonical_target_language(
            payload.get("target_language", "vi")
        )
        source_lang, target_lang = validate_language_pair(source_lang, target_lang)

        payload_source = canonical_source_language(
            payload.get("source_language", source_lang)
        )
        payload_target = canonical_target_language(
            payload.get("target_language", target_lang)
        )
        if (payload_source, payload_target) != (source_lang, target_lang):
            raise ValueError("context language pair does not match request language pair")
        payload["source_language"] = source_lang
        payload["target_language"] = target_lang
        context = ChapterContext.from_dict(payload)
        context.resolve_term_drift()

        existing, context_path = _load_chapter_context_for_pair(
            chapter_dir, source_lang, target_lang
        )
        if (
            request.base_context_hash
            and request.base_context_hash != existing.context_hash
        ):
            raise HTTPException(
                status_code=409,
                detail="Chapter context changed in another editor; reload before saving.",
            )
        legacy_path = _ensure_within(
            chapter_dir, chapter_dir / "chapter_context.json"
        )
        legacy_matches = False
        if legacy_path.is_file():
            legacy = ChapterContext.read_json(legacy_path)
            legacy_matches = (
                legacy.source_language == source_lang
                and legacy.target_language == target_lang
            )
        has_existing = context_path.is_file() or legacy_matches
        if has_existing:
            before = existing.to_dict()
            after = context.to_dict()
            before.pop("glossary_version", None)
            after.pop("glossary_version", None)
            if before != after:
                semantic_before = dict(before)
                semantic_after = dict(after)
                semantic_before.pop("rolling_checkpoints", None)
                semantic_after.pop("rolling_checkpoints", None)
                if semantic_before != semantic_after:
                    context.mark_downstream_checkpoints_stale(
                        checkpoint_id.split(":", 1)[0]
                        for checkpoint_id in existing.rolling_checkpoints
                    )
                context.glossary_version = max(
                    context.glossary_version,
                    existing.glossary_version + 1,
                )
        context.write_json(context_path)
    except (OSError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid chapter context: {exc}") from exc
    return {**context.to_dict(), "context_hash": context.context_hash}


@app.get("/api/chapters/phase-a", response_model=PhaseAChapterResponse)
def get_phase_a_chapter(folder_path: str, target_lang: str = "vi") -> PhaseAChapterResponse:
    chapter_dir = _chapter_dir_for(folder_path)
    target_lang = _target_language_or_422(target_lang)
    warning = project_warning(chapter_dir)
    manifest = _read_page_manifest(chapter_dir)
    legacy_metadata = sorted((chapter_dir / "metadata").glob("*.json")) if manifest is None else []
    if manifest is None and not legacy_metadata:
        return PhaseAChapterResponse(warning=warning)
    if not source_matches_saved_originals(folder_path, chapter_dir):
        return PhaseAChapterResponse(state="partial", warning="Ảnh nguồn đã thay đổi so với project; chạy lại Phase A trước khi dùng bản render cũ.")
    state = chapter_phase_a_state(chapter_dir)
    active = _chapter_busy_job(folder_path)
    if state == "running" and (active is None or active.job_kind != "ocr"):
        state = "partial"
    entries = manifest.get("pages") if manifest is not None else [
        {"page_id": path.stem, "output_name": f"{path.stem}.png"}
        for path in legacy_metadata
    ]
    pages: list[dict] = []
    if isinstance(entries, list):
        for index, entry in enumerate(entries, start=1):
            if not isinstance(entry, dict):
                continue
            page_id = str(entry.get("page_id") or "")
            if not page_id:
                continue
            try:
                metadata = _read_page_metadata(chapter_dir, page_id)
            except HTTPException:
                state = "partial"
                continue
            clean_path = Path(metadata.clean_image_path)
            final_path = rendered_path(chapter_dir, page_id, target_lang)
            preview_path = final_path if final_path is not None else clean_path
            pages.append(
                {
                    "page": index,
                    "name": str(entry.get("output_name") or f"{page_id}.png"),
                    "page_id": page_id,
                    "source_image_path": _find_source_image_path(chapter_dir, page_id),
                    "image_path": str(final_path) if final_path is not None else (str(clean_path) if clean_path.is_file() else None),
                    "preview_kind": "rendered" if final_path is not None else "clean",
                    "preview_revision": str(preview_path.stat().st_mtime_ns) if preview_path.is_file() else None,
                    "bubbles": [bubble.model_dump() for bubble in _bubble_payload(metadata, target_lang)],
                    "status": "done",
                    "target_language": target_lang,
                }
            )
    return PhaseAChapterResponse(
        state=state,
        pages=pages,
        input_total=int(manifest.get("input_total") or len(pages)) if manifest is not None else len(pages),
        completed_inputs=int(manifest.get("completed_inputs") or len(pages)) if manifest is not None else len(pages),
        backup_path=(str(manifest.get("backup_path") or "") or None) if manifest is not None else None,
        warning=warning,
    )


def _run_locked_job(job, runner, *args) -> None:
    try:
        runner(job, *args)
    finally:
        job_manager.release_chapter(job)


@app.post("/api/jobs/ocr", response_model=TranslateJobResponse)
def start_ocr_job(request: OcrJobRequest) -> TranslateJobResponse:
    chapter_dir = _chapter_dir_for(request.folder_path)
    if _chapter_busy_job(request.folder_path) is not None:
        raise HTTPException(status_code=409, detail={"code": "chapter_busy"})
    if chapter_has_phase_a(chapter_dir) and not request.replace_existing:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "phase_a_exists",
                "state": chapter_phase_a_state(chapter_dir),
                "message": "Chapter đã có dữ liệu Phase A. Xác nhận chạy lại để sao lưu và thay thế.",
            },
        )
    job = job_manager.create_job(chapter_key=_chapter_key(request.folder_path), job_kind="ocr")
    if not job_manager.reserve_chapter(_chapter_key(request.folder_path), job):
        raise HTTPException(status_code=409, detail={"code": "chapter_busy"})
    thread = Thread(
        target=_run_locked_job,
        args=(
            job,
            run_ocr_job,
            request.folder_path,
            request.source_lang,
            request.reading_direction,
            request.target_lang,
            request.ignore_review_warnings,
            request.replace_existing,
            {str(region_id) for region_id in request.focus_region_ids}
            if request.focus_region_ids
            else None,
        ),
        daemon=True,
    )
    thread.start()
    return TranslateJobResponse(job_id=job.job_id)


@app.post("/api/jobs/translate", response_model=TranslateJobResponse)
def start_translation_job(request: TranslateJobRequest) -> TranslateJobResponse:
    font_support = _active_font_support(request.target_lang)
    if not font_support["ready"]:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "font_unavailable",
                "target_language": request.target_lang,
                "font_support": font_support,
            },
        )
    job = job_manager.create_job(chapter_key=_chapter_key(request.folder_path), job_kind="translate")
    if not job_manager.reserve_chapter(_chapter_key(request.folder_path), job):
        raise HTTPException(status_code=409, detail={"code": "chapter_busy"})
    thread = Thread(
        target=_run_locked_job,
        args=(
            job,
            run_job,
            request.folder_path,
            request.style,
            request.provider,
            request.source_lang,
            request.reading_direction,
            request.target_lang,
            request.ignore_review_warnings,
            {str(region_id) for region_id in request.focus_region_ids}
            if request.focus_region_ids
            else None,
        ),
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
        export_kwargs: dict[str, object] = {}
        params = inspect.signature(export_archive_with_summary).parameters
        if "image_format" in params:
            export_kwargs["image_format"] = request.image_format
        if "image_quality" in params:
            export_kwargs["image_quality"] = request.image_quality
        result = export_archive_with_summary(
            request.folder_path,
            request.format,
            request.target_lang,
            **export_kwargs,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ExportResponse(
        archive_path=str(result.archive_path),
        rendered_count=result.rendered_count,
        preserved_count=result.preserved_count,
        review_count=result.review_count,
        warnings=list(result.warnings),
    )


@app.get("/api/files/image")
def image_file(path: str) -> FileResponse:
    image_path = _safe_path(path)
    return FileResponse(str(image_path))


@app.get("/api/pages/artifacts", response_model=PageArtifactsResponse)
def get_page_artifacts(
    folder_path: str, page_id: str, target_lang: str = "vi"
) -> PageArtifactsResponse:
    chapter_dir = _chapter_dir_for(folder_path)
    target_lang = _target_language_or_422(target_lang)
    return _page_artifacts(chapter_dir, page_id, folder_path, target_lang)


@app.get("/api/pages/metadata")
def get_page_metadata(folder_path: str, page_id: str) -> dict:
    chapter_dir = _chapter_dir_for(folder_path)
    return _read_page_metadata(chapter_dir, page_id).to_dict()


@app.put("/api/pages/metadata")
def save_page_metadata(request: SavePageMetadataRequest) -> dict:
    chapter_dir = _chapter_dir_for(request.folder_path)
    _require_page_mutable(request.folder_path, request.page_id)
    existing = _read_page_metadata(chapter_dir, request.page_id)
    payload = copy.deepcopy(request.metadata)
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Metadata must be an object")
    existing_regions = {region.id: region for region in existing.regions}
    raw_regions = payload.get("regions", ())
    if not isinstance(raw_regions, list):
        raise HTTPException(status_code=400, detail="Metadata regions must be an array")
    for raw_region in raw_regions:
        if not isinstance(raw_region, dict):
            raise HTTPException(status_code=400, detail="Region must be an object")
        region_id = str(raw_region.get("id", ""))
        prior = existing_regions.get(region_id)
        raw_render = dict(raw_region.get("render") or {})
        approved_targets = (
            (prior.render or {}).get("manual_review_approved_targets", ())
            if prior is not None else ()
        )
        if approved_targets:
            raw_render["manual_review_approved_targets"] = list(approved_targets)
        else:
            raw_render.pop("manual_review_approved_targets", None)
        raw_region["render"] = raw_render
        if prior is None:
            if raw_region.get("geometry_mask") is not None or raw_region.get("render_mask") is not None:
                raise HTTPException(status_code=400, detail="New regions cannot define server-owned masks")
            reasons = list(raw_region.get("review_reasons") or ())
            if "mask_incomplete" not in reasons:
                reasons.append("mask_incomplete")
            raw_region["review_reasons"] = reasons
            raw_region["processing_state"] = "review"
            continue
        prior_dict = prior.to_dict()
        for mask_field in ("geometry_mask", "render_mask"):
            if mask_field not in raw_region:
                raw_region[mask_field] = prior_dict[mask_field]
            elif raw_region[mask_field] != prior_dict[mask_field]:
                raise HTTPException(
                    status_code=400,
                    detail=f"{mask_field} is server-owned and cannot be modified",
                )

    # Source identity, dimensions and paths are server-owned as well.
    payload["schema_version"] = existing.schema_version
    payload["image_width"] = existing.image_width
    payload["image_height"] = existing.image_height
    payload["source_sha256"] = existing.source_sha256
    payload["image_path"] = existing.image_path
    payload["clean_image_path"] = existing.clean_image_path
    metadata = PageMetadata.from_dict(payload)
    for region in metadata.regions:
        prior = existing_regions.get(region.id)
        if prior is None:
            continue
        for target in set(prior.translations) | set(region.translations):
            if prior.translations.get(target) != region.translations.get(target):
                revoke_review_approval(region, target)
                region.translation_segments.pop(target, None)
                region.translation_diagnostics.pop(target, None)
                if not any(
                    diagnostic.get("status") == "translation_invalid"
                    for diagnostic in region.translation_diagnostics.values()
                ):
                    region.remove_review_reason("translation_invalid")
                render = dict(region.render or {})
                render["status"] = "pending_render"
                render.pop("reject_reason", None)
                region.render = render
    if metadata.page_id != request.page_id:
        raise HTTPException(status_code=400, detail="Metadata page_id mismatch")
    metadata_path = _metadata_path(chapter_dir, request.page_id)
    metadata.write_json(metadata_path)
    return metadata.to_dict()


def _run_redetect_phase_a(
    source_path: Path,
    staging_chapter: Path,
    page_index: int,
    source_lang: str,
    reading_direction: str,
) -> list[PageMetadata]:
    from pipeline.phase_a import run_phase_a_for_image

    return run_phase_a_for_image(
        source_path,
        staging_chapter,
        page_index,
        source_lang=source_lang,
        reading_direction=reading_direction,
    )


@app.post("/api/pages/redetect", response_model=RedetectPageResponse)
def redetect_page(request: RedetectPageRequest) -> RedetectPageResponse:
    chapter_dir = _chapter_dir_for(request.folder_path)
    page_id = _safe_segment(request.page_id, "page_id")
    _require_page_mutable(request.folder_path, page_id)
    source_lang = _safe_segment(request.source_lang, "source_lang")
    target_lang = _safe_segment(request.target_lang, "target_lang")
    if request.reading_direction not in {"rtl", "ltr"}:
        raise HTTPException(status_code=400, detail="reading_direction must be rtl or ltr")

    metadata_path = _metadata_path(chapter_dir, page_id)
    existing = _read_page_metadata(chapter_dir, page_id)
    if existing.page_id != page_id:
        raise HTTPException(status_code=400, detail="Metadata page_id mismatch")

    page_number_match = re.match(r"^(\d+)", page_id)
    if page_number_match is None or int(page_number_match.group(1)) <= 0:
        raise HTTPException(status_code=400, detail="page_id must start with a positive page number")
    page_index = int(page_number_match.group(1))

    work_dir = chapter_dir / "work"
    source_path = _ensure_within(work_dir, Path(existing.image_path))
    if not source_path.is_file():
        raise HTTPException(status_code=404, detail="Source work image not found")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    history_path = _ensure_within(
        chapter_dir / "metadata" / "history" / page_id,
        chapter_dir / "metadata" / "history" / page_id / f"{timestamp}.json",
    )

    try:
        with tempfile.TemporaryDirectory(prefix=".redetect-", dir=chapter_dir) as temp_name:
            temp_root = Path(temp_name)
            phase_dir = temp_root / "phase-a"
            generated_pages = _run_redetect_phase_a(
                source_path,
                phase_dir,
                page_index,
                source_lang,
                request.reading_direction,
            )
            if len(generated_pages) != 1:
                raise ValueError(
                    f"Expected one page from the existing work image, got {len(generated_pages)}"
                )

            generated = generated_pages[0]
            generated_id = generated.page_id
            clean_target = _ensure_within(
                chapter_dir / "clean_pages", chapter_dir / "clean_pages" / f"{page_id}.png"
            )
            generated.page_id = page_id
            generated.image_path = str(source_path)
            generated.clean_image_path = str(clean_target)
            for region in generated.regions:
                generated_prefix = f"p{generated_id}_"
                if region.id.startswith(generated_prefix):
                    region.id = f"p{page_id}_{region.id[len(generated_prefix):]}"
                region.translations.clear()

            staged_metadata = temp_root / "commit" / "metadata.json"
            generated.write_json(staged_metadata)
            staged_history = temp_root / "commit" / "history.json"
            staged_history.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(metadata_path, staged_history)

            replacements: list[tuple[Path, Path]] = [
                (phase_dir / "clean_pages" / f"{generated_id}.png", clean_target),
                (
                    phase_dir / "debug" / f"{generated_id}_detect.png",
                    _ensure_within(
                        chapter_dir / "debug", chapter_dir / "debug" / f"{page_id}_detect.png"
                    ),
                ),
                (
                    phase_dir / "debug" / f"{generated_id}_bubble_mask.png",
                    _ensure_within(
                        chapter_dir / "debug",
                        chapter_dir / "debug" / f"{page_id}_bubble_mask.png",
                    ),
                ),
                (
                    phase_dir / "debug" / f"{generated_id}_mask.png",
                    _ensure_within(
                        chapter_dir / "debug", chapter_dir / "debug" / f"{page_id}_mask.png"
                    ),
                ),
                (staged_metadata, metadata_path),
                (staged_history, history_path),
            ]

            generated_clean_debug = phase_dir / "debug" / f"{generated_id}_clean.png"
            if generated_clean_debug.is_file():
                replacements.append(
                    (
                        generated_clean_debug,
                        _ensure_within(
                            chapter_dir / "debug",
                            chapter_dir / "debug" / f"{page_id}_clean.png",
                        ),
                    )
                )

            stale_targets: list[Path] = []
            for language_code in SUPPORTED_TARGET_LANGUAGE_CODES:
                language_dir = chapter_dir / language_code
                language_result = _ensure_within(
                    language_dir,
                    language_dir / f"{page_id}.png",
                )
                if language_result.is_file():
                    stale_targets.append(language_result)

            root_name = _export_root_name(chapter_dir, page_id)
            root_result = _ensure_within(chapter_dir, chapter_dir / root_name)
            if root_result.is_file():
                stale_targets.append(root_result)

            for index, stale_target in enumerate(stale_targets):
                staged_source = temp_root / "commit" / f"source-{index}.png"
                shutil.copy2(source_path, staged_source)
                replacements.append((staged_source, stale_target))

            _commit_staged_files(replacements, temp_root / "rollback")
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Re-detect failed for page %s", page_id)
        raise HTTPException(status_code=500, detail=f"Re-detect failed: {exc}") from exc

    ready_count = sum(region.processing_state == "ready" for region in generated.regions)
    review_count = sum(region.processing_state == "review" for region in generated.regions)
    _rendered, preserved_count, _review, warnings = _processing_summary(generated, target_lang)
    return RedetectPageResponse(
        artifacts=_page_artifacts(chapter_dir, page_id, request.folder_path, target_lang),
        metadata=generated.to_dict(),
        bubbles=_bubble_payload(generated, target_lang, request.source_lang),
        backup_path=str(history_path),
        ready_count=ready_count,
        review_count=review_count,
        preserved_count=preserved_count,
        warnings=warnings,
    )


@app.post("/api/pages/regenerate", response_model=RegeneratePageResponse)
def regenerate_page(request: RegeneratePageRequest) -> RegeneratePageResponse:
    chapter_dir = _chapter_dir_for(request.folder_path)
    page_id = _safe_segment(request.page_id, "page_id")
    _require_page_mutable(request.folder_path, page_id)
    target_lang = _safe_segment(request.target_lang, "target_lang")
    metadata = _read_page_metadata(chapter_dir, request.page_id)
    if metadata.page_id != page_id:
        raise HTTPException(status_code=400, detail="Metadata page_id mismatch")
    work_dir = chapter_dir / "work"
    clean_dir = chapter_dir / "clean_pages"
    source_path = _ensure_within(work_dir, Path(metadata.image_path))
    current_clean_path = _ensure_within(clean_dir, Path(metadata.clean_image_path))
    _require_current_metadata(metadata, source_path)
    review_override_region_ids = {
        _safe_segment(region_id, "review_override_region_id")
        for region_id in request.review_override_region_ids
    }
    metadata_region_ids = {str(region.id) for region in metadata.regions}
    unknown_override_ids = sorted(
        review_override_region_ids - metadata_region_ids
    )
    if unknown_override_ids:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "unknown_review_override_region",
                "region_ids": unknown_override_ids,
            },
        )
    focus_region_ids = (
        {str(region_id) for region_id in request.focus_region_ids}
        if request.focus_region_ids
        else None
    )
    if focus_region_ids is not None:
        unknown_focus_ids = sorted(focus_region_ids - metadata_region_ids)
        if unknown_focus_ids:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "unknown_focus_region",
                    "region_ids": unknown_focus_ids,
                },
            )

    if request.translate_missing:
        if review_override_region_ids:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "review_override_requires_render_only",
                    "message": (
                        "review_override_region_ids is only valid when "
                        "translate_missing is false"
                    ),
                },
            )
        from pipeline.phase_b import run_phase_b_for_page

        metadata.image_path = str(source_path)
        metadata.clean_image_path = str(current_clean_path)
        try:
            chapter_context, _context_path = _load_chapter_context_for_pair(
                chapter_dir, request.source_lang, target_lang
            )
        except (OSError, TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=422, detail=f"Invalid chapter context: {exc}"
            ) from exc
        previous_page, next_page = _adjacent_metadata(chapter_dir, page_id)
        chapter_pages = _chapter_metadata_pages(chapter_dir)
        context_settings = dict(config.load().get("context") or {})
        qa_settings = dict(config.load().get("semantic_qa") or {})
        result = run_phase_b_for_page(
            metadata,
            chapter_dir,
            target_lang,
            request.style,
            request.provider,
            chapter_context=chapter_context,
            previous_page=previous_page,
            next_page=next_page,
            chapter_pages=chapter_pages,
            scene_persona_enabled=bool(context_settings.get("scene_persona_enabled", True)),
            rolling_state_enabled=bool(context_settings.get("rolling_state_enabled", True)),
            semantic_qa_mode=str(qa_settings.get("mode", "risk_only")),
            semantic_qa_sample_rate=float(qa_settings.get("sample_rate", 0.05) or 0.05),
semantic_qa_fail_closed=bool(qa_settings.get("fail_closed", True)),
            source_lang=request.source_lang,
            focus_region_ids=focus_region_ids,
        )
        current_index = next((index for index, page in enumerate(chapter_pages) if page.page_id == page_id), None)
        if current_index is not None:
            chapter_context.mark_downstream_checkpoints_stale(
                page.page_id for page in chapter_pages[current_index + 1:]
            )
        chapter_context.write_json(_context_path)
        rendered_count, preserved_count, review_count, warnings = _processing_summary(
            metadata, target_lang
        )
        return RegeneratePageResponse(
            artifacts=_page_artifacts(chapter_dir, page_id, request.folder_path, target_lang),
            bubbles=_bubble_payload(
                metadata, target_lang, request.source_lang
            ),
            rendered_count=rendered_count,
            preserved_count=preserved_count,
            review_count=review_count,
            warnings=warnings,
            diagnostics=_diagnostics_payload(getattr(result, "diagnostics", None)),
        )

    # Only remove source glyphs when a translation can actually be rendered.
    # Review and untranslated regions must remain pixel-identical to the source.
    normal_regions = _renderable_regions(metadata, target_lang)
    override_regions, override_reasons_by_id = _review_override_regions(
        metadata,
        target_lang,
        review_override_region_ids,
    )
    selected_region_ids = {
        str(region.id) for region in (*normal_regions, *override_regions)
    }
    if focus_region_ids is not None:
        # Focus is a hard filter: only the named Regions may be erased/rendered.
        selected_region_ids &= focus_region_ids
    regions = [
        region
        for region in metadata.regions
        if str(region.id) in selected_region_ids
    ]
    source_image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
    if source_image is None:
        raise HTTPException(status_code=500, detail="Could not read source image")

    mask = make_region_mask(
        source_image,
        regions,
        include_inactive=True,
    )
    inpaint_result = _remove_prefiltered_text_regions(
        source_path,
        regions,
        force_region_ids=review_override_region_ids,
    )
    clean_image = _inpaint_image(inpaint_result)
    attempted_mask = getattr(inpaint_result, "attempted_mask", None)
    if getattr(attempted_mask, "shape", None) == mask.shape:
        mask = attempted_mask
    succeeded_region_ids = {
        str(region_id)
        for region_id in getattr(inpaint_result, "succeeded_region_ids", ())
    }
    if review_override_region_ids:
        for region in metadata.regions:
            region_id = str(region.id)
            if (
                region_id not in review_override_region_ids
                or region_id not in succeeded_region_ids
            ):
                continue
            approved_reasons = override_reasons_by_id.get(region_id, set())
            if approved_reasons:
                record_forced_review_override(
                    region,
                    approved_reasons,
                    inpaint_committed=True,
                    validation_reason="explicit_region_approval",
                )
            approve_review_for_render(region, target_lang)
            resolve_forced_review_override(region, target_lang)

    renderable_after_inpaint = {
        str(region.id)
        for region in _renderable_regions(metadata, target_lang, focus_region_ids)
    }
    for region in regions:
        if str(region.id) in renderable_after_inpaint:
            continue
        render = dict(region.render or {})
        reasons = sorted(
            effective_review_reasons_for_target(region, target_lang)
        )
        render.update(
            {
                "status": "preserved",
                "reject_reason": reasons[0] if reasons else "review_blocked",
            }
        )
        region.render = render

    clean_path = clean_dir / f"{page_id}.png"
    _ensure_within(clean_dir, clean_path)
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(clean_path), clean_image):
        raise HTTPException(status_code=500, detail="Could not write clean image")

    debug_dir = chapter_dir / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(debug_dir / f"{page_id}_mask.png"), mask):
        raise HTTPException(status_code=500, detail="Could not write mask debug image")
    if not cv2.imwrite(str(debug_dir / f"{page_id}_clean.png"), clean_image):
        raise HTTPException(status_code=500, detail="Could not write clean debug image")
    bubble_mask = make_bubble_mask(source_image, metadata.regions)
    if not cv2.imwrite(str(debug_dir / f"{page_id}_bubble_mask.png"), bubble_mask):
        raise HTTPException(status_code=500, detail="Could not write bubble mask debug image")

    metadata.clean_image_path = str(clean_path)
    safe_base, final_regions, preserved_mask = _safe_render_base(
        source_image, clean_image, metadata, target_lang, focus_region_ids
    )
    rendered = (
        _render_with_obstacles(
            safe_base,
            final_regions,
            target_lang,
            metadata.regions,
            allow_smaller_font=bool(review_override_region_ids),
        )
        if final_regions
        else source_image.copy()
    )
    successful_regions, diagnosed = _successful_render_regions(final_regions)
    if diagnosed and len(successful_regions) != len(final_regions):
        successful_ids = {region.id for region in successful_regions}
        preserved_after_layout = [
            region for region in metadata.regions if region.id not in successful_ids
        ]
        rebuilt_base, _rebuilt_regions, rebuilt_preserved_mask = _safe_render_base(
            source_image,
            clean_image,
            PageMetadata(
                page_id=metadata.page_id,
                image_path=metadata.image_path,
                clean_image_path=metadata.clean_image_path,
                regions=successful_regions + preserved_after_layout,
                schema_version=metadata.schema_version,
                image_width=metadata.image_width,
                image_height=metadata.image_height,
                source_sha256=metadata.source_sha256,
            ),
            target_lang,
            focus_region_ids,
        )
        rendered = (
            _render_with_obstacles(
                rebuilt_base,
                successful_regions,
                target_lang,
                metadata.regions,
                allow_smaller_font=bool(review_override_region_ids),
            )
            if successful_regions
            else source_image.copy()
        )
        if rebuilt_preserved_mask is not None:
            rendered[rebuilt_preserved_mask > 0] = source_image[rebuilt_preserved_mask > 0]
    if preserved_mask is not None:
        rendered[preserved_mask > 0] = source_image[preserved_mask > 0]
    final_dir = chapter_dir / target_lang
    final_path = final_dir / f"{page_id}.png"
    _ensure_within(final_dir, final_path)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(final_path), rendered):
        raise HTTPException(status_code=500, detail="Could not write final image")

    metadata.write_json(_metadata_path(chapter_dir, page_id))
    record_render(chapter_dir, page_id, target_lang)
    rendered_count, preserved_count, review_count, warnings = _processing_summary(
        metadata, target_lang
    )
    from pipeline.diagnostics import build_page_diagnostics

    diagnostics = build_page_diagnostics(
        metadata,
        target_lang,
        rendered_count=rendered_count,
    )
    return RegeneratePageResponse(
        artifacts=_page_artifacts(chapter_dir, page_id, request.folder_path, target_lang),
        bubbles=_bubble_payload(metadata, target_lang, request.source_lang),
        rendered_count=rendered_count,
        preserved_count=preserved_count,
        review_count=review_count,
        warnings=warnings,
        diagnostics=diagnostics.to_dict(),
    )


@app.get("/api/files/download")
def download_file(path: str) -> FileResponse:
    file_path = _safe_path(path)
    return FileResponse(str(file_path), filename=file_path.name)


class InpaintMaskResponse(BaseModel):
    artifacts: PageArtifactsResponse
    mode: str


@app.get("/api/chapters/usage", response_model=ChapterUsageResponse)
def get_chapter_usage(folder_path: str) -> ChapterUsageResponse:
    from pipeline.usage import read_chapter_usage

    chapter_dir = _chapter_dir_for(folder_path)
    return ChapterUsageResponse(**read_chapter_usage(chapter_dir))


@app.get("/api/chapters/review-queue", response_model=ChapterReviewQueueResponse)
def get_chapter_review_queue(
    folder_path: str,
    target_lang: str = "vi",
) -> ChapterReviewQueueResponse:
    target = _target_language_or_422(target_lang)
    chapter_dir = _chapter_dir_for(folder_path)
    metadata_dir = chapter_dir / "metadata"
    if not metadata_dir.is_dir():
        return ChapterReviewQueueResponse()

    manifest = _read_page_manifest(chapter_dir)
    entries: list[tuple[int, str, str]] = []
    if manifest and isinstance(manifest.get("pages"), list):
        for idx, raw_entry in enumerate(manifest["pages"]):
            if not isinstance(raw_entry, dict):
                continue
            pid = str(raw_entry.get("page_id") or "")
            name = str(raw_entry.get("output_name") or raw_entry.get("source_filename") or pid)
            if pid and re.fullmatch(r"[A-Za-z0-9_-]+", pid):
                entries.append((idx, pid, name))
    else:
        for idx, meta_path in enumerate(sorted(metadata_dir.glob("*.json"))):
            entries.append((idx, meta_path.stem, f"{meta_path.stem}.png"))

    items: list[ReviewQueueItem] = []
    pages_seen: set[str] = set()
    for page_index, page_id, page_name in entries:
        meta_path = metadata_dir / f"{page_id}.json"
        if not meta_path.is_file():
            continue
        try:
            meta = PageMetadata.read_json(meta_path)
        except (OSError, TypeError, ValueError):
            continue
        for region in meta.regions:
            reasons = sorted(effective_review_reasons_for_target(region, target))
            needs_review = bool(reasons) or (
                region.processing_state == "review" and not region.review_reasons
            )
            if not needs_review:
                continue
            pages_seen.add(page_id)
            bbox_raw = getattr(region, "bbox", None)
            bbox_list = [int(v) for v in bbox_raw] if bbox_raw and len(bbox_raw) == 4 else []
            items.append(
                ReviewQueueItem(
                    page_index=page_index,
                    page_id=page_id,
                    page_name=page_name,
                    region_id=str(region.id),
                    numeric_id=getattr(region, "numeric_id", None),
                    type=str(region.type or "dialogue"),
                    source_text=str(region.source_text or ""),
                    translated_text=str((region.translations or {}).get(target) or ""),
                    review_reasons=reasons,
                    bbox=bbox_list,
                )
            )
    return ChapterReviewQueueResponse(
        total_review_regions=len(items),
        pages_with_review=len(pages_seen),
        items=items,
    )


def _safe_import_stem(filename: str) -> str:
    stem = Path(filename or "chapter").stem
    cleaned = re.sub(r"[^A-Za-z0-9._\- ]+", "_", stem).strip(" ._")
    return cleaned[:80] or "imported_chapter"


def _is_safe_zip_member(member_name: str) -> bool:
    from pathlib import PurePosixPath, PureWindowsPath

    if not member_name or member_name.endswith("/"):
        return False
    posix = PurePosixPath(member_name)
    win = PureWindowsPath(member_name)
    if posix.is_absolute() or win.is_absolute() or win.drive:
        return False
    if any(part == ".." for part in posix.parts) or any(part == ".." for part in win.parts):
        return False
    if "__MACOSX" in posix.parts:
        return False
    name = posix.name
    if not name or name.startswith("."):
        return False
    return True


@app.post("/api/projects/import-archive")
async def import_project_archive(file: UploadFile = File(...)) -> dict:
    import zipfile

    allowed_exts = {".cbz", ".zip", ".pdf"}
    image_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
    filename = Path(file.filename or "").name
    ext = Path(filename).suffix.lower()
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=422,
            detail="Only .cbz, .zip, and .pdf archives are supported.",
        )

    raw_bytes = await file.read()
    max_bytes = 500 * 1024 * 1024
    if not raw_bytes:
        raise HTTPException(status_code=422, detail="Uploaded file is empty.")
    if len(raw_bytes) > max_bytes:
        raise HTTPException(status_code=413, detail="Archive exceeds 500 MB limit.")

    imports_root = (config.get_data_dir() / "imports").resolve()
    imports_root.mkdir(parents=True, exist_ok=True)
    base_name = _safe_import_stem(filename)
    dest_dir = imports_root / base_name
    counter = 2
    while dest_dir.exists():
        dest_dir = imports_root / f"{base_name}-{counter}"
        counter += 1
    _ensure_within(imports_root, dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    extracted = 0
    max_pages = 500
    try:
        if ext in {".zip", ".cbz"}:
            try:
                zf = zipfile.ZipFile(io.BytesIO(raw_bytes))
            except zipfile.BadZipFile as exc:
                raise HTTPException(status_code=422, detail="Invalid ZIP/CBZ archive.") from exc
            with zf:
                members = []
                total_uncompressed = 0
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    if not _is_safe_zip_member(info.filename):
                        posix_name = info.filename.replace("\\", "/")
                        if ".." in posix_name.split("/") or posix_name.startswith("/") or re.match(r"^[A-Za-z]:", posix_name):
                            raise HTTPException(
                                status_code=422,
                                detail=f"Unsafe archive path rejected: {info.filename}",
                            )
                        continue
                    member_ext = Path(info.filename).suffix.lower()
                    if member_ext not in image_exts:
                        continue
                    total_uncompressed += info.file_size
                    if total_uncompressed > max_bytes:
                        raise HTTPException(status_code=413, detail="Extracted archive exceeds 500 MB limit.")
                    members.append(info)
                members.sort(key=lambda info: _natural_name_key(Path(info.filename)))
                if len(members) > max_pages:
                    raise HTTPException(status_code=422, detail=f"Archive exceeds {max_pages} pages limit.")
                for idx, info in enumerate(members, start=1):
                    member_ext = Path(info.filename).suffix.lower()
                    out_file = _ensure_within(dest_dir, dest_dir / f"{idx:03d}{member_ext}")
                    with zf.open(info, "r") as src, out_file.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    extracted += 1
        elif ext == ".pdf":
            try:
                import pypdfium2 as pdfium
            except ImportError as exc:
                raise HTTPException(status_code=503, detail="PDF import dependency (pypdfium2) is not installed.") from exc
            tmp_pdf = None
            doc = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
                    tf.write(raw_bytes)
                    tmp_pdf = Path(tf.name)
                doc = pdfium.PdfDocument(str(tmp_pdf))
                page_count = len(doc)
                if page_count > max_pages:
                    raise HTTPException(status_code=422, detail=f"PDF exceeds {max_pages} pages limit.")
                for idx in range(page_count):
                    page = doc[idx]
                    bitmap = page.render(scale=2.0)
                    pil_img = bitmap.to_pil().convert("RGB")
                    out_file = _ensure_within(dest_dir, dest_dir / f"{idx + 1:03d}.png")
                    pil_img.save(out_file, "PNG")
                    pil_img.close()
                    extracted += 1
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(status_code=422, detail=f"Could not read PDF: {exc}") from exc
            finally:
                if doc is not None:
                    doc.close()
                if tmp_pdf is not None:
                    tmp_pdf.unlink(missing_ok=True)

        if extracted == 0:
            raise HTTPException(status_code=422, detail="No supported image pages found in archive.")

        return open_project(str(dest_dir), get_output_dir())
    except Exception:
        shutil.rmtree(dest_dir, ignore_errors=True)
        raise


@app.post("/api/pages/retranslate-region", response_model=RetranslateRegionResponse)
def retranslate_region_endpoint(request: RetranslateRegionRequest) -> RetranslateRegionResponse:
    from pipeline.translate import retranslate_single_region
    from pipeline.usage import usage_scope

    chapter_dir = _chapter_dir_for(request.folder_path)
    page_id = _safe_segment(request.page_id, "page_id")
    target_lang = _target_language_or_422(request.target_lang)
    _require_page_mutable(request.folder_path, page_id)
    metadata = _read_page_metadata(chapter_dir, page_id)
    target_region = next(
        (region for region in metadata.regions if str(region.id) == str(request.region_id)),
        None,
    )
    if target_region is None:
        raise HTTPException(status_code=404, detail=f"Region not found: {request.region_id}")
    try:
        with usage_scope(chapter_dir=chapter_dir, stage="retranslate"):
            translated_text = retranslate_single_region(
                metadata,
                request.region_id,
                target_lang=target_lang,
                style=request.style,
                provider=request.provider,
                instruction=request.instruction,
                source_lang=request.source_lang,
            )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Re-translate failed: {exc}") from exc

    target_region.translations[target_lang] = translated_text
    revoke_review_approval(target_region, target_lang)
    target_region.translation_segments.pop(target_lang, None)
    target_region.translation_diagnostics.pop(target_lang, None)
    if not any(
        diag.get("status") == "translation_invalid"
        for diag in target_region.translation_diagnostics.values()
    ):
        target_region.remove_review_reason("translation_invalid")
    render = dict(target_region.render or {})
    render["status"] = "pending_render"
    render.pop("reject_reason", None)
    target_region.render = render
    metadata.write_json(_metadata_path(chapter_dir, page_id))

    return RetranslateRegionResponse(
        region_id=str(target_region.id),
        target_lang=target_lang,
        translated_text=translated_text,
        metadata=metadata.to_dict(),
    )


@app.post("/api/pages/ocr-region", response_model=OcrRegionResponse)
def ocr_region_endpoint(request: OcrRegionRequest) -> OcrRegionResponse:
    from pipeline.models import Region
    from pipeline.ocr import recognize_regions

    chapter_dir = _chapter_dir_for(request.folder_path)
    page_id = _safe_segment(request.page_id, "page_id")
    metadata = _read_page_metadata(chapter_dir, page_id)
    work_dir = chapter_dir / "work"
    source_path = _ensure_within(work_dir, Path(metadata.image_path))
    if not source_path.is_file():
        raise HTTPException(status_code=404, detail="Source work image not found")

    image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=500, detail="Could not read source image")
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in request.bbox]
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(0, min(w, x2))
    y2 = max(0, min(h, y2))
    if x2 - x1 < 4 or y2 - y1 < 4:
        raise HTTPException(status_code=422, detail="Bounding box is too small.")

    region = Region(
        id="crop",
        numeric_id=1,
        type="dialogue",
        bbox=[x1, y1, x2, y2],
        text_boxes=[[x1, y1, x2, y2]],
    )
    try:
        recognized = recognize_regions(image, [region], source_lang=request.source_lang)
        target = recognized[0] if recognized else region
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"OCR failed: {exc}") from exc
    return OcrRegionResponse(
        source_text=str(target.source_text or ""),
        confidence=float(target.confidence or 0.0),
    )


@app.post("/api/pages/inpaint-mask", response_model=InpaintMaskResponse)
def inpaint_custom_mask_endpoint(request: InpaintMaskRequest) -> InpaintMaskResponse:
    import base64
    import numpy as np
    from pipeline.inpaint import inpaint_custom_mask

    chapter_dir = _chapter_dir_for(request.folder_path)
    page_id = _safe_segment(request.page_id, "page_id")
    target_lang = _target_language_or_422(request.target_lang)
    _require_page_mutable(request.folder_path, page_id)
    metadata = _read_page_metadata(chapter_dir, page_id)

    work_dir = chapter_dir / "work"
    source_path = _ensure_within(work_dir, Path(metadata.image_path))
    if not source_path.is_file():
        raise HTTPException(status_code=404, detail="Source work image not found")
    source_image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
    if source_image is None:
        raise HTTPException(status_code=500, detail="Could not read source image")
    h, w = source_image.shape[:2]

    clean_dir = chapter_dir / "clean_pages"
    clean_path = _ensure_within(clean_dir, clean_dir / f"{page_id}.png")
    if clean_path.is_file():
        current_clean = cv2.imread(str(clean_path), cv2.IMREAD_COLOR)
        if current_clean is None or current_clean.shape[:2] != (h, w):
            current_clean = source_image.copy()
    else:
        current_clean = source_image.copy()

    raw_b64 = request.mask_png_base64.strip()
    if "," in raw_b64:
        raw_b64 = raw_b64.split(",", 1)[1]
    try:
        mask_bytes = base64.b64decode(raw_b64)
    except Exception as exc:
        raise HTTPException(status_code=422, detail="Invalid base64 mask image.") from exc

    decoded = cv2.imdecode(np.frombuffer(mask_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise HTTPException(status_code=422, detail="Could not decode mask PNG.")
    if decoded.ndim == 3 and decoded.shape[2] == 4:
        alpha = decoded[:, :, 3]
        gray = cv2.cvtColor(decoded[:, :, :3], cv2.COLOR_BGR2GRAY)
        raw_mask = np.maximum(alpha, gray) if np.any(alpha > 0) and not np.all(alpha == 255) else gray
    elif decoded.ndim == 3:
        raw_mask = cv2.cvtColor(decoded, cv2.COLOR_BGR2GRAY)
    else:
        raw_mask = decoded

    if raw_mask.shape[:2] != (h, w):
        raw_mask = cv2.resize(raw_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    brush_mask = (raw_mask > 32).astype(np.uint8) * 255
    if not np.any(brush_mask):
        raise HTTPException(status_code=422, detail="Mask stroke is empty.")

    if request.mode == "restore":
        updated_clean = current_clean.copy()
        updated_clean[brush_mask > 0] = source_image[brush_mask > 0]
    else:
        updated_clean = inpaint_custom_mask(current_clean, brush_mask)

    clean_dir.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(clean_path), updated_clean):
        raise HTTPException(status_code=500, detail="Could not write clean image")

    debug_dir = chapter_dir / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    mask_debug_path = debug_dir / f"{page_id}_mask.png"
    existing_mask = (
        cv2.imread(str(mask_debug_path), cv2.IMREAD_GRAYSCALE)
        if mask_debug_path.is_file()
        else None
    )
    if existing_mask is None or existing_mask.shape[:2] != (h, w):
        existing_mask = np.zeros((h, w), dtype=np.uint8)
    merged_mask = (
        cv2.bitwise_and(existing_mask, cv2.bitwise_not(brush_mask))
        if request.mode == "restore"
        else cv2.bitwise_or(existing_mask, brush_mask)
    )
    cv2.imwrite(str(mask_debug_path), merged_mask)
    cv2.imwrite(str(debug_dir / f"{page_id}_clean.png"), updated_clean)

    metadata.clean_image_path = str(clean_path)
    safe_base, final_regions, preserved_mask = _safe_render_base(
        source_image, updated_clean, metadata, target_lang, None
    )
    rendered = (
        _render_with_obstacles(
            safe_base, final_regions, target_lang, metadata.regions
        )
        if final_regions
        else source_image.copy()
    )
    if preserved_mask is not None:
        rendered[preserved_mask > 0] = source_image[preserved_mask > 0]

    final_dir = chapter_dir / target_lang
    final_path = _ensure_within(final_dir, final_dir / f"{page_id}.png")
    final_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(final_path), rendered)
    metadata.write_json(_metadata_path(chapter_dir, page_id))
    record_render(chapter_dir, page_id, target_lang)

    return InpaintMaskResponse(
        artifacts=_page_artifacts(chapter_dir, page_id, request.folder_path, target_lang),
        mode=request.mode,
    )
