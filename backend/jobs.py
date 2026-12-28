from __future__ import annotations

import copy
import inspect
import json
import os
import re
import shutil
import tempfile
import uuid
import zipfile
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from queue import Queue
from threading import Lock

from backend.schemas import BubbleTranslation, JobEvent
from backend.projects import record_render, resolve_project_dir
from pipeline.languages import SUPPORTED_TARGET_LANGUAGE_CODES
from pipeline.translate import (
    effective_review_reasons_for_target,
    render_processing_enabled_for_target,
    translation_candidate_regions,
)

ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
PAGE_MANIFEST_SCHEMA_VERSION = 1
PHASE_A_STATES = {"none", "running", "partial", "complete"}


def _natural_name_key(path: Path) -> tuple[tuple[int, object], ...]:
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part.casefold())
        for part in re.split(r"(\d+)", path.name)
        if part
    )


def get_output_dir() -> Path:
    from pipeline.config import get_data_dir

    output_dir = get_data_dir() / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _chapter_dir_for(folder_path: str) -> Path:
    return resolve_project_dir(folder_path, get_output_dir())


def scan_images(folder: str) -> list[Path]:
    path = Path(folder)
    if not path.is_dir():
        raise ValueError(f"Thư mục không tồn tại: {folder}")

    files = sorted(
        [file for file in path.iterdir() if file.suffix.lower() in IMAGE_EXTS],
        key=lambda file: (_natural_name_key(file), file.name.casefold()),
    )
    if not files:
        raise ValueError(f"Không tìm thấy ảnh trong: {folder}")
    duplicate_stems = [
        stem
        for stem, count in Counter(file.stem.casefold() for file in files).items()
        if count > 1
    ]
    if duplicate_stems:
        raise ValueError(
            "Tên file ảnh bị trùng stem, không thể tạo output ổn định: "
            + ", ".join(sorted(duplicate_stems))
        )
    return files


def _page_manifest_path(chapter_dir: Path) -> Path:
    return chapter_dir / "page_manifest.json"


def _read_page_manifest(chapter_dir: Path) -> dict[str, object] | None:
    path = _page_manifest_path(chapter_dir)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    try:
        schema_version = int(payload.get("schema_version", 0))
    except (TypeError, ValueError):
        return None
    if schema_version != PAGE_MANIFEST_SCHEMA_VERSION:
        return None
    return payload


def _manifest_phase_a_state(payload: Mapping[str, object] | None) -> str:
    if payload is None:
        return "none"
    state = str(payload.get("phase_a_status") or "complete")
    return state if state in PHASE_A_STATES else "partial"


def _manifest_payload(
    folder_path: str,
    pages: list[dict[str, object]],
    *,
    phase_a_status: str = "complete",
    input_total: int | None = None,
    completed_inputs: int | None = None,
    backup_path: str | None = None,
) -> dict[str, object]:
    if phase_a_status not in PHASE_A_STATES - {"none"}:
        raise ValueError("Invalid phase_a_status")
    payload: dict[str, object] = {
        "schema_version": PAGE_MANIFEST_SCHEMA_VERSION,
        "source_folder_name": Path(folder_path).name,
        "pages": pages,
        "phase_a_status": phase_a_status,
    }
    if input_total is not None:
        payload["input_total"] = input_total
    if completed_inputs is not None:
        payload["completed_inputs"] = completed_inputs
    if backup_path:
        payload["backup_path"] = backup_path
    return payload


def _write_page_manifest(
    chapter_dir: Path,
    folder_path: str,
    pages: list[dict[str, object]],
    *,
    phase_a_status: str = "complete",
    input_total: int | None = None,
    completed_inputs: int | None = None,
    backup_path: str | None = None,
) -> None:
    payload = _manifest_payload(
        folder_path,
        pages,
        phase_a_status=phase_a_status,
        input_total=input_total,
        completed_inputs=completed_inputs,
        backup_path=backup_path,
    )
    destination = _page_manifest_path(chapter_dir)
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)


def _manifest_page_entry(chapter_dir: Path, page_id: str) -> dict[str, object] | None:
    payload = _read_page_manifest(chapter_dir)
    pages = payload.get("pages", ()) if payload else ()
    if not isinstance(pages, list):
        return None
    return next(
        (
            entry
            for entry in pages
            if isinstance(entry, dict) and str(entry.get("page_id")) == page_id
        ),
        None,
    )


def _manifest_export_entries(
    chapter_dir: Path,
) -> list[dict[str, object]] | None:
    """Return the authoritative current page set, or ``None`` for old output."""

    manifest_path = _page_manifest_path(chapter_dir)
    payload = _read_page_manifest(chapter_dir)
    if payload is None:
        if manifest_path.exists():
            raise ValueError("page_manifest.json không hợp lệ; không thể export an toàn.")
        return None
    if _manifest_phase_a_state(payload) != "complete":
        raise ValueError("Phase A chưa hoàn tất; không thể export an toàn.")
    pages = payload.get("pages")
    if not isinstance(pages, list):
        raise ValueError("page_manifest.json thiếu danh sách pages hợp lệ.")
    entries: list[dict[str, object]] = []
    seen_page_ids: set[str] = set()
    seen_output_names: set[str] = set()
    for raw_entry in pages:
        if not isinstance(raw_entry, dict):
            raise ValueError("page_manifest.json chứa page entry không hợp lệ.")
        page_id = str(raw_entry.get("page_id") or "")
        output_name = str(raw_entry.get("output_name") or "")
        output_path = Path(output_name)
        if (
            not page_id
            or not re.fullmatch(r"[A-Za-z0-9_-]+", page_id)
            or not output_name
            or output_path.name != output_name
            or output_name.startswith(".")
            or output_path.suffix.lower() not in IMAGE_EXTS
        ):
            raise ValueError("page_manifest.json chứa page_id/output_name không an toàn.")
        if page_id in seen_page_ids or output_name.casefold() in seen_output_names:
            raise ValueError("page_manifest.json chứa page_id/output_name bị trùng.")
        seen_page_ids.add(page_id)
        seen_output_names.add(output_name.casefold())
        entries.append(raw_entry)
    return entries


def export_archive(folder_path: str, fmt: str) -> Path:
    output_dir = get_output_dir()
    out_dir = _chapter_dir_for(folder_path)
    manifest_entries = _manifest_export_entries(out_dir) if out_dir.is_dir() else None
    if manifest_entries is not None:
        exported_images = [
            out_dir / str(entry["output_name"])
            for entry in manifest_entries
        ]
        missing = [image.name for image in exported_images if not image.is_file()]
        if missing:
            raise ValueError(
                "Thiếu kết quả của page_manifest: " + ", ".join(missing)
            )
    else:
        exported_images = sorted(
            (
                img
                for img in out_dir.iterdir()
                if img.is_file()
                and not img.name.startswith(".")
                and img.suffix.lower() in IMAGE_EXTS
            ),
            key=lambda path: (_natural_name_key(path), path.name.casefold()),
        ) if out_dir.is_dir() else []
    if not exported_images:
        raise ValueError("Chưa có kết quả dịch. Hãy dịch trước khi export.")

    ext = ".cbz" if fmt.upper() == "CBZ" else ".zip"
    archive_path = output_dir / f"{out_dir.name}{ext}"

    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for img in exported_images:
            zf.write(img, img.name)

    return archive_path


@dataclass(frozen=True, slots=True)
class ExportArchiveResult:
    archive_path: Path
    rendered_count: int = 0
    preserved_count: int = 0
    review_count: int = 0
    warnings: tuple[str, ...] = ()


def _export_root_name(chapter_dir: Path, page_id: str) -> str:
    manifest_entry = _manifest_page_entry(chapter_dir, page_id)
    if manifest_entry is not None:
        output_name = str(manifest_entry.get("output_name") or "")
        if output_name:
            return output_name
    if page_id.isdigit():
        page_number = int(page_id)
        original_dir = chapter_dir / ".original"
        originals = (
            sorted(
                (
                    path
                    for path in original_dir.iterdir()
                    if path.is_file() and path.suffix.lower() in IMAGE_EXTS
                ),
                key=lambda path: (_natural_name_key(path), path.name.casefold()),
            )
            if original_dir.is_dir()
            else []
        )
        if 0 < page_number <= len(originals):
            return f"{originals[page_number - 1].stem}.png"
    return f"{page_id}.png"


def _safe_export_page_bytes(metadata, target_lang: str) -> tuple[bytes | None, int, str | None]:
    """Rebuild one page without ever copying clean pixels for unresolved regions."""

    import cv2

    from pipeline.inpaint import make_region_mask
    from pipeline.render import render_regions

    source_image = cv2.imread(str(metadata.image_path), cv2.IMREAD_COLOR)
    if source_image is None:
        return None, 0, f"Không đọc được source của trang {metadata.page_id}."

    renderable = [
        region
        for region in metadata.regions
        if render_processing_enabled_for_target(region, target_lang)
        and bool((region.source_text or "").strip())
        and bool((region.translations.get(target_lang) or "").strip())
    ]
    output = source_image.copy()
    if renderable:
        clean_image = cv2.imread(str(metadata.clean_image_path), cv2.IMREAD_COLOR)
        if clean_image is None or clean_image.shape != source_image.shape:
            renderable = []
            warning = (
                f"Clean image của trang {metadata.page_id} không hợp lệ; "
                "toàn trang được giữ nguyên từ source."
            )
        else:
            try:
                committed_mask = make_region_mask(
                    source_image,
                    renderable,
                    pad=6,
                    include_inactive=True,
                )
                renderable_ids = {region.id for region in renderable}
                preserved_regions = [
                    region
                    for region in metadata.regions
                    if region.id not in renderable_ids
                ]
                preserved_mask = None
                if preserved_regions:
                    protective_regions = copy.deepcopy(preserved_regions)
                    for region in protective_regions:
                        region.processing_state = "ready"
                        region.type = "dialogue"
                        region.source_text = region.source_text or "__preserve__"
                    preserved_mask = make_region_mask(
                        source_image.shape, protective_regions, pad=6
                    )
                    committed_mask[preserved_mask > 0] = 0
                output[committed_mask > 0] = clean_image[committed_mask > 0]
                try:
                    supports_obstacles = "obstacle_regions" in inspect.signature(render_regions).parameters
                except (TypeError, ValueError):
                    supports_obstacles = False
                output = (
                    render_regions(
                        output,
                        renderable,
                        target_lang,
                        obstacle_regions=metadata.regions,
                    )
                    if supports_obstacles
                    else render_regions(output, renderable, target_lang)
                )
                statuses = [
                    str((region.render or {}).get("status") or "")
                    for region in renderable
                ]
                diagnosed = any(
                    status in {"rendered", "layout_unfit", "font_unavailable"}
                    for status in statuses
                )
                if diagnosed and any(status != "rendered" for status in statuses):
                    failed_count = sum(status != "rendered" for status in statuses)
                    renderable = [
                        region
                        for region, status in zip(renderable, statuses)
                        if status == "rendered"
                    ]
                    successful_ids = {region.id for region in renderable}
                    preserved_regions = [
                        region
                        for region in metadata.regions
                        if region.id not in successful_ids
                    ]
                    committed_mask = make_region_mask(
                        source_image,
                        renderable,
                        pad=6,
                        include_inactive=True,
                    )
                    preserved_mask = None
                    if preserved_regions:
                        protective_regions = copy.deepcopy(preserved_regions)
                        for region in protective_regions:
                            region.processing_state = "ready"
                            region.type = "dialogue"
                            region.source_text = region.source_text or "__preserve__"
                        preserved_mask = make_region_mask(
                            source_image.shape, protective_regions, pad=6
                        )
                        committed_mask[preserved_mask > 0] = 0
                    output = source_image.copy()
                    output[committed_mask > 0] = clean_image[committed_mask > 0]
                    if renderable:
                        output = (
                            render_regions(
                                output,
                                renderable,
                                target_lang,
                                obstacle_regions=metadata.regions,
                            )
                            if supports_obstacles
                            else render_regions(output, renderable, target_lang)
                        )
                    if preserved_mask is not None:
                        output[preserved_mask > 0] = source_image[preserved_mask > 0]
                    warning = (
                        f"{failed_count} vùng của trang {metadata.page_id} không vừa font/layout; "
                        "các vùng đó được giữ nguyên từ source."
                    )
                else:
                    warning = None
                if preserved_mask is not None:
                    output[preserved_mask > 0] = source_image[preserved_mask > 0]
            except Exception:
                output = source_image.copy()
                renderable = []
                warning = (
                    f"Không dựng lại an toàn được trang {metadata.page_id}; "
                    "toàn trang được giữ nguyên từ source."
                )
    else:
        warning = None

    encoded_ok, encoded = cv2.imencode(".png", output)
    if not encoded_ok:
        return None, 0, f"Không mã hóa được trang {metadata.page_id} cho export."
    return encoded.tobytes(), len(renderable), warning


def _transcode_export_image_bytes(
    raw_bytes: bytes,
    image_format: str,
    image_quality: int,
) -> tuple[bytes, str]:
    normalized = (image_format or "png").strip().lower()
    if normalized == "png":
        return raw_bytes, ".png"
    import cv2
    import numpy as np

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if decoded is None:
        return raw_bytes, ".png"
    quality = max(50, min(100, int(image_quality)))
    if normalized == "webp":
        ok, encoded = cv2.imencode(".webp", decoded, [cv2.IMWRITE_WEBP_QUALITY, quality])
        if ok:
            return encoded.tobytes(), ".webp"
    elif normalized == "jpeg":
        ok, encoded = cv2.imencode(".jpg", decoded, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            return encoded.tobytes(), ".jpg"
    return raw_bytes, ".png"


def export_archive_with_summary(
    folder_path: str,
    fmt: str,
    target_lang: str = "vi",
    *,
    image_format: str = "png",
    image_quality: int = 92,
) -> ExportArchiveResult:
    """Create an archive and report unresolved regions without blocking export.

    ``export_archive`` intentionally retains its historical ``Path`` return
    type for callers outside the HTTP API.
    """

    chapter_dir = _chapter_dir_for(folder_path)
    manifest_entries = (
        _manifest_export_entries(chapter_dir) if chapter_dir.is_dir() else None
    )
    if manifest_entries is not None:
        exported_images = [
            chapter_dir / str(entry["output_name"])
            for entry in manifest_entries
        ]
    else:
        exported_images = sorted(
            (
                image
                for image in chapter_dir.iterdir()
                if image.is_file()
                and not image.name.startswith(".")
                and image.suffix.lower() in IMAGE_EXTS
            ),
            key=lambda path: (_natural_name_key(path), path.name.casefold()),
        ) if chapter_dir.is_dir() else []
    if not exported_images:
        raise ValueError("Chưa có kết quả dịch. Hãy dịch trước khi export.")

    metadata_dir = chapter_dir / "metadata"
    rendered_count = 0
    preserved_count = 0
    review_count = 0
    untranslated_count = 0
    unreadable_metadata = 0
    safe_pages: dict[str, bytes] = {}
    safety_warnings: list[str] = []

    if metadata_dir.is_dir():
        from pipeline.models import PageMetadata

        metadata_items = (
            [
                (
                    metadata_dir / f"{entry['page_id']}.json",
                    str(entry["page_id"]),
                )
                for entry in manifest_entries
            ]
            if manifest_entries is not None
            else [
                (path, None)
                for path in sorted(metadata_dir.glob("*.json"))
            ]
        )
        for metadata_path, expected_page_id in metadata_items:
            if not metadata_path.is_file():
                unreadable_metadata += 1
                continue
            try:
                metadata = PageMetadata.read_json(metadata_path)
            except (OSError, TypeError, ValueError):
                unreadable_metadata += 1
                continue
            if (
                expected_page_id is not None
                and metadata.page_id != expected_page_id
            ):
                unreadable_metadata += 1
                continue

            safe_bytes, page_rendered_count, safety_warning = _safe_export_page_bytes(
                metadata, target_lang
            )
            if safe_bytes is not None:
                safe_pages[_export_root_name(chapter_dir, metadata.page_id)] = safe_bytes
            if safety_warning:
                safety_warnings.append(safety_warning)

            render_statuses = [
                str((region.render or {}).get("status") or "")
                for region in metadata.regions
            ]
            has_render_diagnostics = any(
                status in {"rendered", "layout_unfit", "font_unavailable"}
                for status in render_statuses
            )
            for region in metadata.regions:
                has_translation = bool((region.translations.get(target_lang) or "").strip())
                is_render_candidate = (
                    render_processing_enabled_for_target(region, target_lang)
                    and bool((region.source_text or "").strip())
                    and has_translation
                )
                region_status = str((region.render or {}).get("status") or "")
                is_rendered = is_render_candidate and (
                    region_status == "rendered"
                    if has_render_diagnostics
                    else page_rendered_count > 0
                )
                if is_rendered:
                    rendered_count += 1
                else:
                    preserved_count += 1
                target_review_reasons = effective_review_reasons_for_target(
                    region, target_lang
                )
                if target_review_reasons or (
                    region.processing_state == "review"
                    and not region.review_reasons
                ):
                    review_count += 1
                elif (
                    region.type != "sfx"
                    and bool((region.source_text or "").strip())
                    and not has_translation
                ):
                    untranslated_count += 1

    warnings: list[str] = []
    if review_count:
        warnings.append(
            f"{review_count} vùng đang chờ review; nội dung gốc được giữ nguyên trong file export."
        )
    if untranslated_count:
        warnings.append(
            f"{untranslated_count} vùng chưa được render; nội dung gốc được giữ nguyên trong file export."
        )
    if unreadable_metadata:
        warnings.append(
            f"Không đọc được metadata của {unreadable_metadata} trang; hãy kiểm tra lại kết quả export."
        )

    warnings.extend(safety_warnings)

    missing_outputs = (
        [
            str(entry["output_name"])
            for entry in manifest_entries
            if str(entry["output_name"]) not in safe_pages
        ]
        if manifest_entries is not None
        else [
            image.name
            for image in exported_images
            if not image.is_file() and image.name not in safe_pages
        ]
    )
    if missing_outputs:
        raise ValueError(
            "Thiếu metadata/source hợp lệ, không thể dựng export an toàn cho: "
            + ", ".join(missing_outputs)
        )

    upper_fmt = fmt.upper()
    if upper_fmt == "PDF":
        import io
        from PIL import Image as PILImage

        archive_path = get_output_dir() / f"{chapter_dir.name}-{target_lang}.pdf"
        pil_images: list[PILImage.Image] = []
        try:
            for image in exported_images:
                safe_bytes = safe_pages.get(image.name)
                if safe_bytes is None:
                    with PILImage.open(image) as opened:
                        pil_images.append(opened.convert("RGB"))
                else:
                    with PILImage.open(io.BytesIO(safe_bytes)) as opened:
                        pil_images.append(opened.convert("RGB"))
            if not pil_images:
                raise ValueError("Không có trang ảnh hợp lệ để xuất PDF.")
            quality = max(50, min(100, int(image_quality)))
            pil_images[0].save(
                archive_path,
                "PDF",
                save_all=True,
                append_images=pil_images[1:],
                resolution=150.0,
                quality=quality,
            )
        finally:
            for pil_img in pil_images:
                pil_img.close()
    else:
        ext = ".cbz" if upper_fmt == "CBZ" else ".zip"
        archive_path = get_output_dir() / f"{chapter_dir.name}-{target_lang}{ext}"
        with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for image in exported_images:
                safe_bytes = safe_pages.get(image.name)
                raw = safe_bytes if safe_bytes is not None else image.read_bytes()
                if (image_format or "png").strip().lower() != "png":
                    encoded, out_ext = _transcode_export_image_bytes(
                        raw, image_format, image_quality
                    )
                    entry_name = Path(image.name).with_suffix(out_ext).name
                    zf.writestr(entry_name, encoded)
                elif safe_bytes is None:
                    zf.write(image, image.name)
                else:
                    zf.writestr(image.name, safe_bytes)

    return ExportArchiveResult(
        archive_path=archive_path,
        rendered_count=rendered_count,
        preserved_count=preserved_count,
        review_count=review_count,
        warnings=tuple(warnings),
    )


@dataclass
class JobState:
    job_id: str
    events: Queue[JobEvent] = field(default_factory=Queue)
    cancelled: bool = False
    done: bool = False
    error: str | None = None
    chapter_key: str | None = None
    job_kind: str = "translate"
    _published_page_ids: set[str] = field(default_factory=set, repr=False)
    _state_lock: Lock = field(default_factory=Lock, repr=False)

    def publish_page(self, page_id: str) -> None:
        with self._state_lock:
            self._published_page_ids.add(str(page_id))

    def can_edit_page(self, page_id: str) -> bool:
        with self._state_lock:
            return self.job_kind == "ocr" and str(page_id) in self._published_page_ids


class JobManager:
    def __init__(self) -> None:
        self._jobs: dict[str, JobState] = {}
        self._chapter_jobs: dict[str, str] = {}
        self._lock = Lock()

    def create_job(self, *, chapter_key: str | None = None, job_kind: str = "translate") -> JobState:
        job = JobState(job_id=str(uuid.uuid4()), chapter_key=chapter_key, job_kind=job_kind)
        with self._lock:
            self._jobs[job.job_id] = job
        return job

    def reserve_chapter(self, chapter_key: str, job: JobState) -> bool:
        with self._lock:
            if chapter_key in self._chapter_jobs:
                return False
            self._chapter_jobs[chapter_key] = job.job_id
            job.chapter_key = chapter_key
            return True

    def release_chapter(self, job: JobState) -> None:
        if not job.chapter_key:
            return
        with self._lock:
            if self._chapter_jobs.get(job.chapter_key) == job.job_id:
                del self._chapter_jobs[job.chapter_key]

    def chapter_job(self, chapter_key: str) -> JobState | None:
        with self._lock:
            job_id = self._chapter_jobs.get(chapter_key)
            return self._jobs.get(job_id) if job_id else None

    @contextmanager
    def idle_chapter(self, chapter_key: str):
        """Keep job reservation atomic with destructive output operations."""
        with self._lock:
            if chapter_key in self._chapter_jobs:
                raise RuntimeError("Project đang chạy pipeline; hãy đợi hoàn tất trước khi xóa.")
            yield

    def can_edit_page(self, chapter_key: str, page_id: str) -> bool:
        job = self.chapter_job(chapter_key)
        return job is not None and job.can_edit_page(page_id)

    def get_job(self, job_id: str) -> JobState | None:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel_job(self, job_id: str) -> bool:
        job = self.get_job(job_id)
        if job is None:
            return False
        job.cancelled = True
        return True


@dataclass(slots=True)
class _PreparedPage:
    metadata: object
    event_page: int
    input_page: int
    page_label: str
    source_image_path: str | None


def _phase_b_diagnostics_payload(result: object):
    """Accept both the pipeline dataclass and compatibility test adapters."""

    diagnostics = getattr(result, "diagnostics", None)
    if diagnostics is None:
        return None
    to_dict = getattr(diagnostics, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    model_dump = getattr(diagnostics, "model_dump", None)
    if callable(model_dump):
        return model_dump()
    return diagnostics


_DIAGNOSTIC_COUNT_KEYS = (
    "total",
    "eligible",
    "translated",
    "rendered",
    "preserved",
    "review",
    "sfx_excluded",
    "translation_invalid",
)


def _diagnostics_mapping(value: object) -> Mapping[str, object] | None:
    if isinstance(value, Mapping):
        return value
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        payload = model_dump()
        return payload if isinstance(payload, Mapping) else None
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        payload = to_dict()
        return payload if isinstance(payload, Mapping) else None
    return None


def _diagnostic_int(value: object) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _aggregate_diagnostic_quality(counts: Mapping[str, int]) -> str:
    """Apply the same quality rules used for an individual page."""

    total = counts.get("total", 0)
    translated = counts.get("translated", 0)
    rendered = counts.get("rendered", 0)
    eligible = counts.get("eligible", 0)
    review = counts.get("review", 0)
    translation_invalid = counts.get("translation_invalid", 0)
    if total == 0:
        return "ok"
    if translation_invalid:
        return "partial" if translated else "preserved"
    if review:
        return "partial" if rendered else "review"
    if rendered < eligible:
        return "partial" if rendered else "preserved"
    return "ok"


def _aggregate_validation_status(statuses: list[str]) -> str:
    active = [status for status in statuses if status and status != "not_run"]
    if not active:
        return "not_run"
    if all(status == "translation_invalid" for status in active):
        return "translation_invalid"
    if any(status in {"partial", "translation_invalid"} for status in active):
        return "partial"
    if all(status == "ok" for status in active):
        return "ok"
    if len(set(active)) == 1:
        return active[0]
    return "partial"


def _aggregate_page_diagnostics(
    page_diagnostics: list[object],
) -> dict[str, object] | None:
    """Combine page diagnostics for the additive chapter ``completed`` event.

    Unknown numeric counters are retained and summed so future producers can
    extend the payload without requiring a coordinated backend release.
    """

    pages = [
        payload
        for value in page_diagnostics
        if (payload := _diagnostics_mapping(value)) is not None
    ]
    if not pages:
        return None

    count_totals: Counter[str] = Counter()
    skip_totals: Counter[str] = Counter()
    review_totals: Counter[str] = Counter()
    validation_errors: Counter[str] = Counter()
    affected_region_ids: set[str] = set()
    validation_statuses: list[str] = []
    validation_attempts = 0
    any_cache_hit = False

    for page in pages:
        counts = page.get("counts")
        if isinstance(counts, Mapping):
            for key, value in counts.items():
                count_totals[str(key)] += _diagnostic_int(value)
        skips = page.get("skip_reason_counts")
        if isinstance(skips, Mapping):
            for key, value in skips.items():
                skip_totals[str(key)] += _diagnostic_int(value)
        reviews = page.get("review_reason_counts")
        if isinstance(reviews, Mapping):
            for key, value in reviews.items():
                review_totals[str(key)] += _diagnostic_int(value)

        validation = page.get("validation")
        if not isinstance(validation, Mapping):
            continue
        validation_statuses.append(str(validation.get("status") or "not_run"))
        validation_attempts += _diagnostic_int(validation.get("attempts"))
        any_cache_hit = any_cache_hit or bool(validation.get("cache_hit", False))
        error_codes = validation.get("error_codes")
        if isinstance(error_codes, Mapping):
            for code, value in error_codes.items():
                validation_errors[str(code)] += _diagnostic_int(value)
        elif isinstance(error_codes, (list, tuple, set)):
            validation_errors.update(str(code) for code in error_codes)
        affected = validation.get("affected_region_ids")
        if isinstance(affected, (list, tuple, set)):
            affected_region_ids.update(str(region_id) for region_id in affected)

    for key in _DIAGNOSTIC_COUNT_KEYS:
        count_totals.setdefault(key, 0)
    counts_payload = {
        key: count_totals[key]
        for key in (
            *_DIAGNOSTIC_COUNT_KEYS,
            *sorted(set(count_totals) - set(_DIAGNOSTIC_COUNT_KEYS)),
        )
    }
    schema_version = max(
        (_diagnostic_int(page.get("schema_version")) for page in pages),
        default=1,
    ) or 1
    target_language = next(
        (
            str(page.get("target_language"))
            for page in pages
            if page.get("target_language")
        ),
        "vi",
    )
    return {
        "schema_version": schema_version,
        "page_id": "",
        "target_language": target_language,
        "quality": _aggregate_diagnostic_quality(counts_payload),
        "counts": counts_payload,
        "skip_reason_counts": dict(sorted(skip_totals.items())),
        "review_reason_counts": dict(sorted(review_totals.items())),
        "validation": {
            "status": _aggregate_validation_status(validation_statuses),
            "attempts": validation_attempts,
            "cache_hit": any_cache_hit,
            "error_codes": dict(sorted(validation_errors.items())),
            "affected_region_ids": sorted(affected_region_ids),
        },
        "scope": "chapter",
        "page_count": len(pages),
    }


def _supports_parameter(callable_obj, name: str) -> bool:
    try:
        parameters = inspect.signature(callable_obj).parameters
        return name in parameters or any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
    except (TypeError, ValueError):
        return False


def _supports_chapter_context(callable_obj) -> bool:
    return _supports_parameter(callable_obj, "chapter_context")


def _run_phase_a_with_source_options(
    callable_obj,
    image_path: Path,
    output_dir: Path,
    page_number: int,
    source_lang: str,
    reading_direction: str,
    ignore_review_warnings: bool = False,
    focus_region_ids: set[str] | None = None,
):
    """Pass source options while retaining compatibility with 3-arg adapters."""
    try:
        parameters = inspect.signature(callable_obj).parameters
        accepts_kwargs = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
    except (TypeError, ValueError):
        parameters = {}
        accepts_kwargs = False

    kwargs = {}
    if accepts_kwargs or "source_lang" in parameters:
        kwargs["source_lang"] = source_lang
    if accepts_kwargs or "reading_direction" in parameters:
        kwargs["reading_direction"] = reading_direction
    if accepts_kwargs or "ignore_review_warnings" in parameters:
        kwargs["ignore_review_warnings"] = ignore_review_warnings
    if focus_region_ids is not None and (
        accepts_kwargs or "focus_region_ids" in parameters
    ):
        kwargs["focus_region_ids"] = focus_region_ids
    return callable_obj(image_path, output_dir, page_number, **kwargs)


def chapter_has_phase_a(chapter_dir: Path) -> bool:
    """Return whether a chapter has authoritative or legacy Phase A state."""

    manifest = _read_page_manifest(chapter_dir)
    if manifest is not None:
        return True
    metadata_dir = chapter_dir / "metadata"
    return metadata_dir.is_dir() and any(metadata_dir.glob("*.json"))


def chapter_phase_a_state(chapter_dir: Path) -> str:
    manifest = _read_page_manifest(chapter_dir)
    if manifest is not None:
        return _manifest_phase_a_state(manifest)
    metadata_dir = chapter_dir / "metadata"
    return "complete" if metadata_dir.is_dir() and any(metadata_dir.glob("*.json")) else "none"


def _write_manifest_file(
    destination: Path,
    folder_path: str,
    pages: list[dict[str, object]],
    *,
    phase_a_status: str,
    input_total: int,
    completed_inputs: int,
    backup_path: str | None,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(
            _manifest_payload(
                folder_path,
                pages,
                phase_a_status=phase_a_status,
                input_total=input_total,
                completed_inputs=completed_inputs,
                backup_path=backup_path,
            ),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _commit_staged_files(replacements: list[tuple[Path, Path]], rollback_dir: Path) -> None:
    """Atomically publish one input page group, with rollback on failure."""

    rollback_dir.mkdir(parents=True, exist_ok=True)
    committed: list[tuple[Path, Path | None]] = []
    try:
        for index, (staged, target) in enumerate(replacements):
            if not staged.is_file():
                raise FileNotFoundError(f"Missing staged Phase A artifact: {staged}")
            target.parent.mkdir(parents=True, exist_ok=True)
            rollback_path: Path | None = None
            if target.is_file():
                rollback_path = rollback_dir / f"{index:03d}-{target.name}"
                shutil.copy2(target, rollback_path)
            os.replace(staged, target)
            committed.append((target, rollback_path))
    except Exception:
        for target, rollback_path in reversed(committed):
            if rollback_path is None:
                target.unlink(missing_ok=True)
            else:
                os.replace(rollback_path, target)
        raise


def _backup_and_archive_existing_phase_a(chapter_dir: Path) -> Path | None:
    """Snapshot authoritative metadata and remove stale Phase B outputs.

    The caller has already obtained the per-chapter job reservation.  Finished
    OCR pages may then be published independently without exposing an old
    translated image as if it belonged to the new regions.
    """

    if not chapter_has_phase_a(chapter_dir):
        return None
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup_dir = chapter_dir / "history" / "phase_a" / timestamp
    backup_dir.mkdir(parents=True, exist_ok=True)
    manifest = _page_manifest_path(chapter_dir)
    if manifest.is_file():
        shutil.copy2(manifest, backup_dir / manifest.name)
    # A replacement run must not inherit stale page artifacts.  Moving all
    # generated Phase A directories also keeps the snapshot recoverable.
    for artifact_dir in ("metadata", "work", "debug", "clean_pages", ".original"):
        source = chapter_dir / artifact_dir
        if source.exists():
            shutil.move(str(source), str(backup_dir / artifact_dir))

    finals_dir = backup_dir / "finals"
    for language_code in SUPPORTED_TARGET_LANGUAGE_CODES:
        language_dir = chapter_dir / language_code
        if language_dir.is_dir():
            finals_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(language_dir), str(finals_dir / language_code))
    for candidate in chapter_dir.iterdir() if chapter_dir.is_dir() else ():
        if candidate.is_file() and candidate.suffix.lower() in IMAGE_EXTS:
            finals_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(candidate), str(finals_dir / candidate.name))
    return backup_dir


def _phase_a_bubbles(metadata: object, source_lang: str, target_lang: str) -> list[BubbleTranslation]:
    regions = list(getattr(metadata, "regions", ()) or ())
    bubbles: list[BubbleTranslation] = []
    for index, region in enumerate(regions, start=1):
        numeric_id = getattr(region, "numeric_id", None)
        try:
            bubble_id = int(numeric_id) if numeric_id is not None else index
        except (TypeError, ValueError):
            bubble_id = index
        bubbles.append(
            BubbleTranslation(
                id=bubble_id,
                source_text=str(getattr(region, "source_text", "") or ""),
                translated_text="",
                source_language=source_lang,
                target_language=target_lang,
            )
        )
    return bubbles


def _mark_ocr_manifest_state(
    chapter_dir: Path,
    folder_path: str,
    pages: list[dict[str, object]],
    *,
    state: str,
    input_total: int,
    completed_inputs: int,
    backup_path: Path | None,
) -> None:
    _write_page_manifest(
        chapter_dir,
        folder_path,
        pages,
        phase_a_status=state,
        input_total=input_total,
        completed_inputs=completed_inputs,
        backup_path=str(backup_path) if backup_path else None,
    )


def run_ocr_job(
    job: JobState,
    folder_path: str,
    source_lang: str = "ja",
    reading_direction: str = "rtl",
    target_lang: str = "vi",
    ignore_review_warnings: bool = False,
    replace_existing: bool = False,
    focus_region_ids: set[str] | None = None,
) -> None:
    """Publish Phase A page groups only; Phase B is intentionally unreachable."""

    from pipeline.phase_a import run_phase_a_for_image

    out_dir: Path | None = None
    manifest_pages: list[dict[str, object]] = []
    input_total = 0
    completed_inputs = 0
    backup_path: Path | None = None
    try:
        images = scan_images(folder_path)
        input_total = len(images)
        out_dir = _chapter_dir_for(folder_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        if chapter_has_phase_a(out_dir) and not replace_existing:
            job.error = "phase_a_exists"
            job.events.put(
                JobEvent(
                    type="failed",
                    job_id=job.job_id,
                    message="Chapter đã có dữ liệu Phase A.",
                    error="phase_a_exists",
                    progress=0.0,
                    target_language=target_lang,
                    job_kind="ocr",
                    chapter_state=chapter_phase_a_state(out_dir),
                )
            )
            return
        if replace_existing:
            backup_path = _backup_and_archive_existing_phase_a(out_dir)

        _mark_ocr_manifest_state(
            out_dir,
            folder_path,
            manifest_pages,
            state="running",
            input_total=input_total,
            completed_inputs=0,
            backup_path=backup_path,
        )
        job.events.put(
            JobEvent(
                type="started",
                job_id=job.job_id,
                total=input_total,
                message=f"Bắt đầu Phase A · source={source_lang}/{reading_direction}",
                progress=0.0,
                target_language=target_lang,
                job_kind="ocr",
                chapter_state="running",
                backup_path=str(backup_path) if backup_path else None,
            )
        )

        output_page_num = 0
        for input_index, image_path in enumerate(images, start=1):
            if job.cancelled:
                _mark_ocr_manifest_state(
                    out_dir,
                    folder_path,
                    manifest_pages,
                    state="partial",
                    input_total=input_total,
                    completed_inputs=completed_inputs,
                    backup_path=backup_path,
                )
                job.events.put(
                    JobEvent(
                        type="cancelled",
                        job_id=job.job_id,
                        total=input_total,
                        message="Đã hủy; các trang đã OCR vẫn được giữ lại.",
                        progress=completed_inputs / max(input_total, 1),
                        target_language=target_lang,
                        job_kind="ocr",
                        chapter_state="partial",
                        backup_path=str(backup_path) if backup_path else None,
                    )
                )
                return

            with tempfile.TemporaryDirectory(prefix=".ocr-", dir=out_dir) as temp_name:
                temp_root = Path(temp_name)
                phase_dir = temp_root / "phase-a"
                generated_pages = _run_phase_a_with_source_options(
                    run_phase_a_for_image,
                    image_path,
                    phase_dir,
                    input_index,
                    source_lang,
                    reading_direction,
                    ignore_review_warnings,
                    focus_region_ids,
                )
                commit_dir = temp_root / "commit"
                replacements: list[tuple[Path, Path]] = []
                next_entries: list[dict[str, object]] = []
                prepared: list[tuple[object, int, str, str]] = []
                original_staged = commit_dir / "original" / image_path.name
                original_staged.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(image_path, original_staged)
                replacements.append((original_staged, out_dir / ".original" / image_path.name))

                for split_index, metadata in enumerate(generated_pages):
                    page_id = str(getattr(metadata, "page_id"))
                    live_work = out_dir / "work" / f"{page_id}.png"
                    live_clean = out_dir / "clean_pages" / f"{page_id}.png"
                    metadata.image_path = str(live_work)
                    metadata.clean_image_path = str(live_clean)
                    for region in metadata.regions:
                        region.translations.clear()
                        region.translation_segments.clear()

                    staged_paths = (
                        (phase_dir / "work" / f"{page_id}.png", live_work),
                        (phase_dir / "clean_pages" / f"{page_id}.png", live_clean),
                        (phase_dir / "debug" / f"{page_id}_detect.png", out_dir / "debug" / f"{page_id}_detect.png"),
                        (phase_dir / "debug" / f"{page_id}_bubble_mask.png", out_dir / "debug" / f"{page_id}_bubble_mask.png"),
                        (phase_dir / "debug" / f"{page_id}_mask.png", out_dir / "debug" / f"{page_id}_mask.png"),
                        (phase_dir / "debug" / f"{page_id}_clean.png", out_dir / "debug" / f"{page_id}_clean.png"),
                    )
                    replacements.extend(staged_paths)
                    staged_metadata = commit_dir / "metadata" / f"{page_id}.json"
                    metadata.write_json(staged_metadata)
                    replacements.append((staged_metadata, out_dir / "metadata" / f"{page_id}.json"))

                    output_page_num += 1
                    split_part = None if len(generated_pages) == 1 else chr(ord("a") + split_index)
                    page_label = f"{image_path.stem}.png" if split_part is None else f"{image_path.stem}{split_part}.png"
                    next_entries.append(
                        {
                            "page_id": page_id,
                            "input_page": input_index,
                            "source_filename": image_path.name,
                            "source_stem": image_path.stem,
                            "split_part": split_part,
                            "output_name": page_label,
                        }
                    )
                    prepared.append((metadata, output_page_num, page_label, str(out_dir / ".original" / image_path.name)))

                next_manifest = [*manifest_pages, *next_entries]
                staged_manifest = commit_dir / "page_manifest.json"
                _write_manifest_file(
                    staged_manifest,
                    folder_path,
                    next_manifest,
                    phase_a_status="running",
                    input_total=input_total,
                    completed_inputs=input_index,
                    backup_path=str(backup_path) if backup_path else None,
                )
                replacements.append((staged_manifest, _page_manifest_path(out_dir)))
                _commit_staged_files(replacements, temp_root / "rollback")

            manifest_pages = next_manifest
            completed_inputs = input_index
            for metadata, event_page, page_label, source_image_path in prepared:
                job.publish_page(str(metadata.page_id))
                base_progress = (input_index - 1) / max(input_total, 1)
                done_progress = input_index / max(input_total, 1)
                job.events.put(JobEvent(type="page_started", job_id=job.job_id, page=event_page, total=input_total, message=f"Phase A · trang {event_page}: {page_label}", progress=base_progress, page_name=page_label, page_id=metadata.page_id, source_image_path=source_image_path, target_language=target_lang, job_kind="ocr", chapter_state="running"))
                job.events.put(JobEvent(type="ocr_started", job_id=job.job_id, page=event_page, total=input_total, message="OCR ...", progress=base_progress, target_language=target_lang, job_kind="ocr", chapter_state="running"))
                job.events.put(JobEvent(type="ocr_done", job_id=job.job_id, page=event_page, total=input_total, message=f"{len(metadata.regions)} region(s) found", progress=min(done_progress, base_progress + 0.5 / max(input_total, 1)), target_language=target_lang, job_kind="ocr", chapter_state="running"))
                job.events.put(JobEvent(type="inpaint_done", job_id=job.job_id, page=event_page, total=input_total, message="Mask/inpaint an toàn hoàn tất", progress=min(done_progress, base_progress + 0.8 / max(input_total, 1)), target_language=target_lang, job_kind="ocr", chapter_state="running"))
                job.events.put(JobEvent(type="page_done", job_id=job.job_id, page=event_page, total=input_total, message=f"Đã lưu Phase A: {page_label}", image_path=metadata.clean_image_path, progress=done_progress, page_name=page_label, page_id=metadata.page_id, source_image_path=source_image_path, bubbles=_phase_a_bubbles(metadata, source_lang, target_lang), target_language=target_lang, job_kind="ocr", chapter_state="running"))

        _mark_ocr_manifest_state(
            out_dir,
            folder_path,
            manifest_pages,
            state="complete",
            input_total=input_total,
            completed_inputs=completed_inputs,
            backup_path=backup_path,
        )
        job.events.put(JobEvent(type="completed", job_id=job.job_id, total=output_page_num, message=f"Hoàn tất Phase A: {output_page_num} trang", progress=1.0, target_language=target_lang, job_kind="ocr", chapter_state="complete", backup_path=str(backup_path) if backup_path else None))
    except Exception as exc:
        job.error = str(exc)
        if out_dir is not None and input_total:
            try:
                _mark_ocr_manifest_state(
                    out_dir,
                    folder_path,
                    manifest_pages,
                    state="partial",
                    input_total=input_total,
                    completed_inputs=completed_inputs,
                    backup_path=backup_path,
                )
            except Exception:
                pass
        job.events.put(JobEvent(type="failed", job_id=job.job_id, message=str(exc), error=str(exc), progress=completed_inputs / max(input_total, 1), target_language=target_lang, job_kind="ocr", chapter_state="partial" if out_dir else "none", backup_path=str(backup_path) if backup_path else None))
    finally:
        job.done = True


def run_translation_job(
    job: JobState,
    folder_path: str,
    style: str,
    provider: str,
    source_lang: str = "ja",
    reading_direction: str = "rtl",
    target_lang: str = "vi",
    ignore_review_warnings: bool = False,
    focus_region_ids: set[str] | None = None,
) -> None:
    from pipeline import phase_b
    from pipeline import config as pipeline_config
    from pipeline.chapter_context import (
        ChapterContext,
        build_chapter_context,
        chapter_sources,
    )
    from pipeline.phase_a import run_phase_a_for_image
    from pipeline.translate import create_structured_text_requester

    backup_path: Path | None = None
    try:
        images = scan_images(folder_path)
        manga_name = Path(folder_path).name
        out_dir = _chapter_dir_for(folder_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        # The legacy A+B entry point also regenerates Phase A.  Preserve any
        # manual translations and rendered output before it touches the chapter.
        backup_path = _backup_and_archive_existing_phase_a(out_dir)
        original_copy_dir = out_dir / ".original"
        original_copy_dir.mkdir(parents=True, exist_ok=True)

        input_total = len(images)
        job.events.put(
            JobEvent(
                type="started",
                job_id=job.job_id,
                total=input_total,
                target_language=target_lang,
                message=(
                    "Bắt đầu Phase A toàn chapter "
                    f"· source={source_lang}/{reading_direction} "
                    f"· target={target_lang}"
                    + (
                        " · bỏ qua cảnh báo review=ON"
                        if ignore_review_warnings
                        else ""
                    )
                ),
                job_kind="translate",
                chapter_state="running",
                backup_path=str(backup_path) if backup_path else None,
            )
        )

        prepared: list[_PreparedPage] = []
        manifest_pages: list[dict[str, object]] = []
        output_page_num = 0
        for idx, img_path in enumerate(images):
            if job.cancelled:
                job.events.put(JobEvent(type="cancelled", job_id=job.job_id, page=idx + 1, total=input_total, message="Đã hủy", target_language=target_lang, job_kind="translate", chapter_state="partial"))
                return

            page_num = idx + 1
            base_progress = (idx / max(input_total, 1)) * 0.45

            source_image_path = original_copy_dir / img_path.name
            shutil.copy2(img_path, source_image_path)

            metadata_pages = _run_phase_a_with_source_options(
                run_phase_a_for_image,
                img_path,
                out_dir,
                page_num,
                source_lang,
                reading_direction,
                ignore_review_warnings,
                focus_region_ids,
            )
            for split_index, metadata in enumerate(metadata_pages):
                output_page_num += 1
                event_page = output_page_num
                split_part = (
                    None
                    if len(metadata_pages) == 1
                    else chr(ord("a") + split_index)
                )
                page_label = (
                    f"{img_path.stem}.png"
                    if split_part is None
                    else f"{img_path.stem}{split_part}.png"
                )
                is_single_empty_page = len(metadata_pages) == 1 and not metadata.regions
                event_source_image_path = None if is_single_empty_page else str(source_image_path) if len(metadata_pages) == 1 else metadata.image_path

                job.events.put(JobEvent(type="page_started", job_id=job.job_id, page=event_page, total=input_total, message=f"Phase A · trang {event_page}: {page_label}", progress=base_progress, page_name=page_label, source_image_path=event_source_image_path, page_id=metadata.page_id, target_language=target_lang, job_kind="translate", chapter_state="running"))

                if metadata.regions:
                    job.events.put(JobEvent(type="ocr_started", job_id=job.job_id, page=event_page, total=input_total, message="OCR ...", progress=base_progress, target_language=target_lang, job_kind="translate", chapter_state="running"))
                    job.events.put(JobEvent(type="ocr_done", job_id=job.job_id, page=event_page, total=input_total, message=f"{len(metadata.regions)} region(s) found", progress=base_progress + 0.10 / max(input_total, 1), target_language=target_lang, job_kind="translate", chapter_state="running"))
                    job.events.put(
                        JobEvent(
                            type="inpaint_done",
                            job_id=job.job_id,
                            page=event_page,
                            total=input_total,
                            message=(
                                "Mask/inpaint cưỡng chế hoàn tất"
                                if ignore_review_warnings
                                else "Mask/inpaint an toàn hoàn tất"
                            ),
                            progress=base_progress + 0.20 / max(input_total, 1),
                            target_language=target_lang,
                            job_kind="translate",
                            chapter_state="running",
                        )
                    )

                prepared.append(
                    _PreparedPage(
                        metadata=metadata,
                        event_page=event_page,
                        input_page=page_num,
                        page_label=page_label,
                        source_image_path=event_source_image_path,
                    )
                )
                manifest_pages.append(
                    {
                        "page_id": metadata.page_id,
                        "input_page": page_num,
                        "source_filename": img_path.name,
                        "source_stem": img_path.stem,
                        "split_part": split_part,
                        "output_name": page_label,
                    }
                )

        _write_page_manifest(out_dir, folder_path, manifest_pages)

        if focus_region_ids is not None and not prepared:
            # Fail closed: the caller asked to focus on Regions that exist on no
            # page, so nothing was processed.  Refuse rather than silently
            # producing an empty chapter.
            job.events.put(
                JobEvent(
                    type="failed",
                    job_id=job.job_id,
                    total=input_total,
                    message="Focus region ids khớp với không trang nào.",
                    error="focus_region_not_found",
                    progress=0.0,
                    target_language=target_lang,
                    job_kind="translate",
                    chapter_state="failed",
                )
            )
            return

        event_total = len(prepared)
        context_settings = dict(pipeline_config.load().get("context") or {})
        qa_settings = dict(pipeline_config.load().get("semantic_qa") or {})
        scene_persona_enabled = bool(context_settings.get("scene_persona_enabled", True))
        rolling_state_enabled = bool(context_settings.get("rolling_state_enabled", True)) and scene_persona_enabled
        semantic_qa_mode = str(qa_settings.get("mode", "risk_only"))
        semantic_qa_sample_rate = float(qa_settings.get("sample_rate", 0.05) or 0.05)
        semantic_qa_fail_closed = bool(qa_settings.get("fail_closed", True))
        structured_enabled = _supports_chapter_context(
            phase_b.run_phase_b_for_page
        )
        chapter_context = None
        if structured_enabled:
            context_dir = out_dir / "contexts"
            context_dir.mkdir(parents=True, exist_ok=True)
            context_path = context_dir / f"{source_lang}--{target_lang}.json"
            legacy_context_path = out_dir / "chapter_context.json"
            if context_path.is_file():
                existing_context = ChapterContext.read_json(
                    context_path
                ).rebased_for_languages(source_lang, target_lang)
            elif legacy_context_path.is_file():
                legacy_context = ChapterContext.read_json(legacy_context_path)
                existing_context = (
                    legacy_context
                    if legacy_context.source_language == source_lang
                    and legacy_context.target_language == target_lang
                    else ChapterContext(
                        source_language=source_lang,
                        target_language=target_lang,
                    )
                )
            else:
                existing_context = ChapterContext(
                    source_language=source_lang,
                    target_language=target_lang,
                )
            sources = chapter_sources(item.metadata for item in prepared)
            has_context_text = any(page.source_char_count for page in sources)
            job.events.put(JobEvent(type="context_started", job_id=job.job_id, total=event_total, message="Xây dựng chapter context (text-only)", progress=0.45, target_language=target_lang, job_kind="translate", chapter_state="running"))
            if has_context_text:
                try:
                    requester = create_structured_text_requester(
                        provider,
                        style,
                        source_lang=source_lang,
                        target_lang=target_lang,
                    )
                    from pipeline.usage import usage_scope

                    with usage_scope(chapter_dir=out_dir, stage="context"):
                        chapter_context = build_chapter_context(
                            sources,
                            requester,
                            user_context=existing_context,
                            scene_persona_enabled=scene_persona_enabled,
                        )
                except Exception as context_exc:
                    chapter_context = existing_context
                    job.events.put(JobEvent(type="context_degraded", job_id=job.job_id, total=event_total, message=f"Context analysis fallback: {context_exc}", progress=0.48, target_language=target_lang, job_kind="translate", chapter_state="running"))
            else:
                chapter_context = existing_context
            chapter_context.write_json(context_path)
            job.events.put(JobEvent(type="context_done", job_id=job.job_id, total=event_total, message="Đã lưu chapter_context.json", progress=0.50, target_language=target_lang, job_kind="translate", chapter_state="running"))

        def _run_phase_b_item(index: int, item: _PreparedPage):
            from pipeline.usage import usage_scope

            with usage_scope(chapter_dir=out_dir, stage="translate"):
                return _run_phase_b_item_inner(index, item)

        def _run_phase_b_item_inner(index: int, item: _PreparedPage):
            metadata = item.metadata
            previous_page = prepared[index - 1].metadata if index > 0 else None
            next_page = prepared[index + 1].metadata if index + 1 < event_total else None
            if structured_enabled:
                phase_b_kwargs = {
                    "chapter_context": chapter_context,
                    "previous_page": previous_page,
                    "next_page": next_page,
                }
                if _supports_parameter(phase_b.run_phase_b_for_page, "chapter_pages"):
                    phase_b_kwargs["chapter_pages"] = [entry.metadata for entry in prepared]
                if _supports_parameter(phase_b.run_phase_b_for_page, "scene_persona_enabled"):
                    phase_b_kwargs["scene_persona_enabled"] = scene_persona_enabled
                if _supports_parameter(phase_b.run_phase_b_for_page, "rolling_state_enabled"):
                    phase_b_kwargs["rolling_state_enabled"] = rolling_state_enabled
                if _supports_parameter(phase_b.run_phase_b_for_page, "semantic_qa_mode"):
                    phase_b_kwargs["semantic_qa_mode"] = semantic_qa_mode
                if _supports_parameter(phase_b.run_phase_b_for_page, "semantic_qa_sample_rate"):
                    phase_b_kwargs["semantic_qa_sample_rate"] = semantic_qa_sample_rate
                if _supports_parameter(phase_b.run_phase_b_for_page, "semantic_qa_fail_closed"):
                    phase_b_kwargs["semantic_qa_fail_closed"] = semantic_qa_fail_closed
                if _supports_parameter(phase_b.run_phase_b_for_page, "source_lang"):
                    phase_b_kwargs["source_lang"] = source_lang
                if _supports_parameter(phase_b.run_phase_b_for_page, "ignore_review_warnings"):
                    phase_b_kwargs["ignore_review_warnings"] = ignore_review_warnings
                return phase_b.run_phase_b_for_page(
                    metadata,
                    out_dir,
                    target_lang,
                    style,
                    provider,
                    **phase_b_kwargs,
                )
            phase_b_kwargs = {}
            if _supports_parameter(phase_b.run_phase_b_for_page, "ignore_review_warnings"):
                phase_b_kwargs["ignore_review_warnings"] = ignore_review_warnings
            if focus_region_ids is not None and _supports_parameter(phase_b.run_phase_b_for_page, "focus_region_ids"):
                phase_b_kwargs["focus_region_ids"] = focus_region_ids
            return phase_b.run_phase_b_for_page(
                metadata,
                out_dir,
                target_lang,
                style,
                provider,
                **phase_b_kwargs,
            )

        def _finalize_phase_b_item(index: int, item: _PreparedPage, phase_b_result) -> None:
            metadata = item.metadata
            progress = 0.50 + (index / max(event_total, 1)) * 0.50
            if structured_enabled and chapter_context is not None and rolling_state_enabled:
                chapter_context.write_json(context_path)
            page_diagnostics = _phase_b_diagnostics_payload(phase_b_result)
            if page_diagnostics is not None:
                collected_page_diagnostics.append(page_diagnostics)
            if metadata.regions:
                translated_count = sum(1 for bubble in phase_b_result.bubbles if bubble.text_vi.strip())
                eligible_count = len(translation_candidate_regions(metadata))
                review_count = sum(
                    bool(effective_review_reasons_for_target(region, target_lang))
                    or (
                        region.processing_state == "review"
                        and not region.review_reasons
                    )
                    for region in metadata.regions
                )
                preserved_count = max(0, len(metadata.regions) - translated_count)
                if isinstance(page_diagnostics, dict):
                    diagnostic_counts = page_diagnostics.get("counts") or {}
                    translated_count = int(diagnostic_counts.get("translated", translated_count))
                    eligible_count = int(diagnostic_counts.get("eligible", eligible_count))
                    review_count = int(diagnostic_counts.get("review", review_count))
                    preserved_count = int(diagnostic_counts.get("preserved", preserved_count))
                job.events.put(JobEvent(type="translate_done", job_id=job.job_id, page=item.event_page, total=event_total, message=f"Dịch xong ({translated_count}/{eligible_count} đủ điều kiện · {review_count} review · {preserved_count} giữ gốc)", progress=min(0.98, progress + 0.35 / max(event_total, 1)), diagnostics=page_diagnostics, target_language=target_lang, job_kind="translate", chapter_state="running"))
                job.events.put(JobEvent(type="render_started", job_id=job.job_id, page=item.event_page, total=event_total, message="Render text ...", progress=min(0.99, progress + 0.40 / max(event_total, 1)), target_language=target_lang, job_kind="translate", chapter_state="running"))

            out_path = out_dir / item.page_label
            shutil.copy2(phase_b_result.output_path, out_path)
            record_render(out_dir, metadata.page_id, target_lang)
            message = "Không có text, giữ nguyên ảnh gốc" if not metadata.regions else f"Lưu: {out_path.name}"
            job.events.put(
                JobEvent(
                    type="page_done",
                    job_id=job.job_id,
                    page=item.event_page,
                    total=event_total,
                    message=message,
                    image_path=str(out_path),
                    progress=item.input_page / max(input_total, 1),
                    page_name=item.page_label,
                    source_image_path=item.source_image_path,
                    bubbles=phase_b_result.bubbles,
                    page_id=metadata.page_id,
                    diagnostics=page_diagnostics,
                    target_language=target_lang,
                    job_kind="translate",
                    chapter_state="running",
                )
            )

        collected_page_diagnostics: list[object] = []
        can_parallelize_phase_b = (not structured_enabled or not rolling_state_enabled) and event_total > 1
        if can_parallelize_phase_b:
            max_workers = min(4, event_total)
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {}
                next_to_submit = 0
                while next_to_submit < min(max_workers, event_total):
                    futures[next_to_submit] = executor.submit(_run_phase_b_item, next_to_submit, prepared[next_to_submit])
                    next_to_submit += 1
                for index, item in enumerate(prepared):
                    if job.cancelled:
                        for pending in futures.values():
                            pending.cancel()
                        job.events.put(JobEvent(type="cancelled", job_id=job.job_id, page=item.event_page, total=event_total, message="Đã hủy", target_language=target_lang, job_kind="translate", chapter_state="partial"))
                        return
                    progress = 0.50 + (index / max(event_total, 1)) * 0.50
                    if item.metadata.regions:
                        job.events.put(JobEvent(type="translate_started", job_id=job.job_id, page=item.event_page, total=event_total, message=f"Phase B · dịch [{provider}] ...", progress=progress, page_name=item.page_label, page_id=item.metadata.page_id, target_language=target_lang, job_kind="translate", chapter_state="running"))
                    phase_b_result = futures.pop(index).result()
                    if not job.cancelled and next_to_submit < event_total:
                        futures[next_to_submit] = executor.submit(_run_phase_b_item, next_to_submit, prepared[next_to_submit])
                        next_to_submit += 1
                    _finalize_phase_b_item(index, item, phase_b_result)
        else:
            for index, item in enumerate(prepared):
                if job.cancelled:
                    job.events.put(JobEvent(type="cancelled", job_id=job.job_id, page=item.event_page, total=event_total, message="Đã hủy", target_language=target_lang, job_kind="translate", chapter_state="partial"))
                    return
                progress = 0.50 + (index / max(event_total, 1)) * 0.50
                if item.metadata.regions:
                    job.events.put(JobEvent(type="translate_started", job_id=job.job_id, page=item.event_page, total=event_total, message=f"Phase B · dịch [{provider}] ...", progress=progress, page_name=item.page_label, page_id=item.metadata.page_id, target_language=target_lang, job_kind="translate", chapter_state="running"))
                phase_b_result = _run_phase_b_item(index, item)
                _finalize_phase_b_item(index, item, phase_b_result)

        completed_event = {
            "type": "completed",
            "job_id": job.job_id,
            "total": output_page_num,
            "message": f"Hoàn tất: {output_page_num}/{output_page_num} trang",
            "progress": 1.0,
            "target_language": target_lang,
            "job_kind": "translate",
            "chapter_state": "complete",
            "backup_path": str(backup_path) if backup_path else None,
        }
        chapter_diagnostics = _aggregate_page_diagnostics(
            collected_page_diagnostics
        )
        if chapter_diagnostics is not None:
            completed_event["diagnostics"] = chapter_diagnostics
        job.events.put(JobEvent(**completed_event))
    except Exception as exc:
        job.error = str(exc)
        job.events.put(JobEvent(type="failed", job_id=job.job_id, message=str(exc), error=str(exc), progress=0.0, target_language=target_lang, job_kind="translate", chapter_state="partial", backup_path=str(backup_path) if backup_path else None))
    finally:
        job.done = True
