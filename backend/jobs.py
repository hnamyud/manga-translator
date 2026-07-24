from __future__ import annotations

import copy
import inspect
import json
import re
import shutil
import uuid
import zipfile
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from queue import Queue

from backend.schemas import JobEvent
from pipeline.translate import (
    effective_review_reasons_for_target,
    render_processing_enabled_for_target,
    translation_candidate_regions,
)

ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
PAGE_MANIFEST_SCHEMA_VERSION = 1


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


def _write_page_manifest(
    chapter_dir: Path,
    folder_path: str,
    pages: list[dict[str, object]],
) -> None:
    payload = {
        "schema_version": PAGE_MANIFEST_SCHEMA_VERSION,
        "source_folder_name": Path(folder_path).name,
        "pages": pages,
    }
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
    manga_name = Path(folder_path).name
    out_dir = output_dir / manga_name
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
    archive_path = output_dir / f"{manga_name}{ext}"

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


def export_archive_with_summary(folder_path: str, fmt: str, target_lang: str = "vi") -> ExportArchiveResult:
    """Create an archive and report unresolved regions without blocking export.

    ``export_archive`` intentionally retains its historical ``Path`` return
    type for callers outside the HTTP API.
    """

    chapter_dir = get_output_dir() / Path(folder_path).name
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

    ext = ".cbz" if fmt.upper() == "CBZ" else ".zip"
    archive_path = get_output_dir() / f"{Path(folder_path).name}-{target_lang}{ext}"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for image in exported_images:
            safe_bytes = safe_pages.get(image.name)
            if safe_bytes is None:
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


class JobManager:
    def __init__(self) -> None:
        self._jobs: dict[str, JobState] = {}

    def create_job(self) -> JobState:
        job = JobState(job_id=str(uuid.uuid4()))
        self._jobs[job.job_id] = job
        return job

    def get_job(self, job_id: str) -> JobState | None:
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
    return callable_obj(image_path, output_dir, page_number, **kwargs)


def run_translation_job(
    job: JobState,
    folder_path: str,
    style: str,
    provider: str,
    source_lang: str = "ja",
    reading_direction: str = "rtl",
    target_lang: str = "vi",
    ignore_review_warnings: bool = False,
) -> None:
    from pipeline import phase_b
    from pipeline.chapter_context import (
        ChapterContext,
        build_chapter_context,
        chapter_sources,
    )
    from pipeline.phase_a import run_phase_a_for_image
    from pipeline.translate import create_structured_text_requester

    try:
        images = scan_images(folder_path)
        manga_name = Path(folder_path).name
        out_dir = get_output_dir() / manga_name
        out_dir.mkdir(parents=True, exist_ok=True)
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
            )
        )

        prepared: list[_PreparedPage] = []
        manifest_pages: list[dict[str, object]] = []
        output_page_num = 0
        for idx, img_path in enumerate(images):
            if job.cancelled:
                job.events.put(JobEvent(type="cancelled", job_id=job.job_id, page=idx + 1, total=input_total, message="Đã hủy", target_language=target_lang))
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

                job.events.put(JobEvent(type="page_started", job_id=job.job_id, page=event_page, total=input_total, message=f"Phase A · trang {event_page}: {page_label}", progress=base_progress, page_name=page_label, source_image_path=event_source_image_path, page_id=metadata.page_id, target_language=target_lang))

                if metadata.regions:
                    job.events.put(JobEvent(type="ocr_started", job_id=job.job_id, page=event_page, total=input_total, message="OCR ...", progress=base_progress, target_language=target_lang))
                    job.events.put(JobEvent(type="ocr_done", job_id=job.job_id, page=event_page, total=input_total, message=f"{len(metadata.regions)} region(s) found", progress=base_progress + 0.10 / max(input_total, 1), target_language=target_lang))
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

        event_total = len(prepared)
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
            job.events.put(JobEvent(type="context_started", job_id=job.job_id, total=event_total, message="Xây dựng chapter context (text-only)", progress=0.45, target_language=target_lang))
            if has_context_text:
                requester = create_structured_text_requester(
                    provider,
                    style,
                    source_lang=source_lang,
                    target_lang=target_lang,
                )
                chapter_context = build_chapter_context(
                    sources,
                    requester,
                    user_context=existing_context,
                )
            else:
                chapter_context = existing_context
            chapter_context.write_json(context_path)
            job.events.put(JobEvent(type="context_done", job_id=job.job_id, total=event_total, message="Đã lưu chapter_context.json", progress=0.50, target_language=target_lang))

        collected_page_diagnostics: list[object] = []
        for index, item in enumerate(prepared):
            if job.cancelled:
                job.events.put(JobEvent(type="cancelled", job_id=job.job_id, page=item.event_page, total=event_total, message="Đã hủy", target_language=target_lang))
                return
            metadata = item.metadata
            progress = 0.50 + (index / max(event_total, 1)) * 0.50
            if metadata.regions:
                job.events.put(JobEvent(type="translate_started", job_id=job.job_id, page=item.event_page, total=event_total, message=f"Phase B · dịch [{provider}] ...", progress=progress, page_name=item.page_label, page_id=metadata.page_id, target_language=target_lang))

            previous_page = prepared[index - 1].metadata if index > 0 else None
            next_page = prepared[index + 1].metadata if index + 1 < event_total else None
            if structured_enabled:
                phase_b_kwargs = {
                    "chapter_context": chapter_context,
                    "previous_page": previous_page,
                    "next_page": next_page,
                }
                if _supports_parameter(
                    phase_b.run_phase_b_for_page, "source_lang"
                ):
                    phase_b_kwargs["source_lang"] = source_lang
                if _supports_parameter(
                    phase_b.run_phase_b_for_page, "ignore_review_warnings"
                ):
                    phase_b_kwargs["ignore_review_warnings"] = (
                        ignore_review_warnings
                    )
                phase_b_result = phase_b.run_phase_b_for_page(
                    metadata,
                    out_dir,
                    target_lang,
                    style,
                    provider,
                    **phase_b_kwargs,
                )
            else:
                # Compatibility for third-party/test Phase B adapters.
                phase_b_kwargs = {}
                if _supports_parameter(
                    phase_b.run_phase_b_for_page, "ignore_review_warnings"
                ):
                    phase_b_kwargs["ignore_review_warnings"] = (
                        ignore_review_warnings
                    )
                phase_b_result = phase_b.run_phase_b_for_page(
                    metadata,
                    out_dir,
                    target_lang,
                    style,
                    provider,
                    **phase_b_kwargs,
                )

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
                    translated_count = int(
                        diagnostic_counts.get("translated", translated_count)
                    )
                    eligible_count = int(
                        diagnostic_counts.get("eligible", eligible_count)
                    )
                    review_count = int(
                        diagnostic_counts.get("review", review_count)
                    )
                    preserved_count = int(
                        diagnostic_counts.get("preserved", preserved_count)
                    )
                job.events.put(JobEvent(type="translate_done", job_id=job.job_id, page=item.event_page, total=event_total, message=f"Dịch xong ({translated_count}/{eligible_count} đủ điều kiện · {review_count} review · {preserved_count} giữ gốc)", progress=min(0.98, progress + 0.35 / max(event_total, 1)), diagnostics=page_diagnostics, target_language=target_lang))
                job.events.put(JobEvent(type="render_started", job_id=job.job_id, page=item.event_page, total=event_total, message="Render text ...", progress=min(0.99, progress + 0.40 / max(event_total, 1)), target_language=target_lang))

            out_path = out_dir / item.page_label
            shutil.copy2(phase_b_result.output_path, out_path)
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
                )
            )

        completed_event = {
            "type": "completed",
            "job_id": job.job_id,
            "total": output_page_num,
            "message": f"Hoàn tất: {output_page_num}/{output_page_num} trang",
            "progress": 1.0,
            "target_language": target_lang,
        }
        chapter_diagnostics = _aggregate_page_diagnostics(
            collected_page_diagnostics
        )
        if chapter_diagnostics is not None:
            completed_event["diagnostics"] = chapter_diagnostics
        job.events.put(JobEvent(**completed_event))
    except Exception as exc:
        job.error = str(exc)
        job.events.put(JobEvent(type="failed", job_id=job.job_id, message=str(exc), error=str(exc), progress=0.0, target_language=target_lang))
    finally:
        job.done = True
