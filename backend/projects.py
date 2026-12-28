"""Stable source-folder to output-directory ownership.

The source path is the identity; the output directory name is only a label.
Legacy outputs are adopted only when their original image copies prove that
they belong to the requested source folder.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import uuid
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
_lock = RLock()
_SCHEMA = 1


def source_key(folder_path: str) -> str:
    path = Path(folder_path).expanduser().resolve()
    return os.path.normcase(str(path)).casefold()


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) and value.get("schema_version") == _SCHEMA else None
    except (OSError, ValueError):
        return None


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _source_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        (item for item in folder.iterdir() if item.is_file() and item.suffix.lower() in IMAGE_EXTS),
        key=lambda item: item.name.casefold(),
    )


def _legacy_matches(folder: Path, output: Path) -> bool:
    source = _source_images(folder)
    original_dir = output / ".original"
    if not source or not original_dir.is_dir():
        return False
    originals = _source_images(original_dir)
    source_by_name = {item.name.casefold(): item for item in source}
    originals_by_name = {item.name.casefold(): item for item in originals}
    page_manifest_path = output / "page_manifest.json"
    partial = False
    if page_manifest_path.exists():
        try:
            payload = json.loads(page_manifest_path.read_text(encoding="utf-8"))
            pages = payload["pages"]
            if payload.get("schema_version") != 1 or not isinstance(pages, list) or not pages:
                return False
            partial = payload.get("phase_a_status") in {"partial", "running"}
            for entry in pages:
                if not isinstance(entry, dict):
                    return False
                source_filename = entry.get("source_filename")
                page_id = entry.get("page_id")
                if (
                    not isinstance(source_filename, str)
                    or source_filename.casefold() not in source_by_name
                    or source_filename.casefold() not in originals_by_name
                    or not isinstance(page_id, str)
                    or not re.fullmatch(r"[A-Za-z0-9_-]+", page_id)
                    or not (output / "metadata" / f"{page_id}.json").is_file()
                ):
                    return False
        except (OSError, ValueError, KeyError, TypeError):
            return False
    if len(source_by_name) != len(source) or len(originals_by_name) != len(originals):
        return False
    if partial:
        if not originals_by_name.keys() <= source_by_name.keys():
            return False
    elif source_by_name.keys() != originals_by_name.keys():
        return False
    return all(
        source_by_name[name].stat().st_size == copy.stat().st_size
        and _hash(source_by_name[name]) == _hash(copy)
        for name, copy in originals_by_name.items()
    )


def source_matches_saved_originals(folder_path: str, chapter_dir: Path) -> bool:
    """Cheap on unchanged files; hash whenever copy metadata differs."""
    if not Path(folder_path).is_dir():
        return True  # offline source; artifacts remain inspectable, jobs still require source
    original_dir = chapter_dir / ".original"
    originals = _source_images(original_dir)
    if not originals:
        return True  # new project, Phase A has not committed originals yet
    source_files = _source_images(Path(folder_path))
    current = {item.name.casefold(): item for item in source_files}
    saved = {item.name.casefold(): item for item in originals}
    manifest = chapter_dir / "page_manifest.json"
    try:
        status = json.loads(manifest.read_text(encoding="utf-8")).get("phase_a_status") if manifest.is_file() else None
    except (OSError, ValueError, TypeError):
        status = None
    subset_allowed = status in {"partial", "running"}
    if len(current) != len(source_files) or len(saved) != len(originals):
        return False
    if not (saved.keys() <= current.keys() if subset_allowed else current.keys() == saved.keys()):
        return False
    for name, copy in saved.items():
        source = current[name]
        source_stat, copy_stat = source.stat(), copy.stat()
        if source_stat.st_size != copy_stat.st_size:
            return False
        if source_stat.st_mtime_ns != copy_stat.st_mtime_ns and _hash(source) != _hash(copy):
            return False
    return True


def project_warning(chapter_dir: Path) -> str | None:
    manifest = _json(chapter_dir / "project.json")
    value = manifest.get("legacy_conflict") if manifest else None
    return value if isinstance(value, str) else None


def record_render(chapter_dir: Path, page_id: str, target_lang: str) -> None:
    metadata_path = chapter_dir / "metadata" / f"{page_id}.json"
    final_path = chapter_dir / target_lang / f"{page_id}.png"
    if not metadata_path.is_file() or not final_path.is_file():
        return
    with _lock:
        path = chapter_dir / "render_receipts.json"
        payload = _json(path) or {"schema_version": _SCHEMA, "targets": {}}
        targets = payload.setdefault("targets", {})
        targets.setdefault(target_lang, {})[page_id] = _hash(metadata_path)
        _atomic_json(path, payload)


def _initialize_legacy_receipts(chapter_dir: Path) -> dict:
    path = chapter_dir / "render_receipts.json"
    with _lock:
        existing = _json(path)
        if existing is not None:
            return existing
        targets: dict[str, dict[str, str]] = {}
        for directory in chapter_dir.iterdir():
            if not directory.is_dir() or not re.fullmatch(r"[a-z]{2,8}", directory.name):
                continue
            for image in directory.glob("*.png"):
                metadata = chapter_dir / "metadata" / f"{image.stem}.json"
                if metadata.is_file():
                    targets.setdefault(directory.name, {})[image.stem] = _hash(metadata)
        receipts = {"schema_version": _SCHEMA, "targets": targets}
        _atomic_json(path, receipts)
        return receipts


def rendered_path(chapter_dir: Path, page_id: str, target_lang: str) -> Path | None:
    final_path = chapter_dir / target_lang / f"{page_id}.png"
    metadata_path = chapter_dir / "metadata" / f"{page_id}.json"
    if not final_path.is_file() or not metadata_path.is_file():
        return None
    receipts_path = chapter_dir / "render_receipts.json"
    receipts = _json(receipts_path)
    if receipts is None:
        # Existing outputs predate render receipts. The final image is the
        # best available legacy evidence; subsequent edits will be tracked.
        receipts = _initialize_legacy_receipts(chapter_dir)
    expected = receipts.get("targets", {}).get(target_lang, {}).get(page_id)
    return final_path if expected == _hash(metadata_path) else None


def _safe_child(output_root: Path, directory_name: str) -> Path | None:
    if not directory_name or Path(directory_name).name != directory_name:
        return None
    candidate = (output_root / directory_name).resolve()
    return candidate if candidate.parent == output_root.resolve() else None


def resolve_project_dir(folder_path: str, output_root: Path) -> Path:
    """Find or assign an output directory without moving existing page data."""
    folder = Path(folder_path).expanduser().resolve()
    key = source_key(folder_path)
    output_root = output_root.resolve()
    registry_path = output_root.parent / "projects.json"
    with _lock:
        registry = _json(registry_path) or {"schema_version": _SCHEMA, "projects": {}}
        projects = registry.get("projects")
        if not isinstance(projects, dict):
            projects = {}
            registry["projects"] = projects

        entry = projects.get(key)
        if isinstance(entry, dict):
            assigned = _safe_child(output_root, str(entry.get("directory") or ""))
            if assigned is not None:
                manifest = _json(assigned / "project.json")
                if manifest and manifest.get("source_key") == key:
                    return assigned

        # The per-project manifest is authoritative when the index is lost.
        if output_root.is_dir():
            for candidate in output_root.iterdir():
                if not candidate.is_dir() or _safe_child(output_root, candidate.name) is None:
                    continue
                manifest = _json(candidate / "project.json")
                if manifest and manifest.get("source_key") == key:
                    projects[key] = {"id": manifest.get("id"), "directory": candidate.name}
                    _atomic_json(registry_path, registry)
                    return candidate

        # Existing unclaimed basename output can be attached only after an
        # exact byte-for-byte check against its saved originals.
        legacy = _safe_child(output_root, folder.name)
        if not folder.is_dir() and legacy is not None and legacy.is_dir() and not (legacy / "project.json").exists():
            # Compatibility for inspecting pre-project artifacts when the
            # source drive is temporarily unavailable. Never claim ownership.
            return legacy
        if not _source_images(folder):
            # Paths arrive on every keystroke. Do not create projects for
            # incomplete paths or directories without manga pages.
            return output_root / f"__unassigned_{hashlib.sha256(key.encode()).hexdigest()[:16]}"
        if legacy is not None and legacy.is_dir() and (legacy / "project.json").exists():
            legacy = None  # another project owns this directory
        legacy_conflict = None
        if legacy is not None and legacy.is_dir() and any(legacy.iterdir()):
            if _legacy_matches(folder, legacy):
                chosen = legacy
                _initialize_legacy_receipts(chosen)
            else:
                legacy_conflict = (
                    f"Output cũ '{legacy.name}' không khớp hoặc không đủ dữ liệu xác minh nguồn; "
                    "đã tạo project mới, không thay đổi output cũ."
                )
                chosen = None
        else:
            chosen = None
        if chosen is None:
            label = re.sub(r"[^\w.-]+", "-", folder.name, flags=re.UNICODE).strip(".-") or "project"
            chosen = legacy if legacy is not None and not legacy.exists() else output_root / f"{label}--{uuid.uuid4().hex[:12]}"

        project_id = uuid.uuid4().hex
        _atomic_json(chosen / "project.json", {
            "schema_version": _SCHEMA,
            "id": project_id,
            "source_key": key,
            "source_path": str(folder),
            "legacy_conflict": legacy_conflict,
        })
        projects[key] = {"id": project_id, "directory": chosen.name}
        _atomic_json(registry_path, registry)
        return chosen


def _summary(chapter_dir: Path, manifest: dict) -> dict:
    source_path = manifest.get("source_path")
    source_path = source_path if isinstance(source_path, str) else ""
    source = Path(source_path) if source_path else None
    source_images = _source_images(source) if source else []
    available = bool(source_images)
    page_manifest = _json(chapter_dir / "page_manifest.json")
    pages = page_manifest.get("pages") if page_manifest else None
    page_count = len(pages) if isinstance(pages, list) else len(source_images)
    phase_a_status = page_manifest.get("phase_a_status", "none") if page_manifest else "none"
    opened = manifest.get("last_opened_at")
    if not isinstance(opened, str):
        opened = None
    warning = manifest.get("legacy_conflict")
    if not available:
        warning = "Thư mục manga gốc không tồn tại hoặc không còn ảnh. Output được giữ nguyên."
    return {
        "id": manifest["id"],
        "name": source.name if source else chapter_dir.name,
        "folder_path": source_path,
        "source_available": available,
        "page_count": page_count,
        "phase_a_status": phase_a_status,
        "last_opened_at": opened,
        "warning": warning if isinstance(warning, str) else None,
    }


def list_projects(output_root: Path) -> list[dict]:
    """Manifest-only listing; never hash source images or initialize a project."""
    if not output_root.is_dir():
        return []
    result = []
    for chapter_dir in output_root.iterdir():
        if not chapter_dir.is_dir() or _safe_child(output_root, chapter_dir.name) is None:
            continue
        manifest = _json(chapter_dir / "project.json")
        if not manifest or not isinstance(manifest.get("id"), str):
            continue
        result.append(_summary(chapter_dir, manifest))
    return sorted(result, key=lambda entry: (entry["last_opened_at"] or "", entry["id"]), reverse=True)


def open_project(folder_path: str, output_root: Path) -> dict:
    if not folder_path.strip():
        raise ValueError("Cần nhập đường dẫn thư mục manga.")
    folder = Path(folder_path.strip()).expanduser().resolve()
    if not folder.is_dir():
        raise FileNotFoundError("Thư mục manga không tồn tại.")
    if not _source_images(folder):
        raise ValueError("Thư mục manga không có ảnh được hỗ trợ.")
    with _lock:
        chapter_dir = resolve_project_dir(str(folder), output_root)
        manifest_path = chapter_dir / "project.json"
        manifest = _json(manifest_path)
        if manifest is None:
            raise RuntimeError("Không thể mở manifest của project.")
        manifest["last_opened_at"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(manifest_path, manifest)
        return _summary(chapter_dir, manifest)


def delete_project(project_id: str, output_root: Path, *, deletion_guard=None) -> None:
    """Delete only manifest-owned output and its exports, never source images."""
    output_root = output_root.resolve()
    with _lock:
        for entry in output_root.iterdir() if output_root.is_dir() else []:
            chapter_dir = _safe_child(output_root, entry.name)
            # Windows reparse points include junctions (Python 3.11 has no is_junction).
            if chapter_dir is None or not chapter_dir.is_dir() or entry.is_symlink() or getattr(entry.lstat(), "st_file_attributes", 0) & 0x400:
                continue
            manifest = _json(chapter_dir / "project.json")
            if manifest and manifest.get("id") == project_id:
                break
        else:
            raise FileNotFoundError("Project không tồn tại.")

        source_path = manifest.get("source_path")
        if not isinstance(source_path, str) or not source_path:
            raise ValueError("Project thiếu đường dẫn nguồn; không thể xóa an toàn.")
        source = Path(source_path).resolve()
        if source.is_relative_to(chapter_dir):
            raise ValueError("Thư mục nguồn nằm trong output của project; không thể xóa an toàn.")

        # Current exports include a language suffix; older exports do not.
        exports = [
            entry for entry in output_root.iterdir()
            if entry.is_file() and re.fullmatch(
                re.escape(chapter_dir.name) + r"(?:-[a-z]{2,8})?\.(?:zip|cbz)", entry.name
            )
        ]
        if any(source == entry.resolve() or source.is_relative_to(entry.resolve()) for entry in exports):
            raise ValueError("Output trùng đường dẫn nguồn; không thể xóa an toàn.")
        guard = deletion_guard(chapter_dir) if deletion_guard else nullcontext()
        with guard:
            for archive in exports:
                archive.unlink()
            shutil.rmtree(chapter_dir)
            registry_path = output_root.parent / "projects.json"
            registry = _json(registry_path)
            if registry and isinstance(registry.get("projects"), dict):
                registry["projects"] = {
                    key: value for key, value in registry["projects"].items()
                    if not isinstance(value, dict) or value.get("id") != project_id
                }
                _atomic_json(registry_path, registry)
