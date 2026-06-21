from __future__ import annotations

import shutil
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from queue import Queue

import cv2

from backend.schemas import BubbleTranslation, JobEvent

ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}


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
        key=lambda file: file.name,
    )
    if not files:
        raise ValueError(f"Không tìm thấy ảnh trong: {folder}")
    return files


def export_archive(folder_path: str, fmt: str) -> Path:
    output_dir = get_output_dir()
    manga_name = Path(folder_path).name
    out_dir = output_dir / manga_name
    if not out_dir.is_dir() or not any(out_dir.iterdir()):
        raise ValueError("Chưa có kết quả dịch. Hãy dịch trước khi export.")

    ext = ".cbz" if fmt.upper() == "CBZ" else ".zip"
    archive_path = output_dir / f"{manga_name}{ext}"

    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for img in sorted(out_dir.iterdir()):
            if not img.is_file():
                continue
            if img.name.startswith("."):
                continue
            if img.suffix.lower() in IMAGE_EXTS:
                zf.write(img, img.name)

    return archive_path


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


def run_translation_job(job: JobState, folder_path: str, style: str, provider: str) -> None:
    from pipeline.inpaint import remove_text
    from pipeline.ocr import extract_text
    from pipeline.render import render_text
    from pipeline.translate import translate_page

    try:
        images = scan_images(folder_path)
        manga_name = Path(folder_path).name
        out_dir = get_output_dir() / manga_name
        out_dir.mkdir(parents=True, exist_ok=True)
        original_copy_dir = out_dir / ".original"
        original_copy_dir.mkdir(parents=True, exist_ok=True)

        total = len(images)
        job.events.put(JobEvent(type="started", job_id=job.job_id, total=total, message="Bắt đầu dịch"))

        for idx, img_path in enumerate(images):
            if job.cancelled:
                job.events.put(JobEvent(type="cancelled", job_id=job.job_id, page=idx, total=total, message="Đã hủy"))
                return

            page_num = idx + 1
            base_progress = idx / total

            job.events.put(JobEvent(type="ocr_started", job_id=job.job_id, page=page_num, total=total, message="OCR ...", progress=base_progress))
            bubbles = extract_text(img_path)
            job.events.put(JobEvent(type="ocr_done", job_id=job.job_id, page=page_num, total=total, message=f"{len(bubbles)} bubble(s) found", progress=base_progress + 0.2 / total))

            if not bubbles:
                out_path = out_dir / img_path.name
                shutil.copy2(img_path, out_path)
                job.events.put(JobEvent(type="page_started", job_id=job.job_id, page=page_num, total=total, message=f"Trang {page_num}: {img_path.name}", progress=base_progress, page_name=img_path.name, source_image_path=None))
                job.events.put(JobEvent(type="page_done", job_id=job.job_id, page=page_num, total=total, message="Không có text, giữ nguyên ảnh gốc", image_path=str(out_path), progress=page_num / total, page_name=img_path.name, source_image_path=None, bubbles=[]))
                continue

            source_image_path = original_copy_dir / img_path.name
            shutil.copy2(img_path, source_image_path)
            job.events.put(JobEvent(type="page_started", job_id=job.job_id, page=page_num, total=total, message=f"Trang {page_num}: {img_path.name}", progress=base_progress, page_name=img_path.name, source_image_path=str(source_image_path)))

            job.events.put(JobEvent(type="inpaint_started", job_id=job.job_id, page=page_num, total=total, message="Xóa text gốc ...", progress=base_progress + 0.25 / total))
            inpainted = remove_text(img_path, bubbles)
            job.events.put(JobEvent(type="inpaint_done", job_id=job.job_id, page=page_num, total=total, message="Xóa text xong", progress=base_progress + 0.45 / total))

            job.events.put(JobEvent(type="translate_started", job_id=job.job_id, page=page_num, total=total, message=f"Dịch [{provider}] ...", progress=base_progress + 0.5 / total))
            translations = translate_page(img_path, bubbles, style, provider=provider)
            job.events.put(JobEvent(type="translate_done", job_id=job.job_id, page=page_num, total=total, message=f"Dịch xong ({len(translations)}/{len(bubbles)} bubbles)", progress=base_progress + 0.75 / total))

            job.events.put(JobEvent(type="render_started", job_id=job.job_id, page=page_num, total=total, message="Render text ...", progress=base_progress + 0.8 / total))
            final = render_text(inpainted, translations, bubbles)

            out_path = out_dir / img_path.name
            cv2.imwrite(str(out_path), final)
            page_bubbles = [
                BubbleTranslation(id=b.id, text_jp=b.text_jp, text_vi=translations.get(b.id, ""))
                for b in bubbles
            ]
            job.events.put(JobEvent(type="page_done", job_id=job.job_id, page=page_num, total=total, message=f"Lưu: {out_path.name}", image_path=str(out_path), progress=page_num / total, page_name=img_path.name, source_image_path=str(source_image_path), bubbles=page_bubbles))

        job.events.put(JobEvent(type="completed", job_id=job.job_id, total=total, message=f"Hoàn tất: {total}/{total} trang", progress=1.0))
    except Exception as exc:
        job.error = str(exc)
        job.events.put(JobEvent(type="failed", job_id=job.job_id, message=str(exc), error=str(exc), progress=0.0))
    finally:
        job.done = True
