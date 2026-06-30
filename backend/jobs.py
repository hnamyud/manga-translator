from __future__ import annotations

import shutil
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from queue import Queue

from backend.schemas import JobEvent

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
    exported_images = [
        img
        for img in out_dir.iterdir()
        if img.is_file() and not img.name.startswith(".") and img.suffix.lower() in IMAGE_EXTS
    ] if out_dir.is_dir() else []
    if not exported_images:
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
    from pipeline import phase_b
    from pipeline.phase_a import run_phase_a_for_image

    try:
        images = scan_images(folder_path)
        manga_name = Path(folder_path).name
        out_dir = get_output_dir() / manga_name
        out_dir.mkdir(parents=True, exist_ok=True)
        original_copy_dir = out_dir / ".original"
        original_copy_dir.mkdir(parents=True, exist_ok=True)

        total = len(images)
        job.events.put(JobEvent(type="started", job_id=job.job_id, total=total, message="Bắt đầu dịch"))

        output_page_num = 0
        for idx, img_path in enumerate(images):
            if job.cancelled:
                job.events.put(JobEvent(type="cancelled", job_id=job.job_id, page=idx + 1, total=total, message="Đã hủy"))
                return

            page_num = idx + 1
            base_progress = idx / total

            source_image_path = original_copy_dir / img_path.name
            shutil.copy2(img_path, source_image_path)

            metadata_pages = run_phase_a_for_image(img_path, out_dir, page_num)
            remaining_input_pages = len(images) - idx - 1
            event_total = output_page_num + len(metadata_pages) + remaining_input_pages

            for metadata in metadata_pages:
                output_page_num += 1
                event_page = output_page_num
                page_label = f"{Path(img_path.name).stem}.png" if len(metadata_pages) == 1 else f"{metadata.page_id}.png"
                is_single_empty_page = len(metadata_pages) == 1 and not metadata.regions
                event_source_image_path = None if is_single_empty_page else str(source_image_path) if len(metadata_pages) == 1 else metadata.image_path

                job.events.put(JobEvent(type="page_started", job_id=job.job_id, page=event_page, total=event_total, message=f"Trang {event_page}: {page_label}", progress=base_progress, page_name=page_label, source_image_path=event_source_image_path, page_id=metadata.page_id))

                if metadata.regions:
                    job.events.put(JobEvent(type="ocr_started", job_id=job.job_id, page=event_page, total=event_total, message="OCR ...", progress=base_progress + 0.1 / total))
                    job.events.put(JobEvent(type="ocr_done", job_id=job.job_id, page=event_page, total=event_total, message=f"{len(metadata.regions)} bubble(s) found", progress=base_progress + 0.2 / total))
                    job.events.put(JobEvent(type="inpaint_done", job_id=job.job_id, page=event_page, total=event_total, message="Xóa text xong", progress=base_progress + 0.45 / total))

                    job.events.put(JobEvent(type="translate_started", job_id=job.job_id, page=event_page, total=event_total, message=f"Dịch [{provider}] ...", progress=base_progress + 0.5 / total))

                phase_b_result = phase_b.run_phase_b_for_page(metadata, out_dir, "vi", style, provider)

                if metadata.regions:
                    translated_count = sum(1 for bubble in phase_b_result.bubbles if bubble.text_vi.strip())
                    job.events.put(JobEvent(type="translate_done", job_id=job.job_id, page=event_page, total=event_total, message=f"Dịch xong ({translated_count}/{len(metadata.regions)} bubbles)", progress=base_progress + 0.75 / total))
                    job.events.put(JobEvent(type="render_started", job_id=job.job_id, page=event_page, total=event_total, message="Render text ...", progress=base_progress + 0.8 / total))

                out_path = out_dir / page_label
                shutil.copy2(phase_b_result.output_path, out_path)

                message = "Không có text, giữ nguyên ảnh gốc" if not metadata.regions else f"Lưu: {out_path.name}"
                job.events.put(JobEvent(type="page_done", job_id=job.job_id, page=event_page, total=event_total, message=message, image_path=str(out_path), progress=page_num / total, page_name=page_label, source_image_path=event_source_image_path, bubbles=phase_b_result.bubbles, page_id=metadata.page_id))

        job.events.put(JobEvent(type="completed", job_id=job.job_id, total=output_page_num, message=f"Hoàn tất: {output_page_num}/{output_page_num} trang", progress=1.0))
    except Exception as exc:
        job.error = str(exc)
        job.events.put(JobEvent(type="failed", job_id=job.job_id, message=str(exc), error=str(exc), progress=0.0))
    finally:
        job.done = True
