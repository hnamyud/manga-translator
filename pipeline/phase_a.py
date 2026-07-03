from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from pipeline.detect import detect_regions
from pipeline.inpaint import make_region_mask, remove_text_regions
from pipeline.models import PageMetadata, Region
from pipeline.ocr import recognize_regions
from pipeline.preprocess import preprocess_image
from pipeline.reading_order import apply_reading_order


def _write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def _detect_overlay(image: np.ndarray, regions: list[Region]) -> np.ndarray:
    overlay = image.copy()
    for region in regions:
        x1, y1, x2, y2 = region.bbox
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), thickness=2)
        for tx1, ty1, tx2, ty2 in region.text_boxes:
            cv2.rectangle(overlay, (tx1, ty1), (tx2, ty2), (0, 255, 0), thickness=2)
    return overlay


def run_phase_a_for_image(
    image_path: str | Path,
    chapter_dir: str | Path,
    page_index: int,
    source_lang: str = "ja",
    reading_direction: Literal["rtl", "ltr"] = "rtl",
) -> list[PageMetadata]:
    image_path = Path(image_path)
    chapter_dir = Path(chapter_dir)
    work_dir = chapter_dir / "work"
    metadata_dir = chapter_dir / "metadata"
    debug_dir = chapter_dir / "debug"
    clean_dir = chapter_dir / "clean_pages"

    preprocessed = preprocess_image(image_path, work_dir, page_index)

    metadata_pages: list[PageMetadata] = []
    for page in preprocessed:
        page_id = page.page_id
        page_image_path = Path(page.image_path)
        detected = detect_regions(page_image_path, page_id, source_lang=source_lang)
        recognized = [
            replace(
                region,
                source_text=(region.source_text or "").strip(),
                confidence=region.confidence if (region.source_text or "").strip() else 0.0,
            )
            for region in recognize_regions(page_image_path, detected, source_lang=source_lang)
        ]
        reviewable = [
            region
            for region in recognized
            if (region.source_text or "").strip() or region.text_boxes
        ]
        ordered = apply_reading_order(reviewable, direction=reading_direction)

        page_image = cv2.imread(str(page_image_path))
        if page_image is None:
            raise FileNotFoundError(f"Cannot read preprocessed image: {page_image_path}")

        _write_image(debug_dir / f"{page_id}_detect.png", _detect_overlay(page_image, detected))
        _write_image(debug_dir / f"{page_id}_mask.png", make_region_mask(page_image, ordered))
        clean_image = remove_text_regions(page_image_path, ordered)
        clean_path = clean_dir / f"{page_id}.png"
        _write_image(clean_path, clean_image)
        _write_image(debug_dir / f"{page_id}_clean.png", clean_image)

        metadata = PageMetadata(
            page_id=page_id,
            image_path=str(page_image_path),
            clean_image_path=str(clean_path),
            regions=ordered,
        )
        metadata.write_json(metadata_dir / f"{page_id}.json")
        metadata_pages.append(metadata)

    return metadata_pages
