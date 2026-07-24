from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from pipeline.bubble_segmentation import make_bubble_mask
from pipeline.detect import detect_regions
from pipeline.inpaint import InpaintResult, make_region_mask, remove_text_regions
from pipeline.models import PageMetadata, Region
from pipeline.ocr import classify_recognized_regions, recognize_regions
from pipeline.preprocess import preprocess_image
from pipeline.reading_order import apply_reading_order


def _write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _detect_overlay(image: np.ndarray, regions: list[Region]) -> np.ndarray:
    overlay = image.copy()
    for region in regions:
        if region.processing_state == "review":
            color = (0, 0, 255)
        elif region.type == "dialogue":
            color = (0, 200, 0)
        elif region.type == "ambient":
            color = (0, 215, 255)
        else:
            color = (180, 0, 180)
        x1, y1, x2, y2 = region.bbox
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness=2)
        if len(region.render_polygon) >= 3:
            cv2.polylines(
                overlay,
                [np.array(region.render_polygon, dtype=np.int32)],
                isClosed=True,
                color=(255, 255, 0),
                thickness=1,
            )
        for tx1, ty1, tx2, ty2 in region.text_boxes:
            cv2.rectangle(overlay, (tx1, ty1), (tx2, ty2), color, thickness=1)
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

    preprocessed = preprocess_image(
        image_path,
        work_dir,
        page_index,
        spread_mode="auto",
        reading_direction=reading_direction,
    )

    metadata_pages: list[PageMetadata] = []
    for page in preprocessed:
        page_id = page.page_id
        page_image_path = Path(page.image_path)
        detected = detect_regions(page_image_path, page_id, source_lang=source_lang)
        recognized = [
            replace(
                region,
                source_text=(region.source_text or "").strip(),
            )
            for region in recognize_regions(page_image_path, detected, source_lang=source_lang)
        ]
        page_image = cv2.imread(str(page_image_path))
        if page_image is None:
            raise FileNotFoundError(f"Cannot read preprocessed image: {page_image_path}")
        classified = classify_recognized_regions(
            page_image,
            recognized,
            source_lang=source_lang,
        )
        reviewable = [
            region
            for region in classified
            if (region.source_text or "").strip()
            or region.text_boxes
            or region.processing_state == "review"
        ]
        ordered = apply_reading_order(reviewable, direction=reading_direction)

        bubble_mask = make_bubble_mask(page_image, ordered)
        region_mask = make_region_mask(page_image, ordered)
        inpaint_result = remove_text_regions(page_image_path, ordered)
        if isinstance(inpaint_result, InpaintResult):
            clean_image = inpaint_result.image
            region_mask = inpaint_result.attempted_mask
        else:
            # Compatibility for custom/legacy test adapters returning ndarray.
            clean_image = inpaint_result
        _write_image(debug_dir / f"{page_id}_detect.png", _detect_overlay(page_image, ordered))
        _write_image(debug_dir / f"{page_id}_bubble_mask.png", bubble_mask)
        _write_image(debug_dir / f"{page_id}_mask.png", region_mask)
        clean_path = clean_dir / f"{page_id}.png"
        _write_image(clean_path, clean_image)
        _write_image(debug_dir / f"{page_id}_clean.png", clean_image)

        metadata = PageMetadata(
            page_id=page_id,
            image_path=str(page_image_path),
            clean_image_path=str(clean_path),
            regions=ordered,
            schema_version=2,
            image_width=int(page_image.shape[1]),
            image_height=int(page_image.shape[0]),
            source_sha256=_file_sha256(page_image_path),
        )
        metadata.write_json(metadata_dir / f"{page_id}.json")
        metadata_pages.append(metadata)

    return metadata_pages
