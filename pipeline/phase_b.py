from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2

from backend.schemas import BubbleTranslation
from pipeline.models import PageMetadata
from pipeline.render import render_regions
from pipeline.translate import translate_regions


@dataclass(frozen=True, slots=True)
class PhaseBResult:
    output_path: Path
    bubbles: list[BubbleTranslation]


def _metadata_path_for(chapter_dir: Path, page_id: str) -> Path:
    return chapter_dir / "metadata" / f"{page_id}.json"


def _write_metadata_if_present(metadata: PageMetadata, chapter_dir: Path) -> None:
    metadata_path = _metadata_path_for(chapter_dir, metadata.page_id)
    if metadata_path.exists():
        metadata.write_json(metadata_path)


def _bubble_payload(metadata: PageMetadata, target_lang: str) -> list[BubbleTranslation]:
    return [
        BubbleTranslation(
            id=region.numeric_id,
            text_jp=region.source_text or "",
            text_vi=region.translations.get(target_lang, ""),
        )
        for region in metadata.regions
    ]


def run_phase_b_for_page(
    metadata: PageMetadata,
    chapter_dir: str | Path,
    target_lang: str = "vi",
    style: str = "scanlation",
    provider: str = "anthropic",
) -> PhaseBResult:
    chapter_path = Path(chapter_dir)
    output_dir = chapter_path / target_lang
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{metadata.page_id}.png"
    clean_path = Path(metadata.clean_image_path)
    clean_image = cv2.imread(str(clean_path), cv2.IMREAD_COLOR)
    if clean_image is None:
        raise ValueError(f"Không đọc được clean image: {clean_path}")

    translatable_regions = []
    for region in metadata.regions:
        if region.type == "sfx":
            continue
        if (region.source_text or "").strip():
            translatable_regions.append(region)
        else:
            region.translations.pop(target_lang, None)

    if not translatable_regions:
        if not cv2.imwrite(str(output_path), clean_image):
            raise ValueError(f"Không ghi được ảnh Phase B: {output_path}")
        _write_metadata_if_present(metadata, chapter_path)
        return PhaseBResult(output_path=output_path, bubbles=_bubble_payload(metadata, target_lang))

    translations = translate_regions(metadata, target_lang, style, provider=provider)
    for region in translatable_regions:
        translated = translations.get(region.id)
        if translated is not None:
            region.translations[target_lang] = translated
        else:
            region.translations.pop(target_lang, None)

    rendered_image = render_regions(clean_image, metadata.regions, target_lang)
    if not cv2.imwrite(str(output_path), rendered_image):
        raise ValueError(f"Không ghi được ảnh Phase B: {output_path}")

    _write_metadata_if_present(metadata, chapter_path)

    return PhaseBResult(output_path=output_path, bubbles=_bubble_payload(metadata, target_lang))
