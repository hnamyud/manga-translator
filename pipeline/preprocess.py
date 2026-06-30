from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image


@dataclass(frozen=True)
class PreprocessedPage:
    page_id: str
    source_path: str
    image_path: str
    width: int
    height: int


def _resize_if_small(image: Image.Image, min_long_edge: int = 1000) -> Image.Image:
    width, height = image.size
    long_edge = max(width, height)
    if long_edge >= min_long_edge:
        return image

    scale = min_long_edge / long_edge
    resized = (
        max(1, round(width * scale)),
        max(1, round(height * scale)),
    )
    return image.resize(resized, Image.Resampling.LANCZOS)


def _split_if_spread(image: Image.Image, page_id: str) -> list[tuple[str, Image.Image]]:
    width, height = image.size
    if width > height:
        midpoint = width // 2
        left = image.crop((0, 0, midpoint, height))
        right = image.crop((midpoint, 0, width, height))
        return [(f"{page_id}a", left), (f"{page_id}b", right)]
    return [(page_id, image)]


def preprocess_image(image_path: str | Path, work_dir: str | Path, page_index: int) -> list[PreprocessedPage]:
    src_path = Path(image_path)
    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(src_path) as source_image:
        split_pages = _split_if_spread(source_image.convert("RGB"), f"{page_index:03d}")

        pages = []
        for page_id, page_image in split_pages:
            page_image = _resize_if_small(page_image)
            output_path = out_dir / f"{page_id}.png"
            page_image.save(output_path, format="PNG")
            width, height = page_image.size
            pages.append(
                PreprocessedPage(
                    page_id=page_id,
                    source_path=str(src_path),
                    image_path=str(output_path),
                    width=width,
                    height=height,
                )
            )

    return pages
