from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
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


def _has_page_content(gray: np.ndarray) -> bool:
    if gray.size == 0:
        return False
    low, high = np.percentile(gray, (5.0, 95.0))
    if float(high - low) < 25.0:
        return False
    dx = np.abs(np.diff(gray, axis=1)) if gray.shape[1] > 1 else np.zeros_like(gray)
    dy = np.abs(np.diff(gray, axis=0)) if gray.shape[0] > 1 else np.zeros_like(gray)
    edge_density = (
        np.count_nonzero(dx > 18.0) + np.count_nonzero(dy > 18.0)
    ) / max(dx.size + dy.size, 1)
    median = float(np.median(gray))
    contrast_fraction = float(np.count_nonzero(np.abs(gray - median) > 24.0)) / max(
        gray.size,
        1,
    )
    return edge_density >= 0.002 or contrast_fraction >= 0.02


def _central_gutter_split(image: Image.Image) -> int | None:
    """Find a clear continuous gutter close to the landscape midpoint."""

    width, height = image.size
    if width <= height or width < 64 or height < 32:
        return None
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    vertical_margin = max(1, int(round(height * 0.02)))
    sample = gray[vertical_margin:height - vertical_margin]
    if not sample.size:
        sample = gray

    midpoint = width // 2
    search_radius = max(8, int(round(width * 0.08)))
    search_start = max(1, midpoint - search_radius)
    search_end = min(width - 1, midpoint + search_radius)
    search = sample[:, search_start:search_end]
    medians = np.median(search, axis=0)
    deviations = np.percentile(np.abs(search - medians[None, :]), 90.0, axis=0)
    vertical_edges = np.abs(np.diff(search, axis=0))
    edge_density = (
        np.mean(vertical_edges > 18.0, axis=0)
        if vertical_edges.size
        else np.zeros(search.shape[1], dtype=np.float32)
    )
    quiet = (deviations <= 16.0) & (edge_density <= 0.025)

    minimum_run = max(4, int(round(width * 0.006)))
    runs: list[tuple[int, int]] = []
    run_start: int | None = None
    for index, is_quiet in enumerate(quiet):
        if is_quiet and run_start is None:
            run_start = index
        elif not is_quiet and run_start is not None:
            if index - run_start >= minimum_run:
                runs.append((run_start, index))
            run_start = None
    if run_start is not None and len(quiet) - run_start >= minimum_run:
        runs.append((run_start, len(quiet)))
    if not runs:
        return None

    run_start, run_end = min(
        runs,
        key=lambda run: (
            abs((search_start + (run[0] + run[1]) / 2.0) - midpoint),
            -(run[1] - run[0]),
        ),
    )
    split = int(round(search_start + (run_start + run_end) / 2.0))
    # Auto mode intentionally recognizes only a near-central book gutter.  A
    # quiet panel lane several percent off-center is not sufficient evidence
    # to split a landscape illustration.
    if abs(split - midpoint) > max(minimum_run, width * 0.025):
        return None

    side_margin = max(2, int(round(width * 0.02)))
    left = gray[vertical_margin:height - vertical_margin, side_margin:max(side_margin, split - minimum_run)]
    right = gray[vertical_margin:height - vertical_margin, min(width - side_margin, split + minimum_run):width - side_margin]
    if not (_has_page_content(left) and _has_page_content(right)):
        return None
    return split


def _split_if_spread(
    image: Image.Image,
    page_id: str,
    *,
    spread_mode: str = "auto",
    reading_direction: str = "ltr",
) -> list[tuple[str, Image.Image]]:
    width, height = image.size
    mode = str(spread_mode or "auto").strip().lower()
    if mode not in {"auto", "never", "always"}:
        raise ValueError("spread_mode must be one of: auto, never, always")
    direction = str(reading_direction or "ltr").strip().lower()
    if direction not in {"ltr", "rtl"}:
        raise ValueError("reading_direction must be one of: ltr, rtl")
    if width <= height or mode == "never":
        return [(page_id, image)]

    split = width // 2 if mode == "always" else _central_gutter_split(image)
    if split is None:
        return [(page_id, image)]
    left = image.crop((0, 0, split, height))
    right = image.crop((split, 0, width, height))
    ordered = (left, right) if direction == "ltr" else (right, left)
    return [
        (f"{page_id}a", ordered[0]),
        (f"{page_id}b", ordered[1]),
    ]


def preprocess_image(
    image_path: str | Path,
    work_dir: str | Path,
    page_index: int,
    *,
    spread_mode: str = "auto",
    reading_direction: str = "ltr",
) -> list[PreprocessedPage]:
    src_path = Path(image_path)
    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(src_path) as source_image:
        split_pages = _split_if_spread(
            source_image.convert("RGB"),
            f"{page_index:03d}",
            spread_mode=spread_mode,
            reading_direction=reading_direction,
        )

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
