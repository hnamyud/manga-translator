from __future__ import annotations

from dataclasses import replace

from pipeline.models import Region


def _center_y(region: Region) -> float:
    return (region.bbox[1] + region.bbox[3]) / 2


def _center_x(region: Region) -> float:
    return (region.bbox[0] + region.bbox[2]) / 2


def apply_reading_order(
    regions: list[Region], direction: str = "rtl", row_tolerance: int = 50
) -> list[Region]:
    normalized_direction = direction.lower()
    if normalized_direction not in {"rtl", "ltr"}:
        raise ValueError(f"Unsupported reading direction: {direction}")

    rows: list[list[Region]] = []

    for region in sorted(regions, key=_center_y):
        center_y = _center_y(region)
        for row in rows:
            if abs(_center_y(row[0]) - center_y) <= row_tolerance:
                row.append(region)
                break
        else:
            rows.append([region])

    reverse_x = normalized_direction == "rtl"
    ordered_regions: list[Region] = []
    for row in rows:
        ordered_regions.extend(sorted(row, key=_center_x, reverse=reverse_x))

    return [
        replace(region, reading_order=index)
        for index, region in enumerate(ordered_regions, start=1)
    ]
