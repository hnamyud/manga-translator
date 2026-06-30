from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal


BBox = tuple[int, int, int, int]
Point = tuple[int, int]
RegionType = Literal["dialogue", "sfx", "ambient"]
VALID_REGION_TYPES = ("dialogue", "sfx", "ambient")


def _tuple_bbox(value: Any) -> BBox | None:
    if value is None:
        return None
    x1, y1, x2, y2 = value
    return (int(x1), int(y1), int(x2), int(y2))


def _required_tuple_bbox(value: Any) -> BBox:
    bbox = _tuple_bbox(value)
    if bbox is None:
        raise ValueError("Region bbox is required")
    return bbox


def _tuple_points(value: Any) -> tuple[Point, ...]:
    return tuple((int(x), int(y)) for x, y in value)


def _tuple_boxes(value: Any) -> tuple[BBox, ...]:
    boxes = []
    for box in value:
        bbox = _tuple_bbox(box)
        if bbox is None:
            raise ValueError("Region text_boxes entries must be non-null bboxes")
        boxes.append(bbox)
    return tuple(boxes)


def _region_type(value: Any) -> RegionType:
    if value not in VALID_REGION_TYPES:
        raise ValueError("Region type must be one of: dialogue, sfx, ambient")
    return value


@dataclass(slots=True)
class Region:
    id: str
    numeric_id: int
    type: RegionType
    bbox: BBox
    polygon: tuple[Point, ...] = ()
    text_boxes: tuple[BBox, ...] = ()
    source_text: str = ""
    confidence: float = 0.0
    reading_order: int = 0
    bubble_bbox: BBox | None = None
    translations: dict[str, str] = field(default_factory=dict)
    render: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.numeric_id = int(self.numeric_id)
        self.type = _region_type(self.type)
        self.bbox = _required_tuple_bbox(self.bbox)
        self.polygon = _tuple_points(self.polygon)
        self.text_boxes = _tuple_boxes(self.text_boxes)
        self.confidence = float(self.confidence)
        self.reading_order = int(self.reading_order)
        self.bubble_bbox = _tuple_bbox(self.bubble_bbox)
        self.translations = dict(self.translations or {})
        self.render = dict(self.render or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "numeric_id": self.numeric_id,
            "type": self.type,
            "bbox": list(self.bbox),
            "polygon": [list(point) for point in self.polygon],
            "text_boxes": [list(box) for box in self.text_boxes],
            "source_text": self.source_text,
            "confidence": self.confidence,
            "reading_order": self.reading_order,
            "bubble_bbox": None if self.bubble_bbox is None else list(self.bubble_bbox),
            "translations": dict(self.translations),
            "render": dict(self.render),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Region:
        return cls(
            id=data["id"],
            numeric_id=int(data["numeric_id"]),
            type=_region_type(data["type"]),
            bbox=_required_tuple_bbox(data["bbox"]),
            polygon=_tuple_points(data.get("polygon", ())),
            text_boxes=_tuple_boxes(data.get("text_boxes", ())),
            source_text=data.get("source_text", ""),
            confidence=float(data.get("confidence", 0.0)),
            reading_order=int(data.get("reading_order", 0)),
            bubble_bbox=_tuple_bbox(data.get("bubble_bbox")),
            translations=dict(data.get("translations") or {}),
            render=dict(data.get("render") or {}),
        )

    def to_legacy_bubble(self):
        from pipeline.ocr import BubbleBox

        x1, y1, x2, y2 = self.bubble_bbox or self.bbox
        return BubbleBox(
            id=self.numeric_id,
            x=x1,
            y=y1,
            w=x2 - x1,
            h=y2 - y1,
            text_jp=self.source_text,
        )


@dataclass(slots=True)
class PageMetadata:
    page_id: str
    image_path: str
    clean_image_path: str
    regions: list[Region] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "image_path": self.image_path,
            "clean_image_path": self.clean_image_path,
            "regions": [region.to_dict() for region in self.regions],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PageMetadata:
        return cls(
            page_id=data["page_id"],
            image_path=data["image_path"],
            clean_image_path=data["clean_image_path"],
            regions=[Region.from_dict(region) for region in data.get("regions", ())],
        )

    def write_json(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def read_json(cls, path: str | Path) -> PageMetadata:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
