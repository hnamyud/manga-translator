from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping

from pipeline.mask_codec import MaskRLE


BBox = tuple[int, int, int, int]
Point = tuple[int, int]
RegionType = Literal["dialogue", "sfx", "ambient"]
VALID_REGION_TYPES = ("dialogue", "sfx", "ambient")
ProcessingState = Literal["ready", "review"]
VALID_PROCESSING_STATES = ("ready", "review")
VALID_REVIEW_REASONS = (
    "missing_text_boxes",
    "ambiguous_owner",
    "bubble_unverified",
    "mask_incomplete",
    "mask_invalid",
    "low_confidence",
    "ocr_empty",
    "ocr_fallback",
    "font_unavailable",
    "layout_unfit",
    "translation_invalid",
    "translation_unverified",
    "class_conflict",
    "ambient_sfx_ambiguous",
    "fallback_detection",
    "redetect_required",
    "source_changed",
)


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


def _processing_state(value: Any) -> ProcessingState:
    if value not in VALID_PROCESSING_STATES:
        raise ValueError("Region processing_state must be one of: ready, review")
    return value


def _review_reasons(value: Any) -> list[str]:
    reasons = []
    for reason in value or ():
        reason = str(reason)
        if reason not in VALID_REVIEW_REASONS:
            raise ValueError(f"Unknown region review reason: {reason}")
        if reason not in reasons:
            reasons.append(reason)
    return reasons


@dataclass(frozen=True, slots=True)
class TextSpan:
    """One OCR child retained across physical-bubble geometry merges."""

    id: str
    bbox: BBox
    text: str = ""
    confidence: float = 0.0
    reading_order: int = 0
    # Recognition confidence is independent from detector confidence.  Legacy
    # metadata and recognizers without a score (for example MangaOCR) keep it
    # as ``None``.
    ocr_confidence: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", str(self.id))
        object.__setattr__(self, "bbox", _required_tuple_bbox(self.bbox))
        object.__setattr__(self, "text", str(self.text or ""))
        object.__setattr__(self, "confidence", float(self.confidence))
        object.__setattr__(
            self,
            "ocr_confidence",
            None if self.ocr_confidence is None else float(self.ocr_confidence),
        )
        object.__setattr__(self, "reading_order", int(self.reading_order))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "bbox": list(self.bbox),
            "text": self.text,
            "confidence": self.confidence,
            "ocr_confidence": self.ocr_confidence,
            "reading_order": self.reading_order,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TextSpan:
        return cls(
            id=data["id"],
            bbox=_required_tuple_bbox(data["bbox"]),
            text=data.get("text", ""),
            confidence=float(data.get("confidence", 0.0)),
            ocr_confidence=(
                None
                if data.get("ocr_confidence") is None
                else float(data["ocr_confidence"])
            ),
            reading_order=int(data.get("reading_order", 0)),
        )


@dataclass(frozen=True, slots=True)
class TranslationSegment:
    """Semantic target-language text covering one or more source spans."""

    id: str
    text: str
    source_span_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", str(self.id))
        object.__setattr__(self, "text", str(self.text or ""))
        object.__setattr__(
            self,
            "source_span_ids",
            tuple(str(value) for value in self.source_span_ids),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "source_span_ids": list(self.source_span_ids),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TranslationSegment:
        return cls(
            id=data["id"],
            text=data.get("text", ""),
            source_span_ids=tuple(data.get("source_span_ids", ())),
        )


@dataclass(slots=True)
class Region:
    id: str
    numeric_id: int
    type: RegionType
    bbox: BBox
    polygon: tuple[Point, ...] = ()
    # Inner bubble area reserved for translated text.  This deliberately stays
    # independent from ``polygon`` (the bubble boundary) and ``text_boxes``
    # (the source glyph locations).
    render_polygon: tuple[Point, ...] = ()
    # Lossless masks are authoritative for safety-sensitive consumers.  The
    # polygon fields remain compact/editor-friendly previews and legacy input.
    geometry_mask: MaskRLE | None = None
    render_mask: MaskRLE | None = None
    text_boxes: tuple[BBox, ...] = ()
    spans: tuple[TextSpan, ...] = ()
    layout_group_id: str | None = None
    source_text: str = ""
    confidence: float = 0.0
    reading_order: int = 0
    bubble_bbox: BBox | None = None
    geometry_verified: bool | None = None
    processing_state: ProcessingState = "ready"
    review_reasons: list[str] = field(default_factory=list)
    translations: dict[str, str] = field(default_factory=dict)
    translation_segments: dict[str, list[TranslationSegment]] = field(default_factory=dict)
    # Per-target-language, additive diagnostics.  Values intentionally remain
    # JSON-shaped so newer diagnostic fields can round-trip through older app
    # builds without requiring a PageMetadata schema bump.
    translation_diagnostics: dict[str, dict[str, Any]] = field(default_factory=dict)
    render: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.numeric_id = int(self.numeric_id)
        self.type = _region_type(self.type)
        self.bbox = _required_tuple_bbox(self.bbox)
        self.polygon = _tuple_points(self.polygon)
        self.render_polygon = _tuple_points(self.render_polygon)
        geometry_mask_invalid = False
        render_mask_invalid = False
        try:
            self.geometry_mask = (
                None
                if self.geometry_mask is None
                else MaskRLE.from_dict(self.geometry_mask)
            )
        except ValueError:
            self.geometry_mask = None
            geometry_mask_invalid = True
        try:
            self.render_mask = (
                None
                if self.render_mask is None
                else MaskRLE.from_dict(self.render_mask)
            )
        except ValueError:
            # Corrupt mask metadata must fail closed.  Preserve enough Region
            # state for the editor to expose/re-detect it instead of failing a
            # whole chapter load.
            self.render_mask = None
            render_mask_invalid = True
        self.text_boxes = _tuple_boxes(self.text_boxes)
        converted_spans: list[TextSpan] = []
        for span in self.spans or ():
            converted_spans.append(
                span if isinstance(span, TextSpan) else TextSpan.from_dict(span)
            )
        if not converted_spans and self.text_boxes:
            # Legacy metadata becomes span-aware deterministically.  OCR will
            # replace these compatibility spans with per-crop text later.
            converted_spans = [
                TextSpan(
                    id=f"{self.id}:span:{index:03d}",
                    bbox=box,
                    text=self.source_text if index == 1 else "",
                    confidence=self.confidence,
                    reading_order=index,
                )
                for index, box in enumerate(self.text_boxes, start=1)
            ]
        self.spans = tuple(sorted(converted_spans, key=lambda span: span.reading_order))
        if self.spans:
            self.text_boxes = tuple(span.bbox for span in self.spans)
            if not self.source_text:
                self.source_text = "".join(span.text for span in self.spans)
        self.layout_group_id = (
            None if self.layout_group_id in (None, "") else str(self.layout_group_id)
        )
        self.confidence = float(self.confidence)
        self.reading_order = int(self.reading_order)
        self.bubble_bbox = _tuple_bbox(self.bubble_bbox)
        self.processing_state = _processing_state(self.processing_state)
        self.review_reasons = _review_reasons(self.review_reasons)
        if (
            (geometry_mask_invalid or render_mask_invalid)
            and "mask_invalid" not in self.review_reasons
        ):
            self.review_reasons.append("mask_invalid")
            self.processing_state = "review"
        if self.geometry_verified is None:
            self.geometry_verified = (
                len(self.polygon) >= 3
                and "bubble_unverified" not in self.review_reasons
            )
        else:
            self.geometry_verified = bool(self.geometry_verified)
        self.translations = dict(self.translations or {})
        converted_segments: dict[str, list[TranslationSegment]] = {}
        for language, segments in (self.translation_segments or {}).items():
            converted_segments[str(language)] = [
                segment
                if isinstance(segment, TranslationSegment)
                else TranslationSegment.from_dict(segment)
                for segment in (segments or ())
            ]
        self.translation_segments = converted_segments
        converted_diagnostics: dict[str, dict[str, Any]] = {}
        for language, diagnostic in (self.translation_diagnostics or {}).items():
            if isinstance(diagnostic, Mapping):
                converted_diagnostics[str(language)] = dict(diagnostic)
        self.translation_diagnostics = converted_diagnostics
        self.render = dict(self.render or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "numeric_id": self.numeric_id,
            "type": self.type,
            "bbox": list(self.bbox),
            "polygon": [list(point) for point in self.polygon],
            "render_polygon": [list(point) for point in self.render_polygon],
            "geometry_mask": (
                None if self.geometry_mask is None else self.geometry_mask.to_dict()
            ),
            "render_mask": (
                None if self.render_mask is None else self.render_mask.to_dict()
            ),
            "text_boxes": [list(box) for box in self.text_boxes],
            "spans": [span.to_dict() for span in self.spans],
            "layout_group_id": self.layout_group_id,
            "source_text": self.source_text,
            "confidence": self.confidence,
            "reading_order": self.reading_order,
            "bubble_bbox": None if self.bubble_bbox is None else list(self.bubble_bbox),
            "geometry_verified": self.geometry_verified,
            "processing_state": self.processing_state,
            "review_reasons": list(self.review_reasons),
            "translations": dict(self.translations),
            "translation_segments": {
                language: [segment.to_dict() for segment in segments]
                for language, segments in self.translation_segments.items()
            },
            "translation_diagnostics": {
                language: dict(diagnostic)
                for language, diagnostic in self.translation_diagnostics.items()
            },
            "render": dict(self.render),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Region:
        text_boxes = _tuple_boxes(data.get("text_boxes", ()))
        state = data.get("processing_state")
        reasons = list(data.get("review_reasons") or ())
        polygon = _tuple_points(data.get("polygon", ()))
        if state is None:
            allow_bbox_ocr = bool((data.get("render") or {}).get("allow_bbox_ocr", False))
            state = (
                "review"
                if data.get("type") != "sfx" and not text_boxes and not allow_bbox_ocr
                else "ready"
            )
            if state == "review" and "missing_text_boxes" not in reasons:
                reasons.append("missing_text_boxes")
        return cls(
            id=data["id"],
            numeric_id=int(data["numeric_id"]),
            type=_region_type(data["type"]),
            bbox=_required_tuple_bbox(data["bbox"]),
            polygon=polygon,
            render_polygon=_tuple_points(data.get("render_polygon", ())),
            geometry_mask=data.get("geometry_mask"),
            render_mask=data.get("render_mask"),
            text_boxes=text_boxes,
            spans=tuple(
                TextSpan.from_dict(span) for span in data.get("spans", ())
            ),
            layout_group_id=data.get("layout_group_id"),
            source_text=data.get("source_text", ""),
            confidence=float(data.get("confidence", 0.0)),
            reading_order=int(data.get("reading_order", 0)),
            bubble_bbox=_tuple_bbox(data.get("bubble_bbox")),
            geometry_verified=data.get(
                "geometry_verified",
                len(polygon) >= 3 and "bubble_unverified" not in reasons,
            ),
            processing_state=_processing_state(state),
            review_reasons=_review_reasons(reasons),
            translations=dict(data.get("translations") or {}),
            translation_segments=dict(data.get("translation_segments") or {}),
            translation_diagnostics=dict(data.get("translation_diagnostics") or {}),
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

    def add_review_reason(self, reason: str) -> None:
        validated = _review_reasons([reason])[0]
        if validated not in self.review_reasons:
            self.review_reasons.append(validated)
        self.processing_state = "review"

    def clear_review(self) -> None:
        self.processing_state = "ready"
        self.review_reasons.clear()

    def remove_review_reason(self, reason: str) -> None:
        """Remove one resolved reason without discarding unrelated safety gates."""
        self.review_reasons = [item for item in self.review_reasons if item != reason]
        if not self.review_reasons:
            self.processing_state = "ready"

    @property
    def automatic_processing_enabled(self) -> bool:
        return (
            self.processing_state == "ready"
            and self.type != "sfx"
            and bool(self.text_boxes)
        )


@dataclass(slots=True)
class PageMetadata:
    page_id: str
    image_path: str
    clean_image_path: str
    regions: list[Region] = field(default_factory=list)
    # ``None`` keeps direct legacy constructors compatible while allowing new
    # detector output (which carries lossless masks) to opt into schema v2.
    schema_version: int | None = None
    image_width: int | None = None
    image_height: int | None = None
    source_sha256: str | None = None

    def __post_init__(self) -> None:
        if self.schema_version is None:
            self.schema_version = (
                2
                if any(
                    region.geometry_mask is not None or region.render_mask is not None
                    for region in self.regions
                )
                else 1
            )
        self.schema_version = int(self.schema_version)
        if self.schema_version not in (1, 2):
            raise ValueError("Unsupported PageMetadata schema_version")
        for field_name in ("image_width", "image_height"):
            value = getattr(self, field_name)
            if value is None:
                continue
            value = int(value)
            if value <= 0:
                raise ValueError(f"{field_name} must be positive")
            setattr(self, field_name, value)
        if self.source_sha256 is not None:
            self.source_sha256 = str(self.source_sha256)

        if self.schema_version >= 2:
            for region in self.regions:
                if (
                    region.type == "dialogue"
                    and region.geometry_verified
                    and region.geometry_mask is None
                ):
                    region.add_review_reason("mask_incomplete")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "page_id": self.page_id,
            "image_path": self.image_path,
            "clean_image_path": self.clean_image_path,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "source_sha256": self.source_sha256,
            "regions": [region.to_dict() for region in self.regions],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PageMetadata:
        return cls(
            page_id=data["page_id"],
            image_path=data["image_path"],
            clean_image_path=data["clean_image_path"],
            regions=[Region.from_dict(region) for region in data.get("regions", ())],
            schema_version=int(data.get("schema_version", 1)),
            image_width=data.get("image_width"),
            image_height=data.get("image_height"),
            source_sha256=data.get("source_sha256"),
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
