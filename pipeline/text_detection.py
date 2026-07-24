"""Joint comic bubble/text detection and OCR detector adapters.

The default detector is a small Apache-2.0 RT-DETR-v2 ONNX model trained on
comic pages.  It predicts bubbles, text in bubbles, and free text together so
the destructive stages never have to infer a bubble from a global white-area
threshold.  PaddleOCR supplies the English recall pass; EasyOCR and Comic Text
Detector remain explicit rollback/legacy engines.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import os
import re
import sys
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, Protocol

import cv2
import numpy as np
import requests

from pipeline.config import get_data_dir, load
from pipeline.models import BBox, Point

logger = logging.getLogger(__name__)

DetectionKind = Literal["bubble", "text_bubble", "text_free"]

COMIC_ONNX_MODEL_FILENAME = "detector-v4-s_int8.onnx"
COMIC_ONNX_MODEL_URL = (
    "https://huggingface.co/ogkalu/comic-text-and-bubble-detector/resolve/main/"
    + COMIC_ONNX_MODEL_FILENAME
)
COMIC_ONNX_MODEL_SHA256 = "5fe9e4f576e49d4e7e8b0e029d6d3cdc252abd4694113e1cae120e62c931ea79"


class DetectorUnavailableError(RuntimeError):
    """Raised when the configured detector cannot safely be initialized."""


@dataclass(frozen=True, slots=True)
class DetectionBox:
    kind: DetectionKind
    bbox: BBox
    score: float
    # Provenance is intentionally compact and serialisable.  It lets the
    # fusion layer distinguish an ONNX candidate from an OCR-only fallback
    # without treating scores from the two engines as calibrated equivalents.
    provenance: tuple[str, ...] = ()
    review_reasons: tuple[str, ...] = ()
    support_count: int = 1
    evidence_scores: tuple[tuple[str, float], ...] = ()
    # Secondary OCR may locate individual source lines inside one semantic
    # block.  Preserve those exact boxes for OCR/masking while ``bbox`` remains
    # the compact block used for fusion and ownership.
    text_boxes: tuple[BBox, ...] = ()
    text: str = ""
    # Per-line OCR data stays aligned with ``text_boxes`` so fusion can split
    # a page-wide OCR block without guessing which words belong to each box.
    text_lines: tuple[str, ...] = ()
    text_box_scores: tuple[float, ...] = ()


@dataclass(frozen=True, slots=True)
class PageDetections:
    bubbles: tuple[DetectionBox, ...] = ()
    text_bubbles: tuple[DetectionBox, ...] = ()
    text_free: tuple[DetectionBox, ...] = ()
    # False means the engine only located text and still needs the legacy
    # geometry path.  The ONNX detector is always joint=True, even if a page
    # legitimately contains zero predictions.
    joint: bool = True

    @property
    def all_text(self) -> tuple[DetectionBox, ...]:
        return self.text_bubbles + self.text_free


@dataclass(frozen=True, slots=True)
class DetectedTextBlock:
    """Backward-compatible text-only result used by injected test detectors."""

    bbox: BBox
    polygon: tuple[Point, ...]
    confidence: float = 1.0
    text_mask: np.ndarray | None = None


class TextDetector(Protocol):
    def detect(self, image: np.ndarray) -> PageDetections | list[DetectedTextBlock]: ...


def _polygon_from_bbox(bbox: BBox) -> tuple[Point, ...]:
    x1, y1, x2, y2 = bbox
    return ((x1, y1), (x2, y1), (x2, y2), (x1, y2))


def _normalise_easyocr_boxes(raw) -> list[BBox]:
    if not raw:
        return []
    boxes: list[BBox] = []

    def visit(item) -> None:
        if not isinstance(item, (list, tuple)) or not item:
            return
        if len(item) == 4 and all(
            not isinstance(value, (list, tuple)) for value in item
        ):
            x1, x2, y1, y2 = item
            boxes.append((int(x1), int(y1), int(x2), int(y2)))
            return
        is_polygon = (
            len(item) >= 3
            and all(
                isinstance(point, (list, tuple))
                and len(point) >= 2
                and not isinstance(point[0], (list, tuple))
                and not isinstance(point[1], (list, tuple))
                for point in item
            )
        )
        if is_polygon:
            xs = [int(point[0]) for point in item]
            ys = [int(point[1]) for point in item]
            boxes.append((min(xs), min(ys), max(xs), max(ys)))
            return
        for child in item:
            visit(child)

    visit(raw)
    return boxes


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


_download_lock = threading.Lock()


def ensure_comic_onnx_model(
    model_path: str | Path | None = None,
    *,
    url: str = COMIC_ONNX_MODEL_URL,
    expected_sha256: str = COMIC_ONNX_MODEL_SHA256,
) -> Path:
    """Download and verify the detector model, committing it atomically."""

    target = Path(model_path) if model_path else (
        get_data_dir() / "models" / "detection" / COMIC_ONNX_MODEL_FILENAME
    )
    target = target.resolve()
    expected = expected_sha256.lower()

    with _download_lock:
        if target.is_file() and _sha256(target) == expected:
            return target

        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        partial.unlink(missing_ok=True)
        try:
            with requests.get(url, stream=True, timeout=(15, 180)) as response:
                response.raise_for_status()
                with partial.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            actual = _sha256(partial)
            if actual != expected:
                raise DetectorUnavailableError(
                    f"Detector checksum mismatch: expected {expected}, got {actual}"
                )
            os.replace(partial, target)
        except Exception as exc:
            partial.unlink(missing_ok=True)
            if isinstance(exc, DetectorUnavailableError):
                raise
            raise DetectorUnavailableError(
                f"Could not download comic detector from {url}: {exc}"
            ) from exc

        return target


_session_lock = threading.Lock()
_session_cache: dict[tuple[str, int, int], object] = {}


def _create_onnx_session(model_path: Path):
    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover - depends on installation
        raise DetectorUnavailableError(
            "comic_onnx requires onnxruntime>=1.22.1,<2; install requirements.txt"
        ) from exc

    stat = model_path.stat()
    key = (str(model_path), stat.st_size, stat.st_mtime_ns)
    with _session_lock:
        cached = _session_cache.get(key)
        if cached is not None:
            return cached

        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.enable_cpu_mem_arena = True
        options.enable_mem_pattern = True
        try:
            session = ort.InferenceSession(
                str(model_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise DetectorUnavailableError(
                f"Could not load comic detector model at {model_path}: {exc}"
            ) from exc
        _session_cache.clear()
        _session_cache[key] = session
        return session


def _bbox_area(bbox: BBox) -> int:
    return max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1])


def _bbox_iou(left: BBox, right: BBox) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = _bbox_area((x1, y1, x2, y2))
    if not intersection:
        return 0.0
    return intersection / max(_bbox_area(left) + _bbox_area(right) - intersection, 1)


def _overlap_over_smaller(left: BBox, right: BBox) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = _bbox_area((x1, y1, x2, y2))
    if not intersection:
        return 0.0
    return intersection / max(min(_bbox_area(left), _bbox_area(right)), 1)


def _box_center_inside(outer: BBox, inner: BBox) -> bool:
    center_x = (inner[0] + inner[2]) / 2.0
    center_y = (inner[1] + inner[3]) / 2.0
    return outer[0] <= center_x <= outer[2] and outer[1] <= center_y <= outer[3]


def _ordered_unique_text_boxes(boxes: list[BBox] | tuple[BBox, ...]) -> tuple[BBox, ...]:
    """Return de-duplicated horizontal text boxes in reading order."""

    unique: list[BBox] = []
    for box in boxes:
        if _bbox_area(box) <= 0:
            continue
        if any(
            box == other
            or _bbox_iou(box, other) >= 0.80
            or _overlap_over_smaller(box, other) >= 0.92
            for other in unique
        ):
            continue
        unique.append(box)
    if len(unique) < 2:
        return tuple(unique)

    median_height = float(np.median([max(1, box[3] - box[1]) for box in unique]))
    row_tolerance = max(4.0, median_height * 0.50)
    rows: list[list[BBox]] = []
    row_centers: list[float] = []
    for box in sorted(unique, key=lambda item: ((item[1] + item[3]) / 2.0, item[0])):
        center_y = (box[1] + box[3]) / 2.0
        matching = [
            (abs(center_y - row_center), index)
            for index, row_center in enumerate(row_centers)
            if abs(center_y - row_center) <= row_tolerance
        ]
        if not matching:
            rows.append([box])
            row_centers.append(center_y)
            continue
        _, index = min(matching)
        rows[index].append(box)
        row_centers[index] = sum(
            (item[1] + item[3]) / 2.0 for item in rows[index]
        ) / len(rows[index])
    return tuple(
        box
        for _center, row in sorted(zip(row_centers, rows), key=lambda item: item[0])
        for box in sorted(row, key=lambda item: (item[0], item[1]))
    )


def _has_secondary_ocr_provenance(detection: DetectionBox) -> bool:
    return any(
        source.startswith(("easyocr_secondary", "paddleocr_secondary"))
        for source in detection.provenance
    )


def _has_page_marker_provenance(detection: DetectionBox) -> bool:
    return any("page_marker" in source for source in detection.provenance)


def _combined_detection_text(detections: list[DetectionBox]) -> str:
    line_entries = _unique_line_entries(
        [
            entry
            for detection in detections
            for entry in _detection_line_entries(detection)
        ]
    )
    if any(entry[1] for entry in line_entries):
        entries_by_box = {entry[0]: entry for entry in line_entries}
        return " ".join(
            entries_by_box[box][1]
            for box in _ordered_unique_text_boxes(
                [entry[0] for entry in line_entries]
            )
            if entries_by_box[box][1]
        )
    parts = list(
        dict.fromkeys(
            item.text.strip()
            for item in sorted(
                detections,
                key=lambda detection: (detection.bbox[1], detection.bbox[0]),
            )
            if item.text and item.text.strip()
        )
    )
    return " ".join(parts)


def _detection_line_entries(
    detection: DetectionBox,
    *,
    fallback_to_bbox: bool = False,
) -> list[tuple[BBox, str, float]]:
    boxes = detection.text_boxes
    if not boxes and fallback_to_bbox:
        boxes = (detection.bbox,)
    if not boxes:
        return []
    texts = detection.text_lines
    if len(texts) != len(boxes):
        texts = (detection.text,) if len(boxes) == 1 else ("",) * len(boxes)
    scores = detection.text_box_scores
    if len(scores) != len(boxes):
        scores = (detection.score,) * len(boxes)
    return [
        (box, str(text or "").strip(), min(max(float(score), 0.0), 1.0))
        for box, text, score in zip(boxes, texts, scores)
    ]


def _unique_line_entries(
    entries: list[tuple[BBox, str, float]],
) -> list[tuple[BBox, str, float]]:
    unique: list[tuple[BBox, str, float]] = []
    for entry in sorted(entries, key=lambda item: (item[0][1], item[0][0])):
        box, _text, _score = entry
        if any(
            box == other_box
            or _bbox_iou(box, other_box) >= 0.80
            or _overlap_over_smaller(box, other_box) >= 0.92
            for other_box, _other_text, _other_score in unique
        ):
            continue
        unique.append(entry)
    return unique


def _merge_detection_evidence(
    representative: DetectionBox,
    duplicate: DetectionBox,
) -> DetectionBox:
    line_entries = _unique_line_entries(
        [
            *_detection_line_entries(representative),
            *_detection_line_entries(duplicate),
        ]
    )
    return replace(
        representative,
        provenance=tuple(dict.fromkeys(representative.provenance + duplicate.provenance)),
        review_reasons=tuple(
            dict.fromkeys(representative.review_reasons + duplicate.review_reasons)
        ),
        support_count=representative.support_count + duplicate.support_count,
        evidence_scores=tuple(
            dict.fromkeys(
                representative.evidence_scores + duplicate.evidence_scores
            )
        ),
        text_boxes=tuple(entry[0] for entry in line_entries),
        text=_combined_detection_text([representative, duplicate]),
        text_lines=tuple(entry[1] for entry in line_entries),
        text_box_scores=tuple(entry[2] for entry in line_entries),
    )


def class_aware_nms(
    detections: list[DetectionBox],
    iou_threshold: float = 0.50,
) -> list[DetectionBox]:
    kept: list[DetectionBox] = []
    for candidate in sorted(detections, key=lambda item: item.score, reverse=True):
        duplicate_index = next(
            (
                index
                for index, other in enumerate(kept)
                if other.kind == candidate.kind
                and (
                    _bbox_iou(other.bbox, candidate.bbox) >= iou_threshold
                    or _overlap_over_smaller(other.bbox, candidate.bbox) >= 0.88
                )
            ),
            None,
        )
        if duplicate_index is not None:
            kept[duplicate_index] = _merge_detection_evidence(
                kept[duplicate_index], candidate
            )
            continue
        kept.append(candidate)
    return kept


def _detections_overlap(
    left: DetectionBox,
    right: DetectionBox,
    *,
    iou_threshold: float,
    containment_threshold: float,
) -> bool:
    return (
        _bbox_iou(left.bbox, right.bbox) >= iou_threshold
        or _overlap_over_smaller(left.bbox, right.bbox) >= containment_threshold
    )


def _text_detection_groups(
    detections: list[DetectionBox],
    *,
    bubbles: tuple[DetectionBox, ...] | list[DetectionBox],
    iou_threshold: float,
    containment_threshold: float,
    bubble_text_containment: float,
    strong_bubble_threshold: float,
    secondary_candidate_threshold: float,
) -> list[list[DetectionBox]]:
    """Group primaries first, then partition OCR evidence by child line.

    Each detailed secondary-OCR line has at most one primary owner. Lines without a
    primary match are rebuilt as OCR-only fallback candidates, so evidence
    is never dropped and an outside SFX line can never leak into dialogue.
    """

    primary = [item for item in detections if not _is_ocr_secondary(item)]
    secondary = [item for item in detections if _is_ocr_secondary(item)]
    groups: list[list[DetectionBox]] = []
    for detection in sorted(primary, key=lambda item: item.score, reverse=True):
        matching = [
            index
            for index, group in enumerate(groups)
            if any(
                _detections_overlap(
                    detection,
                    member,
                    iou_threshold=iou_threshold,
                    containment_threshold=containment_threshold,
                )
                for member in group
            )
        ]
        if not matching:
            groups.append([detection])
            continue
        first = matching[0]
        groups[first].append(detection)
        for index in reversed(matching[1:]):
            groups[first].extend(groups.pop(index))

    primary_group_count = len(groups)
    strong_bubble_owners = [
        _primary_group_strong_bubble_owner(
            group,
            bubbles,
            bubble_text_containment=bubble_text_containment,
            strong_bubble_threshold=strong_bubble_threshold,
        )
        for group in groups
    ]
    unmatched_by_source: dict[
        tuple[tuple[str, ...], tuple[str, ...]],
        list[tuple[DetectionBox, tuple[BBox, str, float]]],
    ] = {}
    owned_lines: dict[int, list[tuple[BBox, str, float]]] = {}
    fallback_detections: list[DetectionBox] = []
    # Assign detailed OCR evidence in reading order, not confidence order.
    # Confidence-first assignment can see a high-confidence tail line before
    # the lower-confidence line that spatially connects it to the paragraph;
    # the anti-bridge guard then incorrectly emits that tail as a separate
    # fallback Region.  Geometry ownership remains authoritative, while this
    # stable order lets a prose block grow from top to bottom.
    for detection in sorted(
        secondary,
        key=lambda item: (item.bbox[1], item.bbox[0], -item.score),
    ):
        # A multi-box legacy result with no aligned per-line text is not
        # losslessly splittable.  Retain it as a review-only fallback rather
        # than attaching or discarding the whole bridge block.
        if (
            len(detection.text_boxes) > 1
            and len(detection.text_lines) != len(detection.text_boxes)
        ):
            fallback_detections.append(detection)
            continue

        entries = _detection_line_entries(detection, fallback_to_bbox=True)
        assigned: dict[int, list[tuple[BBox, str, float]]] = {}
        ambiguous_groups: set[int] = set()
        unmatched: list[tuple[BBox, str, float]] = []
        for entry in entries:
            owner, ambiguous = _secondary_line_owner(
                entry[0],
                groups[:primary_group_count],
                strong_bubble_owners=strong_bubble_owners,
                iou_threshold=iou_threshold,
                containment_threshold=containment_threshold,
            )
            # A numeric line at a page edge must not be absorbed by a large
            # free-text ONNX block.  It may only belong to a primary when that
            # primary has a verified, strong bubble owner; otherwise retain it
            # as its own review-only fallback candidate.
            if (
                owner is not None
                and _has_page_marker_provenance(detection)
                and strong_bubble_owners[owner] is None
            ):
                owner = None
                ambiguous = False
            if owner is not None and strong_bubble_owners[owner] is None:
                # A coarse ONNX free-text box can span a panel divider.  Once
                # an owner has a local EasyOCR paragraph, another spatially
                # disconnected paragraph must remain a separate fallback
                # instead of being pulled into that large primary region.
                existing = owned_lines.get(owner, [])
                candidate_lines = [
                    _OcrLine(*line_entry)
                    for line_entry in [*existing, entry]
                ]
                if existing and len(_ocr_line_groups(candidate_lines)) > 1:
                    owner = None
                    ambiguous = False
            if owner is None:
                unmatched.append(entry)
                continue
            assigned.setdefault(owner, []).append(entry)
            owned_lines.setdefault(owner, []).append(entry)
            if ambiguous:
                ambiguous_groups.add(owner)

        for owner, owned_entries in assigned.items():
            fragment = _secondary_fragment(
                detection,
                owned_entries,
                ambiguous_owner=owner in ambiguous_groups,
            )
            if fragment.score >= secondary_candidate_threshold:
                groups[owner].append(fragment)
            else:
                unmatched.extend(owned_entries)

        if unmatched:
            key = (detection.provenance, detection.review_reasons)
            unmatched_by_source.setdefault(key, []).extend(
                (detection, entry) for entry in unmatched
            )

    for source_entries in unmatched_by_source.values():
        source_detection = source_entries[0][0]
        unique_entries = _unique_line_entries([entry for _source, entry in source_entries])
        lines = [_OcrLine(*entry) for entry in unique_entries]
        for line_group in _ocr_line_groups(lines):
            fallback_detections.append(
                _secondary_fragment(
                    source_detection,
                    [(line.bbox, line.text, line.score) for line in line_group],
                )
            )

    fallback_groups: list[list[DetectionBox]] = []
    for detection in sorted(
        fallback_detections,
        key=lambda item: item.score,
        reverse=True,
    ):
        matching_fallback = [
            index
            for index, group in enumerate(fallback_groups)
            if any(
                _detections_overlap(
                    detection,
                    member,
                    iou_threshold=iou_threshold,
                    containment_threshold=containment_threshold,
                )
                for member in group
            )
        ]
        if not matching_fallback:
            fallback_groups.append([detection])
            continue
        first = matching_fallback[0]
        fallback_groups[first].append(detection)
        for index in reversed(matching_fallback[1:]):
            fallback_groups[first].extend(fallback_groups.pop(index))
    groups.extend(fallback_groups)
    return groups


def _is_ocr_secondary(detection: DetectionBox) -> bool:
    return bool(detection.provenance) and all(
        source.startswith(("easyocr_secondary", "paddleocr_secondary"))
        for source in detection.provenance
    )


def _secondary_line_owner(
    line_bbox: BBox,
    primary_groups: list[list[DetectionBox]],
    *,
    strong_bubble_owners: list[DetectionBox | None],
    iou_threshold: float,
    containment_threshold: float,
) -> tuple[int | None, bool]:
    """Choose one deterministic primary owner for a detailed OCR line."""

    line_area = max(_bbox_area(line_bbox), 1)
    candidates: list[
        tuple[tuple[float, float, float, float, float, int], int]
    ] = []
    for group_index, group in enumerate(primary_groups):
        bubble_owner = strong_bubble_owners[group_index]
        if bubble_owner is not None and not _line_belongs_to_bubble(
            line_bbox,
            bubble_owner.bbox,
        ):
            continue
        best_rank: tuple[float, float, float, float, float, int] | None = None
        for member in group:
            x1 = max(line_bbox[0], member.bbox[0])
            y1 = max(line_bbox[1], member.bbox[1])
            x2 = min(line_bbox[2], member.bbox[2])
            y2 = min(line_bbox[3], member.bbox[3])
            intersection = max(0, x2 - x1) * max(0, y2 - y1)
            child_coverage = intersection / line_area
            iou = _bbox_iou(line_bbox, member.bbox)
            overlap = _overlap_over_smaller(line_bbox, member.bbox)
            center_inside = _box_center_inside(member.bbox, line_bbox)
            if not (
                (iou >= iou_threshold or overlap >= containment_threshold)
                and (center_inside or child_coverage >= 0.50)
            ):
                continue
            rank = (
                float(center_inside),
                child_coverage,
                overlap,
                iou,
                member.score,
                -group_index,
            )
            if best_rank is None or rank > best_rank:
                best_rank = rank
        if best_rank is not None:
            candidates.append((best_rank, group_index))
    if not candidates:
        return None, False
    candidates.sort(reverse=True)
    ambiguous = (
        len(candidates) > 1
        and candidates[0][0][0] == candidates[1][0][0]
        and abs(candidates[0][0][1] - candidates[1][0][1]) < 0.10
    )
    return candidates[0][1], ambiguous


def _primary_group_strong_bubble_owner(
    group: list[DetectionBox],
    bubbles: tuple[DetectionBox, ...] | list[DetectionBox],
    *,
    bubble_text_containment: float,
    strong_bubble_threshold: float,
) -> DetectionBox | None:
    representative = max(group, key=lambda item: item.score)
    owners: list[tuple[float, float, DetectionBox]] = []
    for bubble in bubbles:
        containment = _overlap_over_smaller(bubble.bbox, representative.bbox)
        if (
            containment >= bubble_text_containment
            and _box_center_inside(bubble.bbox, representative.bbox)
            and bubble.score >= strong_bubble_threshold
        ):
            owners.append((containment, bubble.score, bubble))
    if not owners:
        return None
    owners.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return owners[0][2]


def _line_belongs_to_bubble(line_bbox: BBox, bubble_bbox: BBox) -> bool:
    x1 = max(line_bbox[0], bubble_bbox[0])
    y1 = max(line_bbox[1], bubble_bbox[1])
    x2 = min(line_bbox[2], bubble_bbox[2])
    y2 = min(line_bbox[3], bubble_bbox[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    coverage = intersection / max(_bbox_area(line_bbox), 1)
    # Center-inside preserves legitimate text touching or slightly crossing a
    # bubble edge; majority coverage handles skewed boxes whose center rounds
    # just outside the detector rectangle.
    return _box_center_inside(bubble_bbox, line_bbox) or coverage >= 0.50


def _secondary_fragment(
    detection: DetectionBox,
    entries: list[tuple[BBox, str, float]],
    *,
    ambiguous_owner: bool = False,
) -> DetectionBox:
    ordered = _unique_line_entries(entries)
    boxes = tuple(entry[0] for entry in ordered)
    texts = tuple(entry[1] for entry in ordered)
    scores = tuple(entry[2] for entry in ordered)
    weights = [max(len(text), 1) for text in texts]
    score = sum(
        line_score * weight
        for line_score, weight in zip(scores, weights)
    ) / max(sum(weights), 1)
    bbox = (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )
    reasons = list(detection.review_reasons)
    if ambiguous_owner:
        reasons.append("ambiguous_owner")
    evidence_sources = tuple(
        dict.fromkeys(source for source, _value in detection.evidence_scores)
    ) or detection.provenance
    return DetectionBox(
        kind=detection.kind,
        bbox=bbox,
        score=score,
        provenance=detection.provenance,
        review_reasons=tuple(dict.fromkeys(reasons)),
        support_count=1,
        evidence_scores=tuple((source, score) for source in evidence_sources),
        text_boxes=boxes,
        text=" ".join(text for text in texts if text),
        text_lines=texts,
        text_box_scores=scores,
    )


def fuse_text_detections(
    detections: list[DetectionBox],
    bubbles: tuple[DetectionBox, ...] | list[DetectionBox] = (),
    *,
    iou_threshold: float = 0.60,
    containment_threshold: float = 0.80,
    bubble_text_containment: float = 0.60,
    strong_bubble_threshold: float = 0.65,
    corroboration_bonus: float = 0.08,
    secondary_candidate_threshold: float = 0.0,
) -> list[DetectionBox]:
    """Fuse text evidence across views, engines, and detector classes.

    The winning box is never geometrically unioned with its duplicates.  That
    preserves the existing fail-closed mask contract while eliminating the
    exact ``text_bubble``/``text_free`` duplicates seen on English pages.
    """

    if not detections:
        return []
    fused: list[DetectionBox] = []
    groups = _text_detection_groups(
        detections,
        bubbles=bubbles,
        iou_threshold=iou_threshold,
        containment_threshold=containment_threshold,
        bubble_text_containment=bubble_text_containment,
        strong_bubble_threshold=strong_bubble_threshold,
        secondary_candidate_threshold=secondary_candidate_threshold,
    )
    for group in groups:
        primary = [item for item in group if not _is_ocr_secondary(item)]
        secondary = [item for item in group if _is_ocr_secondary(item)]
        pool = primary or secondary
        representative = max(pool, key=lambda item: item.score)
        sources = tuple(
            dict.fromkeys(source for item in group for source in item.provenance)
        )
        reasons = list(
            dict.fromkeys(reason for item in group for reason in item.review_reasons)
        )
        evidence_scores = tuple(
            dict.fromkeys(
                evidence
                for item in group
                for evidence in (
                    item.evidence_scores
                    or tuple((source, item.score) for source in item.provenance)
                )
            )
        )
        if not primary:
            reasons.append("fallback_detection")

        score = representative.score
        if primary and secondary:
            score = min(0.99, score + corroboration_bonus)

        owners: list[tuple[float, float, DetectionBox]] = []
        for bubble in bubbles:
            containment = _overlap_over_smaller(bubble.bbox, representative.bbox)
            if (
                containment >= bubble_text_containment
                and _box_center_inside(bubble.bbox, representative.bbox)
            ):
                owners.append((containment, bubble.score, bubble))
        owners.sort(key=lambda item: (item[0], item[1]), reverse=True)
        strong_owner = bool(owners and owners[0][1] >= strong_bubble_threshold)
        owner_ambiguous = (
            len(owners) > 1
            and owners[0][0] - owners[1][0] < 0.10
        )
        original_kinds = {item.kind for item in group}

        if strong_owner:
            kind: DetectionKind = "text_bubble"
            if original_kinds == {"text_free"}:
                reasons.append("class_conflict")
        elif "text_free" in original_kinds:
            kind = "text_free"
        elif owners:
            # Preserve a weak but geometrically plausible bubble relationship;
            # the aggregate ready threshold will keep it review-only.
            kind = "text_bubble"
        else:
            kind = "text_free"
            reasons.append("class_conflict")

        if owner_ambiguous:
            reasons.append("ambiguous_owner")

        # ONNX supplies the semantic block and bubble relationship, while
        # Secondary OCR supplies tighter per-line geometry. Prefer those child
        # boxes so OCR and inpainting never fall back to the coarse union box.
        secondary_items = [
            item for item in group if _has_secondary_ocr_provenance(item)
        ]
        child_items = secondary_items or [item for item in group if item.text_boxes]
        text_boxes = _ordered_unique_text_boxes(
            [box for item in child_items for box in item.text_boxes]
        )
        detection_text = _combined_detection_text(secondary_items or child_items)

        fused.append(
            DetectionBox(
                kind=kind,
                bbox=representative.bbox,
                score=score,
                provenance=sources,
                review_reasons=tuple(dict.fromkeys(reasons)),
                support_count=sum(item.support_count for item in group),
                evidence_scores=evidence_scores,
                text_boxes=text_boxes,
                text=detection_text,
            )
        )
    return sorted(fused, key=lambda item: item.score, reverse=True)


def fuse_page_detections(
    detections: PageDetections,
    *,
    iou_threshold: float = 0.60,
    containment_threshold: float = 0.80,
    strong_bubble_threshold: float = 0.65,
) -> PageDetections:
    fused = fuse_text_detections(
        list(detections.all_text),
        detections.bubbles,
        iou_threshold=iou_threshold,
        containment_threshold=containment_threshold,
        strong_bubble_threshold=strong_bubble_threshold,
    )
    return PageDetections(
        bubbles=detections.bubbles,
        text_bubbles=tuple(item for item in fused if item.kind == "text_bubble"),
        text_free=tuple(item for item in fused if item.kind == "text_free"),
        joint=detections.joint,
    )


class ComicOnnxDetector:
    """Joint RT-DETR-v2 comic bubble and text detector."""

    LABELS: dict[int, DetectionKind] = {
        0: "bubble",
        1: "text_bubble",
        2: "text_free",
    }

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        session=None,
        confidence_threshold: float = 0.50,
        input_size: int = 640,
        slice_ratio_threshold: float = 3.5,
        slice_target_ratio: float = 3.0,
        slice_overlap: float = 0.20,
        nms_iou: float = 0.50,
        tile_enabled: bool = True,
        tile_scales: tuple[float, ...] | list[float] = (1.0, 0.65),
        tile_overlap: float = 0.20,
        tile_trigger_ratio: float = 1.0,
        max_tile_views: int = 8,
        text_fusion_iou: float = 0.60,
        text_fusion_containment: float = 0.80,
        strong_bubble_threshold: float = 0.65,
        fuse_cross_class: bool = False,
    ) -> None:
        self.confidence_threshold = float(confidence_threshold)
        self.input_size = int(input_size)
        if self.input_size != 640:
            raise ValueError(
                "detector-v4-s_int8.onnx has a fixed 640x640 input; "
                f"got input_size={self.input_size}"
            )
        self.slice_ratio_threshold = float(slice_ratio_threshold)
        self.slice_target_ratio = float(slice_target_ratio)
        self.slice_overlap = float(slice_overlap)
        self.nms_iou = float(nms_iou)
        self.tile_enabled = bool(tile_enabled)
        self.tile_scales = tuple(float(scale) for scale in tile_scales if float(scale) > 0)
        self.tile_overlap = min(max(float(tile_overlap), 0.0), 0.75)
        self.tile_trigger_ratio = max(float(tile_trigger_ratio), 1.0)
        # Despite the historical key name, this is a total inference-view cap
        # and includes the mandatory full-page view.
        self.max_tile_views = max(1, int(max_tile_views))
        self.text_fusion_iou = float(text_fusion_iou)
        self.text_fusion_containment = float(text_fusion_containment)
        self.strong_bubble_threshold = float(strong_bubble_threshold)
        self.fuse_cross_class = bool(fuse_cross_class)
        if session is not None:
            self.session = session
            self.model_path = Path(model_path) if model_path else None
        else:
            self.model_path = ensure_comic_onnx_model(model_path)
            self.session = _create_onnx_session(self.model_path)

    def _slice_windows(self, height: int, width: int) -> list[tuple[int, int]]:
        if width <= 0 or height / width <= self.slice_ratio_threshold:
            return [(0, height)]
        slice_height = max(1, min(height, int(round(width * self.slice_target_ratio))))
        step = max(1, int(round(slice_height * (1.0 - self.slice_overlap))))
        windows: list[tuple[int, int]] = []
        start = 0
        while start < height:
            end = min(height, start + slice_height)
            windows.append((start, end))
            if end == height:
                break
            start += step
        return windows

    @staticmethod
    def _axis_starts(length: int, window: int, overlap: float) -> list[int]:
        if window >= length:
            return [0]
        step = max(1, int(round(window * (1.0 - overlap))))
        starts = list(range(0, max(1, length - window + 1), step))
        last = length - window
        if not starts or starts[-1] != last:
            starts.append(last)
        return starts

    def _view_windows(self, height: int, width: int) -> list[tuple[int, int, int, int, str]]:
        """Return one global view plus bounded overlapping detail views."""

        if height <= 0 or width <= 0:
            return []
        full = (0, 0, width, height, "onnx_full")
        if not self.tile_enabled:
            # Non-English rollout retains the exact legacy tall-slice policy:
            # ordinary pages get one full view; extreme pages get only their
            # overlapping vertical slices.
            return [
                (0, start_y, width, end_y, "onnx_legacy_slice")
                for start_y, end_y in self._slice_windows(height, width)
            ]
        if self.max_tile_views == 1:
            return [full]

        detail_buckets: list[list[tuple[int, int, int, int, str]]] = []
        seen_geometry = {full[:4]}
        # Preserve the former tall-page behaviour, but keep the full-page view
        # as context.
        if height / max(width, 1) > self.slice_ratio_threshold:
            tall_windows: list[tuple[int, int, int, int, str]] = []
            for start_y, end_y in self._slice_windows(height, width):
                window = (0, start_y, width, end_y, "onnx_tall_tile")
                if window[:4] in seen_geometry:
                    continue
                seen_geometry.add(window[:4])
                tall_windows.append(window)
            if tall_windows:
                detail_buckets.append(tall_windows)

        short_side = min(height, width)
        for scale in self.tile_scales:
            # Crop geometry follows the configured page scale exactly.  The
            # fixed 640 model input is only the resize target, not a minimum
            # crop size; smaller pages still benefit from a .65 detail pass.
            side = min(short_side, max(1, int(round(short_side * min(scale, 1.0)))))
            if side < 32:
                continue
            scale_windows: list[tuple[int, int, int, int, str]] = []
            x_starts = self._axis_starts(width, side, self.tile_overlap)
            y_starts = self._axis_starts(height, side, self.tile_overlap)
            for y1 in y_starts:
                for x1 in x_starts:
                    window = (x1, y1, x1 + side, y1 + side, "onnx_tile")
                    if window[:4] in seen_geometry:
                        continue
                    seen_geometry.add(window[:4])
                    scale_windows.append(window)
            if scale_windows:
                detail_buckets.append(scale_windows)

        detail_budget = self.max_tile_views - 1
        if not detail_buckets or detail_budget <= 0:
            return [full]
        allocations = [0] * len(detail_buckets)
        remaining = detail_budget
        # At the normal cap of eight, reserve coverage for every non-empty
        # scale bucket before distributing spare views.  This prevents 1.0
        # tiles from starving the .65 scale.
        for index in range(min(len(detail_buckets), remaining)):
            allocations[index] = 1
            remaining -= 1
        while remaining > 0:
            candidates = [
                index
                for index, bucket in enumerate(detail_buckets)
                if allocations[index] < len(bucket)
            ]
            if not candidates:
                break
            index = max(
                candidates,
                key=lambda item: (
                    len(detail_buckets[item]) / (allocations[item] + 1),
                    len(detail_buckets[item]) - allocations[item],
                    -item,
                ),
            )
            allocations[index] += 1
            remaining -= 1

        detail: list[tuple[int, int, int, int, str]] = []
        for bucket, count in zip(detail_buckets, allocations):
            if count <= 0:
                continue
            if count >= len(bucket):
                detail.extend(bucket)
                continue
            indexes = np.linspace(0, len(bucket) - 1, count, dtype=int)
            detail.extend(bucket[int(index)] for index in indexes)
        return [full, *detail]

    def _detect_single(
        self,
        image_bgr: np.ndarray,
        offset_x: int = 0,
        offset_y: int = 0,
        provenance: str = "onnx_full",
    ) -> list[DetectionBox]:
        height, width = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(
            rgb,
            (self.input_size, self.input_size),
            interpolation=cv2.INTER_LINEAR,
        )
        images = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        # This exported model intentionally expects [width, height], unlike
        # the more common [height, width] convention.
        original_size = np.asarray([[width, height]], dtype=np.int64)
        try:
            labels, boxes, scores = self.session.run(
                None,
                {"images": images, "orig_target_sizes": original_size},
            )[:3]
        except Exception as exc:
            raise DetectorUnavailableError(f"Comic detector inference failed: {exc}") from exc

        labels = np.asarray(labels).reshape(-1)
        scores = np.asarray(scores).reshape(-1)
        boxes = np.asarray(boxes).reshape(-1, 4)
        results: list[DetectionBox] = []
        for raw_label, raw_box, raw_score in zip(labels, boxes, scores):
            score = float(raw_score)
            kind = self.LABELS.get(int(raw_label))
            if kind is None or score < self.confidence_threshold:
                continue
            x1, y1, x2, y2 = (int(round(float(value))) for value in raw_box)
            x1, x2 = sorted((max(0, min(x1, width)), max(0, min(x2, width))))
            y1, y2 = sorted((max(0, min(y1, height)), max(0, min(y2, height))))
            if x1 >= x2 or y1 >= y2:
                continue
            results.append(
                DetectionBox(
                    kind,
                    (x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y),
                    score,
                    provenance=(provenance,),
                    evidence_scores=((provenance, score),),
                )
            )
        return results

    def detect(self, image: np.ndarray) -> PageDetections:
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("ComicOnnxDetector expects a BGR HxWx3 image")
        height, width = image.shape[:2]
        detections: list[DetectionBox] = []
        for x1, y1, x2, y2, provenance in self._view_windows(height, width):
            detections.extend(
                self._detect_single(
                    image[y1:y2, x1:x2],
                    offset_x=x1,
                    offset_y=y1,
                    provenance=provenance,
                )
            )
        detections = class_aware_nms(detections, self.nms_iou)
        bubbles = tuple(item for item in detections if item.kind == "bubble")
        text_candidates = [item for item in detections if item.kind != "bubble"]
        text = (
            fuse_text_detections(
                text_candidates,
                bubbles,
                iou_threshold=self.text_fusion_iou,
                containment_threshold=self.text_fusion_containment,
                strong_bubble_threshold=self.strong_bubble_threshold,
            )
            if self.fuse_cross_class
            else text_candidates
        )
        return PageDetections(
            bubbles=bubbles,
            text_bubbles=tuple(item for item in text if item.kind == "text_bubble"),
            text_free=tuple(item for item in text if item.kind == "text_free"),
            joint=True,
        )


@dataclass(frozen=True, slots=True)
class _OcrLine:
    bbox: BBox
    text: str
    score: float


def _easyocr_detailed_detections(raw) -> list[_OcrLine]:
    results: list[_OcrLine] = []
    for item in raw or ():
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        polygon, text, confidence = item[:3]
        boxes = _normalise_easyocr_boxes([polygon])
        if not boxes:
            continue
        try:
            score = float(confidence)
        except (TypeError, ValueError):
            continue
        results.append(
            _OcrLine(
                boxes[0],
                str(text or "").strip(),
                min(max(score, 0.0), 1.0),
            )
        )
    return results


def _merge_bboxes(boxes: list[BBox] | tuple[BBox, ...]) -> BBox:
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def _is_numeric_page_marker(
    line: _OcrLine,
    page_shape: tuple[int, int] | None,
) -> bool:
    """Return True for short numeric-only text close to a page edge."""

    if page_shape is None or not re.fullmatch(r"[\s\-–—·•]*\d{1,4}[\s\-–—·•]*", line.text):
        return False
    page_height, page_width = page_shape
    x1, y1, x2, y2 = line.bbox
    margin_x = max(12, int(round(page_width * 0.08)))
    margin_y = max(12, int(round(page_height * 0.08)))
    return (
        x1 <= margin_x
        or x2 >= page_width - margin_x
        or y1 <= margin_y
        or y2 >= page_height - margin_y
    )


def _ocr_group_rank(
    line: _OcrLine,
    group: list[_OcrLine],
) -> tuple[float, float, float] | None:
    """Rank a local, non-transitive paragraph attachment.

    Only the nearest line and the stable column anchor are consulted.  A new
    line can join at most one existing group and groups are never unioned by a
    bridge line, avoiding the growing-bbox transitivity that joined separate
    panels in page-wide EasyOCR output.
    """

    lx1, ly1, lx2, ly2 = line.bbox
    line_width = max(lx2 - lx1, 1)
    line_height = max(ly2 - ly1, 1)
    ordered_group = sorted(group, key=lambda item: (item.bbox[1], item.bbox[0]))
    previous = ordered_group[-1]
    px1, py1, px2, py2 = previous.bbox
    previous_width = max(px2 - px1, 1)
    previous_height = max(py2 - py1, 1)
    group_heights = [max(1, item.bbox[3] - item.bbox[1]) for item in group]
    median_height = float(np.median(group_heights))
    height_ratio = max(line_height, median_height) / max(
        min(line_height, median_height),
        1.0,
    )
    if height_ratio > 1.80:
        return None

    y_overlap = max(0, min(ly2, py2) - max(ly1, py1))
    x_gap = max(px1 - lx2, lx1 - px2, 0)
    same_row = (
        y_overlap / max(min(line_height, previous_height), 1) >= 0.55
        and x_gap <= max(6.0, median_height * 1.35)
    )
    if same_row:
        return (0.0, float(x_gap), abs(ly1 - py1))

    y_gap = max(ly1 - py2, 0)
    if ly1 < py1 or y_gap > max(6.0, median_height * 1.35):
        return None

    x_overlap = max(0, min(lx2, px2) - max(lx1, px1))
    overlap_ratio = x_overlap / max(min(line_width, previous_width), 1)
    centers = [
        (item.bbox[0] + item.bbox[2]) / 2.0
        for item in group
    ]
    left_edges = [item.bbox[0] for item in group]
    right_edges = [item.bbox[2] for item in group]
    anchor_center = float(np.median(centers))
    anchor_left = float(np.median(left_edges))
    anchor_right = float(np.median(right_edges))
    line_center = (lx1 + lx2) / 2.0
    anchor_tolerance = max(6.0, median_height * 1.25)
    column_aligned = (
        overlap_ratio >= 0.30
        or abs(line_center - anchor_center) <= anchor_tolerance
        or abs(lx1 - anchor_left) <= anchor_tolerance * 0.75
        or abs(lx2 - anchor_right) <= anchor_tolerance * 0.75
    )
    if not column_aligned:
        return None
    return (1.0, float(y_gap), abs(line_center - anchor_center))


def _ocr_line_groups(
    lines: list[_OcrLine],
    *,
    page_shape: tuple[int, int] | None = None,
) -> list[list[_OcrLine]]:
    if not lines:
        return []
    groups: list[list[_OcrLine]] = []
    for line in sorted(lines, key=lambda item: (item.bbox[1], item.bbox[0])):
        if _is_numeric_page_marker(line, page_shape):
            groups.append([line])
            continue
        matching = [
            (rank, index)
            for index, group in enumerate(groups)
            if not any(_is_numeric_page_marker(member, page_shape) for member in group)
            if (rank := _ocr_group_rank(line, group)) is not None
        ]
        if matching:
            _rank, index = min(matching)
            groups[index].append(line)
        else:
            groups.append([line])
    return groups


def _ocr_blocks(
    lines: list[_OcrLine],
    *,
    provenance: str,
    cluster_lines: bool = True,
    page_shape: tuple[int, int] | None = None,
) -> list[DetectionBox]:
    blocks: list[DetectionBox] = []
    groups = (
        _ocr_line_groups(lines, page_shape=page_shape)
        if cluster_lines
        else [[line] for line in lines]
    )
    for group in groups:
        ordered = sorted(group, key=lambda item: (item.bbox[1], item.bbox[0]))
        boxes = tuple(line.bbox for line in ordered)
        text = " ".join(line.text for line in ordered if line.text)
        weights = [max(len(line.text), 1) for line in ordered]
        score = sum(
            line.score * weight for line, weight in zip(ordered, weights)
        ) / max(sum(weights), 1)
        block_provenance = (provenance,)
        if len(ordered) == 1 and _is_numeric_page_marker(ordered[0], page_shape):
            block_provenance += (f"{provenance}:page_marker",)
        blocks.append(
            DetectionBox(
                "text_free",
                _merge_bboxes(boxes),
                score,
                provenance=block_provenance,
                evidence_scores=((provenance, score),),
                text_boxes=boxes,
                text=text,
                text_lines=tuple(line.text for line in ordered),
                text_box_scores=tuple(line.score for line in ordered),
            )
        )
    return blocks


class EasyOcrTextDetector:
    evidence_key = "easyocr"
    secondary_provenance = "easyocr_secondary:easyocr"

    def __init__(
        self,
        source_lang: str,
        reader=None,
        *,
        confidence_threshold: float = 0.0,
        undetailed_score: float = 0.55,
        provenance: str = "easyocr",
    ) -> None:
        self.source_lang = source_lang
        self.reader = reader
        self.confidence_threshold = float(confidence_threshold)
        self.undetailed_score = float(undetailed_score)
        self.provenance = provenance

    def detect(
        self,
        image: np.ndarray,
        *,
        cluster_lines: bool | None = None,
    ) -> PageDetections:
        if self.reader is None:
            from pipeline.state import get_easyocr_reader
            self.reader = get_easyocr_reader(self.source_lang, detector=True)

        lines: list[_OcrLine] = []
        english_page_secondary = self.source_lang.strip().lower() in {
            "en",
            "eng",
            "english",
        }
        if english_page_secondary and hasattr(self.reader, "readtext"):
            try:
                detailed = self.reader.readtext(
                    image,
                    detail=1,
                    paragraph=False,
                )
                lines = _easyocr_detailed_detections(detailed)
            except Exception as exc:
                logger.warning("EasyOCR detailed detection failed; using boxes only: %s", exc)
        if not lines:
            detected = self.reader.detect(image)
            raw_groups = detected if isinstance(detected, tuple) else (detected,)
            boxes: list[BBox] = []
            for raw in raw_groups:
                boxes.extend(_normalise_easyocr_boxes(raw))
            lines = [
                _OcrLine(box, "", self.undetailed_score) for box in boxes
            ]

        detections = [
            detection
            for detection in _ocr_blocks(
                lines,
                provenance=self.provenance,
                # Page-wide line clustering is an English recall feature.
                # Japanese/legacy detection must preserve separate vertical
                # boxes so its existing manga reading-order path remains valid.
                cluster_lines=(
                    self.source_lang.strip().lower() in {"en", "eng", "english"}
                    if cluster_lines is None
                    else bool(cluster_lines)
                ),
                page_shape=image.shape[:2],
            )
            if detection.score >= self.confidence_threshold
            and _bbox_area(detection.bbox) > 0
        ]
        return PageDetections(
            text_free=tuple(class_aware_nms(detections, iou_threshold=0.60)),
            joint=False,
        )


def _paddle_line_from_result(
    result: object,
    *,
    width: int,
    height: int,
) -> _OcrLine | None:
    """Normalize the narrow runtime contract without importing PaddleOCR here."""

    def value(name: str, default=None):
        if isinstance(result, dict):
            return result.get(name, default)
        return getattr(result, name, default)

    raw_bbox = value("bbox", value("polygon"))
    try:
        coordinates = np.asarray(raw_bbox, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if coordinates.shape == (4,):
        x1, y1, x2, y2 = coordinates.tolist()
    elif coordinates.ndim == 2 and coordinates.shape[0] >= 3 and coordinates.shape[1] >= 2:
        x1 = float(np.min(coordinates[:, 0]))
        y1 = float(np.min(coordinates[:, 1]))
        x2 = float(np.max(coordinates[:, 0]))
        y2 = float(np.max(coordinates[:, 1]))
    else:
        return None
    if not np.isfinite((x1, y1, x2, y2)).all():
        return None
    bbox = (
        max(0, min(width, int(np.floor(x1)))),
        max(0, min(height, int(np.floor(y1)))),
        max(0, min(width, int(np.ceil(x2)))),
        max(0, min(height, int(np.ceil(y2)))),
    )
    if _bbox_area(bbox) <= 0:
        return None
    raw_confidence = value(
        "confidence",
        value("detection_confidence", value("score", 0.0)),
    )
    try:
        confidence = min(max(float(raw_confidence), 0.0), 1.0)
    except (TypeError, ValueError):
        return None
    return _OcrLine(
        bbox=bbox,
        text=str(value("text", "") or "").strip(),
        score=confidence,
    )


class PaddleOcrTextDetector:
    """English secondary detector backed by the shared local Paddle runtime."""

    evidence_key = "paddleocr"

    def __init__(
        self,
        *,
        runtime=None,
        confidence_threshold: float = 0.0,
        inference_engine: str = "onnxruntime",
        device: str = "cpu",
        detector_model_name: str = "PP-OCRv5_mobile_det",
        recognizer_model_name: str = "en_PP-OCRv5_mobile_rec",
        fallback: EasyOcrTextDetector | None = None,
    ) -> None:
        self.runtime = runtime
        self.confidence_threshold = float(confidence_threshold)
        self.inference_engine = str(inference_engine).strip().lower() or "onnxruntime"
        self.device = str(device).strip().lower() or "cpu"
        self.detector_model_name = str(detector_model_name)
        self.recognizer_model_name = str(recognizer_model_name)
        self.secondary_provenance = (
            f"paddleocr_secondary:{self.inference_engine}"
        )
        self.fallback = fallback

    def detect(
        self,
        image: np.ndarray,
        *,
        cluster_lines: bool = True,
    ) -> PageDetections:
        from pipeline.paddle_ocr import PaddleOcrError

        try:
            if self.runtime is None:
                from pipeline.state import get_paddle_ocr_runtime

                self.runtime = get_paddle_ocr_runtime(
                    detector_model_name=self.detector_model_name,
                    recognizer_model_name=self.recognizer_model_name,
                    engine=self.inference_engine,
                    device=self.device,
                )
            # OpenCV owns page loading in this pipeline, so the runtime contract
            # deliberately receives a contiguous BGR array.
            raw_lines = self.runtime.detect_lines(np.ascontiguousarray(image))
        except PaddleOcrError as exc:
            if self.fallback is None:
                raise
            logger.warning(
                "PaddleOCR secondary pass unavailable; using EasyOCR rollback: %s",
                exc,
            )
            return self.fallback.detect(image, cluster_lines=cluster_lines)

        height, width = image.shape[:2]
        lines = [
            line
            for item in (raw_lines or ())
            if (line := _paddle_line_from_result(item, width=width, height=height))
            is not None
        ]
        detections = [
            detection
            for detection in _ocr_blocks(
                lines,
                provenance=self.evidence_key,
                cluster_lines=cluster_lines,
                page_shape=image.shape[:2],
            )
            if detection.score >= self.confidence_threshold
            and _bbox_area(detection.bbox) > 0
        ]
        return PageDetections(
            text_free=tuple(class_aware_nms(detections, iou_threshold=0.60)),
            joint=False,
        )


def _secondary_provenance(source: str, secondary: TextDetector) -> str:
    if source.startswith(("easyocr_secondary", "paddleocr_secondary")):
        return source
    page_marker = source.endswith(":page_marker")
    if source.startswith("easyocr"):
        base = "easyocr_secondary:easyocr"
    elif source.startswith("paddleocr"):
        base = str(
            getattr(
                secondary,
                "secondary_provenance",
                "paddleocr_secondary:onnxruntime",
            )
        )
    else:
        base = str(
            getattr(
                secondary,
                "secondary_provenance",
                f"secondary_ocr:{source}",
            )
        )
    return f"{base}:page_marker" if page_marker else base


class HybridComicDetector:
    """High-recall English detector with review-only OCR supplementation."""

    def __init__(
        self,
        primary: ComicOnnxDetector,
        secondary: TextDetector,
        *,
        text_fusion_iou: float = 0.60,
        text_fusion_containment: float = 0.80,
        strong_bubble_threshold: float = 0.65,
    ) -> None:
        self.primary = primary
        self.secondary = secondary
        self.text_fusion_iou = float(text_fusion_iou)
        self.text_fusion_containment = float(text_fusion_containment)
        self.strong_bubble_threshold = float(strong_bubble_threshold)

    def detect(self, image: np.ndarray) -> PageDetections:
        primary = self.primary.detect(image)
        try:
            # Keep detailed OCR lines separate until ONNX ownership has
            # been assigned.  This prevents a page-wide prose block from
            # bridging unrelated primaries/panels before fusion.
            if isinstance(
                self.secondary,
                (EasyOcrTextDetector, PaddleOcrTextDetector),
            ):
                secondary = self.secondary.detect(image, cluster_lines=False)
            else:
                secondary = self.secondary.detect(image)
            secondary_text = [
                replace(
                    item,
                    provenance=tuple(
                        _secondary_provenance(source, self.secondary)
                        for source in (
                            item.provenance
                            or (str(getattr(self.secondary, "evidence_key", "ocr")),)
                        )
                    ),
                )
                for item in secondary.all_text
            ]
        except Exception as exc:
            # The verified ONNX result remains usable if the optional recall
            # pass cannot initialize (offline first run, corrupt EasyOCR cache,
            # or an unsupported language build).
            logger.warning("Secondary OCR pass unavailable: %s", exc)
            secondary_text = []

        fused = fuse_text_detections(
            [*primary.all_text, *secondary_text],
            primary.bubbles,
            iou_threshold=self.text_fusion_iou,
            containment_threshold=self.text_fusion_containment,
            strong_bubble_threshold=self.strong_bubble_threshold,
            secondary_candidate_threshold=float(
                getattr(self.secondary, "confidence_threshold", 0.0)
            ),
        )
        return PageDetections(
            bubbles=primary.bubbles,
            text_bubbles=tuple(item for item in fused if item.kind == "text_bubble"),
            text_free=tuple(item for item in fused if item.kind == "text_free"),
            joint=True,
        )


class ComicTextDetector:
    """Adapter for an explicitly configured GPL Comic Text Detector checkout."""

    def __init__(self, repo_path: str | Path, model_path: str | Path, input_size: int = 1024) -> None:
        repo = Path(repo_path)
        model = Path(model_path)
        if not repo.is_dir() or not model.is_file():
            raise DetectorUnavailableError(
                "CTD needs valid ctd_repo_path and ctd_model_path settings"
            )
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        try:
            inference = importlib.import_module("inference")
            self._model = inference.TextDetector(str(model), input_size=input_size, device="cpu")
        except Exception as exc:
            raise DetectorUnavailableError(f"Could not initialize CTD: {exc}") from exc

    def detect(self, image: np.ndarray) -> PageDetections:
        _raw_mask, _refined_mask, blocks = self._model(image)
        height, width = image.shape[:2]
        results: list[DetectionBox] = []
        for block in blocks:
            x1, y1, x2, y2 = (int(value) for value in block.xyxy)
            bbox = (
                max(0, x1),
                max(0, y1),
                min(width, x2),
                min(height, y2),
            )
            if bbox[0] < bbox[2] and bbox[1] < bbox[3]:
                results.append(DetectionBox("text_free", bbox, 1.0))
        return PageDetections(text_free=tuple(results), joint=False)


def create_text_detector(source_lang: str, reader=None) -> TextDetector:
    config = load()
    settings = config.get("text_detection", {})
    english_ocr = config.get("ocr", {}).get("english", {})
    engine = str(settings.get("engine", "comic_onnx")).strip().lower()
    if engine in {"comic_onnx", "onnx", "rtdetr"}:
        language = source_lang.strip().lower()
        english_profile = str(settings.get("english_profile", "quality")).strip().lower()
        english_quality_profile = (
            language in {"en", "eng", "english"}
            and english_profile == "quality"
        )
        text_fusion_iou = float(settings.get("text_fusion_iou", 0.60))
        text_fusion_containment = float(
            settings.get("text_fusion_containment", 0.80)
        )
        strong_bubble_threshold = float(
            settings.get("strong_bubble_owner_threshold", 0.65)
        )
        primary = ComicOnnxDetector(
            model_path=settings.get("model_path") or None,
            confidence_threshold=float(
                settings.get("candidate_confidence_threshold", 0.30)
                if english_quality_profile
                else settings.get("confidence_threshold", 0.50)
            ),
            input_size=int(settings.get("input_size", 640)),
            slice_ratio_threshold=float(settings.get("slice_ratio_threshold", 3.5)),
            slice_target_ratio=float(settings.get("slice_target_ratio", 3.0)),
            slice_overlap=float(settings.get("slice_overlap", 0.20)),
            nms_iou=float(settings.get("nms_iou", 0.50)),
            tile_enabled=(
                english_quality_profile
                and bool(settings.get("tile_enabled", True))
            ),
            tile_scales=settings.get("tile_scales", (1.0, 0.65)),
            tile_overlap=float(settings.get("tile_overlap", 0.20)),
            tile_trigger_ratio=float(settings.get("tile_trigger_ratio", 1.0)),
            max_tile_views=int(settings.get("max_tile_views", 8)),
            text_fusion_iou=text_fusion_iou,
            text_fusion_containment=text_fusion_containment,
            strong_bubble_threshold=strong_bubble_threshold,
            fuse_cross_class=english_quality_profile,
        )
        secondary_enabled = bool(
            english_ocr.get(
                "secondary_detection",
                settings.get("easyocr_secondary", True),
            )
        )
        if english_quality_profile and secondary_enabled:
            provider = str(english_ocr.get("provider", "paddleocr")).strip().lower()
            easyocr_secondary = EasyOcrTextDetector(
                "en",
                reader=reader,
                confidence_threshold=float(
                    settings.get("easyocr_candidate_threshold", 0.35)
                ),
                undetailed_score=float(settings.get("easyocr_undetailed_score", 0.55)),
                provenance="easyocr",
            )
            if provider in {"paddleocr", "paddle"}:
                fallback_provider = str(
                    english_ocr.get("fallback_provider", "easyocr")
                ).strip().lower()
                secondary: TextDetector = PaddleOcrTextDetector(
                    confidence_threshold=float(
                        english_ocr.get(
                            "candidate_threshold",
                            settings.get("paddleocr_candidate_threshold", 0.35),
                        )
                    ),
                    inference_engine=str(
                        english_ocr.get("runtime", "onnxruntime")
                    ),
                    device=str(english_ocr.get("device", "cpu")),
                    detector_model_name=str(
                        english_ocr.get(
                            "detector_model",
                            "PP-OCRv5_mobile_det",
                        )
                    ),
                    recognizer_model_name=str(
                        english_ocr.get(
                            "recognizer_model",
                            "en_PP-OCRv5_mobile_rec",
                        )
                    ),
                    fallback=(
                        easyocr_secondary
                        if fallback_provider == "easyocr"
                        else None
                    ),
                )
            elif provider == "easyocr":
                secondary = easyocr_secondary
            else:
                raise DetectorUnavailableError(
                    "Unknown English OCR provider "
                    f"{provider!r}; use paddleocr or easyocr"
                )
            return HybridComicDetector(
                primary,
                secondary,
                text_fusion_iou=text_fusion_iou,
                text_fusion_containment=text_fusion_containment,
                strong_bubble_threshold=strong_bubble_threshold,
            )
        return primary
    if engine == "easyocr":
        return EasyOcrTextDetector(source_lang, reader=reader)
    if engine == "paddleocr":
        return PaddleOcrTextDetector()
    if engine == "ctd":
        return ComicTextDetector(
            settings.get("ctd_repo_path", ""),
            settings.get("ctd_model_path", ""),
            int(settings.get("ctd_input_size", 1024)),
        )
    raise DetectorUnavailableError(
        f"Unknown text_detection.engine {engine!r}; use comic_onnx, paddleocr, easyocr, or ctd"
    )
