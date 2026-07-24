"""Local PP-OCRv5 adapter backed by PaddleOCR's ONNX Runtime engine.

The rest of the pipeline consumes the small, stable data classes in this
module instead of depending on PaddleX result objects.  Importing this module
does not import :mod:`paddleocr`; model dependencies are loaded only when a
runtime instance is created.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image

from pipeline.models import BBox, Point


DEFAULT_DETECTOR_MODEL_NAME = "PP-OCRv5_mobile_det"
DEFAULT_RECOGNIZER_MODEL_NAME = "en_PP-OCRv5_mobile_rec"

ArrayColorOrder = Literal["bgr", "rgb"]
ImageInput = Image.Image | np.ndarray


class PaddleOcrError(RuntimeError):
    """Base class for failures that may activate the EasyOCR fallback."""


class PaddleOcrUnavailableError(PaddleOcrError):
    """Raised when PaddleOCR or its bundled model resources cannot load."""


class PaddleOcrInferenceError(PaddleOcrError):
    """Raised when an initialized PaddleOCR predictor fails at inference."""


@dataclass(frozen=True, slots=True)
class PaddleTextLine:
    """One normalized PaddleOCR line detection and optional recognition."""

    polygon: tuple[Point, ...]
    bbox: BBox
    detection_confidence: float
    text: str = ""
    recognition_confidence: float | None = None


@dataclass(frozen=True, slots=True)
class PaddleOcrResult:
    """Ordered text and line-level diagnostics for one input image."""

    text: str
    confidence: float | None
    lines: tuple[PaddleTextLine, ...]


def _clamped_score(value: object) -> float | None:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(score):
        return None
    return min(max(score, 0.0), 1.0)


def _as_bgr_image(
    image: ImageInput,
    *,
    array_color_order: ArrayColorOrder,
) -> np.ndarray:
    if isinstance(image, Image.Image):
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        return np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    array = np.asarray(image)
    if array.ndim == 2:
        return np.ascontiguousarray(cv2.cvtColor(_as_uint8(array), cv2.COLOR_GRAY2BGR))
    if array.ndim != 3 or array.shape[2] not in {1, 3, 4}:
        raise ValueError(
            "PaddleOCR input must be a PIL image or an HxW, HxWx1, "
            "HxWx3, or HxWx4 ndarray"
        )

    array = _as_uint8(array)
    if array.shape[2] == 1:
        return np.ascontiguousarray(cv2.cvtColor(array[:, :, 0], cv2.COLOR_GRAY2BGR))
    if array.shape[2] == 3:
        if array_color_order == "rgb":
            array = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
        return np.ascontiguousarray(array)

    conversion = (
        cv2.COLOR_RGBA2BGR
        if array_color_order == "rgb"
        else cv2.COLOR_BGRA2BGR
    )
    return np.ascontiguousarray(cv2.cvtColor(array, conversion))


def _as_uint8(array: np.ndarray) -> np.ndarray:
    if array.dtype == np.uint8:
        return array
    return np.clip(array, 0, 255).astype(np.uint8)


def _result_mapping(result: object) -> Mapping[str, object]:
    if isinstance(result, Mapping):
        nested = result.get("res")
        if isinstance(nested, Mapping):
            return nested
        return result

    nested = getattr(result, "res", None)
    if isinstance(nested, Mapping):
        return nested
    raise PaddleOcrInferenceError(
        f"Unexpected PaddleOCR result type: {type(result).__name__}"
    )


def _prediction_list(
    predictor: object,
    image: np.ndarray | list[np.ndarray],
    *,
    batch_size: int,
    stage: str,
) -> list[object]:
    try:
        output = predictor.predict(input=image, batch_size=batch_size)
    except Exception as exc:  # PaddleX exposes several backend-specific errors.
        raise PaddleOcrInferenceError(f"PaddleOCR {stage} failed: {exc}") from exc

    if output is None:
        return []
    if isinstance(output, Mapping):
        return [output]
    try:
        return list(output)
    except TypeError as exc:
        raise PaddleOcrInferenceError(
            f"PaddleOCR {stage} returned a non-iterable result"
        ) from exc


def _order_quad(points: np.ndarray) -> np.ndarray:
    """Return points as top-left, top-right, bottom-right, bottom-left."""

    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ordered = points[np.argsort(angles)]
    # Angle order is clockwise in image coordinates.  Rotate it to the
    # top-left-like point without the duplicate-index failure that the common
    # sum/difference heuristic has for diamond-shaped detections.
    start = min(
        range(4),
        key=lambda index: (
            ordered[index, 0] + ordered[index, 1],
            ordered[index, 1],
            ordered[index, 0],
        ),
    )
    return np.roll(ordered, -start, axis=0)


def _normalize_polygon(
    raw_polygon: object,
    *,
    image_width: int,
    image_height: int,
) -> tuple[tuple[Point, ...], BBox] | None:
    try:
        points = np.asarray(raw_polygon, dtype=np.float32).reshape(-1, 2)
    except (TypeError, ValueError):
        return None
    if len(points) < 4 or not np.isfinite(points).all():
        return None

    points[:, 0] = np.clip(points[:, 0], 0, max(image_width - 1, 0))
    points[:, 1] = np.clip(points[:, 1], 0, max(image_height - 1, 0))
    if len(points) != 4:
        points = cv2.boxPoints(cv2.minAreaRect(points))
    ordered = _order_quad(points)

    width = max(
        np.linalg.norm(ordered[0] - ordered[1]),
        np.linalg.norm(ordered[2] - ordered[3]),
    )
    height = max(
        np.linalg.norm(ordered[0] - ordered[3]),
        np.linalg.norm(ordered[1] - ordered[2]),
    )
    if width < 1.0 or height < 1.0:
        return None

    integer_points = tuple(
        (int(round(float(x))), int(round(float(y)))) for x, y in ordered
    )
    xs = [point[0] for point in integer_points]
    ys = [point[1] for point in integer_points]
    x1 = max(0, min(xs))
    y1 = max(0, min(ys))
    x2 = min(image_width, max(xs))
    y2 = min(image_height, max(ys))
    if x2 <= x1:
        x2 = min(image_width, x1 + 1)
    if y2 <= y1:
        y2 = min(image_height, y1 + 1)
    if x2 <= x1 or y2 <= y1:
        return None
    return integer_points, (x1, y1, x2, y2)


def _horizontal_line_order(
    lines: Iterable[PaddleTextLine],
) -> tuple[PaddleTextLine, ...]:
    remaining = list(lines)
    if len(remaining) < 2:
        return tuple(remaining)

    heights = [max(1, line.bbox[3] - line.bbox[1]) for line in remaining]
    row_tolerance = max(4.0, float(np.median(heights)) * 0.5)
    rows: list[list[PaddleTextLine]] = []
    row_centers: list[float] = []
    remaining.sort(key=lambda line: ((line.bbox[1] + line.bbox[3]) / 2.0, line.bbox[0]))
    for line in remaining:
        center_y = (line.bbox[1] + line.bbox[3]) / 2.0
        matches = [
            (abs(center_y - row_center), index)
            for index, row_center in enumerate(row_centers)
            if abs(center_y - row_center) <= row_tolerance
        ]
        if not matches:
            rows.append([line])
            row_centers.append(center_y)
            continue
        _, index = min(matches)
        rows[index].append(line)
        row_centers[index] = sum(
            (item.bbox[1] + item.bbox[3]) / 2.0 for item in rows[index]
        ) / len(rows[index])

    return tuple(
        line
        for _center, row in sorted(zip(row_centers, rows), key=lambda item: item[0])
        for line in sorted(row, key=lambda item: (item.bbox[0], item.bbox[1]))
    )


def _perspective_crop(image: np.ndarray, polygon: tuple[Point, ...]) -> np.ndarray:
    points = _order_quad(np.asarray(polygon, dtype=np.float32).reshape(4, 2))
    crop_width = max(
        int(round(float(np.linalg.norm(points[0] - points[1])))),
        int(round(float(np.linalg.norm(points[2] - points[3])))),
        1,
    )
    crop_height = max(
        int(round(float(np.linalg.norm(points[0] - points[3])))),
        int(round(float(np.linalg.norm(points[1] - points[2])))),
        1,
    )
    target = np.float32(
        (
            (0, 0),
            (crop_width, 0),
            (crop_width, crop_height),
            (0, crop_height),
        )
    )
    transform = cv2.getPerspectiveTransform(points, target)
    crop = cv2.warpPerspective(
        image,
        transform,
        (crop_width, crop_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if crop.shape[0] / max(crop.shape[1], 1) >= 1.5:
        crop = np.rot90(crop)
    return np.ascontiguousarray(crop)


class PaddleOcrRuntime:
    """Thread-safe PP-OCRv5 detector/recognizer pair for local CPU use."""

    def __init__(
        self,
        detector_model_dir: str | Path,
        recognizer_model_dir: str | Path,
        *,
        detector_model_name: str = DEFAULT_DETECTOR_MODEL_NAME,
        recognizer_model_name: str = DEFAULT_RECOGNIZER_MODEL_NAME,
        engine: str = "onnxruntime",
        device: str = "cpu",
        detector_options: Mapping[str, object] | None = None,
        recognizer_options: Mapping[str, object] | None = None,
    ) -> None:
        if engine != "onnxruntime":
            raise ValueError("PaddleOcrRuntime only supports engine='onnxruntime'")
        if device != "cpu":
            raise ValueError("PaddleOcrRuntime only supports device='cpu'")

        self.detector_model_dir = _existing_model_dir(
            detector_model_dir, "detector"
        )
        self.recognizer_model_dir = _existing_model_dir(
            recognizer_model_dir, "recognizer"
        )
        self.detector_model_name = str(detector_model_name)
        self.recognizer_model_name = str(recognizer_model_name)
        self.engine = engine
        self.device = device
        self._inference_lock = threading.RLock()

        detector_options = dict(detector_options or {})
        recognizer_options = dict(recognizer_options or {})
        reserved = {"model_name", "model_dir", "engine", "device"}
        conflicting = reserved.intersection(detector_options) | reserved.intersection(
            recognizer_options
        )
        if conflicting:
            names = ", ".join(sorted(conflicting))
            raise ValueError(f"PaddleOCR model options cannot override: {names}")

        try:
            from paddleocr import TextDetection, TextRecognition
        except Exception as exc:
            raise PaddleOcrUnavailableError(
                "PaddleOCR is not installed; install the pinned PaddleOCR/PaddleX "
                "runtime before enabling English PaddleOCR"
            ) from exc

        common = {
            "engine": self.engine,
            "device": self.device,
            "enable_hpi": False,
        }
        detector = None
        try:
            detector = TextDetection(
                model_name=self.detector_model_name,
                model_dir=str(self.detector_model_dir),
                **common,
                **detector_options,
            )
            recognizer = TextRecognition(
                model_name=self.recognizer_model_name,
                model_dir=str(self.recognizer_model_dir),
                **common,
                **recognizer_options,
            )
        except Exception as exc:
            close = getattr(detector, "close", None)
            if callable(close):
                close()
            raise PaddleOcrUnavailableError(
                f"Unable to initialize bundled PaddleOCR models: {exc}"
            ) from exc
        self._detector = detector
        self._recognizer = recognizer

    def detect_lines(
        self,
        image: ImageInput,
        *,
        array_color_order: ArrayColorOrder = "bgr",
    ) -> tuple[PaddleTextLine, ...]:
        """Detect and normalize horizontal text lines in a page or text crop."""

        bgr = _as_bgr_image(image, array_color_order=array_color_order)
        with self._inference_lock:
            return self._detect_lines_bgr(bgr)

    def recognize(
        self,
        image: ImageInput,
        *,
        lines: Iterable[PaddleTextLine] | None = None,
        array_color_order: ArrayColorOrder = "bgr",
        separator: str = " ",
    ) -> PaddleOcrResult:
        """Detect, perspective-crop, and batch-recognize all text lines."""

        bgr = _as_bgr_image(image, array_color_order=array_color_order)
        with self._inference_lock:
            ordered_lines = (
                self._detect_lines_bgr(bgr)
                if lines is None
                else _horizontal_line_order(lines)
            )
            if not ordered_lines:
                return PaddleOcrResult(text="", confidence=None, lines=())

            crops = [_perspective_crop(bgr, line.polygon) for line in ordered_lines]
            raw_results = _prediction_list(
                self._recognizer,
                crops,
                batch_size=len(crops),
                stage="recognition",
            )

            recognized: list[PaddleTextLine] = []
            for index, line in enumerate(ordered_lines):
                text = ""
                confidence = None
                if index < len(raw_results):
                    result = _result_mapping(raw_results[index])
                    text = str(result.get("rec_text") or "").strip()
                    confidence = _clamped_score(result.get("rec_score"))
                recognized.append(
                    replace(
                        line,
                        text=text,
                        recognition_confidence=confidence,
                    )
                )

            parts = [line.text for line in recognized if line.text]
            weighted_score = 0.0
            total_weight = 0
            for line in recognized:
                if not line.text or line.recognition_confidence is None:
                    continue
                weight = max(len(line.text), 1)
                weighted_score += line.recognition_confidence * weight
                total_weight += weight
            return PaddleOcrResult(
                text=separator.join(parts),
                confidence=(weighted_score / total_weight if total_weight else None),
                lines=tuple(recognized),
            )

    def close(self) -> None:
        """Release predictor resources when a host explicitly shuts down."""

        with self._inference_lock:
            for predictor in (self._detector, self._recognizer):
                close = getattr(predictor, "close", None)
                if callable(close):
                    close()

    def _detect_lines_bgr(self, image: np.ndarray) -> tuple[PaddleTextLine, ...]:
        height, width = image.shape[:2]
        raw_results = _prediction_list(
            self._detector,
            image,
            batch_size=1,
            stage="detection",
        )
        if not raw_results:
            return ()
        result = _result_mapping(raw_results[0])
        polygons = result.get("dt_polys")
        if polygons is None:
            return ()
        scores = result.get("dt_scores")
        score_values = list(scores) if scores is not None else []

        lines: list[PaddleTextLine] = []
        for index, raw_polygon in enumerate(polygons):
            normalized = _normalize_polygon(
                raw_polygon,
                image_width=width,
                image_height=height,
            )
            if normalized is None:
                continue
            polygon, bbox = normalized
            score = _clamped_score(
                score_values[index] if index < len(score_values) else None
            )
            lines.append(
                PaddleTextLine(
                    polygon=polygon,
                    bbox=bbox,
                    detection_confidence=score if score is not None else 0.0,
                )
            )
        return _horizontal_line_order(lines)


def _existing_model_dir(path: str | Path, kind: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_dir():
        raise PaddleOcrUnavailableError(
            f"Bundled PaddleOCR {kind} model directory does not exist: {resolved}"
        )
    return resolved


__all__ = [
    "DEFAULT_DETECTOR_MODEL_NAME",
    "DEFAULT_RECOGNIZER_MODEL_NAME",
    "PaddleOcrError",
    "PaddleOcrInferenceError",
    "PaddleOcrResult",
    "PaddleOcrRuntime",
    "PaddleOcrUnavailableError",
    "PaddleTextLine",
]
