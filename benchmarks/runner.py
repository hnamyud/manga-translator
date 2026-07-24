"""Run an annotated external corpus and emit deterministic acceptance artifacts."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import html
import json
from pathlib import Path
import re
import sys
import unicodedata
from typing import Any, Iterable, Sequence

from PIL import Image, ImageDraw

from .image_contracts import (
    binary_mask,
    changed_pixel_mask,
    compare_image_safety,
)
from .manifest import (
    BenchmarkCase,
    BenchmarkManifest,
    ManifestError,
    REQUIRED_DATASET_CONTRACTS,
    RegionAnnotation,
    benchmark_root_from_env,
    load_annotations,
    load_manifest,
    sha256_file,
)


@dataclass(frozen=True)
class DetectionCounts:
    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0

    def __add__(self, other: "DetectionCounts") -> "DetectionCounts":
        return DetectionCounts(
            self.true_positive + other.true_positive,
            self.false_positive + other.false_positive,
            self.false_negative + other.false_negative,
        )

    def metrics(self) -> dict[str, float | int]:
        prediction_count = self.true_positive + self.false_positive
        expected_count = self.true_positive + self.false_negative
        precision = self.true_positive / prediction_count if prediction_count else 1.0
        recall = self.true_positive / expected_count if expected_count else 1.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "true_positive": self.true_positive,
            "false_positive": self.false_positive,
            "false_negative": self.false_negative,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }


def bbox_iou(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    if intersection == 0:
        return 0.0
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (first_area + second_area - intersection)


def match_regions(
    expected: Sequence[RegionAnnotation],
    predicted: Sequence[RegionAnnotation],
    iou_threshold: float,
) -> tuple[DetectionCounts, tuple[tuple[int, int, float], ...]]:
    adjacency: list[list[tuple[int, float]]] = [[] for _ in expected]
    for expected_index, expected_region in enumerate(expected):
        for predicted_index, predicted_region in enumerate(predicted):
            if expected_region.region_type != predicted_region.region_type:
                continue
            overlap = bbox_iou(expected_region.bbox, predicted_region.bbox)
            if overlap >= iou_threshold:
                adjacency[expected_index].append((predicted_index, overlap))
        adjacency[expected_index].sort(key=lambda item: (-item[1], item[0]))

    # Kuhn augmenting paths guarantee maximum cardinality. Sorting each
    # adjacency list by IoU keeps the selected maximum-cardinality solution
    # deterministic and locally favors tighter boxes.
    prediction_owner: list[int | None] = [None] * len(predicted)

    def augment(expected_index: int, visited_predictions: set[int]) -> bool:
        for predicted_index, _overlap in adjacency[expected_index]:
            if predicted_index in visited_predictions:
                continue
            visited_predictions.add(predicted_index)
            previous_owner = prediction_owner[predicted_index]
            if previous_owner is None or augment(previous_owner, visited_predictions):
                prediction_owner[predicted_index] = expected_index
                return True
        return False

    for expected_index in sorted(range(len(expected)), key=lambda index: len(adjacency[index])):
        augment(expected_index, set())

    matches = sorted(
        (
            expected_index,
            predicted_index,
            bbox_iou(expected[expected_index].bbox, predicted[predicted_index].bbox),
        )
        for predicted_index, expected_index in enumerate(prediction_owner)
        if expected_index is not None
    )

    counts = DetectionCounts(
        true_positive=len(matches),
        false_positive=len(predicted) - len(matches),
        false_negative=len(expected) - len(matches),
    )
    return counts, tuple(matches)


def pairwise_grouping_counts(
    expected: Sequence[RegionAnnotation],
    predicted: Sequence[RegionAnnotation],
    matches: Sequence[tuple[int, int, float]],
) -> DetectionCounts:
    """Score same-group decisions for every pair of geometrically matched regions."""

    matched_groups = [
        (
            expected[expected_index].group_id
            or f"__region__:{expected[expected_index].region_id}",
            predicted[predicted_index].group_id
            or f"__region__:{predicted[predicted_index].region_id}",
        )
        for expected_index, predicted_index, _overlap in matches
    ]
    true_positive = 0
    false_positive = 0
    false_negative = 0
    for first_index in range(len(matched_groups)):
        expected_first, predicted_first = matched_groups[first_index]
        for second_index in range(first_index + 1, len(matched_groups)):
            expected_second, predicted_second = matched_groups[second_index]
            expected_same = expected_first == expected_second
            predicted_same = predicted_first == predicted_second
            if expected_same and predicted_same:
                true_positive += 1
            elif predicted_same:
                false_positive += 1
            elif expected_same:
                false_negative += 1
    return DetectionCounts(true_positive, false_positive, false_negative)


def _normalise_ocr_text(value: str | None) -> str:
    return " ".join(unicodedata.normalize("NFKC", value or "").split())


def _edit_distance(reference: Sequence[str], prediction: Sequence[str]) -> int:
    previous = list(range(len(prediction) + 1))
    for ref_index, ref_item in enumerate(reference, start=1):
        current = [ref_index]
        for pred_index, pred_item in enumerate(prediction, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[pred_index] + 1,
                    previous[pred_index - 1] + (ref_item != pred_item),
                )
            )
        previous = current
    return previous[-1]


def _line_detection_counts(
    expected: Sequence[tuple[float, float, float, float]],
    predicted: Sequence[tuple[float, float, float, float]],
    iou_threshold: float,
) -> DetectionCounts:
    expected_regions = tuple(
        RegionAnnotation(f"expected-line-{index}", "line", bbox)
        for index, bbox in enumerate(expected)
    )
    predicted_regions = tuple(
        RegionAnnotation(f"predicted-line-{index}", "line", bbox)
        for index, bbox in enumerate(predicted)
    )
    return match_regions(expected_regions, predicted_regions, iou_threshold)[0]


def _case_ocr_metrics(
    expected: Sequence[RegionAnnotation],
    predicted: Sequence[RegionAnnotation],
    matches: Sequence[tuple[int, int, float]],
    iou_threshold: float,
) -> dict[str, Any]:
    prediction_by_expected = {
        expected_index: predicted_index
        for expected_index, predicted_index, _overlap in matches
    }
    matched_predictions = set(prediction_by_expected.values())
    line_counts = DetectionCounts()
    char_distance = char_reference = 0
    word_distance = word_reference = 0
    expected_bubbles = covered_bubbles = 0

    for expected_index, expected_region in enumerate(expected):
        if expected_region.text is None:
            raise ManifestError(
                f"OCR contract requires text for expected region {expected_region.region_id!r}"
            )
        reference = _normalise_ocr_text(expected_region.text)
        if reference and not expected_region.line_boxes:
            raise ManifestError(
                f"OCR contract requires line_boxes for expected region {expected_region.region_id!r}"
            )
        predicted_index = prediction_by_expected.get(expected_index)
        predicted_region = predicted[predicted_index] if predicted_index is not None else None
        candidate = _normalise_ocr_text(
            predicted_region.text if predicted_region is not None else ""
        )
        if reference:
            expected_bubbles += 1
            covered_bubbles += int(bool(candidate))
        char_distance += _edit_distance(tuple(reference), tuple(candidate))
        char_reference += len(reference)
        reference_words = tuple(reference.split())
        candidate_words = tuple(candidate.split())
        word_distance += _edit_distance(reference_words, candidate_words)
        word_reference += len(reference_words)
        line_counts = line_counts + _line_detection_counts(
            expected_region.line_boxes,
            predicted_region.line_boxes if predicted_region is not None else (),
            iou_threshold,
        )

    for predicted_index, predicted_region in enumerate(predicted):
        if predicted_index not in matched_predictions:
            line_counts = line_counts + DetectionCounts(
                false_positive=len(predicted_region.line_boxes)
            )

    return {
        "line_detection": line_counts.metrics(),
        "char_distance": char_distance,
        "char_reference": char_reference,
        "cer": char_distance / char_reference if char_reference else 0.0,
        "word_distance": word_distance,
        "word_reference": word_reference,
        "wer": word_distance / word_reference if word_reference else 0.0,
        "expected_bubbles": expected_bubbles,
        "covered_bubbles": covered_bubbles,
        "bubble_coverage": covered_bubbles / expected_bubbles if expected_bubbles else 1.0,
    }


def _aggregate_ocr(case_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rows = [result["ocr"] for result in case_results if result["ocr"] is not None]
    lines = DetectionCounts(
        true_positive=sum(row["line_detection"]["true_positive"] for row in rows),
        false_positive=sum(row["line_detection"]["false_positive"] for row in rows),
        false_negative=sum(row["line_detection"]["false_negative"] for row in rows),
    )
    char_distance = sum(row["char_distance"] for row in rows)
    char_reference = sum(row["char_reference"] for row in rows)
    word_distance = sum(row["word_distance"] for row in rows)
    word_reference = sum(row["word_reference"] for row in rows)
    expected_bubbles = sum(row["expected_bubbles"] for row in rows)
    covered_bubbles = sum(row["covered_bubbles"] for row in rows)
    return {
        "evaluated_cases": len(rows),
        "line_detection": lines.metrics(),
        "char_distance": char_distance,
        "char_reference": char_reference,
        "cer": char_distance / char_reference if char_reference else 0.0,
        "word_distance": word_distance,
        "word_reference": word_reference,
        "wer": word_distance / word_reference if word_reference else 0.0,
        "expected_bubbles": expected_bubbles,
        "covered_bubbles": covered_bubbles,
        "bubble_coverage": covered_bubbles / expected_bubbles if expected_bubbles else 1.0,
    }


def _attach_ocr_run(
    summary: dict[str, Any],
    manifest: BenchmarkManifest,
) -> dict[str, Any]:
    result = dict(summary)
    if manifest.ocr_run is not None:
        result["engine"] = manifest.ocr_run.engine
        result["performance"] = {
            "median_runtime_ms": manifest.ocr_run.median_runtime_ms,
            "peak_rss_mb": manifest.ocr_run.peak_rss_mb,
        }
    return result


def _compare_ocr_metrics(
    candidate: dict[str, Any],
    manifest: BenchmarkManifest,
) -> dict[str, Any] | None:
    comparison = manifest.ocr_comparison
    candidate_run = manifest.ocr_run
    if comparison is None:
        return None
    if candidate_run is None:  # Guarded by manifest parsing; retain API safety.
        raise ManifestError("ocr_comparison requires ocr_run candidate measurements")

    baseline = comparison.baseline
    limits = comparison.limits
    candidate_lines = candidate["line_detection"]
    baseline_line_reference = (
        baseline.line_true_positive + baseline.line_false_negative
    )
    candidate_line_reference = int(candidate_lines["true_positive"]) + int(
        candidate_lines["false_negative"]
    )
    baseline_missed_line_rate = (
        baseline.line_false_negative / baseline_line_reference
    )
    candidate_missed_line_rate = (
        int(candidate_lines["false_negative"]) / candidate_line_reference
        if candidate_line_reference
        else 0.0
    )
    missed_line_reduction = (
        (baseline_missed_line_rate - candidate_missed_line_rate)
        / baseline_missed_line_rate
        if baseline_missed_line_rate
        else None
    )

    baseline_cer = baseline.char_distance / baseline.char_reference
    baseline_wer = baseline.word_distance / baseline.word_reference
    candidate_cer = float(candidate["cer"])
    candidate_wer = float(candidate["wer"])
    cer_ratio = candidate_cer / baseline_cer if baseline_cer else None
    wer_ratio = candidate_wer / baseline_wer if baseline_wer else None
    cer_reduction = (
        (baseline_cer - candidate_cer) / baseline_cer
        if baseline_cer
        else None
    )
    wer_reduction = (
        (baseline_wer - candidate_wer) / baseline_wer
        if baseline_wer
        else None
    )
    eligible_quality_reductions = [
        reduction
        for reduction in (cer_reduction, wer_reduction)
        if reduction is not None
    ]
    quality_improved = (
        any(
            reduction >= limits.min_cer_or_wer_reduction - 1e-12
            for reduction in eligible_quality_reductions
        )
        if eligible_quality_reductions
        else candidate_cer == 0.0 and candidate_wer == 0.0
    )

    baseline_bubble_coverage = (
        baseline.covered_bubbles / baseline.expected_bubbles
    )
    candidate_bubble_coverage = float(candidate["bubble_coverage"])
    bubble_coverage_ratio = (
        candidate_bubble_coverage / baseline_bubble_coverage
        if baseline_bubble_coverage
        else None
    )
    median_runtime_ratio = (
        candidate_run.median_runtime_ms / baseline.median_runtime_ms
    )
    peak_rss_increase_mb = candidate_run.peak_rss_mb - baseline.peak_rss_mb

    reference_checks = {
        "line_reference_matches": candidate_line_reference
        == baseline_line_reference,
        "char_reference_matches": int(candidate["char_reference"])
        == baseline.char_reference,
        "word_reference_matches": int(candidate["word_reference"])
        == baseline.word_reference,
        "expected_bubbles_match": int(candidate["expected_bubbles"])
        == baseline.expected_bubbles,
    }
    checks = {
        "missed_line_reduction": (
            candidate_missed_line_rate == 0.0
            if missed_line_reduction is None
            else missed_line_reduction
            >= limits.min_missed_line_reduction - 1e-12
        ),
        "cer_not_worse": (
            candidate_cer == 0.0
            if cer_ratio is None
            else cer_ratio <= limits.max_cer_ratio + 1e-12
        ),
        "wer_not_worse": (
            candidate_wer == 0.0
            if wer_ratio is None
            else wer_ratio <= limits.max_wer_ratio + 1e-12
        ),
        "cer_or_wer_improved": quality_improved,
        "bubble_coverage_not_worse": (
            candidate_bubble_coverage >= baseline_bubble_coverage - 1e-12
            if bubble_coverage_ratio is None
            else bubble_coverage_ratio
            >= limits.min_bubble_coverage_ratio - 1e-12
        ),
        "runtime_within_limit": median_runtime_ratio
        <= limits.max_median_runtime_ratio + 1e-12,
        "memory_within_limit": peak_rss_increase_mb
        <= limits.max_peak_rss_increase_mb + 1e-12,
    }
    failures = [
        name
        for name, passed in {**reference_checks, **checks}.items()
        if not passed
    ]
    return {
        "baseline_engine": baseline.engine,
        "candidate_engine": candidate_run.engine,
        "limits": limits.to_dict(),
        "baseline": {
            "missed_line_rate": baseline_missed_line_rate,
            "cer": baseline_cer,
            "wer": baseline_wer,
            "bubble_coverage": baseline_bubble_coverage,
            "median_runtime_ms": baseline.median_runtime_ms,
            "peak_rss_mb": baseline.peak_rss_mb,
        },
        "candidate": {
            "missed_line_rate": candidate_missed_line_rate,
            "cer": candidate_cer,
            "wer": candidate_wer,
            "bubble_coverage": candidate_bubble_coverage,
            "median_runtime_ms": candidate_run.median_runtime_ms,
            "peak_rss_mb": candidate_run.peak_rss_mb,
        },
        "deltas": {
            "missed_line_reduction": missed_line_reduction,
            "cer_ratio": cer_ratio,
            "wer_ratio": wer_ratio,
            "cer_reduction": cer_reduction,
            "wer_reduction": wer_reduction,
            "bubble_coverage_ratio": bubble_coverage_ratio,
            "median_runtime_ratio": median_runtime_ratio,
            "peak_rss_increase_mb": peak_rss_increase_mb,
        },
        "reference_checks": reference_checks,
        "checks": checks,
        "failures": failures,
        "passed": not failures,
    }


def _detection_summary(
    total_counts: DetectionCounts,
    artist_counts: dict[str, DetectionCounts],
) -> dict[str, Any]:
    artist_metrics = {
        artist_id: artist_counts[artist_id].metrics()
        for artist_id in sorted(artist_counts)
    }
    macro_artist_f1 = (
        sum(float(values["f1"]) for values in artist_metrics.values()) / len(artist_metrics)
        if artist_metrics
        else 1.0
    )
    return {
        "micro": total_counts.metrics(),
        "macro_artist_f1": macro_artist_f1,
        "worst_artist_f1": min(
            (float(values["f1"]) for values in artist_metrics.values()),
            default=1.0,
        ),
        "artists": artist_metrics,
    }


def _validate_regions_within_image(
    regions: Iterable[RegionAnnotation],
    size: tuple[int, int],
    case_id: str,
    label: str,
) -> None:
    width, height = size
    for region in regions:
        if region.bbox[2] > width or region.bbox[3] > height:
            raise ManifestError(
                f"case {case_id!r}: {label} region {region.region_id!r} bbox "
                f"extends outside image size {size}"
            )
        for line_index, line_bbox in enumerate(region.line_boxes):
            if line_bbox[2] > width or line_bbox[3] > height:
                raise ManifestError(
                    f"case {case_id!r}: {label} region {region.region_id!r} "
                    f"line_boxes[{line_index}] extends outside image size {size}"
                )


def _slug(case_id: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "-", case_id).strip("-.")
    stem = (value or "case")[:80]
    digest = hashlib.sha256(case_id.encode("utf-8")).hexdigest()[:10]
    return f"{stem}-{digest}"


def _composite_mask(
    image: Image.Image,
    mask_path: Path,
    color: tuple[int, int, int],
    alpha: int,
) -> None:
    mask = binary_mask(mask_path, image.size).point(lambda value: alpha if value else 0)
    tint = Image.new("RGBA", image.size, (*color, 0))
    tint.putalpha(mask)
    image.alpha_composite(tint)


def _write_debug_overlay(
    manifest: BenchmarkManifest,
    case: BenchmarkCase,
    expected: Sequence[RegionAnnotation],
    predicted: Sequence[RegionAnnotation],
    destination: Path,
) -> tuple[str, ...]:
    with Image.open(manifest.resolve(case.source)) as source_image:
        overlay = source_image.convert("RGBA")

    overlay_errors: list[str] = []
    if case.allowed_change_mask:
        try:
            _composite_mask(
                overlay,
                manifest.resolve(case.allowed_change_mask),
                (255, 196, 0),
                48,
            )
        except (OSError, ValueError) as exc:
            overlay_errors.append(f"allowed mask: {exc}")
    if case.rendered:
        try:
            changed = changed_pixel_mask(
                manifest.resolve(case.source),
                manifest.resolve(case.rendered),
            )
            tint = Image.new("RGBA", overlay.size, (0, 155, 255, 0))
            tint.putalpha(changed.point(lambda value: 80 if value else 0))
            overlay.alpha_composite(tint)
        except (OSError, ValueError) as exc:
            overlay_errors.append(f"rendered diff: {exc}")
    if case.protected_mask:
        try:
            _composite_mask(
                overlay,
                manifest.resolve(case.protected_mask),
                (255, 40, 40),
                88,
            )
        except (OSError, ValueError) as exc:
            overlay_errors.append(f"protected mask: {exc}")

    draw = ImageDraw.Draw(overlay)
    for region in expected:
        draw.rectangle(region.bbox, outline=(40, 220, 80, 255), width=3)
        draw.text(
            (region.bbox[0] + 2, region.bbox[1] + 2),
            f"GT {region.region_type}",
            fill=(20, 120, 45, 255),
        )
    for region in predicted:
        draw.rectangle(region.bbox, outline=(220, 50, 210, 255), width=2)
        draw.text(
            (region.bbox[0] + 2, max(0, region.bbox[1] - 11)),
            f"P {region.region_type}",
            fill=(155, 20, 145, 255),
        )
    if overlay_errors:
        draw.rectangle((0, 0, overlay.width, 16), fill=(150, 0, 0, 220))
        draw.text((3, 2), "DEBUG INPUT ERROR", fill=(255, 255, 255, 255))
    destination.parent.mkdir(parents=True, exist_ok=True)
    overlay.convert("RGB").save(destination, format="PNG")
    return tuple(overlay_errors)


def _case_safety(
    manifest: BenchmarkManifest,
    case: BenchmarkCase,
    expected: Sequence[RegionAnnotation],
) -> tuple[dict[str, Any] | None, str | None]:
    empty_expected = len(expected) == 0
    contracts = set(case.contracts)
    declares_empty = "empty_page_unchanged" in contracts
    if empty_expected != declares_empty:
        return None, (
            "empty expected annotations must declare exactly one "
            "empty_page_unchanged contract"
        )
    safety_contracts = contracts - {"detection", "ocr"}
    if not safety_contracts:
        return None, None
    if case.rendered is None:
        return None, "safety contracts require rendered output"

    try:
        safety = compare_image_safety(
            manifest.resolve(case.source),
            manifest.resolve(case.rendered),
            allowed_change_mask=(
                manifest.resolve(case.allowed_change_mask) if case.allowed_change_mask else None
            ),
            protected_mask=(manifest.resolve(case.protected_mask) if case.protected_mask else None),
            residual_glyph_mask=(
                manifest.resolve(case.residual_glyph_mask) if case.residual_glyph_mask else None
            ),
        ).to_dict()
    except (OSError, ValueError) as exc:
        return None, str(exc)
    mask_coverage_contracts = {
        "outside_mask_unchanged": ("allowed_change_pixels", "allowed-change"),
        "protected_pixels_unchanged": ("protected_pixels", "protected"),
        "residual_glyph_ratio": ("residual_mask_pixels", "glyph"),
    }
    for contract, (metric, label) in mask_coverage_contracts.items():
        if contract not in contracts:
            continue
        pixels = safety[metric]
        if pixels == 0:
            return None, f"{contract} contract requires a non-empty {label} mask"
        if pixels == safety["total_pixels"]:
            return None, f"{contract} contract rejects a full-page {label} mask"
    safety["contracts"] = sorted(safety_contracts)
    safety["empty_page"] = empty_expected
    safety["empty_page_unchanged"] = safety["pixel_identical"] if declares_empty else None
    return safety, None


def _aggregate_safety(case_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    safety_rows = [result["safety"] for result in case_results if result["safety"] is not None]
    no_text_rows = [row for row in safety_rows if row["empty_page"]]
    contract_counts = Counter(
        contract for result in case_results for contract in result["contracts"]
    )
    outside_values = [
        row["changed_outside_allowed"]
        for row in safety_rows
        if row["changed_outside_allowed"] is not None
    ]
    protected_values = [
        row["protected_changed"]
        for row in safety_rows
        if row["protected_changed"] is not None
    ]
    residual_values = [
        row["residual_ratio"] for row in safety_rows if row["residual_ratio"] is not None
    ]
    return {
        "evaluated_cases": len(safety_rows),
        "errors": sum(1 for result in case_results if result["safety_error"] is not None),
        "contract_counts": {
            contract: contract_counts.get(contract, 0)
            for contract in sorted(REQUIRED_DATASET_CONTRACTS)
        },
        "empty_page_cases": sum(
            1 for result in case_results if result["expected_region_count"] == 0
        ),
        "empty_pages_unchanged": sum(1 for row in no_text_rows if row["empty_page_unchanged"]),
        "max_changed_outside_allowed": max(outside_values, default=None),
        "max_protected_changed": max(protected_values, default=None),
        "max_residual_ratio": max(residual_values, default=None),
    }


def _build_failures(
    manifest: BenchmarkManifest,
    detection: dict[str, Any],
    grouping: dict[str, Any],
    safety: dict[str, Any],
    ocr_comparison: dict[str, Any] | None = None,
) -> list[str]:
    thresholds = manifest.thresholds
    failures: list[str] = []
    missing_contracts = [
        contract
        for contract, count in safety["contract_counts"].items()
        if count == 0
    ]
    if missing_contracts:
        failures.append(
            "dataset has no coverage for required contracts: " + ", ".join(missing_contracts)
        )
    if detection["micro"]["precision"] < thresholds.micro_precision:
        failures.append(
            f"micro precision {detection['micro']['precision']:.4f} < {thresholds.micro_precision:.4f}"
        )
    if detection["micro"]["recall"] < thresholds.micro_recall:
        failures.append(
            f"micro recall {detection['micro']['recall']:.4f} < {thresholds.micro_recall:.4f}"
        )
    if detection["macro_artist_f1"] < thresholds.macro_artist_f1:
        failures.append(
            f"macro artist F1 {detection['macro_artist_f1']:.4f} "
            f"< {thresholds.macro_artist_f1:.4f}"
        )
    if grouping["f1"] < thresholds.grouping_f1:
        failures.append(
            f"grouping F1 {grouping['f1']:.4f} < {thresholds.grouping_f1:.4f}"
        )
    if safety["errors"]:
        failures.append(f"{safety['errors']} safety contract(s) could not be evaluated")
    if (
        thresholds.require_empty_page_unchanged
        and safety["empty_pages_unchanged"] != safety["empty_page_cases"]
    ):
        failures.append("one or more empty pages changed or lacked rendered output")
    outside = safety["max_changed_outside_allowed"]
    if outside is not None and outside > thresholds.max_changed_outside_allowed:
        failures.append(
            f"changed pixels outside allowed mask {outside} "
            f"> {thresholds.max_changed_outside_allowed}"
        )
    protected = safety["max_protected_changed"]
    if protected is not None and protected > thresholds.max_protected_changed:
        failures.append(
            f"changed protected pixels {protected} > {thresholds.max_protected_changed}"
        )
    residual = safety["max_residual_ratio"]
    if residual is not None and residual > thresholds.max_residual_ratio:
        failures.append(
            f"residual glyph ratio {residual:.4f} > {thresholds.max_residual_ratio:.4f}"
        )
    if ocr_comparison is not None and not ocr_comparison["passed"]:
        failures.extend(
            f"OCR comparison failed: {name}"
            for name in ocr_comparison["failures"]
        )
    return failures


def _render_report(metrics: dict[str, Any]) -> str:
    status = "PASS" if metrics["passed"] else "FAIL"
    status_class = "pass" if metrics["passed"] else "fail"
    rows: list[str] = []
    for case in metrics["cases"]:
        detection = case["detection"]
        safety = case["safety"] or {}
        if case["safety_error"]:
            safety_text = f"ERROR: {case['safety_error']}"
        elif safety:
            safety_text = (
                f"changed={safety['changed_pixels']}, "
                f"outside={safety['changed_outside_allowed']}, "
                f"protected={safety['protected_changed']}, "
                f"residual={safety['residual_ratio']}"
            )
        else:
            safety_text = "not evaluated"
        rows.append(
            "<tr>"
            f"<td>{html.escape(case['case_id'])}</td>"
            f"<td>{html.escape(case['split'])}</td>"
            f"<td>{html.escape(case['primary_artist_id'])}</td>"
            f"<td>{detection['precision']:.3f}</td>"
            f"<td>{detection['recall']:.3f}</td>"
            f"<td>{detection['f1']:.3f}</td>"
            f"<td>{case['grouping']['f1']:.3f}</td>"
            f"<td>{html.escape(safety_text)}</td>"
            f"<td><a href=\"{html.escape(case['debug_overlay'], quote=True)}\">overlay</a></td>"
            "</tr>"
        )
    failure_items = "".join(
        f"<li>{html.escape(failure)}</li>" for failure in metrics["failures"]
    ) or "<li>None</li>"
    gate_summary = metrics["summary"]["gate"]
    micro = gate_summary["detection"]["micro"]
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(metrics['dataset_id'])} benchmark report</title>
  <style>
    body {{ font: 14px/1.45 system-ui, sans-serif; margin: 2rem; color: #202124; }}
    h1 {{ margin-bottom: .25rem; }}
    .status {{ display: inline-block; padding: .25rem .65rem; border-radius: .25rem; font-weight: 700; }}
    .pass {{ background: #d7f4df; color: #12652c; }}
    .fail {{ background: #ffe0e0; color: #8b1a1a; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 1rem; }}
    th, td {{ border: 1px solid #d8dadd; padding: .5rem; text-align: left; vertical-align: top; }}
    th {{ background: #f4f5f6; }}
    code {{ background: #f4f5f6; padding: .1rem .3rem; }}
  </style>
</head>
<body>
  <h1>{html.escape(metrics['dataset_id'])}</h1>
  <p class="status {status_class}">{status}</p>
  <p>{metrics['summary']['case_count']} total cases, {metrics['summary']['artist_count']} artists.
     Gate splits: {html.escape(', '.join(metrics['gate_splits']))}
     ({gate_summary['case_count']} cases). Gate micro P/R/F1:
     {micro['precision']:.3f} / {micro['recall']:.3f} / {micro['f1']:.3f}; grouping F1:
     {gate_summary['grouping']['f1']:.3f}.</p>
  <h2>Gate failures</h2>
  <ul>{failure_items}</ul>
  <h2>Cases</h2>
  <table>
    <thead><tr><th>Case</th><th>Split</th><th>Primary artist</th><th>P</th><th>R</th><th>F1</th><th>Grouping F1</th><th>Safety</th><th>Debug</th></tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table>
</body>
</html>
"""


def run_benchmark(manifest: BenchmarkManifest, output_dir: Path | str) -> dict[str, Any]:
    output = Path(output_dir).expanduser().resolve()
    debug_dir = output / "debug"
    planned_outputs = {
        (output / "metrics.json").resolve(),
        (output / "report.html").resolve(),
        *{
            (debug_dir / f"{_slug(case.case_id)}.png").resolve()
            for case in manifest.cases
        },
    }
    input_paths = {manifest.manifest_path.resolve()}
    for case in manifest.cases:
        for relative_path in (
            case.source,
            case.expected,
            case.prediction,
            case.rendered,
            case.allowed_change_mask,
            case.protected_mask,
            case.residual_glyph_mask,
        ):
            if relative_path is not None:
                input_paths.add(manifest.resolve(relative_path))
    collisions = sorted(planned_outputs & input_paths, key=str)
    if collisions:
        raise ManifestError(
            "benchmark output would overwrite corpus input: "
            + ", ".join(path.name for path in collisions)
        )
    output.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)

    case_results: list[dict[str, Any]] = []
    total_counts = DetectionCounts()
    total_grouping_counts = DetectionCounts()
    artist_counts: dict[str, DetectionCounts] = defaultdict(DetectionCounts)
    gate_counts = DetectionCounts()
    gate_grouping_counts = DetectionCounts()
    gate_artist_counts: dict[str, DetectionCounts] = defaultdict(DetectionCounts)
    gate_case_results: list[dict[str, Any]] = []

    for case in manifest.cases:
        expected = load_annotations(manifest.resolve(case.expected))
        predicted = load_annotations(manifest.resolve(case.prediction))
        with Image.open(manifest.resolve(case.source)) as source_image:
            source_size = source_image.size
        _validate_regions_within_image(expected, source_size, case.case_id, "expected")
        _validate_regions_within_image(predicted, source_size, case.case_id, "prediction")
        counts, matches = match_regions(
            expected,
            predicted,
            manifest.thresholds.detection_iou,
        )
        grouping_counts = pairwise_grouping_counts(expected, predicted, matches)
        ocr = (
            _case_ocr_metrics(
                expected,
                predicted,
                matches,
                manifest.thresholds.detection_iou,
            )
            if "ocr" in case.contracts
            else None
        )
        total_counts = total_counts + counts
        total_grouping_counts = total_grouping_counts + grouping_counts
        artist_counts[case.primary_artist_id] = artist_counts[case.primary_artist_id] + counts
        safety, safety_error = _case_safety(manifest, case, expected)
        overlay_relative = Path("debug") / f"{_slug(case.case_id)}.png"
        debug_errors = _write_debug_overlay(
            manifest,
            case,
            expected,
            predicted,
            output / overlay_relative,
        )
        case_result = {
                "case_id": case.case_id,
                "split": case.split,
                "artist_ids": list(case.artist_ids),
                "primary_artist_id": case.primary_artist_id,
                "series_id": case.series_id,
                "chapter_id": case.chapter_id,
                "content_id": case.content_id,
                "detection": counts.metrics(),
                "grouping": grouping_counts.metrics(),
                "ocr": ocr,
                "expected_region_count": len(expected),
                "prediction_region_count": len(predicted),
                "contracts": list(case.contracts),
                "matches": [
                    {
                        "expected_id": expected[expected_index].region_id,
                        "prediction_id": predicted[predicted_index].region_id,
                        "iou": overlap,
                    }
                    for expected_index, predicted_index, overlap in matches
                ],
                "safety": safety,
                "safety_error": safety_error,
                "digests": {
                    "source": sha256_file(manifest.resolve(case.source)),
                    "expected": sha256_file(manifest.resolve(case.expected)),
                    "prediction": sha256_file(manifest.resolve(case.prediction)),
                    "rendered": (
                        sha256_file(manifest.resolve(case.rendered)) if case.rendered else None
                    ),
                    "allowed_change_mask": (
                        sha256_file(manifest.resolve(case.allowed_change_mask))
                        if case.allowed_change_mask
                        else None
                    ),
                    "protected_mask": (
                        sha256_file(manifest.resolve(case.protected_mask))
                        if case.protected_mask
                        else None
                    ),
                    "residual_glyph_mask": (
                        sha256_file(manifest.resolve(case.residual_glyph_mask))
                        if case.residual_glyph_mask
                        else None
                    ),
                },
                "debug_overlay": overlay_relative.as_posix(),
                "debug_errors": list(debug_errors),
            }
        case_results.append(case_result)
        if case.split in manifest.gate_splits:
            gate_counts = gate_counts + counts
            gate_grouping_counts = gate_grouping_counts + grouping_counts
            gate_artist_counts[case.primary_artist_id] = (
                gate_artist_counts[case.primary_artist_id] + counts
            )
            gate_case_results.append(case_result)

    detection = _detection_summary(total_counts, artist_counts)
    safety_summary = _aggregate_safety(case_results)
    grouping = total_grouping_counts.metrics()
    ocr_summary = _attach_ocr_run(_aggregate_ocr(case_results), manifest)
    gate_detection = _detection_summary(gate_counts, gate_artist_counts)
    gate_grouping = gate_grouping_counts.metrics()
    gate_safety = _aggregate_safety(gate_case_results)
    gate_ocr = _attach_ocr_run(_aggregate_ocr(gate_case_results), manifest)
    ocr_comparison = _compare_ocr_metrics(gate_ocr, manifest)
    failures = _build_failures(
        manifest,
        gate_detection,
        gate_grouping,
        gate_safety,
        ocr_comparison,
    )
    quality_passed = not failures
    holdout_eligible = manifest.gate_splits == ("test",)
    layout_default_eligible = (
        quality_passed
        and holdout_eligible
        and len(manifest.cases) >= 20
        and len(manifest.artists) >= 5
    )
    generalization_eligible = (
        quality_passed
        and holdout_eligible
        and len(manifest.cases) >= 50
        and len(manifest.artists) >= 10
    )
    metrics: dict[str, Any] = {
        "schema_version": 1,
        "dataset_id": manifest.dataset_id,
        "manifest_sha256": sha256_file(manifest.manifest_path),
        "passed": quality_passed,
        "failures": failures,
        "thresholds": manifest.thresholds.to_dict(),
        "gate_splits": list(manifest.gate_splits),
        "holdout_eligible": holdout_eligible,
        "release_readiness": {
            "layout_v2_default_eligible": layout_default_eligible,
            "cross_artist_generalization_eligible": generalization_eligible,
            "minimum_layout_corpus": {"pages": 20, "artists": 5},
            "minimum_generalization_corpus": {"pages": 50, "artists": 10},
            "human_ab_required": True,
        },
        "group_validation": {
            "artist_disjoint": True,
            "series_disjoint": True,
            "chapter_disjoint": True,
            "content_disjoint": True,
            "source_hash_disjoint": True,
            "splits": list(manifest.splits),
        },
        "ocr_comparison": ocr_comparison,
        "summary": {
            "case_count": len(manifest.cases),
            "artist_count": len(manifest.artists),
            "detection": detection,
            "grouping": grouping,
            "ocr": ocr_summary,
            "safety": safety_summary,
            "gate": {
                "splits": list(manifest.gate_splits),
                "case_count": len(gate_case_results),
                "artist_count": len(gate_artist_counts),
                "detection": gate_detection,
                "grouping": gate_grouping,
                "ocr": gate_ocr,
                "safety": gate_safety,
            },
        },
        "cases": case_results,
    }
    (output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output / "report.html").write_text(_render_report(metrics), encoding="utf-8")
    return metrics


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        help="external corpus root (defaults to MANGA_BENCH_ROOT)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("manifest.json"),
        help="manifest path relative to the corpus root",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="artifact directory (defaults to <root>/reports/<manifest stem>)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        root = args.root.expanduser().resolve() if args.root else benchmark_root_from_env()
        manifest_path = args.manifest
        if not manifest_path.is_absolute():
            manifest_path = root / manifest_path
        manifest = load_manifest(manifest_path, corpus_root=root)
        output_dir = args.output_dir or root / "reports" / manifest_path.stem
        metrics = run_benchmark(manifest, output_dir)
    except (ManifestError, OSError, ValueError) as exc:
        print(f"benchmark error: {exc}", file=sys.stderr)
        return 2
    print(
        f"{manifest.dataset_id}: {'PASS' if metrics['passed'] else 'FAIL'}; "
        f"artifacts: {Path(output_dir).resolve()}"
    )
    return 0 if metrics["passed"] else 1


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())
