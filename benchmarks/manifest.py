"""External benchmark manifest loading and leakage validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
from typing import Any, Iterable


SCHEMA_VERSION = 1
ALLOWED_SPLITS = frozenset({"train", "validation", "test", "regression"})
CORE_REQUIRED_CONTRACTS = frozenset(
    {
        "detection",
        "empty_page_unchanged",
        "outside_mask_unchanged",
        "protected_pixels_unchanged",
        "residual_glyph_ratio",
    }
)
ALLOWED_CONTRACTS = CORE_REQUIRED_CONTRACTS | {"ocr"}
REQUIRED_DATASET_CONTRACTS = CORE_REQUIRED_CONTRACTS
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{index}" for index in range(1, 10)}
    | {f"LPT{index}" for index in range(1, 10)}
)


class ManifestError(ValueError):
    """Raised when a corpus manifest is unsafe or internally inconsistent."""


@dataclass(frozen=True)
class Thresholds:
    detection_iou: float = 0.5
    micro_precision: float = 0.95
    micro_recall: float = 0.95
    macro_artist_f1: float = 0.90
    grouping_f1: float = 0.95
    max_changed_outside_allowed: int = 0
    max_protected_changed: int = 0
    max_residual_ratio: float = 0.01
    require_empty_page_unchanged: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OcrRunMetrics:
    engine: str
    median_runtime_ms: float
    peak_rss_mb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OcrComparisonLimits:
    min_missed_line_reduction: float = 0.10
    max_cer_ratio: float = 1.0
    max_wer_ratio: float = 1.0
    min_cer_or_wer_reduction: float = 0.10
    min_bubble_coverage_ratio: float = 1.0
    max_median_runtime_ratio: float = 1.50
    max_peak_rss_increase_mb: float = 250.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OcrBaselineMetrics:
    engine: str
    line_true_positive: int
    line_false_positive: int
    line_false_negative: int
    char_distance: int
    char_reference: int
    word_distance: int
    word_reference: int
    expected_bubbles: int
    covered_bubbles: int
    median_runtime_ms: float
    peak_rss_mb: float


@dataclass(frozen=True)
class OcrComparison:
    baseline: OcrBaselineMetrics
    limits: OcrComparisonLimits


@dataclass(frozen=True)
class BenchmarkCase:
    case_id: str
    artist_ids: tuple[str, ...]
    series_id: str
    chapter_id: str
    content_id: str
    split: str
    source: str
    source_sha256: str
    expected: str
    expected_sha256: str
    prediction: str
    contracts: tuple[str, ...]
    rendered: str | None = None
    allowed_change_mask: str | None = None
    allowed_change_mask_sha256: str | None = None
    protected_mask: str | None = None
    protected_mask_sha256: str | None = None
    residual_glyph_mask: str | None = None
    residual_glyph_mask_sha256: str | None = None

    @property
    def primary_artist_id(self) -> str:
        """The visual artist used for per-artist macro aggregation."""

        return self.artist_ids[0]


@dataclass(frozen=True)
class BenchmarkManifest:
    dataset_id: str
    root: Path
    manifest_path: Path
    cases: tuple[BenchmarkCase, ...]
    thresholds: Thresholds
    gate_splits: tuple[str, ...]
    ocr_run: OcrRunMetrics | None = None
    ocr_comparison: OcrComparison | None = None

    def resolve(self, relative_path: str) -> Path:
        return resolve_corpus_path(self.root, relative_path)

    @property
    def artists(self) -> tuple[str, ...]:
        return tuple(sorted({artist for case in self.cases for artist in case.artist_ids}))

    @property
    def splits(self) -> tuple[str, ...]:
        return tuple(sorted({case.split for case in self.cases}))


@dataclass(frozen=True)
class RegionAnnotation:
    region_id: str
    region_type: str
    bbox: tuple[float, float, float, float]
    group_id: str | None = None
    text: str | None = None
    line_boxes: tuple[tuple[float, float, float, float], ...] = ()


def benchmark_root_from_env() -> Path:
    value = os.environ.get("MANGA_BENCH_ROOT", "").strip()
    if not value:
        raise ManifestError(
            "MANGA_BENCH_ROOT is required; point it at the external benchmark corpus"
        )
    root = Path(value).expanduser().resolve()
    if not root.is_dir():
        raise ManifestError(f"MANGA_BENCH_ROOT is not a directory: {root}")
    return root


def resolve_corpus_path(root: Path, relative_path: str, *, must_exist: bool = True) -> Path:
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ManifestError("corpus paths must be non-empty strings")
    candidate_text = relative_path.strip()
    _portable_relative_path(candidate_text, "corpus path")
    candidate = Path(*PurePosixPath(candidate_text).parts)

    root = root.resolve()
    resolved = (root / candidate).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ManifestError(f"corpus path escapes MANGA_BENCH_ROOT: {candidate_text!r}") from exc
    if must_exist and not resolved.is_file():
        raise ManifestError(f"corpus file does not exist: {candidate_text!r}")
    return resolved


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_nonfinite_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number {value}")


def _non_empty_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"{field} must be a non-empty string")
    return value.strip()


def _portable_relative_path(value: Any, field: str) -> str:
    result = _non_empty_string(value, field)
    if any(character in result for character in '<>:"\\|?*'):
        raise ManifestError(f"{field} must use a portable POSIX-relative path")
    path = PurePosixPath(result)
    raw_parts = result.split("/")
    if path.is_absolute() or any(part in {"", ".", ".."} for part in raw_parts):
        raise ManifestError(f"{field} must be a portable POSIX-relative path")
    for part in raw_parts:
        if part.endswith((" ", ".")) or part.split(".", 1)[0].upper() in _WINDOWS_RESERVED_NAMES:
            raise ManifestError(f"{field} contains a Windows-unsafe path component")
    return result


def _sha256(value: Any, field: str) -> str:
    result = _non_empty_string(value, field).lower()
    if not _SHA256_RE.fullmatch(result):
        raise ManifestError(f"{field} must be 64 hex digits")
    return result


def _bounded_ratio(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ManifestError(f"threshold {field} must be a number between 0 and 1")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ManifestError(f"threshold {field} must be between 0 and 1")
    return result


def _non_negative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ManifestError(f"threshold {field} must be a non-negative integer")
    return value


def _finite_number(value: Any, field: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        qualifier = "positive" if positive else "non-negative"
        raise ManifestError(f"{field} must be a finite {qualifier} number")
    result = float(value)
    valid = result > 0.0 if positive else result >= 0.0
    if not math.isfinite(result) or not valid:
        qualifier = "positive" if positive else "non-negative"
        raise ManifestError(f"{field} must be a finite {qualifier} number")
    return result


def _parse_ocr_run(raw: Any) -> OcrRunMetrics | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ManifestError("ocr_run must be an object")
    required = {"engine", "median_runtime_ms", "peak_rss_mb"}
    missing = sorted(required - set(raw))
    unknown = sorted(set(raw) - required)
    if missing or unknown:
        detail = []
        if missing:
            detail.append("missing " + ", ".join(missing))
        if unknown:
            detail.append("unknown " + ", ".join(unknown))
        raise ManifestError("ocr_run fields are invalid: " + "; ".join(detail))
    return OcrRunMetrics(
        engine=_non_empty_string(raw["engine"], "ocr_run.engine"),
        median_runtime_ms=_finite_number(
            raw["median_runtime_ms"],
            "ocr_run.median_runtime_ms",
            positive=True,
        ),
        peak_rss_mb=_finite_number(
            raw["peak_rss_mb"],
            "ocr_run.peak_rss_mb",
            positive=True,
        ),
    )


def _parse_ocr_comparison_limits(raw: Any) -> OcrComparisonLimits:
    if raw is None:
        return OcrComparisonLimits()
    if not isinstance(raw, dict):
        raise ManifestError("ocr_comparison.limits must be an object")
    known = set(OcrComparisonLimits.__dataclass_fields__)
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ManifestError(
            "unknown ocr_comparison limit fields: " + ", ".join(unknown)
        )
    defaults = OcrComparisonLimits()
    values = defaults.to_dict()
    ratio_fields = (
        "min_missed_line_reduction",
        "max_cer_ratio",
        "max_wer_ratio",
        "min_cer_or_wer_reduction",
        "min_bubble_coverage_ratio",
    )
    for field in ratio_fields:
        if field in raw:
            values[field] = _bounded_ratio(raw[field], field)
    if "max_median_runtime_ratio" in raw:
        values["max_median_runtime_ratio"] = _finite_number(
            raw["max_median_runtime_ratio"],
            "max_median_runtime_ratio",
            positive=True,
        )
    if "max_peak_rss_increase_mb" in raw:
        values["max_peak_rss_increase_mb"] = _finite_number(
            raw["max_peak_rss_increase_mb"],
            "max_peak_rss_increase_mb",
        )
    limits = OcrComparisonLimits(**values)
    minimum_fields = (
        "min_missed_line_reduction",
        "min_cer_or_wer_reduction",
        "min_bubble_coverage_ratio",
    )
    maximum_fields = (
        "max_cer_ratio",
        "max_wer_ratio",
        "max_median_runtime_ratio",
        "max_peak_rss_increase_mb",
    )
    for field in minimum_fields:
        if getattr(limits, field) < getattr(defaults, field):
            raise ManifestError(
                f"OCR comparison limit {field} cannot be weaker than "
                f"{getattr(defaults, field)}"
            )
    for field in maximum_fields:
        if getattr(limits, field) > getattr(defaults, field):
            raise ManifestError(
                f"OCR comparison limit {field} cannot be weaker than "
                f"{getattr(defaults, field)}"
            )
    return limits


def _parse_ocr_comparison(raw: Any) -> OcrComparison | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ManifestError("ocr_comparison must be an object")
    required = {"baseline"}
    allowed = required | {"limits"}
    missing = sorted(required - set(raw))
    unknown = sorted(set(raw) - allowed)
    if missing or unknown:
        detail = []
        if missing:
            detail.append("missing " + ", ".join(missing))
        if unknown:
            detail.append("unknown " + ", ".join(unknown))
        raise ManifestError(
            "ocr_comparison fields are invalid: " + "; ".join(detail)
        )
    baseline_raw = raw["baseline"]
    if not isinstance(baseline_raw, dict):
        raise ManifestError("ocr_comparison.baseline must be an object")
    required_baseline = {
        "engine",
        "line_true_positive",
        "line_false_positive",
        "line_false_negative",
        "char_distance",
        "char_reference",
        "word_distance",
        "word_reference",
        "expected_bubbles",
        "covered_bubbles",
        "median_runtime_ms",
        "peak_rss_mb",
    }
    missing_baseline = sorted(required_baseline - set(baseline_raw))
    unknown_baseline = sorted(set(baseline_raw) - required_baseline)
    if missing_baseline or unknown_baseline:
        detail = []
        if missing_baseline:
            detail.append("missing " + ", ".join(missing_baseline))
        if unknown_baseline:
            detail.append("unknown " + ", ".join(unknown_baseline))
        raise ManifestError(
            "ocr_comparison.baseline fields are invalid: " + "; ".join(detail)
        )

    counts = {
        field: _non_negative_int(
            baseline_raw[field],
            f"ocr_comparison.baseline.{field}",
        )
        for field in required_baseline
        if field
        not in {"engine", "median_runtime_ms", "peak_rss_mb"}
    }
    if counts["line_true_positive"] + counts["line_false_negative"] <= 0:
        raise ManifestError("OCR baseline must contain at least one reference line")
    if counts["char_reference"] <= 0 or counts["word_reference"] <= 0:
        raise ManifestError("OCR baseline must contain character and word references")
    if counts["expected_bubbles"] <= 0:
        raise ManifestError("OCR baseline must contain at least one expected bubble")
    if counts["covered_bubbles"] > counts["expected_bubbles"]:
        raise ManifestError("OCR baseline covered_bubbles exceeds expected_bubbles")
    baseline = OcrBaselineMetrics(
        engine=_non_empty_string(
            baseline_raw["engine"],
            "ocr_comparison.baseline.engine",
        ),
        **counts,
        median_runtime_ms=_finite_number(
            baseline_raw["median_runtime_ms"],
            "ocr_comparison.baseline.median_runtime_ms",
            positive=True,
        ),
        peak_rss_mb=_finite_number(
            baseline_raw["peak_rss_mb"],
            "ocr_comparison.baseline.peak_rss_mb",
            positive=True,
        ),
    )
    return OcrComparison(
        baseline=baseline,
        limits=_parse_ocr_comparison_limits(raw.get("limits")),
    )


def _parse_thresholds(raw: Any) -> Thresholds:
    if raw is None:
        return Thresholds()
    if not isinstance(raw, dict):
        raise ManifestError("thresholds must be an object")
    known = set(Thresholds.__dataclass_fields__)
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ManifestError(f"unknown threshold fields: {', '.join(unknown)}")

    defaults = Thresholds()
    values = defaults.to_dict()
    for field in (
        "detection_iou",
        "micro_precision",
        "micro_recall",
        "macro_artist_f1",
        "grouping_f1",
        "max_residual_ratio",
    ):
        if field in raw:
            values[field] = _bounded_ratio(raw[field], field)
    for field in ("max_changed_outside_allowed", "max_protected_changed"):
        if field in raw:
            values[field] = _non_negative_int(raw[field], field)
    if "require_empty_page_unchanged" in raw:
        value = raw["require_empty_page_unchanged"]
        if not isinstance(value, bool):
            raise ManifestError("threshold require_empty_page_unchanged must be boolean")
        values["require_empty_page_unchanged"] = value
    thresholds = Thresholds(**values)
    policy = Thresholds()
    minimum_fields = (
        "detection_iou",
        "micro_precision",
        "micro_recall",
        "macro_artist_f1",
        "grouping_f1",
    )
    for field in minimum_fields:
        if getattr(thresholds, field) < getattr(policy, field):
            raise ManifestError(
                f"threshold {field} cannot be weaker than policy floor {getattr(policy, field)}"
            )
    maximum_fields = (
        "max_changed_outside_allowed",
        "max_protected_changed",
        "max_residual_ratio",
    )
    for field in maximum_fields:
        if getattr(thresholds, field) > getattr(policy, field):
            raise ManifestError(
                f"threshold {field} cannot be weaker than policy ceiling {getattr(policy, field)}"
            )
    if not thresholds.require_empty_page_unchanged:
        raise ManifestError("empty-page identity is a mandatory benchmark policy")
    return thresholds


def _parse_artist_ids(value: Any, case_id: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ManifestError(f"case {case_id!r}: artist_ids must be a non-empty array")
    artists = tuple(_non_empty_string(item, f"case {case_id!r} artist_ids") for item in value)
    if len(set(artists)) != len(artists):
        raise ManifestError(f"case {case_id!r}: artist_ids contains duplicates")
    return artists


def _parse_contracts(value: Any, case_id: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ManifestError(f"case {case_id!r}: contracts must be a non-empty array")
    contracts = tuple(_non_empty_string(item, f"case {case_id!r} contracts") for item in value)
    if len(set(contracts)) != len(contracts):
        raise ManifestError(f"case {case_id!r}: contracts contains duplicates")
    unknown = sorted(set(contracts) - ALLOWED_CONTRACTS)
    if unknown:
        raise ManifestError(f"case {case_id!r}: unknown contracts: {', '.join(unknown)}")
    if "detection" not in contracts:
        raise ManifestError(f"case {case_id!r}: detection contract is required")
    return contracts


def _parse_case(raw: Any, index: int) -> BenchmarkCase:
    if not isinstance(raw, dict):
        raise ManifestError(f"cases[{index}] must be an object")
    required = {
        "case_id",
        "artist_ids",
        "series_id",
        "chapter_id",
        "content_id",
        "split",
        "source",
        "source_sha256",
        "expected",
        "expected_sha256",
        "prediction",
        "contracts",
    }
    optional = {
        "rendered",
        "allowed_change_mask",
        "allowed_change_mask_sha256",
        "protected_mask",
        "protected_mask_sha256",
        "residual_glyph_mask",
        "residual_glyph_mask_sha256",
    }
    missing = sorted(required - set(raw))
    if missing:
        raise ManifestError(f"cases[{index}] missing fields: {', '.join(missing)}")
    unknown = sorted(set(raw) - required - optional)
    if unknown:
        raise ManifestError(f"cases[{index}] has unknown fields: {', '.join(unknown)}")

    case_id = _non_empty_string(raw["case_id"], f"cases[{index}].case_id")
    if not _CASE_ID_RE.fullmatch(case_id) or ".." in Path(case_id).parts:
        raise ManifestError(f"invalid case_id: {case_id!r}")
    split = _non_empty_string(raw["split"], f"case {case_id!r}.split")
    if split not in ALLOWED_SPLITS:
        allowed = ", ".join(sorted(ALLOWED_SPLITS))
        raise ManifestError(f"case {case_id!r}: split must be one of {allowed}")
    source_sha256 = _sha256(raw["source_sha256"], f"case {case_id!r}.source_sha256")
    expected_sha256 = _sha256(raw["expected_sha256"], f"case {case_id!r}.expected_sha256")
    contracts = _parse_contracts(raw["contracts"], case_id)

    optional_paths: dict[str, str | None] = {}
    path_fields = {
        "rendered",
        "allowed_change_mask",
        "protected_mask",
        "residual_glyph_mask",
    }
    for field in path_fields:
        optional_paths[field] = (
            _portable_relative_path(raw[field], f"case {case_id!r}.{field}")
            if field in raw
            else None
        )
    optional_hashes: dict[str, str | None] = {}
    mask_contracts = {
        "allowed_change_mask": "outside_mask_unchanged",
        "protected_mask": "protected_pixels_unchanged",
        "residual_glyph_mask": "residual_glyph_ratio",
    }
    for path_field, contract in mask_contracts.items():
        hash_field = f"{path_field}_sha256"
        has_path = optional_paths[path_field] is not None
        has_hash = hash_field in raw
        if has_path != has_hash:
            raise ManifestError(
                f"case {case_id!r}: {path_field} and {hash_field} must be provided together"
            )
        optional_hashes[hash_field] = (
            _sha256(raw[hash_field], f"case {case_id!r}.{hash_field}") if has_hash else None
        )
        if (contract in contracts) != has_path:
            raise ManifestError(
                f"case {case_id!r}: contract {contract!r} requires exactly one {path_field}"
            )
    safety_contracts = set(contracts) - {"detection", "ocr"}
    if safety_contracts and optional_paths["rendered"] is None:
        raise ManifestError(f"case {case_id!r}: safety contracts require a rendered image")
    if not safety_contracts and optional_paths["rendered"] is not None:
        raise ManifestError(f"case {case_id!r}: rendered image requires an explicit safety contract")

    return BenchmarkCase(
        case_id=case_id,
        artist_ids=_parse_artist_ids(raw["artist_ids"], case_id),
        series_id=_non_empty_string(raw["series_id"], f"case {case_id!r}.series_id"),
        chapter_id=_non_empty_string(raw["chapter_id"], f"case {case_id!r}.chapter_id"),
        content_id=_non_empty_string(raw["content_id"], f"case {case_id!r}.content_id"),
        split=split,
        source=_portable_relative_path(raw["source"], f"case {case_id!r}.source"),
        source_sha256=source_sha256,
        expected=_portable_relative_path(raw["expected"], f"case {case_id!r}.expected"),
        expected_sha256=expected_sha256,
        prediction=_portable_relative_path(raw["prediction"], f"case {case_id!r}.prediction"),
        contracts=contracts,
        **optional_paths,
        **optional_hashes,
    )


def _record_group(
    seen: dict[str, tuple[str, str]],
    group_key: str,
    split: str,
    case_id: str,
    group_label: str,
) -> None:
    previous = seen.get(group_key)
    if previous is not None and previous[0] != split:
        raise ManifestError(
            f"cross-split leakage for {group_label} {group_key!r}: "
            f"case {previous[1]!r} is {previous[0]!r}, case {case_id!r} is {split!r}"
        )
    seen[group_key] = (split, case_id)


def _validate_groups(cases: Iterable[BenchmarkCase]) -> None:
    artists: dict[str, tuple[str, str]] = {}
    series: dict[str, tuple[str, str]] = {}
    chapters: dict[str, tuple[str, str]] = {}
    content: dict[str, tuple[str, str]] = {}
    source_hashes: dict[str, tuple[str, str]] = {}
    case_ids: set[str] = set()

    for case in cases:
        if case.case_id in case_ids:
            raise ManifestError(f"duplicate case_id: {case.case_id!r}")
        case_ids.add(case.case_id)
        for artist_id in case.artist_ids:
            _record_group(artists, artist_id, case.split, case.case_id, "artist")
        _record_group(series, case.series_id, case.split, case.case_id, "series")
        _record_group(
            chapters,
            f"{case.series_id}\x1f{case.chapter_id}",
            case.split,
            case.case_id,
            "chapter",
        )
        _record_group(content, case.content_id, case.split, case.case_id, "content")
        _record_group(
            source_hashes,
            case.source_sha256,
            case.split,
            case.case_id,
            "source hash",
        )


def load_manifest(
    manifest_path: Path | str,
    *,
    corpus_root: Path | str | None = None,
    verify_hashes: bool = True,
) -> BenchmarkManifest:
    path = Path(manifest_path).expanduser().resolve()
    root = Path(corpus_root).expanduser().resolve() if corpus_root is not None else path.parent
    if not root.is_dir():
        raise ManifestError(f"corpus root is not a directory: {root}")
    if not path.is_file():
        raise ManifestError(f"manifest does not exist: {path}")

    try:
        raw = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_nonfinite_constant,
        )
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ManifestError(f"cannot read manifest {path.name}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ManifestError("manifest root must be an object")
    allowed_root = {
        "schema_version",
        "dataset_id",
        "thresholds",
        "gate_splits",
        "ocr_run",
        "ocr_comparison",
        "cases",
    }
    unknown = sorted(set(raw) - allowed_root)
    if unknown:
        raise ManifestError(f"manifest has unknown fields: {', '.join(unknown)}")
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise ManifestError(f"schema_version must equal {SCHEMA_VERSION}")
    dataset_id = _non_empty_string(raw.get("dataset_id"), "dataset_id")
    raw_cases = raw.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ManifestError("cases must be a non-empty array")
    cases = tuple(_parse_case(case, index) for index, case in enumerate(raw_cases))
    _validate_groups(cases)
    available_splits = {case.split for case in cases}
    raw_gate_splits = raw.get("gate_splits")
    if raw_gate_splits is None:
        if "test" in available_splits:
            gate_splits = ("test",)
        elif available_splits == {"regression"}:
            gate_splits = ("regression",)
        else:
            raise ManifestError(
                "gate_splits is required when the corpus has no test split and is not regression-only"
            )
    else:
        if not isinstance(raw_gate_splits, list) or not raw_gate_splits:
            raise ManifestError("gate_splits must be a non-empty array")
        gate_splits = tuple(
            _non_empty_string(value, "gate_splits") for value in raw_gate_splits
        )
        if len(set(gate_splits)) != len(gate_splits):
            raise ManifestError("gate_splits contains duplicates")
        disallowed = sorted(set(gate_splits) - {"test", "regression"})
        if disallowed:
            raise ManifestError(
                "gate_splits may contain only sealed test or deterministic regression splits"
            )
        missing_gate_splits = sorted(set(gate_splits) - available_splits)
        if missing_gate_splits:
            raise ManifestError(
                "gate_splits are absent from cases: " + ", ".join(missing_gate_splits)
            )

    ocr_run = _parse_ocr_run(raw.get("ocr_run"))
    ocr_comparison = _parse_ocr_comparison(raw.get("ocr_comparison"))
    if ocr_comparison is not None:
        if ocr_run is None:
            raise ManifestError("ocr_comparison requires ocr_run candidate measurements")
        if ocr_run.engine.casefold() == ocr_comparison.baseline.engine.casefold():
            raise ManifestError(
                "ocr_run.engine must differ from ocr_comparison.baseline.engine"
            )
        if not any(
            case.split in gate_splits and "ocr" in case.contracts
            for case in cases
        ):
            raise ManifestError(
                "ocr_comparison requires at least one gated case with the OCR contract"
            )

    for case in cases:
        required_paths = [case.source, case.expected, case.prediction]
        optional_paths = [
            case.rendered,
            case.allowed_change_mask,
            case.protected_mask,
            case.residual_glyph_mask,
        ]
        for relative_path in required_paths:
            resolve_corpus_path(root, relative_path)
        for relative_path in optional_paths:
            if relative_path is not None:
                resolve_corpus_path(root, relative_path)
        resolved_expected = resolve_corpus_path(root, case.expected)
        resolved_prediction = resolve_corpus_path(root, case.prediction)
        if resolved_expected == resolved_prediction:
            raise ManifestError(f"case {case.case_id!r}: prediction cannot alias expected truth")
        if case.rendered and resolve_corpus_path(root, case.rendered) == resolve_corpus_path(
            root, case.source
        ):
            raise ManifestError(f"case {case.case_id!r}: rendered output cannot alias source")
        if verify_hashes:
            trusted_assets = [
                ("source", case.source, case.source_sha256),
                ("expected", case.expected, case.expected_sha256),
                (
                    "allowed_change_mask",
                    case.allowed_change_mask,
                    case.allowed_change_mask_sha256,
                ),
                ("protected_mask", case.protected_mask, case.protected_mask_sha256),
                (
                    "residual_glyph_mask",
                    case.residual_glyph_mask,
                    case.residual_glyph_mask_sha256,
                ),
            ]
            for label, relative_path, expected_digest in trusted_assets:
                if relative_path is None or expected_digest is None:
                    continue
                actual_sha256 = sha256_file(resolve_corpus_path(root, relative_path))
                if actual_sha256 != expected_digest:
                    raise ManifestError(
                        f"case {case.case_id!r}: {label} SHA-256 mismatch "
                        f"(expected {expected_digest}, got {actual_sha256})"
                    )

    return BenchmarkManifest(
        dataset_id=dataset_id,
        root=root,
        manifest_path=path,
        cases=cases,
        thresholds=_parse_thresholds(raw.get("thresholds")),
        gate_splits=gate_splits,
        ocr_run=ocr_run,
        ocr_comparison=ocr_comparison,
    )


def load_annotations(path: Path) -> tuple[RegionAnnotation, ...]:
    try:
        raw = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_nonfinite_constant,
        )
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ManifestError(f"cannot read annotation {path.name}: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("schema_version") != SCHEMA_VERSION:
        raise ManifestError(f"annotation {path.name}: schema_version must equal {SCHEMA_VERSION}")
    if set(raw) - {"schema_version", "regions"}:
        raise ManifestError(f"annotation {path.name}: unknown root fields")
    regions_raw = raw.get("regions")
    if not isinstance(regions_raw, list):
        raise ManifestError(f"annotation {path.name}: regions must be an array")

    regions: list[RegionAnnotation] = []
    ids: set[str] = set()
    for index, region_raw in enumerate(regions_raw):
        required = {"id", "type", "bbox"}
        optional = {"group_id", "text", "line_boxes"}
        if (
            not isinstance(region_raw, dict)
            or required - set(region_raw)
            or set(region_raw) - required - optional
        ):
            raise ManifestError(
                f"annotation {path.name}: regions[{index}] must contain id, type, bbox "
                "and may contain group_id, text, line_boxes"
            )
        region_id = _non_empty_string(region_raw["id"], f"annotation regions[{index}].id")
        if region_id in ids:
            raise ManifestError(f"annotation {path.name}: duplicate region id {region_id!r}")
        ids.add(region_id)
        region_type = _non_empty_string(
            region_raw["type"], f"annotation regions[{index}].type"
        )
        bbox_raw = region_raw["bbox"]
        if not isinstance(bbox_raw, list) or len(bbox_raw) != 4:
            raise ManifestError(f"annotation {path.name}: region {region_id!r} bbox must have 4 values")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in bbox_raw):
            raise ManifestError(f"annotation {path.name}: region {region_id!r} bbox must be numeric")
        x1, y1, x2, y2 = (float(value) for value in bbox_raw)
        if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
            raise ManifestError(f"annotation {path.name}: region {region_id!r} bbox is non-finite")
        if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
            raise ManifestError(f"annotation {path.name}: region {region_id!r} bbox is invalid")
        group_id = (
            _non_empty_string(
                region_raw["group_id"],
                f"annotation regions[{index}].group_id",
            )
            if "group_id" in region_raw
            else None
        )
        text = None
        if "text" in region_raw:
            if not isinstance(region_raw["text"], str):
                raise ManifestError(
                    f"annotation {path.name}: region {region_id!r} text must be a string"
                )
            text = region_raw["text"]
        line_boxes: list[tuple[float, float, float, float]] = []
        if "line_boxes" in region_raw:
            line_boxes_raw = region_raw["line_boxes"]
            if not isinstance(line_boxes_raw, list):
                raise ManifestError(
                    f"annotation {path.name}: region {region_id!r} line_boxes must be an array"
                )
            for line_index, line_bbox_raw in enumerate(line_boxes_raw):
                if not isinstance(line_bbox_raw, list) or len(line_bbox_raw) != 4:
                    raise ManifestError(
                        f"annotation {path.name}: region {region_id!r} "
                        f"line_boxes[{line_index}] must have 4 values"
                    )
                if any(
                    isinstance(value, bool) or not isinstance(value, (int, float))
                    for value in line_bbox_raw
                ):
                    raise ManifestError(
                        f"annotation {path.name}: region {region_id!r} "
                        f"line_boxes[{line_index}] must be numeric"
                    )
                lx1, ly1, lx2, ly2 = (float(value) for value in line_bbox_raw)
                if (
                    not all(math.isfinite(value) for value in (lx1, ly1, lx2, ly2))
                    or lx1 < 0
                    or ly1 < 0
                    or lx2 <= lx1
                    or ly2 <= ly1
                ):
                    raise ManifestError(
                        f"annotation {path.name}: region {region_id!r} "
                        f"line_boxes[{line_index}] is invalid"
                    )
                line_boxes.append((lx1, ly1, lx2, ly2))
        regions.append(
            RegionAnnotation(
                region_id,
                region_type,
                (x1, y1, x2, y2),
                group_id,
                text,
                tuple(line_boxes),
            )
        )
    return tuple(regions)
