import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw
import pytest
from jsonschema import Draft202012Validator

from benchmarks.manifest import (
    ManifestError,
    OcrBaselineMetrics,
    OcrComparison,
    OcrComparisonLimits,
    OcrRunMetrics,
    RegionAnnotation,
    load_manifest,
)
from benchmarks.runner import (
    _case_ocr_metrics,
    _compare_ocr_metrics,
    _slug,
    main,
    match_regions,
    pairwise_grouping_counts,
    run_benchmark,
)


pytestmark = pytest.mark.p0


def test_ocr_metrics_include_line_recall_cer_wer_and_bubble_coverage():
    expected = (
        RegionAnnotation(
            "e-1",
            "dialogue",
            (0, 0, 100, 50),
            text="DON'T STOP!",
            line_boxes=((5, 5, 95, 20), (10, 25, 90, 45)),
        ),
    )
    predicted = (
        RegionAnnotation(
            "p-1",
            "dialogue",
            (0, 0, 100, 50),
            text="DON'T SHOP!",
            line_boxes=((5, 5, 95, 20),),
        ),
    )

    metrics = _case_ocr_metrics(expected, predicted, ((0, 0, 1.0),), 0.5)

    assert metrics["line_detection"]["recall"] == 0.5
    assert metrics["char_distance"] == 1
    assert metrics["cer"] == pytest.approx(1 / len("DON'T STOP!"))
    assert metrics["word_distance"] == 1
    assert metrics["wer"] == 0.5
    assert metrics["bubble_coverage"] == 1.0


def _ocr_comparison_manifest(
    *,
    median_runtime_ms: float = 150.0,
    peak_rss_mb: float = 750.0,
):
    return SimpleNamespace(
        ocr_run=OcrRunMetrics(
            "paddleocr",
            median_runtime_ms,
            peak_rss_mb,
        ),
        ocr_comparison=OcrComparison(
            baseline=OcrBaselineMetrics(
                engine="easyocr",
                line_true_positive=80,
                line_false_positive=5,
                line_false_negative=20,
                char_distance=20,
                char_reference=100,
                word_distance=10,
                word_reference=50,
                expected_bubbles=10,
                covered_bubbles=9,
                median_runtime_ms=100.0,
                peak_rss_mb=500.0,
            ),
            limits=OcrComparisonLimits(),
        ),
    )


def _candidate_ocr_summary(
    *,
    true_positive: int = 90,
    false_negative: int = 10,
    char_distance: int = 18,
    word_distance: int = 10,
) -> dict[str, object]:
    return {
        "line_detection": {
            "true_positive": true_positive,
            "false_positive": 4,
            "false_negative": false_negative,
        },
        "char_distance": char_distance,
        "char_reference": 100,
        "cer": char_distance / 100,
        "word_distance": word_distance,
        "word_reference": 50,
        "wer": word_distance / 50,
        "expected_bubbles": 10,
        "covered_bubbles": 9,
        "bubble_coverage": 0.9,
    }


def test_ocr_ab_gate_accepts_quality_and_resource_limits_at_boundaries():
    comparison = _compare_ocr_metrics(
        _candidate_ocr_summary(),
        _ocr_comparison_manifest(),
    )

    assert comparison is not None
    assert comparison["passed"] is True
    assert comparison["deltas"]["missed_line_reduction"] == pytest.approx(0.5)
    assert comparison["deltas"]["cer_reduction"] == pytest.approx(0.1)
    assert comparison["deltas"]["median_runtime_ratio"] == pytest.approx(1.5)
    assert comparison["deltas"]["peak_rss_increase_mb"] == pytest.approx(250.0)


def test_ocr_ab_gate_reports_quality_resource_and_reference_failures():
    candidate = _candidate_ocr_summary(
        true_positive=80,
        false_negative=19,
        char_distance=21,
        word_distance=11,
    )
    comparison = _compare_ocr_metrics(
        candidate,
        _ocr_comparison_manifest(
            median_runtime_ms=151.0,
            peak_rss_mb=751.0,
        ),
    )

    assert comparison is not None
    assert comparison["passed"] is False
    assert set(comparison["failures"]) >= {
        "line_reference_matches",
        "missed_line_reduction",
        "cer_not_worse",
        "wer_not_worse",
        "cer_or_wer_improved",
        "runtime_within_limit",
        "memory_within_limit",
    }


def _json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _png(path: Path, image: Image.Image) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")


def _annotation(path: Path, regions: list[dict[str, object]]) -> None:
    _json(path, {"schema_version": 1, "regions": regions})


def _case(
    root: Path,
    case_id: str,
    artist: str,
    source: Image.Image,
    expected_regions: list[dict[str, object]],
    predicted_regions: list[dict[str, object]],
    *,
    rendered: Image.Image,
    masks: dict[str, Image.Image] | None = None,
) -> dict[str, object]:
    source_relative = f"sources/{case_id}.png"
    expected_relative = f"expected/{case_id}.json"
    prediction_relative = f"predictions/{case_id}.json"
    rendered_relative = f"rendered/{case_id}.png"
    _png(root / source_relative, source)
    _annotation(root / expected_relative, expected_regions)
    _annotation(root / prediction_relative, predicted_regions)
    _png(root / rendered_relative, rendered)
    result: dict[str, object] = {
        "case_id": case_id,
        "artist_ids": [artist],
        "series_id": f"series-{artist}",
        "chapter_id": "chapter-1",
        "content_id": f"content-{case_id}",
        "split": "regression",
        "source": source_relative,
        "source_sha256": hashlib.sha256((root / source_relative).read_bytes()).hexdigest(),
        "expected": expected_relative,
        "expected_sha256": hashlib.sha256((root / expected_relative).read_bytes()).hexdigest(),
        "prediction": prediction_relative,
        "rendered": rendered_relative,
    }
    contracts = ["detection"]
    if not expected_regions:
        contracts.append("empty_page_unchanged")
    contract_for_mask = {
        "allowed_change_mask": "outside_mask_unchanged",
        "protected_mask": "protected_pixels_unchanged",
        "residual_glyph_mask": "residual_glyph_ratio",
    }
    for field, mask in (masks or {}).items():
        relative = f"masks/{case_id}-{field}.png"
        _png(root / relative, mask)
        result[field] = relative
        result[f"{field}_sha256"] = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        contracts.append(contract_for_mask[field])
    result["contracts"] = contracts
    return result


def _build_corpus(root: Path, *, mutate_empty_page: bool = False) -> Path:
    bubble_source = Image.new("RGB", (48, 40), "white")
    ImageDraw.Draw(bubble_source).rectangle((18, 15, 22, 20), fill="black")
    bubble_rendered = bubble_source.copy()
    ImageDraw.Draw(bubble_rendered).rectangle((18, 15, 22, 20), fill="white")
    allowed = Image.new("L", bubble_source.size, 0)
    ImageDraw.Draw(allowed).rectangle((16, 13, 24, 22), fill=255)
    protected = Image.new("L", bubble_source.size, 0)
    ImageDraw.Draw(protected).rectangle((8, 6, 38, 33), outline=255, width=1)
    glyph = Image.new("L", bubble_source.size, 0)
    ImageDraw.Draw(glyph).rectangle((18, 15, 22, 20), fill=255)
    dialogue_region = {"id": "dialogue-1", "type": "dialogue", "bbox": [8, 6, 39, 34]}
    dialogue = _case(
        root,
        "touching-wide-bubble",
        "artist-a",
        bubble_source,
        [dialogue_region],
        [{"id": "prediction-1", "type": "dialogue", "bbox": [8, 6, 39, 34]}],
        rendered=bubble_rendered,
        masks={
            "allowed_change_mask": allowed,
            "protected_mask": protected,
            "residual_glyph_mask": glyph,
        },
    )

    empty_source = Image.new("RGB", (48, 40), "white")
    empty_rendered = empty_source.copy()
    if mutate_empty_page:
        empty_rendered.putpixel((2, 2), (254, 255, 255))
    empty = _case(
        root,
        "empty-page",
        "artist-b",
        empty_source,
        [],
        [],
        rendered=empty_rendered,
    )
    manifest = {
        "schema_version": 1,
        "dataset_id": "p0-synthetic",
        "thresholds": {
            "micro_precision": 1.0,
            "micro_recall": 1.0,
            "macro_artist_f1": 1.0,
            "max_changed_outside_allowed": 0,
            "max_protected_changed": 0,
            "max_residual_ratio": 0.0,
            "require_empty_page_unchanged": True,
        },
        "cases": [dialogue, empty],
    }
    manifest_path = root / "manifest.json"
    _json(manifest_path, manifest)
    return manifest_path


def test_runner_writes_metrics_html_and_debug_overlays(tmp_path: Path):
    manifest_path = _build_corpus(tmp_path)
    manifest = load_manifest(manifest_path, corpus_root=tmp_path)
    report_dir = tmp_path / "artifacts"

    metrics = run_benchmark(manifest, report_dir)

    assert metrics["passed"] is True
    assert metrics["summary"]["detection"]["micro"]["f1"] == 1.0
    assert metrics["summary"]["safety"]["empty_pages_unchanged"] == 1
    assert metrics["summary"]["safety"]["max_changed_outside_allowed"] == 0
    assert metrics["summary"]["safety"]["max_protected_changed"] == 0
    assert metrics["summary"]["safety"]["max_residual_ratio"] == 0.0
    assert metrics["release_readiness"]["layout_v2_default_eligible"] is False
    assert metrics["release_readiness"]["cross_artist_generalization_eligible"] is False
    assert (report_dir / "metrics.json").is_file()
    assert (report_dir / "report.html").read_text(encoding="utf-8").find("PASS") >= 0
    assert len(list((report_dir / "debug").glob("*.png"))) == 2
    schema = json.loads(
        (Path(__file__).resolve().parents[2] / "spec" / "benchmark-metrics-v1.schema.json")
        .read_text(encoding="utf-8")
    )
    Draft202012Validator(schema).validate(metrics)


def test_runner_fails_when_empty_page_changes(tmp_path: Path):
    manifest_path = _build_corpus(tmp_path, mutate_empty_page=True)
    metrics = run_benchmark(
        load_manifest(manifest_path, corpus_root=tmp_path),
        tmp_path / "artifacts",
    )

    assert metrics["passed"] is False
    assert any("empty pages changed" in failure for failure in metrics["failures"])


def test_release_gate_uses_only_sealed_test_split(tmp_path: Path):
    manifest_path = _build_corpus(tmp_path)
    manifest_value = json.loads(manifest_path.read_text(encoding="utf-8"))
    for case in manifest_value["cases"]:
        case["split"] = "test"
    bad_regression = _case(
        tmp_path,
        "known-regression-failure",
        "artist-regression",
        Image.new("RGB", (24, 24), "white"),
        [],
        [{"id": "false-positive", "type": "dialogue", "bbox": [2, 2, 12, 12]}],
        rendered=Image.new("RGB", (24, 24), "white"),
    )
    bad_regression["split"] = "regression"
    manifest_value["cases"].append(bad_regression)
    _json(manifest_path, manifest_value)

    metrics = run_benchmark(
        load_manifest(manifest_path, corpus_root=tmp_path),
        tmp_path / "artifacts",
    )

    assert metrics["passed"] is True
    assert metrics["holdout_eligible"] is True
    assert metrics["gate_splits"] == ["test"]
    assert metrics["summary"]["gate"]["detection"]["micro"]["f1"] == 1.0
    assert metrics["summary"]["detection"]["micro"]["f1"] < 1.0


def test_cli_uses_manga_bench_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _build_corpus(tmp_path)
    monkeypatch.setenv("MANGA_BENCH_ROOT", str(tmp_path))
    report_dir = tmp_path / "cli-artifacts"

    exit_code = main(["--output-dir", str(report_dir)])

    assert exit_code == 0
    assert (report_dir / "metrics.json").is_file()


def test_debug_overlay_names_do_not_collide_after_sanitizing():
    assert _slug("chapter/a-b") != _slug("chapter-a-b")


def test_region_matching_maximizes_cardinality_before_iou():
    expected = (
        RegionAnnotation("e-wide", "dialogue", (0, 0, 2, 1)),
        RegionAnnotation("e-narrow", "dialogue", (0, 0, 1, 1)),
    )
    predicted = (
        RegionAnnotation("p-mid", "dialogue", (0, 0, 1.5, 1)),
        RegionAnnotation("p-wide", "dialogue", (0, 0, 3, 1)),
    )

    counts, matches = match_regions(expected, predicted, 0.5)

    assert counts.true_positive == 2
    assert len(matches) == 2


def test_pairwise_grouping_counts_split_and_merge_errors():
    expected = (
        RegionAnnotation("e-1", "dialogue", (0, 0, 5, 5), "bubble-a"),
        RegionAnnotation("e-2", "dialogue", (10, 0, 15, 5), "bubble-a"),
        RegionAnnotation("e-3", "dialogue", (20, 0, 25, 5), "bubble-b"),
    )
    predicted = (
        RegionAnnotation("p-1", "dialogue", (0, 0, 5, 5), "prediction-a"),
        RegionAnnotation("p-2", "dialogue", (10, 0, 15, 5), "prediction-b"),
        RegionAnnotation("p-3", "dialogue", (20, 0, 25, 5), "prediction-b"),
    )

    counts = pairwise_grouping_counts(
        expected,
        predicted,
        ((0, 0, 1.0), (1, 1, 1.0), (2, 2, 1.0)),
    )

    assert counts.true_positive == 0
    assert counts.false_positive == 1
    assert counts.false_negative == 1
    assert counts.metrics()["f1"] == 0.0


def test_runner_gates_pairwise_grouping_f1(tmp_path: Path):
    manifest_path = _build_corpus(tmp_path)
    manifest_value = json.loads(manifest_path.read_text(encoding="utf-8"))
    dialogue = manifest_value["cases"][0]
    expected_path = tmp_path / dialogue["expected"]
    prediction_path = tmp_path / dialogue["prediction"]
    expected_regions = [
        {
            "id": "dialogue-1",
            "type": "dialogue",
            "bbox": [3, 3, 13, 13],
            "group_id": "bubble-1",
        },
        {
            "id": "dialogue-2",
            "type": "dialogue",
            "bbox": [28, 3, 38, 13],
            "group_id": "bubble-1",
        },
    ]
    predicted_regions = [
        {"id": "prediction-1", "type": "dialogue", "bbox": [3, 3, 13, 13]},
        {"id": "prediction-2", "type": "dialogue", "bbox": [28, 3, 38, 13]},
    ]
    _annotation(expected_path, expected_regions)
    _annotation(prediction_path, predicted_regions)
    dialogue["expected_sha256"] = hashlib.sha256(expected_path.read_bytes()).hexdigest()
    _json(manifest_path, manifest_value)

    metrics = run_benchmark(
        load_manifest(manifest_path, corpus_root=tmp_path),
        tmp_path / "artifacts",
    )

    assert metrics["summary"]["detection"]["micro"]["f1"] == 1.0
    assert metrics["cases"][0]["grouping"]["false_negative"] == 1
    assert metrics["summary"]["grouping"]["f1"] == 0.0
    assert metrics["passed"] is False
    assert any("grouping F1" in failure for failure in metrics["failures"])


def test_runner_rejects_dataset_without_all_required_contracts(tmp_path: Path):
    empty_source = Image.new("RGB", (20, 20), "white")
    empty = _case(
        tmp_path,
        "only-empty",
        "artist-a",
        empty_source,
        [],
        [],
        rendered=empty_source.copy(),
    )
    manifest_path = tmp_path / "manifest.json"
    _json(
        manifest_path,
        {"schema_version": 1, "dataset_id": "incomplete", "cases": [empty]},
    )

    metrics = run_benchmark(
        load_manifest(manifest_path, corpus_root=tmp_path),
        tmp_path / "artifacts",
    )

    assert metrics["passed"] is False
    assert any("no coverage for required contracts" in item for item in metrics["failures"])


def test_runner_rejects_empty_required_safety_mask(tmp_path: Path):
    manifest_path = _build_corpus(tmp_path)
    manifest_value = json.loads(manifest_path.read_text(encoding="utf-8"))
    dialogue = manifest_value["cases"][0]
    mask_path = tmp_path / dialogue["allowed_change_mask"]
    _png(mask_path, Image.new("L", (48, 40), 0))
    dialogue["allowed_change_mask_sha256"] = hashlib.sha256(mask_path.read_bytes()).hexdigest()
    _json(manifest_path, manifest_value)

    metrics = run_benchmark(
        load_manifest(manifest_path, corpus_root=tmp_path),
        tmp_path / "artifacts",
    )

    assert metrics["passed"] is False
    assert any("could not be evaluated" in item for item in metrics["failures"])


def test_runner_rejects_full_page_allowed_change_mask(tmp_path: Path):
    manifest_path = _build_corpus(tmp_path)
    manifest_value = json.loads(manifest_path.read_text(encoding="utf-8"))
    dialogue = manifest_value["cases"][0]
    mask_path = tmp_path / dialogue["allowed_change_mask"]
    _png(mask_path, Image.new("L", (48, 40), 255))
    dialogue["allowed_change_mask_sha256"] = hashlib.sha256(mask_path.read_bytes()).hexdigest()
    _json(manifest_path, manifest_value)

    metrics = run_benchmark(
        load_manifest(manifest_path, corpus_root=tmp_path),
        tmp_path / "artifacts",
    )

    assert metrics["passed"] is False
    assert metrics["cases"][0]["safety_error"].endswith("full-page allowed-change mask")


def test_runner_refuses_to_overwrite_corpus_input(tmp_path: Path):
    manifest_path = _build_corpus(tmp_path)
    manifest_value = json.loads(manifest_path.read_text(encoding="utf-8"))
    original_prediction = tmp_path / manifest_value["cases"][0]["prediction"]
    aliased_prediction = tmp_path / "artifacts" / "metrics.json"
    aliased_prediction.parent.mkdir(parents=True, exist_ok=True)
    aliased_prediction.write_bytes(original_prediction.read_bytes())
    manifest_value["cases"][0]["prediction"] = "artifacts/metrics.json"
    _json(manifest_path, manifest_value)
    manifest = load_manifest(manifest_path, corpus_root=tmp_path)

    with pytest.raises(ManifestError, match="would overwrite corpus input"):
        run_benchmark(manifest, tmp_path / "artifacts")
