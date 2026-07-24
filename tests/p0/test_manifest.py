import hashlib
import json
from pathlib import Path

from PIL import Image
import pytest

from benchmarks.manifest import ManifestError, load_annotations, load_manifest


pytestmark = pytest.mark.p0


def _write_json(path: Path, value: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _write_source(path: Path, shade: int) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (20, 20), (shade, shade, shade)).save(path, format="PNG")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _annotation(path: Path) -> str:
    _write_json(path, {"schema_version": 1, "regions": []})
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _case(root: Path, name: str, shade: int = 255, **overrides: object) -> dict[str, object]:
    source = f"sources/{name}.png"
    expected = f"expected/{name}.json"
    prediction = f"predictions/{name}.json"
    digest = _write_source(root / source, shade)
    expected_digest = _annotation(root / expected)
    _annotation(root / prediction)
    value: dict[str, object] = {
        "case_id": name,
        "artist_ids": [f"artist-{name}"],
        "series_id": f"series-{name}",
        "chapter_id": "chapter-1",
        "content_id": f"content-{name}",
        "split": "regression",
        "source": source,
        "source_sha256": digest,
        "expected": expected,
        "expected_sha256": expected_digest,
        "prediction": prediction,
        "contracts": ["detection"],
    }
    value.update(overrides)
    return value


def _manifest(root: Path, cases: list[dict[str, object]]) -> Path:
    return _write_json(
        root / "manifest.json",
        {"schema_version": 1, "dataset_id": "synthetic-v1", "cases": cases},
    )


def test_manifest_accepts_disjoint_artist_groups(tmp_path: Path):
    manifest = load_manifest(
        _manifest(
            tmp_path,
            [
                _case(tmp_path, "alpha", split="train"),
                _case(tmp_path, "beta", shade=240, split="test"),
            ],
        ),
        corpus_root=tmp_path,
    )

    assert manifest.dataset_id == "synthetic-v1"
    assert manifest.artists == ("artist-alpha", "artist-beta")
    assert manifest.splits == ("test", "train")
    assert manifest.gate_splits == ("test",)


def test_annotations_round_trip_optional_ocr_text_and_line_boxes(tmp_path: Path):
    path = _write_json(
        tmp_path / "ocr.json",
        {
            "schema_version": 1,
            "regions": [
                {
                    "id": "bubble-1",
                    "type": "dialogue",
                    "bbox": [1, 2, 19, 18],
                    "text": "Don't stop!",
                    "line_boxes": [[2, 3, 18, 9], [3, 10, 17, 17]],
                }
            ],
        },
    )

    region = load_annotations(path)[0]

    assert region.text == "Don't stop!"
    assert region.line_boxes == ((2.0, 3.0, 18.0, 9.0), (3.0, 10.0, 17.0, 17.0))


def test_manifest_parses_optional_ocr_ab_gate_without_affecting_legacy_manifests(
    tmp_path: Path,
):
    path = _manifest(
        tmp_path,
        [_case(tmp_path, "ocr", contracts=["detection", "ocr"])],
    )
    value = json.loads(path.read_text(encoding="utf-8"))
    value["ocr_run"] = {
        "engine": "paddleocr",
        "median_runtime_ms": 145.0,
        "peak_rss_mb": 720.0,
    }
    value["ocr_comparison"] = {
        "baseline": {
            "engine": "easyocr",
            "line_true_positive": 80,
            "line_false_positive": 5,
            "line_false_negative": 20,
            "char_distance": 20,
            "char_reference": 100,
            "word_distance": 10,
            "word_reference": 50,
            "expected_bubbles": 10,
            "covered_bubbles": 9,
            "median_runtime_ms": 100.0,
            "peak_rss_mb": 500.0,
        }
    }
    _write_json(path, value)

    manifest = load_manifest(path, corpus_root=tmp_path)

    assert manifest.ocr_run is not None
    assert manifest.ocr_run.engine == "paddleocr"
    assert manifest.ocr_comparison is not None
    assert manifest.ocr_comparison.baseline.engine == "easyocr"
    assert manifest.ocr_comparison.limits.min_missed_line_reduction == 0.10


def test_manifest_rejects_weakened_ocr_ab_limits(tmp_path: Path):
    path = _manifest(
        tmp_path,
        [_case(tmp_path, "ocr", contracts=["detection", "ocr"])],
    )
    value = json.loads(path.read_text(encoding="utf-8"))
    value["ocr_run"] = {
        "engine": "paddleocr",
        "median_runtime_ms": 145.0,
        "peak_rss_mb": 720.0,
    }
    value["ocr_comparison"] = {
        "baseline": {
            "engine": "easyocr",
            "line_true_positive": 80,
            "line_false_positive": 5,
            "line_false_negative": 20,
            "char_distance": 20,
            "char_reference": 100,
            "word_distance": 10,
            "word_reference": 50,
            "expected_bubbles": 10,
            "covered_bubbles": 9,
            "median_runtime_ms": 100.0,
            "peak_rss_mb": 500.0,
        },
        "limits": {"max_median_runtime_ratio": 1.51},
    }
    _write_json(path, value)

    with pytest.raises(ManifestError, match="cannot be weaker"):
        load_manifest(path, corpus_root=tmp_path)


def test_manifest_requires_safe_gate_for_mixed_corpus_without_test(tmp_path: Path):
    path = _manifest(
        tmp_path,
        [
            _case(tmp_path, "alpha", split="train"),
            _case(tmp_path, "beta", shade=240, split="validation"),
        ],
    )

    with pytest.raises(ManifestError, match="gate_splits is required"):
        load_manifest(path, corpus_root=tmp_path)


def test_manifest_rejects_train_as_gate_split(tmp_path: Path):
    path = _manifest(tmp_path, [_case(tmp_path, "alpha", split="train")])
    value = json.loads(path.read_text(encoding="utf-8"))
    value["gate_splits"] = ["train"]
    _write_json(path, value)

    with pytest.raises(ManifestError, match="sealed test or deterministic regression"):
        load_manifest(path, corpus_root=tmp_path)


def test_manifest_rejects_artist_cross_split_leakage(tmp_path: Path):
    first = _case(tmp_path, "alpha", split="train", artist_ids=["artist-shared"])
    second = _case(
        tmp_path,
        "beta",
        shade=240,
        split="test",
        artist_ids=["artist-shared"],
    )

    with pytest.raises(ManifestError, match="cross-split leakage for artist"):
        load_manifest(_manifest(tmp_path, [first, second]), corpus_root=tmp_path)


def test_manifest_rejects_transitive_coartist_leakage(tmp_path: Path):
    first = _case(
        tmp_path,
        "alpha",
        split="train",
        artist_ids=["artist-a", "artist-bridge"],
    )
    second = _case(
        tmp_path,
        "beta",
        shade=240,
        split="test",
        artist_ids=["artist-bridge", "artist-c"],
    )

    with pytest.raises(ManifestError, match="artist-bridge"):
        load_manifest(_manifest(tmp_path, [first, second]), corpus_root=tmp_path)


def test_manifest_rejects_source_hash_mismatch(tmp_path: Path):
    case = _case(tmp_path, "alpha")
    case["source_sha256"] = "0" * 64

    with pytest.raises(ManifestError, match="SHA-256 mismatch"):
        load_manifest(_manifest(tmp_path, [case]), corpus_root=tmp_path)


def test_manifest_rejects_expected_truth_hash_mismatch(tmp_path: Path):
    case = _case(tmp_path, "alpha")
    case["expected_sha256"] = "0" * 64

    with pytest.raises(ManifestError, match="expected SHA-256 mismatch"):
        load_manifest(_manifest(tmp_path, [case]), corpus_root=tmp_path)


def test_manifest_rejects_path_escape(tmp_path: Path):
    case = _case(tmp_path, "alpha")
    case["source"] = "../outside.png"

    with pytest.raises(ManifestError, match="portable POSIX-relative path"):
        load_manifest(_manifest(tmp_path, [case]), corpus_root=tmp_path)


def test_manifest_requires_rendered_image_for_safety_masks(tmp_path: Path):
    case = _case(
        tmp_path,
        "alpha",
        contracts=["detection", "outside_mask_unchanged"],
        allowed_change_mask="masks/allowed.png",
        allowed_change_mask_sha256="0" * 64,
    )

    with pytest.raises(ManifestError, match="safety contracts require a rendered image"):
        load_manifest(_manifest(tmp_path, [case]), corpus_root=tmp_path)


def test_manifest_rejects_explicit_null_optional_path(tmp_path: Path):
    case = _case(tmp_path, "alpha", rendered=None)

    with pytest.raises(ManifestError, match="rendered must be a non-empty string"):
        load_manifest(_manifest(tmp_path, [case]), corpus_root=tmp_path)


def test_manifest_rejects_nonportable_backslash_path(tmp_path: Path):
    case = _case(tmp_path, "alpha")
    case["prediction"] = "predictions\\alpha.json"

    with pytest.raises(ManifestError, match="portable POSIX-relative path"):
        load_manifest(_manifest(tmp_path, [case]), corpus_root=tmp_path)


def test_manifest_rejects_windows_reserved_path_component(tmp_path: Path):
    case = _case(tmp_path, "alpha")
    case["prediction"] = "predictions/CON.json"

    with pytest.raises(ManifestError, match="Windows-unsafe"):
        load_manifest(_manifest(tmp_path, [case]), corpus_root=tmp_path)


def test_manifest_policy_rejects_zero_iou_threshold(tmp_path: Path):
    path = _manifest(tmp_path, [_case(tmp_path, "alpha")])
    value = json.loads(path.read_text(encoding="utf-8"))
    value["thresholds"] = {"detection_iou": 0}
    _write_json(path, value)

    with pytest.raises(ManifestError, match="policy floor"):
        load_manifest(path, corpus_root=tmp_path)


def test_manifest_policy_rejects_weak_grouping_threshold(tmp_path: Path):
    path = _manifest(tmp_path, [_case(tmp_path, "alpha")])
    value = json.loads(path.read_text(encoding="utf-8"))
    value["thresholds"] = {"grouping_f1": 0.94}
    _write_json(path, value)

    with pytest.raises(ManifestError, match="grouping_f1.*policy floor"):
        load_manifest(path, corpus_root=tmp_path)


def test_manifest_rejects_prediction_that_aliases_expected_truth(tmp_path: Path):
    case = _case(tmp_path, "alpha")
    case["prediction"] = case["expected"]

    with pytest.raises(ManifestError, match="prediction cannot alias expected"):
        load_manifest(_manifest(tmp_path, [case]), corpus_root=tmp_path)


def test_annotation_rejects_nonfinite_bbox(tmp_path: Path):
    path = tmp_path / "nan.json"
    path.write_text(
        '{"schema_version":1,"regions":[{"id":"r","type":"dialogue","bbox":[0,0,NaN,4]}]}',
        encoding="utf-8",
    )

    with pytest.raises(ManifestError, match="non-finite JSON number"):
        load_annotations(path)


def test_annotation_loads_optional_group_id(tmp_path: Path):
    path = _write_json(
        tmp_path / "grouped.json",
        {
            "schema_version": 1,
            "regions": [
                {
                    "id": "span-1",
                    "type": "dialogue",
                    "bbox": [1, 2, 10, 12],
                    "group_id": "bubble-1",
                }
            ],
        },
    )

    regions = load_annotations(path)

    assert regions[0].group_id == "bubble-1"


def test_annotation_rejects_empty_group_id(tmp_path: Path):
    path = _write_json(
        tmp_path / "bad-group.json",
        {
            "schema_version": 1,
            "regions": [
                {
                    "id": "span-1",
                    "type": "dialogue",
                    "bbox": [1, 2, 10, 12],
                    "group_id": " ",
                }
            ],
        },
    )

    with pytest.raises(ManifestError, match="group_id must be a non-empty string"):
        load_annotations(path)
