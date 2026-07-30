# MangaTranslator P0 benchmark foundation

This workflow validates the benchmark harness, manifests, OCR output, and pixel-safety
contracts. It deliberately does not load the production detector or OCR models,
inpainting, or renderer; product-stage gates should consume the same contracts
in separate model/external tiers.

The benchmark corpus stays outside Git. Set `MANGA_BENCH_ROOT` to a directory
containing `manifest.json`, source pages, expected annotations, and pipeline
predictions, then run:

```powershell
$env:MANGA_BENCH_ROOT = "D:\corpora\manga-bench-v1"
python -m benchmarks.runner
```

Use `--manifest` for a non-default manifest and `--output-dir` to redirect the
artifacts. A run writes:

- `metrics.json`: machine-readable gates, per-case metrics, and per-artist
  macro metrics;
- `report.html`: a compact human-readable acceptance report;
- `debug/*.png`: source overlays with expected boxes, predicted boxes, changed
  pixels, allowed-change masks, and protected masks.

The manifest schema is
[`spec/benchmark-manifest-v1.schema.json`](../spec/benchmark-manifest-v1.schema.json).
Annotations follow
[`spec/benchmark-annotation-v1.schema.json`](../spec/benchmark-annotation-v1.schema.json).
The schemas document interchange; the Python loader is authoritative and adds
cross-file leakage, digest, path-confinement, and platform-safety checks that
JSON Schema cannot express on its own.

## Leakage rules

`artist_ids[0]` is the primary visual artist used for macro aggregation. Extra
IDs connect co-artist works. Every occurrence of an artist, series, chapter,
content page, and source hash must remain in one split. This makes multi-artist
connections transitive and prevents alternate scans or renders of the same page
from leaking across splits.

The current six-page example has already informed development, so it belongs in
the `regression` split as one artist/series/chapter group, not in a sealed test
split.

Release gates are computed only from `gate_splits`. A manifest containing a
`test` split selects it automatically; a regression-only synthetic corpus gates
on `regression`. Any other corpus without `test` must explicitly declare gate
splits, and train/validation are never accepted for release gating. Reports
still include every case for diagnostics and state whether the run is eligible
to support a holdout/generalization claim.

`release_readiness` keeps the rollout claims separate from the raw quality
gate: enabling layout v2 by default additionally requires at least 20 pages
from 5 artists; the cross-artist flag requires at least 50 pages from 10
artists. Both require a sealed test split, and human A/B approval remains a
separate mandatory release step.

## Annotation and safety contracts

Detection is class-aware and uses maximum-cardinality one-to-one bounding-box
matching at the manifest's IoU threshold. An annotation may assign a
`group_id`; pairwise grouping precision/recall/F1 is computed over matched
regions, while a region without `group_id` is treated as its own group.
Optional rendered pages and binary masks enable pixel contracts:

- `allowed_change_mask`: no pixel outside this mask may change;
- `protected_mask`: no protected structural pixel may change;
- `residual_glyph_mask`: dark-pixel ratio remaining in the original glyph mask;
- an expected annotation with zero regions: the rendered page must be
  pixel-identical to the decoded source image.

Cases that declare the optional `ocr` contract add `text` and `line_boxes` to
each expected region. Predictions use the same fields. The report emits
line-level precision/recall/F1, character error rate (CER), word error rate
(WER), and non-empty bubble coverage. Model inference remains outside the
deterministic benchmark runner.

For a machine-enforced OCR migration gate, first run the sealed OCR corpus with
the baseline engine. Copy the raw gate counts from `summary.gate.ocr` into the
candidate manifest's optional `ocr_comparison.baseline`, and record measured
runtime/RSS for each run:

```json
{
  "ocr_run": {
    "engine": "easyocr",
    "median_runtime_ms": 145.0,
    "peak_rss_mb": 720.0
  },
  "ocr_comparison": {
    "baseline": {
      "engine": "previous-ocr",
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
      "peak_rss_mb": 500.0
    }
  }
}
```

The policy requires at least 10% fewer missed lines; no CER/WER regression and
at least 10% improvement in one of them; no bubble-coverage regression; at
most 1.5× median runtime; and at most 250 MB additional peak RSS. Reference
counts must match so results from a different corpus cannot be compared.
Limits may be tightened in `ocr_comparison.limits`, but not weakened. Manifests
without `ocr_comparison` remain reporting-only for OCR and retain v1 behavior.

All corpus paths use portable POSIX-relative syntax and are resolved beneath
`MANGA_BENCH_ROOT`. Source pages, expected annotations, and trusted masks are
SHA-256 checked before a run; dynamic prediction/rendered digests are recorded
in `metrics.json`. For a sealed benchmark, keep the manifest itself in Git and
pass its absolute path with `--manifest`, while the large corpus remains under
`MANGA_BENCH_ROOT`. Policy floors in code prevent an external manifest from
weakening the release gates. The harness does not make network calls or load
OCR/detection/inpaint models.
