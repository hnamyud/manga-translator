import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator


pytestmark = pytest.mark.p0


def test_benchmark_json_schemas_are_valid_draft_2020_12():
    repository = Path(__file__).resolve().parents[2]

    manifest_schema = json.loads(
        (repository / "spec" / "benchmark-manifest-v1.schema.json").read_text(encoding="utf-8")
    )
    annotation_schema = json.loads(
        (repository / "spec" / "benchmark-annotation-v1.schema.json").read_text(encoding="utf-8")
    )
    metrics_schema = json.loads(
        (repository / "spec" / "benchmark-metrics-v1.schema.json").read_text(encoding="utf-8")
    )

    for schema in (manifest_schema, annotation_schema, metrics_schema):
        Draft202012Validator.check_schema(schema)

    assert manifest_schema["$schema"].endswith("2020-12/schema")
    assert manifest_schema["properties"]["schema_version"]["const"] == 1
    assert annotation_schema["properties"]["schema_version"]["const"] == 1
    assert metrics_schema["properties"]["schema_version"]["const"] == 1
