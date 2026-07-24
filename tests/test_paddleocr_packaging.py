import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESOURCE_ROOT = ROOT / "frontend" / "src-tauri" / "resources" / "paddleocr"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_bundled_paddleocr_resources_match_manifest():
    manifest = json.loads((RESOURCE_ROOT / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["runtime"] == {
        "paddleocr": "3.7.0",
        "paddlex": "3.7.2",
        "engine": "onnxruntime",
        "onnxruntime": "1.27.0",
        "device": "cpu",
    }
    assert [model["name"] for model in manifest["models"]] == [
        "PP-OCRv5_mobile_det",
        "en_PP-OCRv5_mobile_rec",
    ]

    installed_bytes = 0
    for model in manifest["models"]:
        assert model["format"] == "onnx"
        assert model["source"]["url"].startswith(
            "https://paddle-model-ecology.bj.bcebos.com/"
        )
        assert len(model["source"]["archive_sha256"]) == 64
        for file_entry in model["files"]:
            path = RESOURCE_ROOT / model["directory"] / file_entry["path"]
            assert path.is_file()
            assert path.stat().st_size == file_entry["size_bytes"]
            assert _sha256(path) == file_entry["sha256"]
            installed_bytes += path.stat().st_size

    assert installed_bytes == manifest["total_model_bytes"] == 12_679_808
    license_text = (RESOURCE_ROOT / manifest["license"]["file"]).read_text(
        encoding="utf-8"
    )
    assert "Apache License" in license_text
    assert "Version 2.0, January 2004" in license_text


def test_tauri_bundles_models_and_passes_offline_paths_to_sidecar():
    tauri_config = json.loads(
        (ROOT / "frontend" / "src-tauri" / "tauri.conf.json").read_text(
            encoding="utf-8"
        )
    )
    assert tauri_config["bundle"]["resources"] == {
        "resources/paddleocr/": "models/paddleocr/"
    }

    rust_source = (
        ROOT / "frontend" / "src-tauri" / "src" / "lib.rs"
    ).read_text(encoding="utf-8")
    assert '"MANGA_TRANSLATOR_MODEL_DIR"' in rust_source
    assert '"PADDLE_PDX_CACHE_HOME"' in rust_source
    assert '"PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"' in rust_source
    assert '.join("models").join("paddleocr")' in rust_source


def test_runtime_lock_uses_onnx_without_paddlepaddle():
    requirements = [
        line.strip()
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]

    assert "paddleocr==3.7.0" in requirements
    assert "paddlex[ocr-core]==3.7.2" in requirements
    assert "onnxruntime==1.27.0" in requirements
    assert "opencv-contrib-python==4.10.0.84" in requirements
    assert "opencv-python-headless==4.10.0.84" in requirements
    assert "opencv-python==4.10.0.84" not in requirements
    assert not any(line.lower().startswith("paddlepaddle") for line in requirements)

    spec = (ROOT / "manga-backend.spec").read_text(encoding="utf-8")
    assert "collect_data_files(package_name" in spec
    assert "copy_metadata(package_name)" in spec
    assert "collect_submodules(package_name" in spec
    assert "('paddleocr', 'paddlex')" in spec
    assert "copy_metadata('pypdfium2')" in spec
    assert "collect_dynamic_libs('pypdfium2_raw')" in spec
    assert "collect_submodules('pypdfium2_raw'" in spec
    assert "hiddenimports += ['pypdfium2_cfg']" in spec
    assert "collect_all('paddle')" not in spec
    assert "excludes=['paddle', 'paddlepaddle']" in spec
