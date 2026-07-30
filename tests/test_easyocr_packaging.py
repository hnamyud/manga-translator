import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESOURCE_ROOT = ROOT / "frontend" / "src-tauri" / "resources" / "easyocr"


def _file_hash(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_bundled_easyocr_resources_match_manifest():
    manifest = json.loads((RESOURCE_ROOT / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["runtime"] == {
        "easyocr": "1.7.2",
        "device": "cpu",
        "download_enabled": False,
    }
    assert [model["name"] for model in manifest["models"]] == [
        "craft",
        "english_g2",
        "korean_g2",
        "zh_sim_g2",
    ]

    installed_bytes = 0
    for model in manifest["models"]:
        assert model["source"]["url"].startswith(
            "https://github.com/JaidedAI/EasyOCR/releases/download/"
        )
        assert len(model["source"]["archive_sha256"]) == 64
        file_entry = model["file"]
        path = RESOURCE_ROOT / file_entry["path"]
        assert path.is_file()
        assert path.stat().st_size == file_entry["size_bytes"]
        assert _file_hash(path, "md5") == file_entry["md5"]
        assert _file_hash(path, "sha256") == file_entry["sha256"]
        installed_bytes += path.stat().st_size

    assert installed_bytes == manifest["total_model_bytes"] == 136_329_281
    license_text = (RESOURCE_ROOT / manifest["license"]["file"]).read_text(
        encoding="utf-8"
    )
    assert "Apache License" in license_text
    assert "Version 2.0, January 2004" in license_text


def test_tauri_bundles_easyocr_models_and_passes_offline_path():
    tauri_config = json.loads(
        (ROOT / "frontend" / "src-tauri" / "tauri.conf.json").read_text(
            encoding="utf-8"
        )
    )
    assert tauri_config["bundle"]["resources"] == {
        "resources/easyocr/": "models/easyocr/"
    }

    rust_source = (
        ROOT / "frontend" / "src-tauri" / "src" / "lib.rs"
    ).read_text(encoding="utf-8")
    assert '"MANGA_TRANSLATOR_EASYOCR_MODEL_DIR"' in rust_source
    assert '.join("models").join("easyocr")' in rust_source
    assert "PADDLE_PDX" not in rust_source


def test_runtime_and_pyinstaller_only_package_easyocr():
    requirements = [
        line.strip()
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]

    assert "easyocr==1.7.2" in requirements
    assert "onnxruntime==1.27.0" in requirements
    assert not any(
        line.lower().startswith(("paddleocr", "paddlex", "paddlepaddle"))
        for line in requirements
    )

    spec = (ROOT / "manga-backend.spec").read_text(encoding="utf-8")
    assert "collect_all('easyocr')" in spec
    assert "copy_metadata('easyocr')" in spec
    assert "'paddleocr'" in spec
    assert "'paddlex'" in spec
    assert "'pypdfium2'" in spec
