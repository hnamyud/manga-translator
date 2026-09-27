"""
state.py — Singleton model loader.

Loads manga-ocr model once at startup and manages the IOPaint subprocess.
All pipeline modules import from here instead of loading models themselves.
"""

import atexit
import logging
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

from pipeline.config import get_data_dir
from pipeline.device import resolve_device

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# External model identifiers
# ──────────────────────────────────────────────
HAYAI_MODEL_ID = "JustANormalTinkerer/hayai-ocr-v2.5-nova"
SIGLIP_PROCESSOR_ID = "google/siglip2-base-patch16-naflex"
AOT_MODEL_ID = "mayocream/aot-inpainting"

# ──────────────────────────────────────────────
# Singleton instances
# ──────────────────────────────────────────────
_manga_ocr_model = None
_easyocr_readers: dict[tuple[str, bool, str, bool], object] = {}
# Once a GPU reader init fails, later readers stay on CPU (mirrors ONNX).
_easyocr_gpu_downgraded = False
_LOCAL_EASYOCR_MODEL_DIR = Path(__file__).resolve().parent.parent / "assets" / "models" / "easyocr"
_hayai_bundle = None
_aot_model = None
_iopaint_process: subprocess.Popen | None = None
_iopaint_port: int | None = None
_iopaint_ready = False
_iopaint_start_done = threading.Event()
_iopaint_start_done.set()
_iopaint_start_lock = threading.Lock()
_iopaint_background_lock = threading.Lock()
_iopaint_background_thread: threading.Thread | None = None


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────
def _port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def _find_free_port(start: int = 8081, tries: int = 10) -> int:
    for offset in range(tries):
        port = start + offset
        if not _port_in_use(port):
            return port
    raise RuntimeError(f"No free port found in range {start}–{start + tries - 1}")


# ──────────────────────────────────────────────
# MangaOcr
# ──────────────────────────────────────────────
def get_ocr_model():
    """Return the cached MangaOcr instance (loads on first call, ~15 s)."""
    global _manga_ocr_model
    if _manga_ocr_model is None:
        plan = resolve_device()
        logger.info("Loading manga-ocr model (first time may download ~400 MB) …")
        from manga_ocr import MangaOcr
        try:
            _manga_ocr_model = MangaOcr(force_cpu=plan.manga_ocr_force_cpu)
        except Exception:
            if plan.manga_ocr_force_cpu:
                raise
            logger.warning(
                "MangaOcr CUDA load failed — retrying with force_cpu=True. (%s)",
                plan.detail,
            )
            _manga_ocr_model = MangaOcr(force_cpu=True)
        logger.info("manga-ocr loaded ✓ (%s)", plan.detail)
    return _manga_ocr_model


def get_easyocr_reader(lang: str = "ja", detector: bool = True):
    global _easyocr_gpu_downgraded
    lang_map = {
        "ja": "ja",
        "ko": "ko",
        "zh": "ch_sim",
        "en": "en",
    }
    mapped_lang = lang_map.get(lang, lang)
    model_dir_value = os.getenv("MANGA_TRANSLATOR_EASYOCR_MODEL_DIR", "").strip()
    model_dir = Path(model_dir_value).expanduser().resolve() if model_dir_value else None
    if model_dir is None and mapped_lang in {"en", "ko", "ch_sim"}:
        if _LOCAL_EASYOCR_MODEL_DIR.is_dir():
            model_dir = _LOCAL_EASYOCR_MODEL_DIR
    plan = resolve_device()
    gpu = plan.easyocr_gpu and not _easyocr_gpu_downgraded
    key = (mapped_lang, detector, os.path.normcase(str(model_dir or "")), gpu)

    if key not in _easyocr_readers:
        import easyocr

        reader_options: dict[str, object] = {}
        if model_dir is not None:
            if not model_dir.is_dir():
                raise FileNotFoundError(
                    f"Bundled EasyOCR model directory does not exist: {model_dir}"
                )
            reader_options.update(
                model_storage_directory=str(model_dir),
                download_enabled=False,
            )
        try:
            _easyocr_readers[key] = easyocr.Reader(
                [mapped_lang],
                gpu=gpu,
                detector=detector,
                recognizer=True,
                **reader_options,
            )
        except Exception:
            if not gpu:
                raise
            _easyocr_gpu_downgraded = True
            logger.warning(
                "EasyOCR gpu=True init failed — retrying on CPU. (%s)",
                plan.detail,
            )
            key = (mapped_lang, detector,
                   os.path.normcase(str(model_dir or "")), False)
            _easyocr_readers[key] = easyocr.Reader(
                [mapped_lang],
                gpu=False,
                detector=detector,
                recognizer=True,
                **reader_options,
            )
    return _easyocr_readers[key]


# ──────────────────────────────────────────────
# Hayai OCR (SigLIP2 NaFlex VLM) & AOT inpainting
# ──────────────────────────────────────────────
def _hf_model_dir(name: str) -> Path:
    directory = get_data_dir() / "models" / name
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _load_hayai_bundle():
    """Download (once) and load the Hayai OCR model bundle."""
    plan = resolve_device()
    local_dir = _hf_model_dir("hayai-ocr-v2.5-nova")
    if not (local_dir / "config.json").is_file():
        from huggingface_hub import snapshot_download

        logger.info("Downloading Hayai OCR (~0.8 GB, first use only) …")
        snapshot_download(HAYAI_MODEL_ID, local_dir=str(local_dir))
    from transformers import AutoModel, AutoProcessor, PreTrainedTokenizerFast

    model = AutoModel.from_pretrained(str(local_dir), trust_remote_code=True)
    device = plan.torch_device
    try:
        model = model.to(device)
    except Exception:
        if device == "cpu":
            raise
        logger.warning("Hayai CUDA load failed — retrying on CPU. (%s)", plan.detail)
        device = "cpu"
        model = model.to("cpu")
    model.eval()
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(local_dir))
    processor = AutoProcessor.from_pretrained(SIGLIP_PROCESSOR_ID)
    logger.info("hayai-ocr loaded ✓ (%s)", plan.detail)
    return model, tokenizer, processor, device


def get_hayai_model():
    """Return (model, tokenizer, processor, device) — lazy, cached process-wide."""
    global _hayai_bundle
    if _hayai_bundle is None:
        _hayai_bundle = _load_hayai_bundle()
    return _hayai_bundle


def _load_aot_model():
    """Download (once) and load the AOT inpainting generator."""
    from pipeline.aot_inpaint import AOTGenerator, load_aot_state_dict

    plan = resolve_device()
    local_dir = _hf_model_dir("aot-inpainting")
    weights = local_dir / "model.safetensors"
    if not weights.is_file():
        from huggingface_hub import hf_hub_download

        logger.info("Downloading AOT inpainting (~23 MB, first use only) …")
        hf_hub_download(AOT_MODEL_ID, "model.safetensors", local_dir=str(local_dir))
    model = AOTGenerator()
    load_aot_state_dict(model, weights)
    device = plan.torch_device
    try:
        model = model.to(device)
    except Exception:
        if device == "cpu":
            raise
        logger.warning("AOT CUDA load failed — retrying on CPU. (%s)", plan.detail)
        device = "cpu"
        model = model.to("cpu")
    model.eval()
    return model, device


def get_aot_model():
    """Return (model, device) — lazy, cached process-wide."""
    global _aot_model
    if _aot_model is None:
        _aot_model = _load_aot_model()
    return _aot_model


# ──────────────────────────────────────────────
# IOPaint subprocess
# ──────────────────────────────────────────────
def _wait_for_iopaint(port: int, timeout: int = 60) -> bool:
    """Block until IOPaint's health endpoint responds (or timeout)."""
    url = f"http://127.0.0.1:{port}/api/v1/server-config"
    end = time.time() + timeout
    while time.time() < end:
        try:
            r = requests.get(url, timeout=2)
            if r.status_code == 200:
                return True
        except requests.ConnectionError:
            pass
        time.sleep(1)
    return False


def start_iopaint(preferred_port: int | None = None) -> int | None:
    """
    Start IOPaint as a background subprocess and return the port it's
    listening on.  If already running, return the existing port.
    """
    global _iopaint_process, _iopaint_port, _iopaint_ready

    with _iopaint_start_lock:
        _iopaint_start_done.clear()
        try:
            return _start_iopaint_locked(preferred_port)
        finally:
            _iopaint_start_done.set()


def _start_iopaint_locked(preferred_port: int | None) -> int | None:
    global _iopaint_process, _iopaint_port, _iopaint_ready

    if _iopaint_process is not None and _iopaint_process.poll() is None:
        return _iopaint_port  # already running

    _iopaint_ready = False

    port = preferred_port or int(os.getenv("IOPAINT_PORT", "8081"))
    port = _find_free_port(port)

    plan = resolve_device()
    logger.info("Starting IOPaint on port %d (%s) …", port, plan.iopaint_device)
    cmd = [
        sys.executable, "-m", "iopaint", "start",
        "--model", "lama",
        "--port", str(port),
        "--host", "127.0.0.1",
    ]
    if plan.iopaint_device == "cuda":
        cmd.extend(["--device", "cuda"])
    _iopaint_process = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _iopaint_port = port

    _iopaint_ready = _wait_for_iopaint(port)
    if not _iopaint_ready:
        logger.warning("IOPaint did not become ready within timeout — "
                       "inpaint will use the mask-clipped local fallback.")
    else:
        logger.info("IOPaint ready on port %d ✓", port)

    return port


def start_iopaint_background(preferred_port: int | None = None) -> None:
    """Launch model initialization without holding FastAPI startup hostage."""
    global _iopaint_background_thread
    with _iopaint_background_lock:
        if _iopaint_background_thread is not None and _iopaint_background_thread.is_alive():
            return
        if _iopaint_ready and _iopaint_process is not None and _iopaint_process.poll() is None:
            return
        _iopaint_start_done.clear()

        def launch() -> None:
            try:
                start_iopaint(preferred_port)
            except Exception:
                logger.exception("iopaint startup failed")
            finally:
                _iopaint_start_done.set()

        _iopaint_background_thread = threading.Thread(target=launch, name="iopaint-startup", daemon=True)
        _iopaint_background_thread.start()


def get_iopaint_url() -> str | None:
    """Return the base URL for IOPaint, or None if unavailable."""
    _iopaint_start_done.wait(timeout=15)
    if _iopaint_ready and _iopaint_port and _iopaint_process and _iopaint_process.poll() is None:
        return f"http://127.0.0.1:{_iopaint_port}"
    return None


def stop_iopaint():
    """Gracefully shut down the IOPaint subprocess."""
    global _iopaint_process, _iopaint_port, _iopaint_ready
    if _iopaint_process and _iopaint_process.poll() is None:
        logger.info("Stopping IOPaint …")
        _iopaint_process.terminate()
        try:
            _iopaint_process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _iopaint_process.kill()
    _iopaint_process = None
    _iopaint_port = None
    _iopaint_ready = False


# Clean up on exit
atexit.register(stop_iopaint)
