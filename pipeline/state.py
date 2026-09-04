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

from pipeline.device import resolve_device

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Singleton instances
# ──────────────────────────────────────────────
_manga_ocr_model = None
_easyocr_readers: dict[tuple[str, bool, str, bool], object] = {}
# Once a GPU reader init fails, later readers stay on CPU (mirrors ONNX).
_easyocr_gpu_downgraded = False
_iopaint_process: subprocess.Popen | None = None
_iopaint_port: int | None = None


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
    model_dir = (
        Path(model_dir_value).expanduser().resolve()
        if model_dir_value
        else None
    )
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
    global _iopaint_process, _iopaint_port

    if _iopaint_process is not None and _iopaint_process.poll() is None:
        return _iopaint_port  # already running

    if getattr(sys, "frozen", False):
        logger.info("Running frozen (PyInstaller); skipping IOPaint subprocess "
                    "— inpaint will use the mask-clipped local fallback.")
        return None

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

    if not _wait_for_iopaint(port):
        logger.warning("IOPaint did not become ready within timeout — "
                       "inpaint will use the mask-clipped local fallback.")
    else:
        logger.info("IOPaint ready on port %d ✓", port)

    return port


def get_iopaint_url() -> str | None:
    """Return the base URL for IOPaint, or None if unavailable."""
    if _iopaint_port and _iopaint_process and _iopaint_process.poll() is None:
        return f"http://127.0.0.1:{_iopaint_port}"
    return None


def stop_iopaint():
    """Gracefully shut down the IOPaint subprocess."""
    global _iopaint_process, _iopaint_port
    if _iopaint_process and _iopaint_process.poll() is None:
        logger.info("Stopping IOPaint …")
        _iopaint_process.terminate()
        try:
            _iopaint_process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _iopaint_process.kill()
    _iopaint_process = None
    _iopaint_port = None


# Clean up on exit
atexit.register(stop_iopaint)
