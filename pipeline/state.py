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
from collections.abc import Mapping
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Singleton instances
# ──────────────────────────────────────────────
_manga_ocr_model = None
_easyocr_readers: dict[tuple[str, bool], object] = {}
_paddle_ocr_runtimes: dict[tuple[object, ...], object] = {}
_paddle_ocr_load_lock = threading.Lock()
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
        logger.info("Loading manga-ocr model (first time may download ~400 MB) …")
        from manga_ocr import MangaOcr
        _manga_ocr_model = MangaOcr()
        logger.info("manga-ocr loaded ✓")
    return _manga_ocr_model


def get_easyocr_reader(lang: str = "ja", detector: bool = True):
    lang_map = {
        "ja": "ja",
        "ko": "ko",
        "zh": "ch_sim",
        "en": "en",
    }
    mapped_lang = lang_map.get(lang, lang)
    key = (mapped_lang, detector)

    if key not in _easyocr_readers:
        import easyocr

        _easyocr_readers[key] = easyocr.Reader(
            [mapped_lang],
            gpu=False,
            detector=detector,
            recognizer=True,
        )
    return _easyocr_readers[key]


def get_paddle_ocr_runtime(
    detector_model_dir: str | Path | None = None,
    recognizer_model_dir: str | Path | None = None,
    *,
    detector_model_name: str = "PP-OCRv5_mobile_det",
    recognizer_model_name: str = "en_PP-OCRv5_mobile_rec",
    engine: str = "onnxruntime",
    device: str = "cpu",
    detector_options: Mapping[str, object] | None = None,
    recognizer_options: Mapping[str, object] | None = None,
):
    """Return one cached local PaddleOCR detector/recognizer pair.

    Frozen desktop builds provide ``MANGA_TRANSLATOR_MODEL_DIR`` as the root
    containing one subdirectory per bundled model.  Explicit paths take
    precedence, which keeps tests and non-Tauri hosts deterministic.
    """

    from pipeline.paddle_ocr import (
        PaddleOcrRuntime,
        PaddleOcrUnavailableError,
    )

    model_root = os.getenv("MANGA_TRANSLATOR_MODEL_DIR")

    def resolve_model_dir(
        explicit: str | Path | None,
        model_name: str,
    ) -> Path:
        if explicit is not None:
            return Path(explicit).expanduser().resolve()
        if model_root:
            return (Path(model_root) / model_name).expanduser().resolve()
        raise PaddleOcrUnavailableError(
            "PaddleOCR model directories were not supplied and "
            "MANGA_TRANSLATOR_MODEL_DIR is not configured"
        )

    detector_path = resolve_model_dir(detector_model_dir, detector_model_name)
    recognizer_path = resolve_model_dir(
        recognizer_model_dir, recognizer_model_name
    )
    detector_settings = dict(detector_options or {})
    recognizer_settings = dict(recognizer_options or {})
    key = (
        os.path.normcase(str(detector_path)),
        os.path.normcase(str(recognizer_path)),
        detector_model_name,
        recognizer_model_name,
        engine,
        device,
        _freeze_cache_value(detector_settings),
        _freeze_cache_value(recognizer_settings),
    )

    with _paddle_ocr_load_lock:
        runtime = _paddle_ocr_runtimes.get(key)
        if runtime is None:
            runtime = PaddleOcrRuntime(
                detector_path,
                recognizer_path,
                detector_model_name=detector_model_name,
                recognizer_model_name=recognizer_model_name,
                engine=engine,
                device=device,
                detector_options=detector_settings,
                recognizer_options=recognizer_settings,
            )
            _paddle_ocr_runtimes[key] = runtime
        return runtime


def _freeze_cache_value(value: object) -> object:
    if isinstance(value, Mapping):
        return tuple(
            sorted((str(key), _freeze_cache_value(item)) for key, item in value.items())
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_cache_value(item) for item in value)
    if isinstance(value, set):
        return tuple(sorted(_freeze_cache_value(item) for item in value))
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


# ──────────────────────────────────────────────
# IOPaint subprocess
# ──────────────────────────────────────────────
def _wait_for_iopaint(port: int, timeout: int = 60) -> bool:
    """Block until IOPaint's health endpoint responds (or timeout)."""
    url = f"http://127.0.0.1:{port}/api/v1/server_config"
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

    logger.info("Starting IOPaint on port %d …", port)
    cmd = [
        sys.executable, "-m", "iopaint", "start",
        "--model", "lama",
        "--port", str(port),
        "--host", "127.0.0.1",
    ]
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
