from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path


def _font_smoke_payload() -> dict[str, str]:
    """Fail fast when a frozen build cannot load its licensed fallback font."""
    from PIL import ImageFont

    from pipeline.font_registry import discover_fonts

    bundled = next((font for font in discover_fonts() if font.origin == "bundled"), None)
    if bundled is None:
        raise RuntimeError("No valid bundled font is available")
    font = ImageFont.truetype(str(bundled.path), 32)
    if font.getbbox("Tâu Bệ Hạ — Ắ Ề Ỗ Ự Ỵ") is None:
        raise RuntimeError("Bundled font produced no renderable glyphs")
    return {"status": "ok", "font_id": bundled.id, "font": bundled.path.name}


def _paddleocr_smoke_payload() -> dict[str, object]:
    """Run both bundled PP-OCRv5 ONNX predictors without network access."""

    model_root_value = os.getenv("MANGA_TRANSLATOR_MODEL_DIR", "").strip()
    if not model_root_value:
        raise RuntimeError("MANGA_TRANSLATOR_MODEL_DIR is required for PaddleOCR smoke")
    model_root = Path(model_root_value).expanduser().resolve()
    if not model_root.is_dir():
        raise RuntimeError(f"PaddleOCR model root does not exist: {model_root}")

    # PaddleX reads these variables at import time.  Keep the smoke test fully
    # local even when it is launched outside Tauri.
    cache_parent = Path(
        os.getenv("MANGA_TRANSLATOR_DATA_DIR") or tempfile.gettempdir()
    ).expanduser()
    os.environ.setdefault(
        "PADDLE_PDX_CACHE_HOME",
        str(cache_parent / "paddlex-cache"),
    )
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

    import cv2
    import numpy as np

    from pipeline.state import get_paddle_ocr_runtime

    image = np.full((220, 900, 3), 255, dtype=np.uint8)
    cv2.putText(
        image,
        "HELLO MANGA",
        (32, 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.4,
        (0, 0, 0),
        5,
        cv2.LINE_AA,
    )

    runtime = get_paddle_ocr_runtime()
    try:
        lines = runtime.detect_lines(image, array_color_order="bgr")
        if not lines:
            raise RuntimeError("Bundled PaddleOCR detector returned no synthetic line")
        result = runtime.recognize(
            image,
            lines=lines,
            array_color_order="bgr",
        )
        text = str(result.text or "").strip()
        if not text or not any(character.isalnum() for character in text):
            raise RuntimeError("Bundled PaddleOCR recognizer returned no text")
        payload = {
            "status": "ok",
            "engine": "onnxruntime",
            "detector_model": "PP-OCRv5_mobile_det",
            "recognizer_model": "en_PP-OCRv5_mobile_rec",
            "detected_lines": len(lines),
            "recognized_lines": sum(bool(line.text) for line in result.lines),
            "text": text,
            "confidence": (
                None if result.confidence is None else float(result.confidence)
            ),
        }
    finally:
        close = getattr(runtime, "close", None)
        if callable(close):
            close()
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MangaTranslator backend")
    parser.add_argument(
        "--font-smoke",
        action="store_true",
        help="validate the packaged bundled font and exit",
    )
    parser.add_argument(
        "--paddleocr-smoke",
        action="store_true",
        help="run the bundled PaddleOCR detector and recognizer, then exit",
    )
    args = parser.parse_args(argv)
    if args.font_smoke:
        print(json.dumps(_font_smoke_payload(), ensure_ascii=False, sort_keys=True))
        return 0
    if args.paddleocr_smoke:
        print(json.dumps(_paddleocr_smoke_payload(), ensure_ascii=False, sort_keys=True))
        return 0

    import uvicorn

    port = int(os.getenv("MANGA_BACKEND_PORT", "8000"))
    uvicorn.run("backend.main:app", host="127.0.0.1", port=port, log_level="info")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
