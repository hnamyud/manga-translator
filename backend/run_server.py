from __future__ import annotations

import argparse
import json
import os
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


def _easyocr_smoke_payload() -> dict[str, object]:
    """Run every bundled non-Japanese EasyOCR reader without network access."""

    model_root_value = os.getenv(
        "MANGA_TRANSLATOR_EASYOCR_MODEL_DIR",
        "",
    ).strip()
    if not model_root_value:
        raise RuntimeError(
            "MANGA_TRANSLATOR_EASYOCR_MODEL_DIR is required for EasyOCR smoke"
        )
    model_root = Path(model_root_value).expanduser().resolve()
    if not model_root.is_dir():
        raise RuntimeError(f"EasyOCR model root does not exist: {model_root}")

    import cv2
    import numpy as np

    from pipeline.state import get_easyocr_reader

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

    readers: dict[str, object] = {}
    for language in ("en", "ko", "zh"):
        reader = get_easyocr_reader(language, detector=True)
        lines = reader.readtext(image, detail=1, paragraph=False)
        if not lines:
            raise RuntimeError(
                f"Bundled EasyOCR {language} reader returned no synthetic line"
            )
        text = " ".join(
            str(line[1] if isinstance(line, (list, tuple)) and len(line) >= 2 else line)
            .strip()
            for line in lines
        ).strip()
        if not text or not any(character.isalnum() for character in text):
            raise RuntimeError(
                f"Bundled EasyOCR {language} reader returned no text"
            )
        readers[language] = {
            "detected_lines": len(lines),
            "text": text,
        }
    return {
        "status": "ok",
        "engine": "easyocr",
        "detector_model": "craft_mlt_25k",
        "readers": readers,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MangaTranslator backend")
    parser.add_argument(
        "--font-smoke",
        action="store_true",
        help="validate the packaged bundled font and exit",
    )
    parser.add_argument(
        "--easyocr-smoke",
        action="store_true",
        help="run every bundled EasyOCR detector/recognizer, then exit",
    )
    args = parser.parse_args(argv)
    if args.font_smoke:
        print(json.dumps(_font_smoke_payload(), ensure_ascii=False, sort_keys=True))
        return 0
    if args.easyocr_smoke:
        print(json.dumps(_easyocr_smoke_payload(), ensure_ascii=True, sort_keys=True))
        return 0

    import logging

    from pipeline.device import resolve_device

    logging.basicConfig(level=logging.INFO)
    plan = resolve_device()
    logging.getLogger(__name__).info(
        "Device: %s (ONNX: %s)",
        plan.detail,
        ", ".join(plan.onnx_providers) or "none",
    )

    import uvicorn

    port = int(os.getenv("MANGA_BACKEND_PORT", "8000"))
    uvicorn.run("backend.main:app", host="127.0.0.1", port=port, log_level="info")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
