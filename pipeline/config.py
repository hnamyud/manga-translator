"""
config.py — Persistent JSON configuration manager.

Config is saved to <project_root>/config.json.
This replaces environment variables for all user-facing settings.
Environment variables still work as a fallback for headless/CI use.
"""

from __future__ import annotations

import copy
import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Fallback used when MANGA_TRANSLATOR_DATA_DIR is unset.
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent

# Selectable engine values.  ``auto`` keeps the historical behaviour
# (manga-ocr for Japanese, EasyOCR for every other source language).
OCR_ENGINES = ("auto", "easyocr", "hayai")
INPAINT_ENGINES = ("iopaint_lama", "aot")


def get_data_dir() -> Path:
    """Return the runtime data directory.

    Honors $MANGA_TRANSLATOR_DATA_DIR for a custom data directory. Falls back
    to the project root when the env var is unset.
    """
    configured = os.getenv("MANGA_TRANSLATOR_DATA_DIR")
    if configured:
        path = Path(configured)
        path.mkdir(parents=True, exist_ok=True)
        return path
    return DEFAULT_DATA_DIR


def get_config_path() -> Path:
    return get_data_dir() / "config.json"

# ──────────────────────────────────────────────
# Schema / defaults
# ──────────────────────────────────────────────

DEFAULT_CONFIG: dict[str, Any] = {
    "providers": {
        "anthropic": {
            "api_key": "",
            "default_model": "claude-sonnet-4-20250514",
        },
        "google": {
            "api_key": "",
            "default_model": "gemini-2.0-flash",
        },
        "openai": {
            "api_key": "",
            "default_model": "gpt-4o-mini",
            "base_url": "",
        },
    },
    "iopaint_port": 8081,
    "ocr": {
        "engine": "auto",
    },
    "inpaint": {
        "engine": "iopaint_lama",
    },
    "text_detection": {
        "engine": "comic_onnx",
        "model_path": "",
        # Candidate recall and automatic-processing confidence are separate.
        # Low-score candidates remain visible/OCR-able but review-only.
        "candidate_confidence_threshold": 0.30,
        "confidence_threshold": 0.50,
        "ready_confidence_threshold": 0.65,
        "text_free_ready_threshold": 0.65,
        "input_size": 640,
        "slice_ratio_threshold": 3.5,
        "slice_target_ratio": 3.0,
        "slice_overlap": 0.20,
        "nms_iou": 0.50,
        "tile_enabled": True,
        "tile_scales": [1.0, 0.65],
        "tile_overlap": 0.20,
        "tile_trigger_ratio": 1.0,
        # Total ONNX inference views, including the mandatory full-page view.
        "max_tile_views": 8,
        "easyocr_candidate_threshold": 0.35,
        "easyocr_undetailed_score": 0.55,
        "text_fusion_iou": 0.60,
        "text_fusion_containment": 0.80,
        "strong_bubble_owner_threshold": 0.65,
        "bubble_duplicate_iou": 0.50,
        "bubble_duplicate_containment": 0.85,
        "text_containment_threshold": 0.60,
        "ownership_ambiguity_margin": 0.10,
        "same_bubble_overlap_threshold": 0.15,
        "same_bubble_separator_ink_threshold": 0.02,
        "ctd_repo_path": "",
        "ctd_model_path": "",
        "ctd_input_size": 1024,
    },
    "rendering": {
        "dialogue_font_id": "",
        "narration_font_id": "",
        "case_mode": "preserve",
        # V2 can be exercised explicitly while the external artist-group
        # benchmark is assembled.  The release default flips only after the
        # hard containment and readability gates pass.
        "layout_engine_v2": False,
        "min_font_ratio": 0.0125,
        "max_font_ratio": 0.035,
        "target_height_occupancy": 0.65,
    },
    "default_provider": "anthropic",
    "default_style": "scanlation",
    "default_target_language": "vi",
    "ui_language": "vi",
    "context": {
        "scene_persona_enabled": True,
        "rolling_state_enabled": True,
    },
    "semantic_qa": {
        "mode": "risk_only",
        "fail_closed": True,
        "sample_rate": 0.05,
    },
}


# ──────────────────────────────────────────────
# Load / save
# ──────────────────────────────────────────────

def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base*, preserving unknown keys."""
    result = copy.deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def _normalize_ocr_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Retire the legacy OCR provider configuration.

    Older releases exposed an English OCR provider switch and an EasyOCR
    device flag.  Device selection is now auto-detected (pipeline.device),
    so keep unrelated settings but discard the retired sub-keys.
    """

    result = copy.deepcopy(cfg)
    raw_ocr = result.get("ocr")
    if isinstance(raw_ocr, dict):
        ocr = dict(raw_ocr)
        ocr.pop("english", None)
        ocr.pop("easyocr", None)
        if ocr:
            result["ocr"] = ocr
        else:
            result.pop("ocr", None)

    raw_detection = result.get("text_detection")
    if isinstance(raw_detection, dict):
        detection = dict(raw_detection)
        for retired_key in (
            "english_profile",
            "easyocr_secondary",
            "easyocr_secondary_languages",
            "paddleocr_candidate_threshold",
        ):
            detection.pop(retired_key, None)
        if str(detection.get("engine", "")).strip().lower() == "paddleocr":
            detection["engine"] = "comic_onnx"
        result["text_detection"] = detection

    ocr_cfg = result.get("ocr")
    if not isinstance(ocr_cfg, dict):
        ocr_cfg = {}
    ocr_engine = str(ocr_cfg.get("engine", "auto")).strip().lower()
    ocr_cfg["engine"] = ocr_engine if ocr_engine in OCR_ENGINES else "auto"
    result["ocr"] = ocr_cfg

    inpaint_cfg = result.get("inpaint")
    if not isinstance(inpaint_cfg, dict):
        inpaint_cfg = {}
    inpaint_engine = str(inpaint_cfg.get("engine", "iopaint_lama")).strip().lower()
    inpaint_cfg["engine"] = (
        inpaint_engine if inpaint_engine in INPAINT_ENGINES else "iopaint_lama"
    )
    result["inpaint"] = inpaint_cfg
    return result


def load() -> dict[str, Any]:
    """
    Load config.json, merging with DEFAULT_CONFIG so new keys always exist.
    Returns a plain dict (caller may mutate freely — call save() to persist).
    """
    config_path = get_config_path()
    if not config_path.exists():
        return copy.deepcopy(DEFAULT_CONFIG)
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        return _normalize_ocr_config(
            _deep_merge(DEFAULT_CONFIG, _normalize_ocr_config(raw))
        )
    except Exception as exc:
        logger.warning("Could not read config.json (%s) — using defaults.", exc)
        return copy.deepcopy(DEFAULT_CONFIG)


def save(cfg: dict[str, Any]) -> None:
    """Write *cfg* to config.json (pretty-printed, UTF-8)."""
    config_path = get_config_path()
    try:
        config_path.write_text(
            json.dumps(_normalize_ocr_config(cfg), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("Config saved to %s", config_path)
    except Exception as exc:
        logger.error("Could not write config.json: %s", exc)
        raise


# ──────────────────────────────────────────────
# Convenience accessors
# ──────────────────────────────────────────────

def get_provider_cfg(provider: str, cfg: dict | None = None) -> dict:
    """Return the provider sub-dict from *cfg* (or freshly loaded config)."""
    cfg = cfg or load()
    return cfg.get("providers", {}).get(provider, {})


def resolve_api_key(provider: str, cfg: dict | None = None) -> str:
    """
    Return API key for *provider*, checking config.json first then env vars.
    Env-var names: ANTHROPIC_API_KEY, GOOGLE_API_KEY, OPENAI_API_KEY.
    """
    import os
    key = get_provider_cfg(provider, cfg).get("api_key", "").strip()
    if key:
        return key
    env_names = {
        "anthropic": "ANTHROPIC_API_KEY",
        "google":    "GOOGLE_API_KEY",
        "openai":    "OPENAI_API_KEY",
    }
    return os.getenv(env_names.get(provider, ""), "")
