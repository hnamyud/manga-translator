"""
config.py — Persistent JSON configuration manager.

Config is saved to <project_root>/config.json.
This replaces environment variables for all user-facing settings.
Environment variables still work as a fallback for headless/CI use.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Fallback used when MANGA_TRANSLATOR_DATA_DIR is unset (dev mode).
# In Tauri builds, the env var points to the OS app-data directory.
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent


def get_data_dir() -> Path:
    """Return the runtime data directory.

    Honors $MANGA_TRANSLATOR_DATA_DIR (set by Tauri to the OS app-data path)
    so production builds don't pollute the project tree. Falls back to the
    project root when the env var is unset (dev mode).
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
    "default_provider": "anthropic",
    "default_style": "scanlation",
}


# ──────────────────────────────────────────────
# Load / save
# ──────────────────────────────────────────────

def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base*, preserving unknown keys."""
    result = base.copy()
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def load() -> dict[str, Any]:
    """
    Load config.json, merging with DEFAULT_CONFIG so new keys always exist.
    Returns a plain dict (caller may mutate freely — call save() to persist).
    """
    config_path = get_config_path()
    if not config_path.exists():
        return DEFAULT_CONFIG.copy()
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        return _deep_merge(DEFAULT_CONFIG, raw)
    except Exception as exc:
        logger.warning("Could not read config.json (%s) — using defaults.", exc)
        return DEFAULT_CONFIG.copy()


def save(cfg: dict[str, Any]) -> None:
    """Write *cfg* to config.json (pretty-printed, UTF-8)."""
    config_path = get_config_path()
    try:
        config_path.write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2),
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
