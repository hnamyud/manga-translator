"""
config.py — Persistent JSON configuration manager.

Config is saved to <project_root>/config.json.
This replaces environment variables for all user-facing settings.
Environment variables still work as a fallback for headless/CI use.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"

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
    if not CONFIG_PATH.exists():
        return DEFAULT_CONFIG.copy()
    try:
        raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        return _deep_merge(DEFAULT_CONFIG, raw)
    except Exception as exc:
        logger.warning("Could not read config.json (%s) — using defaults.", exc)
        return DEFAULT_CONFIG.copy()


def save(cfg: dict[str, Any]) -> None:
    """Write *cfg* to config.json (pretty-printed, UTF-8)."""
    try:
        CONFIG_PATH.write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("Config saved to %s", CONFIG_PATH)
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
