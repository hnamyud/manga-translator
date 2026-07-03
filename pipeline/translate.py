"""
translate.py — Batch-translate bubble text via multiple LLM providers.

Supported providers
-------------------
- anthropic  : Claude
- google     : Gemini via google-generativeai SDK
- openai     : OpenAI or any OpenAI-compatible endpoint (custom base_url)

API keys are read from config.json (saved via the Settings UI).
Environment variables (ANTHROPIC_API_KEY etc.) work as a fallback.

All bubbles on a single page are sent in one API call for context-aware
translation.  Results are cached by (image_hash + provider + model + style)
in a local SQLite DB.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import hashlib
from pathlib import Path

from pipeline import config as _cfg

import imagehash
from PIL import Image

from pipeline.ocr import BubbleBox
from pipeline.models import PageMetadata, Region

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Translation style presets
# ──────────────────────────────────────────────

STYLE_PROMPTS: dict[str, str] = {
    "scanlation": (
        "Bạn là dịch giả manga chuyên nghiệp. Dịch sang tiếng Việt tự nhiên, "
        "localize hóa phù hợp văn hóa Việt. Giữ nguyên SFX âm thanh bằng tiếng Anh "
        '(ví dụ: "BAAM!", "CRACK!", "WHOOSH!"). '
        "Không thêm ghi chú dịch giả. Giữ ngắn gọn để vừa bubble."
    ),
    "literal": (
        "Bạn là dịch giả manga. Dịch bám sát nguyên tác tiếng Nhật sang tiếng Việt. "
        "Giữ nguyên honorifics (-san, -kun, -chan, -sama, senpai). "
        "Không thay đổi ý nghĩa. Giữ ngắn gọn để vừa bubble."
    ),
    "casual": (
        "Bạn là dịch giả manga phong cách trẻ trung. Dịch sang tiếng Việt đời thường, "
        "có thể dùng slang nhẹ, vui vẻ, gần gũi. "
        "Giữ ngắn gọn để vừa bubble."
    ),
    "formal": (
        "Bạn là dịch giả manga văn phong nghiêm túc. Dịch sang tiếng Việt chuẩn mực, "
        "không dùng slang, giọng văn trang trọng. "
        "Giữ ngắn gọn để vừa bubble."
    ),
}

# ──────────────────────────────────────────────
# Cache (SQLite)
# ──────────────────────────────────────────────


def _cache_dir() -> Path:
    from pipeline.config import get_data_dir

    path = get_data_dir() / "cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _cache_db() -> Path:
    return _cache_dir() / "translations.db"


def _get_db() -> sqlite3.Connection:
    db_path = _cache_db()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE IF NOT EXISTS cache "
        "(key TEXT PRIMARY KEY, result TEXT)"
    )
    return conn


def _cache_key(image_path: str | Path, provider: str, model: str, style: str) -> str:
    """Deterministic key: perceptual image hash + provider + model + style."""
    with Image.open(image_path) as img:
        ihash = str(imagehash.phash(img))
    return f"{ihash}:{provider}:{model}:{style}"


def _cache_get(key: str) -> dict | None:
    try:
        conn = _get_db()
        row = conn.execute("SELECT result FROM cache WHERE key = ?", (key,)).fetchone()
        conn.close()
        if row:
            return json.loads(row[0])
    except Exception:
        pass
    return None


def _cache_set(key: str, result: dict):
    try:
        conn = _get_db()
        conn.execute(
            "INSERT OR REPLACE INTO cache (key, result) VALUES (?, ?)",
            (key, json.dumps(result, ensure_ascii=False)),
        )
        conn.commit()
        conn.close()
    except Exception as exc:
        logger.warning("Cache write failed: %s", exc)


# ──────────────────────────────────────────────
# Shared helpers
# ──────────────────────────────────────────────

def _build_user_message(bubbles: list[BubbleBox]) -> str:
    bubble_data = [{"id": b.id, "text": b.text_jp} for b in bubbles]
    return (
        "Dịch các bubble manga sau sang tiếng Việt.\n"
        'Trả về JSON array với format: [{"id": <id>, "text": "<bản dịch>"}]\n'
        "CHỈ trả về JSON, không thêm giải thích.\n\n"
        f"Bubbles:\n{json.dumps(bubble_data, ensure_ascii=False, indent=2)}"
    )


def _parse_response(raw: str) -> dict[int, str]:
    """Parse LLM text response into {bubble_id: translated_text}."""
    raw = raw.strip()
    # Strip markdown code fences
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1]
    if raw.endswith("```"):
        raw = raw.rsplit("```", 1)[0]
    raw = raw.strip()

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        logger.error("LLM returned invalid JSON: %s", raw[:200])
        return {}

    # Handle {translations: [...]} wrapper
    if isinstance(parsed, dict) and "translations" in parsed:
        parsed = parsed["translations"]
    if not isinstance(parsed, list):
        logger.error("LLM returned unsupported JSON shape: %s", type(parsed).__name__)
        return {}

    result: dict[int, str] = {}
    for item in parsed:
        if not isinstance(item, dict):
            continue
        if "id" not in item or "text" not in item:
            continue
        try:
            result[int(item["id"])] = str(item["text"])
        except (TypeError, ValueError):
            continue
    return result


def _translation_text_regions(metadata_or_regions: PageMetadata | list[Region]) -> list[Region]:
    regions = metadata_or_regions.regions if isinstance(metadata_or_regions, PageMetadata) else metadata_or_regions
    return [
        region
        for region in regions
        if region.type != "sfx" and (region.source_text or "").strip()
    ]


def _build_region_user_message(regions: list[Region], target_lang: str) -> str:
    region_data = [
        {"id": region.id, "type": region.type, "text": region.source_text}
        for region in _translation_text_regions(regions)
    ]
    return (
        f"Dịch các vùng text manga sau sang {target_lang}.\n"
        'Trả về JSON array với format: [{"id": "<id>", "text": "<bản dịch>"}]\n'
        "CHỈ trả về JSON, không thêm giải thích.\n\n"
        f"Regions:\n{json.dumps(region_data, ensure_ascii=False, indent=2)}"
    )


def _parse_region_response(raw: str) -> dict[str, str]:
    """Parse LLM text response into {region_id: translated_text}."""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1]
    if raw.endswith("```"):
        raw = raw.rsplit("```", 1)[0]
    raw = raw.strip()

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        logger.error("LLM returned invalid JSON: %s", raw[:200])
        return {}

    if isinstance(parsed, dict) and "translations" in parsed:
        parsed = parsed["translations"]
    if not isinstance(parsed, list):
        logger.error("LLM returned unsupported JSON shape: %s", type(parsed).__name__)
        return {}

    result: dict[str, str] = {}
    for item in parsed:
        if not isinstance(item, dict):
            continue
        if "id" not in item or "text" not in item:
            continue
        result[str(item["id"])] = str(item["text"])
    return result


def _region_cache_key(
    metadata: PageMetadata,
    target_lang: str,
    provider: str,
    model: str,
    style: str,
    base_url: str,
) -> str:
    payload = {
        "page_id": metadata.page_id,
        "target_lang": target_lang,
        "provider": provider,
        "model": model,
        "style": style,
        "base_url": base_url,
        "regions": [
            {"id": region.id, "type": region.type, "text": region.source_text}
            for region in _translation_text_regions(metadata)
        ],
    }
    digest = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return f"regions:{digest}"


# ──────────────────────────────────────────────
# Provider backends
# ──────────────────────────────────────────────

def _call_anthropic(bubbles: list[BubbleBox], style: str,
                    api_key: str, model: str) -> dict[int, str]:
    import anthropic as _anthropic
    client = _anthropic.Anthropic(api_key=api_key)
    system_prompt = STYLE_PROMPTS[style]
    response = client.messages.create(
        model=model,
        max_tokens=2048,
        system=system_prompt,
        messages=[{"role": "user", "content": _build_user_message(bubbles)}],
    )
    return _parse_response(response.content[0].text)


def _call_google(bubbles: list[BubbleBox], style: str,
                 api_key: str, model: str) -> dict[int, str]:
    try:
        import google.generativeai as genai
    except ImportError:
        raise ImportError(
            "google-generativeai chưa được cài. Chạy: pip install google-generativeai"
        )
    genai.configure(api_key=api_key)
    gemini = genai.GenerativeModel(
        model_name=model,
        system_instruction=STYLE_PROMPTS[style],
    )
    resp = gemini.generate_content(_build_user_message(bubbles))
    return _parse_response(resp.text)


def _call_openai_compat(bubbles: list[BubbleBox], style: str,
                        api_key: str, model: str, base_url: str) -> dict[int, str]:
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError(
            "openai chưa được cài. Chạy: pip install openai"
        )
    client = OpenAI(api_key=api_key, base_url=base_url or None)
    response = client.chat.completions.create(
        model=model,
        max_tokens=2048,
        messages=[
            {"role": "system", "content": STYLE_PROMPTS[style]},
            {"role": "user", "content": _build_user_message(bubbles)},
        ],
    )
    return _parse_response(response.choices[0].message.content or "")


def _call_anthropic_regions(regions: list[Region], target_lang: str, style: str,
                            api_key: str, model: str) -> dict[str, str]:
    import anthropic as _anthropic
    client = _anthropic.Anthropic(api_key=api_key)
    system_prompt = STYLE_PROMPTS[style]
    response = client.messages.create(
        model=model,
        max_tokens=2048,
        system=system_prompt,
        messages=[{"role": "user", "content": _build_region_user_message(regions, target_lang)}],
    )
    return _parse_region_response(response.content[0].text)


def _call_google_regions(regions: list[Region], target_lang: str, style: str,
                         api_key: str, model: str) -> dict[str, str]:
    try:
        import google.generativeai as genai
    except ImportError:
        raise ImportError(
            "google-generativeai chưa được cài. Chạy: pip install google-generativeai"
        )
    genai.configure(api_key=api_key)
    gemini = genai.GenerativeModel(
        model_name=model,
        system_instruction=STYLE_PROMPTS[style],
    )
    resp = gemini.generate_content(_build_region_user_message(regions, target_lang))
    return _parse_region_response(resp.text)


def _call_openai_compat_regions(regions: list[Region], target_lang: str, style: str,
                                api_key: str, model: str, base_url: str) -> dict[str, str]:
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError(
            "openai chưa được cài. Chạy: pip install openai"
        )
    client = OpenAI(api_key=api_key, base_url=base_url or None)
    response = client.chat.completions.create(
        model=model,
        max_tokens=2048,
        messages=[
            {"role": "system", "content": STYLE_PROMPTS[style]},
            {"role": "user", "content": _build_region_user_message(regions, target_lang)},
        ],
    )
    return _parse_region_response(response.choices[0].message.content or "")


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────

def translate_page(
    image_path: str | Path,
    bubbles: list[BubbleBox],
    style: str = "scanlation",
    *,
    provider: str = "anthropic",
    api_key: str = "",
    model: str = "",
    base_url: str = "",
) -> dict[int, str]:
    """
    Translate all bubbles on a page.

    Parameters
    ----------
    image_path : path to the original image (for cache key)
    bubbles    : list of BubbleBox from OCR
    style      : 'scanlation' | 'literal' | 'casual' | 'formal'
    provider   : 'anthropic' | 'google' | 'openai'
    api_key    : override key (if empty, reads from config.json then env var)
    model      : override model (if empty, reads from config.json then default)
    base_url   : override base URL for OpenAI-compatible endpoints

    Returns
    -------
    dict mapping bubble id → Vietnamese text
    """
    if not bubbles:
        return {}

    if style not in STYLE_PROMPTS:
        logger.warning("Unknown style %r — falling back to scanlation", style)
        style = "scanlation"

    _provider = provider.lower().strip()
    if _provider not in ("anthropic", "google", "openai"):
        raise ValueError(f"Provider không hợp lệ: {_provider!r}. Chọn: anthropic, google, openai")

    # Load saved config for this provider
    saved = _cfg.get_provider_cfg(_provider)

    # API key: explicit arg → config.json → env var
    _key = api_key.strip() or _cfg.resolve_api_key(_provider)
    if not _key:
        raise ValueError(
            f"Chưa có API key cho provider '{_provider}'. "
            "Vào tab Cài đặt để nhập và lưu."
        )

    # Model: explicit arg → config.json default → hardcoded default
    _hardcoded_defaults = {
        "anthropic": "claude-sonnet-4-20250514",
        "google":    "gemini-2.0-flash",
        "openai":    "gpt-4o-mini",
    }
    _model = model.strip() or saved.get("default_model", "") or _hardcoded_defaults[_provider]

    # base_url: explicit arg → config.json (openai only)
    _base_url = base_url.strip() or saved.get("base_url", "")

    # Cache
    cache_key = _cache_key(image_path, _provider, _model, style)
    cached = _cache_get(cache_key)
    if cached:
        logger.info("Translation cache hit for %s", Path(image_path).name)
        return {int(k): v for k, v in cached.items()}

    logger.info("Translating %d bubbles via %s/%s (%s style) …",
                len(bubbles), _provider, _model, style)

    if _provider == "anthropic":
        result = _call_anthropic(bubbles, style, _key, _model)
    elif _provider == "google":
        result = _call_google(bubbles, style, _key, _model)
    else:
        result = _call_openai_compat(bubbles, style, _key, _model, _base_url)

    if result:
        _cache_set(cache_key, result)

    return result


def translate_regions(
    metadata: PageMetadata,
    target_lang: str = "vi",
    style: str = "scanlation",
    *,
    provider: str = "anthropic",
    api_key: str = "",
    model: str = "",
    base_url: str = "",
) -> dict[str, str]:
    """Translate text regions on a metadata page."""
    regions = _translation_text_regions(metadata)
    if not regions:
        return {}

    if style not in STYLE_PROMPTS:
        logger.warning("Unknown style %r — falling back to scanlation", style)
        style = "scanlation"

    _provider = provider.lower().strip()
    if _provider not in ("anthropic", "google", "openai"):
        raise ValueError(f"Provider không hợp lệ: {_provider!r}. Chọn: anthropic, google, openai")

    saved = _cfg.get_provider_cfg(_provider)

    _key = api_key.strip() or _cfg.resolve_api_key(_provider)
    if not _key:
        raise ValueError(
            f"Chưa có API key cho provider '{_provider}'. "
            "Vào tab Cài đặt để nhập và lưu."
        )

    _hardcoded_defaults = {
        "anthropic": "claude-sonnet-4-20250514",
        "google":    "gemini-2.0-flash",
        "openai":    "gpt-4o-mini",
    }
    _model = model.strip() or saved.get("default_model", "") or _hardcoded_defaults[_provider]
    _base_url = base_url.strip() or saved.get("base_url", "")

    cache_key = _region_cache_key(metadata, target_lang, _provider, _model, style, _base_url)
    cached = _cache_get(cache_key)
    if cached:
        logger.info("Region translation cache hit for %s", metadata.page_id)
        return {str(k): v for k, v in cached.items()}

    logger.info("Translating %d regions via %s/%s (%s style) …",
                len(regions), _provider, _model, style)

    if _provider == "anthropic":
        result = _call_anthropic_regions(regions, target_lang, style, _key, _model)
    elif _provider == "google":
        result = _call_google_regions(regions, target_lang, style, _key, _model)
    else:
        result = _call_openai_compat_regions(regions, target_lang, style, _key, _model, _base_url)

    if result:
        _cache_set(cache_key, result)

    return result
