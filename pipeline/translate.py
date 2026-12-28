"""
translate.py — Batch-translate bubble text via multiple LLM providers.

Supported providers
-------------------
- anthropic  : Claude
- google     : Gemini via google-genai SDK
- openai     : OpenAI or any OpenAI-compatible endpoint (custom base_url)

API keys are read from config.json (saved via the Settings UI).
Environment variables (ANTHROPIC_API_KEY etc.) work as a fallback.

All bubbles on a single page are sent in one API call for context-aware
translation.  Results are cached by (image_hash + provider + model + style)
in a local SQLite DB.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import logging
import sqlite3
import hashlib
from pathlib import Path
import re
import threading
from typing import Any, Callable, Iterable, Literal, Mapping, Sequence
import unicodedata

from pipeline import config as _cfg
from pipeline.usage import record_usage, usage_scope

import imagehash
from PIL import Image

from pipeline.ocr import BubbleBox
from pipeline.models import PageMetadata, Region
from pipeline.languages import (
    canonical_target_language,
    get_target_language,
)
from pipeline.chapter_context import (
    ChapterContext,
    context_window_hash,
    context_window_payload,
    scene_context_window_hash,
    scene_context_window_payload,
    source_spans_for_region,
)
from pipeline.text_normalization import canonicalize_decorative_symbols

logger = logging.getLogger(__name__)

TRANSLATION_PROMPT_VERSION = 4
STYLE_CONTRACT_VERSION = 1
SEMANTIC_QA_PROMPT_VERSION = 1

# Review reasons are deliberately split by semantic and destructive risk.
# These reasons can prevent automatic pixel edits without making recognized
# dialogue/prose unsafe to send to the translation provider.
_TRANSLATION_ONLY_REVIEW_REASONS = {
    "translation_invalid",
    "translation_unverified",
    "low_confidence",
    "ocr_fallback",
    "fallback_detection",
    "bubble_unverified",
    "mask_incomplete",
    "mask_invalid",
    "font_unavailable",
    "layout_unfit",
}
_SEMANTICALLY_AMBIGUOUS_REVIEW_REASONS = {
    "missing_text_boxes",
    "ocr_empty",
    "class_conflict",
    "ambient_sfx_ambiguous",
    "ambiguous_owner",
    "redetect_required",
    "source_changed",
}
IGNORABLE_VISUAL_REVIEW_REASONS = frozenset(
    {
        "low_confidence",
        "ocr_fallback",
        "fallback_detection",
        "bubble_unverified",
        "mask_incomplete",
    }
)
FORCED_REVIEW_OVERRIDE_KEY = "forced_review_override"
_RETRYABLE_RENDER_REVIEW_REASONS = frozenset(
    {"layout_unfit", "font_unavailable", "translation_unverified"}
)
# Heuristic comparisons against the source can misfire on grammar the regexes do
# not model.  Failing only these keeps the translation and flags it for review
# instead of discarding it; every structural check stays hard.
_SOFT_VALIDATION_ERROR_PREFIXES = (
    "negation_missing:",
    "number_missing:",
    "semantic_qa_failed:",
    "semantic_qa_unavailable:",
)
_AMBIENT_CAPTION_WORDS = {
    "chapter",
    "episode",
    "part",
    "end",
    "meanwhile",
    "later",
}


def _has_east_asian_source_script(value: str) -> bool:
    """Preserve the established JA/KO/ZH ambient translation behavior."""

    return bool(
        re.search(
            r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]",
            value,
        )
    )

# ──────────────────────────────────────────────
# Translation style presets
# ──────────────────────────────────────────────

STYLE_PROMPTS: dict[str, str] = {
    "scanlation": (
        "Write natural professional scanlation dialogue localized for readers "
        "of the target language."
    ),
    "literal": (
        "Stay close to the source meaning and preserve culturally meaningful "
        "forms of address."
    ),
    "casual": (
        "Use natural conversational language and mild contemporary slang where "
        "the source tone supports it."
    ),
    "formal": (
        "Use precise, formal language without slang while preserving the source tone."
    ),
}

STYLE_INTENSITY_CONTRACT = (
    " Preserve the source's level of profanity, insults, sexual language, and "
    "emotional intensity. Do not censor, soften, euphemize, or sanitize it; do "
    "not add profanity, sexual content, hostility, or meaning that is absent "
    "from the source."
)

_SOURCE_PROMPT_NAMES = {
    "ja": "Japanese",
    "en": "English",
    "ko": "Korean",
    "zh": "Chinese",
}


def build_style_prompt(
    style: str,
    target_lang: str = "vi",
    source_lang: str = "",
) -> str:
    resolved_style = style if style in STYLE_PROMPTS else "scanlation"
    target = get_target_language(target_lang)
    source_name = _SOURCE_PROMPT_NAMES.get(source_lang.strip().lower())
    direction = (
        f"Translate from {source_name} into {target.prompt_name}."
        if source_name
        else f"Translate the source manga text into {target.prompt_name}."
    )
    honorifics = (
        " Preserve Japanese honorifics such as -san, -kun, -chan, -sama, and senpai "
        "when the selected style is literal."
        if source_lang.strip().lower() == "ja" and resolved_style == "literal"
        else ""
    )
    return (
        "You are a professional manga translator. "
        + direction
        + " "
        + STYLE_PROMPTS[resolved_style]
        + honorifics
        + STYLE_INTENSITY_CONTRACT
        + " Preserve the canonical ornamental punctuation ☆ and ♡ exactly, including "
        "its count; never translate it into words or replace it with another symbol. "
        "Never translate or emit true SFX. Do not add translator notes. Keep "
        "the wording compact enough for the original text region."
    )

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
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS cache "
        "(key TEXT PRIMARY KEY, result TEXT)"
    )
    return conn


def _cache_key(
    image_path: str | Path,
    provider: str,
    model: str,
    style: str,
    target_lang: str = "vi",
) -> str:
    """Deterministic legacy-page key including the requested target language."""
    with Image.open(image_path) as img:
        ihash = str(imagehash.phash(img))
    target = canonical_target_language(target_lang)
    return (
        f"{ihash}:{provider}:{model}:{style}:"
        f"target={target}:prompt={TRANSLATION_PROMPT_VERSION}"
    )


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

def _build_user_message(
    bubbles: list[BubbleBox],
    target_lang: str = "vi",
) -> str:
    bubble_data = [
        {"id": b.id, "text": canonicalize_decorative_symbols(b.text_jp)}
        for b in bubbles
    ]
    target = get_target_language(target_lang)
    return (
        f"Translate these manga bubbles into {target.prompt_name}.\n"
        'Return a JSON array with format: [{"id": <id>, "text": "<translation>"}]\n'
        "Return JSON only, with no explanation.\n\n"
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
            result[int(item["id"])] = canonicalize_decorative_symbols(
                str(item["text"])
            )
        except (TypeError, ValueError):
            continue
    return result


def translation_source_regions(
    metadata_or_regions: PageMetadata | Sequence[Region],
) -> list[Region]:
    """Return a stable source Region set independent of processing state."""

    regions = (
        metadata_or_regions.regions
        if isinstance(metadata_or_regions, PageMetadata)
        else metadata_or_regions
    )
    return [
        region
        for region in regions
        if region.type != "sfx"
        and bool(region.text_boxes)
        and bool((region.source_text or "").strip())
    ]


def translation_invalid_for_target(region: Region, target_lang: str) -> bool:
    """Return whether this Region is unresolved for the selected target only.

    Legacy metadata had one global ``translation_invalid`` reason and no
    per-target diagnostics.  That shape remains retryable, while new metadata
    never lets a failure for one target invalidate a successful other target.
    """

    target = canonical_target_language(target_lang)
    diagnostics = getattr(region, "translation_diagnostics", {}) or {}
    target_diagnostics = diagnostics.get(target)
    if isinstance(target_diagnostics, Mapping):
        return str(target_diagnostics.get("status") or "") == "translation_invalid"
    has_scoped_invalid = any(
        isinstance(value, Mapping)
        and str(value.get("status") or "") == "translation_invalid"
        for value in diagnostics.values()
    )
    return (
        "translation_invalid" in (region.review_reasons or ())
        and not has_scoped_invalid
    )


def record_forced_review_override(
    region: Region,
    reasons: Iterable[str],
    *,
    inpaint_committed: bool,
    validation_reason: str | None = None,
) -> None:
    """Persist reviewed warnings only after the erase mask is committed."""

    render = dict(region.render or {})
    existing = render.get(FORCED_REVIEW_OVERRIDE_KEY)
    payload = dict(existing) if isinstance(existing, Mapping) else {}
    recorded_reasons = {str(reason) for reason in payload.get("reasons", ()) if str(reason)}
    recorded_reasons.update(
        str(reason)
        for reason in reasons
        if str(reason)
    )
    payload.update(
        {
            "enabled": True,
            "reasons": sorted(recorded_reasons),
            "inpaint_committed": bool(inpaint_committed),
            "resolved": False,
        }
    )
    if validation_reason:
        payload["inpaint_validation_reason"] = str(validation_reason)
    render[FORCED_REVIEW_OVERRIDE_KEY] = payload
    render["inpaint_committed"] = bool(inpaint_committed)
    region.render = render


def approve_review_for_render(region: Region, target_lang: str) -> None:
    """Remember an explicit per-target decision while retaining QA diagnostics."""

    render = dict(region.render or {})
    targets = {str(value) for value in render.get("manual_review_approved_targets", ())}
    targets.add(target_lang)
    render["manual_review_approved_targets"] = sorted(targets)
    region.render = render


def revoke_review_approval(region: Region, target_lang: str) -> None:
    """A changed translation must be reviewed again before bypassing QA."""

    render = dict(region.render or {})
    targets = {str(value) for value in render.get("manual_review_approved_targets", ())}
    if target_lang in targets:
        targets.remove(target_lang)
        render["manual_review_approved_targets"] = sorted(targets)
        region.render = render


def visual_review_override_candidate(region: Region) -> bool:
    """Return whether an explicit run can attempt to erase this text Region."""

    reasons = set(region.review_reasons or ())
    return (
        region.type != "sfx"
        and bool(region.text_boxes)
        and bool((region.source_text or "").strip())
        and bool(reasons)
    )


def forced_review_reasons_for_target(
    region: Region,
    target_lang: str,
) -> set[str]:
    """Return review reasons covered by a committed server-side inpaint audit."""

    if (
        region.type == "sfx"
        or not region.text_boxes
        or not (region.source_text or "").strip()
    ):
        return set()
    render = region.render or {}
    override = render.get(FORCED_REVIEW_OVERRIDE_KEY)
    if (
        render.get("inpaint_committed") is not True
        or not isinstance(override, Mapping)
        or override.get("inpaint_committed") is not True
    ):
        return set()
    audited = {str(reason) for reason in override.get("reasons", ()) if str(reason)}
    return set(region.review_reasons or ()) & audited


def resolve_forced_review_override(
    region: Region,
    target_lang: str,
) -> set[str]:
    """Move successfully rendered forced reasons out of the active review gate."""

    resolved = forced_review_reasons_for_target(region, target_lang)
    if not resolved:
        return set()
    for reason in sorted(resolved):
        region.remove_review_reason(reason)

    render = dict(region.render or {})
    override = render.get(FORCED_REVIEW_OVERRIDE_KEY)
    payload = dict(override) if isinstance(override, Mapping) else {}
    historical = {str(reason) for reason in payload.get("resolved_reasons", ()) if str(reason)}
    historical.update(resolved)
    payload.update(
        {
            "enabled": True,
            "resolved": True,
            "resolved_reasons": sorted(historical),
            "inpaint_committed": True,
        }
    )
    render[FORCED_REVIEW_OVERRIDE_KEY] = payload
    region.render = render
    return resolved


def forced_render_processing_enabled_for_target(
    region: Region,
    target_lang: str,
) -> bool:
    """Allow committed regions to render during an explicit bypass run."""

    if render_processing_enabled_for_target(region, target_lang):
        return True
    if (
        region.type == "sfx"
        or not region.text_boxes
        or not (region.source_text or "").strip()
        or not (region.translations.get(target_lang) or "").strip()
    ):
        return False
    reasons = effective_review_reasons_for_target(region, target_lang)
    audited = forced_review_reasons_for_target(region, target_lang)
    approved_targets = (region.render or {}).get("manual_review_approved_targets", ())
    return (
        bool((region.render or {}).get("inpaint_committed"))
        and reasons <= audited | _RETRYABLE_RENDER_REVIEW_REASONS
        and (bool(audited) or target_lang in approved_targets)
    )


def effective_review_reasons_for_target(
    region: Region,
    target_lang: str,
) -> set[str]:
    """Return safety reasons that apply to the selected translation target.

    ``translation_invalid`` remains mirrored into the legacy global reason
    list for old clients.  Once per-target diagnostics exist, that mirror must
    not make an otherwise valid target look unsafe.
    """

    reasons = set(region.review_reasons or ())
    if (
        "translation_invalid" in reasons
        and not translation_invalid_for_target(region, target_lang)
    ):
        reasons.remove("translation_invalid")
    diagnostic = (getattr(region, "translation_diagnostics", {}) or {}).get(target_lang)
    approved_targets = (region.render or {}).get("manual_review_approved_targets", ())
    if (
        target_lang not in approved_targets
        and isinstance(diagnostic, Mapping)
        and any(
            str(error).startswith(("semantic_qa_failed:", "semantic_qa_unavailable:"))
            for error in diagnostic.get("errors", ()) or ()
        )
    ):
        reasons.add("translation_unverified")
    return reasons


def automatic_processing_enabled_for_target(
    region: Region,
    target_lang: str,
) -> bool:
    """Apply the normal safety gate without leaking another target's failure."""

    if region.type == "sfx" or not region.text_boxes:
        return False
    reasons = effective_review_reasons_for_target(region, target_lang)
    if reasons:
        return False
    if region.processing_state == "ready":
        return True
    # A global legacy mirror for another target puts the Region into review.
    # That state alone must not block a target whose own diagnostics are valid.
    return set(region.review_reasons or ()) == {"translation_invalid"}


def render_processing_enabled_for_target(
    region: Region,
    target_lang: str,
) -> bool:
    """Return whether a destructive render attempt is safe for this target."""

    diagnostic = (getattr(region, "translation_diagnostics", {}) or {}).get(target_lang)
    has_semantic_qa_failure = isinstance(diagnostic, Mapping) and any(
        str(error).startswith(("semantic_qa_failed:", "semantic_qa_unavailable:"))
        for error in diagnostic.get("errors", ()) or ()
    )
    approved_targets = (region.render or {}).get("manual_review_approved_targets", ())
    if has_semantic_qa_failure and target_lang not in approved_targets:
        # ``translation_unverified`` remains retryable for OCR heuristics, but
        # an explicit semantic QA failure is fail-closed unless the setting
        # prevented that error from being attached in the first place.
        return False

    if automatic_processing_enabled_for_target(region, target_lang):
        return True
    if region.type == "sfx" or not region.text_boxes:
        return False
    reasons = effective_review_reasons_for_target(region, target_lang)
    return bool(reasons) and reasons <= _RETRYABLE_RENDER_REVIEW_REASONS


def _sync_translation_invalid_review_reason(region: Region) -> None:
    diagnostics = getattr(region, "translation_diagnostics", {}) or {}
    has_invalid = any(
        isinstance(value, Mapping)
        and str(value.get("status") or "") == "translation_invalid"
        for value in diagnostics.values()
    )
    if has_invalid:
        region.add_review_reason("translation_invalid")
    elif hasattr(region, "remove_review_reason"):
        region.remove_review_reason("translation_invalid")
    else:  # pragma: no cover - compatibility with pre-diagnostic adapters
        region.review_reasons = [
            reason
            for reason in (getattr(region, "review_reasons", ()) or ())
            if reason != "translation_invalid"
        ]
        if not region.review_reasons:
            region.processing_state = "ready"


def translation_candidate_regions(
    metadata_or_regions: PageMetadata | Sequence[Region],
) -> list[Region]:
    """Return Regions that can safely enter (or re-enter) translation.

    Translation is non-destructive, so mask/layout/font review reasons do not
    block clear recognized prose.  Rendering applies its own stricter gate in
    Phase B.  Semantic ambiguity (especially possible SFX) remains excluded.
    """

    result: list[Region] = []
    for region in translation_source_regions(metadata_or_regions):
        reasons = set(region.review_reasons or ())
        source_text = (region.source_text or "").strip()
        alphabetic_words = re.findall(r"[^\W\d_]+", source_text, flags=re.UNICODE)
        caption = any(
            word.casefold() in _AMBIENT_CAPTION_WORDS for word in alphabetic_words
        )
        render_meta = region.render or {}
        role_scores = render_meta.get("post_ocr_role_scores") or {}
        classification = render_meta.get("post_ocr_classification") or {}
        try:
            prose_score = float(role_scores.get("ambient", 0.0) or 0.0)
        except (TypeError, ValueError, AttributeError):
            prose_score = 0.0
        clear_prose = bool(
            isinstance(classification, Mapping)
            and classification.get("clear_prose")
        )
        prose_evident = (
            len(alphabetic_words) >= 3
            or caption
            or clear_prose
            or prose_score >= 0.88
        )
        semantic_reasons = reasons & _SEMANTICALLY_AMBIGUOUS_REVIEW_REASONS
        allowed_semantic_reasons = (
            {"class_conflict"}
            if semantic_reasons == {"class_conflict"} and prose_evident
            else set()
        )
        if semantic_reasons - allowed_semantic_reasons:
            continue
        if reasons - _TRANSLATION_ONLY_REVIEW_REASONS - allowed_semantic_reasons:
            continue
        if region.type == "dialogue":
            result.append(region)
            continue
        if (
            _has_east_asian_source_script(source_text)
            or prose_evident
        ):
            result.append(region)
    return result


def _translation_text_regions(
    metadata_or_regions: PageMetadata | Sequence[Region],
) -> list[Region]:
    """Backward-compatible private alias for translation candidate selection."""

    return translation_candidate_regions(metadata_or_regions)


def _build_region_user_message(regions: list[Region], target_lang: str) -> str:
    region_data = [
        {
            "id": region.id,
            "type": region.type,
            "text": canonicalize_decorative_symbols(region.source_text),
        }
        for region in _translation_text_regions(regions)
    ]
    target = get_target_language(target_lang)
    return (
        f"Translate these manga text regions into {target.prompt_name}.\n"
        'Return a JSON array with format: [{"id": "<id>", "text": "<translation>"}]\n'
        "Return JSON only, with no explanation.\n\n"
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
        result[str(item["id"])] = canonicalize_decorative_symbols(
            str(item["text"])
        )
    return result


def _region_cache_key(
    metadata: PageMetadata,
    target_lang: str,
    provider: str,
    model: str,
    style: str,
    base_url: str,
    *,
    chapter_context_hash: str = "",
    glossary_version: int | str = "",
    context_window_digest: str = "",
    candidate_regions: Sequence[Region] | None = None,
) -> str:
    target_lang = canonical_target_language(target_lang)
    regions = (
        list(candidate_regions)
        if candidate_regions is not None
        else _translation_text_regions(metadata)
    )
    payload = {
        "prompt_version": TRANSLATION_PROMPT_VERSION,
        "page_id": metadata.page_id,
        "target_lang": target_lang,
        "provider": provider,
        "model": model,
        "style": style,
        "base_url": base_url,
        "chapter_context_hash": chapter_context_hash,
        "glossary_version": glossary_version,
        "context_window_hash": context_window_digest,
        "regions": [
            {
                "id": region.id,
                "type": region.type,
                "text": canonicalize_decorative_symbols(region.source_text),
            }
            for region in regions
        ],
    }
    digest = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return f"regions:{digest}"


# ──────────────────────────────────────────────
# Structured chapter-aware translation
# ──────────────────────────────────────────────


class StructuredResponseError(ValueError):
    """Raised when a provider response cannot be represented by schema v1."""


@dataclass(frozen=True, slots=True)
class SemanticSegment:
    text: str
    source_span_ids: tuple[str, ...]
    id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "source_span_ids": list(self.source_span_ids),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SemanticSegment":
        span_ids = data.get("source_span_ids")
        if not isinstance(span_ids, Sequence) or isinstance(span_ids, (str, bytes)):
            raise StructuredResponseError("segment.source_span_ids must be an array")
        if not isinstance(data.get("text"), str):
            raise StructuredResponseError("segment.text must be a string")
        if any(not isinstance(span_id, str) for span_id in span_ids):
            raise StructuredResponseError("segment.source_span_ids entries must be strings")
        return cls(
            text=canonicalize_decorative_symbols(data["text"]),
            source_span_ids=tuple(span_ids),
            id=str(data.get("id", "")),
        )


@dataclass(frozen=True, slots=True)
class StructuredRegionTranslation:
    region_id: str
    full_translation: str
    segments: tuple[SemanticSegment, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.region_id,
            "full_translation": self.full_translation,
            "segments": [segment.to_dict() for segment in self.segments],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StructuredRegionTranslation":
        region_id = data.get("id", data.get("region_id"))
        if not isinstance(region_id, str) or not region_id:
            raise StructuredResponseError("translation.id must be a non-empty string")
        if "full_translation" not in data and "text" not in data:
            raise StructuredResponseError("translation.full_translation is required")
        full_translation = data.get("full_translation", data.get("text"))
        if not isinstance(full_translation, str):
            raise StructuredResponseError("translation.full_translation must be a string")
        raw_segments = data.get("segments", data.get("translation_segments"))
        if not isinstance(raw_segments, Sequence) or isinstance(raw_segments, (str, bytes)):
            raise StructuredResponseError("translation.segments must be an array")
        segments: list[SemanticSegment] = []
        for index, raw_segment in enumerate(raw_segments, start=1):
            if not isinstance(raw_segment, Mapping):
                raise StructuredResponseError("translation segment must be an object")
            segment = SemanticSegment.from_dict(raw_segment)
            # Segment IDs are server-owned and deterministic; provider IDs are
            # never persisted because model output may vary between repairs.
            segment = SemanticSegment(
                text=segment.text,
                source_span_ids=segment.source_span_ids,
                id=f"{region_id}:segment:{index:03d}",
            )
            segments.append(segment)
        return cls(
            region_id=region_id,
            full_translation=canonicalize_decorative_symbols(full_translation),
            segments=tuple(segments),
        )


@dataclass(frozen=True, slots=True)
class StructuredValidationResult:
    valid: bool
    errors: tuple[str, ...] = ()
    accepted: dict[str, StructuredRegionTranslation] = field(default_factory=dict)
    region_errors: dict[str, tuple[str, ...]] = field(default_factory=dict)
    global_errors: tuple[str, ...] = ()
    fatal_errors: tuple[str, ...] = ()
    soft_accepted: dict[str, StructuredRegionTranslation] = field(
        default_factory=dict
    )

    @property
    def failed_region_ids(self) -> tuple[str, ...]:
        return tuple(self.region_errors)


@dataclass(frozen=True, slots=True)
class StructuredRegionResult:
    region_id: str
    status: Literal["translated", "translation_invalid"]
    errors: tuple[str, ...] = ()
    stage: Literal["cache", "initial", "repair", "compact_rewrite"] = "initial"
    cache_hit: bool = False
    attempts: int = 0


@dataclass(slots=True)
class StructuredTranslationOutcome:
    status: str
    translations: dict[str, str] = field(default_factory=dict)
    structured: dict[str, StructuredRegionTranslation] = field(default_factory=dict)
    errors: tuple[str, ...] = ()
    attempts: int = 0
    cache_hit: bool = False
    preserve_source: dict[str, str] = field(default_factory=dict)
    region_results: dict[str, StructuredRegionResult] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    provider: str = ""
    model: str = ""
    state_updates: tuple[dict[str, Any], ...] = ()
    qa_results: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        return self.status == "ok"

    def to_cache_payload(self) -> dict[str, Any]:
        return {
            "schema": "structured-translation-v1",
            "translations": [
                self.structured[region_id].to_dict()
                for region_id in sorted(self.structured)
            ],
        }

    def to_partial_cache_payload(self) -> dict[str, Any]:
        return {
            "schema": "structured-translation-v2",
            "complete": False,
            "translations": [
                self.structured[region_id].to_dict()
                for region_id in sorted(self.structured)
            ],
        }


def _cache_payload_for_region_ids(
    payload: Mapping[str, Any],
    region_ids: set[str],
) -> dict[str, Any]:
    """Project a stable page cache entry onto the Regions eligible this run."""

    projected = dict(payload)
    raw_translations = payload.get("translations")
    if not isinstance(raw_translations, Sequence) or isinstance(
        raw_translations, (str, bytes)
    ):
        return projected
    projected["translations"] = [
        item
        for item in raw_translations
        if not isinstance(item, Mapping)
        or str(item.get("id", item.get("region_id", ""))) in region_ids
    ]
    return projected


def _structured_cache_payload(
    accepted: Mapping[str, StructuredRegionTranslation],
    source_region_ids: set[str],
) -> dict[str, Any] | None:
    """Persist the union of valid results under a stable source-region key."""

    if not accepted:
        return None
    complete = source_region_ids <= set(accepted)
    payload: dict[str, Any] = {
        "schema": (
            "structured-translation-v1"
            if complete
            else "structured-translation-v2"
        ),
        "translations": [accepted[region_id].to_dict() for region_id in sorted(accepted)],
    }
    if not complete:
        payload["complete"] = False
    return payload


def _strip_json_fence(raw: str) -> str:
    value = raw.strip()
    if value.startswith("```"):
        value = value.split("\n", 1)[-1]
    if value.endswith("```"):
        value = value.rsplit("```", 1)[0]
    return value.strip()


def _parse_state_updates(raw: str | Mapping[str, Any] | Sequence[Any]) -> tuple[dict[str, Any], ...]:
    """Parse optional rolling state without allowing it to poison translations."""
    if isinstance(raw, str):
        try:
            value: Any = json.loads(_strip_json_fence(raw))
        except json.JSONDecodeError:
            return ()
    else:
        value = raw
    if not isinstance(value, Mapping):
        return ()
    updates: list[dict[str, Any]] = []
    for item in value.get("state_updates", ()) or ():
        if not isinstance(item, Mapping):
            continue
        scene_id = str(item.get("scene_id") or "").strip()
        if not scene_id:
            continue
        summary = str(item.get("summary") or "").strip()
        sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", summary) if sentence.strip()]
        updates.append(
            {
                "scene_id": scene_id,
                "summary": " ".join(sentences[:3]),
                "participants": [str(value).strip() for value in item.get("participants", ()) if str(value).strip()][:12],
                "active_speaker": str(item.get("active_speaker") or "unknown").strip() or "unknown",
                "mood": str(item.get("mood") or "").strip(),
                "open_references": [str(value).strip() for value in item.get("open_references", ()) if str(value).strip()][:8],
            }
        )
    return tuple(updates)


def _semantic_qa_candidate(
    region: Region,
    translation: StructuredRegionTranslation,
    context: ChapterContext,
    result: StructuredRegionResult | None,
    mode: str,
    sample_rate: float,
) -> bool:
    if mode == "all":
        return True
    if mode != "risk_only":
        return False
    source = _source_text_for_region(region)
    if (
        _number_tokens(source)
        or _has_source_negation(source, context.source_language)
        or context.required_locked_targets(source)
        or (0.0 < float(region.confidence or 0.0) < 0.80)
        or (result is not None and (result.stage == "repair" or bool(result.errors)))
    ):
        return True
    digest = int(hashlib.sha256(region.id.encode("utf-8")).hexdigest()[:8], 16)
    return digest % 10_000 < int(max(0.0, min(1.0, sample_rate)) * 10_000)


def _semantic_qa_prompt(
    regions: Sequence[Region],
    structured: Mapping[str, StructuredRegionTranslation],
    context: ChapterContext,
    target_lang: str,
) -> str:
    payload = {
        "source_language": context.source_language,
        "target_language": target_lang,
        "checks": [
            {
                "id": region.id,
                "source": _source_text_for_region(region),
                "translation": structured[region.id].full_translation,
                "locked_targets": list(context.required_locked_targets(_source_text_for_region(region))),
            }
            for region in regions
            if region.id in structured
        ],
    }
    return (
        "Perform semantic QA for each translation. Back-translate the target into the source "
        "language mentally, compare meaning, polarity, numbers, entities, and tone, then return JSON only: "
        "{\"checks\":[{\"id\":str,\"back_translation\":str,\"verdict\":\"pass|fail|uncertain\","
        "\"confidence\":number,\"error_codes\":[\"meaning|polarity|number|entity|tone\"]}]}. "
        "Do not judge wording differences as failures; flag a failure only for meaningful loss, addition, "
        "or contradiction.\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )


def _parse_semantic_qa(raw: str | Mapping[str, Any], expected_ids: set[str]) -> dict[str, dict[str, Any]]:
    try:
        value: Any = json.loads(_strip_json_fence(raw)) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        return {
            region_id: {"verdict": "uncertain", "error_codes": ["qa_invalid_json"]}
            for region_id in expected_ids
        }
    if not isinstance(value, Mapping) or not isinstance(value.get("checks"), Sequence):
        return {
            region_id: {"verdict": "uncertain", "error_codes": ["qa_schema_error"]}
            for region_id in expected_ids
        }
    parsed: dict[str, dict[str, Any]] = {}
    for item in value["checks"]:
        if not isinstance(item, Mapping):
            continue
        region_id = str(item.get("id") or "")
        if region_id not in expected_ids or region_id in parsed:
            continue
        verdict = str(item.get("verdict") or "uncertain").lower()
        parsed[region_id] = {
            "back_translation": str(item.get("back_translation") or ""),
            "verdict": verdict if verdict in {"pass", "fail", "uncertain"} else "uncertain",
            "confidence": min(1.0, max(0.0, float(item.get("confidence", 0.0) or 0.0))),
            "error_codes": [
                str(code) for code in item.get("error_codes", ())
                if str(code) in {"meaning", "polarity", "number", "entity", "tone"}
            ],
        }
    for region_id in expected_ids - set(parsed):
        parsed[region_id] = {"verdict": "uncertain", "error_codes": ["qa_missing"]}
    return parsed


def _semantic_qa_repair_prompt(
    regions: Sequence[Region],
    structured: Mapping[str, StructuredRegionTranslation],
    qa_results: Mapping[str, Mapping[str, Any]],
    context: ChapterContext,
    target_lang: str,
) -> str:
    return (
        "Rewrite only the listed translations to correct the semantic QA findings. Keep locked names, "
        "numbers, negation, source-span coverage, and compact manga phrasing. Return the normal "
        "structured translations JSON object only.\n\n"
        + json.dumps(
            {
                "target_language": target_lang,
                "chapter_context": context.prompt_payload(),
                "regions": [
                    {
                        "region": _current_translation_payload([region])[0],
                        "translation": structured[region.id].to_dict(),
                        "qa": qa_results[region.id],
                    }
                    for region in regions
                    if region.id in structured
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def _apply_semantic_qa(
    outcome: StructuredTranslationOutcome,
    regions: Sequence[Region],
    context: ChapterContext,
    target_lang: str,
    request: Callable[[str], str],
    *,
    mode: str,
    sample_rate: float,
    fail_closed: bool,
    cached_results: Mapping[str, Mapping[str, Any]] | None = None,
) -> StructuredTranslationOutcome:
    if mode == "off" or not outcome.structured:
        return outcome
    candidates = [
        region for region in regions
        if region.id in outcome.structured
        and _semantic_qa_candidate(
            region, outcome.structured[region.id], context,
            outcome.region_results.get(region.id), mode, sample_rate,
        )
    ]
    if not candidates:
        return outcome
    expected_ids = {region.id for region in candidates}
    reusable = {
        region_id: dict(result)
        for region_id, result in (cached_results or {}).items()
        if region_id in expected_ids and isinstance(result, Mapping)
    }
    if expected_ids <= set(reusable):
        qa_results = reusable
    else:
        try:
            with usage_scope(stage="semantic_qa"):
                qa_results = _parse_semantic_qa(
                    request(_semantic_qa_prompt(candidates, outcome.structured, context, target_lang)),
                    expected_ids,
                )
        except Exception:
            qa_results = {
                region.id: {"verdict": "uncertain", "error_codes": ["qa_unavailable"]}
                for region in candidates
            }
    failing_ids = {
        region_id for region_id, result in qa_results.items()
        if result["verdict"] != "pass"
    }
    if failing_ids:
        selected = [region for region in candidates if region.id in failing_ids]
        try:
            with usage_scope(stage="repair"):
                repaired_raw = request(_semantic_qa_repair_prompt(selected, outcome.structured, qa_results, context, target_lang))
            _parsed, validation = _parse_and_validate_structured_tolerant(
                repaired_raw, selected, context, target_lang
            )
            if not validation.fatal_errors:
                for region_id, item in validation.accepted.items():
                    outcome.structured[region_id] = item
                    outcome.translations[region_id] = item.full_translation.strip()
                repaired_ids = set(validation.accepted)
                if repaired_ids:
                    qa_results.update(_parse_semantic_qa(
                        request(_semantic_qa_prompt(
                            [region for region in selected if region.id in repaired_ids],
                            outcome.structured, context, target_lang,
                        )),
                        repaired_ids,
                    ))
        except Exception:
            pass
    outcome.qa_results.update(qa_results)
    failures = [region_id for region_id, result in qa_results.items() if result["verdict"] != "pass"]
    if not failures:
        return outcome
    if not fail_closed:
        return outcome
    outcome.errors = tuple(dict.fromkeys((*outcome.errors, *(f"semantic_qa_failed:{region_id}" for region_id in failures))))
    outcome.status = "partial"
    for region_id in failures:
        previous = outcome.region_results.get(region_id)
        if previous is None:
            continue
        outcome.region_results[region_id] = StructuredRegionResult(
            region_id=region_id,
            status="translated",
            errors=tuple(dict.fromkeys((*previous.errors, f"semantic_qa_failed:{region_id}"))),
            stage=previous.stage,
            cache_hit=previous.cache_hit,
            attempts=previous.attempts + 2,
        )
    return outcome


def _parse_structured_region_response(raw: str | Mapping[str, Any] | Sequence[Any]) -> tuple[StructuredRegionTranslation, ...]:
    """Parse without collapsing duplicate IDs; the validator must see them."""
    if isinstance(raw, str):
        try:
            parsed: Any = json.loads(_strip_json_fence(raw))
        except json.JSONDecodeError as exc:
            raise StructuredResponseError(f"invalid_json:{exc.msg}") from exc
    else:
        parsed = raw
    if isinstance(parsed, Mapping):
        parsed = parsed.get("translations")
    if not isinstance(parsed, Sequence) or isinstance(parsed, (str, bytes)):
        raise StructuredResponseError("response must be a translations array")
    translations: list[StructuredRegionTranslation] = []
    for item in parsed:
        if not isinstance(item, Mapping):
            raise StructuredResponseError("translation entry must be an object")
        translations.append(StructuredRegionTranslation.from_dict(item))
    return tuple(translations)


def _parse_structured_region_response_tolerant(
    raw: str | Mapping[str, Any] | Sequence[Any],
) -> tuple[
    tuple[StructuredRegionTranslation, ...],
    dict[str, tuple[str, ...]],
    tuple[str, ...],
]:
    """Parse independent entries without letting one malformed item poison peers."""

    if isinstance(raw, str):
        try:
            parsed: Any = json.loads(_strip_json_fence(raw))
        except json.JSONDecodeError as exc:
            return (), {}, (f"schema_error:invalid_json:{exc.msg}",)
    else:
        parsed = raw
    if isinstance(parsed, Mapping):
        if "translations" not in parsed:
            return (), {}, ("schema_error:translations_array_required",)
        parsed = parsed.get("translations")
    if not isinstance(parsed, Sequence) or isinstance(parsed, (str, bytes)):
        return (), {}, ("schema_error:response_must_be_translations_array",)

    translations: list[StructuredRegionTranslation] = []
    region_errors: dict[str, list[str]] = {}
    global_errors: list[str] = []
    for index, item in enumerate(parsed):
        if not isinstance(item, Mapping):
            global_errors.append(f"schema_error:entry:{index}:object_required")
            continue
        raw_id = item.get("id", item.get("region_id"))
        region_id = raw_id if isinstance(raw_id, str) and raw_id else None
        try:
            translations.append(StructuredRegionTranslation.from_dict(item))
        except StructuredResponseError as exc:
            error = f"schema_error:{exc}"
            if region_id is None:
                global_errors.append(f"schema_error:entry:{index}:{exc}")
            else:
                region_errors.setdefault(region_id, []).append(error)
    return (
        tuple(translations),
        {
            region_id: tuple(dict.fromkeys(errors))
            for region_id, errors in region_errors.items()
        },
        tuple(dict.fromkeys(global_errors)),
    )


_NO_SPACE_BEFORE = re.compile(r"\s+([,.;:!?%…。，！？；：])")
_NO_SPACE_AFTER_OPEN = re.compile(r"([([{“‘])\s+")


def normalize_semantic_text(value: str) -> str:
    normalized = unicodedata.normalize(
        "NFKC",
        canonicalize_decorative_symbols(str(value or "")),
    )
    normalized = " ".join(normalized.split())
    normalized = _NO_SPACE_BEFORE.sub(r"\1", normalized)
    normalized = _NO_SPACE_AFTER_OPEN.sub(r"\1", normalized)
    return normalized.strip()


def _source_text_for_region(region: Region) -> str:
    return canonicalize_decorative_symbols(
        " ".join(span.text for span in source_spans_for_region(region)).strip()
    )


def _number_tokens(value: str) -> Counter[str]:
    normalized = unicodedata.normalize("NFKC", value)
    return Counter(re.findall(r"\d+", normalized))


def _decorative_symbol_tokens(value: str) -> Counter[str]:
    """Return the canonical ornamental punctuation multiset."""

    normalized = canonicalize_decorative_symbols(value)
    return Counter(char for char in normalized if char in {"☆", "♡"})


# ``ない``/``なく`` also end modal, obligation and lexical-adjective forms that
# carry no negation for the reader.  Those spans are removed before the negation
# test so a faithful translation is not rejected for missing a negator.
# ponytail: substring subtraction, not morphology.  Swap in a JA tokenizer if
# false positives keep showing up in review queues.
_JA_NON_NEGATION = re.compile(
    r"かもしれ(?:ない|ません)"
    r"|に違いない|間違いない"
    r"|しか(?:ない|ありません)"
    r"|なくちゃ|なくては|なきゃ|なければ|ないと"
    r"|仕方(?:ない|なく)|とんでもない|もったいない|だらしない|つまらない"
    r"|情けなく?|少なく?|危ない|切なく?|さりげなく|何となく|なんとなく"
)
_JA_NEGATION = re.compile(
    r"ではない|じゃない|なかった|なく|ない|ませんでした|ません"
)

# Detection marks a Region ``low_confidence`` below 0.65; that band still holds
# usable prose.  Number/negation multiset checks need a stricter bar because a
# single hallucinated digit rejects an otherwise correct translation.
SEMANTIC_CHECK_MIN_CONFIDENCE = 0.75


def _has_source_negation(value: str, language: str) -> bool:
    lang = language.casefold().replace("_", "-").split("-", 1)[0]
    normalized = unicodedata.normalize("NFKC", value).casefold()
    if lang in {"ja", "jp"}:
        return bool(_JA_NEGATION.search(_JA_NON_NEGATION.sub("", normalized)))
    if lang == "ko":
        return bool(re.search(r"(?:\b안\b|않|못|없|아니|\b말(?:다|고|라|아|자)?\b)", normalized))
    if lang == "zh":
        return bool(re.search(r"(?:不|沒|没|無|无|別|别|未|勿)", normalized))
    if lang == "vi":
        return bool(re.search(r"\b(?:không|chẳng|chưa|đừng|chớ|đâu)\b", normalized))
    return bool(
        re.search(
            r"\b(?:no|not|never|neither|without|cannot|can['’]t|won['’]t|"
            r"don['’]t|didn['’]t|isn['’]t|aren['’]t|wasn['’]t|weren['’]t|"
            r"shouldn['’]t|wouldn['’]t|couldn['’]t|hasn['’]t|haven['’]t|hadn['’]t)\b",
            normalized,
        )
    )


def _contains_locked_target(translation: str, required: str) -> bool:
    haystack = unicodedata.normalize("NFC", translation).casefold()
    needle = unicodedata.normalize("NFC", required).casefold().strip()
    if not needle:
        return True
    prefix = r"(?<!\w)" if needle[0].isalnum() else ""
    suffix = r"(?!\w)" if needle[-1].isalnum() else ""
    return re.search(prefix + re.escape(needle) + suffix, haystack) is not None


def _has_target_negation(value: str, language: str) -> bool:
    lang = language.casefold().replace("_", "-").split("-", 1)[0]
    normalized = unicodedata.normalize("NFKC", value).casefold()
    if lang == "vi":
        return bool(re.search(r"\b(?:không|chẳng|chưa|đừng|chớ|đâu|chả|khỏi)\b", normalized))
    if lang in {"ja", "jp", "ko", "zh"}:
        return _has_source_negation(normalized, language)
    patterns = {
        "en": (
            r"\b(?:no|not|never|neither|without|cannot|can['’]t|won['’]t|"
            r"don['’]t|didn['’]t|isn['’]t|aren['’]t|wasn['’]t|weren['’]t|"
            r"shouldn['’]t|wouldn['’]t|couldn['’]t|hasn['’]t|haven['’]t|hadn['’]t)\b"
        ),
        "es": r"\b(?:no|nunca|jamás|tampoco|nadie|nada|ningun[oa]?|sin)\b",
        "fr": r"\b(?:ne|pas|jamais|aucun(?:e)?|rien|personne|sans)\b",
        "de": r"\b(?:nicht|kein(?:e|en|em|er|es)?|nie|niemals|weder|ohne)\b",
        "pt": r"\b(?:não|nunca|jamais|nem|nenhum(?:a)?|sem)\b",
        "id": r"\b(?:tidak|tak|bukan|belum|jangan|tanpa)\b",
        "it": r"\b(?:non|mai|nessun(?:o|a)?|neanche|nemmeno|senza)\b",
    }
    pattern = patterns.get(lang, patterns["en"])
    return bool(re.search(pattern, normalized))


def _metadata_integrity_errors(regions: Iterable[Region]) -> tuple[str, ...]:
    """Return fatal duplicate Region/span identifiers across full metadata."""

    seen_regions: set[str] = set()
    span_owners: dict[str, str] = {}
    errors: list[str] = []
    for region in regions:
        if region.id in seen_regions:
            errors.append(f"metadata_duplicate_region:{region.id}")
        seen_regions.add(region.id)
        for span in source_spans_for_region(region):
            owner = span_owners.get(span.id)
            if owner is not None:
                errors.append(
                    f"metadata_duplicate_span:{span.id}:{owner}:{region.id}"
                )
            else:
                span_owners[span.id] = region.id
    return tuple(dict.fromkeys(errors))


def validate_structured_translations(
    regions: Iterable[Region],
    translations: Sequence[StructuredRegionTranslation],
    chapter_context: ChapterContext,
    *,
    target_lang: str | None = None,
) -> StructuredValidationResult:
    """Apply the P4 completeness and semantic-preservation hard gates."""
    expected_regions = list(regions)
    expected_by_id: dict[str, Region] = {}
    errors: list[str] = []
    fatal_errors: list[str] = []
    global_errors: list[str] = []
    region_errors: dict[str, list[str]] = {}

    def add_region_error(region_id: str, error: str) -> None:
        region_errors.setdefault(region_id, []).append(error)
        errors.append(error)

    fatal_errors.extend(_metadata_integrity_errors(expected_regions))
    errors.extend(fatal_errors)
    for region in expected_regions:
        expected_by_id[region.id] = region

    response_counts = Counter(item.region_id for item in translations)
    for region_id in response_counts:
        if region_id not in expected_by_id:
            error = f"unknown_region:{region_id}"
            errors.append(error)
            global_errors.append(error)
        if response_counts[region_id] != 1:
            error = f"duplicate_region:{region_id}:{response_counts[region_id]}"
            if region_id in expected_by_id:
                add_region_error(region_id, error)
            else:
                errors.append(error)
                global_errors.append(error)
    for region_id in expected_by_id:
        if response_counts[region_id] == 0:
            add_region_error(region_id, f"missing_region:{region_id}")

    language = target_lang or chapter_context.target_language
    for item in translations:
        region = expected_by_id.get(item.region_id)
        if region is None or response_counts[item.region_id] != 1:
            continue
        spans = source_spans_for_region(region)
        expected_span_ids = {span.id for span in spans}
        coverage: Counter[str] = Counter()
        for segment in item.segments:
            if not segment.text.strip():
                add_region_error(item.region_id, f"empty_segment:{item.region_id}")
            for span_id in segment.source_span_ids:
                if span_id not in expected_span_ids:
                    add_region_error(
                        item.region_id,
                        f"unknown_span:{item.region_id}:{span_id}",
                    )
                coverage[span_id] += 1
        for span_id in sorted(expected_span_ids):
            if coverage[span_id] != 1:
                add_region_error(
                    item.region_id,
                    f"span_coverage:{item.region_id}:{span_id}:{coverage[span_id]}",
                )

        full = normalize_semantic_text(item.full_translation)
        joined = normalize_semantic_text(" ".join(segment.text for segment in item.segments))
        if not full:
            add_region_error(item.region_id, f"empty_translation:{item.region_id}")
        if joined != full:
            add_region_error(item.region_id, f"segment_join_mismatch:{item.region_id}")

        source_text = _source_text_for_region(region)
        for required in chapter_context.required_locked_targets(source_text):
            if not _contains_locked_target(item.full_translation, required):
                add_region_error(
                    item.region_id,
                    f"locked_term_missing:{item.region_id}:{required}",
                )

        # Garbled OCR yields numbers and negators that were never on the page,
        # so comparing a faithful translation against it only produces noise.
        # A missing or zero score means "not measured", not "bad": only a
        # positive score below the bar downgrades these checks.
        source_confidence = float(getattr(region, "confidence", 0.0) or 0.0)
        semantic_source_trusted = (
            source_confidence <= 0.0
            or source_confidence >= SEMANTIC_CHECK_MIN_CONFIDENCE
        )

        source_numbers = _number_tokens(source_text) if semantic_source_trusted else {}
        translated_numbers = _number_tokens(item.full_translation)
        for number, count in source_numbers.items():
            if translated_numbers[number] < count:
                add_region_error(
                    item.region_id,
                    f"number_missing:{item.region_id}:{number}",
                )

        source_symbols = _decorative_symbol_tokens(source_text)
        translated_symbols = _decorative_symbol_tokens(item.full_translation)
        for symbol in sorted(set(source_symbols) | set(translated_symbols)):
            expected_count = source_symbols[symbol]
            actual_count = translated_symbols[symbol]
            if actual_count != expected_count:
                add_region_error(
                    item.region_id,
                    (
                        f"decorative_symbol_mismatch:{item.region_id}:{symbol}:"
                        f"{expected_count}:{actual_count}"
                    ),
                )

        if (
            semantic_source_trusted
            and _has_source_negation(source_text, chapter_context.source_language)
            and not _has_target_negation(item.full_translation, language)
        ):
            add_region_error(item.region_id, f"negation_missing:{item.region_id}")

    if fatal_errors:
        for region_id in expected_by_id:
            for error in fatal_errors:
                if error not in region_errors.setdefault(region_id, []):
                    region_errors[region_id].append(error)

    normalized_region_errors = {
        region_id: tuple(dict.fromkeys(values))
        for region_id, values in region_errors.items()
        if values
    }
    response_by_id = {
        item.region_id: item
        for item in translations
        if response_counts[item.region_id] == 1
    }
    accepted = {
        region_id: response_by_id[region_id]
        for region_id in expected_by_id
        if region_id in response_by_id
        and region_id not in normalized_region_errors
        and not fatal_errors
    }
    soft_accepted = {
        region_id: response_by_id[region_id]
        for region_id, region_error_list in normalized_region_errors.items()
        if region_id in response_by_id
        and not fatal_errors
        and all(
            error.startswith(_SOFT_VALIDATION_ERROR_PREFIXES)
            for error in region_error_list
        )
    }
    normalized_errors = tuple(dict.fromkeys(errors))
    return StructuredValidationResult(
        valid=not normalized_errors,
        errors=normalized_errors,
        accepted=accepted,
        soft_accepted=soft_accepted,
        region_errors=normalized_region_errors,
        global_errors=tuple(dict.fromkeys(global_errors)),
        fatal_errors=tuple(dict.fromkeys(fatal_errors)),
    )


def _canonicalize_prompt_payload(value: Any) -> Any:
    """Canonicalize source ornaments everywhere a context payload can carry text."""

    if isinstance(value, str):
        return canonicalize_decorative_symbols(value)
    if isinstance(value, Mapping):
        return {
            key: _canonicalize_prompt_payload(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_canonicalize_prompt_payload(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_canonicalize_prompt_payload(item) for item in value)
    return value


def _current_translation_payload(regions: Iterable[Region]) -> list[dict[str, Any]]:
    return [
        {
            "id": region.id,
            "type": region.type,
            "source_spans": [
                _canonicalize_prompt_payload(span.to_dict())
                for span in source_spans_for_region(region)
            ],
        }
        for region in regions
    ]


def _build_structured_region_user_message(
    metadata: PageMetadata,
    target_lang: str,
    chapter_context: ChapterContext,
    *,
    previous_page: PageMetadata | None = None,
    next_page: PageMetadata | None = None,
    chapter_pages: Sequence[PageMetadata] | None = None,
    scene_persona_enabled: bool = True,
    rolling_state_enabled: bool = True,
    current_regions: Sequence[Region] | None = None,
    already_accepted_region_ids: Sequence[str] = (),
    validation_errors_by_region: Mapping[str, Sequence[str]] | None = None,
) -> str:
    target_lang = canonical_target_language(target_lang)
    target = get_target_language(target_lang)
    selected_regions = (
        list(current_regions)
        if current_regions is not None
        else _translation_text_regions(metadata)
    )
    scene_window = (
        scene_context_window_payload(chapter_context, chapter_pages, metadata)
        if scene_persona_enabled and chapter_pages
        else None
    )
    if scene_window and not rolling_state_enabled:
        for scene in scene_window.get("scenes", []):
            scene["rolling_state"] = None
    payload = {
        "target_language": target_lang,
        "target_language_name": target.prompt_name,
        "chapter_context": chapter_context.prompt_payload(),
        "text_context_window": scene_window or context_window_payload(previous_page, metadata, next_page),
        "current_page_id": metadata.page_id,
        "current_page_regions": _current_translation_payload(selected_regions),
    }
    if already_accepted_region_ids:
        payload["already_accepted_region_ids"] = list(already_accepted_region_ids)
    if validation_errors_by_region:
        payload["validation_errors_by_region"] = {
            region_id: list(errors)
            for region_id, errors in validation_errors_by_region.items()
        }
    if scene_window and rolling_state_enabled:
        payload["request_state_updates"] = True
    payload = _canonicalize_prompt_payload(payload)
    return (
        "Translate only current_page_regions. All context source text is context only; "
        "never return an ID outside current_page_regions. Preserve every locked name, number, "
        "negation, and each canonical ornamental symbol ☆ or ♡ exactly. Return JSON only as "
        "{\"translations\":[{\"id\":str,"
        "\"full_translation\":str,\"segments\":[{\"text\":str,"
        "\"source_span_ids\":[str]}]}]}. Every current Region must occur exactly once and every "
        "source span ID must be covered exactly once. Concatenated segment text must equal "
        "full_translation after whitespace/punctuation normalization. Do not translate or emit SFX. "
        "When request_state_updates is true, optionally include state_updates with scene_id, summary "
        "(at most 3 sentences), participants, active_speaker, mood, and open_references.\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )


def _build_structured_repair_message(
    original_prompt: str,
    invalid_response: str,
    errors: Sequence[str],
) -> str:
    return (
        "Repair the invalid JSON response exactly once. Return the required JSON object only. "
        "Correct every validation error and retain the requested meaning.\n"
        f"VALIDATION_ERRORS: {json.dumps(list(errors), ensure_ascii=False)}\n"
        f"INVALID_RESPONSE: {invalid_response}\n\n"
        f"ORIGINAL_REQUEST:\n{original_prompt}"
    )


def structured_region_cache_key(
    metadata: PageMetadata,
    target_lang: str,
    provider: str,
    model: str,
    style: str,
    base_url: str,
    chapter_context: ChapterContext,
    *,
    previous_page: PageMetadata | None = None,
    next_page: PageMetadata | None = None,
    chapter_pages: Sequence[PageMetadata] | None = None,
    scene_persona_enabled: bool = True,
    rolling_state_enabled: bool = True,
    semantic_qa_mode: str = "off",
    semantic_qa_sample_rate: float = 0.05,
    semantic_qa_fail_closed: bool = True,
    candidate_regions: Sequence[Region] | None = None,
) -> str:
    scene_digest = (
        scene_context_window_hash(chapter_context, chapter_pages, metadata)
        if scene_persona_enabled and chapter_pages
        else None
    )
    window_digest = scene_digest or context_window_hash(previous_page, metadata, next_page)
    cache_context_hash = chapter_context.lexicon_hash if scene_digest else chapter_context.context_hash
    if scene_digest:
        cache_context_hash = hashlib.sha256(
            f"{cache_context_hash}:{chapter_context.persona_version}:{chapter_context.scene_version}".encode("utf-8")
        ).hexdigest()
    cache_context_hash = hashlib.sha256(
        f"{cache_context_hash}:qa={semantic_qa_mode}:{semantic_qa_sample_rate:.4f}:{int(semantic_qa_fail_closed)}:{SEMANTIC_QA_PROMPT_VERSION}".encode("utf-8")
    ).hexdigest()
    stable_regions = (
        list(candidate_regions)
        if candidate_regions is not None
        else translation_source_regions(metadata)
    )
    return _region_cache_key(
        metadata,
        target_lang,
        provider,
        model,
        style,
        base_url,
        chapter_context_hash=cache_context_hash,
        glossary_version=chapter_context.glossary_version,
        context_window_digest=window_digest,
        candidate_regions=stable_regions,
    ).replace("regions:", "structured-regions:", 1)


# ──────────────────────────────────────────────
# Provider backends
# ──────────────────────────────────────────────

_sdk_client_lock = threading.Lock()
_sdk_clients: dict[tuple[Any, ...], Any] = {}


def _get_sdk_client(key: tuple[Any, ...], factory: Callable[[], Any]) -> Any:
    with _sdk_client_lock:
        client = _sdk_clients.get(key)
        if client is None:
            client = factory()
            _sdk_clients[key] = client
        return client


def _call_anthropic(bubbles: list[BubbleBox], style: str,
                    api_key: str, model: str, *, target_lang: str = "vi",
                    source_lang: str = "") -> dict[int, str]:
    import anthropic as _anthropic
    client_cls = _anthropic.Anthropic
    client = _get_sdk_client(
        ("anthropic", client_cls, api_key, ""),
        lambda: client_cls(api_key=api_key),
    )
    system_prompt = build_style_prompt(style, target_lang, source_lang)
    response = client.messages.create(
        model=model,
        max_tokens=2048,
        system=system_prompt,
        messages=[{"role": "user", "content": _build_user_message(bubbles, target_lang)}],
    )
    usage = getattr(response, "usage", None)
    if usage is not None:
        record_usage(
            "anthropic",
            model,
            getattr(usage, "input_tokens", 0) or 0,
            getattr(usage, "output_tokens", 0) or 0,
        )
    return _parse_response(response.content[0].text)


def _google_text(prompt: str, system_instruction: str, api_key: str, model: str) -> str:
    """Return one Gemini completion constrained to JSON.

    ``response_mime_type`` is what keeps unescaped quotes out of the payload;
    without it the model is free to emit prose that breaks ``json.loads``.
    """

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise ImportError(
            "google-genai chưa được cài. Chạy: pip install google-genai"
        ) from exc
    # Keep a local ref: GC on a temporary Client closes its httpx transport
    # mid-request ("Cannot send a request, as the client has been closed.")
    client_cls = genai.Client
    client = _get_sdk_client(
        ("google", client_cls, api_key, ""),
        lambda: client_cls(api_key=api_key),
    )
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
        ),
    )
    meta = getattr(response, "usage_metadata", None)
    if meta is not None:
        record_usage(
            "google",
            model,
            getattr(meta, "prompt_token_count", 0) or 0,
            getattr(meta, "candidates_token_count", 0) or 0,
        )
    return str(response.text)


def _call_google(bubbles: list[BubbleBox], style: str,
                 api_key: str, model: str, *, target_lang: str = "vi",
                 source_lang: str = "") -> dict[int, str]:
    return _parse_response(
        _google_text(
            _build_user_message(bubbles, target_lang),
            build_style_prompt(style, target_lang, source_lang),
            api_key,
            model,
        )
    )


def _call_openai_compat(bubbles: list[BubbleBox], style: str,
                        api_key: str, model: str, base_url: str, *,
                        target_lang: str = "vi", source_lang: str = "") -> dict[int, str]:
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError(
            "openai chưa được cài. Chạy: pip install openai"
        )
    resolved_base_url = base_url or None
    client = _get_sdk_client(
        ("openai", OpenAI, api_key, resolved_base_url or ""),
        lambda: OpenAI(api_key=api_key, base_url=resolved_base_url),
    )
    response = client.chat.completions.create(
        model=model,
        max_tokens=2048,
        messages=[
            {"role": "system", "content": build_style_prompt(style, target_lang, source_lang)},
            {"role": "user", "content": _build_user_message(bubbles, target_lang)},
        ],
    )
    usage = getattr(response, "usage", None)
    if usage is not None:
        record_usage(
            "openai",
            model,
            getattr(usage, "prompt_tokens", 0) or 0,
            getattr(usage, "completion_tokens", 0) or 0,
        )
    return _parse_response(response.choices[0].message.content or "")


def _call_anthropic_regions(
    regions: list[Region],
    target_lang: str,
    style: str,
    api_key: str,
    model: str,
    *,
    source_lang: str = "",
) -> dict[str, str]:
    import anthropic as _anthropic
    client_cls = _anthropic.Anthropic
    client = _get_sdk_client(
        ("anthropic", client_cls, api_key, ""),
        lambda: client_cls(api_key=api_key),
    )
    system_prompt = build_style_prompt(style, target_lang, source_lang)
    response = client.messages.create(
        model=model,
        max_tokens=2048,
        system=system_prompt,
        messages=[{"role": "user", "content": _build_region_user_message(regions, target_lang)}],
    )
    usage = getattr(response, "usage", None)
    if usage is not None:
        record_usage(
            "anthropic",
            model,
            getattr(usage, "input_tokens", 0) or 0,
            getattr(usage, "output_tokens", 0) or 0,
        )
    return _parse_region_response(response.content[0].text)


def _call_google_regions(
    regions: list[Region],
    target_lang: str,
    style: str,
    api_key: str,
    model: str,
    *,
    source_lang: str = "",
) -> dict[str, str]:
    return _parse_region_response(
        _google_text(
            _build_region_user_message(regions, target_lang),
            build_style_prompt(style, target_lang, source_lang),
            api_key,
            model,
        )
    )


def _call_openai_compat_regions(
    regions: list[Region],
    target_lang: str,
    style: str,
    api_key: str,
    model: str,
    base_url: str,
    *,
    source_lang: str = "",
) -> dict[str, str]:
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError(
            "openai chưa được cài. Chạy: pip install openai"
        )
    resolved_base_url = base_url or None
    client = _get_sdk_client(
        ("openai", OpenAI, api_key, resolved_base_url or ""),
        lambda: OpenAI(api_key=api_key, base_url=resolved_base_url),
    )
    response = client.chat.completions.create(
        model=model,
        max_tokens=2048,
        messages=[
            {
                "role": "system",
                "content": build_style_prompt(style, target_lang, source_lang),
            },
            {"role": "user", "content": _build_region_user_message(regions, target_lang)},
        ],
    )
    usage = getattr(response, "usage", None)
    if usage is not None:
        record_usage(
            "openai",
            model,
            getattr(usage, "prompt_tokens", 0) or 0,
            getattr(usage, "completion_tokens", 0) or 0,
        )
    return _parse_region_response(response.choices[0].message.content or "")


def _call_anthropic_structured_raw(
    prompt: str,
    style: str,
    api_key: str,
    model: str,
    *,
    source_lang: str = "",
    target_lang: str = "vi",
) -> str:
    import anthropic as _anthropic

    client_cls = _anthropic.Anthropic
    client = _get_sdk_client(
        ("anthropic", client_cls, api_key, ""),
        lambda: client_cls(api_key=api_key),
    )
    response = client.messages.create(
        model=model,
        max_tokens=4096,
        system=build_style_prompt(style, target_lang, source_lang),
        messages=[{"role": "user", "content": prompt}],
    )
    usage = getattr(response, "usage", None)
    if usage is not None:
        record_usage(
            "anthropic",
            model,
            getattr(usage, "input_tokens", 0) or 0,
            getattr(usage, "output_tokens", 0) or 0,
        )
    return str(response.content[0].text)


def _call_google_structured_raw(
    prompt: str,
    style: str,
    api_key: str,
    model: str,
    *,
    source_lang: str = "",
    target_lang: str = "vi",
) -> str:
    return _google_text(
        prompt,
        build_style_prompt(style, target_lang, source_lang),
        api_key,
        model,
    )


def _call_openai_structured_raw(
    prompt: str,
    style: str,
    api_key: str,
    model: str,
    base_url: str,
    *,
    source_lang: str = "",
    target_lang: str = "vi",
) -> str:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("openai chưa được cài. Chạy: pip install openai") from exc
    resolved_base_url = base_url or None
    client = _get_sdk_client(
        ("openai", OpenAI, api_key, resolved_base_url or ""),
        lambda: OpenAI(api_key=api_key, base_url=resolved_base_url),
    )
    response = client.chat.completions.create(
        model=model,
        max_tokens=4096,
        messages=[
            {
                "role": "system",
                "content": build_style_prompt(style, target_lang, source_lang),
            },
            {"role": "user", "content": prompt},
        ],
    )
    usage = getattr(response, "usage", None)
    if usage is not None:
        record_usage(
            "openai",
            model,
            getattr(usage, "prompt_tokens", 0) or 0,
            getattr(usage, "completion_tokens", 0) or 0,
        )
    return str(response.choices[0].message.content or "")


def _resolve_structured_backend(
    provider: str,
    api_key: str,
    model: str,
    base_url: str,
) -> tuple[str, str, str, str]:
    resolved_provider = provider.lower().strip()
    if resolved_provider not in ("anthropic", "google", "openai"):
        raise ValueError(
            f"Provider không hợp lệ: {resolved_provider!r}. Chọn: anthropic, google, openai"
        )
    saved = _cfg.get_provider_cfg(resolved_provider)
    resolved_key = api_key.strip() or _cfg.resolve_api_key(resolved_provider)
    if not resolved_key:
        raise ValueError(
            f"Chưa có API key cho provider '{resolved_provider}'. "
            "Vào tab Cài đặt để nhập và lưu."
        )
    defaults = {
        "anthropic": "claude-sonnet-4-20250514",
        "google": "gemini-2.0-flash",
        "openai": "gpt-4o-mini",
    }
    resolved_model = model.strip() or saved.get("default_model", "") or defaults[resolved_provider]
    resolved_base_url = base_url.strip() or saved.get("base_url", "")
    return resolved_provider, resolved_key, resolved_model, resolved_base_url


def _structured_provider_requester(
    provider: str,
    style: str,
    api_key: str,
    model: str,
    base_url: str,
    *,
    source_lang: str = "",
    target_lang: str = "vi",
) -> Callable[[str], str]:
    if provider == "anthropic":
        return lambda prompt: _call_anthropic_structured_raw(
            prompt,
            style,
            api_key,
            model,
            source_lang=source_lang,
            target_lang=target_lang,
        )
    if provider == "google":
        return lambda prompt: _call_google_structured_raw(
            prompt,
            style,
            api_key,
            model,
            source_lang=source_lang,
            target_lang=target_lang,
        )
    return lambda prompt: _call_openai_structured_raw(
        prompt,
        style,
        api_key,
        model,
        base_url,
        source_lang=source_lang,
        target_lang=target_lang,
    )


def create_structured_text_requester(
    provider: str = "anthropic",
    style: str = "scanlation",
    *,
    api_key: str = "",
    model: str = "",
    base_url: str = "",
    source_lang: str = "",
    target_lang: str = "vi",
) -> Callable[[str], str]:
    """Create the text-only requester shared by context and page passes."""
    if style not in STYLE_PROMPTS:
        style = "scanlation"
    resolved_provider, resolved_key, resolved_model, resolved_base_url = _resolve_structured_backend(
        provider, api_key, model, base_url
    )
    return _structured_provider_requester(
        resolved_provider,
        style,
        resolved_key,
        resolved_model,
        resolved_base_url,
        source_lang=source_lang,
        target_lang=canonical_target_language(target_lang),
    )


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
    target_lang: str = "vi",
    source_lang: str = "",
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
    dict mapping bubble id → translated target-language text
    """
    if not bubbles:
        return {}

    resolved_target = canonical_target_language(target_lang)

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
    cache_key = _cache_key(image_path, _provider, _model, style, resolved_target)
    cached = _cache_get(cache_key)
    if cached:
        logger.info("Translation cache hit for %s", Path(image_path).name)
        return {int(k): v for k, v in cached.items()}

    logger.info("Translating %d bubbles via %s/%s (%s style) …",
                len(bubbles), _provider, _model, style)

    if _provider == "anthropic":
        result = (
            _call_anthropic(bubbles, style, _key, _model)
            if resolved_target == "vi" and not source_lang
            else _call_anthropic(
                bubbles,
                style,
                _key,
                _model,
                target_lang=resolved_target,
                source_lang=source_lang,
            )
        )
    elif _provider == "google":
        result = (
            _call_google(bubbles, style, _key, _model)
            if resolved_target == "vi" and not source_lang
            else _call_google(
                bubbles,
                style,
                _key,
                _model,
                target_lang=resolved_target,
                source_lang=source_lang,
            )
        )
    else:
        result = (
            _call_openai_compat(bubbles, style, _key, _model, _base_url)
            if resolved_target == "vi" and not source_lang
            else _call_openai_compat(
                bubbles,
                style,
                _key,
                _model,
                _base_url,
                target_lang=resolved_target,
                source_lang=source_lang,
            )
        )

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
    source_lang: str = "",
) -> dict[str, str]:
    """Translate text regions on a metadata page."""
    target_lang = canonical_target_language(target_lang)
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
        result = (
            _call_anthropic_regions(regions, target_lang, style, _key, _model)
            if not source_lang
            else _call_anthropic_regions(
                regions,
                target_lang,
                style,
                _key,
                _model,
                source_lang=source_lang,
            )
        )
    elif _provider == "google":
        result = (
            _call_google_regions(regions, target_lang, style, _key, _model)
            if not source_lang
            else _call_google_regions(
                regions,
                target_lang,
                style,
                _key,
                _model,
                source_lang=source_lang,
            )
        )
    else:
        result = (
            _call_openai_compat_regions(
                regions, target_lang, style, _key, _model, _base_url
            )
            if not source_lang
            else _call_openai_compat_regions(
                regions,
                target_lang,
                style,
                _key,
                _model,
                _base_url,
                source_lang=source_lang,
            )
        )

    if result:
        _cache_set(cache_key, result)

    return result


def _mark_translation_preserved(region: Region, reason: str) -> None:
    render = dict(region.render or {})
    render.update({"status": "preserved", "reject_reason": reason})
    region.render = render


def _invalid_structured_outcome(
    regions: Sequence[Region],
    target_lang: str,
    errors: Sequence[str],
    attempts: int,
    *,
    stage: Literal["initial", "repair", "compact_rewrite"] | None = None,
    provider: str = "",
    model: str = "",
    mutate_regions: bool = True,
) -> StructuredTranslationOutcome:
    normalized_errors = tuple(dict.fromkeys(str(error) for error in errors))
    resolved_stage = stage or ("repair" if attempts >= 2 else "initial")
    preserve_source: dict[str, str] = {}
    region_results: dict[str, StructuredRegionResult] = {}
    for region in regions:
        preserve_source[region.id] = _source_text_for_region(region)
        region_results[region.id] = StructuredRegionResult(
            region_id=region.id,
            status="translation_invalid",
            errors=normalized_errors,
            stage=resolved_stage,
            attempts=attempts,
        )
        if mutate_regions:
            region.translations.pop(target_lang, None)
            if hasattr(region, "translation_segments"):
                region.translation_segments.pop(target_lang, None)
            _mark_translation_preserved(region, "translation_invalid")
            region.add_review_reason("translation_invalid")
        if mutate_regions and hasattr(region, "translation_diagnostics"):
            region.translation_diagnostics[target_lang] = {
                "status": "translation_invalid",
                "stage": resolved_stage,
                "cache_hit": False,
                "attempts": attempts,
                "errors": list(normalized_errors),
                "provider": provider,
                "model": model,
            }
    return StructuredTranslationOutcome(
        status="translation_invalid",
        errors=normalized_errors,
        attempts=attempts,
        preserve_source=preserve_source,
        region_results=region_results,
        provider=provider,
        model=model,
    )


def _valid_structured_outcome(
    translations: Sequence[StructuredRegionTranslation],
    *,
    attempts: int,
    cache_hit: bool = False,
    stage: Literal["cache", "initial", "repair", "compact_rewrite"] | None = None,
    provider: str = "",
    model: str = "",
) -> StructuredTranslationOutcome:
    structured = {item.region_id: item for item in translations}
    resolved_stage = stage or (
        "cache" if cache_hit else "repair" if attempts >= 2 else "initial"
    )
    return StructuredTranslationOutcome(
        status="ok",
        translations={
            region_id: item.full_translation.strip()
            for region_id, item in structured.items()
        },
        structured=structured,
        attempts=attempts,
        cache_hit=cache_hit,
        region_results={
            region_id: StructuredRegionResult(
                region_id=region_id,
                status="translated",
                stage=resolved_stage,
                cache_hit=cache_hit,
                attempts=(
                    0
                    if cache_hit or resolved_stage == "cache"
                    else min(attempts, 1)
                    if resolved_stage == "initial"
                    else attempts
                ),
            )
            for region_id in structured
        },
        provider=provider,
        model=model,
    )


def apply_structured_outcome(
    metadata: PageMetadata,
    outcome: StructuredTranslationOutcome,
    target_lang: str = "vi",
    *,
    clear_invalid: bool = True,
) -> int:
    """Persist accepted and failed per-Region outcomes without page-level poisoning."""
    by_id = {region.id: region for region in metadata.regions}
    unknown = sorted(
        (set(outcome.structured) | set(outcome.region_results)) - set(by_id)
    )
    if unknown:
        raise ValueError(f"Structured outcome contains unknown Region ids: {unknown}")

    try:
        from pipeline.models import TranslationSegment as ModelTranslationSegment
    except ImportError:  # pragma: no cover - compatibility with pre-P3 metadata
        ModelTranslationSegment = None  # type: ignore[assignment,misc]

    for region_id, item in outcome.structured.items():
        region = by_id[region_id]
        if region.translations.get(target_lang) != item.full_translation.strip():
            revoke_review_approval(region, target_lang)
        region.translations[target_lang] = item.full_translation.strip()
        if (
            (region.render or {}).get("status") == "preserved"
            and (region.render or {}).get("reject_reason") == "translation_invalid"
        ):
            render = dict(region.render)
            render.pop("status", None)
            render.pop("reject_reason", None)
            region.render = render
        if hasattr(region, "translation_segments"):
            if ModelTranslationSegment is None:
                persisted_segments: list[Any] = [segment.to_dict() for segment in item.segments]
            else:
                persisted_segments = [
                    ModelTranslationSegment(
                        id=segment.id,
                        text=segment.text,
                        source_span_ids=segment.source_span_ids,
                    )
                    for segment in item.segments
                ]
            region.translation_segments[target_lang] = persisted_segments
        result = outcome.region_results.get(
            region_id,
            StructuredRegionResult(
                region_id=region_id,
                status="translated",
                attempts=outcome.attempts,
            ),
        )
        soft_errors = [
            str(error)
            for error in result.errors
            if str(error).startswith(_SOFT_VALIDATION_ERROR_PREFIXES)
        ]
        if hasattr(region, "translation_diagnostics"):
            region.translation_diagnostics[target_lang] = {
                "status": "translated",
                "stage": result.stage,
                "cache_hit": result.cache_hit,
                "attempts": result.attempts,
                "errors": soft_errors,
                "provider": outcome.provider,
                "model": outcome.model,
            }
            if region_id in outcome.qa_results:
                region.translation_diagnostics[target_lang]["semantic_qa"] = dict(
                    outcome.qa_results[region_id]
                )
        if soft_errors:
            region.add_review_reason("translation_unverified")
        elif hasattr(region, "remove_review_reason"):
            region.remove_review_reason("translation_unverified")
        _sync_translation_invalid_review_reason(region)

    for region_id, result in outcome.region_results.items():
        if result.status != "translation_invalid":
            continue
        if not clear_invalid:
            continue
        region = by_id[region_id]
        region.translations.pop(target_lang, None)
        if hasattr(region, "translation_segments"):
            region.translation_segments.pop(target_lang, None)
        _mark_translation_preserved(region, "translation_invalid")
        if hasattr(region, "translation_diagnostics"):
            region.translation_diagnostics[target_lang] = {
                "status": "translation_invalid",
                "stage": result.stage,
                "cache_hit": result.cache_hit,
                "attempts": result.attempts,
                "errors": list(result.errors),
                "provider": outcome.provider,
                "model": outcome.model,
            }
            _sync_translation_invalid_review_reason(region)
        else:  # pragma: no cover - compatibility with pre-diagnostic adapters
            region.add_review_reason("translation_invalid")
    return len(outcome.structured)


def _parse_and_validate_structured(
    raw: str | Mapping[str, Any] | Sequence[Any],
    regions: Sequence[Region],
    chapter_context: ChapterContext,
    target_lang: str,
) -> tuple[tuple[StructuredRegionTranslation, ...], StructuredValidationResult]:
    try:
        parsed = _parse_structured_region_response(raw)
    except StructuredResponseError as exc:
        return (), StructuredValidationResult(False, (f"schema_error:{exc}",))
    return parsed, validate_structured_translations(
        regions,
        parsed,
        chapter_context,
        target_lang=target_lang,
    )


def _parse_and_validate_structured_tolerant(
    raw: str | Mapping[str, Any] | Sequence[Any],
    regions: Sequence[Region],
    chapter_context: ChapterContext,
    target_lang: str,
) -> tuple[tuple[StructuredRegionTranslation, ...], StructuredValidationResult]:
    parsed, parse_region_errors, parse_global_errors = (
        _parse_structured_region_response_tolerant(raw)
    )
    validation = validate_structured_translations(
        regions,
        parsed,
        chapter_context,
        target_lang=target_lang,
    )
    expected_ids = {region.id for region in regions}
    region_errors = {
        region_id: list(errors)
        for region_id, errors in validation.region_errors.items()
    }
    global_errors = list(validation.global_errors)
    all_errors = list(validation.errors)
    accepted = dict(validation.accepted)
    soft_accepted = dict(validation.soft_accepted)

    for region_id, errors in parse_region_errors.items():
        all_errors.extend(errors)
        if region_id not in expected_ids:
            global_errors.extend(errors)
            continue
        region_errors.setdefault(region_id, []).extend(errors)
        accepted.pop(region_id, None)
        soft_accepted.pop(region_id, None)

    top_level_failure = bool(parse_global_errors) and not parsed and any(
        not error.startswith("schema_error:entry:")
        for error in parse_global_errors
    )
    all_errors.extend(parse_global_errors)
    global_errors.extend(parse_global_errors)
    if top_level_failure:
        for region_id in expected_ids:
            region_errors.setdefault(region_id, []).extend(parse_global_errors)
            accepted.pop(region_id, None)
            soft_accepted.pop(region_id, None)

    normalized_errors = tuple(dict.fromkeys(all_errors))
    return parsed, StructuredValidationResult(
        valid=not normalized_errors,
        errors=normalized_errors,
        accepted=accepted,
        region_errors={
            region_id: tuple(dict.fromkeys(errors))
            for region_id, errors in region_errors.items()
            if errors
        },
        global_errors=tuple(dict.fromkeys(global_errors)),
        fatal_errors=validation.fatal_errors,
        soft_accepted={} if validation.fatal_errors else soft_accepted,
    )


def _salvaged_structured_outcome(
    regions: Sequence[Region],
    accepted: Mapping[str, StructuredRegionTranslation],
    region_errors: Mapping[str, Sequence[str]],
    stages: Mapping[str, str],
    target_lang: str,
    *,
    attempts: int,
    warnings: Sequence[str] = (),
    provider: str = "",
    model: str = "",
    mutate_failed_regions: bool = True,
    soft_accepted: Mapping[str, StructuredRegionTranslation] | None = None,
) -> StructuredTranslationOutcome:
    expected_by_id = {region.id: region for region in regions}
    structured = {
        region_id: item
        for region_id, item in accepted.items()
        if region_id in expected_by_id
    }
    # Semantic heuristics can only flag a translation as suspicious, never prove
    # it wrong.  Keeping the text and flagging it for review loses less than
    # falling back to untranslated source pixels.
    soft_ids = {
        region_id
        for region_id in (soft_accepted or {})
        if region_id in expected_by_id and region_id not in structured
    }
    for region_id in soft_ids:
        structured[region_id] = (soft_accepted or {})[region_id]
    failed_ids = [
        region_id for region_id in expected_by_id if region_id not in structured
    ]
    if failed_ids and structured:
        status = "partial"
    elif failed_ids:
        status = "translation_invalid"
    else:
        status = "ok"

    results: dict[str, StructuredRegionResult] = {}
    preserve_source: dict[str, str] = {}
    flattened_errors: list[str] = []
    for region_id in structured:
        stage = str(stages.get(region_id, "initial"))
        soft_errors = (
            tuple(
                dict.fromkeys(
                    str(error)
                    for error in region_errors.get(region_id, ())
                    if str(error).startswith(_SOFT_VALIDATION_ERROR_PREFIXES)
                )
            )
            if region_id in soft_ids
            else ()
        )
        results[region_id] = StructuredRegionResult(
            region_id=region_id,
            status="translated",
            errors=soft_errors,
            stage=stage,  # type: ignore[arg-type]
            cache_hit=stage == "cache",
            attempts=(
                0
                if stage == "cache"
                else min(attempts, 1)
                if stage == "initial"
                else attempts
            ),
        )
        if soft_errors:
            flattened_errors.extend(soft_errors)
            if mutate_failed_regions:
                expected_by_id[region_id].add_review_reason(
                    "translation_unverified"
                )

    for region_id in failed_ids:
        region = expected_by_id[region_id]
        errors = tuple(
            dict.fromkeys(
                str(error)
                for error in region_errors.get(
                    region_id,
                    (f"missing_region:{region_id}",),
                )
            )
        )
        flattened_errors.extend(errors)
        stage = str(stages.get(region_id, "repair" if attempts >= 2 else "initial"))
        results[region_id] = StructuredRegionResult(
            region_id=region_id,
            status="translation_invalid",
            errors=errors,
            stage=stage,  # type: ignore[arg-type]
            attempts=(
                0
                if stage == "cache"
                else min(attempts, 1)
                if stage == "initial"
                else attempts
            ),
        )
        preserve_source[region_id] = _source_text_for_region(region)
        if mutate_failed_regions:
            region.translations.pop(target_lang, None)
            if hasattr(region, "translation_segments"):
                region.translation_segments.pop(target_lang, None)
            _mark_translation_preserved(region, "translation_invalid")
            region.add_review_reason("translation_invalid")
        if mutate_failed_regions and hasattr(region, "translation_diagnostics"):
            region.translation_diagnostics[target_lang] = {
                "status": "translation_invalid",
                "stage": stage,
                "cache_hit": False,
                "attempts": results[region_id].attempts,
                "errors": list(errors),
                "provider": provider,
                "model": model,
            }

    return StructuredTranslationOutcome(
        status=status,
        translations={
            region_id: item.full_translation.strip()
            for region_id, item in structured.items()
        },
        structured=structured,
        errors=tuple(dict.fromkeys(flattened_errors)),
        attempts=attempts,
        cache_hit=not failed_ids and bool(structured) and attempts == 0,
        preserve_source=preserve_source,
        region_results=results,
        warnings=tuple(dict.fromkeys(str(warning) for warning in warnings)),
        provider=provider,
        model=model,
    )


def translate_regions_structured(
    metadata: PageMetadata,
    chapter_context: ChapterContext,
    target_lang: str = "vi",
    style: str = "scanlation",
    *,
    previous_page: PageMetadata | None = None,
    next_page: PageMetadata | None = None,
    chapter_pages: Sequence[PageMetadata] | None = None,
    scene_persona_enabled: bool = True,
    rolling_state_enabled: bool = True,
    semantic_qa_mode: str = "off",
    semantic_qa_sample_rate: float = 0.05,
    semantic_qa_fail_closed: bool = True,
    provider: str = "anthropic",
    api_key: str = "",
    model: str = "",
    base_url: str = "",
    requester: Callable[[str], str] | None = None,
    use_cache: bool = True,
) -> StructuredTranslationOutcome:
    """Translate a page, salvaging valid Regions before one targeted repair."""
    target_lang = canonical_target_language(target_lang)
    source_regions = translation_source_regions(metadata)
    regions = translation_candidate_regions(metadata)
    metadata_integrity_errors = _metadata_integrity_errors(metadata.regions)
    if metadata_integrity_errors:
        return _invalid_structured_outcome(
            regions,
            target_lang,
            metadata_integrity_errors,
            attempts=0,
            stage="initial",
            provider=provider.lower().strip(),
            model=model.strip(),
        )
    if not regions:
        return StructuredTranslationOutcome(status="ok")
    if style not in STYLE_PROMPTS:
        logger.warning("Unknown style %r — falling back to scanlation", style)
        style = "scanlation"

    if requester is None:
        resolved_provider, resolved_key, resolved_model, resolved_base_url = _resolve_structured_backend(
            provider, api_key, model, base_url
        )
        request = _structured_provider_requester(
            resolved_provider,
            style,
            resolved_key,
            resolved_model,
            resolved_base_url,
            source_lang=chapter_context.source_language,
            target_lang=target_lang,
        )
    else:
        resolved_provider = provider.lower().strip()
        if resolved_provider not in ("anthropic", "google", "openai"):
            raise ValueError(
                f"Provider không hợp lệ: {resolved_provider!r}. Chọn: anthropic, google, openai"
            )
        resolved_model = model.strip() or "custom-requester"
        resolved_base_url = base_url.strip()
        request = requester

    cached_qa_results: dict[str, dict[str, Any]] = {}
    if semantic_qa_mode not in {"off", "risk_only", "all"}:
        semantic_qa_mode = "off"

    def finalize(outcome: StructuredTranslationOutcome) -> StructuredTranslationOutcome:
        finalized = _apply_semantic_qa(
            outcome,
            regions,
            chapter_context,
            target_lang,
            request,
            mode=semantic_qa_mode,
            sample_rate=semantic_qa_sample_rate,
            fail_closed=semantic_qa_fail_closed,
            cached_results=cached_qa_results,
        )
        if use_cache and finalized.structured:
            cache_payload = _structured_cache_payload(
                finalized.structured, source_region_ids
            )
            if cache_payload is not None and finalized.qa_results:
                cache_payload["semantic_qa"] = finalized.qa_results
                _cache_set(cache_key, cache_payload)
        return finalized

    cache_key = structured_region_cache_key(
        metadata,
        target_lang,
        resolved_provider,
        resolved_model,
        style,
        resolved_base_url,
        chapter_context,
        previous_page=previous_page,
        next_page=next_page,
        chapter_pages=chapter_pages,
        scene_persona_enabled=scene_persona_enabled,
        rolling_state_enabled=rolling_state_enabled,
        semantic_qa_mode=semantic_qa_mode,
        semantic_qa_sample_rate=semantic_qa_sample_rate,
        semantic_qa_fail_closed=semantic_qa_fail_closed,
        candidate_regions=source_regions,
    )
    source_region_ids = {region.id for region in source_regions}
    candidate_region_ids = {region.id for region in regions}
    cache_accepted: dict[str, StructuredRegionTranslation] = {}
    accepted: dict[str, StructuredRegionTranslation] = {}
    stages: dict[str, str] = {}
    warnings: list[str] = []
    if use_cache:
        cached = _cache_get(cache_key)
        if isinstance(cached, Mapping):
            raw_cached_qa = cached.get("semantic_qa")
            if isinstance(raw_cached_qa, Mapping):
                cached_qa_results = {
                    str(region_id): dict(result)
                    for region_id, result in raw_cached_qa.items()
                    if isinstance(result, Mapping)
                }
            schema = cached.get("schema")
            if schema == "structured-translation-v1":
                parsed, validation = _parse_and_validate_structured(
                    cached,
                    source_regions,
                    chapter_context,
                    target_lang,
                )
                if validation.valid:
                    logger.info("Structured translation cache hit for %s", metadata.page_id)
                    cache_accepted.update({item.region_id: item for item in parsed})
                else:
                    logger.warning(
                        "Ignoring invalid structured v1 cache entry for %s: %s",
                        metadata.page_id,
                        validation.errors,
                    )
            elif schema == "structured-translation-v2":
                _parsed, validation = _parse_and_validate_structured_tolerant(
                    cached,
                    source_regions,
                    chapter_context,
                    target_lang,
                )
                if validation.fatal_errors:
                    logger.warning(
                        "Ignoring structurally unsafe partial cache for %s: %s",
                        metadata.page_id,
                        validation.fatal_errors,
                    )
                else:
                    cache_accepted.update(validation.accepted)
                    warnings.extend(validation.global_errors)
            accepted.update(
                {
                    region_id: item
                    for region_id, item in cache_accepted.items()
                    if region_id in candidate_region_ids
                }
            )
            stages.update({region_id: "cache" for region_id in accepted})

    unresolved = [region for region in regions if region.id not in accepted]
    if not unresolved:
        outcome = _salvaged_structured_outcome(
            regions,
            accepted,
            {},
            stages,
            target_lang,
            attempts=0,
            warnings=warnings,
            provider=resolved_provider,
            model=resolved_model,
        )
        if use_cache:
            payload = _structured_cache_payload(cache_accepted, source_region_ids)
            if payload is not None:
                _cache_set(cache_key, payload)
        return finalize(outcome)

    prompt = _build_structured_region_user_message(
        metadata,
        target_lang,
        chapter_context,
        previous_page=previous_page,
        next_page=next_page,
        chapter_pages=chapter_pages,
        scene_persona_enabled=scene_persona_enabled,
        rolling_state_enabled=rolling_state_enabled,
        current_regions=unresolved,
        already_accepted_region_ids=tuple(accepted),
    )
    raw = request(prompt)
    state_updates = _parse_state_updates(raw) if rolling_state_enabled else ()
    _parsed, validation = _parse_and_validate_structured_tolerant(
        raw,
        unresolved,
        chapter_context,
        target_lang,
    )
    warnings.extend(validation.global_errors)
    accepted.update(validation.accepted)
    stages.update({region_id: "initial" for region_id in validation.accepted})
    # Soft (heuristic-only) results stay out of ``accepted`` so repair still gets
    # its shot at a clean translation, but are kept as a fallback so an exhausted
    # repair does not throw the text away.
    soft_pool = dict(validation.soft_accepted)

    if validation.fatal_errors:
        accepted.clear()
        fatal_region_errors = {
            region.id: validation.fatal_errors for region in regions
        }
        outcome = _salvaged_structured_outcome(
            regions,
            accepted,
            fatal_region_errors,
            {region.id: "initial" for region in regions},
            target_lang,
            attempts=1,
            warnings=warnings,
            provider=resolved_provider,
            model=resolved_model,
        )
        outcome.state_updates = state_updates
        return finalize(outcome)

    cache_accepted.update(validation.accepted)

    unresolved = [region for region in regions if region.id not in accepted]
    if not unresolved:
        outcome = _salvaged_structured_outcome(
            regions,
            accepted,
            {},
            stages,
            target_lang,
            attempts=1,
            warnings=warnings,
            provider=resolved_provider,
            model=resolved_model,
        )
        if use_cache:
            payload = _structured_cache_payload(cache_accepted, source_region_ids)
            if payload is not None:
                _cache_set(cache_key, payload)
        outcome.state_updates = state_updates
        return finalize(outcome)

    initial_errors = {
        region.id: validation.region_errors.get(
            region.id,
            (f"missing_region:{region.id}",),
        )
        for region in unresolved
    }
    repair_body = _build_structured_region_user_message(
        metadata,
        target_lang,
        chapter_context,
        previous_page=previous_page,
        next_page=next_page,
        chapter_pages=chapter_pages,
        scene_persona_enabled=scene_persona_enabled,
        rolling_state_enabled=rolling_state_enabled,
        current_regions=unresolved,
        already_accepted_region_ids=tuple(accepted),
        validation_errors_by_region=initial_errors,
    )
    repair_prompt = (
        "Repair only the unresolved current_page_regions exactly once. "
        "Do not return already accepted IDs.\n"
        f"VALIDATION_ERRORS: {json.dumps(initial_errors, ensure_ascii=False)}\n\n"
        + repair_body
    )
    with usage_scope(stage="repair"):
        repaired_raw = request(repair_prompt)
    _repaired, repaired_validation = _parse_and_validate_structured_tolerant(
        repaired_raw,
        unresolved,
        chapter_context,
        target_lang,
    )
    warnings.extend(repaired_validation.global_errors)
    accepted.update(repaired_validation.accepted)
    stages.update(
        {region_id: "repair" for region_id in repaired_validation.accepted}
    )
    repaired_ids = {region.id for region in unresolved}
    stages.update(
        {
            region_id: "repair"
            for region_id in repaired_ids
            if region_id not in accepted
        }
    )

    if repaired_validation.fatal_errors:
        accepted.clear()
        soft_pool.clear()
        final_errors = {
            region.id: repaired_validation.fatal_errors for region in regions
        }
        stages = {region.id: "repair" for region in regions}
    else:
        soft_pool.update(repaired_validation.soft_accepted)
        cache_accepted.update(repaired_validation.accepted)
        final_errors = {
            region.id: repaired_validation.region_errors.get(
                region.id,
                (f"missing_region:{region.id}",),
            )
            for region in regions
            if region.id not in accepted
        }

    outcome = _salvaged_structured_outcome(
        regions,
        accepted,
        final_errors,
        stages,
        target_lang,
        attempts=2,
        warnings=warnings,
        provider=resolved_provider,
        model=resolved_model,
        soft_accepted=soft_pool,
    )
    if use_cache:
        payload = _structured_cache_payload(cache_accepted, source_region_ids)
        if payload is not None:
            _cache_set(cache_key, payload)
    outcome.state_updates = state_updates
    return finalize(outcome)


def compact_rewrite_regions(
    regions: Sequence[Region],
    originals: Mapping[
        str, StructuredRegionTranslation | Mapping[str, Any]
    ],
    chapter_context: ChapterContext,
    target_lang: str = "vi",
    style: str = "scanlation",
    *,
    max_chars_by_region: Mapping[str, int | None] | None = None,
    provider: str = "anthropic",
    api_key: str = "",
    model: str = "",
    base_url: str = "",
    requester: Callable[[str], str] | None = None,
) -> StructuredTranslationOutcome:
    """Rewrite every failed-layout Region in one provider call.

    Compacting is a render optimization, not a new authoritative translation
    pass.  Invalid entries are therefore reported without mutating or clearing
    the already accepted original translations.
    """

    target_lang = canonical_target_language(target_lang)
    selected = list(regions)
    if not selected:
        return StructuredTranslationOutcome(status="ok")
    if style not in STYLE_PROMPTS:
        style = "scanlation"

    converted: dict[str, StructuredRegionTranslation] = {}
    input_errors: dict[str, tuple[str, ...]] = {}
    limits = dict(max_chars_by_region or {})
    for region in selected:
        raw_original = originals.get(region.id)
        if raw_original is None:
            input_errors[region.id] = ("compact_original_missing",)
            continue
        original = (
            raw_original
            if isinstance(raw_original, StructuredRegionTranslation)
            else StructuredRegionTranslation.from_dict(raw_original)
        )
        if original.region_id != region.id:
            input_errors[region.id] = ("compact_original_region_mismatch",)
            continue
        limit = limits.get(region.id)
        if limit is not None and limit < 1:
            raise ValueError("max_chars must be positive")
        converted[region.id] = original

    if input_errors:
        return _salvaged_structured_outcome(
            selected,
            {},
            input_errors,
            {region.id: "compact_rewrite" for region in selected},
            target_lang,
            attempts=0,
            provider=provider,
            model=model,
            mutate_failed_regions=False,
        )

    if requester is None:
        (
            resolved_provider,
            resolved_key,
            resolved_model,
            resolved_base_url,
        ) = _resolve_structured_backend(provider, api_key, model, base_url)
        request = _structured_provider_requester(
            resolved_provider,
            style,
            resolved_key,
            resolved_model,
            resolved_base_url,
            source_lang=chapter_context.source_language,
            target_lang=target_lang,
        )
    else:
        request = requester
        resolved_provider = provider
        resolved_model = model

    payload = {
        "target_language": target_lang,
        "chapter_context": chapter_context.prompt_payload(),
        "persona_by_region": {
            region.id: chapter_context.persona_payload_for_region(region.id)
            for region in selected
        },
        "regions": [
            {
                "region": _current_translation_payload([region])[0],
                "original_translation": converted[region.id].to_dict(),
                "maximum_characters": limits.get(region.id),
            }
            for region in selected
        ],
    }
    prompt = (
        "Rewrite every listed Region more compactly in exactly one batch attempt. "
        "Preserve meaning, locked names, every number, and every negation. Return the "
        "same structured JSON schema with each listed Region ID exactly once and cover "
        "each source span exactly once. Every rewritten translation must be shorter than "
        "its original and respect its maximum_characters value when present.\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )
    with usage_scope(stage="compact_rewrite"):
        raw = request(prompt)
    _parsed, validation = _parse_and_validate_structured_tolerant(
        raw,
        selected,
        chapter_context,
        target_lang,
    )
    accepted = dict(validation.accepted)
    region_errors: dict[str, list[str]] = {
        region_id: list(errors)
        for region_id, errors in validation.region_errors.items()
    }
    for region in selected:
        rewritten = accepted.get(region.id)
        if rewritten is None:
            region_errors.setdefault(
                region.id,
                [f"missing_region:{region.id}"],
            )
            continue
        new_length = len(normalize_semantic_text(rewritten.full_translation))
        old_length = len(
            normalize_semantic_text(converted[region.id].full_translation)
        )
        errors: list[str] = []
        if new_length >= old_length:
            errors.append(f"compact_not_shorter:{region.id}")
        limit = limits.get(region.id)
        if limit is not None and new_length > limit:
            errors.append(
                f"compact_too_long:{region.id}:{new_length}:{limit}"
            )
        if errors:
            accepted.pop(region.id, None)
            region_errors.setdefault(region.id, []).extend(errors)

    return _salvaged_structured_outcome(
        selected,
        accepted,
        region_errors,
        {region.id: "compact_rewrite" for region in selected},
        target_lang,
        attempts=1,
        warnings=validation.global_errors,
        provider=resolved_provider,
        model=resolved_model,
        mutate_failed_regions=False,
    )


def compact_rewrite_region(
    region: Region,
    original: StructuredRegionTranslation | Mapping[str, Any],
    chapter_context: ChapterContext,
    target_lang: str = "vi",
    style: str = "scanlation",
    *,
    max_chars: int | None = None,
    provider: str = "anthropic",
    api_key: str = "",
    model: str = "",
    base_url: str = "",
    requester: Callable[[str], str] | None = None,
) -> StructuredTranslationOutcome:
    """Backward-compatible one-Region wrapper around the batch compactor."""

    return compact_rewrite_regions(
        [region],
        {region.id: original},
        chapter_context,
        target_lang,
        style,
        max_chars_by_region={region.id: max_chars},
        provider=provider,
        api_key=api_key,
        model=model,
        base_url=base_url,
        requester=requester,
    )


def retranslate_single_region(
    metadata: PageMetadata,
    region_id: str,
    *,
    target_lang: str,
    style: str = "scanlation",
    provider: str = "anthropic",
    instruction: str = "",
    source_lang: str = "",
    request_fn=None,
) -> str:
    """Re-translate one Region with surrounding page context and optional instruction."""
    target_region = next(
        (region for region in metadata.regions if str(region.id) == str(region_id)),
        None,
    )
    if target_region is None:
        raise ValueError(f"Region not found: {region_id}")
    source_text = canonicalize_decorative_symbols((target_region.source_text or "").strip())
    if not source_text:
        raise ValueError("Region has no source text to translate")

    canonical_target = canonical_target_language(target_lang)
    target_info = get_target_language(canonical_target)
    current_translation = str(target_region.translations.get(canonical_target) or "").strip()
    surrounding = [
        {
            "id": str(region.id),
            "type": str(region.type),
            "source_text": canonicalize_decorative_symbols((region.source_text or "").strip()),
            "current_translation": str(region.translations.get(canonical_target) or "").strip(),
        }
        for region in metadata.regions
        if str(region.id) != str(region_id) and (region.source_text or "").strip()
    ]
    payload = {
        "page_id": metadata.page_id,
        "target_language": target_info.prompt_name,
        "target_region": {
            "id": str(target_region.id),
            "type": str(target_region.type),
            "source_text": source_text,
            "current_translation": current_translation,
        },
        "custom_instruction": (instruction or "").strip(),
        "surrounding_regions": surrounding[:16],
    }
    prompt = (
        f"Re-translate ONLY `target_region` into {target_info.prompt_name}. "
        "Use `surrounding_regions` strictly for tone, pronouns, and continuity. "
        "Follow `custom_instruction` carefully if non-empty. "
        'Return JSON only with shape: {"text": "<new translation>"}.\n\n'
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )
    requester = request_fn or create_structured_text_requester(
        provider,
        style,
        source_lang=source_lang,
        target_lang=canonical_target,
    )
    with usage_scope(stage="retranslate"):
        raw = str(requester(prompt) or "").strip()

    cleaned = raw
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
    if cleaned.endswith("```"):
        cleaned = cleaned.rsplit("```", 1)[0]
    cleaned = cleaned.strip()

    translated = ""
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            if "text" in parsed:
                translated = str(parsed["text"] or "")
            elif "translations" in parsed and isinstance(parsed["translations"], list) and parsed["translations"]:
                first = parsed["translations"][0]
                if isinstance(first, dict):
                    translated = str(first.get("text") or first.get("full_translation") or "")
        elif isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
            translated = str(parsed[0].get("text") or parsed[0].get("full_translation") or "")
    except ValueError:
        translated = cleaned

    translated = canonicalize_decorative_symbols(translated.strip())
    if not translated:
        raise ValueError("Model returned an empty translation")
    return translated
