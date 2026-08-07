"""Text-only chapter context primitives for structured manga translation.

The module deliberately contains no provider SDK or image handling.  Phase A
metadata is reduced to stable source-span records, then chunked for entity
extraction.  This keeps chapter context deterministic, easy to cache, and safe
to use from CPU-only tests and offline jobs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence
import unicodedata
import re


CONTEXT_SCHEMA_VERSION = 2
LEGACY_CONTEXT_SCHEMA_VERSION = 1
MAX_CONTEXT_PAGES = 8
MAX_CONTEXT_SOURCE_CHARS = 12_000
SCENE_CONTEXT_MAX_SOURCE_CHARS = 6_000
SPEAKER_CONFIDENCE_THRESHOLD = 0.75
TERM_DRIFT_SIMILARITY_THRESHOLD = 0.86


def _clean_text(value: Any) -> str:
    return unicodedata.normalize("NFC", str(value or "")).strip()


def _stable_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _strip_json_fence(raw: str) -> str:
    value = raw.strip()
    if value.startswith("```"):
        value = value.split("\n", 1)[-1]
    if value.endswith("```"):
        value = value.rsplit("```", 1)[0]
    return value.strip()


def _mapping_entries(
    value: Any,
    *,
    key_names: tuple[str, ...],
    value_names: tuple[str, ...],
) -> tuple[dict[str, str], set[str]]:
    """Read either a mapping or a list-of-objects vocabulary shape."""
    entries: dict[str, str] = {}
    locked: set[str] = set()
    if isinstance(value, Mapping):
        normalized_items: list[dict[str, Any]] = []
        for key, item in value.items():
            if isinstance(item, Mapping):
                record = dict(item)
                record.setdefault(key_names[0], key)
            else:
                record = {key_names[0]: key, value_names[0]: item}
            normalized_items.append(record)
        iterator = normalized_items
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        iterator = value
    else:
        return entries, locked

    for item in iterator:
        if not isinstance(item, Mapping):
            continue
        source = next((_clean_text(item.get(key)) for key in key_names if item.get(key) is not None), "")
        target = next((_clean_text(item.get(key)) for key in value_names if item.get(key) is not None), "")
        if not source or not target:
            continue
        entries[source] = target
        if bool(item.get("locked", False)):
            locked.add(source)
    return entries, locked


def _normalized_term(value: Any) -> str:
    """Comparison-only normalization; persisted text always retains its spelling."""
    normalized = unicodedata.normalize("NFKD", _clean_text(value)).casefold()
    normalized = "".join(
        char for char in normalized if not unicodedata.combining(char)
    )
    return re.sub(r"[^\w]+", "", normalized, flags=re.UNICODE)


def _jaro_winkler(left: str, right: str) -> float:
    """Small dependency-free matcher for transliteration drift candidates."""
    left, right = _normalized_term(left), _normalized_term(right)
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    match_distance = max(len(left), len(right)) // 2 - 1
    left_matches = [False] * len(left)
    right_matches = [False] * len(right)
    matches = 0
    for index, char in enumerate(left):
        start, end = max(0, index - match_distance), min(index + match_distance + 1, len(right))
        for other_index in range(start, end):
            if not right_matches[other_index] and char == right[other_index]:
                left_matches[index] = right_matches[other_index] = True
                matches += 1
                break
    if not matches:
        return 0.0
    left_chars = [char for index, char in enumerate(left) if left_matches[index]]
    right_chars = [char for index, char in enumerate(right) if right_matches[index]]
    transpositions = sum(a != b for a, b in zip(left_chars, right_chars)) / 2
    match_ratio = matches
    jaro = (
        match_ratio / len(left)
        + match_ratio / len(right)
        + (match_ratio - transpositions) / match_ratio
    ) / 3
    prefix = 0
    for left_char, right_char in zip(left, right):
        if left_char != right_char or prefix == 4:
            break
        prefix += 1
    return jaro + prefix * 0.1 * (1 - jaro)


def _stable_id(prefix: str, *parts: object) -> str:
    raw = "\u001f".join(_clean_text(part) for part in parts)
    return f"{prefix}_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:12]}"


@dataclass(frozen=True, slots=True)
class SourceSpanRecord:
    id: str
    text: str
    confidence: float | None = None
    reading_order: int = 0

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "text": self.text,
            "reading_order": self.reading_order,
        }
        if self.confidence is not None:
            payload["confidence"] = self.confidence
        return payload


@dataclass(frozen=True, slots=True)
class ChapterSourceRegion:
    page_id: str
    region_id: str
    region_type: str
    spans: tuple[SourceSpanRecord, ...]
    reading_order: int = 0

    @property
    def text(self) -> str:
        return " ".join(span.text for span in self.spans if span.text).strip()

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "region_id": self.region_id,
            "type": self.region_type,
            "reading_order": self.reading_order,
            "spans": [span.to_dict() for span in self.spans],
        }


@dataclass(frozen=True, slots=True)
class ChapterSourcePage:
    page_id: str
    regions: tuple[ChapterSourceRegion, ...]

    @property
    def source_char_count(self) -> int:
        return sum(len(span.text) for region in self.regions for span in region.spans)

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "regions": [region.to_dict() for region in self.regions],
        }


@dataclass(frozen=True, slots=True)
class ContextFragment:
    page_id: str
    region_id: str
    span_id: str
    text: str
    part: int = 1
    parts: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "region_id": self.region_id,
            "span_id": self.span_id,
            "text": self.text,
            "part": self.part,
            "parts": self.parts,
        }


@dataclass(frozen=True, slots=True)
class ContextChunk:
    fragments: tuple[ContextFragment, ...]

    @property
    def page_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(fragment.page_id for fragment in self.fragments))

    @property
    def source_char_count(self) -> int:
        return sum(len(fragment.text) for fragment in self.fragments)

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_ids": list(self.page_ids),
            "source_char_count": self.source_char_count,
            "fragments": [fragment.to_dict() for fragment in self.fragments],
        }


def _field(item: Any, *names: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        for name in names:
            if name in item:
                return item[name]
        return default
    for name in names:
        if hasattr(item, name):
            return getattr(item, name)
    return default


def _first_text_field(item: Any, *names: str) -> str:
    for name in names:
        value = _field(item, name, default=None)
        text = _clean_text(value)
        if text:
            return text
    return ""


def source_spans_for_region(region: Any) -> tuple[SourceSpanRecord, ...]:
    """Return stable spans, with a deterministic legacy span when necessary.

    P3 adds first-class ``TextSpan`` objects.  The tolerant field lookup here
    also supports older Region metadata and partially migrated dictionaries.
    """
    region_id = _clean_text(_field(region, "id"))
    raw_spans = _field(region, "spans", default=None)
    if raw_spans is None and hasattr(region, "to_dict"):
        try:
            raw_spans = region.to_dict().get("spans")
        except (AttributeError, TypeError):
            raw_spans = None

    result: list[SourceSpanRecord] = []
    for index, span in enumerate(raw_spans or ()):
        text = _first_text_field(span, "ocr_text", "source_text", "text")
        if not text:
            continue
        span_id = _clean_text(_field(span, "id", "stable_id")) or f"{region_id}:span:{index}"
        raw_confidence = _field(span, "confidence", default=None)
        confidence = None if raw_confidence is None else float(raw_confidence)
        reading_order = int(_field(span, "reading_order", default=index) or 0)
        result.append(SourceSpanRecord(span_id, text, confidence, reading_order))

    if not result:
        source_text = _clean_text(_field(region, "source_text", default=""))
        if source_text:
            confidence_value = _field(region, "confidence", default=None)
            confidence = None if confidence_value is None else float(confidence_value)
            result.append(
                SourceSpanRecord(
                    id=f"{region_id}:span:0",
                    text=source_text,
                    confidence=confidence,
                    reading_order=0,
                )
            )
    return tuple(sorted(result, key=lambda span: (span.reading_order, span.id)))


def page_source_from_metadata(metadata: Any) -> ChapterSourcePage:
    page_id = _clean_text(_field(metadata, "page_id"))
    regions: list[ChapterSourceRegion] = []
    for region in _field(metadata, "regions", default=()) or ():
        region_type = _clean_text(_field(region, "type"))
        # SFX remains source-only and is intentionally excluded this cycle.
        if region_type == "sfx":
            continue
        spans = source_spans_for_region(region)
        if not spans:
            continue
        regions.append(
            ChapterSourceRegion(
                page_id=page_id,
                region_id=_clean_text(_field(region, "id")),
                region_type=region_type,
                spans=spans,
                reading_order=int(_field(region, "reading_order", default=0) or 0),
            )
        )
    regions.sort(key=lambda item: (item.reading_order, item.region_id))
    return ChapterSourcePage(page_id=page_id, regions=tuple(regions))


def chapter_sources(metadata_pages: Iterable[Any]) -> tuple[ChapterSourcePage, ...]:
    return tuple(page_source_from_metadata(page) for page in metadata_pages)


def _split_source_text(text: str, max_chars: int) -> list[str]:
    """Split oversized spans without dropping or duplicating source characters."""
    if len(text) <= max_chars:
        return [text]
    return [text[offset : offset + max_chars] for offset in range(0, len(text), max_chars)]


def chunk_chapter_sources(
    pages: Iterable[ChapterSourcePage | Any],
    *,
    max_pages: int = MAX_CONTEXT_PAGES,
    max_source_chars: int = MAX_CONTEXT_SOURCE_CHARS,
) -> tuple[ContextChunk, ...]:
    """Chunk Phase A source with hard page and source-character ceilings."""
    if max_pages < 1:
        raise ValueError("max_pages must be at least 1")
    if max_source_chars < 1:
        raise ValueError("max_source_chars must be at least 1")

    normalized_pages = [
        page if isinstance(page, ChapterSourcePage) else page_source_from_metadata(page)
        for page in pages
    ]
    chunks: list[ContextChunk] = []
    pending: list[ContextFragment] = []
    pending_pages: set[str] = set()
    pending_chars = 0

    def flush() -> None:
        nonlocal pending, pending_pages, pending_chars
        if pending:
            chunks.append(ContextChunk(tuple(pending)))
        pending = []
        pending_pages = set()
        pending_chars = 0

    for page in normalized_pages:
        for region in page.regions:
            for span in region.spans:
                parts = _split_source_text(span.text, max_source_chars)
                for part_index, text in enumerate(parts, start=1):
                    introduces_page = page.page_id not in pending_pages
                    if pending and (
                        pending_chars + len(text) > max_source_chars
                        or (introduces_page and len(pending_pages) >= max_pages)
                    ):
                        flush()
                    pending.append(
                        ContextFragment(
                            page_id=page.page_id,
                            region_id=region.region_id,
                            span_id=span.id,
                            text=text,
                            part=part_index,
                            parts=len(parts),
                        )
                    )
                    pending_pages.add(page.page_id)
                    pending_chars += len(text)
    flush()
    return tuple(chunks)


@dataclass(slots=True)
class ChapterContext:
    """Versioned, text-only context bundle for a source/target language pair.

    ``register`` remains an in-memory compatibility alias for schema v1. New
    prompts receive persona data only; this prevents a chapter-wide register
    from overriding a relationship change later in the story.
    """

    source_language: str = "ja"
    target_language: str = "vi"
    glossary: dict[str, str] = field(default_factory=dict)
    canonical_names: dict[str, str] = field(default_factory=dict)
    register: dict[str, str] = field(default_factory=dict)
    locked_glossary: set[str] = field(default_factory=set)
    locked_canonical_names: set[str] = field(default_factory=set)
    locked_register: set[str] = field(default_factory=set)
    glossary_version: int = 1
    persona_defaults: dict[str, str] = field(default_factory=dict)
    persona_cards: list[dict[str, Any]] = field(default_factory=list)
    scenes: list[dict[str, Any]] = field(default_factory=list)
    rolling_checkpoints: dict[str, dict[str, Any]] = field(default_factory=dict)
    term_drift: list[dict[str, Any]] = field(default_factory=list)
    persona_version: int = 1
    scene_version: int = 1
    rolling_state_version: int = 1
    schema_version: int = CONTEXT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if int(self.schema_version) not in {
            LEGACY_CONTEXT_SCHEMA_VERSION,
            CONTEXT_SCHEMA_VERSION,
        }:
            raise ValueError("Unsupported chapter context schema_version")
        self.schema_version = CONTEXT_SCHEMA_VERSION
        self.source_language = _clean_text(self.source_language) or "ja"
        self.target_language = _clean_text(self.target_language) or "vi"
        self.glossary = {
            _clean_text(key): _clean_text(value)
            for key, value in dict(self.glossary or {}).items()
            if _clean_text(key) and _clean_text(value)
        }
        self.canonical_names = {
            _clean_text(key): _clean_text(value)
            for key, value in dict(self.canonical_names or {}).items()
            if _clean_text(key) and _clean_text(value)
        }
        self.register = {
            _clean_text(key): _clean_text(value)
            for key, value in dict(self.register or {}).items()
            if _clean_text(key) and _clean_text(value)
        }
        self.locked_glossary = {
            _clean_text(key) for key in self.locked_glossary if _clean_text(key) in self.glossary
        }
        self.locked_canonical_names = {
            _clean_text(key)
            for key in self.locked_canonical_names
            if _clean_text(key) in self.canonical_names
        }
        self.locked_register = {
            _clean_text(key) for key in self.locked_register if _clean_text(key) in self.register
        }
        self.glossary_version = max(1, int(self.glossary_version))
        self.persona_version = max(1, int(self.persona_version))
        self.scene_version = max(1, int(self.scene_version))
        self.rolling_state_version = max(1, int(self.rolling_state_version))
        self.persona_defaults = {
            _clean_text(key): _clean_text(value)
            for key, value in dict(self.persona_defaults or {}).items()
            if _clean_text(key) and _clean_text(value)
        }
        self.persona_cards = self._normalize_persona_cards(self.persona_cards)
        self.scenes = self._normalize_scenes(self.scenes)
        known_character_ids = {card["id"] for card in self.persona_cards}
        for card in self.persona_cards:
            for relation in card["relationships"]:
                if relation["listener_id"] not in known_character_ids:
                    relation["listener_id"] = None
        for scene in self.scenes:
            scene["participants"] = [
                character_id for character_id in scene["participants"]
                if character_id in known_character_ids
            ]
            for attribution in scene["attributions"]:
                if attribution["speaker_id"] not in known_character_ids:
                    attribution["speaker_id"] = "unknown"
                if attribution["listener_id"] not in known_character_ids:
                    attribution["listener_id"] = None
        self.rolling_checkpoints = self._normalize_checkpoints(
            self.rolling_checkpoints
        )
        self.term_drift = self._normalize_term_drift(self.term_drift)

    @staticmethod
    def _normalize_persona_cards(raw_cards: Any) -> list[dict[str, Any]]:
        cards: list[dict[str, Any]] = []
        seen: set[str] = set()
        for raw in raw_cards or ():
            if not isinstance(raw, Mapping):
                continue
            aliases = sorted(
                {
                    _clean_text(alias)
                    for alias in raw.get("aliases", ())
                    if _clean_text(alias)
                }
            )
            display_name = _clean_text(raw.get("canonical_name"))
            card_id = _clean_text(raw.get("id")) or _stable_id(
                "char", display_name or (aliases[0] if aliases else "unknown")
            )
            if not aliases and not display_name or card_id in seen:
                continue
            seen.add(card_id)
            voice = raw.get("default_voice")
            voice = {
                _clean_text(key): _clean_text(value)
                for key, value in dict(voice or {}).items()
                if _clean_text(key) and _clean_text(value)
            }
            relationships: list[dict[str, Any]] = []
            for relation in raw.get("relationships", ()) or ():
                if not isinstance(relation, Mapping):
                    continue
                start = max(0, int(relation.get("from_scene_order", 0) or 0))
                raw_end = relation.get("to_scene_order")
                end = None if raw_end in (None, "") else max(start, int(raw_end))
                relationships.append(
                    {
                        "id": _clean_text(relation.get("id"))
                        or _stable_id("rel", card_id, relation.get("listener_id"), start, end),
                        "listener_id": _clean_text(relation.get("listener_id")) or None,
                        "from_scene_order": start,
                        "to_scene_order": end,
                        "self_reference": _clean_text(relation.get("self_reference")),
                        "address_term": _clean_text(relation.get("address_term")),
                        "politeness": _clean_text(relation.get("politeness")),
                        "tone": _clean_text(relation.get("tone")),
                        "confidence": min(1.0, max(0.0, float(relation.get("confidence", 0.0) or 0.0))),
                        "locked": bool(relation.get("locked", False)),
                    }
                )
            cards.append(
                {
                    "id": card_id,
                    "canonical_name": display_name,
                    "aliases": aliases,
                    "default_voice": voice,
                    "locked": bool(raw.get("locked", False)),
                    "legacy_review": bool(raw.get("legacy_review", False)),
                    "relationships": sorted(
                        relationships,
                        key=lambda item: (item["from_scene_order"], item["id"]),
                    ),
                }
            )
        return sorted(cards, key=lambda item: item["id"])

    @staticmethod
    def _normalize_scenes(raw_scenes: Any) -> list[dict[str, Any]]:
        scenes: list[dict[str, Any]] = []
        seen: set[str] = set()
        for raw in raw_scenes or ():
            if not isinstance(raw, Mapping):
                continue
            region_ids = list(dict.fromkeys(
                _clean_text(region_id)
                for region_id in raw.get("region_ids", ())
                if _clean_text(region_id)
            ))
            if not region_ids:
                continue
            order = max(0, int(raw.get("order", len(scenes)) or 0))
            scene_id = _clean_text(raw.get("id")) or _stable_id("scene", *region_ids)
            if scene_id in seen:
                continue
            seen.add(scene_id)
            attributions: list[dict[str, Any]] = []
            for attribution in raw.get("attributions", ()) or ():
                if not isinstance(attribution, Mapping):
                    continue
                region_id = _clean_text(attribution.get("region_id"))
                if region_id not in region_ids:
                    continue
                attributions.append(
                    {
                        "region_id": region_id,
                        "speaker_id": _clean_text(attribution.get("speaker_id")) or "unknown",
                        "listener_id": _clean_text(attribution.get("listener_id")) or None,
                        "confidence": min(1.0, max(0.0, float(attribution.get("confidence", 0.0) or 0.0))),
                        "locked": bool(attribution.get("locked", False)),
                    }
                )
            scenes.append(
                {
                    "id": scene_id,
                    "order": order,
                    "region_ids": region_ids,
                    "participants": sorted({
                        _clean_text(character_id)
                        for character_id in raw.get("participants", ())
                        if _clean_text(character_id)
                    }),
                    "attributions": sorted(attributions, key=lambda item: item["region_id"]),
                    "summary": _clean_text(raw.get("summary")),
                    "locked": bool(raw.get("locked", False)),
                }
            )
        return sorted(scenes, key=lambda item: (item["order"], item["id"]))

    @staticmethod
    def _normalize_checkpoints(raw: Any) -> dict[str, dict[str, Any]]:
        if not isinstance(raw, Mapping):
            return {}
        checkpoints: dict[str, dict[str, Any]] = {}
        for page_id, checkpoint in raw.items():
            if not isinstance(checkpoint, Mapping) or not _clean_text(page_id):
                continue
            summary = _clean_text(checkpoint.get("summary"))
            if len(summary.split(".")) > 4:
                summary = ".".join(summary.split(".")[:3]).strip()
            checkpoints[_clean_text(page_id)] = {
                "scene_id": _clean_text(checkpoint.get("scene_id")),
                "summary": summary,
                "participants": sorted({
                    _clean_text(item) for item in checkpoint.get("participants", ()) if _clean_text(item)
                }),
                "active_speaker": _clean_text(checkpoint.get("active_speaker")) or "unknown",
                "mood": _clean_text(checkpoint.get("mood")),
                "open_references": [
                    _clean_text(item)
                    for item in checkpoint.get("open_references", ())
                    if _clean_text(item)
                ][:8],
                "input_hash": _clean_text(checkpoint.get("input_hash")),
                "stale": bool(checkpoint.get("stale", False)),
            }
        return dict(sorted(checkpoints.items()))

    @staticmethod
    def _normalize_term_drift(raw: Any) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        valid_statuses = {"pending", "merge_alias", "keep_separate", "replace", "rejected"}
        for item in raw or ():
            if not isinstance(item, Mapping):
                continue
            source, target = _clean_text(item.get("source")), _clean_text(item.get("target"))
            if not source or not target:
                continue
            kind = _clean_text(item.get("kind")) or "canonical_names"
            conflicts = [
                _clean_text(value) for value in item.get("conflicts_with", ()) if _clean_text(value)
            ]
            entry_id = _clean_text(item.get("id")) or _stable_id("drift", kind, source, target, *conflicts)
            status = _clean_text(item.get("status")) or "pending"
            entries.append(
                {
                    "id": entry_id,
                    "kind": kind,
                    "source": source,
                    "target": target,
                    "conflicts_with": sorted(set(conflicts)),
                    "similarity": min(1.0, max(0.0, float(item.get("similarity", 0.0) or 0.0))),
                    "reason": _clean_text(item.get("reason")),
                    "status": status if status in valid_statuses else "pending",
                }
            )
        return sorted(entries, key=lambda item: item["id"])

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source_language": self.source_language,
            "target_language": self.target_language,
            "glossary_version": self.glossary_version,
            "glossary": [
                {
                    "source": source,
                    "target": self.glossary[source],
                    "locked": source in self.locked_glossary,
                }
                for source in sorted(self.glossary)
            ],
            "canonical_names": [
                {
                    "source": source,
                    "target": self.canonical_names[source],
                    "locked": source in self.locked_canonical_names,
                }
                for source in sorted(self.canonical_names)
            ],
            "register": dict(sorted(self.register.items())),
            "locked_register": sorted(self.locked_register),
            "persona_defaults": dict(sorted(self.persona_defaults.items())),
            "persona_cards": self.persona_cards,
            "scenes": self.scenes,
            "rolling_checkpoints": self.rolling_checkpoints,
            "term_drift": self.term_drift,
            "persona_version": self.persona_version,
            "scene_version": self.scene_version,
            "rolling_state_version": self.rolling_state_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ChapterContext":
        raw_schema_version = int(
            data.get("schema_version", LEGACY_CONTEXT_SCHEMA_VERSION)
        )
        glossary, locked_glossary = _mapping_entries(
            data.get("glossary"),
            key_names=("source", "term", "key"),
            value_names=("target", "translation", "value"),
        )
        names, locked_names = _mapping_entries(
            data.get("canonical_names"),
            key_names=("source", "name", "key"),
            value_names=("target", "canonical", "value"),
        )
        register_value = data.get("register")
        register = (
            {_clean_text(key): _clean_text(value) for key, value in register_value.items()}
            if isinstance(register_value, Mapping)
            else {}
        )
        explicit_locks = data.get("user_locked")
        if isinstance(explicit_locks, Mapping):
            locked_glossary.update(map(_clean_text, explicit_locks.get("glossary", ())))
            locked_names.update(map(_clean_text, explicit_locks.get("canonical_names", ())))
            locked_register = set(map(_clean_text, explicit_locks.get("register", ())))
        else:
            locked_register = set(map(_clean_text, data.get("locked_register", ())))
        source_language = data.get("source_language", "ja")
        target_language = data.get("target_language", "vi")
        persona_defaults = data.get("persona_defaults")
        if not isinstance(persona_defaults, Mapping):
            persona_defaults = {}
        cards = list(data.get("persona_cards") or ())
        # Only legacy artifacts are upgraded. Schema v2 keeps the deprecated
        # register mirror for old clients without re-creating persona cards on
        # every read/write cycle.
        if raw_schema_version == LEGACY_CONTEXT_SCHEMA_VERSION and "default" in register and "default" not in persona_defaults:
            persona_defaults = {**persona_defaults, "default_voice": register["default"]}
        known_names = {**names, **glossary}
        for key, value in register.items() if raw_schema_version == LEGACY_CONTEXT_SCHEMA_VERSION else ():
            if key == "default":
                continue
            if any(_normalized_term(key) == _normalized_term(name) for name in known_names):
                cards.append(
                    {
                        "id": _stable_id("char", key),
                        "canonical_name": names.get(key, key),
                        "aliases": [key],
                        "default_voice": {"register": value},
                        "locked": key in locked_register,
                    }
                )
            else:
                cards.append(
                    {
                        "id": _stable_id("legacy", key),
                        "canonical_name": key,
                        "aliases": [key],
                        "default_voice": {"register": value},
                        "locked": key in locked_register,
                        "legacy_review": True,
                    }
                )
        return cls(
            source_language=source_language,
            target_language=target_language,
            glossary=glossary,
            canonical_names=names,
            register=register,
            locked_glossary=locked_glossary,
            locked_canonical_names=locked_names,
            locked_register=locked_register,
            glossary_version=int(data.get("glossary_version", 1)),
            persona_defaults=dict(persona_defaults),
            persona_cards=cards,
            scenes=list(data.get("scenes") or ()),
            rolling_checkpoints=dict(data.get("rolling_checkpoints") or {}),
            term_drift=list(data.get("term_drift") or ()),
            persona_version=int(data.get("persona_version", 1)),
            scene_version=int(data.get("scene_version", 1)),
            rolling_state_version=int(data.get("rolling_state_version", 1)),
            schema_version=raw_schema_version,
        )

    @classmethod
    def read_json(cls, path: str | Path) -> "ChapterContext":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def write_json(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(destination)

    @property
    def context_hash(self) -> str:
        return hashlib.sha256(_stable_json(self.to_dict()).encode("utf-8")).hexdigest()

    def prompt_payload(self) -> dict[str, Any]:
        """Return the entire chapter vocabulary, without any image fields."""
        return {
            "source_language": self.source_language,
            "target_language": self.target_language,
            "glossary_version": self.glossary_version,
            "glossary": dict(sorted(self.glossary.items())),
            "canonical_names": dict(sorted(self.canonical_names.items())),
            "locked_glossary": sorted(self.locked_glossary),
            "locked_canonical_names": sorted(self.locked_canonical_names),
            "persona_defaults": dict(sorted(self.persona_defaults.items())),
        }

    @property
    def lexicon_hash(self) -> str:
        return hashlib.sha256(_stable_json({
            "glossary": self.glossary,
            "canonical_names": self.canonical_names,
            "locked_glossary": sorted(self.locked_glossary),
            "locked_canonical_names": sorted(self.locked_canonical_names),
            "version": self.glossary_version,
        }).encode("utf-8")).hexdigest()

    def scene_for_region(self, region_id: str) -> dict[str, Any] | None:
        return next((scene for scene in self.scenes if region_id in scene["region_ids"]), None)

    def persona_payload_for_region(self, region_id: str) -> dict[str, Any]:
        scene = self.scene_for_region(region_id)
        if scene is None:
            return {"speaker_id": "unknown", "register": self.persona_defaults}
        attribution = next(
            (item for item in scene["attributions"] if item["region_id"] == region_id),
            None,
        )
        if attribution is None or attribution["confidence"] < SPEAKER_CONFIDENCE_THRESHOLD:
            return {"scene_id": scene["id"], "speaker_id": "unknown", "register": self.persona_defaults}
        speaker_id, listener_id = attribution["speaker_id"], attribution["listener_id"]
        card = next((item for item in self.persona_cards if item["id"] == speaker_id), None)
        register = dict(self.persona_defaults)
        if card:
            register.update(card["default_voice"])
            applicable = [
                relation for relation in card["relationships"]
                if relation["from_scene_order"] <= scene["order"]
                and (relation["to_scene_order"] is None or scene["order"] <= relation["to_scene_order"])
                and (relation["listener_id"] in {None, listener_id})
            ]
            applicable.sort(key=lambda item: (not item["locked"], item["from_scene_order"]))
            if applicable:
                relation = applicable[0]
                register.update({key: value for key, value in relation.items() if key in {"self_reference", "address_term", "politeness", "tone"} and value})
        return {
            "scene_id": scene["id"],
            "scene_order": scene["order"],
            "speaker_id": speaker_id,
            "listener_id": listener_id,
            "register": register,
        }

    def update_rolling_checkpoint(self, page_id: str, update: Mapping[str, Any], *, input_hash: str = "") -> None:
        scene_id = _clean_text(update.get("scene_id"))
        checkpoint_id = f"{_clean_text(page_id)}:{scene_id}" if scene_id else _clean_text(page_id)
        normalized = self._normalize_checkpoints({checkpoint_id: {**dict(update), "input_hash": input_hash}})
        if not normalized:
            return
        if self.rolling_checkpoints.get(checkpoint_id) != normalized[checkpoint_id]:
            self.rolling_checkpoints[checkpoint_id] = normalized[checkpoint_id]
            self.rolling_state_version += 1

    def mark_downstream_checkpoints_stale(self, page_ids: Iterable[str]) -> None:
        changed = False
        for page_id in page_ids:
            for checkpoint_id, checkpoint in self.rolling_checkpoints.items():
                if (checkpoint_id == page_id or checkpoint_id.startswith(f"{page_id}:")) and not checkpoint.get("stale"):
                    checkpoint["stale"] = True
                    changed = True
        if changed:
            self.rolling_state_version += 1

    def resolve_term_drift(self) -> None:
        """Apply explicit UI decisions; pending model candidates remain inert."""
        changed = False
        for entry in self.term_drift:
            status, kind = entry["status"], entry["kind"]
            if status == "pending" or kind not in {"glossary", "canonical_names"}:
                continue
            destination = self.glossary if kind == "glossary" else self.canonical_names
            locks = self.locked_glossary if kind == "glossary" else self.locked_canonical_names
            source, target = entry["source"], entry["target"]
            conflicts = [key for key in entry["conflicts_with"] if key in destination]
            if status == "merge_alias":
                if conflicts:
                    destination[source] = destination[conflicts[0]]
                    changed = True
            elif status == "keep_separate":
                destination[source] = target
                changed = True
            elif status == "replace":
                # Locks stay authoritative even when the user resolves a
                # neighbouring duplicate; changing a lock requires editing it
                # directly in the lexicon editor.
                editable = [key for key in conflicts if key not in locks]
                if editable:
                    destination[editable[0]] = target
                    changed = True
        if changed:
            self.glossary_version += 1

    def required_locked_targets(self, source_text: str) -> tuple[str, ...]:
        normalized = unicodedata.normalize("NFC", source_text).casefold()
        required: list[str] = []
        for source in sorted(self.locked_glossary):
            if source.casefold() in normalized:
                required.append(self.glossary[source])
        for source in sorted(self.locked_canonical_names):
            if source.casefold() in normalized:
                required.append(self.canonical_names[source])
        return tuple(dict.fromkeys(required))

    def rebased_for_languages(
        self,
        source_language: str,
        target_language: str,
    ) -> "ChapterContext":
        """Return context for one language pair without carrying stale model data.

        Automatic glossary, name, and register entries only make sense for the
        language pair that produced them.  Explicit user locks remain
        authoritative, including when a chapter is rerun after correcting its
        source language.
        """
        source = _clean_text(source_language) or "ja"
        target = _clean_text(target_language) or "vi"
        if source == self.source_language and target == self.target_language:
            return ChapterContext.from_dict(self.to_dict())

        locked_glossary = {
            key: self.glossary[key]
            for key in self.locked_glossary
            if key in self.glossary
        }
        locked_names = {
            key: self.canonical_names[key]
            for key in self.locked_canonical_names
            if key in self.canonical_names
        }
        locked_register = {
            key: self.register[key]
            for key in self.locked_register
            if key in self.register
        }
        return ChapterContext(
            source_language=source,
            target_language=target,
            glossary=locked_glossary,
            canonical_names=locked_names,
            register=locked_register,
            locked_glossary=set(locked_glossary),
            locked_canonical_names=set(locked_names),
            locked_register=set(locked_register),
            glossary_version=self.glossary_version + 1,
            persona_defaults=self.persona_defaults,
        )

    def with_user_locks(
        self,
        *,
        glossary: Mapping[str, str] | None = None,
        canonical_names: Mapping[str, str] | None = None,
        register: Mapping[str, str] | None = None,
    ) -> "ChapterContext":
        result = ChapterContext.from_dict(self.to_dict())
        changed = False
        for destination, locks, incoming in (
            (result.glossary, result.locked_glossary, glossary or {}),
            (result.canonical_names, result.locked_canonical_names, canonical_names or {}),
            (result.register, result.locked_register, register or {}),
        ):
            for key, value in incoming.items():
                clean_key, clean_value = _clean_text(key), _clean_text(value)
                if not clean_key or not clean_value:
                    continue
                if destination.get(clean_key) != clean_value:
                    changed = True
                destination[clean_key] = clean_value
                locks.add(clean_key)
        if changed:
            result.glossary_version += 1
        return result

    def merged_automatic(self, extracted: Mapping[str, Any]) -> "ChapterContext":
        """Merge model extraction while preserving every user-locked value."""
        automatic_payload = parse_extracted_context(extracted)
        incoming = ChapterContext.from_dict(
            {
                **automatic_payload,
                "source_language": self.source_language,
                "target_language": self.target_language,
                # Model-produced lock flags are intentionally ignored below.
                "glossary_version": self.glossary_version,
            }
        )
        result = ChapterContext.from_dict(self.to_dict())
        changed = False
        for kind, destination, locks, incoming_values in (
            ("glossary", result.glossary, result.locked_glossary, incoming.glossary),
            ("canonical_names", result.canonical_names, result.locked_canonical_names, incoming.canonical_names),
        ):
            for key, value in incoming_values.items():
                existing_key = next((candidate for candidate in destination if _normalized_term(candidate) == _normalized_term(key)), None)
                existing_value = destination.get(existing_key) if existing_key else None
                target_similarity = _jaro_winkler(existing_value or "", value)
                conflict = kind == "canonical_names" and (
                    existing_key is not None and existing_value != value
                ) or (
                    kind == "canonical_names" and existing_key is None and len(_normalized_term(value)) >= 4
                    and any(_jaro_winkler(current, value) >= TERM_DRIFT_SIMILARITY_THRESHOLD for current in destination.values())
                )
                if conflict:
                    drift = {
                        "kind": kind,
                        "source": key,
                        "target": value,
                        "conflicts_with": [existing_key] if existing_key else [candidate for candidate, current in destination.items() if _jaro_winkler(current, value) >= TERM_DRIFT_SIMILARITY_THRESHOLD],
                        "similarity": target_similarity,
                        "reason": "exact_source_conflict" if existing_key else "near_duplicate_target",
                        "status": "pending",
                    }
                    drift["id"] = _stable_id("drift", kind, key, value, *drift["conflicts_with"])
                    if not any(item["id"] == drift["id"] for item in result.term_drift):
                        result.term_drift.append(drift)
                    continue
                if key in locks:
                    continue
                if destination.get(key) != value:
                    destination[key] = value
                    changed = True
        for key, value in incoming.register.items():
            if key in result.locked_register:
                continue
            if result.register.get(key) != value:
                result.register[key] = value
                changed = True
        if changed:
            result.glossary_version += 1
        return result


def parse_extracted_context(raw: str | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        parsed: Any = dict(raw)
    else:
        parsed = json.loads(_strip_json_fence(raw))
    if not isinstance(parsed, Mapping):
        raise ValueError("Chapter context extraction must be a JSON object")
    allowed = {"glossary", "canonical_names", "register", "analysis"}
    return {key: parsed[key] for key in allowed if key in parsed}


def _analysis_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _character_id_for_alias(context: ChapterContext, alias: object) -> str | None:
    normalized = _normalized_term(alias)
    if not normalized:
        return None
    for card in context.persona_cards:
        candidates = [card.get("canonical_name", ""), *(card.get("aliases") or ())]
        if any(_normalized_term(candidate) == normalized for candidate in candidates):
            return str(card["id"])
    return None


def _ensure_analysis_character(context: ChapterContext, raw: Mapping[str, Any]) -> str | None:
    aliases = [
        _clean_text(value)
        for value in raw.get("aliases", ())
        if _clean_text(value)
    ]
    primary = _clean_text(raw.get("source_name")) or _clean_text(raw.get("canonical_name"))
    if primary:
        aliases.insert(0, primary)
    aliases = list(dict.fromkeys(aliases))
    if not aliases:
        return None
    existing = next((_character_id_for_alias(context, alias) for alias in aliases), None)
    if existing:
        return existing
    card_id = _stable_id("char", aliases[0])
    context.persona_cards.append(
        {
            "id": card_id,
            "canonical_name": _clean_text(raw.get("canonical_name")),
            "aliases": aliases,
            "default_voice": {
                _clean_text(key): _clean_text(value)
                for key, value in dict(raw.get("default_voice") or {}).items()
                if _clean_text(key) and _clean_text(value)
            },
            "locked": False,
            "legacy_review": False,
            "relationships": [],
        }
    )
    return card_id


def merge_context_analysis(
    context: ChapterContext,
    analysis: Mapping[str, Any],
    chunk: ContextChunk,
) -> ChapterContext:
    """Validate model analysis and fill every source Region with a safe scene.

    Analysis may be partial or malformed. It is therefore an enrichment only:
    identifiers are server-owned and all unclaimed Regions receive fallback
    scenes instead of allowing a missing model field to affect translation.
    """
    result = ChapterContext.from_dict(context.to_dict())
    analysis = _analysis_mapping(analysis)
    before_cards, before_scenes = _stable_json(result.persona_cards), _stable_json(result.scenes)
    for raw_character in analysis.get("characters", ()) or ():
        if isinstance(raw_character, Mapping):
            _ensure_analysis_character(result, raw_character)

    chunk_regions = {
        fragment.region_id: fragment.page_id for fragment in chunk.fragments
    }
    locked_region_ids = {
        region_id
        for scene in result.scenes
        if scene.get("locked")
        for region_id in scene.get("region_ids", ())
    }
    claimed = set(locked_region_ids)
    generated: list[dict[str, Any]] = []
    next_order = max((int(scene.get("order", 0)) for scene in result.scenes), default=-1) + 1
    for raw_scene in analysis.get("scenes", ()) or ():
        if not isinstance(raw_scene, Mapping):
            continue
        region_ids = [
            _clean_text(region_id)
            for region_id in raw_scene.get("region_ids", ())
            if _clean_text(region_id) in chunk_regions and _clean_text(region_id) not in claimed
        ]
        region_ids = list(dict.fromkeys(region_ids))
        if not region_ids:
            continue
        participants: list[str] = []
        for raw_participant in raw_scene.get("participants", ()) or ():
            identifier = _character_id_for_alias(result, raw_participant)
            if identifier:
                participants.append(identifier)
        attributions: list[dict[str, Any]] = []
        for raw_attribution in raw_scene.get("attributions", ()) or ():
            if not isinstance(raw_attribution, Mapping):
                continue
            region_id = _clean_text(raw_attribution.get("region_id"))
            if region_id not in region_ids:
                continue
            speaker_id = _character_id_for_alias(
                result, raw_attribution.get("speaker") or raw_attribution.get("speaker_id")
            ) or "unknown"
            listener_id = _character_id_for_alias(
                result, raw_attribution.get("listener") or raw_attribution.get("listener_id")
            )
            confidence = min(1.0, max(0.0, float(raw_attribution.get("confidence", 0.0) or 0.0)))
            attributions.append(
                {
                    "region_id": region_id,
                    "speaker_id": speaker_id,
                    "listener_id": listener_id,
                    "confidence": confidence,
                    "locked": False,
                }
            )
            if speaker_id != "unknown":
                participants.append(speaker_id)
            if listener_id:
                participants.append(listener_id)
        generated.append(
            {
                "id": _stable_id("scene", *region_ids),
                "order": next_order,
                "region_ids": region_ids,
                "participants": sorted(set(participants)),
                "attributions": attributions,
                "summary": _clean_text(raw_scene.get("summary")),
                "locked": False,
            }
        )
        next_order += 1
        claimed.update(region_ids)

    # Hard fallback: one deterministic scene per page for every unclaimed Region.
    pages: dict[str, list[str]] = {}
    for region_id, page_id in chunk_regions.items():
        if region_id not in claimed:
            pages.setdefault(page_id, []).append(region_id)
    for page_id, region_ids in pages.items():
        generated.append(
            {
                "id": _stable_id("scene", page_id, *region_ids),
                "order": next_order,
                "region_ids": region_ids,
                "participants": [],
                "attributions": [],
                "summary": "",
                "locked": False,
            }
        )
        next_order += 1

    # Re-analysis replaces only automatic scenes belonging to this chunk.
    chunk_ids = set(chunk_regions)
    retained = [
        scene for scene in result.scenes
        if scene.get("locked") or not (set(scene.get("region_ids", ())) & chunk_ids)
    ]
    result.scenes = result._normalize_scenes([*retained, *generated])
    result.persona_cards = result._normalize_persona_cards(result.persona_cards)
    if _stable_json(result.persona_cards) != before_cards:
        result.persona_version += 1
    if _stable_json(result.scenes) != before_scenes:
        result.scene_version += 1
    return result


def build_entity_extraction_prompt(
    chunk: ContextChunk,
    context: ChapterContext,
) -> str:
    payload = {
        "existing_context": context.prompt_payload(),
        "source_chunk": chunk.to_dict(),
    }
    return (
        "Analyze this TEXT-ONLY manga chunk. Extract recurring terminology and canonical "
        "names, then identify text-only scene groupings, character aliases, and speaker/listener "
        "attribution only when evidence is explicit. Do not translate dialogue, infer visual facts, "
        "or invent names. Return one JSON object with glossary, canonical_names, register, and "
        "optional analysis={characters,scenes}. Every analysis scene must cite only supplied region "
        "IDs; use confidence 0..1 and leave uncertain speakers unknown. Existing locked values are immutable.\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )


def build_chapter_context(
    pages: Iterable[ChapterSourcePage | Any],
    extractor: Callable[[str], str | Mapping[str, Any]],
    *,
    user_context: ChapterContext | None = None,
    max_pages: int = MAX_CONTEXT_PAGES,
    max_source_chars: int = MAX_CONTEXT_SOURCE_CHARS,
    scene_persona_enabled: bool = True,
) -> ChapterContext:
    """Run the text-only context pass; automatic data can never override locks."""
    context = ChapterContext.from_dict((user_context or ChapterContext()).to_dict())
    for chunk in chunk_chapter_sources(
        pages,
        max_pages=max_pages,
        max_source_chars=max_source_chars,
    ):
        raw = extractor(build_entity_extraction_prompt(chunk, context))
        extracted = parse_extracted_context(raw)
        context = context.merged_automatic(extracted)
        if scene_persona_enabled:
            context = merge_context_analysis(
                context,
                _analysis_mapping(extracted.get("analysis")),
                chunk,
            )
    return context


def context_window_payload(
    previous: ChapterSourcePage | Any | None,
    current: ChapterSourcePage | Any,
    following: ChapterSourcePage | Any | None,
) -> dict[str, Any]:
    def normalize(page: ChapterSourcePage | Any | None) -> dict[str, Any] | None:
        if page is None:
            return None
        source = page if isinstance(page, ChapterSourcePage) else page_source_from_metadata(page)
        return source.to_dict()

    return {
        "previous": normalize(previous),
        "current": normalize(current),
        "next": normalize(following),
    }


def context_window_hash(
    previous: ChapterSourcePage | Any | None,
    current: ChapterSourcePage | Any,
    following: ChapterSourcePage | Any | None,
) -> str:
    payload = context_window_payload(previous, current, following)
    return hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()


def scene_context_window_payload(
    context: ChapterContext,
    pages: Sequence[ChapterSourcePage | Any],
    current: ChapterSourcePage | Any,
    *,
    max_source_chars: int = SCENE_CONTEXT_MAX_SOURCE_CHARS,
) -> dict[str, Any] | None:
    """Return a compact scene-aware window, or ``None`` when no scene applies."""
    normalized_pages = [
        page if isinstance(page, ChapterSourcePage) else page_source_from_metadata(page)
        for page in pages
    ]
    current_page = current if isinstance(current, ChapterSourcePage) else page_source_from_metadata(current)
    region_records = [
        region for page in normalized_pages for region in page.regions
    ]
    by_id = {region.region_id: region for region in region_records}
    current_ids = {region.region_id for region in current_page.regions}
    selected_scenes = [
        scene for scene in context.scenes
        if current_ids & set(scene.get("region_ids", ()))
    ]
    if not selected_scenes:
        return None
    page_index = next(
        (index for index, page in enumerate(normalized_pages) if page.page_id == current_page.page_id),
        0,
    )
    scene_payloads: list[dict[str, Any]] = []
    for scene in selected_scenes:
        prior_checkpoint = next(
            (
                context.rolling_checkpoints.get(f"{page.page_id}:{scene['id']}")
                or context.rolling_checkpoints.get(page.page_id)
                for page in reversed(normalized_pages[:page_index])
                if (
                    context.rolling_checkpoints.get(f"{page.page_id}:{scene['id']}")
                    or context.rolling_checkpoints.get(page.page_id)
                )
                and not (
                    context.rolling_checkpoints.get(f"{page.page_id}:{scene['id']}")
                    or context.rolling_checkpoints.get(page.page_id)
                ).get("stale")
            ),
            None,
        )
        ordered = [by_id[region_id] for region_id in scene["region_ids"] if region_id in by_id]
        if not ordered:
            continue
        current_positions = [index for index, region in enumerate(ordered) if region.region_id in current_ids]
        required = [region for region in ordered if region.region_id in current_ids]
        total_chars = sum(len(region.text) for region in ordered)
        if total_chars <= max_source_chars:
            selected = ordered
        else:
            first = min(current_positions, default=0)
            last = max(current_positions, default=first)
            preferred = [
                *ordered[max(0, first - 12):first],
                *required,
                *ordered[last + 1:last + 7],
            ]
            selected = []
            size = 0
            for region in dict.fromkeys(preferred):
                if size and size + len(region.text) > max_source_chars:
                    continue
                selected.append(region)
                size += len(region.text)
        scene_payloads.append(
            {
                "scene_id": scene["id"],
                "scene_order": scene["order"],
                "summary": scene.get("summary", ""),
                "rolling_state": prior_checkpoint if prior_checkpoint and prior_checkpoint.get("scene_id") == scene["id"] else None,
                "source_regions": [region.to_dict() for region in selected],
            }
        )
    if not scene_payloads:
        return None
    return {
        "mode": "scene",
        "scenes": scene_payloads,
        "persona_by_region": {
            region_id: context.persona_payload_for_region(region_id)
            for region_id in sorted(current_ids)
        },
    }


def scene_context_window_hash(
    context: ChapterContext,
    pages: Sequence[ChapterSourcePage | Any],
    current: ChapterSourcePage | Any,
) -> str | None:
    payload = scene_context_window_payload(context, pages, current)
    return None if payload is None else hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()
