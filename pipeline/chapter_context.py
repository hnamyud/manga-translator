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


CONTEXT_SCHEMA_VERSION = 1
MAX_CONTEXT_PAGES = 8
MAX_CONTEXT_SOURCE_CHARS = 12_000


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
    source_language: str = "ja"
    target_language: str = "vi"
    glossary: dict[str, str] = field(default_factory=dict)
    canonical_names: dict[str, str] = field(default_factory=dict)
    register: dict[str, str] = field(default_factory=dict)
    locked_glossary: set[str] = field(default_factory=set)
    locked_canonical_names: set[str] = field(default_factory=set)
    locked_register: set[str] = field(default_factory=set)
    glossary_version: int = 1
    schema_version: int = CONTEXT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if int(self.schema_version) != CONTEXT_SCHEMA_VERSION:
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
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ChapterContext":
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
        return cls(
            source_language=data.get("source_language", "ja"),
            target_language=data.get("target_language", "vi"),
            glossary=glossary,
            canonical_names=names,
            register=register,
            locked_glossary=locked_glossary,
            locked_canonical_names=locked_names,
            locked_register=locked_register,
            glossary_version=int(data.get("glossary_version", 1)),
            schema_version=int(data.get("schema_version", CONTEXT_SCHEMA_VERSION)),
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
            "register": dict(sorted(self.register.items())),
            "locked_glossary": sorted(self.locked_glossary),
            "locked_canonical_names": sorted(self.locked_canonical_names),
        }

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
        for key, value in incoming.glossary.items():
            if key in result.locked_glossary:
                continue
            if result.glossary.get(key) != value:
                result.glossary[key] = value
                changed = True
        for key, value in incoming.canonical_names.items():
            if key in result.locked_canonical_names:
                continue
            if result.canonical_names.get(key) != value:
                result.canonical_names[key] = value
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
    allowed = {"glossary", "canonical_names", "register"}
    return {key: parsed[key] for key in allowed if key in parsed}


def build_entity_extraction_prompt(
    chunk: ContextChunk,
    context: ChapterContext,
) -> str:
    payload = {
        "existing_context": context.prompt_payload(),
        "source_chunk": chunk.to_dict(),
    }
    return (
        "Extract recurring manga terminology, canonical character names, and speech register "
        "from this TEXT-ONLY chapter chunk. Do not translate dialogue and do not invent facts. "
        "Return one JSON object with glossary, canonical_names, and register. Existing locked "
        "values are immutable.\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )


def build_chapter_context(
    pages: Iterable[ChapterSourcePage | Any],
    extractor: Callable[[str], str | Mapping[str, Any]],
    *,
    user_context: ChapterContext | None = None,
    max_pages: int = MAX_CONTEXT_PAGES,
    max_source_chars: int = MAX_CONTEXT_SOURCE_CHARS,
) -> ChapterContext:
    """Run the text-only context pass; automatic data can never override locks."""
    context = ChapterContext.from_dict((user_context or ChapterContext()).to_dict())
    for chunk in chunk_chapter_sources(
        pages,
        max_pages=max_pages,
        max_source_chars=max_source_chars,
    ):
        raw = extractor(build_entity_extraction_prompt(chunk, context))
        context = context.merged_automatic(parse_extracted_context(raw))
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
