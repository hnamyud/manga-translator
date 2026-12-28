from __future__ import annotations

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    field_validator,
    model_validator,
)

from pipeline.languages import canonical_target_language


class SettingsResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    providers: dict
    iopaint_port: int
    ocr: dict = Field(default_factory=dict)
    rendering: dict = Field(default_factory=dict)
    text_detection: dict = Field(default_factory=dict)
    default_provider: str
    default_style: str
    default_target_language: str = "vi"
    ui_language: Literal["vi", "en"] = "vi"
    context: dict = Field(default_factory=dict)
    semantic_qa: dict = Field(default_factory=dict)

    @field_validator("default_target_language")
    @classmethod
    def validate_default_target_language(cls, value: str) -> str:
        return canonical_target_language(value)


class SaveSettingsRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    providers: dict
    iopaint_port: int = 8081
    ocr: dict = Field(default_factory=dict)
    rendering: dict = Field(default_factory=dict)
    text_detection: dict = Field(default_factory=dict)
    default_provider: str = "anthropic"
    default_style: str = "scanlation"
    default_target_language: str = "vi"
    ui_language: Literal["vi", "en"] = "vi"
    context: dict = Field(default_factory=dict)
    semantic_qa: dict = Field(default_factory=dict)

    @field_validator("default_target_language")
    @classmethod
    def validate_default_target_language(cls, value: str) -> str:
        return canonical_target_language(value)


class TranslateJobRequest(BaseModel):
    folder_path: str
    style: str = "scanlation"
    provider: str = "anthropic"
    source_lang: Literal["ja", "en", "ko", "zh"] = "ja"
    reading_direction: Literal["rtl", "ltr"] = "rtl"
    target_lang: str = "vi"
    ignore_review_warnings: StrictBool = False
    # When set, only these Region ids are inpainted/translated/rendered; every
    # other Region keeps its source pixels.  None means the whole chapter.
    focus_region_ids: list[str] | None = None

    @field_validator("target_lang")
    @classmethod
    def validate_target_lang(cls, value: str) -> str:
        return canonical_target_language(value)

    @model_validator(mode="after")
    def validate_language_pair(self) -> TranslateJobRequest:
        if self.source_lang == self.target_lang:
            raise ValueError("source_lang and target_lang must be different")
        return self


class OcrJobRequest(BaseModel):
    """Run the reusable, source-language Phase A without Phase B."""

    folder_path: str
    source_lang: Literal["ja", "en", "ko", "zh"] = "ja"
    reading_direction: Literal["rtl", "ltr"] = "rtl"
    # This only determines which translation map the client projects after
    # OCR.  It must not impose Phase B font/provider/language-pair rules.
    target_lang: str = "vi"
    ignore_review_warnings: StrictBool = False
    replace_existing: StrictBool = False
    focus_region_ids: list[str] | None = None

    @field_validator("target_lang")
    @classmethod
    def validate_target_lang(cls, value: str) -> str:
        return canonical_target_language(value)


class TranslateJobResponse(BaseModel):
    job_id: str


class BubbleTranslation(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int
    # ``text_jp``/``text_vi`` remain serialized compatibility aliases.  Their
    # values mirror the dynamic fields even when the actual language is not
    # Japanese or Vietnamese.
    text_jp: str = ""
    text_vi: str = ""
    source_text: str = ""
    translated_text: str = ""
    source_language: Literal["ja", "en", "ko", "zh"] = "ja"
    target_language: str = "vi"

    @model_validator(mode="before")
    @classmethod
    def synchronize_legacy_aliases(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        payload = dict(value)
        source_text = str(payload.get("source_text", payload.get("text_jp", "")) or "")
        translated_text = str(
            payload.get("translated_text", payload.get("text_vi", "")) or ""
        )
        payload["source_text"] = source_text
        payload["text_jp"] = source_text
        payload["translated_text"] = translated_text
        payload["text_vi"] = translated_text
        return payload

    @field_validator("target_language")
    @classmethod
    def validate_target_language(cls, value: str) -> str:
        return canonical_target_language(value)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, BubbleTranslation):
            return self.model_dump() == other.model_dump()
        if isinstance(other, dict):
            dumped = self.model_dump()
            return all(key in dumped and dumped[key] == value for key, value in other.items())
        return NotImplemented

    def __hash__(self) -> int:
        return hash(tuple(self.model_dump().items()))


class PageDiagnosticCounts(BaseModel):
    """Stable counters exposed to API clients after one page is processed."""

    model_config = ConfigDict(extra="allow", from_attributes=True)

    total: int = 0
    eligible: int = 0
    translated: int = 0
    rendered: int = 0
    preserved: int = 0
    review: int = 0
    sfx_excluded: int = 0
    translation_invalid: int = 0


class TranslationValidationDiagnostics(BaseModel):
    model_config = ConfigDict(extra="allow", from_attributes=True)

    status: str = "not_run"
    attempts: int = 0
    cache_hit: bool = False
    # Older producers emitted a unique list; newer ones may aggregate counts.
    error_codes: list[str] | dict[str, int] = Field(default_factory=list)
    affected_region_ids: list[str] = Field(default_factory=list)


class PageDiagnostics(BaseModel):
    """Additive, versioned explanation of what happened to a page."""

    model_config = ConfigDict(extra="allow", from_attributes=True)

    schema_version: int = 1
    page_id: str = ""
    target_language: str = "vi"
    quality: str = "unknown"
    counts: PageDiagnosticCounts = Field(default_factory=PageDiagnosticCounts)
    skip_reason_counts: dict[str, int] = Field(default_factory=dict)
    review_reason_counts: dict[str, int] = Field(default_factory=dict)
    validation: TranslationValidationDiagnostics = Field(
        default_factory=TranslationValidationDiagnostics
    )


class LocalizedMessage(BaseModel):
    """A stable client-side localization descriptor with a raw-text fallback."""

    key: str
    params: dict[str, str | int | float | bool] = Field(default_factory=dict)


class JobEvent(BaseModel):
    type: str
    job_id: str
    page: int | None = None
    total: int | None = None
    message: str = ""
    message_descriptor: LocalizedMessage | None = None
    image_path: str | None = None
    error: str | None = None
    error_descriptor: LocalizedMessage | None = None
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    page_name: str | None = None
    source_image_path: str | None = None
    bubbles: list[BubbleTranslation] | None = None
    page_id: str | None = None
    diagnostics: PageDiagnostics | None = None
    target_language: str | None = None
    job_kind: Literal["ocr", "translate"] | None = None
    chapter_state: Literal["none", "running", "partial", "complete"] | None = None
    backup_path: str | None = None

    @field_validator("target_language")
    @classmethod
    def validate_target_language(cls, value: str | None) -> str | None:
        return None if value is None else canonical_target_language(value)

    @model_validator(mode="after")
    def supply_message_descriptor(self) -> JobEvent:
        if self.message_descriptor is None:
            params: dict[str, str | int | float | bool] = {}
            if self.page is not None:
                params["page"] = self.page
            if self.total is not None:
                params["total"] = self.total
            if self.page_name:
                params["pageName"] = self.page_name
            if self.job_kind:
                params["jobKind"] = self.job_kind
            self.message_descriptor = LocalizedMessage(
                key=f"job.{self.job_kind or 'generic'}.{self.type}",
                params=params,
            )
        return self


class ExportRequest(BaseModel):
    folder_path: str
    format: str = "CBZ"
    target_lang: str = "vi"
    image_format: Literal["png", "webp", "jpeg"] = "png"
    image_quality: int = Field(default=92, ge=50, le=100)

    @field_validator("target_lang")
    @classmethod
    def validate_target_lang(cls, value: str) -> str:
        return canonical_target_language(value)

    @field_validator("format")
    @classmethod
    def validate_export_format(cls, value: str) -> str:
        upper = str(value or "CBZ").strip().upper()
        if upper not in {"ZIP", "CBZ", "PDF"}:
            raise ValueError("format must be ZIP, CBZ, or PDF")
        return upper


class ExportResponse(BaseModel):
    archive_path: str
    rendered_count: int = 0
    preserved_count: int = 0
    review_count: int = 0
    warnings: list[str] = Field(default_factory=list)
    warning_descriptors: list[LocalizedMessage] = Field(default_factory=list)


class SavePageMetadataRequest(BaseModel):
    folder_path: str
    page_id: str
    metadata: dict


class RegeneratePageRequest(BaseModel):
    folder_path: str
    page_id: str
    target_lang: str = "vi"
    source_lang: Literal["ja", "en", "ko", "zh"] = "ja"
    style: str = "scanlation"
    provider: str = "anthropic"
    translate_missing: bool = False
    review_override_region_ids: list[str] = Field(
        default_factory=list,
        max_length=500,
    )
    # When set, only these Region ids are inpainted/translated/rendered on this
    # page.  None (or empty) means the whole page.
    focus_region_ids: list[str] | None = None

    @field_validator("target_lang")
    @classmethod
    def validate_target_lang(cls, value: str) -> str:
        return canonical_target_language(value)

    @model_validator(mode="after")
    def validate_language_pair(self) -> RegeneratePageRequest:
        if self.source_lang == self.target_lang:
            raise ValueError("source_lang and target_lang must be different")
        return self


class RedetectPageRequest(BaseModel):
    folder_path: str
    page_id: str
    source_lang: Literal["ja", "en", "ko", "zh"] = "ja"
    reading_direction: Literal["rtl", "ltr"] = "rtl"
    target_lang: str = "vi"

    @field_validator("target_lang")
    @classmethod
    def validate_target_lang(cls, value: str) -> str:
        return canonical_target_language(value)

    @model_validator(mode="after")
    def validate_language_pair(self) -> RedetectPageRequest:
        if self.source_lang == self.target_lang:
            raise ValueError("source_lang and target_lang must be different")
        return self


class SaveChapterContextRequest(BaseModel):
    folder_path: str
    context: dict
    source_lang: Literal["ja", "en", "ko", "zh"] | None = None
    target_lang: str | None = None
    base_context_hash: str | None = Field(default=None, min_length=8, max_length=128)

    @field_validator("target_lang")
    @classmethod
    def validate_target_lang(cls, value: str | None) -> str | None:
        return None if value is None else canonical_target_language(value)

    @model_validator(mode="after")
    def validate_language_pair(self) -> SaveChapterContextRequest:
        if (
            self.source_lang is not None
            and self.target_lang is not None
            and self.source_lang == self.target_lang
        ):
            raise ValueError("source_lang and target_lang must be different")
        return self


class ChapterUsageResponse(BaseModel):
    schema_version: int = 1
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_calls: int = 0
    estimated_cost_usd: float = 0.0
    by_stage: dict = Field(default_factory=dict)
    by_model: dict = Field(default_factory=dict)
    updated_at: str | None = None


class ReviewQueueItem(BaseModel):
    page_index: int
    page_id: str
    page_name: str
    region_id: str
    numeric_id: int | None = None
    type: str = "dialogue"
    source_text: str = ""
    translated_text: str = ""
    review_reasons: list[str] = Field(default_factory=list)
    bbox: list[int] = Field(default_factory=list)


class ChapterReviewQueueResponse(BaseModel):
    total_review_regions: int = 0
    pages_with_review: int = 0
    items: list[ReviewQueueItem] = Field(default_factory=list)


class RetranslateRegionRequest(BaseModel):
    folder_path: str
    page_id: str
    region_id: str
    instruction: str = Field(default="", max_length=500)
    source_lang: Literal["ja", "en", "ko", "zh"] = "ja"
    target_lang: str = "vi"
    style: str = "scanlation"
    provider: str = "anthropic"

    @field_validator("target_lang")
    @classmethod
    def validate_target_lang(cls, value: str) -> str:
        return canonical_target_language(value)


class RetranslateRegionResponse(BaseModel):
    region_id: str
    target_lang: str
    translated_text: str
    metadata: dict


class OcrRegionRequest(BaseModel):
    folder_path: str
    page_id: str
    bbox: list[int] = Field(min_length=4, max_length=4)
    source_lang: Literal["ja", "en", "ko", "zh"] = "ja"


class OcrRegionResponse(BaseModel):
    source_text: str = ""
    confidence: float = 0.0


class InpaintMaskRequest(BaseModel):
    folder_path: str
    page_id: str
    target_lang: str = "vi"
    mask_png_base64: str
    mode: Literal["inpaint", "restore"] = "inpaint"

    @field_validator("target_lang")
    @classmethod
    def validate_target_lang(cls, value: str) -> str:
        return canonical_target_language(value)
