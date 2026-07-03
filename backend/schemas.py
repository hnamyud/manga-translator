from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class SettingsResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    providers: dict
    iopaint_port: int
    default_provider: str
    default_style: str


class SaveSettingsRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    providers: dict
    iopaint_port: int = 8081
    default_provider: str = "anthropic"
    default_style: str = "scanlation"


class TranslateJobRequest(BaseModel):
    folder_path: str
    style: str = "scanlation"
    provider: str = "anthropic"


class TranslateJobResponse(BaseModel):
    job_id: str


class BubbleTranslation(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int
    text_jp: str
    text_vi: str

    def __eq__(self, other: object) -> bool:
        if isinstance(other, BubbleTranslation):
            return self.model_dump() == other.model_dump()
        if isinstance(other, dict):
            return self.model_dump() == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash(tuple(self.model_dump().items()))


class JobEvent(BaseModel):
    type: str
    job_id: str
    page: int | None = None
    total: int | None = None
    message: str = ""
    image_path: str | None = None
    error: str | None = None
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    page_name: str | None = None
    source_image_path: str | None = None
    bubbles: list[BubbleTranslation] | None = None
    page_id: str | None = None


class ExportRequest(BaseModel):
    folder_path: str
    format: str = "CBZ"


class ExportResponse(BaseModel):
    archive_path: str


class SavePageMetadataRequest(BaseModel):
    folder_path: str
    page_id: str
    metadata: dict


class RegeneratePageRequest(BaseModel):
    folder_path: str
    page_id: str
    target_lang: str = "vi"
    style: str = "scanlation"
    provider: str = "anthropic"
    translate_missing: bool = False
