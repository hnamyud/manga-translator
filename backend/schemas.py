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


class JobEvent(BaseModel):
    type: str
    job_id: str
    page: int | None = None
    total: int | None = None
    message: str = ""
    image_path: str | None = None
    error: str | None = None
    progress: float = Field(default=0.0, ge=0.0, le=1.0)


class ExportRequest(BaseModel):
    folder_path: str
    format: str = "CBZ"


class ExportResponse(BaseModel):
    archive_path: str
