"""Pydantic request and response models of the HTTP API."""

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator

from ..core.jobs import JobError
from ..core.sessions import SessionState
from ..results.annotations import AnnotationOperation
from ..results.exports import ExportState
from ..results.predictions import PredictionKind


class ErrorResponse(BaseModel):
    error: JobError


class PredictionResponse(BaseModel):
    id: str  # one per model run
    task: str
    # Which package produced it: "id", "name", "task", "classes", "output_kind", "output_resolution", "input_channels",
    # "version" (SHA-256 of the weights) if known, "channel_map" if chosen by hand. Empty for imported workspaces without it.
    model: dict[str, Any]
    kind: PredictionKind
    classes: list[str]
    background_class: str | None
    resolution: float


class SignalResponse(BaseModel):
    id: str
    label: str
    unit: str
    sample_rate: float


class SessionResponse(BaseModel):
    id: str
    state: SessionState
    predictions: list[PredictionResponse]
    created_at: datetime
    last_accessed_at: datetime
    expires_at: datetime
    duration: float | None = None
    recording_start: datetime | None = None
    # From the EDF+ header, if stated: "sex" as written and "age" in years.
    patient: dict[str, int | str] = {}


class SignalListResponse(BaseModel):
    signals: list[SignalResponse]


class SignalDataResponse(BaseModel):
    signal: str
    unit: str
    sample_rate: float
    start: float
    end: float
    downsampled: bool
    points: list[tuple[float, float]]


class CorrectionRequest(BaseModel):
    operation: AnnotationOperation
    task: str | None = None
    start: float | None = None
    end: float | None = None
    label: str | None = None
    event_id: str | None = None
    edit_id: str | None = None


class CorrectionResponse(BaseModel):
    edit_id: str
    operation: AnnotationOperation
    created_at: datetime
    task: str | None = None
    start: float | None = None
    end: float | None = None
    label: str | None = None
    event_id: str | None = None
    reverted_edit_id: str | None = None


class CorrectionListResponse(BaseModel):
    edits: list[CorrectionResponse]
    labels: list[CorrectionResponse]
    events: list[CorrectionResponse]
    deleted_events: list[CorrectionResponse]


class InferenceRequest(BaseModel):
    models: list[str]
    # Per model, input channel -> signal ID. Covers every input of a listed model;
    # models not listed are matched by the names in their package.
    channel_map: dict[str, dict[str, str]] = {}


class ModelResponse(BaseModel):
    id: str
    name: str
    task: str
    classes: list[str]
    input_channels: list[str]
    # Per input channel, the EDF signal names its package accepts.
    channel_aliases: dict[str, list[str]]
    output_kind: PredictionKind
    output_resolution: float


class ModelListResponse(BaseModel):
    models: list[ModelResponse]


class ExportMode(str, Enum):
    RESULTS = "results"
    WORKSPACE = "workspace"


class ExportInclude(BaseModel):
    predictions: bool = True
    probabilities: bool = True
    corrections: bool = True
    metadata: bool = True


class ExportRequest(BaseModel):
    # results: a JSON result document; workspace: a re-importable .sleepwalker.zip archive.
    mode: ExportMode
    include: ExportInclude = Field(default_factory=ExportInclude)

    @model_validator(mode="after")
    def validate_include(self) -> "ExportRequest":
        if self.mode == ExportMode.WORKSPACE and not all(self.include.model_dump().values()):
            raise ValueError("Workspace exports must include all data to allow restoration.")

        return self


class ExportResponse(BaseModel):
    id: str
    job_id: str
    state: ExportState
    mode: ExportMode
    size: int | None = None
    created_at: datetime
    expires_at: datetime
