from collections.abc import Mapping
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from al_medlit.annotation.types import (
    AnnotationSource,
    AnnotationStatus,
    AnnotationType,
    CorrectionSeverity,
    CorrectionSource,
)
from al_medlit.evidence.schemas import EvidenceBlockPayloadV1, EvidenceBlockRead


def _validate_clean_string(value: str, field_name: str) -> str:
    if "\x00" in value:
        raise ValueError(f"{field_name} must not contain NUL bytes")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(
            f"{field_name} must not contain lone UTF-16 surrogates"
        ) from exc
    return value


def _validate_clean_json(value: Any, field_name: str) -> None:
    if isinstance(value, str):
        _validate_clean_string(value, field_name)
    elif isinstance(value, Mapping):
        for key, item in value.items():
            if isinstance(key, str):
                _validate_clean_string(key, f"{field_name} key")
            _validate_clean_json(item, field_name)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _validate_clean_json(item, field_name)


class AnnotationBase(BaseModel):
    project_id: int
    document_id: int
    annotation_type: AnnotationType
    label: str
    start_offset: int | None = None
    end_offset: int | None = None
    text_span: str | None = None
    source: AnnotationSource = "human"
    status: AnnotationStatus = "draft"
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    annotator_user_id: int | None = None
    annotator_id: str | None = None
    model_checkpoint_id: str | None = None
    guideline_version_id: int | None = None
    structure_version_id: int | None = None
    head_annotation_id: int | None = None
    tail_annotation_id: int | None = None
    evidence: dict = Field(default_factory=dict)
    attributes: dict = Field(default_factory=dict)
    evidence_block: EvidenceBlockPayloadV1 | None = None


class AnnotationCreate(AnnotationBase):
    project_id: int = Field(ge=1)
    document_id: int = Field(ge=1)
    label: str = Field(min_length=1, max_length=120)
    annotator_id: str | None = Field(default=None, min_length=1, max_length=120)
    model_checkpoint_id: str | None = Field(default=None, min_length=1, max_length=255)

    @field_validator("label", "text_span", "annotator_id", "model_checkpoint_id")
    @classmethod
    def validate_clean_text_fields(cls, value: str | None, info) -> str | None:
        if value is not None:
            _validate_clean_string(value, info.field_name)
        return value

    @field_validator("attributes", "evidence")
    @classmethod
    def validate_clean_json_fields(cls, value: dict, info) -> dict:
        _validate_clean_json(value, info.field_name)
        return value

    @field_validator("evidence_block")
    @classmethod
    def validate_clean_evidence_block(
        cls, value: EvidenceBlockPayloadV1 | None
    ) -> EvidenceBlockPayloadV1 | None:
        if value is not None:
            if value.note is not None:
                _validate_clean_string(value.note, "evidence_block.note")
            for item in value.labels:
                _validate_clean_string(item, "evidence_block.labels")
        return value


class AnnotationUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str | None = Field(default=None, min_length=1, max_length=120)
    start_offset: int | None = None
    end_offset: int | None = None
    text_span: str | None = None
    status: AnnotationStatus | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    head_annotation_id: int | None = None
    tail_annotation_id: int | None = None
    evidence: dict | None = None
    attributes: dict | None = None
    expected_revision: int | None = Field(default=None, ge=1)
    evidence_block: EvidenceBlockPayloadV1 | None = None

    @field_validator("label", "text_span")
    @classmethod
    def validate_clean_text_fields(cls, value: str | None, info) -> str | None:
        if value is not None:
            _validate_clean_string(value, info.field_name)
        return value

    @field_validator("attributes", "evidence")
    @classmethod
    def validate_clean_json_fields(cls, value: dict | None, info) -> dict | None:
        if value is not None:
            _validate_clean_json(value, info.field_name)
        return value

    @field_validator("evidence_block")
    @classmethod
    def validate_clean_evidence_block(
        cls, value: EvidenceBlockPayloadV1 | None
    ) -> EvidenceBlockPayloadV1 | None:
        if value is not None:
            if value.note is not None:
                _validate_clean_string(value.note, "evidence_block.note")
            for item in value.labels:
                _validate_clean_string(item, "evidence_block.labels")
        return value

    @model_validator(mode="after")
    def reject_null_for_non_nullable_fields(self) -> "AnnotationUpdate":
        for field in ("label", "status", "evidence", "attributes"):
            if field in self.model_fields_set and getattr(self, field) is None:
                raise ValueError(f"{field} cannot be null")
        return self


class AnnotationRead(AnnotationBase):
    id: int
    created_at: datetime
    updated_at: datetime
    evidence_block: EvidenceBlockRead | None = None

    model_config = {"from_attributes": True}


class EvidenceCommandResult(BaseModel):
    command_group_key: str
    status: Literal["applied", "undone"]
    annotations: list[AnnotationRead]


class EvidenceCommandSummary(BaseModel):
    command_group_key: str
    operation: str
    status: Literal["applied", "undone"]
    project_id: int
    document_id: int
    target_version_id: int
    structure_version_id: int
    guideline_version_id: int | None
    actor_user_id: int | None
    created_at: datetime


class AnnotationCorrectionBase(BaseModel):
    project_id: int
    document_id: int
    original_annotation_id: int | None = None
    corrected_annotation_id: int | None = None
    correction_source: CorrectionSource = "human"
    correction_note: str | None = None
    error_type: str | None = None
    severity: CorrectionSeverity = "medium"
    metadata_: dict = Field(default_factory=dict)


class AnnotationCorrectionCreate(AnnotationCorrectionBase):
    project_id: int = Field(ge=1)
    document_id: int = Field(ge=1)
    original_annotation_id: int | None = Field(default=None, ge=1)
    corrected_annotation_id: int | None = Field(default=None, ge=1)
    correction_note: str | None = Field(default=None, max_length=10_000)
    error_type: str | None = Field(default=None, min_length=1, max_length=120)

    @field_validator("correction_note", "error_type")
    @classmethod
    def validate_clean_text_fields(cls, value: str | None, info) -> str | None:
        if value is not None:
            _validate_clean_string(value, info.field_name)
        return value

    @field_validator("metadata_")
    @classmethod
    def validate_clean_metadata(cls, value: dict) -> dict:
        _validate_clean_json(value, "metadata_")
        return value


class AnnotationCorrectionRead(AnnotationCorrectionBase):
    id: int
    created_by_user_id: int | None = None

    model_config = {"from_attributes": True}
