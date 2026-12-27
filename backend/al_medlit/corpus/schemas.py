import json
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_DOCUMENT_TITLE_LENGTH = 2_000
MAX_DOCUMENT_TEXT_LENGTH = 2_000_000
MAX_DOCUMENT_METADATA_BYTES = 1_048_576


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


class DocumentBase(BaseModel):
    project_id: int
    external_id: str | None = None
    title: str | None = None
    text: str
    source: str | None = None
    metadata_: dict = Field(default_factory=dict)


class DocumentCreate(DocumentBase):
    project_id: int = Field(ge=1)
    external_id: str | None = Field(default=None, max_length=255)
    title: str | None = Field(default=None, max_length=MAX_DOCUMENT_TITLE_LENGTH)
    text: str = Field(max_length=MAX_DOCUMENT_TEXT_LENGTH)
    source: str | None = Field(default=None, max_length=100)

    @field_validator("external_id", "title", "text", "source")
    @classmethod
    def validate_text_fields(cls, value: str | None, info) -> str | None:
        if value is not None:
            _validate_clean_string(value, info.field_name)
        return value

    @field_validator("metadata_")
    @classmethod
    def validate_metadata_size(cls, value: dict) -> dict:
        """Reject NUL/surrogates, non-finite JSON values, and oversized metadata."""
        _validate_clean_json(value, "metadata_")
        try:
            encoded = json.dumps(value, allow_nan=False, separators=(",", ":")).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ValueError("metadata_ must contain valid finite JSON") from exc
        if len(encoded) > MAX_DOCUMENT_METADATA_BYTES:
            raise ValueError(
                f"metadata_ must be at most {MAX_DOCUMENT_METADATA_BYTES} bytes"
            )
        return value


class DocumentRead(DocumentBase):
    id: int
    active_structure_version_id: int | None = None
    sentences: list[list[int]] = Field(default_factory=list)

    model_config = {"from_attributes": True}


class DocumentSummaryRead(BaseModel):
    id: int
    project_id: int
    external_id: str | None
    title: str | None
    source: str | None
    metadata_: dict
    active_structure_version_id: int | None

    model_config = {"from_attributes": True}

    @field_validator("metadata_", mode="before")
    @classmethod
    def strip_structure_source(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            return {k: v for k, v in value.items() if k != "structure_source"}
        return value


class StructureVersionRead(BaseModel):
    id: int
    document_id: int
    version: int
    segmenter_name: str
    segmenter_version: str
    source_hash: str
    text_length: int
    status: str
    created_at: datetime

    model_config = {"from_attributes": True}


class TableSectionLocator(BaseModel):
    model_config = ConfigDict(extra="allow")

    table_id: str = Field(min_length=1)
    headers: list[Any] = Field(default_factory=list)
    rows: list[list[Any] | dict[str, Any]] = Field(default_factory=list)

    @field_validator("table_id")
    @classmethod
    def require_non_blank_table_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("table_id must be a non-empty string")
        return value


class DocumentSectionRead(BaseModel):
    id: int
    ordinal: int
    title: str | None = None
    path: list[str] = Field(default_factory=list)
    kind: str
    start_offset: int
    end_offset: int
    locator: dict = Field(default_factory=dict)

    model_config = {"from_attributes": True}

    @model_validator(mode="after")
    def validate_table_locator(self) -> "DocumentSectionRead":
        if self.kind == "table":
            TableSectionLocator.model_validate(self.locator)
        return self


class DocumentParagraphRead(BaseModel):
    id: int
    section_id: int
    ordinal: int
    section_ordinal: int
    start_offset: int
    end_offset: int
    locator: dict = Field(default_factory=dict)

    model_config = {"from_attributes": True}


class DocumentSentenceRead(BaseModel):
    id: int
    section_id: int
    paragraph_id: int
    ordinal: int
    paragraph_ordinal: int
    start_offset: int
    end_offset: int
    text: str


class StructureRangeRead(BaseModel):
    start_ordinal: int
    end_ordinal: int
    total_sentences: int
    has_more: bool


class DocumentStructureRead(BaseModel):
    document_id: int
    active_structure_version_id: int | None
    structure_version: StructureVersionRead
    range: StructureRangeRead
    sections: list[DocumentSectionRead] = Field(default_factory=list)
    paragraphs: list[DocumentParagraphRead] = Field(default_factory=list)
    sentences: list[DocumentSentenceRead] = Field(default_factory=list)


class StructureRebuildRequest(BaseModel):
    activate: bool = True
