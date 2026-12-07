import re
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from al_medlit.annotation.types import (
    REGISTRY as ANNOTATION_TYPE_REGISTRY,
)
from al_medlit.annotation.types import (
    AnnotationType,
)

KNOWN_ANNOTATION_TYPES = frozenset(ANNOTATION_TYPE_REGISTRY)
_HEX_COLOR_RE = re.compile(
    r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$"
)
_NAMED_COLOR_RE = re.compile(r"^[a-zA-Z]{3,32}$")
_NUM_PCT = r"\d{1,3}(?:\.\d+)?%?"
_PCT = r"\d{1,3}(?:\.\d+)?%"
_ALPHA = r"(?:0(?:\.\d+)?|1(?:\.0+)?|\.\d+|\d{1,3}(?:\.\d+)?%)"
_RGB_COLOR_RE = re.compile(
    rf"^rgba?\([ ]*{_NUM_PCT}[ ]*(?:"
    rf",[ ]*{_NUM_PCT}[ ]*,[ ]*{_NUM_PCT}(?:[ ]*,[ ]*{_ALPHA})?"
    rf"|[ ]+{_NUM_PCT}[ ]+{_NUM_PCT}(?:[ ]*/[ ]*{_ALPHA})?"
    rf")[ ]*\)$",
    re.IGNORECASE,
)
_HSL_COLOR_RE = re.compile(
    rf"^hsla?\([ ]*-?\d{{1,3}}(?:\.\d+)?(?:deg|rad|grad|turn)?[ ]*(?:"
    rf",[ ]*{_PCT}[ ]*,[ ]*{_PCT}(?:[ ]*,[ ]*{_ALPHA})?"
    rf"|[ ]+{_PCT}[ ]+{_PCT}(?:[ ]*/[ ]*{_ALPHA})?"
    rf")[ ]*\)$",
    re.IGNORECASE,
)
AnnotationValidationMode = Literal["strict", "relaxed"]
TaskAssignmentStatus = Literal[
    "assigned",
    "in_progress",
    "submitted",
    "adjudication_ready",
    "adjudicated",
    "completed",
    "blocked",
    "withdrawn",
]


class LabelDef(BaseModel):
    name: str
    color: str = "#888888"
    description: str | None = None

    @field_validator("color")
    @classmethod
    def validate_color(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or any(ch in "\r\n\t\v\f" for ch in cleaned):
            raise ValueError(
                "Label color must be a valid hex, rgb/rgba, hsl/hsla, or named CSS color"
            )
        if not (
            _HEX_COLOR_RE.fullmatch(cleaned)
            or _NAMED_COLOR_RE.fullmatch(cleaned)
            or _RGB_COLOR_RE.fullmatch(cleaned)
            or _HSL_COLOR_RE.fullmatch(cleaned)
        ):
            raise ValueError(
                "Label color must be a valid hex, rgb/rgba, hsl/hsla, or named CSS color"
            )
        return cleaned


class LabelSet(BaseModel):
    labels: dict[str, list[LabelDef]] = Field(default_factory=dict)

    model_config = {"extra": "forbid"}

    @model_validator(mode="before")
    @classmethod
    def normalize_legacy_shape(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value

        normalized = dict(value)
        normalized.pop("annotation_types", None)

        labels = normalized.get("labels")
        if isinstance(labels, list):
            normalized["labels"] = {"entity": labels}

        return normalized

    @model_validator(mode="after")
    def validate_annotation_type_keys(self) -> "LabelSet":
        unknown = set(self.labels) - KNOWN_ANNOTATION_TYPES
        if unknown:
            unknown_list = ", ".join(sorted(unknown))
            raise ValueError(
                f"Unknown annotation_type keys in labels: {unknown_list}"
            )
        return self


_DEFAULT_LABEL_COLOR = "#888888"


def _coerce_legacy_label_color(value: Any) -> str:
    """Coerce non-conforming persisted label colors to neutral gray on read."""
    if not isinstance(value, str):
        return _DEFAULT_LABEL_COLOR
    try:
        return LabelDef.validate_color(value)
    except ValueError:
        return _DEFAULT_LABEL_COLOR


def _sanitize_legacy_label_item(item: Any) -> Any:
    if isinstance(item, LabelDef):
        coerced = _coerce_legacy_label_color(item.color)
        if coerced == item.color:
            return item
        return item.model_copy(update={"color": coerced})
    if isinstance(item, dict) and "color" in item:
        coerced = _coerce_legacy_label_color(item["color"])
        if coerced == item["color"]:
            return item
        return {**item, "color": coerced}
    return item


def _sanitize_legacy_label_list(value: Any) -> Any:
    if not isinstance(value, list):
        return value
    return [_sanitize_legacy_label_item(item) for item in value]


def _sanitize_legacy_annotation_schema(value: Any) -> Any:
    """Sanitize legacy label colors across dict, LabelSet, and legacy list shapes."""
    if isinstance(value, LabelSet):
        sanitized_labels = {
            key: _sanitize_legacy_label_list(items)
            for key, items in value.labels.items()
        }
        return value.model_copy(update={"labels": sanitized_labels})
    if not isinstance(value, dict):
        return value
    labels = value.get("labels")
    if isinstance(labels, list):
        return {**value, "labels": _sanitize_legacy_label_list(labels)}
    if isinstance(labels, dict):
        sanitized_labels = {
            key: _sanitize_legacy_label_list(items)
            for key, items in labels.items()
        }
        return {**value, "labels": sanitized_labels}
    return value


class RelationConstraint(BaseModel):
    head: list[str] = Field(default_factory=list)
    tail: list[str] = Field(default_factory=list)

    model_config = {"extra": "forbid"}


class EvidenceBlockKeyboardShortcutsV1(BaseModel):
    create: str = "e"
    expand_start: str = "shift+arrowup"
    expand_end: str = "shift+arrowdown"
    contract_start: str = "alt+arrowup"
    contract_end: str = "alt+arrowdown"
    merge: str = "m"
    split: str = "s"
    delete: str = "delete"
    mark_reviewed: str = "r"
    cancel: str = "escape"

    model_config = {"extra": "forbid"}

    @field_validator("*", mode="before")
    @classmethod
    def normalize_shortcut(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("evidence-block keyboard shortcuts cannot be empty")
        return value.strip().lower().replace(" ", "")


class EvidenceBlockTaskSettingsV1(BaseModel):
    schema_version: Literal["1"] = "1"
    active_target_ids: list[int] = Field(default_factory=list)
    sentence_boundaries: bool = True
    multi_paragraph_allowed: bool = True
    cross_section_allowed: bool = False
    same_target_overlap_allowed: bool = False
    adjacency_allowed: bool = True
    soft_token_warning: int = Field(default=3072, ge=1)
    model_context_tokens: int = Field(default=4096, ge=1)
    window_overlap_tokens: int = Field(default=512, ge=0)
    review_scope: Literal["document"] = "document"
    keyboard_shortcuts: EvidenceBlockKeyboardShortcutsV1 = Field(
        default_factory=EvidenceBlockKeyboardShortcutsV1
    )

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def validate_token_limits(self) -> "EvidenceBlockTaskSettingsV1":
        if self.soft_token_warning > self.model_context_tokens:
            raise ValueError("soft_token_warning cannot exceed model_context_tokens")
        if self.window_overlap_tokens >= self.model_context_tokens:
            raise ValueError("window_overlap_tokens must be less than model_context_tokens")
        if len(self.active_target_ids) != len(set(self.active_target_ids)):
            raise ValueError("active_target_ids must not contain duplicates")
        configured_shortcuts = list(
            self.keyboard_shortcuts.model_dump(mode="json").values()
        )
        if len(configured_shortcuts) != len(set(configured_shortcuts)):
            raise ValueError("evidence-block keyboard shortcuts must be unique")
        return self


def validate_relation_constraint_settings(settings: dict) -> dict:
    constraints = settings.get("relation_constraints")
    if constraints is None:
        return settings
    if not isinstance(constraints, dict):
        raise ValueError("relation_constraints must be an object keyed by relation label")
    for label, constraint in constraints.items():
        try:
            RelationConstraint.model_validate(constraint)
        except ValidationError as exc:
            first_error = exc.errors()[0]
            raise ValueError(
                f"Invalid relation constraint for label '{label}': "
                f"{first_error['msg']}"
            ) from exc
    return settings


class ProjectTaskBase(BaseModel):
    annotation_type: AnnotationType
    display_name: str | None = None
    description: str | None = None
    enabled: bool = True
    sort_order: int = 0
    labels: list[LabelDef] = Field(default_factory=list)
    settings: dict = Field(default_factory=dict)

    @field_validator("settings")
    @classmethod
    def validate_task_settings(cls, value: dict) -> dict:
        return validate_relation_constraint_settings(value)

    @model_validator(mode="after")
    def validate_typed_settings(self) -> "ProjectTaskBase":
        if self.annotation_type == "evidence_block":
            self.settings = EvidenceBlockTaskSettingsV1.model_validate(
                self.settings
            ).model_dump()
        return self


class ProjectTaskCreate(ProjectTaskBase):
    display_name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=10_000)


class ProjectTaskUpdate(BaseModel):
    display_name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=10_000)
    enabled: bool | None = None
    sort_order: int | None = None
    labels: list[LabelDef] | None = None
    settings: dict | None = None

    @field_validator("settings")
    @classmethod
    def validate_task_settings(cls, value: dict | None) -> dict | None:
        if value is None:
            return value
        return validate_relation_constraint_settings(value)

    @model_validator(mode="after")
    def reject_null_for_non_nullable_fields(self) -> "ProjectTaskUpdate":
        for field in ("display_name", "enabled", "sort_order", "labels", "settings"):
            if field in self.model_fields_set and getattr(self, field) is None:
                raise ValueError(f"{field} cannot be null")
        return self


class ProjectTaskRead(ProjectTaskBase):
    id: int
    project_id: int
    display_name: str

    model_config = {"from_attributes": True}

    @field_validator("labels", mode="before")
    @classmethod
    def sanitize_legacy_label_colors(cls, value: Any) -> Any:
        return _sanitize_legacy_label_list(value)


class TaskAssignmentBase(BaseModel):
    task_id: int
    document_id: int
    assignee_user_id: int | None = None
    annotator_id: str | None = None
    target_version_id: int | None = None
    structure_version_id: int | None = None
    guideline_version_id: int | None = None
    status: TaskAssignmentStatus = "assigned"
    assigned_by_user_id: int | None = None
    assigned_by: str | None = None
    notes: str | None = None
    metadata_: dict = Field(default_factory=dict)


class TaskAssignmentCreate(TaskAssignmentBase):
    task_id: int = Field(ge=1)
    document_id: int = Field(ge=1)
    assignee_user_id: int | None = Field(default=None, ge=1)
    annotator_id: str | None = Field(default=None, min_length=1, max_length=120)
    target_version_id: int | None = Field(default=None, ge=1)
    structure_version_id: int | None = Field(default=None, ge=1)
    guideline_version_id: int | None = Field(default=None, ge=1)
    assigned_by_user_id: int | None = Field(default=None, ge=1)
    assigned_by: str | None = Field(default=None, min_length=1, max_length=120)
    notes: str | None = Field(default=None, max_length=10_000)


class TaskAssignmentUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    assignee_user_id: int | None = Field(default=None, ge=1)
    annotator_id: str | None = Field(default=None, min_length=1, max_length=120)
    status: TaskAssignmentStatus | None = None
    notes: str | None = Field(default=None, max_length=10_000)
    metadata_: dict | None = None

    @model_validator(mode="after")
    def reject_null_for_non_nullable_fields(self) -> "TaskAssignmentUpdate":
        for field in ("status", "metadata_"):
            if field in self.model_fields_set and getattr(self, field) is None:
                raise ValueError(f"{field} cannot be null")
        return self


class TaskAssignmentRead(TaskAssignmentBase):
    id: int
    project_id: int
    assignee_user_id: int
    annotator_id: str
    assignment_scope_key: str

    model_config = {"from_attributes": True}


class StatusCount(BaseModel):
    total: int
    by_status: dict[str, int]


class TaskProgress(StatusCount):
    task_id: int
    annotation_type: AnnotationType
    display_name: str


class TargetProgress(StatusCount):
    target_version_id: int
    target_id: int
    target_key: str
    target_name: str


class DocumentProgress(StatusCount):
    document_id: int


class AnnotatorProgress(StatusCount):
    assignee_user_id: int | None = None
    annotator_id: str


class ProjectProgressRead(StatusCount):
    project_id: int
    by_task: list[TaskProgress]
    by_document: list[DocumentProgress]
    by_annotator: list[AnnotatorProgress]
    by_target: list[TargetProgress] = Field(default_factory=list)


class ProjectBase(BaseModel):
    name: str
    description: str | None = None
    annotation_schema: LabelSet = Field(default_factory=LabelSet)
    annotation_validation_mode: AnnotationValidationMode = "relaxed"
    tasks: list[ProjectTaskCreate] = Field(default_factory=list)
    settings: dict = Field(default_factory=dict)
    workspace_id: int | None = None


class ProjectCreate(ProjectBase):
    name: str = Field(min_length=1, max_length=255)
    description: str | None = Field(default=None, max_length=10_000)
    workspace_id: int | None = Field(default=None, ge=1)


class ProjectUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=255)
    description: str | None = Field(default=None, max_length=10_000)
    annotation_validation_mode: AnnotationValidationMode | None = None
    settings: dict | None = None

    @model_validator(mode="after")
    def reject_null_for_non_nullable_fields(self) -> "ProjectUpdate":
        for field in ("name", "annotation_validation_mode", "settings"):
            if field in self.model_fields_set and getattr(self, field) is None:
                raise ValueError(f"{field} cannot be null")
        return self


class ProjectRead(ProjectBase):
    id: int
    tasks: list[ProjectTaskRead] = Field(default_factory=list)
    workflow_task_count: int = 0
    workflow_round_count: int = 0

    model_config = {"from_attributes": True}

    @field_validator("annotation_schema", mode="before")
    @classmethod
    def sanitize_legacy_annotation_schema_colors(cls, value: Any) -> Any:
        return _sanitize_legacy_annotation_schema(value)
