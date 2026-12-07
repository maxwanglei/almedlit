"""Versioned, UI-safe contracts shared by training model types and tasks.

The objects in this module deliberately contain only data.  A model plugin may
declare which of the supported panel primitives it can populate, but it cannot
send executable frontend code or HTML through a descriptor.
"""

from __future__ import annotations

import re
import re._constants as _re_constants
import re._parser as _re_parser
from enum import StrEnum
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator


def accumulation_group_size(
    batch_number: int,
    total_batches: int,
    accumulation_steps: int,
) -> int:
    """Return the batch count in a 1-indexed gradient-accumulation window."""

    group_start = ((batch_number - 1) // accumulation_steps) * accumulation_steps
    return min(accumulation_steps, total_batches - group_start)


def validate_safe_token_regex(
    pattern: str,
    *,
    field_name: str = "token_pattern",
    max_length: int = 256,
) -> str:
    """Reject empty, invalid, backreferencing, or catastrophic ReDoS token regexes."""

    if not pattern or len(pattern) > max_length:
        raise ValueError(f"{field_name} must be between 1 and {max_length} characters")
    try:
        re.compile(pattern)
        parsed = _re_parser.parse(pattern)
    except re.error as exc:
        raise ValueError(f"{field_name} must be a valid regular expression") from exc

    def _walk(nodes, *, in_repeat: bool) -> None:
        for op, av in nodes:
            if op in {
                _re_constants.MAX_REPEAT,
                _re_constants.MIN_REPEAT,
                _re_constants.POSSESSIVE_REPEAT,
            }:
                _min_count, max_count, child = av
                if in_repeat:
                    raise ValueError(f"{field_name} cannot contain nested quantifiers")
                repeats_multiple = (
                    max_count == _re_constants.MAXREPEAT or max_count > 1
                )
                _walk(child, in_repeat=repeats_multiple)
            elif op == _re_constants.BRANCH:
                if in_repeat:
                    raise ValueError(f"{field_name} cannot contain quantified alternations")
                _, branches = av
                for branch in branches:
                    _walk(branch, in_repeat=in_repeat)
            elif op == _re_constants.SUBPATTERN:
                _, _, _, child = av
                _walk(child, in_repeat=in_repeat)
            elif op == _re_constants.ATOMIC_GROUP:
                _walk(av, in_repeat=in_repeat)
            elif op in {_re_constants.ASSERT, _re_constants.ASSERT_NOT}:
                if in_repeat:
                    raise ValueError(f"{field_name} cannot contain quantified lookarounds")
                _, child = av
                _walk(child, in_repeat=in_repeat)
            elif op in {_re_constants.GROUPREF, _re_constants.GROUPREF_EXISTS}:
                raise ValueError(f"{field_name} cannot contain backreferences")

    _walk(parsed, in_repeat=False)
    return pattern


class ModelFamily(StrEnum):
    CONVENTIONAL_ML = "conventional_ml"
    DEEP_LEARNING = "deep_learning"
    LLM_FINETUNE = "llm_finetune"


class AvailabilityStatus(StrEnum):
    AVAILABLE = "available"
    EXPERIMENTAL = "experimental"
    UNAVAILABLE = "unavailable"


class PanelKind(StrEnum):
    METRIC_CARDS = "metric_cards"
    LINE_CHART = "line_chart"
    BAR_CHART = "bar_chart"
    CONFUSION_MATRIX = "confusion_matrix"
    DISTRIBUTION = "distribution"
    TABLE = "table"


class ContractModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class AvailabilityDescriptor(ContractModel):
    status: AvailabilityStatus
    reason: str | None = None
    missing_dependencies: tuple[str, ...] = ()
    synthetic_available: bool = False

    @computed_field
    @property
    def available(self) -> bool:
        return self.status in {
            AvailabilityStatus.AVAILABLE,
            AvailabilityStatus.EXPERIMENTAL,
        }


class ModelCapabilities(ContractModel):
    train: bool = True
    predict: bool = True
    resume: bool = False
    target_conditioning: bool = True
    supported_devices: tuple[str, ...] = ("cpu",)
    supported_compute_backends: tuple[str, ...] = ("local", "ssh_slurm")
    artifact_formats: tuple[str, ...]
    required_worker_dependencies: tuple[str, ...] = ()
    requires_device_preflight: bool = False
    produces_sentence_scores: bool = False
    produces_sequence_labels: bool = True


class MetricDescriptor(ContractModel):
    key: str = Field(min_length=1, max_length=160)
    label: str = Field(min_length=1, max_length=160)
    direction: Literal["maximize", "minimize", "none"] = "maximize"
    value_type: Literal["ratio", "count", "seconds", "bytes", "number"] = "ratio"
    comparable: bool = True
    nullable: bool = True
    description: str = ""


class PanelDescriptor(ContractModel):
    key: str = Field(min_length=1, max_length=120)
    label: str = Field(min_length=1, max_length=160)
    kind: PanelKind
    data_keys: tuple[str, ...] = ()
    optional: bool = False

    @field_validator("data_keys")
    @classmethod
    def reject_executable_panel_payloads(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        for value in values:
            lowered = value.lower()
            if "<script" in lowered or "javascript:" in lowered or "data:text/html" in lowered:
                raise ValueError("Panel descriptors may reference data keys only")
        return values


class ModelTypeDescriptor(ContractModel):
    schema_version: Literal["model-type-descriptor-v1"] = "model-type-descriptor-v1"
    key: str = Field(min_length=1, max_length=120, pattern=r"^[a-z][a-z0-9_]*$")
    label: str = Field(min_length=1, max_length=160)
    family: ModelFamily
    model_kind: str = Field(min_length=1, max_length=80)
    task_type: str = Field(min_length=1, max_length=120)
    description: str = ""
    implementation_status: Literal["implemented", "experimental", "planned"]
    availability: AvailabilityDescriptor
    capabilities: ModelCapabilities
    config_schema: dict
    metrics: tuple[MetricDescriptor, ...] = ()
    panels: tuple[PanelDescriptor, ...] = ()


class TaskContractDescriptor(ContractModel):
    schema_version: Literal["task-contract-descriptor-v1"] = (
        "task-contract-descriptor-v1"
    )
    key: str = Field(min_length=1, max_length=120, pattern=r"^[a-z][a-z0-9_]*$")
    contract_version: str = Field(min_length=1, max_length=40)
    label: str = Field(min_length=1, max_length=160)
    task_type: str = Field(min_length=1, max_length=120)
    prediction_schema_version: str = Field(min_length=1, max_length=120)
    evaluator_version: str = Field(min_length=1, max_length=120)
    metric_suite_version: str = Field(min_length=1, max_length=120)
    selection_metric: str = Field(min_length=1, max_length=160)
    selection_tiebreakers: tuple[str, ...] = ()
    metrics: tuple[MetricDescriptor, ...]


@runtime_checkable
class ModelTypePlugin(Protocol):
    key: str
    task_type: str

    @property
    def descriptor(self) -> ModelTypeDescriptor: ...

    def validate_config(self, config: dict): ...

    def build_model(self, config: dict): ...

    def build_dataset(self, *args, **kwargs): ...

    def train(self, *args, **kwargs): ...

    def fit(self, *args, **kwargs): ...

    def evaluate(self, *args, **kwargs): ...

    def predict(self, *args, **kwargs): ...

    def package(self, *args, **kwargs): ...

    def load(self, *args, **kwargs): ...


@runtime_checkable
class TaskEvaluator(Protocol):
    descriptor: TaskContractDescriptor

    def evaluate(self, *args, **kwargs): ...
