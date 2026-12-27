"""Typed contracts and plugin protocols for multi-mode active-learning acquisition."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from al_medlit.workflow import models

PluginKind = Literal["signal_producer", "utility", "sampling_law", "certificate"]
BudgetMode = Literal["count", "expert_minutes"]
UnitMode = Literal["item", "group"]


@dataclass(frozen=True)
class OperatingModeDescriptor:
    key: str
    label: str
    description: str
    default_sampling_law: str
    default_epsilon_floor: float | None
    default_assistance_policy: str
    lock_assistance_policy: bool = False
    require_positive_propensity: bool = False
    require_pool_governance: bool = False
    enable_review_timers: bool = False
    enable_error_tagging: bool = False


@dataclass(frozen=True)
class PluginDescriptor:
    key: str
    kind: PluginKind
    label: str
    description: str
    compatible_task_kinds: tuple[str, ...] = ()
    parameter_schema: dict[str, Any] = field(default_factory=dict)
    required_signals: tuple[str, ...] = ()
    supports_group_units: bool = True
    certified_propensity: bool = False


@dataclass(frozen=True)
class UtilityContext:
    db: Session
    run: models.SelectionRun
    eligible_items: Sequence[models.DatasetItem]
    candidates: Sequence[models.FeedbackCandidate]
    parameters: Mapping[str, Any]


@dataclass(frozen=True)
class ScoredUnit:
    unit_key: str
    dataset_item_ids: tuple[int, ...]
    utility: float
    predicted_minutes: float
    stratum: str | None
    reason: dict[str, Any]


@dataclass(frozen=True)
class SamplingBudget:
    budget_mode: BudgetMode = "count"
    max_units: int | None = None
    max_expert_minutes: float | None = None


@dataclass(frozen=True)
class SampledUnit:
    unit: ScoredUnit
    rank: int
    inclusion_probability: float
    ipw_weight: float | None
    sampling_metadata: dict[str, Any]


@runtime_checkable
class SignalProducerPlugin(Protocol):
    key: str

    @property
    def descriptor(self) -> PluginDescriptor: ...

    def produce(
        self,
        context: UtilityContext,
    ) -> Mapping[int, Mapping[str, Any]]: ...


@runtime_checkable
class AcquisitionUtilityPlugin(Protocol):
    key: str

    @property
    def descriptor(self) -> PluginDescriptor: ...

    def score(
        self,
        context: UtilityContext,
    ) -> Sequence[tuple[models.DatasetItem, float, dict[str, Any]]]: ...


@runtime_checkable
class SamplingLawPlugin(Protocol):
    key: str

    @property
    def descriptor(self) -> PluginDescriptor: ...

    def sample(
        self,
        units: Sequence[ScoredUnit],
        *,
        budget: SamplingBudget,
        seed: int,
        epsilon_floor: float | None = None,
        parameters: Mapping[str, Any] | None = None,
    ) -> Sequence[SampledUnit]: ...


@runtime_checkable
class CertificateEvaluatorPlugin(Protocol):
    key: str

    @property
    def descriptor(self) -> PluginDescriptor: ...

    def evaluate(
        self,
        sampled_units: Sequence[SampledUnit],
        *,
        outcomes: Mapping[str, float],
        total_eligible_units: int,
        parameters: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]: ...
