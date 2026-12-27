"""Built-in operating modes for active learning, co-learning, auditing, and gold sampling."""

from __future__ import annotations

from .contracts import OperatingModeDescriptor
from .registries import OperatingModeRegistry

BUILTIN_OPERATING_MODES: tuple[OperatingModeDescriptor, ...] = (
    OperatingModeDescriptor(
        key="rapid_exploration",
        label="Rapid Exploration",
        description=(
            "Fast deterministic or uniform exploration with immediate model suggestions "
            "and no propensity floor obligation."
        ),
        default_sampling_law="deterministic_top_k",
        default_epsilon_floor=None,
        default_assistance_policy="immediate_suggestions",
        lock_assistance_policy=False,
        require_positive_propensity=False,
        require_pool_governance=False,
        enable_review_timers=False,
        enable_error_tagging=False,
    ),
    OperatingModeDescriptor(
        key="guided_co_learning",
        label="Guided Co-Learning",
        description=(
            "Positive-propensity active co-learning with first-pass blinding before "
            "revealing model feedback and structured error tagging."
        ),
        default_sampling_law="poisson_pps",
        default_epsilon_floor=0.05,
        default_assistance_policy="reveal_after_first_pass",
        lock_assistance_policy=False,
        require_positive_propensity=True,
        require_pool_governance=False,
        enable_review_timers=False,
        enable_error_tagging=True,
    ),
    OperatingModeDescriptor(
        key="certified_audit",
        label="Certified Audit",
        description=(
            "Design-based audit mode requiring positive inclusion probabilities, "
            "three-pool holdout governance, review timers, and error tagging."
        ),
        default_sampling_law="poisson_pps",
        default_epsilon_floor=0.02,
        default_assistance_policy="reveal_after_first_pass",
        lock_assistance_policy=False,
        require_positive_propensity=True,
        require_pool_governance=True,
        enable_review_timers=True,
        enable_error_tagging=True,
    ),
    OperatingModeDescriptor(
        key="blind_gold_sampling",
        label="Blind Gold Sampling",
        description=(
            "Stratified positive-propensity sampling with locked blind human annotation "
            "for unbiased gold benchmark construction."
        ),
        default_sampling_law="stratified_propensity",
        default_epsilon_floor=0.02,
        default_assistance_policy="blind",
        lock_assistance_policy=True,
        require_positive_propensity=True,
        require_pool_governance=False,
        enable_review_timers=False,
        enable_error_tagging=False,
    ),
)


def register_builtin_operating_modes(registry: OperatingModeRegistry) -> None:
    for descriptor in BUILTIN_OPERATING_MODES:
        registry.register(descriptor, replace=True)
