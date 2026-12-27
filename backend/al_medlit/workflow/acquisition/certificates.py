"""Design-based IPW Error Certificate, Blast-Radius Reuse Certificate, and Stopping Criteria."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from al_medlit.co_learning.error_guideline_learning.models import (
    ErrorPattern,
    GuidelineAtom,
    TrainingAction,
)
from al_medlit.core.database import register_models
from al_medlit.core.exceptions import ValidationError
from al_medlit.workflow import models

from .contracts import PluginDescriptor, SampledUnit, ScoredUnit
from .pool_governance import protected_pool_splits
from .registries import AcquisitionPluginRegistry, certificate_evaluators, sampling_laws
from .utilities_egl import canonical_task_output_signature

if TYPE_CHECKING:
    from sqlalchemy.orm import Session


def _finite_float(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValidationError(f"{label} must be a finite number")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValidationError(f"{label} must be a finite number")
    return parsed


def _unit_interval(value: Any, *, label: str) -> float:
    parsed = _finite_float(value, label=label)
    if parsed < 0.0 or parsed > 1.0:
        raise ValidationError(f"{label} must be in [0, 1]")
    return parsed


def _positive_propensity_floor(value: Any, *, label: str) -> float:
    parsed = _finite_float(value, label=label)
    if parsed <= 0.0 or parsed > 1.0:
        raise ValidationError(f"{label} must be in (0, 1]")
    return parsed


def _is_opportunistic_unit(
    sampled: SampledUnit,
    review_origins: Mapping[str, Any],
) -> bool:
    origin = review_origins.get(
        sampled.unit.unit_key,
        sampled.sampling_metadata.get(
            "review_origin",
            sampled.unit.reason.get("review_origin", "protocol_sampled"),
        ),
    )
    return str(origin) == "opportunistic"


def _validate_certified_sampling_law_key(raw_law_key: Any, *, unit_key: str) -> str:
    if not isinstance(raw_law_key, str) or not raw_law_key.strip():
        raise ValidationError(
            f"Protocol-sampled unit {unit_key!r} is missing a certified sampling_law"
        )
    law_key = raw_law_key.strip()
    if law_key == "deterministic_top_k":
        raise ValidationError(
            f"Unit {unit_key!r} came from deterministic_top_k, which does not "
            "provide certified positive propensities"
        )
    if law_key not in sampling_laws:
        raise ValidationError(
            f"Unknown sampling_law {law_key!r} for unit {unit_key!r}; design-based "
            "IPW requires a registered certified sampling law"
        )
    desc = sampling_laws.get_descriptor(law_key)
    if not desc.certified_propensity:
        raise ValidationError(
            f"Sampling law {law_key!r} for unit {unit_key!r} is not "
            "certified for design-based IPW estimation"
        )
    return law_key


def _validate_certified_sampled_unit(sampled: SampledUnit) -> float:
    meta_law = sampled.sampling_metadata.get("sampling_law")
    reason_law = sampled.unit.reason.get("sampling_law")
    primary_law = meta_law if meta_law is not None else reason_law
    _validate_certified_sampling_law_key(primary_law, unit_key=sampled.unit.unit_key)
    if meta_law is not None and reason_law is not None:
        _validate_certified_sampling_law_key(reason_law, unit_key=sampled.unit.unit_key)

    prob = sampled.inclusion_probability
    if (
        prob is None
        or isinstance(prob, bool)
        or not isinstance(prob, int | float)
        or not math.isfinite(float(prob))
        or float(prob) <= 0.0
        or float(prob) > 1.0 + 1e-12
    ):
        raise ValidationError(
            f"Protocol-sampled unit {sampled.unit.unit_key!r} requires positive "
            "inclusion_probability in (0, 1]"
        )
    return min(1.0, float(prob))


@dataclass(frozen=True)
class IpwErrorCertificatePlugin:
    key: str = "ipw_error_certificate"
    descriptor: PluginDescriptor = PluginDescriptor(
        key="ipw_error_certificate",
        kind="certificate",
        label="IPW Design-Based Error Certificate",
        description=(
            "Computes Hajek and Horvitz-Thompson IPW error-rate point estimates and "
            "finite-population Empirical-Bernstein upper confidence bounds over "
            "certified positive-propensity protocol-sampled units."
        ),
        parameter_schema={
            "properties": {
                "confidence_level": {"type": "number"},
                "target_ceiling": {"type": ["number", "null"]},
                "estimator": {"type": "string", "enum": ["hajek", "horvitz_thompson"]},
                "unit_mode": {"type": "string", "enum": ["item", "group"]},
                "epsilon_floor": {"type": "number"},
            }
        },
        certified_propensity=True,
    )

    def evaluate(
        self,
        sampled_units: Sequence[SampledUnit],
        *,
        outcomes: Mapping[str, float],
        total_eligible_units: int,
        parameters: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        params = parameters or {}
        if isinstance(total_eligible_units, bool) or not isinstance(total_eligible_units, int):
            raise ValidationError("total_eligible_units must be a positive integer")
        if total_eligible_units <= 0:
            raise ValidationError("total_eligible_units must be >= 1")

        confidence_level = _finite_float(
            params.get("confidence_level", 0.95),
            label="confidence_level",
        )
        if not 0.0 < confidence_level < 1.0:
            raise ValidationError("confidence_level must be strictly between 0 and 1")

        target_ceiling: float | None = None
        if params.get("target_ceiling") is not None:
            target_ceiling = _unit_interval(
                params["target_ceiling"],
                label="target_ceiling",
            )

        estimator = str(params.get("estimator", "hajek"))
        if estimator not in {"hajek", "horvitz_thompson"}:
            raise ValidationError("estimator must be 'hajek' or 'horvitz_thompson'")
        unit_mode = str(params.get("unit_mode", "item"))

        param_eps: float | None = None
        if "epsilon_floor" in params:
            param_eps = _positive_propensity_floor(
                params["epsilon_floor"],
                label="epsilon_floor",
            )

        raw_origins = params.get("review_origins")
        review_origins = raw_origins if isinstance(raw_origins, Mapping) else {}

        protocol_units: list[tuple[SampledUnit, float, float]] = []
        opportunistic_excluded = 0
        for sampled in sampled_units:
            if _is_opportunistic_unit(sampled, review_origins):
                opportunistic_excluded += 1
                continue
            prob = _validate_certified_sampled_unit(sampled)
            if sampled.unit.unit_key not in outcomes:
                raise ValidationError(
                    f"Missing observed error outcome for unit {sampled.unit.unit_key!r}"
                )
            y_val = _unit_interval(
                outcomes[sampled.unit.unit_key],
                label=f"Outcome for unit {sampled.unit.unit_key!r}",
            )
            protocol_units.append((sampled, prob, y_val))

        if not protocol_units:
            raise ValidationError(
                "IPW error certificate requires at least one protocol_sampled reviewed unit"
            )

        n_sampled = len(protocol_units)
        if n_sampled > total_eligible_units:
            raise ValidationError(
                f"There are more sampled units ({n_sampled}) than eligible units "
                f"({total_eligible_units}); the sampling frame does not match the pool"
            )
        all_probabilities_one = all(prob >= 1.0 - 1e-12 for _s, prob, _y in protocol_units)
        if all_probabilities_one and n_sampled < total_eligible_units:
            raise ValidationError(
                "Every sampled unit has inclusion probability 1, but "
                f"{total_eligible_units - n_sampled} of {total_eligible_units} eligible units "
                "were never sampled; the unsampled units had probability 0, so no "
                "design-based bound exists"
            )
        weights = [1.0 / prob for _s, prob, _y in protocol_units]
        weight_sum = sum(weights)
        weight_sq_sum = sum(w * w for w in weights)
        effective_n = (weight_sum * weight_sum) / max(weight_sq_sum, 1e-12)

        weighted_errors = sum(w * y for w, (_s, _p, y) in zip(weights, protocol_units, strict=True))
        hajek_est = min(1.0, max(0.0, weighted_errors / weight_sum))
        ht_raw = weighted_errors / float(total_eligible_units)
        ht_est = min(1.0, max(0.0, ht_raw))
        point_est = hajek_est if estimator == "hajek" else ht_est

        # Determine minimum population inclusion probability for finite-population Bernstein range
        min_pool_probs: list[float] = [prob for _s, prob, _y in protocol_units]
        for s, _prob, _y in protocol_units:
            has_min_p = "min_inclusion_probability" in s.sampling_metadata
            has_meta_eps = "epsilon_floor" in s.sampling_metadata
            if has_min_p:
                val_min_p = _positive_propensity_floor(
                    s.sampling_metadata["min_inclusion_probability"],
                    label=(
                        f"Unit {s.unit.unit_key!r} sampling_metadata.min_inclusion_probability"
                    ),
                )
                min_pool_probs.append(val_min_p)
            if has_meta_eps:
                val_eps = _positive_propensity_floor(
                    s.sampling_metadata["epsilon_floor"],
                    label=f"Unit {s.unit.unit_key!r} sampling_metadata.epsilon_floor",
                )
                if not has_min_p:
                    min_pool_probs.append(val_eps)

        if param_eps is not None and not any(
            "min_inclusion_probability" in s.sampling_metadata for s, _p, _y in protocol_units
        ):
            min_pool_probs.append(param_eps)

        p_min = min(min_pool_probs)
        is_full_census = n_sampled == total_eligible_units and all_probabilities_one

        if is_full_census:
            margin = 0.0
        else:
            delta = 1.0 - confidence_level
            log_term = math.log(3.0 / delta)
            norm_weights = [w / weight_sum for w in weights]
            dof_scale = float(n_sampled) / max(float(n_sampled - 1), 1.0)
            emp_var = (
                sum(
                    (nw * nw) * max(0.0, 1.0 - prob) * ((y - point_est) ** 2)
                    for nw, (_s, prob, y) in zip(norm_weights, protocol_units, strict=True)
                )
                * dof_scale
            )
            max_obs_range = max(
                nw * max(0.0, 1.0 - prob)
                for nw, (_s, prob, _y) in zip(norm_weights, protocol_units, strict=True)
            )
            tail_range = ((1.0 - p_min) / p_min) / max(float(total_eligible_units), weight_sum)
            b_max = max(max_obs_range, tail_range)
            margin = math.sqrt(2.0 * emp_var * log_term) + (7.0 / 3.0) * b_max * log_term

        upper_bound = min(1.0, max(point_est, point_est + margin))
        lower_bound = max(0.0, min(point_est, point_est - margin))

        repeat_unit_keys = set(params.get("repeat_error_units") or ())
        repeat_weighted = sum(
            w * (1.0 if (s.unit.unit_key in repeat_unit_keys and y > 0.0) else 0.0)
            for w, (s, _p, y) in zip(weights, protocol_units, strict=True)
        )
        repeat_error_count = sum(
            1.0 for s, _p, y in protocol_units if s.unit.unit_key in repeat_unit_keys and y > 0.0
        )
        repeat_error_rate = min(1.0, max(0.0, repeat_weighted / weight_sum))

        raw_error_sum = sum(y for _s, _p, y in protocol_units)
        errors_per_100 = (100.0 * raw_error_sum) / float(n_sampled)

        raw_seconds_map = params.get("review_seconds_by_unit")
        seconds_map = raw_seconds_map if isinstance(raw_seconds_map, Mapping) else {}
        total_seconds = sum(
            max(0.0, float(seconds_map.get(s.unit.unit_key, 0.0)))
            for s, _p, _y in protocol_units
            if not isinstance(seconds_map.get(s.unit.unit_key, 0.0), bool)
            and isinstance(seconds_map.get(s.unit.unit_key, 0.0), int | float)
        )
        raw_extra_seconds = params.get("extra_review_seconds", 0.0)
        if (
            not isinstance(raw_extra_seconds, bool)
            and isinstance(raw_extra_seconds, int | float)
            and math.isfinite(float(raw_extra_seconds))
            and float(raw_extra_seconds) > 0.0
        ):
            total_seconds += float(raw_extra_seconds)
        total_expert_hours = total_seconds / 3600.0
        errors_per_hour = (
            (raw_error_sum / total_expert_hours) if total_expert_hours > 0.0 else None
        )

        return {
            "certificate_kind": self.key,
            "unit_mode": unit_mode,
            "estimator": estimator,
            "point_estimate": point_est,
            "hajek_estimate": hajek_est,
            "horvitz_thompson_estimate": ht_est,
            "upper_bound": upper_bound,
            "lower_bound": lower_bound,
            "confidence_level": confidence_level,
            "target_ceiling": target_ceiling,
            "certified": (upper_bound <= target_ceiling) if target_ceiling is not None else None,
            "total_eligible_units": total_eligible_units,
            "reviewed_unit_count": n_sampled,
            "effective_sample_size": effective_n,
            "opportunistic_excluded_count": opportunistic_excluded,
            "raw_error_count": raw_error_sum,
            "repeat_error_count": repeat_error_count,
            "repeat_error_rate": repeat_error_rate,
            "errors_per_100_reviews": errors_per_100,
            "total_expert_hours": total_expert_hours,
            "errors_per_expert_hour": errors_per_hour,
        }


@dataclass(frozen=True)
class BlastRadiusCertificatePlugin:
    key: str = "blast_radius_certificate"
    descriptor: PluginDescriptor = PluginDescriptor(
        key="blast_radius_certificate",
        kind="certificate",
        label="Blast-Radius Partition & Review-Reuse Certificate",
        description=(
            "Partitions eligible units into unchanged U (v_{t+1} == v_t) and changed "
            "Delta (v_{t+1} != v_t), reuses historical protocol-sampled reviews in U, "
            "and combines stratified upper bounds."
        ),
        parameter_schema={
            "properties": {
                "unchanged_unit_keys": {"type": "array"},
                "changed_unit_keys": {"type": "array"},
                "prior_sampled_units": {"type": "array"},
                "prior_outcomes": {"type": "object"},
                "confidence_level": {"type": "number"},
                "target_ceiling": {"type": ["number", "null"]},
                "epsilon_floor": {"type": "number"},
            }
        },
        certified_propensity=True,
    )

    def evaluate(
        self,
        sampled_units: Sequence[SampledUnit],
        *,
        outcomes: Mapping[str, float],
        total_eligible_units: int,
        parameters: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        params = parameters or {}
        if isinstance(total_eligible_units, bool) or not isinstance(total_eligible_units, int):
            raise ValidationError("total_eligible_units must be a positive integer")
        if total_eligible_units <= 0:
            raise ValidationError("total_eligible_units must be >= 1")

        unchanged_keys = set(params.get("unchanged_unit_keys") or ())
        changed_keys = set(params.get("changed_unit_keys") or ())
        if unchanged_keys & changed_keys:
            raise ValidationError("Blast-radius unchanged U and changed Delta must be disjoint")

        n_unchanged = int(params.get("unchanged_count", len(unchanged_keys)))
        n_changed = int(params.get("changed_count", len(changed_keys)))
        # Units outside the pool of the round that would vouch for them have no review.
        n_uncovered = int(params.get("uncovered_count", 0))
        if (
            n_unchanged < 0
            or n_changed < 0
            or n_uncovered < 0
            or (n_unchanged + n_changed + n_uncovered) != total_eligible_units
        ):
            raise ValidationError(
                "Blast-radius partition sizes |U| + |Delta| + uncovered must equal "
                "total_eligible_units"
            )

        confidence_level = _finite_float(
            params.get("confidence_level", 0.95),
            label="confidence_level",
        )
        target_ceiling: float | None = None
        if params.get("target_ceiling") is not None:
            target_ceiling = _unit_interval(params["target_ceiling"], label="target_ceiling")

        param_eps: float | None = None
        if "epsilon_floor" in params:
            param_eps = _positive_propensity_floor(
                params["epsilon_floor"],
                label="epsilon_floor",
            )

        ipw_plugin = IpwErrorCertificatePlugin()

        prior_sampled: Sequence[SampledUnit] = params.get("prior_sampled_units") or ()
        prior_outcomes: Mapping[str, float] = params.get("prior_outcomes") or {}
        prior_origins: Mapping[str, Any] = params.get("prior_review_origins") or {}
        post_origins: Mapping[str, Any] = params.get("review_origins") or {}

        unchanged_sampled = [
            s for s in prior_sampled if not unchanged_keys or s.unit.unit_key in unchanged_keys
        ]
        delta_sampled = [
            s for s in sampled_units if not changed_keys or s.unit.unit_key in changed_keys
        ]

        base_ipw_params: dict[str, Any] = {
            "confidence_level": confidence_level,
            "estimator": params.get("estimator", "hajek"),
            "unit_mode": params.get("unit_mode", "item"),
        }
        if param_eps is not None:
            base_ipw_params["epsilon_floor"] = param_eps

        if n_unchanged == 0:
            unchanged_point = 0.0
            unchanged_upper = 0.0
            reused_reviews = 0
            opp_excluded_u = 0
        else:
            cert_u = ipw_plugin.evaluate(
                unchanged_sampled,
                outcomes=prior_outcomes,
                total_eligible_units=n_unchanged,
                parameters={
                    **base_ipw_params,
                    "review_origins": prior_origins,
                },
            )
            unchanged_point = float(cert_u["point_estimate"])
            unchanged_upper = float(cert_u["upper_bound"])
            reused_reviews = int(cert_u["reviewed_unit_count"])
            opp_excluded_u = int(cert_u["opportunistic_excluded_count"])

        if n_changed == 0:
            changed_point = 0.0
            changed_upper = 0.0
            delta_reviews = 0
            opp_excluded_d = 0
        else:
            cert_d = ipw_plugin.evaluate(
                delta_sampled,
                outcomes=outcomes,
                total_eligible_units=n_changed,
                parameters={
                    **base_ipw_params,
                    "review_origins": post_origins,
                },
            )
            changed_point = float(cert_d["point_estimate"])
            changed_upper = float(cert_d["upper_bound"])
            delta_reviews = int(cert_d["reviewed_unit_count"])
            opp_excluded_d = int(cert_d["opportunistic_excluded_count"])

        unchanged_fraction = float(n_unchanged) / float(total_eligible_units)
        changed_fraction = float(n_changed) / float(total_eligible_units)
        uncovered_fraction = float(n_uncovered) / float(total_eligible_units)
        combined_point = unchanged_fraction * unchanged_point + changed_fraction * changed_point
        # Unreviewed units could all be wrong, so they count fully against the bound.
        combined_upper = min(
            1.0,
            unchanged_fraction * unchanged_upper
            + changed_fraction * changed_upper
            + uncovered_fraction,
        )
        if n_uncovered > 0:
            certified: bool | None = False
        elif target_ceiling is not None:
            certified = combined_upper <= target_ceiling
        else:
            certified = None

        prior_total_reviews = int(params.get("prior_total_review_count", reused_reviews))
        estimated_labels_saved = max(
            reused_reviews,
            int(round(unchanged_fraction * prior_total_reviews)),
        )

        return {
            "certificate_kind": self.key,
            "unit_mode": str(params.get("unit_mode", "item")),
            "point_estimate": combined_point,
            "upper_bound": combined_upper,
            "confidence_level": confidence_level,
            "target_ceiling": target_ceiling,
            "certified": certified,
            "total_eligible_units": total_eligible_units,
            "unchanged_count": n_unchanged,
            "changed_count": n_changed,
            "uncovered_unit_count": n_uncovered,
            "unchanged_fraction": unchanged_fraction,
            "changed_fraction": changed_fraction,
            "unchanged_point_estimate": unchanged_point,
            "unchanged_upper_bound": unchanged_upper,
            "changed_point_estimate": changed_point,
            "changed_upper_bound": changed_upper,
            "reused_unchanged_review_count": reused_reviews,
            "post_repair_changed_review_count": delta_reviews,
            "estimated_labels_saved": estimated_labels_saved,
            "opportunistic_excluded_count": opp_excluded_u + opp_excluded_d,
        }


@dataclass(frozen=True)
class StoppingCriteriaPlugin:
    key: str = "stopping_criteria"
    descriptor: PluginDescriptor = PluginDescriptor(
        key="stopping_criteria",
        kind="certificate",
        label="Multi-Criterion Stopping & Budget Gate",
        description=(
            "Evaluates max_expert_hours, target_error_ceiling, max_repeat_error_rate, "
            "and flip_rate_plateau_threshold, returning should_stop and status badges."
        ),
        parameter_schema={
            "properties": {
                "max_expert_hours": {"type": ["number", "null"]},
                "target_error_ceiling": {"type": ["number", "null"]},
                "max_repeat_error_rate": {"type": ["number", "null"]},
                "flip_rate_plateau_threshold": {"type": ["number", "null"]},
            }
        },
        certified_propensity=False,
    )

    def evaluate(
        self,
        sampled_units: Sequence[SampledUnit],
        *,
        outcomes: Mapping[str, float],
        total_eligible_units: int,
        parameters: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        del sampled_units, outcomes, total_eligible_units
        params = parameters or {}

        max_hours = (
            _finite_float(params["max_expert_hours"], label="max_expert_hours")
            if params.get("max_expert_hours") is not None
            else None
        )
        if max_hours is not None and max_hours <= 0.0:
            raise ValidationError("max_expert_hours must be > 0")

        target_ceiling = (
            _unit_interval(params["target_error_ceiling"], label="target_error_ceiling")
            if params.get("target_error_ceiling") is not None
            else None
        )
        max_repeat = (
            _unit_interval(params["max_repeat_error_rate"], label="max_repeat_error_rate")
            if params.get("max_repeat_error_rate") is not None
            else None
        )
        flip_threshold = (
            _unit_interval(
                params["flip_rate_plateau_threshold"],
                label="flip_rate_plateau_threshold",
            )
            if params.get("flip_rate_plateau_threshold") is not None
            else None
        )

        observed_hours = float(params.get("observed_expert_hours", 0.0) or 0.0)
        observed_upper = (
            float(params["observed_error_upper_bound"])
            if params.get("observed_error_upper_bound") is not None
            else None
        )
        observed_repeat = (
            float(params["observed_repeat_error_rate"])
            if params.get("observed_repeat_error_rate") is not None
            else None
        )
        observed_flip = (
            float(params["observed_flip_rate"])
            if params.get("observed_flip_rate") is not None
            else None
        )

        criteria: dict[str, dict[str, Any]] = {}

        # 1. max_expert_hours (budget cap)
        if max_hours is None:
            criteria["max_expert_hours"] = {
                "criterion": "max_expert_hours",
                "label": "Expert Hour Budget",
                "configured": False,
                "threshold": None,
                "observed": observed_hours,
                "met": False,
                "status": "not_configured",
            }
            budget_exhausted = False
        else:
            budget_exhausted = observed_hours >= max_hours
            criteria["max_expert_hours"] = {
                "criterion": "max_expert_hours",
                "label": "Expert Hour Budget",
                "configured": True,
                "threshold": max_hours,
                "observed": observed_hours,
                "met": budget_exhausted,
                "status": "exhausted" if budget_exhausted else "within_budget",
            }

        quality_checks: list[bool] = []

        # 2. target_error_ceiling
        if target_ceiling is None:
            criteria["target_error_ceiling"] = {
                "criterion": "target_error_ceiling",
                "label": "Certified Error Ceiling",
                "configured": False,
                "threshold": None,
                "observed": observed_upper,
                "met": False,
                "status": "not_configured",
            }
        elif observed_upper is None:
            quality_checks.append(False)
            criteria["target_error_ceiling"] = {
                "criterion": "target_error_ceiling",
                "label": "Certified Error Ceiling",
                "configured": True,
                "threshold": target_ceiling,
                "observed": None,
                "met": False,
                "status": "unavailable",
            }
        else:
            met = observed_upper <= target_ceiling
            quality_checks.append(met)
            criteria["target_error_ceiling"] = {
                "criterion": "target_error_ceiling",
                "label": "Certified Error Ceiling",
                "configured": True,
                "threshold": target_ceiling,
                "observed": observed_upper,
                "met": met,
                "status": "met" if met else "unmet",
            }

        # 3. max_repeat_error_rate
        if max_repeat is None:
            criteria["max_repeat_error_rate"] = {
                "criterion": "max_repeat_error_rate",
                "label": "Repeat Error Rate",
                "configured": False,
                "threshold": None,
                "observed": observed_repeat,
                "met": False,
                "status": "not_configured",
            }
        elif observed_repeat is None:
            quality_checks.append(False)
            criteria["max_repeat_error_rate"] = {
                "criterion": "max_repeat_error_rate",
                "label": "Repeat Error Rate",
                "configured": True,
                "threshold": max_repeat,
                "observed": None,
                "met": False,
                "status": "unavailable",
            }
        else:
            met = observed_repeat <= max_repeat
            quality_checks.append(met)
            criteria["max_repeat_error_rate"] = {
                "criterion": "max_repeat_error_rate",
                "label": "Repeat Error Rate",
                "configured": True,
                "threshold": max_repeat,
                "observed": observed_repeat,
                "met": met,
                "status": "met" if met else "unmet",
            }

        # 4. flip_rate_plateau_threshold
        if flip_threshold is None:
            criteria["flip_rate_plateau_threshold"] = {
                "criterion": "flip_rate_plateau_threshold",
                "label": "Repair Flip-Rate Plateau",
                "configured": False,
                "threshold": None,
                "observed": observed_flip,
                "met": False,
                "status": "not_configured",
            }
        elif observed_flip is None:
            quality_checks.append(False)
            criteria["flip_rate_plateau_threshold"] = {
                "criterion": "flip_rate_plateau_threshold",
                "label": "Repair Flip-Rate Plateau",
                "configured": True,
                "threshold": flip_threshold,
                "observed": None,
                "met": False,
                "status": "unavailable",
            }
        else:
            met = observed_flip <= flip_threshold
            quality_checks.append(met)
            criteria["flip_rate_plateau_threshold"] = {
                "criterion": "flip_rate_plateau_threshold",
                "label": "Repair Flip-Rate Plateau",
                "configured": True,
                "threshold": flip_threshold,
                "observed": observed_flip,
                "met": met,
                "status": "met" if met else "unmet",
            }

        quality_certified = bool(quality_checks) and all(quality_checks)
        should_stop = budget_exhausted or quality_certified
        if quality_certified:
            stop_reason: str | None = "criteria_met"
        elif budget_exhausted:
            stop_reason = "budget_exhausted"
        else:
            stop_reason = None

        return {
            "certificate_kind": self.key,
            "should_stop": should_stop,
            "quality_certified": quality_certified,
            "stop_reason": stop_reason,
            "criteria": criteria,
            "badges": list(criteria.values()),
        }


@dataclass(frozen=True)
class _ExtractedRoundReviewBundle:
    sampled_units: list[SampledUnit]
    outcomes: dict[str, float]
    review_origins: dict[str, str]
    repeat_error_units: set[str]
    review_seconds_by_unit: dict[str, float]
    total_protocol_reviews: int
    extra_submitted_review_seconds: float = 0.0


def _resolve_working_pool_items(
    db: Session,
    *,
    project_id: int,
    dataset_version_id: int,
    task_version_id: int,
    split_map: models.SplitMap | None,
) -> list[models.DatasetItem]:
    from al_medlit.workflow.services.holdouts import protected_dataset_item_ids

    all_items = (
        db.query(models.DatasetItem)
        .filter(
            models.DatasetItem.project_id == project_id,
            models.DatasetItem.dataset_version_id == dataset_version_id,
        )
        .order_by(models.DatasetItem.stable_key, models.DatasetItem.id)
        .all()
    )
    protected_ids = protected_dataset_item_ids(db, all_items, task_version_id)
    assignments = dict(split_map.assignments or {}) if split_map is not None else {}
    protected_splits = protected_pool_splits(split_map) if split_map is not None else set()
    working_splits = (
        set((split_map.pool_policy or {}).get("working_splits") or [])
        if split_map is not None and isinstance(split_map.pool_policy, Mapping)
        else set()
    )

    eligible: list[models.DatasetItem] = []
    for item in all_items:
        if item.id in protected_ids:
            continue
        split = assignments.get(item.stable_key)
        if split in (protected_splits | {"test", "check", "reserve"}):
            continue
        if working_splits and split not in working_splits:
            continue
        eligible.append(item)
    return eligible


def _covered_units(
    working_items: Sequence[models.DatasetItem],
    pool_item_ids: set[int],
    unit_mode: str,
) -> set[str]:
    """Unit keys whose items all lie inside a round's recorded pool."""
    if unit_mode == "item":
        return {item.stable_key for item in working_items if item.id in pool_item_ids}
    by_group: dict[str, list[models.DatasetItem]] = {}
    for item in working_items:
        by_group.setdefault(item.group_key or item.stable_key, []).append(item)
    return {
        group_key
        for group_key, members in by_group.items()
        if all(member.id in pool_item_ids for member in members)
    }


def _require_certifiable_round(
    db: Session,
    *,
    project_id: int,
    rounds: Sequence[models.AnnotationRound],
    unit_mode: str,
    label: str = "Certificate",
) -> models.AnnotationRound:
    """Return the one closed, pool-recorded round a certificate may use, or refuse."""
    from al_medlit.workflow.services.common import _scoped

    if len(rounds) != 1:
        raise ValidationError(
            f"{label} evaluation uses exactly one closed round, but {len(rounds)} were given. "
            "Combining rounds is not supported; evaluate one round at a time."
        )
    ann_round = rounds[0]
    if ann_round.status != "closed":
        raise ValidationError(
            f"Round {ann_round.id} is {ann_round.status}; certificates need a closed round "
            "in which every sampled item was submitted"
        )
    _recorded_pool_item_ids(db, project_id=project_id, ann_round=ann_round)
    selection_set = _scoped(
        db,
        models.SelectionSetVersion,
        ann_round.selection_set_version_id,
        project_id,
        "Selection set version",
    )
    selection_run = _scoped(
        db, models.SelectionRun, selection_set.selection_run_id, project_id, "Selection run"
    )
    parameters = selection_run.parameters if isinstance(selection_run.parameters, Mapping) else {}
    run_unit_mode = str(parameters.get("unit_mode", "item"))
    if run_unit_mode != unit_mode:
        raise ValidationError(
            f"Certificate unit_mode {unit_mode!r} must match the selection run's unit_mode "
            f"{run_unit_mode!r}; inclusion probabilities were drawn per {run_unit_mode}"
        )
    return ann_round


def _recorded_pool_item_ids(
    db: Session,
    *,
    project_id: int,
    ann_round: models.AnnotationRound,
) -> set[int]:
    """Return the item IDs the round's selection set could have sampled, or refuse."""
    from al_medlit.workflow.services.common import _scoped

    pool: list | None = None
    if ann_round.selection_set_version_id is not None:
        selection_set = _scoped(
            db,
            models.SelectionSetVersion,
            ann_round.selection_set_version_id,
            project_id,
            "Selection set version",
        )
        pool = selection_set.eligible_item_ids
    if pool is None:
        raise ValidationError(
            f"Round {ann_round.id} has no recorded selection pool, so its sampling "
            "probabilities cannot be checked. Run a new selection and review a new round "
            "to certify."
        )
    return {int(item_id) for item_id in pool}


def _extract_reviews_from_rounds(
    db: Session,
    *,
    project_id: int,
    rounds: Sequence[models.AnnotationRound],
    task: models.TaskVersion,
    unit_mode: str,
    repaired_error_types: set[str],
    allowed_item_ids: set[int] | None = None,
) -> _ExtractedRoundReviewBundle:
    from al_medlit.workflow.services.common import _chunked, _scoped
    from al_medlit.workflow.services.holdouts import protected_dataset_item_ids

    round_ids = [r.id for r in rounds]
    law_by_round_id: dict[int, str] = {}
    eps_by_round_id: dict[int, float | None] = {}

    for ann_round in rounds:
        if ann_round.selection_set_version_id is None:
            law_by_round_id[ann_round.id] = "deterministic_top_k"
            eps_by_round_id[ann_round.id] = None
            continue
        sel_set = _scoped(
            db,
            models.SelectionSetVersion,
            ann_round.selection_set_version_id,
            project_id,
            "Selection set version",
        )
        sel_run = _scoped(
            db,
            models.SelectionRun,
            sel_set.selection_run_id,
            project_id,
            "Selection run",
        )
        params = sel_run.parameters if isinstance(sel_run.parameters, Mapping) else {}
        from .registries import operating_modes

        mode_key = (
            "rapid_exploration"
            if sel_run.operating_mode is None
            else sel_run.operating_mode
        )
        mode = operating_modes.get(mode_key)
        if not mode.require_positive_propensity:
            raise ValidationError(
                f"Selection run {sel_run.id} uses operating mode {mode.key!r}, which does not "
                "require positive propensities and cannot be used for design-based certification"
            )
        resolved_eps = _positive_propensity_floor(
            params.get("epsilon_floor", mode.default_epsilon_floor),
            label=f"Selection run {sel_run.id} epsilon_floor",
        )
        law_key = str(params.get("sampling_law", mode.default_sampling_law))
        # Manual certified SelectionSets under positive-propensity modes inherit mode's law
        law_by_round_id[ann_round.id] = law_key
        eps_by_round_id[ann_round.id] = resolved_eps

    # The reviewed outcome of a round is what its submissions finalized, including
    # checkpoint-only finalizations; drafts and superseded decisions never count.
    submitted_decision_ids = sorted(
        {
            int(decision_id)
            for (decision_ids,) in db.query(models.RoundSubmission.decision_ids).filter(
                models.RoundSubmission.project_id == project_id,
                models.RoundSubmission.annotation_round_id.in_(round_ids),
            )
            for decision_id in (decision_ids or [])
        }
    )
    if not submitted_decision_ids:
        raise ValidationError("Evaluated annotation rounds contain no submitted review decisions")
    rows = (
        db.query(
            models.RoundAnnotationDecision,
            models.RoundItem,
            models.AnnotationRound,
            models.DatasetItem,
        )
        .join(
            models.RoundItem,
            models.RoundItem.id == models.RoundAnnotationDecision.round_item_id,
        )
        .join(
            models.AnnotationRound,
            models.AnnotationRound.id == models.RoundItem.annotation_round_id,
        )
        .join(
            models.DatasetItem,
            models.DatasetItem.id == models.RoundItem.dataset_item_id,
        )
        .filter(
            models.RoundAnnotationDecision.project_id == project_id,
            models.AnnotationRound.id.in_(round_ids),
            models.RoundAnnotationDecision.id.in_(submitted_decision_ids),
        )
        .order_by(models.RoundAnnotationDecision.id)
        .all()
    )
    # Later entries win per item below; an adjudication wins over annotator decisions.
    rows.sort(key=lambda row: (row[0].decision_kind == "adjudication", row[0].id))
    if not rows:
        raise ValidationError("Evaluated annotation rounds contain no completed review decisions")

    protected_ids = protected_dataset_item_ids(db, [r[3] for r in rows], task.id)
    rows = [r for r in rows if r[3].id not in protected_ids]
    if not rows:
        raise ValidationError("No non-protected review decisions remain in evaluated rounds")
    if allowed_item_ids is not None:
        rows = [r for r in rows if r[3].id in allowed_item_ids]
        if not rows:
            raise ValidationError(
                "No review decisions in evaluated rounds belong to the eligible certification pool"
            )

    fsv_ids = sorted(
        {r[2].feedback_set_version_id for r in rows if r[2].feedback_set_version_id is not None}
    )
    cands_by_fsv_item: dict[tuple[int, int], models.FeedbackCandidate] = {}
    for batch in _chunked(fsv_ids):
        for cand in (
            db.query(models.FeedbackCandidate)
            .filter(
                models.FeedbackCandidate.project_id == project_id,
                models.FeedbackCandidate.feedback_set_version_id.in_(batch),
            )
            .order_by(models.FeedbackCandidate.id)
            .all()
        ):
            if cand.output_is_placeholder:
                continue
            key = (cand.feedback_set_version_id, cand.dataset_item_id)
            if cand.candidate_key == "primary" or key not in cands_by_fsv_item:
                cands_by_fsv_item[key] = cand

    dec_ids = [r[0].id for r in rows]
    fb_dec_by_dec_id: dict[int, str] = {}
    for batch in _chunked(dec_ids):
        for d_id, verdict in (
            db.query(
                models.FeedbackDecision.round_annotation_decision_id,
                models.FeedbackDecision.decision,
            )
            .filter(
                models.FeedbackDecision.project_id == project_id,
                models.FeedbackDecision.round_annotation_decision_id.in_(batch),
            )
            .all()
        ):
            if d_id is not None:
                fb_dec_by_dec_id[d_id] = verdict

    # Deduplicate to latest decision per item (taking latest round/decision id)
    latest_by_item_id: dict[
        int,
        tuple[
            models.RoundAnnotationDecision,
            models.RoundItem,
            models.AnnotationRound,
            models.DatasetItem,
        ],
    ] = {}
    opportunistic_rows: list[
        tuple[
            models.RoundAnnotationDecision,
            models.RoundItem,
            models.AnnotationRound,
            models.DatasetItem,
        ]
    ] = []
    for decision, round_item, ann_round, ds_item in rows:
        if decision.review_origin == "opportunistic":
            opportunistic_rows.append((decision, round_item, ann_round, ds_item))
        else:
            latest_by_item_id[ds_item.id] = (decision, round_item, ann_round, ds_item)

    # Sum review time across ALL submitted decisions on the round (every submitted
    # annotator/adjudicator plus any initial checkpoints preceding submitted revisions).
    counted_decisions: dict[
        int, tuple[models.RoundAnnotationDecision, models.DatasetItem, bool]
    ] = {
        dec.id: (dec, ds_item, dec.review_origin == "opportunistic")
        for dec, _ri, _rnd, ds_item in rows
    }
    submitted_pairs = {(dec.round_item_id, dec.annotator_user_id) for dec, _ri, _rnd, _it in rows}
    submitted_round_item_ids = sorted({ri.id for _dec, ri, _rnd, _it in rows})
    superseded_ids = {
        dec.supersedes_decision_id
        for dec, _ri, _rnd, _it in rows
        if dec.supersedes_decision_id is not None
    }
    if submitted_round_item_ids:
        item_by_round_item_id = {ri.id: ds_item for _dec, ri, _rnd, ds_item in rows}
        for batch in _chunked(submitted_round_item_ids):
            for prior_dec in (
                db.query(models.RoundAnnotationDecision)
                .filter(
                    models.RoundAnnotationDecision.project_id == project_id,
                    models.RoundAnnotationDecision.round_item_id.in_(batch),
                    models.RoundAnnotationDecision.is_initial_checkpoint.is_(True),
                )
                .all()
            ):
                if prior_dec.id in counted_decisions:
                    continue
                if (
                    prior_dec.id in superseded_ids
                    or (prior_dec.round_item_id, prior_dec.annotator_user_id) in submitted_pairs
                ):
                    counted_decisions[prior_dec.id] = (
                        prior_dec,
                        item_by_round_item_id[prior_dec.round_item_id],
                        prior_dec.review_origin == "opportunistic",
                    )

    all_unit_seconds: dict[str, float] = {}
    extra_submitted_seconds = 0.0
    for dec, ds_item, is_opp in counted_decisions.values():
        sec = float(dec.active_review_seconds or 0.0) + float(dec.evidence_marking_seconds or 0.0)
        if is_opp:
            extra_submitted_seconds += sec
        else:
            u_key = (
                ds_item.stable_key
                if unit_mode == "item"
                else (ds_item.group_key or ds_item.stable_key)
            )
            all_unit_seconds[u_key] = all_unit_seconds.get(u_key, 0.0) + sec

    def _item_error_and_repeat(
        decision: models.RoundAnnotationDecision,
        ann_round: models.AnnotationRound,
        ds_item: models.DatasetItem,
    ) -> tuple[float | None, bool]:
        """Return (error outcome, repeat flag); outcome None means nothing to judge.

        An outcome needs an explicit error tag, a feedback verdict, or a real prediction
        to compare with. A decision alone says nothing about whether a model erred.
        """
        tags = decision.error_tags if isinstance(decision.error_tags, Mapping) else {}
        cand = (
            cands_by_fsv_item.get((ann_round.feedback_set_version_id, ds_item.id))
            if ann_round.feedback_set_version_id is not None
            else None
        )
        verdict = fb_dec_by_dec_id.get(decision.id)
        if isinstance(tags.get("error_found"), bool):
            is_err = bool(tags["error_found"])
        elif (
            tags.get("error_type")
            or tags.get("error_types")
            or tags.get("errors")
        ):
            is_err = True
        elif verdict in {"modified", "rejected"}:
            is_err = True
        elif verdict == "accepted":
            is_err = False
        elif cand is not None:
            is_err = canonical_task_output_signature(
                task, cand.output
            ) != canonical_task_output_signature(task, decision.output)
        else:
            return None, False

        is_repeat = bool(tags.get("repeat_error"))
        if is_err and not is_repeat and repaired_error_types:
            if (
                isinstance(tags.get("error_type"), str)
                and tags["error_type"] in repaired_error_types
            ):
                is_repeat = True
            elif isinstance(tags.get("error_types"), list) and any(
                isinstance(et, str) and et in repaired_error_types
                for et in tags["error_types"]
            ):
                is_repeat = True
            elif isinstance(tags.get("errors"), list) and any(
                isinstance(entry, Mapping)
                and isinstance(entry.get("error_type"), str)
                and entry["error_type"] in repaired_error_types
                for entry in tags["errors"]
            ):
                is_repeat = True
            elif cand is not None:
                from al_medlit.co_learning.error_guideline_learning.error_schema import (
                    diff_prediction_and_decision,
                )

                diffs = diff_prediction_and_decision(
                    task.task_kind,
                    cand.output,
                    decision.output,
                    output_schema=(
                        task.output_schema if isinstance(task.output_schema, dict) else None
                    ),
                )
                if any(d["error_type"] in repaired_error_types for d in diffs):
                    is_repeat = True
        return (1.0 if is_err else 0.0), (is_err and is_repeat)

    sampled_units: list[SampledUnit] = []
    outcomes: dict[str, float] = {}
    review_origins: dict[str, str] = {}
    repeat_error_units: set[str] = set()
    review_seconds_by_unit: dict[str, float] = {}
    items_without_outcome = 0

    if unit_mode == "item":
        rank = 0
        for decision, round_item, ann_round, ds_item in latest_by_item_id.values():
            rank += 1
            unit_key = ds_item.stable_key
            reason = (
                dict(round_item.selection_reason)
                if isinstance(round_item.selection_reason, Mapping)
                else {}
            )
            law_key = law_by_round_id[ann_round.id]
            prob = (
                float(round_item.selection_probability)
                if round_item.selection_probability is not None
                else 0.0
            )
            meta: dict[str, Any] = {
                "sampling_law": law_key,
                "review_origin": decision.review_origin,
            }
            if "min_inclusion_probability" in reason:
                meta["min_inclusion_probability"] = reason["min_inclusion_probability"]
            if eps_by_round_id[ann_round.id] is not None:
                meta["epsilon_floor"] = eps_by_round_id[ann_round.id]
            sampled_units.append(
                SampledUnit(
                    unit=ScoredUnit(
                        unit_key=unit_key,
                        dataset_item_ids=(ds_item.id,),
                        utility=float(round_item.selection_score or 0.0),
                        predicted_minutes=1.0,
                        stratum=None,
                        reason=reason,
                    ),
                    rank=rank,
                    inclusion_probability=prob,
                    ipw_weight=(1.0 / prob) if prob > 0.0 else None,
                    sampling_metadata=meta,
                )
            )
            err_val, is_rep = _item_error_and_repeat(decision, ann_round, ds_item)
            if err_val is None:
                items_without_outcome += 1
                continue
            outcomes[unit_key] = err_val
            review_origins[unit_key] = decision.review_origin
            if is_rep:
                repeat_error_units.add(unit_key)
            review_seconds_by_unit[unit_key] = all_unit_seconds.get(unit_key, 0.0)
    else:
        grouped_rows: dict[
            str,
            list[
                tuple[
                    models.RoundAnnotationDecision,
                    models.RoundItem,
                    models.AnnotationRound,
                    models.DatasetItem,
                ]
            ],
        ] = {}
        for entry in latest_by_item_id.values():
            g_key = entry[3].group_key or entry[3].stable_key
            grouped_rows.setdefault(g_key, []).append(entry)

        rank = 0
        for g_key, members in sorted(grouped_rows.items()):
            rank += 1
            first_dec, first_ri, first_round, _first_item = members[0]
            reason = (
                dict(first_ri.selection_reason)
                if isinstance(first_ri.selection_reason, Mapping)
                else {}
            )
            law_key = law_by_round_id[first_round.id]
            for _m_dec, m_ri, m_round, _m_item in members:
                m_round_law = law_by_round_id[m_round.id]
                if (
                    m_round_law not in sampling_laws
                    or not sampling_laws.get_descriptor(m_round_law).certified_propensity
                ):
                    law_key = m_round_law
                    break
                m_reason = (
                    m_ri.selection_reason
                    if isinstance(m_ri.selection_reason, Mapping)
                    else {}
                )
                m_item_law = m_reason.get("sampling_law")
                if m_item_law is not None and (
                    not isinstance(m_item_law, str)
                    or m_item_law.strip() not in sampling_laws
                    or not sampling_laws.get_descriptor(m_item_law.strip()).certified_propensity
                ):
                    law_key = str(m_item_law)
                    break
            member_probs = [
                float(m[1].selection_probability)
                for m in members
                if m[1].selection_probability is not None
            ]
            if len(member_probs) != len(members):
                prob = 0.0
            elif reason.get("unit_mode") == "group":
                prob = member_probs[0]
            else:
                # Independent / PPS inclusion union approximation across group members
                prob = min(1.0, 1.0 - math.prod(max(0.0, 1.0 - p) for p in member_probs))

            meta = {
                "sampling_law": law_key,
                "review_origin": first_dec.review_origin,
            }
            if "min_inclusion_probability" in reason:
                meta["min_inclusion_probability"] = reason["min_inclusion_probability"]
            member_eps = [
                eps
                for _md, _mr, m_rnd, _mi in members
                if (eps := eps_by_round_id[m_rnd.id]) is not None
            ]
            if member_eps:
                meta["epsilon_floor"] = min(member_eps)

            err_vals: list[float] = []
            any_repeat = False
            for m_dec, _m_ri, m_round, m_item in members:
                e_val, r_flag = _item_error_and_repeat(m_dec, m_round, m_item)
                if e_val is None:
                    items_without_outcome += 1
                    continue
                err_vals.append(e_val)
                any_repeat = any_repeat or r_flag

            sampled_units.append(
                SampledUnit(
                    unit=ScoredUnit(
                        unit_key=g_key,
                        dataset_item_ids=tuple(m[3].id for m in members),
                        utility=float(first_ri.selection_score or 0.0),
                        predicted_minutes=float(len(members)),
                        stratum=None,
                        reason=reason,
                    ),
                    rank=rank,
                    inclusion_probability=prob,
                    ipw_weight=(1.0 / prob) if prob > 0.0 else None,
                    sampling_metadata=meta,
                )
            )
            if len(err_vals) != len(members):
                continue
            outcomes[g_key] = sum(err_vals) / float(len(err_vals))
            review_origins[g_key] = "protocol_sampled"
            if any_repeat:
                repeat_error_units.add(g_key)
            review_seconds_by_unit[g_key] = all_unit_seconds.get(g_key, 0.0)

    if items_without_outcome:
        raise ValidationError(
            f"{items_without_outcome} of {len(latest_by_item_id)} sampled items have no "
            "outcome: there is no real prediction to compare with and no error tag or "
            "feedback verdict. Review them with predictions pinned, or tag errors explicitly."
        )

    # Append opportunistic entries with unique synthetic keys so certificate excludes/counts them
    for idx, (opp_dec, _opp_ri, _opp_round, opp_item) in enumerate(opportunistic_rows, start=1):
        opp_key = f"__opportunistic__:{opp_dec.id}:{idx}"
        sampled_units.append(
            SampledUnit(
                unit=ScoredUnit(
                    unit_key=opp_key,
                    dataset_item_ids=(opp_item.id,),
                    utility=0.0,
                    predicted_minutes=1.0,
                    stratum=None,
                    reason={},
                ),
                rank=len(sampled_units) + 1,
                inclusion_probability=0.0,
                ipw_weight=None,
                sampling_metadata={"review_origin": "opportunistic"},
            )
        )
        outcomes[opp_key] = 1.0
        review_origins[opp_key] = "opportunistic"

    return _ExtractedRoundReviewBundle(
        sampled_units=sampled_units,
        outcomes=outcomes,
        review_origins=review_origins,
        repeat_error_units=repeat_error_units,
        review_seconds_by_unit=review_seconds_by_unit,
        total_protocol_reviews=len(latest_by_item_id),
        extra_submitted_review_seconds=extra_submitted_seconds,
    )


def evaluate_project_certificates(
    db: Session,
    *,
    project_id: int,
    round_ids: Sequence[int] = (),
    cycle_id: int | None = None,
    split_map_id: int | None = None,
    unit_mode: str = "item",
    estimator: str = "hajek",
    confidence_level: float = 0.95,
    target_error_ceiling: float | None = None,
    prior_round_ids: Sequence[int] = (),
    prior_feedback_set_version_id: int | None = None,
    current_feedback_set_version_id: int | None = None,
    max_expert_hours: float | None = None,
    max_repeat_error_rate: float | None = None,
    flip_rate_plateau_threshold: float | None = None,
) -> dict[str, Any]:
    """Evaluate IPW error certificate, optional blast-radius reuse, and stopping gates."""
    from al_medlit.workflow.services.common import _scoped

    register_models()
    if unit_mode not in {"item", "group"}:
        raise ValidationError("unit_mode must be 'item' or 'group'")

    resolved_rounds: list[models.AnnotationRound] = []
    if round_ids:
        seen_rids: set[int] = set()
        for rid in round_ids:
            if rid not in seen_rids:
                seen_rids.add(rid)
                resolved_rounds.append(
                    _scoped(db, models.AnnotationRound, rid, project_id, "Annotation round")
                )
    elif cycle_id is not None:
        cycle = _scoped(db, models.LearningCycle, cycle_id, project_id, "Learning cycle")
        resolved_rounds = (
            db.query(models.AnnotationRound)
            .filter(
                models.AnnotationRound.project_id == project_id,
                models.AnnotationRound.cycle_id == cycle.id,
                models.AnnotationRound.status != "cancelled",
            )
            .order_by(models.AnnotationRound.id)
            .all()
        )
    if not resolved_rounds:
        raise ValidationError("Certificate evaluation requires at least one annotation round")
    current_round = _require_certifiable_round(
        db, project_id=project_id, rounds=resolved_rounds, unit_mode=unit_mode
    )

    dataset_version_id = resolved_rounds[0].dataset_version_id
    task_version_id = resolved_rounds[0].task_version_id
    for r in resolved_rounds[1:]:
        if r.dataset_version_id != dataset_version_id or r.task_version_id != task_version_id:
            raise ValidationError(
                "All rounds in a certificate evaluation must share dataset_version_id and "
                "task_version_id"
            )
    task = _scoped(db, models.TaskVersion, task_version_id, project_id, "Task version")

    split_map: models.SplitMap | None = None
    if split_map_id is not None:
        split_map = _scoped(db, models.SplitMap, split_map_id, project_id, "Split map")
        if split_map.dataset_version_id != dataset_version_id:
            raise ValidationError(
                "Certificate split_map_id must match the round dataset_version_id"
            )
    else:
        for r in resolved_rounds:
            if r.selection_set_version_id is not None:
                sel_set = _scoped(
                    db,
                    models.SelectionSetVersion,
                    r.selection_set_version_id,
                    project_id,
                    "Selection set version",
                )
                sel_run = _scoped(
                    db,
                    models.SelectionRun,
                    sel_set.selection_run_id,
                    project_id,
                    "Selection run",
                )
                if sel_run.split_map_id is not None:
                    split_map = _scoped(
                        db, models.SplitMap, sel_run.split_map_id, project_id, "Split map"
                    )
                    break

    working_items = _resolve_working_pool_items(
        db,
        project_id=project_id,
        dataset_version_id=dataset_version_id,
        task_version_id=task_version_id,
        split_map=split_map,
    )
    if not working_items:
        raise ValidationError("No non-protected eligible pool items exist for certification")

    # The estimate covers only what could have been sampled: the recorded pool of the
    # round's selection set, intersected with items that are still working items.
    recorded_pool = _recorded_pool_item_ids(db, project_id=project_id, ann_round=current_round)
    ipw_domain_items = [item for item in working_items if item.id in recorded_pool]
    if not ipw_domain_items:
        raise ValidationError(
            "The round's recorded selection pool contains no current working items"
        )

    repaired_from_guidelines = {
        et
        for (et,) in db.query(ErrorPattern.error_type)
        .join(GuidelineAtom, GuidelineAtom.error_pattern_id == ErrorPattern.id)
        .filter(
            ErrorPattern.project_id == project_id,
            GuidelineAtom.project_id == project_id,
            GuidelineAtom.status == "accepted",
        )
        .all()
        if et
    } | {
        et
        for (et,) in db.query(GuidelineAtom.error_type)
        .filter(
            GuidelineAtom.project_id == project_id,
            GuidelineAtom.status == "accepted",
            GuidelineAtom.error_type.isnot(None),
        )
        .all()
        if et
    }
    repaired_from_actions = {
        et
        for (et,) in db.query(ErrorPattern.error_type)
        .join(TrainingAction, TrainingAction.error_pattern_id == ErrorPattern.id)
        .filter(
            ErrorPattern.project_id == project_id,
            TrainingAction.project_id == project_id,
            TrainingAction.status.in_(("completed", "applied")),
        )
        .all()
        if et
    } | {
        et
        for (et,) in db.query(GuidelineAtom.error_type)
        .join(TrainingAction, TrainingAction.guideline_atom_id == GuidelineAtom.id)
        .filter(
            GuidelineAtom.project_id == project_id,
            TrainingAction.project_id == project_id,
            TrainingAction.status.in_(("completed", "applied")),
            GuidelineAtom.error_type.isnot(None),
        )
        .all()
        if et
    }
    repaired_error_types = repaired_from_guidelines | repaired_from_actions

    working_item_ids = {item.id for item in working_items}
    ipw_domain_item_ids = {item.id for item in ipw_domain_items}

    current_bundle = _extract_reviews_from_rounds(
        db,
        project_id=project_id,
        rounds=resolved_rounds,
        task=task,
        unit_mode=unit_mode,
        repaired_error_types=repaired_error_types,
        allowed_item_ids=ipw_domain_item_ids,
    )
    ipw_total_units = (
        len(ipw_domain_items)
        if unit_mode == "item"
        else len({i.group_key or i.stable_key for i in ipw_domain_items})
    )

    ipw_plugin = certificate_evaluators.get("ipw_error_certificate")
    ipw_result = ipw_plugin.evaluate(
        current_bundle.sampled_units,
        outcomes=current_bundle.outcomes,
        total_eligible_units=ipw_total_units,
        parameters={
            "confidence_level": confidence_level,
            "target_ceiling": target_error_ceiling,
            "estimator": estimator,
            "unit_mode": unit_mode,
            "review_origins": current_bundle.review_origins,
            "repeat_error_units": current_bundle.repeat_error_units,
            "review_seconds_by_unit": current_bundle.review_seconds_by_unit,
            "extra_review_seconds": current_bundle.extra_submitted_review_seconds,
        },
    )

    blast_result: dict[str, Any] | None = None
    observed_flip_rate: float | None = None
    total_hours = float(ipw_result["total_expert_hours"])

    if (
        prior_feedback_set_version_id is not None
        or current_feedback_set_version_id is not None
    ):
        if prior_feedback_set_version_id is None or current_feedback_set_version_id is None:
            raise ValidationError(
                "Blast-radius evaluation requires both prior_feedback_set_version_id and "
                "current_feedback_set_version_id"
            )
        from .utilities_egl import _load_candidates_map_for_set

        if current_round.feedback_set_version_id != current_feedback_set_version_id:
            raise ValidationError(
                f"Current round {current_round.id} must be pinned to "
                f"current_feedback_set_version_id {current_feedback_set_version_id}"
            )

        prior_cands = _load_candidates_map_for_set(
            db,
            project_id=project_id,
            dataset_version_id=dataset_version_id,
            task_version_id=task_version_id,
            feedback_set_version_id=prior_feedback_set_version_id,
            candidate_key="primary",
        )
        curr_cands = _load_candidates_map_for_set(
            db,
            project_id=project_id,
            dataset_version_id=dataset_version_id,
            task_version_id=task_version_id,
            feedback_set_version_id=current_feedback_set_version_id,
            candidate_key="primary",
        )

        unchanged_unit_keys: set[str] = set()
        changed_unit_keys: set[str] = set()
        if unit_mode == "item":
            for item in working_items:
                p_c = prior_cands.get(item.id)
                c_c = curr_cands.get(item.id)
                if p_c is None or c_c is None:
                    raise ValidationError(
                        f"Blast-radius feedback sets are missing predictions for item "
                        f"{item.stable_key!r}"
                    )
                if canonical_task_output_signature(
                    task, p_c.output
                ) == canonical_task_output_signature(task, c_c.output):
                    unchanged_unit_keys.add(item.stable_key)
                else:
                    changed_unit_keys.add(item.stable_key)
        else:
            by_grp: dict[str, list[models.DatasetItem]] = {}
            for item in working_items:
                by_grp.setdefault(item.group_key or item.stable_key, []).append(item)
            for g_key, grp_items in by_grp.items():
                grp_changed = False
                for item in grp_items:
                    p_c = prior_cands.get(item.id)
                    c_c = curr_cands.get(item.id)
                    if p_c is None or c_c is None:
                        raise ValidationError(
                            f"Blast-radius feedback sets are missing predictions for item "
                            f"{item.stable_key!r}"
                        )
                    if canonical_task_output_signature(
                        task, p_c.output
                    ) != canonical_task_output_signature(task, c_c.output):
                        grp_changed = True
                        break
                if grp_changed:
                    changed_unit_keys.add(g_key)
                else:
                    unchanged_unit_keys.add(g_key)

        if prior_round_ids:
            prior_rounds = [
                _scoped(db, models.AnnotationRound, prid, project_id, "Prior annotation round")
                for prid in dict.fromkeys(prior_round_ids)
            ]
        else:
            prior_rounds = (
                db.query(models.AnnotationRound)
                .filter(
                    models.AnnotationRound.project_id == project_id,
                    models.AnnotationRound.feedback_set_version_id == prior_feedback_set_version_id,
                    models.AnnotationRound.status == "closed",
                )
                .order_by(models.AnnotationRound.id)
                .all()
            )
        if not prior_rounds and unchanged_unit_keys:
            raise ValidationError(
                "Blast-radius certificate requires prior_round_ids or rounds pinned to "
                "prior_feedback_set_version_id"
            )
        prior_pool_ids: set[int] = set()
        if prior_rounds:
            prior_round = _require_certifiable_round(
                db,
                project_id=project_id,
                rounds=prior_rounds,
                unit_mode=unit_mode,
                label="Prior round",
            )
            if prior_round.feedback_set_version_id != prior_feedback_set_version_id:
                raise ValidationError(
                    f"Prior round {prior_round.id} must be pinned to "
                    f"prior_feedback_set_version_id {prior_feedback_set_version_id}"
                )
            prior_pool_ids = _recorded_pool_item_ids(
                db, project_id=project_id, ann_round=prior_round
            )

        # A review only vouches for units its own round could have sampled: unchanged
        # units count only inside the prior round's pool, changed units only inside the
        # current round's pool. The rest are reported, never silently assumed clean.
        covered_unchanged_keys = unchanged_unit_keys & _covered_units(
            working_items, prior_pool_ids, unit_mode
        )
        covered_changed_keys = changed_unit_keys & _covered_units(
            working_items, recorded_pool, unit_mode
        )
        total_pool_units = len(unchanged_unit_keys) + len(changed_unit_keys)
        uncovered_unit_count = (
            total_pool_units - len(covered_unchanged_keys) - len(covered_changed_keys)
        )

        prior_bundle = (
            _extract_reviews_from_rounds(
                db,
                project_id=project_id,
                rounds=prior_rounds,
                task=task,
                unit_mode=unit_mode,
                repaired_error_types=repaired_error_types,
                allowed_item_ids=working_item_ids & prior_pool_ids,
            )
            if prior_rounds and covered_unchanged_keys
            else _ExtractedRoundReviewBundle([], {}, {}, set(), {}, 0)
        )
        # The current bundle was already extracted over the round's recorded pool.
        blast_current_bundle = current_bundle
        blast_plugin = certificate_evaluators.get("blast_radius_certificate")
        blast_result = blast_plugin.evaluate(
            blast_current_bundle.sampled_units,
            outcomes=blast_current_bundle.outcomes,
            total_eligible_units=total_pool_units,
            parameters={
                "unchanged_unit_keys": covered_unchanged_keys,
                "changed_unit_keys": covered_changed_keys,
                "unchanged_count": len(covered_unchanged_keys),
                "changed_count": len(covered_changed_keys),
                "uncovered_count": uncovered_unit_count,
                "prior_sampled_units": prior_bundle.sampled_units,
                "prior_outcomes": prior_bundle.outcomes,
                "prior_review_origins": prior_bundle.review_origins,
                "review_origins": blast_current_bundle.review_origins,
                "prior_total_review_count": prior_bundle.total_protocol_reviews,
                "confidence_level": confidence_level,
                "target_ceiling": target_error_ceiling,
                "estimator": estimator,
                "unit_mode": unit_mode,
            },
        )
        observed_flip_rate = float(blast_result["changed_fraction"])
        prior_hours = (
            sum(prior_bundle.review_seconds_by_unit.values())
            + prior_bundle.extra_submitted_review_seconds
        ) / 3600.0
        if set(r.id for r in prior_rounds).isdisjoint({r.id for r in resolved_rounds}):
            total_hours += prior_hours

    if blast_result is not None:
        # While any unit lacks a covering review, the blast-radius bound is not a
        # certificate, so the stopping gate must not treat it as one.
        active_upper_bound: float | None = (
            None
            if int(blast_result["uncovered_unit_count"]) > 0
            else float(blast_result["upper_bound"])
        )
    else:
        active_upper_bound = float(ipw_result["upper_bound"])
    stopping_plugin = certificate_evaluators.get("stopping_criteria")
    stopping_result = stopping_plugin.evaluate(
        current_bundle.sampled_units,
        outcomes=current_bundle.outcomes,
        total_eligible_units=ipw_total_units,
        parameters={
            "max_expert_hours": max_expert_hours,
            "target_error_ceiling": target_error_ceiling,
            "max_repeat_error_rate": max_repeat_error_rate,
            "flip_rate_plateau_threshold": flip_rate_plateau_threshold,
            "observed_expert_hours": total_hours,
            "observed_error_upper_bound": active_upper_bound,
            "observed_repeat_error_rate": float(ipw_result["repeat_error_rate"]),
            "observed_flip_rate": observed_flip_rate,
        },
    )

    return {
        "project_id": project_id,
        "ipw_error_certificate": ipw_result,
        "blast_radius_certificate": blast_result,
        "stopping_criteria": stopping_result,
    }


def register_builtin_certificate_evaluators(registry: AcquisitionPluginRegistry) -> None:
    registry.register(IpwErrorCertificatePlugin(), replace=True)
    registry.register(BlastRadiusCertificatePlugin(), replace=True)
    registry.register(StoppingCriteriaPlugin(), replace=True)
