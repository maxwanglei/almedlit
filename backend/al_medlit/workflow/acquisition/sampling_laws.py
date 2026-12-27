"""Sampling laws mapping scored units into deterministic or positive-propensity batches."""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from al_medlit.core.exceptions import ValidationError

from .contracts import PluginDescriptor, SampledUnit, SamplingBudget, ScoredUnit
from .registries import AcquisitionPluginRegistry

_PRESERVED_ORDER_BASES = {"seeded_sha256_order", "stable_key_order"}


def _validate_epsilon_floor(epsilon_floor: float | None) -> float:
    if (
        epsilon_floor is None
        or isinstance(epsilon_floor, bool)
        or not isinstance(epsilon_floor, int | float)
    ):
        raise ValidationError("Propensity sampling requires a numeric epsilon_floor in (0, 1]")
    eps = float(epsilon_floor)
    if not math.isfinite(eps) or eps <= 0.0 or eps > 1.0:
        raise ValidationError("epsilon_floor must be a finite number in (0, 1]")
    return eps


def _validate_minute_budget(
    units: Sequence[ScoredUnit],
    max_expert_minutes: float | None,
) -> float:
    if (
        max_expert_minutes is None
        or isinstance(max_expert_minutes, bool)
        or not isinstance(max_expert_minutes, int | float)
    ):
        raise ValidationError(
            "budget_mode='expert_minutes' requires a positive finite max_expert_minutes"
        )
    budget_minutes = float(max_expert_minutes)
    if not math.isfinite(budget_minutes) or budget_minutes <= 0.0:
        raise ValidationError("max_expert_minutes must be a positive finite number")
    min_unit_minutes = min(unit.predicted_minutes for unit in units)
    if budget_minutes + 1e-12 < min_unit_minutes:
        raise ValidationError(
            f"No eligible unit fits within max_expert_minutes={budget_minutes} "
            f"(minimum unit requires {min_unit_minutes} minutes)"
        )
    return budget_minutes


def _utility_density(unit: ScoredUnit) -> float:
    return unit.utility / max(unit.predicted_minutes, 1e-9)


def _is_random_strategy_units(units: Sequence[ScoredUnit]) -> bool:
    return bool(units) and all(unit.reason.get("strategy") == "random" for unit in units)


def _seeded_unit_order_key(seed: int, unit_key: str) -> tuple[float, str]:
    digest = hashlib.sha256(f"{seed}\x00unit_order\x00{unit_key}".encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    return (rng.random(), unit_key)


def _greedy_minute_pack(
    units: Sequence[ScoredUnit],
    *,
    max_expert_minutes: float,
    max_units: int | None = None,
    seed: int | None = None,
) -> list[ScoredUnit]:
    if seed is not None and _is_random_strategy_units(units):
        density_ranked = sorted(
            units,
            key=lambda u: _seeded_unit_order_key(seed, u.unit_key),
        )
    else:
        density_ranked = sorted(
            units,
            key=lambda u: (-_utility_density(u), -u.utility, u.unit_key),
        )
    selected: list[ScoredUnit] = []
    consumed = 0.0
    for unit in density_ranked:
        if max_units is not None and len(selected) >= max_units:
            break
        if consumed + unit.predicted_minutes <= max_expert_minutes + 1e-12:
            selected.append(unit)
            consumed += unit.predicted_minutes
    if not selected:
        raise ValidationError("No eligible unit fits within max_expert_minutes")
    return selected


def _resolve_target_count(
    units: Sequence[ScoredUnit],
    budget: SamplingBudget,
) -> int:
    total = len(units)
    if budget.budget_mode == "expert_minutes":
        max_minutes = _validate_minute_budget(units, budget.max_expert_minutes)
        packed = _greedy_minute_pack(
            units,
            max_expert_minutes=max_minutes,
            max_units=budget.max_units,
        )
        return len(packed)
    if budget.budget_mode != "count":
        raise ValidationError(f"Unsupported budget_mode {budget.budget_mode!r}")
    if budget.max_units is None:
        return total
    if isinstance(budget.max_units, bool) or not isinstance(budget.max_units, int):
        raise ValidationError("Sampling max_units must be a positive integer")
    if budget.max_units <= 0:
        raise ValidationError("Sampling max_units must be a positive integer")
    return min(budget.max_units, total)


def _positive_shifted_weights(raw_scores: Sequence[float]) -> list[float]:
    minimum = min(raw_scores)
    maximum = max(raw_scores)
    if maximum == minimum:
        return [1.0 for _ in raw_scores]
    span = maximum - minimum
    if not math.isfinite(span):
        scale = max(abs(maximum), abs(minimum), 1.0)
        scaled = [score / scale for score in raw_scores]
        s_min = min(scaled)
        s_max = max(scaled)
        span = max(s_max - s_min, 1e-12)
        return [((val - s_min) / span) + 1e-6 for val in scaled]
    # Small positive base 1e-6 prevents tied-minimum items from freezing at epsilon_floor
    # when target_count exceeds the count of above-minimum items.
    return [((score - minimum) / span) + 1e-6 for score in raw_scores]


def _solve_propensities(
    raw_scores: Sequence[float],
    *,
    target_count: int,
    epsilon_floor: float,
) -> list[float]:
    n_units = len(raw_scores)
    if target_count >= n_units:
        return [1.0 for _ in raw_scores]
    if epsilon_floor * n_units > target_count + 1e-12:
        raise ValidationError(
            f"epsilon_floor ({epsilon_floor}) * eligible_count ({n_units}) exceeds "
            f"target batch size ({target_count})"
        )
    if epsilon_floor >= 1.0:
        return [1.0 for _ in raw_scores]

    weights = _positive_shifted_weights(raw_scores)
    min_weight = min(weights)
    lo = 0.0
    hi = 1.0 / ((1.0 - epsilon_floor) * min_weight)

    def prob_at(alpha: float, w: float) -> float:
        return min(1.0, max(epsilon_floor, (1.0 - epsilon_floor) * alpha * w + epsilon_floor))

    for _ in range(128):
        mid = 0.5 * (lo + hi)
        total = sum(prob_at(mid, w) for w in weights)
        if abs(total - target_count) <= 1e-11:
            lo = hi = mid
            break
        if total < target_count:
            lo = mid
        else:
            hi = mid

    alpha_star = 0.5 * (lo + hi)
    return [prob_at(alpha_star, w) for w in weights]


def _systematic_pps_draw(
    units: Sequence[ScoredUnit],
    probabilities: Sequence[float],
    *,
    target_count: int,
    seed: int,
) -> list[int]:
    n_units = len(units)
    if target_count >= n_units:
        return list(range(n_units))

    # Randomized Madow systematic PPS without replacement:
    # permute deterministically from seed, then step lattice U + 0..K-1 across cumulative p_u.
    indices = list(range(n_units))
    indices.sort(
        key=lambda idx: (
            hashlib.sha256(f"{seed}\x00pps_order\x00{units[idx].unit_key}".encode()).digest(),
            units[idx].unit_key,
        )
    )
    rng_digest = hashlib.sha256(f"{seed}\x00pps_offset".encode()).digest()
    rng = random.Random(int.from_bytes(rng_digest[:8], "big"))
    offset = rng.random()  # in [0.0, 1.0)

    selected_indices: list[int] = []
    cumulative = 0.0
    cursor = 0
    for pos, unit_idx in enumerate(indices):
        next_cumulative = (
            float(target_count)
            if pos == n_units - 1
            else min(float(target_count), cumulative + probabilities[unit_idx])
        )
        if cursor < target_count and cumulative <= offset + cursor < next_cumulative:
            selected_indices.append(unit_idx)
            cursor += 1
        cumulative = next_cumulative

    return selected_indices


@dataclass(frozen=True)
class DeterministicTopKSamplingLaw:
    key: str = "deterministic_top_k"
    descriptor: PluginDescriptor = PluginDescriptor(
        key="deterministic_top_k",
        kind="sampling_law",
        label="Deterministic Top-K",
        description="Selects top-ranked units by count or greedy utility-density minute budget.",
        certified_propensity=False,
    )

    def sample(
        self,
        units: Sequence[ScoredUnit],
        *,
        budget: SamplingBudget,
        seed: int,
        epsilon_floor: float | None = None,
        parameters: Mapping[str, Any] | None = None,
    ) -> list[SampledUnit]:
        if not units:
            raise ValidationError("Cannot sample from an empty eligible unit pool")

        if budget.budget_mode == "expert_minutes":
            max_minutes = _validate_minute_budget(units, budget.max_expert_minutes)
            chosen = _greedy_minute_pack(
                units,
                max_expert_minutes=max_minutes,
                max_units=budget.max_units,
                seed=seed,
            )
            return [
                SampledUnit(
                    unit=unit,
                    rank=rank,
                    inclusion_probability=1.0,
                    ipw_weight=None,
                    sampling_metadata={
                        "sampling_law": self.key,
                        "budget_mode": "expert_minutes",
                        "utility_density": _utility_density(unit),
                    },
                )
                for rank, unit in enumerate(chosen, start=1)
            ]

        target_count = _resolve_target_count(units, budget)
        preserve_order = all(
            unit.reason.get("selection_basis") in _PRESERVED_ORDER_BASES
            or unit.reason.get("algorithm") == "greedy_max_min"
            for unit in units
        ) and all(unit.reason.get("unit_mode") != "group" for unit in units)

        if preserve_order:
            ordered = list(units)
        elif _is_random_strategy_units(units):
            ordered = sorted(
                units,
                key=lambda u: (-u.utility, *_seeded_unit_order_key(seed, u.unit_key)),
            )
        else:
            ordered = sorted(units, key=lambda u: (-u.utility, u.unit_key))
        chosen = ordered[:target_count]
        is_uniform_random = all(unit.reason.get("strategy") == "random" for unit in chosen)
        uniform_prob = target_count / len(units) if is_uniform_random else 1.0
        return [
            SampledUnit(
                unit=unit,
                rank=rank,
                inclusion_probability=uniform_prob,
                ipw_weight=None,
                sampling_metadata={"sampling_law": self.key, "budget_mode": "count"},
            )
            for rank, unit in enumerate(chosen, start=1)
        ]


def _conservative_propensity_minute_target_count(
    units: Sequence[ScoredUnit],
    budget: SamplingBudget,
) -> int:
    max_minutes = _validate_minute_budget(units, budget.max_expert_minutes)
    oversized = [u.unit_key for u in units if u.predicted_minutes > max_minutes + 1e-12]
    if oversized:
        raise ValidationError(
            "Certified propensity sampling with budget_mode='expert_minutes' requires "
            "every eligible unit's predicted_minutes <= max_expert_minutes; oversized: "
            + ", ".join(oversized[:5])
        )
    if budget.max_units is not None and (
        isinstance(budget.max_units, bool)
        or not isinstance(budget.max_units, int)
        or budget.max_units <= 0
    ):
        raise ValidationError("Sampling max_units must be a positive integer")

    largest_first = sorted((u.predicted_minutes for u in units), reverse=True)
    consumed = 0.0
    conservative_k = 0
    for unit_minutes in largest_first:
        if consumed + unit_minutes > max_minutes + 1e-12:
            break
        consumed += unit_minutes
        conservative_k += 1
        if budget.max_units is not None and conservative_k >= budget.max_units:
            break
    if conservative_k <= 0:
        raise ValidationError("No conservative fixed-size propensity batch fits max_expert_minutes")
    return conservative_k


def _allocate_conservative_minute_stratum_quotas(
    by_stratum: Mapping[str, Sequence[ScoredUnit]],
    *,
    budget: SamplingBudget,
    epsilon_floor: float,
    allocation: str,
    explicit_quotas: Mapping[str, int] | None,
) -> dict[str, int]:
    all_units = [u for members in by_stratum.values() for u in members]
    max_minutes = _validate_minute_budget(all_units, budget.max_expert_minutes)
    oversized = [u.unit_key for u in all_units if u.predicted_minutes > max_minutes + 1e-12]
    if oversized:
        raise ValidationError(
            "Certified propensity sampling with budget_mode='expert_minutes' requires "
            "every eligible unit's predicted_minutes <= max_expert_minutes; oversized: "
            + ", ".join(oversized[:5])
        )
    if budget.max_units is not None and (
        isinstance(budget.max_units, bool)
        or not isinstance(budget.max_units, int)
        or budget.max_units <= 0
    ):
        raise ValidationError("Sampling max_units must be a positive integer")

    strata_keys = sorted(by_stratum)
    strata_sizes = {key: len(by_stratum[key]) for key in strata_keys}
    desc_minutes = {
        key: sorted((u.predicted_minutes for u in by_stratum[key]), reverse=True)
        for key in strata_keys
    }
    min_quotas = {
        key: min(
            strata_sizes[key],
            max(1, math.ceil(epsilon_floor * strata_sizes[key] - 1e-12)),
        )
        for key in strata_keys
    }
    if budget.max_units is not None and sum(min_quotas.values()) > budget.max_units:
        raise ValidationError(
            f"max_units ({budget.max_units}) is too small to satisfy "
            f"epsilon_floor ({epsilon_floor}) across {len(strata_keys)} non-empty strata"
        )

    worst_case_minutes = sum(sum(desc_minutes[k][: min_quotas[k]]) for k in strata_keys)
    if worst_case_minutes > max_minutes + 1e-12:
        raise ValidationError(
            f"max_expert_minutes ({max_minutes}) cannot guarantee positive propensity "
            f"epsilon_floor ({epsilon_floor}) across {len(strata_keys)} strata in the worst case"
        )

    if explicit_quotas is not None:
        desired_weights = {
            key: max(float(explicit_quotas.get(key, 0)), 1e-6) for key in strata_keys
        }
        max_total = budget.max_units or min(sum(explicit_quotas.values()), len(all_units))
    else:
        if allocation == "equal":
            desired_weights = {key: 1.0 for key in strata_keys}
        elif allocation == "proportional":
            desired_weights = {key: float(strata_sizes[key]) for key in strata_keys}
        else:
            raise ValidationError("Stratified allocation must be 'proportional' or 'equal'")
        max_total = budget.max_units or len(all_units)

    quotas = dict(min_quotas)
    while sum(quotas.values()) < max_total:
        candidates = [
            k
            for k in strata_keys
            if quotas[k] < strata_sizes[k]
            and worst_case_minutes + desc_minutes[k][quotas[k]] <= max_minutes + 1e-12
        ]
        if not candidates:
            break
        chosen_key = min(
            candidates,
            key=lambda k: (quotas[k] / desired_weights[k], desc_minutes[k][quotas[k]], k),
        )
        worst_case_minutes += desc_minutes[chosen_key][quotas[chosen_key]]
        quotas[chosen_key] += 1

    return quotas


@dataclass(frozen=True)
class PoissonPPSSamplingLaw:
    key: str = "poisson_pps"
    descriptor: PluginDescriptor = PluginDescriptor(
        key="poisson_pps",
        kind="sampling_law",
        label="Fixed-Size Propensity PPS",
        description=(
            "Monotonic floor-clamped propensity calibration with seeded systematic PPS "
            "without replacement and exact Horvitz-Thompson IPW weights."
        ),
        certified_propensity=True,
    )

    def sample(
        self,
        units: Sequence[ScoredUnit],
        *,
        budget: SamplingBudget,
        seed: int,
        epsilon_floor: float | None = None,
        parameters: Mapping[str, Any] | None = None,
    ) -> list[SampledUnit]:
        if not units:
            raise ValidationError("Cannot sample from an empty eligible unit pool")
        eps = _validate_epsilon_floor(epsilon_floor)

        candidate_units = list(units)
        if budget.budget_mode == "expert_minutes":
            target_count = _conservative_propensity_minute_target_count(candidate_units, budget)
            raw_scores = [_utility_density(u) for u in candidate_units]
        else:
            target_count = _resolve_target_count(candidate_units, budget)
            raw_scores = [u.utility for u in candidate_units]

        probabilities = _solve_propensities(
            raw_scores,
            target_count=target_count,
            epsilon_floor=eps,
        )
        chosen_indices = _systematic_pps_draw(
            candidate_units,
            probabilities,
            target_count=target_count,
            seed=seed,
        )
        chosen_pairs = [(candidate_units[idx], probabilities[idx]) for idx in chosen_indices]
        if _is_random_strategy_units(candidate_units):
            chosen_pairs.sort(
                key=lambda pair: (
                    -pair[0].utility,
                    *_seeded_unit_order_key(seed, pair[0].unit_key),
                )
            )
        else:
            chosen_pairs.sort(key=lambda pair: (-pair[0].utility, pair[0].unit_key))

        return [
            SampledUnit(
                unit=unit,
                rank=rank,
                inclusion_probability=prob,
                ipw_weight=1.0 / prob,
                sampling_metadata={
                    "sampling_law": self.key,
                    "epsilon_floor": eps,
                    "min_inclusion_probability": min(probabilities),
                    "eligible_pool_size": len(candidate_units),
                    "target_batch_size": target_count,
                },
            )
            for rank, (unit, prob) in enumerate(chosen_pairs, start=1)
        ]


def _allocate_stratum_quotas(
    strata_sizes: Mapping[str, int],
    *,
    target_count: int,
    epsilon_floor: float,
    allocation: str,
    explicit_quotas: Mapping[str, int] | None,
) -> dict[str, int]:
    strata_keys = sorted(strata_sizes)
    min_quotas = {
        key: min(
            strata_sizes[key],
            max(1, math.ceil(epsilon_floor * strata_sizes[key] - 1e-12)),
        )
        for key in strata_keys
    }
    if sum(min_quotas.values()) > target_count:
        raise ValidationError(
            f"Target batch size ({target_count}) is too small to satisfy "
            f"epsilon_floor ({epsilon_floor}) across {len(strata_keys)} non-empty strata"
        )

    if explicit_quotas is not None:
        desired_weights = {
            key: max(float(explicit_quotas.get(key, 0)), 1e-6) for key in strata_keys
        }
        quotas = {
            key: min(
                strata_sizes[key],
                max(min_quotas[key], int(explicit_quotas.get(key, min_quotas[key]))),
            )
            for key in strata_keys
        }
    else:
        if allocation == "equal":
            desired_weights = {key: 1.0 for key in strata_keys}
        elif allocation == "proportional":
            desired_weights = {key: float(strata_sizes[key]) for key in strata_keys}
        else:
            raise ValidationError(
                "Stratified allocation must be 'proportional' or 'equal'"
            )
        quotas = dict(min_quotas)

    # Iterative water-filling / largest-remainder redistribution within [min_quotas, strata_sizes]
    while sum(quotas.values()) != target_count:
        diff = target_count - sum(quotas.values())
        if diff > 0:
            adjustable = [k for k in strata_keys if quotas[k] < strata_sizes[k]]
            if not adjustable:
                break
            weight_sum = sum(desired_weights[k] for k in adjustable)
            shares = {k: diff * (desired_weights[k] / weight_sum) for k in adjustable}
            added = 0
            for k in adjustable:
                inc = min(strata_sizes[k] - quotas[k], int(math.floor(shares[k])))
                quotas[k] += inc
                added += inc
            remainder = target_count - sum(quotas.values())
            if remainder > 0:
                ranked = sorted(
                    (k for k in adjustable if quotas[k] < strata_sizes[k]),
                    key=lambda k: (
                        -(shares[k] - math.floor(shares[k])),
                        -(strata_sizes[k] - quotas[k]),
                        k,
                    ),
                )
                for k in ranked[:remainder]:
                    quotas[k] += 1
        else:
            reduce_needed = -diff
            adjustable = [k for k in strata_keys if quotas[k] > min_quotas[k]]
            if not adjustable:
                break
            ranked = sorted(
                adjustable,
                key=lambda k: (-(quotas[k] - min_quotas[k]), desired_weights[k], k),
            )
            for k in ranked:
                if reduce_needed <= 0:
                    break
                quotas[k] -= 1
                reduce_needed -= 1

    return quotas


@dataclass(frozen=True)
class StratifiedPropensitySamplingLaw:
    key: str = "stratified_propensity"
    descriptor: PluginDescriptor = PluginDescriptor(
        key="stratified_propensity",
        kind="sampling_law",
        label="Stratified Positive-Propensity PPS",
        description=(
            "Partitions eligible units by stratum with proportional, equal, or explicit "
            "quotas, redistributes excess quota, and runs Poisson PPS per stratum."
        ),
        parameter_schema={
            "properties": {
                "stratum_quotas": {"type": "object"},
                "allocation": {"type": "string", "enum": ["proportional", "equal"]},
            }
        },
        certified_propensity=True,
    )

    def sample(
        self,
        units: Sequence[ScoredUnit],
        *,
        budget: SamplingBudget,
        seed: int,
        epsilon_floor: float | None = None,
        parameters: Mapping[str, Any] | None = None,
    ) -> list[SampledUnit]:
        if not units:
            raise ValidationError("Cannot sample from an empty eligible unit pool")
        eps = _validate_epsilon_floor(epsilon_floor)
        params = parameters or {}

        raw_quotas = params.get("stratum_quotas")
        explicit_quotas: dict[str, int] | None = None
        if raw_quotas is not None:
            if not isinstance(raw_quotas, Mapping) or not raw_quotas:
                raise ValidationError("stratum_quotas must be a non-empty mapping of stratum ints")
            explicit_quotas = {}
            for key, val in raw_quotas.items():
                if not isinstance(key, str) or not key.strip():
                    raise ValidationError("stratum_quotas keys must be non-empty strings")
                if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                    raise ValidationError("stratum_quotas values must be non-negative integers")
                explicit_quotas[key] = val
            if sum(explicit_quotas.values()) <= 0:
                raise ValidationError("stratum_quotas must request a positive total quota")

        allocation = str(params.get("allocation", "proportional"))
        by_stratum: dict[str, list[ScoredUnit]] = {}
        for unit in units:
            s_key = unit.stratum if unit.stratum is not None else "__unstratified__"
            by_stratum.setdefault(s_key, []).append(unit)

        strata_sizes = {s_key: len(members) for s_key, members in by_stratum.items()}
        if explicit_quotas is not None:
            unknown_strata = sorted(set(explicit_quotas) - set(by_stratum))
            if unknown_strata:
                raise ValidationError(
                    "stratum_quotas references strata not present in the eligible pool: "
                    + ", ".join(unknown_strata[:5])
                )
        if budget.budget_mode == "expert_minutes":
            quotas = _allocate_conservative_minute_stratum_quotas(
                by_stratum,
                budget=budget,
                epsilon_floor=eps,
                allocation=allocation,
                explicit_quotas=explicit_quotas,
            )
        else:
            if (
                explicit_quotas is not None
                and budget.budget_mode == "count"
                and budget.max_units is None
            ):
                target_count = min(sum(explicit_quotas.values()), len(units))
            else:
                target_count = _resolve_target_count(units, budget)
            quotas = _allocate_stratum_quotas(
                strata_sizes,
                target_count=target_count,
                epsilon_floor=eps,
                allocation=allocation,
                explicit_quotas=explicit_quotas,
            )

        pps = PoissonPPSSamplingLaw()
        combined: list[SampledUnit] = []
        for s_key in sorted(by_stratum):
            stratum_seed = int.from_bytes(
                hashlib.sha256(f"{seed}\x00stratum\x00{s_key}".encode()).digest()[:8],
                "big",
            )
            stratum_members = by_stratum[s_key]
            scoring_members = (
                [
                    ScoredUnit(
                        unit_key=u.unit_key,
                        dataset_item_ids=u.dataset_item_ids,
                        utility=_utility_density(u),
                        predicted_minutes=u.predicted_minutes,
                        stratum=u.stratum,
                        reason=u.reason,
                    )
                    for u in stratum_members
                ]
                if budget.budget_mode == "expert_minutes"
                else stratum_members
            )
            unit_by_key = {u.unit_key: u for u in stratum_members}
            stratum_sampled = pps.sample(
                scoring_members,
                budget=SamplingBudget(budget_mode="count", max_units=quotas[s_key]),
                seed=stratum_seed,
                epsilon_floor=eps,
            )
            for item in stratum_sampled:
                original_unit = unit_by_key[item.unit.unit_key]
                combined.append(
                    SampledUnit(
                        unit=original_unit,
                        rank=item.rank,
                        inclusion_probability=item.inclusion_probability,
                        ipw_weight=item.ipw_weight,
                        sampling_metadata={
                            **item.sampling_metadata,
                            "sampling_law": self.key,
                            "stratum": s_key,
                            "stratum_size": strata_sizes[s_key],
                            "stratum_quota": quotas[s_key],
                        },
                    )
                )

        if _is_random_strategy_units(units):
            combined.sort(
                key=lambda s: (-s.unit.utility, *_seeded_unit_order_key(seed, s.unit.unit_key))
            )
        else:
            combined.sort(key=lambda s: (-s.unit.utility, s.unit.unit_key))
        return [
            SampledUnit(
                unit=s.unit,
                rank=rank,
                inclusion_probability=s.inclusion_probability,
                ipw_weight=s.ipw_weight,
                sampling_metadata=s.sampling_metadata,
            )
            for rank, s in enumerate(combined, start=1)
        ]


def register_builtin_sampling_laws(registry: AcquisitionPluginRegistry) -> None:
    registry.register(DeterministicTopKSamplingLaw(), replace=True)
    registry.register(PoissonPPSSamplingLaw(), replace=True)
    registry.register(StratifiedPropensitySamplingLaw(), replace=True)
