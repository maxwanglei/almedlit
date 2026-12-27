"""Item and group unit aggregation with predicted review minutes and metadata strata."""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from al_medlit.core.exceptions import ValidationError
from al_medlit.workflow import models

from .contracts import ScoredUnit, UnitMode

GroupReducer = Literal["max", "mean", "top_k_mean", "sum_with_group_bonus"]
_SUPPORTED_GROUP_REDUCERS = {"max", "mean", "top_k_mean", "sum_with_group_bonus"}
_GROUP_SHARED_REASON_KEYS = (
    "strategy",
    "selection_basis",
    "probability_basis",
    "signal",
    "algorithm",
    "distance_metric",
    "hash_algorithm",
    "hash_input_fields",
    "eligible_count",
    "selection_limit",
    "seed",
    "review_origin",
    "sampling_law",
)


def _seeded_unit_order_key(seed: int, unit_key: str) -> tuple[float, str]:
    digest = hashlib.sha256(f"{seed}\x00unit_order\x00{unit_key}".encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    return (rng.random(), unit_key)


def _resolve_random_unit_seed(
    units: Sequence[ScoredUnit],
    *,
    seed: int | None,
) -> int | None:
    if not units or not all(unit.reason.get("strategy") == "random" for unit in units):
        return None
    if seed is not None:
        return seed
    reason_seeds = {
        unit.reason.get("seed")
        for unit in units
        if not isinstance(unit.reason.get("seed"), bool)
        and isinstance(unit.reason.get("seed"), int)
    }
    if len(reason_seeds) == 1:
        return next(iter(reason_seeds))
    return None


def _positive_finite_minutes(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValidationError(f"{label} must be a positive finite number")
    minutes = float(value)
    if not math.isfinite(minutes) or minutes <= 0.0:
        raise ValidationError(f"{label} must be a positive finite number")
    return minutes


def _item_predicted_minutes(
    item: models.DatasetItem,
    default_item_minutes: float,
) -> float:
    payload = item.payload if isinstance(item.payload, dict) else {}
    if "predicted_review_minutes" not in payload or payload["predicted_review_minutes"] is None:
        return default_item_minutes
    return _positive_finite_minutes(
        payload["predicted_review_minutes"],
        label=f"Dataset item {item.stable_key!r} predicted_review_minutes",
    )


def _item_stratum(item: models.DatasetItem, stratum_field: str | None) -> str | None:
    if stratum_field is None:
        return None
    payload = item.payload if isinstance(item.payload, dict) else {}
    raw = payload.get(stratum_field)
    if raw is None and isinstance(payload.get("metadata"), dict):
        raw = payload["metadata"].get(stratum_field)
    if raw is None:
        return None
    if isinstance(raw, dict | list):
        raise ValidationError(
            f"Dataset item {item.stable_key!r} stratum field {stratum_field!r} must be scalar"
        )
    text = str(raw).strip()
    return text or None


def _reduce_group_utilities(
    utilities: list[float],
    *,
    reducer: str,
    parameters: Mapping[str, Any],
) -> float:
    if reducer not in _SUPPORTED_GROUP_REDUCERS:
        raise ValidationError(
            "Selection group_reducer must be one of: "
            + ", ".join(sorted(_SUPPORTED_GROUP_REDUCERS))
        )
    if reducer == "max":
        return max(utilities)
    if reducer == "mean":
        return sum(utilities) / len(utilities)
    if reducer == "top_k_mean":
        raw_k = parameters.get("group_top_k", 3)
        if isinstance(raw_k, bool) or not isinstance(raw_k, int) or raw_k <= 0:
            raise ValidationError("Selection group_top_k must be a positive integer")
        top = sorted(utilities, reverse=True)[: min(raw_k, len(utilities))]
        return sum(top) / len(top)
    raw_bonus = parameters.get("group_bonus", 0.1)
    if isinstance(raw_bonus, bool) or not isinstance(raw_bonus, int | float):
        raise ValidationError("Selection group_bonus must be a finite number")
    bonus = float(raw_bonus)
    if not math.isfinite(bonus):
        raise ValidationError("Selection group_bonus must be a finite number")
    return sum(utilities) + bonus * (len(utilities) - 1)


def aggregate_scored_units(
    scored_items: Sequence[tuple[models.DatasetItem, float, dict[str, Any]]],
    *,
    unit_mode: UnitMode = "item",
    stratum_field: str | None = None,
    parameters: Mapping[str, Any] | None = None,
    seed: int | None = None,
) -> list[ScoredUnit]:
    params = parameters or {}
    if unit_mode not in {"item", "group"}:
        raise ValidationError("Selection unit_mode must be 'item' or 'group'")
    if stratum_field is not None and (not isinstance(stratum_field, str) or not stratum_field):
        raise ValidationError("Selection stratum_field must be a non-empty string")

    default_minutes = _positive_finite_minutes(
        params.get("default_item_minutes", 1.0),
        label="Selection default_item_minutes",
    )

    if unit_mode == "item":
        units: list[ScoredUnit] = []
        for item, utility, reason in scored_items:
            if isinstance(utility, bool) or not isinstance(utility, int | float):
                raise ValidationError(
                    f"Utility score for item {item.stable_key!r} must be a finite number"
                )
            numeric_utility = float(utility)
            if not math.isfinite(numeric_utility):
                raise ValidationError(
                    f"Utility score for item {item.stable_key!r} must be a finite number"
                )
            units.append(
                ScoredUnit(
                    unit_key=item.stable_key,
                    dataset_item_ids=(item.id,),
                    utility=numeric_utility,
                    predicted_minutes=_item_predicted_minutes(item, default_minutes),
                    stratum=_item_stratum(item, stratum_field),
                    reason=dict(reason),
                )
            )
        return units

    reducer = str(params.get("group_reducer", "max"))
    grouped: dict[str, list[tuple[models.DatasetItem, float, dict[str, Any]]]] = {}
    for item, utility, reason in scored_items:
        if isinstance(utility, bool) or not isinstance(utility, int | float):
            raise ValidationError(
                f"Utility score for item {item.stable_key!r} must be a finite number"
            )
        numeric_utility = float(utility)
        if not math.isfinite(numeric_utility):
            raise ValidationError(
                f"Utility score for item {item.stable_key!r} must be a finite number"
            )
        group_key = item.group_key or item.stable_key
        grouped.setdefault(group_key, []).append((item, numeric_utility, reason))

    group_units: list[ScoredUnit] = []
    for group_key, members in grouped.items():
        ordered_members = sorted(members, key=lambda m: (m[0].stable_key, m[0].id))
        utilities = [m[1] for m in ordered_members]
        group_utility = _reduce_group_utilities(
            utilities,
            reducer=reducer,
            parameters=params,
        )
        total_minutes = sum(
            _item_predicted_minutes(m[0], default_minutes) for m in ordered_members
        )
        best_member = max(ordered_members, key=lambda m: (m[1], -m[0].id))
        representative_stratum = _item_stratum(best_member[0], stratum_field)
        if representative_stratum is None:
            for member_item, _, _ in ordered_members:
                candidate_stratum = _item_stratum(member_item, stratum_field)
                if candidate_stratum is not None:
                    representative_stratum = candidate_stratum
                    break
        group_reason: dict[str, Any] = {
            key: best_member[2][key]
            for key in _GROUP_SHARED_REASON_KEYS
            if key in best_member[2]
        }
        group_reason.update(
            {
                "unit_mode": "group",
                "unit_key": group_key,
                "group_reducer": reducer,
                "group_size": len(ordered_members),
                "representative_item_id": best_member[0].id,
                "group_utility": group_utility,
            }
        )
        group_units.append(
            ScoredUnit(
                unit_key=group_key,
                dataset_item_ids=tuple(m[0].id for m in ordered_members),
                utility=group_utility,
                predicted_minutes=total_minutes,
                stratum=representative_stratum,
                reason=group_reason,
            )
        )
    random_seed = _resolve_random_unit_seed(group_units, seed=seed)
    if random_seed is not None:
        group_units.sort(
            key=lambda u: (-u.utility, *_seeded_unit_order_key(random_seed, u.unit_key))
        )
    else:
        group_units.sort(key=lambda u: (-u.utility, u.unit_key))
    return group_units
