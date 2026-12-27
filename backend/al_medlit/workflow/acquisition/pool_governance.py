"""Three-pool SplitMap governance (Working / Check / Reserve) and Dwork Thresholdout gates."""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Mapping
from typing import Any

from sqlalchemy.orm import Session

from al_medlit.auth.models import User
from al_medlit.core.exceptions import ConflictError, NotFoundError, ValidationError
from al_medlit.workflow import access, models

_ALLOWED_POOL_POLICY_KEYS = {
    "working_splits",
    "check_splits",
    "reserve_splits",
    "max_check_gate_uses",
    "check_gate_uses_consumed",
    "reserve_unsealed",
}


def _validate_split_list(value: Any, *, key: str) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise ValidationError(f"Pool policy {key!r} must be a list of non-empty split names")
    return list(dict.fromkeys(value))


def _finite_number(value: Any, *, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValidationError(f"{key} must be a finite number")
    num = float(value)
    if not math.isfinite(num):
        raise ValidationError(f"{key} must be a finite number")
    return num


def validate_pool_policy(policy: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate optional 3-pool governance settings and enforce pairwise split disjointness."""
    if policy is None:
        return {}
    if not isinstance(policy, Mapping):
        raise ValidationError("SplitMap pool_policy must be a JSON object")
    if not policy:
        return {}

    unknown = set(policy) - _ALLOWED_POOL_POLICY_KEYS
    if unknown:
        raise ValidationError(
            "Unsupported pool_policy fields: " + ", ".join(sorted(str(k) for k in unknown))
        )

    normalized: dict[str, Any] = {}
    working = (
        _validate_split_list(policy["working_splits"], key="working_splits")
        if "working_splits" in policy
        else []
    )
    check = (
        _validate_split_list(policy["check_splits"], key="check_splits")
        if "check_splits" in policy
        else []
    )
    reserve = (
        _validate_split_list(policy["reserve_splits"], key="reserve_splits")
        if "reserve_splits" in policy
        else []
    )

    overlap = (set(working) & set(check)) | (set(working) & set(reserve)) | (
        set(check) & set(reserve)
    )
    if overlap:
        raise ValidationError(
            "Pool policy working_splits, check_splits, and reserve_splits must be "
            "pairwise disjoint; overlapping splits: "
            + ", ".join(sorted(overlap))
        )

    if "working_splits" in policy:
        normalized["working_splits"] = working
    if "check_splits" in policy:
        normalized["check_splits"] = check
    if "reserve_splits" in policy:
        normalized["reserve_splits"] = reserve

    max_uses = policy.get("max_check_gate_uses")
    if "max_check_gate_uses" in policy:
        if max_uses is not None and (
            isinstance(max_uses, bool) or not isinstance(max_uses, int) or max_uses < 1
        ):
            raise ValidationError("Pool policy max_check_gate_uses must be an integer >= 1")
        normalized["max_check_gate_uses"] = max_uses

    if "check_gate_uses_consumed" in policy:
        consumed = policy["check_gate_uses_consumed"]
        if isinstance(consumed, bool) or not isinstance(consumed, int) or consumed < 0:
            raise ValidationError("Pool policy check_gate_uses_consumed must be an integer >= 0")
        if max_uses is not None and consumed > max_uses:
            raise ValidationError(
                "Pool policy check_gate_uses_consumed cannot exceed max_check_gate_uses"
            )
        normalized["check_gate_uses_consumed"] = consumed

    if "reserve_unsealed" in policy:
        unsealed = policy["reserve_unsealed"]
        if not isinstance(unsealed, bool):
            raise ValidationError("Pool policy reserve_unsealed must be a boolean")
        normalized["reserve_unsealed"] = unsealed

    return normalized


def protected_pool_splits(split_map: models.SplitMap) -> set[str]:
    """Return all splits shielded from active-learning selection and assisted labeling."""
    policy = split_map.pool_policy if isinstance(split_map.pool_policy, Mapping) else {}
    return (
        set(split_map.protected_splits or [])
        | set(policy.get("check_splits") or [])
        | set(policy.get("reserve_splits") or [])
    )


def _laplace_sample(rng: random.Random, scale: float) -> float:
    if scale <= 0.0:
        return 0.0
    u = min(1.0 - 1e-15, max(1e-15, rng.random())) - 0.5
    return -scale * math.copysign(1.0, u) * math.log(1.0 - 2.0 * abs(u))


def consume_check_set_gate(
    db: Session,
    *,
    project_id: int,
    split_map_id: int,
    actor: User,
    working_gain: float | None = None,
    check_gain: float | None = None,
    tolerance: float | None = None,
    noise_scale: float | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Authorize, decrement check-set gate budget, and optionally run Dwork Thresholdout."""
    access.authorize_project_write(
        db,
        actor,
        project_id,
        min_role="trainer",
        module="learning",
    )

    has_gains = working_gain is not None or check_gain is not None
    if has_gains:
        if working_gain is None or check_gain is None:
            raise ValidationError(
                "Thresholdout gate evaluation requires both working_gain and check_gain"
            )
        w_val = _finite_number(working_gain, key="working_gain")
        c_val = _finite_number(check_gain, key="check_gain")
        tol_val = _finite_number(0.0 if tolerance is None else tolerance, key="tolerance")
        scale_val = _finite_number(0.0 if noise_scale is None else noise_scale, key="noise_scale")
        if tol_val < 0.0 or scale_val < 0.0:
            raise ValidationError("Thresholdout tolerance and noise_scale must be non-negative")
    else:
        w_val = c_val = tol_val = scale_val = 0.0

    split_map = (
        db.query(models.SplitMap)
        .filter(
            models.SplitMap.id == split_map_id,
            models.SplitMap.project_id == project_id,
        )
        .populate_existing()
        .with_for_update()
        .first()
    )
    if split_map is None:
        raise NotFoundError("Split map not found")

    policy = validate_pool_policy(split_map.pool_policy)
    consumed = int(policy.get("check_gate_uses_consumed", 0))
    max_uses = policy.get("max_check_gate_uses")
    if max_uses is not None and consumed >= max_uses:
        raise ConflictError("Check-set evaluation gate budget is exhausted")

    new_consumed = consumed + 1
    updated_policy = dict(policy)
    updated_policy["check_gate_uses_consumed"] = new_consumed
    split_map.pool_policy = updated_policy
    db.commit()
    db.refresh(split_map)

    uses_remaining = (max_uses - new_consumed) if max_uses is not None else None
    if not has_gains:
        return {
            "passed": True,
            "reported_gain": None,
            "uses_consumed": new_consumed,
            "uses_remaining": uses_remaining,
            "overfit_detected": False,
        }

    if seed is not None:
        digest = hashlib.sha256(f"{seed}\x00thresholdout\x00{new_consumed}".encode()).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
    else:
        rng = random.Random()

    threshold_noise = _laplace_sample(rng, scale_val)
    report_noise = _laplace_sample(rng, scale_val)
    discrepancy = abs(w_val - c_val)
    if discrepancy > tol_val + threshold_noise:
        return {
            "passed": False,
            "reported_gain": float(c_val + report_noise),
            "uses_consumed": new_consumed,
            "uses_remaining": uses_remaining,
            "overfit_detected": True,
        }
    return {
        "passed": True,
        "reported_gain": float(w_val),
        "uses_consumed": new_consumed,
        "uses_remaining": uses_remaining,
        "overfit_detected": False,
    }
