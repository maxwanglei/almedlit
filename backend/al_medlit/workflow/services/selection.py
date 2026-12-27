"""Domain operations for multi-mode active-learning selection and materialization."""

import math
import re
from collections.abc import Mapping
from typing import Any

from sqlalchemy.orm import Session

from al_medlit.auth.models import User
from al_medlit.core.exceptions import (
    ConflictError,
    ValidationError,
)
from al_medlit.workflow import access, models, schemas
from al_medlit.workflow.acquisition import (
    PluginDescriptor,
    SamplingBudget,
    UtilityContext,
    acquisition_utilities,
    aggregate_scored_units,
    operating_modes,
    protected_pool_splits,
    sampling_laws,
    signal_producers,
)
from al_medlit.workflow.acquisition.registries import validate_plugin_compatibility

from .common import (
    _canonical_hash,
    _chunked,
    _commit,
    _next_version,
    _scoped,
    _scoped_many,
)
from .holdouts import lock_holdout_policy, protected_dataset_item_ids

MAX_JSONL_LINE_BYTES = 1024 * 1024
_PINNED_HUGGING_FACE_REVISION = re.compile(r"^[0-9a-fA-F]{40}$")
_AUTOMATIC_SELECTION_STRATEGIES = {
    "all",
    "random",
    "uncertainty",
    "diversity",
    "disagreement",
    "error_based",
    "hybrid_uncertainty_diversity",
}
_FEEDBACK_SELECTION_STRATEGIES = {
    "uncertainty",
    "diversity",
    "disagreement",
    "error_based",
    "hybrid_uncertainty_diversity",
}
_ACQUISITION_PARAMETER_KEYS = {
    "unit_mode",
    "group_reducer",
    "group_top_k",
    "group_bonus",
    "default_item_minutes",
    "sampling_law",
    "epsilon_floor",
    "stratum_field",
    "stratum_quotas",
    "allocation",
    "budget_mode",
    "max_expert_minutes",
    "signal_producers",
}
_SENSITIVE_TRAINING_CONFIG_FRAGMENTS = {
    "access_token",
    "api_key",
    "credential",
    "password",
    "private_key",
    "refresh_token",
    "secret",
    "storage_key",
}


_BASE_ACQUISITION_PARAMETER_KEYS = {
    "unit_mode",
    "default_item_minutes",
    "sampling_law",
    "epsilon_floor",
    "stratum_field",
    "budget_mode",
    "signal_producers",
}
_GROUP_PARAMETER_KEYS = {
    "group_reducer",
    "group_top_k",
    "group_bonus",
}
_MINUTE_BUDGET_PARAMETER_KEYS = {
    "max_expert_minutes",
}


def _validate_selection_parameters(
    parameters: dict,
    eligible_count: int,
    strategy: str,
    utility_descriptor: PluginDescriptor | None = None,
    law_descriptor: PluginDescriptor | None = None,
) -> int | None:
    unit_mode = parameters.get("unit_mode", "item")
    if unit_mode not in {"item", "group"}:
        raise ValidationError("Selection unit_mode must be 'item' or 'group'")
    budget_mode = parameters.get("budget_mode", "count")
    if budget_mode not in {"count", "expert_minutes"}:
        raise ValidationError("Selection budget_mode must be 'count' or 'expert_minutes'")

    allowed = {"limit", "batch_size"} | _BASE_ACQUISITION_PARAMETER_KEYS
    if unit_mode == "group":
        allowed |= _GROUP_PARAMETER_KEYS
    if budget_mode == "expert_minutes":
        allowed |= _MINUTE_BUDGET_PARAMETER_KEYS
    if strategy in _FEEDBACK_SELECTION_STRATEGIES:
        allowed.add("candidate_key")
    if strategy in {"diversity", "hybrid_uncertainty_diversity"}:
        allowed.add("allow_stable_hash_fallback")
    if strategy == "hybrid_uncertainty_diversity":
        allowed.update({"uncertainty_weight", "diversity_weight"})

    producers = parameters.get("signal_producers")
    if producers is not None:
        if not isinstance(producers, list) or any(
            not isinstance(p, str) or not p for p in producers
        ):
            raise ValidationError("Selection signal_producers must be a list of plugin keys")
        for producer_key in producers:
            producer_desc = signal_producers.get_descriptor(producer_key)
            producer_props = (producer_desc.parameter_schema or {}).get("properties")
            if isinstance(producer_props, Mapping):
                allowed.update(str(key) for key in producer_props)

    allow_additional = False
    for descriptor in (utility_descriptor, law_descriptor):
        if descriptor is None:
            continue
        schema = descriptor.parameter_schema or {}
        props = schema.get("properties")
        if isinstance(props, Mapping):
            allowed.update(str(key) for key in props)
        if schema.get("additionalProperties") is True:
            allow_additional = True

    if not allow_additional:
        unknown = set(parameters) - allowed
        if unknown:
            raise ValidationError(
                "Unsupported automatic selection parameters: "
                + ", ".join(sorted(str(key) for key in unknown))
            )

    if "limit" in parameters and "batch_size" in parameters:
        raise ValidationError("Specify only one of selection limit or batch_size")

    explicit_limit: int | None = None
    if "limit" in parameters or "batch_size" in parameters:
        raw_limit = parameters.get("limit", parameters.get("batch_size"))
        if isinstance(raw_limit, bool) or not isinstance(raw_limit, int) or raw_limit <= 0:
            raise ValidationError("Selection limit must be a positive integer")
        explicit_limit = min(raw_limit, eligible_count)

    candidate_key = parameters.get("candidate_key")
    if candidate_key is not None and (not isinstance(candidate_key, str) or not candidate_key):
        raise ValidationError("Selection candidate_key must be a non-empty string")
    allow_hash_fallback = parameters.get("allow_stable_hash_fallback")
    if allow_hash_fallback is not None and not isinstance(allow_hash_fallback, bool):
        raise ValidationError("Selection allow_stable_hash_fallback must be a boolean")

    return explicit_limit


def _selection_limit(parameters: dict, eligible_count: int, strategy: str) -> int:
    descriptor = (
        acquisition_utilities.get_descriptor(strategy)
        if strategy in acquisition_utilities
        else None
    )
    explicit = _validate_selection_parameters(parameters, eligible_count, strategy, descriptor)
    return eligible_count if explicit is None else explicit


def _filter_value_set(eligibility_filter: dict, key: str) -> set[str] | None:
    value = eligibility_filter.get(key)
    if value is None:
        return None
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise ValidationError(f"Selection eligibility filter {key!r} must be a string list")
    return set(value)


def _unavailable_selection_item_ids(
    db: Session,
    run: models.SelectionRun | models.FeedbackRun,
    *,
    include_submitted: bool = True,
) -> set[int]:
    """Find submitted or reserved items for the run's pinned dataset and task."""
    source_dataset_id = db.query(models.DatasetVersion.dataset_id).filter(
        models.DatasetVersion.id == run.dataset_version_id,
    ).scalar()
    related_versions = db.query(models.DatasetVersion.id).filter(
        models.DatasetVersion.dataset_id == source_dataset_id,
    )
    round_scope = (
        models.AnnotationRound.project_id == run.project_id,
        models.AnnotationRound.dataset_version_id.in_(related_versions),
        models.AnnotationRound.task_version_id == run.task_version_id,
        models.AnnotationRound.status != "cancelled",
    )
    unavailable = {
        item_id
        for (item_id,) in db.query(models.RoundItem.dataset_item_id)
        .join(
            models.AnnotationRound,
            models.RoundItem.annotation_round_id == models.AnnotationRound.id,
        )
        .filter(
            *round_scope,
            models.RoundItem.project_id == run.project_id,
            models.AnnotationRound.status == "open",
        )
        .all()
    }
    if not include_submitted:
        return _current_unavailable_items(db, run, unavailable)
    submitted_decisions: dict[tuple[int, int], set[int]] = {}
    for round_id, actor_id, decision_ids in (
        db.query(
            models.RoundSubmission.annotation_round_id,
            models.RoundSubmission.annotator_user_id,
            models.RoundSubmission.decision_ids,
        )
        .join(
            models.AnnotationRound,
            models.RoundSubmission.annotation_round_id == models.AnnotationRound.id,
        )
        .filter(*round_scope, models.RoundSubmission.project_id == run.project_id)
        .all()
    ):
        submitted_decisions.setdefault((round_id, actor_id), set()).update(decision_ids)
    if not submitted_decisions:
        return _current_unavailable_items(db, run, unavailable)

    decisions = (
        db.query(
            models.RoundAnnotationDecision.id,
            models.RoundAnnotationDecision.annotator_user_id,
            models.RoundItem.annotation_round_id,
            models.RoundItem.dataset_item_id,
        )
        .join(
            models.RoundItem,
            models.RoundAnnotationDecision.round_item_id == models.RoundItem.id,
        )
        .join(
            models.AnnotationRound,
            models.RoundItem.annotation_round_id == models.AnnotationRound.id,
        )
        .filter(
            *round_scope,
            models.RoundAnnotationDecision.project_id == run.project_id,
            models.RoundItem.project_id == run.project_id,
        )
        .all()
    )
    for decision_id, actor_id, round_id, item_id in decisions:
        if decision_id in submitted_decisions.get((round_id, actor_id), ()):
            unavailable.add(item_id)
    return _current_unavailable_items(db, run, unavailable)


def _current_unavailable_items(
    db: Session,
    run: models.SelectionRun | models.FeedbackRun,
    unavailable: set[int],
) -> set[int]:
    if not unavailable:
        return set()
    stable_keys: set[str] = set()
    for batch in _chunked(sorted(unavailable)):
        stable_keys.update(
            key
            for (key,) in db.query(models.DatasetItem.stable_key).filter(
                models.DatasetItem.id.in_(batch),
            )
        )
    if not stable_keys:
        return set()
    result: set[int] = set()
    for batch in _chunked(sorted(stable_keys)):
        result.update(
            item_id
            for (item_id,) in db.query(models.DatasetItem.id).filter(
                models.DatasetItem.dataset_version_id == run.dataset_version_id,
                models.DatasetItem.stable_key.in_(batch),
            )
        )
    return result


def _eligible_selection_items(
    db: Session,
    run: models.SelectionRun,
) -> list[models.DatasetItem]:
    eligibility_filter = run.eligibility_filter or {}
    allowed_filter_keys = {
        "include_stable_keys",
        "exclude_stable_keys",
        "include_group_keys",
        "exclude_group_keys",
        "splits",
    }
    unknown = set(eligibility_filter) - allowed_filter_keys
    if unknown:
        raise ValidationError(
            "Unsupported selection eligibility filters: "
            + ", ".join(sorted(str(key) for key in unknown))
        )
    unit_mode = (run.parameters or {}).get("unit_mode", "item")
    if unit_mode not in {"item", "group"}:
        raise ValidationError("Selection unit_mode must be 'item' or 'group'")

    include_stable = _filter_value_set(eligibility_filter, "include_stable_keys")
    exclude_stable = _filter_value_set(eligibility_filter, "exclude_stable_keys") or set()
    include_groups = _filter_value_set(eligibility_filter, "include_group_keys")
    exclude_groups = _filter_value_set(eligibility_filter, "exclude_group_keys") or set()
    allowed_splits = _filter_value_set(eligibility_filter, "splits")
    unavailable_item_ids = _unavailable_selection_item_ids(db, run)

    split_assignments: dict[str, str] = {}
    protected_splits: set[str] = set()
    working_splits: set[str] = set()
    if run.split_map_id is not None:
        split_map = _scoped(
            db,
            models.SplitMap,
            run.split_map_id,
            run.project_id,
            "Split map",
        )
        split_assignments = dict(split_map.assignments or {})
        protected_splits = protected_pool_splits(split_map)
        if isinstance(split_map.pool_policy, Mapping):
            working_splits = set(split_map.pool_policy.get("working_splits") or [])
        if allowed_splits is not None and allowed_splits & protected_splits:
            raise ValidationError(
                "Protected splits cannot be requested by an active-learning selection"
            )

    items = (
        db.query(models.DatasetItem)
        .filter(
            models.DatasetItem.project_id == run.project_id,
            models.DatasetItem.dataset_version_id == run.dataset_version_id,
        )
        .order_by(models.DatasetItem.stable_key, models.DatasetItem.id)
        .all()
    )
    protected_item_ids = protected_dataset_item_ids(db, items, run.task_version_id)

    contaminated_groups: set[str] = set()
    if unit_mode == "group":
        for item in items:
            if item.group_key is None:
                continue
            split = split_assignments.get(item.stable_key)
            if (
                item.id in unavailable_item_ids
                or item.id in protected_item_ids
                or split in protected_splits
            ):
                contaminated_groups.add(item.group_key)

    eligible: list[models.DatasetItem] = []
    for item in items:
        if item.id in unavailable_item_ids or item.id in protected_item_ids:
            continue
        if (
            unit_mode == "group"
            and item.group_key is not None
            and item.group_key in contaminated_groups
        ):
            continue
        split = split_assignments.get(item.stable_key)
        if split in protected_splits:
            continue
        if working_splits and split not in working_splits:
            continue
        if allowed_splits is not None and split not in allowed_splits:
            continue
        if include_stable is not None and item.stable_key not in include_stable:
            continue
        if item.stable_key in exclude_stable:
            continue
        if include_groups is not None and item.group_key not in include_groups:
            continue
        if item.group_key is not None and item.group_key in exclude_groups:
            continue
        eligible.append(item)
    return eligible


def _feedback_selection_candidates(
    db: Session,
    run: models.SelectionRun,
    eligible: list[models.DatasetItem],
) -> list[models.FeedbackCandidate]:
    if run.feedback_set_version_id is None:
        return []
    candidate_key = (run.parameters or {}).get("candidate_key")
    eligible_ids = {item.id for item in eligible}
    candidates = (
        db.query(models.FeedbackCandidate)
        .filter(
            models.FeedbackCandidate.project_id == run.project_id,
            models.FeedbackCandidate.feedback_set_version_id == run.feedback_set_version_id,
        )
        .order_by(models.FeedbackCandidate.dataset_item_id, models.FeedbackCandidate.id)
        .all()
    )
    return [
        candidate
        for candidate in candidates
        if candidate.dataset_item_id in eligible_ids
        and (candidate_key is None or candidate.candidate_key == candidate_key)
    ]


def _confidence_fallback_reason(candidate: models.FeedbackCandidate, source: str) -> dict:
    if source != "score":
        return {}
    return {"signal_transform": "1 - confidence", "confidence": candidate.score}


def _signal_reason(
    strategy: str,
    signal_name: str,
    score: float,
    candidate: models.FeedbackCandidate,
    source: str,
) -> dict:
    return {
        "strategy": strategy,
        "selection_basis": "deterministic_rank",
        "probability_basis": "deterministic_rank",
        "signal": signal_name,
        "signal_value": score,
        "signal_source": source,
        "feedback_candidate_id": candidate.id,
        "candidate_key": candidate.candidate_key,
        **_confidence_fallback_reason(candidate, source),
    }


def _embedding_distance(
    left: tuple[float, ...],
    right: tuple[float, ...],
) -> float:
    distance = math.dist(left, right)
    if not math.isfinite(distance):
        raise ValidationError("Diversity embeddings produce a non-finite Euclidean distance")
    return distance


def _validate_embedding_dimensions(
    embeddings: dict[int, tuple[tuple[float, ...], models.FeedbackCandidate, str]],
) -> int:
    dimensions = {len(value[0]) for value in embeddings.values()}
    if len(dimensions) != 1:
        raise ValidationError("Diversity embeddings must all use the same vector dimension")
    return next(iter(dimensions))


MAX_EMBEDDING_DISTANCE_CALCULATIONS = 20_000_000


def _rank_embedding_diversity(
    embeddings: dict[int, tuple[tuple[float, ...], models.FeedbackCandidate, str]],
    item_by_id: dict[int, models.DatasetItem],
    limit: int,
    *,
    include_remaining: bool = False,
) -> list[tuple[models.DatasetItem, float, float, dict]]:
    dimension = _validate_embedding_dimensions(embeddings)
    pool_size = len(embeddings)
    greedy_limit = min(max(limit, 0), pool_size)
    if include_remaining:
        planned_calculations = (
            pool_size
            + greedy_limit * pool_size
            - greedy_limit * (greedy_limit + 1) // 2
        )
    elif greedy_limit > 0:
        planned_calculations = (
            pool_size
            + (greedy_limit - 1) * pool_size
            - (greedy_limit - 1) * greedy_limit // 2
        )
    else:
        planned_calculations = 0
    if planned_calculations > MAX_EMBEDDING_DISTANCE_CALCULATIONS:
        raise ValidationError(
            "Embedding diversity ranking requires "
            f"{planned_calculations:,} distance calculations, exceeding the "
            f"limit of {MAX_EMBEDDING_DISTANCE_CALCULATIONS:,}; reduce the "
            "selection limit or precompute diversity_score"
        )
    centroid = tuple(
        sum(value[0][axis] for value in embeddings.values()) / pool_size
        for axis in range(dimension)
    )
    remaining = dict(embeddings)
    scores = (
        {
            item_id: _embedding_distance(embedding, centroid)
            for item_id, (embedding, _, _) in remaining.items()
        }
        if greedy_limit > 0 or include_remaining
        else {}
    )
    ranked: list[tuple[models.DatasetItem, float, float, dict]] = []
    while remaining and len(ranked) < greedy_limit:
        item_id = min(
            remaining,
            key=lambda item_id: (
                -scores[item_id],
                item_by_id[item_id].stable_key,
                item_id,
            ),
        )
        item = item_by_id[item_id]
        embedding, candidate, source = remaining.pop(item_id)
        score = scores.pop(item_id)
        metric = "minimum_distance_to_selected" if ranked else "distance_to_centroid"
        ranked.append(
            (
                item,
                score,
                1.0,
                {
                    **_signal_reason(
                        "diversity",
                        "embedding",
                        score,
                        candidate,
                        source,
                    ),
                    "algorithm": "greedy_max_min",
                    "distance_metric": "euclidean",
                    "ranking_metric": metric,
                    "embedding_dimension": dimension,
                },
            )
        )
        if len(ranked) >= greedy_limit and not include_remaining:
            break
        for remaining_id, (vector, _, _) in remaining.items():
            distance = _embedding_distance(vector, embedding)
            scores[remaining_id] = (
                min(scores[remaining_id], distance) if len(ranked) > 1 else distance
            )
    if include_remaining and remaining:
        tail_metric = (
            "minimum_distance_to_selected" if ranked else "distance_to_centroid"
        )
        ordered_remaining = sorted(
            remaining,
            key=lambda item_id: (
                -scores[item_id],
                item_by_id[item_id].stable_key,
                item_id,
            ),
        )
        for item_id in ordered_remaining:
            item = item_by_id[item_id]
            _embedding, candidate, source = remaining[item_id]
            score = scores[item_id]
            ranked.append(
                (
                    item,
                    score,
                    1.0,
                    {
                        **_signal_reason(
                            "diversity",
                            "embedding",
                            score,
                            candidate,
                            source,
                        ),
                        "algorithm": "greedy_max_min",
                        "distance_metric": "euclidean",
                        "ranking_metric": tail_metric,
                        "embedding_dimension": dimension,
                    },
                )
            )
    return ranked


def _embedding_centroid_scores(
    embeddings: dict[int, tuple[tuple[float, ...], models.FeedbackCandidate, str]],
) -> tuple[dict[int, float], int]:
    dimension = _validate_embedding_dimensions(embeddings)
    centroid = tuple(
        sum(value[0][axis] for value in embeddings.values()) / len(embeddings)
        for axis in range(dimension)
    )
    return (
        {
            item_id: _embedding_distance(value[0], centroid)
            for item_id, value in embeddings.items()
        },
        dimension,
    )


def _augment_candidates_with_producers(
    context: UtilityContext,
    producer_keys: list[str],
) -> list[models.FeedbackCandidate]:
    if not producer_keys:
        return list(context.candidates)
    produced_by_item: dict[int, dict[str, Any]] = {}
    for producer_key in producer_keys:
        plugin = signal_producers.get(producer_key)
        signals = plugin.produce(context)
        for item_id, item_signals in signals.items():
            produced_by_item.setdefault(item_id, {}).update(item_signals)

    existing_by_item: dict[int, list[models.FeedbackCandidate]] = {}
    augmented: list[models.FeedbackCandidate] = []
    for cand in context.candidates:
        extra = produced_by_item.get(cand.dataset_item_id)
        if extra:
            merged = models.FeedbackCandidate(
                id=cand.id,
                project_id=cand.project_id,
                feedback_set_version_id=cand.feedback_set_version_id,
                dataset_item_id=cand.dataset_item_id,
                candidate_key=cand.candidate_key,
                output=cand.output,
                score=cand.score,
                explanation={**(cand.explanation or {}), **extra},
                content_hash=cand.content_hash,
            )
            augmented.append(merged)
            existing_by_item.setdefault(cand.dataset_item_id, []).append(merged)
        else:
            augmented.append(cand)
            existing_by_item.setdefault(cand.dataset_item_id, []).append(cand)

    for item in context.eligible_items:
        if item.id not in existing_by_item and item.id in produced_by_item:
            augmented.append(
                models.FeedbackCandidate(
                    id=0,
                    project_id=context.run.project_id,
                    feedback_set_version_id=0,
                    dataset_item_id=item.id,
                    candidate_key="produced",
                    output={},
                    score=None,
                    explanation=dict(produced_by_item[item.id]),
                    content_hash="",
                )
            )
    return augmented


def _materialized_selection_items(
    db: Session,
    run: models.SelectionRun,
    *,
    eligible: list[models.DatasetItem] | None = None,
) -> list[schemas.SelectionItem]:
    if run.strategy not in acquisition_utilities:
        supported = ", ".join(acquisition_utilities.keys())
        raise ValidationError(
            f"Automatic selection does not yet support {run.strategy!r}; "
            f"supported strategies: {supported}"
        )
    mode = operating_modes.get(run.operating_mode or "rapid_exploration")
    utility_plugin = acquisition_utilities.get(run.strategy)

    if eligible is None:
        eligible = _eligible_selection_items(db, run)
    if not eligible:
        raise ValidationError(
            "No eligible dataset items remain after excluding submitted annotations, "
            "open-round items, protected splits, and eligibility filtering"
        )

    parameters = dict(run.parameters or {})
    unit_mode = parameters.get("unit_mode", "item")
    sampling_law_key = parameters.get("sampling_law", mode.default_sampling_law)
    if not isinstance(sampling_law_key, str) or not sampling_law_key:
        raise ValidationError("Selection sampling_law must be a non-empty string")
    law_plugin = sampling_laws.get(sampling_law_key)
    explicit_limit = _validate_selection_parameters(
        parameters,
        len(eligible),
        run.strategy,
        utility_plugin.descriptor,
        law_plugin.descriptor,
    )
    task = _scoped(db, models.TaskVersion, run.task_version_id, run.project_id, "Task version")
    validate_plugin_compatibility(
        utility_plugin.descriptor,
        task_kind=task.task_kind,
        unit_mode=unit_mode,
        operating_mode=mode.key,
    )
    validate_plugin_compatibility(
        law_plugin.descriptor,
        task_kind=task.task_kind,
        unit_mode=unit_mode,
        operating_mode=mode.key,
    )
    for producer_key in parameters.get("signal_producers") or []:
        validate_plugin_compatibility(
            signal_producers.get_descriptor(producer_key),
            task_kind=task.task_kind,
            unit_mode=unit_mode,
            operating_mode=mode.key,
        )
    epsilon_floor = parameters.get("epsilon_floor", mode.default_epsilon_floor)
    if mode.require_positive_propensity:
        if (
            sampling_law_key == "deterministic_top_k"
            or not law_plugin.descriptor.certified_propensity
        ):
            raise ValidationError(
                f"Operating mode {mode.key!r} requires a certified positive-propensity "
                f"sampling law, got {sampling_law_key!r}"
            )
        if epsilon_floor is None or float(epsilon_floor) <= 0.0:
            raise ValidationError(
                f"Operating mode {mode.key!r} requires a positive epsilon_floor > 0"
            )

    budget_mode = parameters.get("budget_mode", "count")
    is_legacy_rapid = (
        mode.key == "rapid_exploration"
        and run.strategy in _AUTOMATIC_SELECTION_STRATEGIES
        and unit_mode == "item"
        and sampling_law_key == "deterministic_top_k"
        and budget_mode == "count"
        and not (_ACQUISITION_PARAMETER_KEYS & set(parameters))
    )

    resolved_item_limit = len(eligible) if explicit_limit is None else explicit_limit
    only_top_limit_needed = (
        sampling_law_key == "deterministic_top_k"
        and unit_mode == "item"
        and budget_mode == "count"
    )
    candidates = _feedback_selection_candidates(db, run, eligible)
    context_params: dict[str, Any] = {
        **parameters,
        "_resolved_limit": resolved_item_limit,
        "_diversity_greedy_limit": resolved_item_limit,
        "_diversity_include_remaining": not only_top_limit_needed,
    }
    initial_context = UtilityContext(
        db=db,
        run=run,
        eligible_items=eligible,
        candidates=candidates,
        parameters=context_params,
    )
    producer_keys = parameters.get("signal_producers") or []
    if producer_keys:
        candidates = _augment_candidates_with_producers(initial_context, producer_keys)
        context = UtilityContext(
            db=db,
            run=run,
            eligible_items=eligible,
            candidates=candidates,
            parameters=context_params,
        )
    else:
        context = initial_context

    scored_items = utility_plugin.score(context)
    item_reason_by_id = {item.id: dict(reason) for item, _utility, reason in scored_items}
    scored_units = aggregate_scored_units(
        scored_items,
        unit_mode=unit_mode,
        stratum_field=parameters.get("stratum_field"),
        parameters=parameters,
        seed=run.seed,
    )

    if budget_mode == "expert_minutes":
        budget = SamplingBudget(
            budget_mode="expert_minutes",
            max_units=explicit_limit,
            max_expert_minutes=parameters.get("max_expert_minutes"),
        )
    else:
        if explicit_limit is not None:
            max_units: int | None = min(explicit_limit, len(scored_units))
        elif (
            parameters.get("stratum_quotas") is not None
            and sampling_law_key == "stratified_propensity"
        ):
            max_units = None
        else:
            max_units = len(scored_units)
        budget = SamplingBudget(budget_mode="count", max_units=max_units)

    sampled_units = law_plugin.sample(
        scored_units,
        budget=budget,
        seed=run.seed,
        epsilon_floor=epsilon_floor,
        parameters=parameters,
    )

    if is_legacy_rapid:
        return [
            schemas.SelectionItem(
                dataset_item_id=sampled.unit.dataset_item_ids[0],
                rank=sampled.rank,
                score=None if run.strategy in {"all", "random"} else sampled.unit.utility,
                probability=sampled.inclusion_probability,
                reason=dict(sampled.unit.reason),
            )
            for sampled in sampled_units
        ]

    materialized: list[schemas.SelectionItem] = []
    item_rank = 0
    for sampled in sampled_units:
        for item_id in sampled.unit.dataset_item_ids:
            item_rank += 1
            base_reason = (
                {**sampled.unit.reason, **item_reason_by_id[item_id]}
                if item_id in item_reason_by_id
                else dict(sampled.unit.reason)
            )
            reason: dict[str, Any] = {
                **base_reason,
                "operating_mode": mode.key,
                "sampling_law": sampling_law_key,
            }
            if sampled.ipw_weight is not None:
                reason["ipw_weight"] = sampled.ipw_weight
                reason["probability_basis"] = sampling_law_key
            if epsilon_floor is not None:
                reason["epsilon_floor"] = float(epsilon_floor)
            if unit_mode == "group":
                reason["unit_mode"] = "group"
                reason["unit_key"] = sampled.unit.unit_key
                reason["unit_rank"] = sampled.rank
                reason["group_item_ids"] = list(sampled.unit.dataset_item_ids)
                reason["predicted_minutes"] = sampled.unit.predicted_minutes
                for group_meta_key in (
                    "group_reducer",
                    "group_size",
                    "representative_item_id",
                    "group_utility",
                ):
                    if group_meta_key in sampled.unit.reason:
                        reason[group_meta_key] = sampled.unit.reason[group_meta_key]
            elif budget_mode == "expert_minutes":
                reason["budget_mode"] = "expert_minutes"
                reason["predicted_minutes"] = sampled.unit.predicted_minutes
            if sampled.unit.stratum is not None:
                reason["stratum"] = sampled.unit.stratum
            for meta_key, meta_val in sampled.sampling_metadata.items():
                reason.setdefault(meta_key, meta_val)

            omit_score = (
                run.strategy in {"all", "random"}
                and unit_mode == "item"
                and sampling_law_key == "deterministic_top_k"
                and budget_mode == "count"
            )
            materialized.append(
                schemas.SelectionItem(
                    dataset_item_id=item_id,
                    rank=item_rank,
                    score=None if omit_score else sampled.unit.utility,
                    probability=sampled.inclusion_probability,
                    reason=reason,
                )
            )
    return materialized


def _selection_input_hash(run: models.SelectionRun) -> str:
    return _canonical_hash({
        field: getattr(run, field)
        for field in (
            "project_id",
            "cycle_id",
            "dataset_version_id",
            "task_version_id",
            "feedback_set_version_id",
            "split_map_id",
            "operating_mode",
            "strategy",
            "parameters",
            "eligibility_filter",
            "seed",
            "status",
        )
    })


def materialize_selection_run(
    db: Session,
    *,
    project_id: int,
    selection_run_id: int,
    actor: User,
) -> models.SelectionSetVersion:
    run = _scoped(
        db,
        models.SelectionRun,
        selection_run_id,
        project_id,
        "Selection run",
    )
    input_hash = _selection_input_hash(run)
    eligible_ids: set[int] | None = None
    items: list[schemas.SelectionItem] | None = None
    if run.status != "completed":
        eligible = _eligible_selection_items(db, run)
        eligible_ids = {item.id for item in eligible}
        items = _materialized_selection_items(db, run, eligible=eligible)

    access.authorize_project_write(
        db,
        actor,
        project_id,
        min_role="trainer",
        module="learning",
    )
    lock_holdout_policy(db, project_id)
    run = (
        db.query(models.SelectionRun)
        .filter(models.SelectionRun.id == selection_run_id)
        .populate_existing()
        .with_for_update()
        .one()
    )
    if run.status == "completed":
        existing = (
            db.query(models.SelectionSetVersion)
            .filter(models.SelectionSetVersion.selection_run_id == run.id)
            .order_by(models.SelectionSetVersion.version_number.desc())
            .first()
        )
        if existing is None:
            raise ConflictError("Completed selection run has no materialized selection set")
        return existing
    if items is None or _selection_input_hash(run) != input_hash:
        raise ConflictError("Selection run inputs changed during ranking; retry materialization")
    current_eligible_ids = {item.id for item in _eligible_selection_items(db, run)}
    if current_eligible_ids != eligible_ids:
        raise ConflictError("Selection eligibility changed during ranking; retry materialization")
    return create_selection_set(
        db,
        schemas.SelectionSetCreate(
            project_id=project_id,
            selection_run_id=run.id,
            items=items,
        ),
        actor,
        eligible_item_ids=sorted(current_eligible_ids),
    )


def create_selection_set(
    db: Session,
    data: schemas.SelectionSetCreate,
    actor: User,
    *,
    eligible_item_ids: list[int] | None = None,
) -> models.SelectionSetVersion:
    lock_holdout_policy(db, data.project_id)
    run = _scoped(db, models.SelectionRun, data.selection_run_id, data.project_id, "Selection run")
    run = (
        db.query(models.SelectionRun)
        .filter(models.SelectionRun.id == run.id)
        .populate_existing()
        .with_for_update()
        .one()
    )
    if run.status == "completed":
        raise ConflictError("A completed selection run cannot be rewritten")
    if eligible_item_ids is None:
        # Sets created directly through the API record the pool they were drawn from.
        eligible_item_ids = sorted(item.id for item in _eligible_selection_items(db, run))
    item_ids = [item.dataset_item_id for item in data.items]
    ranks = [item.rank for item in data.items]
    if len(item_ids) != len(set(item_ids)) or len(ranks) != len(set(ranks)):
        raise ValidationError("Selection item IDs and ranks must be unique")
    selected_by_id = _scoped_many(
        db, models.DatasetItem, item_ids, data.project_id, "Dataset item"
    )
    selected_items = [selected_by_id[item_id] for item_id in item_ids]
    if any(item.dataset_version_id != run.dataset_version_id for item in selected_items):
        raise ValidationError("Selected items must belong to the selection dataset version")

    protected_ids = protected_dataset_item_ids(db, selected_items, run.task_version_id)
    leaked = {item.stable_key for item in selected_items if item.id in protected_ids}
    split_map: models.SplitMap | None = None
    split_assignments: dict[str, str] = {}
    protected_splits: set[str] = set()
    working_splits: set[str] = set()
    if run.split_map_id is not None:
        split_map = _scoped(db, models.SplitMap, run.split_map_id, data.project_id, "Split map")
        split_assignments = dict(split_map.assignments or {})
        protected_splits = protected_pool_splits(split_map)
        if isinstance(split_map.pool_policy, Mapping):
            working_splits = set(split_map.pool_policy.get("working_splits") or [])
        protected_keys = {
            key for key, split in split_assignments.items() if split in protected_splits
        }
        leaked.update(
            item.stable_key for item in selected_items if item.stable_key in protected_keys
        )
    if leaked:
        raise ValidationError(
            "Protected evaluation items cannot enter active-learning selection: "
            + ", ".join(sorted(leaked)[:5])
        )

    mode = operating_modes.get(run.operating_mode or "rapid_exploration")
    if mode.require_pool_governance:
        assigned_splits = set(split_assignments.values())
        if (
            split_map is None
            or not protected_splits
            or (assigned_splits and not (assigned_splits & protected_splits))
        ):
            raise ValidationError(
                f"Operating mode {mode.key!r} requires SplitMap pool governance with "
                "non-empty check_splits, reserve_splits, or protected_splits"
            )

    params = run.parameters or {}
    if mode.require_positive_propensity:
        sampling_law_key = params.get("sampling_law", mode.default_sampling_law)
        if not isinstance(sampling_law_key, str) or not sampling_law_key:
            raise ValidationError("Selection sampling_law must be a non-empty string")
        law = sampling_laws.get(sampling_law_key)
        if sampling_law_key == "deterministic_top_k" or not law.descriptor.certified_propensity:
            raise ValidationError(
                f"Operating mode {mode.key!r} requires a certified positive-propensity "
                f"sampling law, got {sampling_law_key!r}"
            )
        raw_eps = params.get("epsilon_floor", mode.default_epsilon_floor)
        if (
            raw_eps is None
            or isinstance(raw_eps, bool)
            or not isinstance(raw_eps, int | float)
            or not math.isfinite(float(raw_eps))
            or float(raw_eps) <= 0.0
            or float(raw_eps) > 1.0
        ):
            raise ValidationError(
                f"Operating mode {mode.key!r} requires a positive epsilon_floor in (0, 1]"
            )
        eps_floor = float(raw_eps)
        invalid_probs = [
            item.dataset_item_id
            for item in data.items
            if item.probability is None
            or not math.isfinite(float(item.probability))
            or float(item.probability) + 1e-12 < eps_floor
            or float(item.probability) > 1.0 + 1e-12
        ]
        if invalid_probs:
            raise ValidationError(
                f"Operating mode {mode.key!r} requires every selection item probability "
                f"in [{eps_floor}, 1.0]"
            )

    reserved_ids = _unavailable_selection_item_ids(db, run, include_submitted=False)
    reserved_keys = sorted(item.stable_key for item in selected_items if item.id in reserved_ids)
    if reserved_keys:
        raise ValidationError(
            "Items currently reserved in open annotation rounds cannot be selected: "
            + ", ".join(reserved_keys[:5])
        )

    selected_groups: set[str] = set()
    group_peers: list[models.DatasetItem] = []
    if params.get("unit_mode") == "group":
        selected_groups = {item.group_key for item in selected_items if item.group_key is not None}
        if selected_groups:
            group_peers = (
                db.query(models.DatasetItem)
                .filter(
                    models.DatasetItem.project_id == data.project_id,
                    models.DatasetItem.dataset_version_id == run.dataset_version_id,
                    models.DatasetItem.group_key.in_(sorted(selected_groups)),
                )
                .all()
            )
            peer_protected_ids = protected_dataset_item_ids(db, group_peers, run.task_version_id)
            unavailable_all = _unavailable_selection_item_ids(db, run, include_submitted=True)
            tainted_groups = {
                peer.group_key
                for peer in group_peers
                if peer.group_key is not None
                and (
                    peer.id in peer_protected_ids
                    or peer.id in unavailable_all
                    or split_assignments.get(peer.stable_key) in protected_splits
                )
            }
            if tainted_groups:
                raise ValidationError(
                    "Contaminated group keys cannot enter group-mode active-learning selection: "
                    + ", ".join(sorted(tainted_groups)[:5])
                )

    eligibility_filter = run.eligibility_filter or {}
    allowed_filter_keys = {
        "include_stable_keys",
        "exclude_stable_keys",
        "include_group_keys",
        "exclude_group_keys",
        "splits",
    }
    unknown = set(eligibility_filter) - allowed_filter_keys
    if unknown:
        raise ValidationError(
            "Unsupported selection eligibility filters: "
            + ", ".join(sorted(str(key) for key in unknown))
        )
    include_stable = _filter_value_set(eligibility_filter, "include_stable_keys")
    exclude_stable = _filter_value_set(eligibility_filter, "exclude_stable_keys") or set()
    include_groups = _filter_value_set(eligibility_filter, "include_group_keys")
    exclude_groups = _filter_value_set(eligibility_filter, "exclude_group_keys") or set()
    allowed_splits = _filter_value_set(eligibility_filter, "splits")
    if allowed_splits is not None and (allowed_splits & protected_splits):
        raise ValidationError(
            "Protected splits cannot be requested by an active-learning selection"
        )
    ineligible_keys: list[str] = []
    for item in selected_items:
        split = split_assignments.get(item.stable_key)
        if working_splits and split not in working_splits:
            ineligible_keys.append(item.stable_key)
            continue
        if allowed_splits is not None and split not in allowed_splits:
            ineligible_keys.append(item.stable_key)
            continue
        if include_stable is not None and item.stable_key not in include_stable:
            ineligible_keys.append(item.stable_key)
            continue
        if item.stable_key in exclude_stable:
            ineligible_keys.append(item.stable_key)
            continue
        if include_groups is not None and item.group_key not in include_groups:
            ineligible_keys.append(item.stable_key)
            continue
        if item.group_key is not None and item.group_key in exclude_groups:
            ineligible_keys.append(item.stable_key)
            continue
    if ineligible_keys:
        raise ValidationError(
            "Selected items violate the selection run eligibility filter: "
            + ", ".join(sorted(ineligible_keys)[:5])
        )

    if params.get("unit_mode") == "group" and selected_groups:
        selected_id_set = set(item_ids)
        missing_group_peers: list[str] = []
        for peer in group_peers:
            if peer.id in selected_id_set:
                continue
            peer_split = split_assignments.get(peer.stable_key)
            if working_splits and peer_split not in working_splits:
                continue
            if allowed_splits is not None and peer_split not in allowed_splits:
                continue
            if include_stable is not None and peer.stable_key not in include_stable:
                continue
            if peer.stable_key in exclude_stable:
                continue
            if include_groups is not None and peer.group_key not in include_groups:
                continue
            if peer.group_key is not None and peer.group_key in exclude_groups:
                continue
            missing_group_peers.append(peer.stable_key)
        if missing_group_peers:
            raise ValidationError(
                "Group-mode selection must include all eligible items for each selected "
                "group; missing: "
                + ", ".join(sorted(missing_group_peers)[:5])
            )

    payloads = [item.model_dump() for item in sorted(data.items, key=lambda value: value.rank)]
    recorded_pool: list[int] | None = sorted(set(eligible_item_ids))
    if not set(item_ids) <= set(recorded_pool):
        # A hand-built set that reaches outside the pool has no known sampling frame.
        recorded_pool = None
    selection_set = models.SelectionSetVersion(
        project_id=data.project_id,
        selection_run_id=run.id,
        version_number=_next_version(
            db,
            models.SelectionSetVersion,
            models.SelectionSetVersion.selection_run_id,
            run.id,
        ),
        items=payloads,
        item_count=len(payloads),
        eligible_item_ids=recorded_pool,
        content_hash=_canonical_hash(payloads),
        created_by_user_id=actor.id,
    )
    db.add(selection_set)
    run.status = "completed"
    _commit(db, "Could not finalize the selection set")
    db.refresh(selection_set)
    return selection_set
