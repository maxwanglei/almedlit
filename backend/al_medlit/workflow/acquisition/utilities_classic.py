"""Classic acquisition utility strategies preserving exact backward-compatible semantics."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from al_medlit.core.exceptions import ValidationError
from al_medlit.workflow import models

from .contracts import PluginDescriptor, UtilityContext
from .registries import AcquisitionPluginRegistry


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _candidate_scalar_signal(
    candidate: models.FeedbackCandidate,
    signal_key: str,
    *,
    allow_candidate_score: bool = False,
) -> tuple[float, str] | None:
    for container_name, values in (
        ("explanation", candidate.explanation),
        ("output", candidate.output),
    ):
        if not isinstance(values, dict) or signal_key not in values:
            continue
        value = _finite_float(values[signal_key])
        if value is None:
            raise ValidationError(
                f"Feedback candidate {candidate.id} has an invalid finite numeric "
                f"{container_name}.{signal_key} signal"
            )
        return value, f"{container_name}.{signal_key}"
    if allow_candidate_score and candidate.score is not None:
        value = _finite_float(candidate.score)
        if value is None or not 0.0 <= value <= 1.0:
            raise ValidationError(
                f"Feedback candidate {candidate.id} requires a finite confidence score "
                "in [0, 1] for uncertainty selection"
            )
        return 1.0 - value, "score"
    return None


def _candidate_embedding(
    candidate: models.FeedbackCandidate,
) -> tuple[tuple[float, ...], str] | None:
    for container_name, values in (
        ("explanation", candidate.explanation),
        ("output", candidate.output),
    ):
        if not isinstance(values, dict) or "embedding" not in values:
            continue
        raw_embedding = values["embedding"]
        if not isinstance(raw_embedding, list) or not raw_embedding:
            raise ValidationError(
                f"Feedback candidate {candidate.id} has an invalid non-empty "
                f"{container_name}.embedding vector"
            )
        parsed: list[float] = []
        for raw_val in raw_embedding:
            num = _finite_float(raw_val)
            if num is None:
                raise ValidationError(
                    f"Feedback candidate {candidate.id} has a non-numeric or non-finite "
                    f"{container_name}.embedding vector"
                )
            parsed.append(num)
        return tuple(parsed), f"{container_name}.embedding"
    return None


def _candidate_groups(
    candidates: Sequence[models.FeedbackCandidate],
) -> dict[int, list[models.FeedbackCandidate]]:
    groups: dict[int, list[models.FeedbackCandidate]] = {}
    for candidate in candidates:
        groups.setdefault(candidate.dataset_item_id, []).append(candidate)
    return groups


def _best_scalar_signals(
    groups: dict[int, list[models.FeedbackCandidate]],
    signal_key: str,
    *,
    allow_candidate_score: bool = False,
) -> tuple[dict[int, tuple[float, models.FeedbackCandidate, str]], list[int]]:
    best_by_item: dict[int, tuple[float, models.FeedbackCandidate, str]] = {}
    missing_item_ids: list[int] = []
    for item_id, item_candidates in groups.items():
        scored: list[tuple[float, models.FeedbackCandidate, str]] = []
        for candidate in item_candidates:
            signal = _candidate_scalar_signal(
                candidate,
                signal_key,
                allow_candidate_score=allow_candidate_score,
            )
            if signal is not None:
                scored.append((signal[0], candidate, signal[1]))
        if not scored:
            missing_item_ids.append(item_id)
            continue
        best_by_item[item_id] = max(
            scored,
            key=lambda value: (value[0], -value[1].id),
        )
    return best_by_item, sorted(missing_item_ids)


def _best_embeddings(
    groups: dict[int, list[models.FeedbackCandidate]],
) -> tuple[dict[int, tuple[tuple[float, ...], models.FeedbackCandidate, str]], list[int]]:
    best_by_item: dict[int, tuple[tuple[float, ...], models.FeedbackCandidate, str]] = {}
    missing_item_ids: list[int] = []
    for item_id, item_candidates in groups.items():
        available: list[tuple[tuple[float, ...], models.FeedbackCandidate, str]] = []
        for candidate in item_candidates:
            signal = _candidate_embedding(candidate)
            if signal is not None:
                available.append((signal[0], candidate, signal[1]))
        if not available:
            missing_item_ids.append(item_id)
            continue
        best_by_item[item_id] = min(available, key=lambda value: value[1].id)
    return best_by_item, sorted(missing_item_ids)


def _confidence_fallback_reason(candidate: models.FeedbackCandidate, source: str) -> dict[str, Any]:
    if source != "score":
        return {}
    return {"signal_transform": "1 - confidence", "confidence": candidate.score}


def _signal_reason(
    strategy: str,
    signal_name: str,
    score: float,
    candidate: models.FeedbackCandidate,
    source: str,
) -> dict[str, Any]:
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


def _stable_hash_score(run: models.SelectionRun, item: models.DatasetItem) -> float:
    digest = hashlib.sha256(
        f"{run.seed}\x00{item.stable_key}\x00{item.content_hash}".encode()
    ).digest()
    return int.from_bytes(digest, "big") / ((1 << (len(digest) * 8)) - 1)


def _require_feedback_coverage(
    context: UtilityContext,
    *,
    strategy: str,
    allow_hash_fallback: bool = False,
) -> tuple[dict[int, models.DatasetItem], dict[int, list[models.FeedbackCandidate]]]:
    has_synthesized_candidates = bool(context.candidates)
    if (
        context.run.feedback_set_version_id is None
        and not has_synthesized_candidates
        and not (strategy == "diversity" and allow_hash_fallback)
    ):
        if strategy == "diversity":
            raise ValidationError(
                "Diversity selection requires a pinned feedback_set_version_id; "
                "enable allow_stable_hash_fallback explicitly to use the hash fallback"
            )
        raise ValidationError(f"{strategy} selection requires a pinned feedback_set_version_id")
    item_by_id = {item.id: item for item in context.eligible_items}
    groups = _candidate_groups(context.candidates)
    if (context.run.feedback_set_version_id is not None or has_synthesized_candidates) and (
        set(item_by_id) - set(groups)
    ):
        raise ValidationError("Feedback selection requires predictions for every eligible item")
    return item_by_id, groups


def _hybrid_weights(parameters: Mapping[str, Any]) -> tuple[float, float, dict[str, float]]:
    uncertainty = parameters.get("uncertainty_weight", 0.5)
    diversity = parameters.get("diversity_weight", 0.5)
    uncertainty_value = _finite_float(uncertainty)
    diversity_value = _finite_float(diversity)
    if (
        uncertainty_value is None
        or diversity_value is None
        or uncertainty_value < 0
        or diversity_value < 0
        or uncertainty_value + diversity_value <= 0
    ):
        raise ValidationError(
            "Hybrid selection weights must be finite, non-negative numbers with a positive total"
        )
    total = uncertainty_value + diversity_value
    if not math.isfinite(total):
        raise ValidationError("Hybrid selection weight total must be finite")
    return (
        uncertainty_value / total,
        diversity_value / total,
        {
            "uncertainty": uncertainty_value,
            "diversity": diversity_value,
            "normalized_uncertainty": uncertainty_value / total,
            "normalized_diversity": diversity_value / total,
        },
    )


def _min_max_normalize(values: dict[int, float]) -> tuple[dict[int, float], dict[str, Any]]:
    minimum = min(values.values())
    maximum = max(values.values())
    if maximum == minimum:
        normalized = {item_id: 1.0 for item_id in values}
        constant_value: float | None = 1.0
    else:
        span = maximum - minimum
        if not math.isfinite(span):
            raise ValidationError("Hybrid selection signal range is too large to normalize safely")
        normalized = {item_id: (value - minimum) / span for item_id, value in values.items()}
        constant_value = None
    return normalized, {
        "method": "min_max",
        "minimum": minimum,
        "maximum": maximum,
        "constant_result": constant_value,
    }


_UNCERTAINTY_METRIC_SIGNALS: dict[str, str] = {
    "uncertainty": "uncertainty",
    "least_confidence": "least_confidence",
    "margin": "margin_uncertainty",
    "margin_uncertainty": "margin_uncertainty",
    "entropy": "normalized_entropy",
    "normalized_entropy": "normalized_entropy",
}


def _best_confidence_complements(
    groups: dict[int, list[models.FeedbackCandidate]],
) -> tuple[dict[int, tuple[float, models.FeedbackCandidate, str]], list[int]]:
    best_by_item: dict[int, tuple[float, models.FeedbackCandidate, str]] = {}
    missing_item_ids: list[int] = []
    for item_id, item_candidates in groups.items():
        scored: list[tuple[float, models.FeedbackCandidate, str]] = []
        for candidate in item_candidates:
            explicit = _candidate_scalar_signal(
                candidate,
                "confidence_complement",
                allow_candidate_score=False,
            )
            if explicit is not None:
                scored.append((explicit[0], candidate, explicit[1]))
                continue
            if candidate.score is not None:
                conf = _finite_float(candidate.score)
                if conf is None or not 0.0 <= conf <= 1.0:
                    raise ValidationError(
                        f"Feedback candidate {candidate.id} requires a finite confidence "
                        "score in [0, 1] for confidence_complement"
                    )
                scored.append((1.0 - conf, candidate, "score"))
        if not scored:
            missing_item_ids.append(item_id)
            continue
        best_by_item[item_id] = max(scored, key=lambda value: (value[0], -value[1].id))
    return best_by_item, sorted(missing_item_ids)


@dataclass(frozen=True)
class AllUtilityPlugin:
    key: str = "all"
    descriptor: PluginDescriptor = PluginDescriptor(
        key="all",
        kind="utility",
        label="All Eligible Items",
        description="Deterministic stable-key enumeration over all eligible items.",
    )

    def score(
        self, context: UtilityContext
    ) -> list[tuple[models.DatasetItem, float, dict[str, Any]]]:
        eligible_count = len(context.eligible_items)
        limit = int(context.parameters.get("_resolved_limit", eligible_count))
        return [
            (
                item,
                1.0,
                {
                    "strategy": "all",
                    "selection_basis": "stable_key_order",
                    "probability_basis": "deterministic_inclusion",
                    "eligible_count": eligible_count,
                    "selection_limit": limit,
                },
            )
            for item in context.eligible_items
        ]


@dataclass(frozen=True)
class RandomUtilityPlugin:
    key: str = "random"
    descriptor: PluginDescriptor = PluginDescriptor(
        key="random",
        kind="utility",
        label="Seeded Uniform Random",
        description="Reproducible SHA-256 seeded uniform order across eligible items.",
    )

    def score(
        self, context: UtilityContext
    ) -> list[tuple[models.DatasetItem, float, dict[str, Any]]]:
        eligible = list(context.eligible_items)
        eligible_count = len(eligible)
        limit = int(context.parameters.get("_resolved_limit", eligible_count))
        ranked_random = sorted(
            eligible,
            key=lambda item: (
                hashlib.sha256(
                    f"{context.run.seed}\x00{item.stable_key}\x00{item.content_hash}".encode()
                ).hexdigest(),
                item.stable_key,
                item.id,
            ),
        )
        return [
            (
                item,
                1.0,
                {
                    "strategy": "random",
                    "selection_basis": "seeded_sha256_order",
                    "probability_basis": "uniform_without_replacement",
                    "eligible_count": eligible_count,
                    "selection_limit": limit,
                    "hash_algorithm": "sha256",
                    "hash_input_fields": ["seed", "stable_key", "content_hash"],
                    "seed": context.run.seed,
                },
            )
            for item in ranked_random
        ]


@dataclass(frozen=True)
class ScalarSignalUtilityPlugin:
    key: str
    signal_name: str
    allow_candidate_score: bool
    descriptor: PluginDescriptor

    def score(
        self, context: UtilityContext
    ) -> list[tuple[models.DatasetItem, float, dict[str, Any]]]:
        item_by_id, groups = _require_feedback_coverage(context, strategy=self.key)
        signals, missing_item_ids = _best_scalar_signals(
            groups,
            self.signal_name,
            allow_candidate_score=self.allow_candidate_score,
        )
        if not signals:
            raise ValidationError(
                f"No eligible feedback candidates provide a finite {self.signal_name} signal"
            )
        if missing_item_ids:
            raise ValidationError(
                f"{self.key} selection requires {self.signal_name} for every "
                "candidate-covered item; missing dataset item IDs: "
                + ", ".join(str(item_id) for item_id in missing_item_ids[:5])
            )
        ranked = [
            (
                item_by_id[item_id],
                score,
                _signal_reason(self.key, self.signal_name, score, candidate, source),
            )
            for item_id, (score, candidate, source) in signals.items()
        ]
        ranked.sort(key=lambda value: (-value[1], value[0].stable_key, value[0].id))
        return ranked


@dataclass(frozen=True)
class DiversityUtilityPlugin:
    key: str = "diversity"
    descriptor: PluginDescriptor = PluginDescriptor(
        key="diversity",
        kind="utility",
        label="Diversity",
        description="Diversity score, greedy max-min embedding distance, or opt-in hash fallback.",
        parameter_schema={
            "properties": {
                "candidate_key": {"type": "string"},
                "allow_stable_hash_fallback": {"type": "boolean"},
            }
        },
        required_signals=("diversity_score", "embedding"),
    )

    def score(
        self, context: UtilityContext
    ) -> list[tuple[models.DatasetItem, float, dict[str, Any]]]:
        allow_hash_fallback = context.parameters.get("allow_stable_hash_fallback") is True
        item_by_id, groups = _require_feedback_coverage(
            context,
            strategy="diversity",
            allow_hash_fallback=allow_hash_fallback,
        )
        diversity, missing_diversity = _best_scalar_signals(groups, "diversity_score")
        if groups and not missing_diversity:
            ranked = [
                (
                    item_by_id[item_id],
                    score,
                    _signal_reason("diversity", "diversity_score", score, candidate, source),
                )
                for item_id, (score, candidate, source) in diversity.items()
            ]
            ranked.sort(key=lambda value: (-value[1], value[0].stable_key, value[0].id))
            return ranked

        embeddings, missing_embeddings = _best_embeddings(groups)
        if groups and not missing_embeddings:
            from al_medlit.workflow.services import selection as selection_service

            greedy_limit = int(
                context.parameters.get("_diversity_greedy_limit", len(embeddings))
            )
            include_remaining = bool(
                context.parameters.get("_diversity_include_remaining", False)
            )
            greedy_ranked = selection_service._rank_embedding_diversity(
                embeddings,
                item_by_id,
                greedy_limit,
                include_remaining=include_remaining,
            )
            return [(item, score, reason) for item, score, _prob, reason in greedy_ranked]

        if allow_hash_fallback:
            ranked_hash = [
                (
                    item,
                    _stable_hash_score(context.run, item),
                    {
                        "strategy": "diversity",
                        "selection_basis": "deterministic_rank",
                        "probability_basis": "deterministic_rank",
                        "signal": "stable_hash",
                        "signal_source": "stable_hash_fallback",
                        "fallback_explicitly_enabled": True,
                        "hash_algorithm": "sha256",
                        "hash_input_fields": ["seed", "stable_key", "content_hash"],
                        "seed": context.run.seed,
                    },
                )
                for item in context.eligible_items
            ]
            ranked_hash.sort(key=lambda value: (-value[1], value[0].stable_key, value[0].id))
            return ranked_hash

        raise ValidationError(
            "Diversity selection requires diversity_score or same-dimension "
            "embedding signals for every candidate-covered item; enable "
            "allow_stable_hash_fallback explicitly to use the hash fallback"
        )


@dataclass(frozen=True)
class HybridUncertaintyDiversityPlugin:
    key: str = "hybrid_uncertainty_diversity"
    descriptor: PluginDescriptor = PluginDescriptor(
        key="hybrid_uncertainty_diversity",
        kind="utility",
        label="Hybrid Uncertainty + Diversity",
        description="Weighted min-max normalized combination of uncertainty and diversity.",
        parameter_schema={
            "properties": {
                "candidate_key": {"type": "string"},
                "allow_stable_hash_fallback": {"type": "boolean"},
                "uncertainty_weight": {"type": "number"},
                "diversity_weight": {"type": "number"},
            }
        },
        required_signals=("uncertainty", "diversity_score", "embedding"),
    )

    def score(
        self, context: UtilityContext
    ) -> list[tuple[models.DatasetItem, float, dict[str, Any]]]:
        item_by_id, groups = _require_feedback_coverage(
            context, strategy="hybrid_uncertainty_diversity"
        )
        if not context.candidates:
            raise ValidationError(
                "Hybrid uncertainty-diversity selection requires eligible feedback candidates"
            )
        uncertainty, missing_uncertainty = _best_scalar_signals(
            groups,
            "uncertainty",
            allow_candidate_score=True,
        )
        if missing_uncertainty:
            raise ValidationError(
                "Hybrid selection requires an uncertainty signal for every candidate-covered "
                "item; missing dataset item IDs: "
                + ", ".join(str(item_id) for item_id in missing_uncertainty[:5])
            )

        diversity, missing_diversity = _best_scalar_signals(groups, "diversity_score")
        diversity_scores: dict[int, float]
        diversity_details: dict[int, dict[str, Any]]
        if not missing_diversity:
            diversity_scores = {item_id: value[0] for item_id, value in diversity.items()}
            diversity_details = {
                item_id: {
                    "signal": "diversity_score",
                    "signal_source": source,
                    "feedback_candidate_id": candidate.id,
                    "candidate_key": candidate.candidate_key,
                }
                for item_id, (_, candidate, source) in diversity.items()
            }
        else:
            embeddings, missing_embeddings = _best_embeddings(groups)
            if not missing_embeddings:
                from al_medlit.workflow.services import selection as selection_service

                diversity_scores, dimension = selection_service._embedding_centroid_scores(
                    embeddings
                )
                diversity_details = {
                    item_id: {
                        "signal": "embedding_centroid_distance",
                        "signal_source": source,
                        "feedback_candidate_id": candidate.id,
                        "candidate_key": candidate.candidate_key,
                        "embedding_dimension": dimension,
                        "distance_metric": "euclidean",
                    }
                    for item_id, (_, candidate, source) in embeddings.items()
                }
            elif context.parameters.get("allow_stable_hash_fallback") is True:
                diversity_scores = {
                    item_id: _stable_hash_score(context.run, item_by_id[item_id])
                    for item_id in groups
                }
                diversity_details = {
                    item_id: {
                        "signal": "stable_hash",
                        "signal_source": "stable_hash_fallback",
                        "fallback_explicitly_enabled": True,
                        "hash_algorithm": "sha256",
                        "hash_input_fields": ["seed", "stable_key", "content_hash"],
                        "seed": context.run.seed,
                    }
                    for item_id in groups
                }
            else:
                raise ValidationError(
                    "Hybrid selection requires diversity_score or same-dimension embedding "
                    "signals for every candidate-covered item; enable "
                    "allow_stable_hash_fallback explicitly to use the hash fallback"
                )

        uncertainty_scores = {item_id: value[0] for item_id, value in uncertainty.items()}
        normalized_uncertainty, uncertainty_normalization = _min_max_normalize(uncertainty_scores)
        normalized_diversity, diversity_normalization = _min_max_normalize(diversity_scores)
        uncertainty_weight, diversity_weight, weights = _hybrid_weights(context.parameters)
        ranked: list[tuple[models.DatasetItem, float, dict[str, Any]]] = []
        for item_id, (uncertainty_score, candidate, source) in uncertainty.items():
            combined = (
                uncertainty_weight * normalized_uncertainty[item_id]
                + diversity_weight * normalized_diversity[item_id]
            )
            ranked.append(
                (
                    item_by_id[item_id],
                    combined,
                    {
                        "strategy": "hybrid_uncertainty_diversity",
                        "selection_basis": "deterministic_rank",
                        "probability_basis": "deterministic_rank",
                        "score_formula": "weighted_min_max_normalized_sum",
                        "weights": weights,
                        "uncertainty": {
                            "raw_score": uncertainty_score,
                            "normalized_score": normalized_uncertainty[item_id],
                            "signal_source": source,
                            "feedback_candidate_id": candidate.id,
                            "candidate_key": candidate.candidate_key,
                            "normalization": uncertainty_normalization,
                            **_confidence_fallback_reason(candidate, source),
                        },
                        "diversity": {
                            "raw_score": diversity_scores[item_id],
                            "normalized_score": normalized_diversity[item_id],
                            "normalization": diversity_normalization,
                            **diversity_details[item_id],
                        },
                    },
                )
            )
        ranked.sort(key=lambda value: (-value[1], value[0].stable_key, value[0].id))
        return ranked


@dataclass(frozen=True)
class UncertaintyUtilityPlugin:
    key: str = "uncertainty"
    descriptor: PluginDescriptor = PluginDescriptor(
        key="uncertainty",
        kind="utility",
        label="Uncertainty",
        description=(
            "Ranks items by least_confidence, margin_uncertainty, normalized_entropy, "
            "explicit uncertainty signal, or 1 - confidence score."
        ),
        parameter_schema={
            "properties": {
                "candidate_key": {"type": "string"},
                "metric": {
                    "type": "string",
                    "enum": [
                        "uncertainty",
                        "least_confidence",
                        "margin",
                        "margin_uncertainty",
                        "entropy",
                        "normalized_entropy",
                    ],
                },
            }
        },
        required_signals=("uncertainty",),
    )

    def score(
        self, context: UtilityContext
    ) -> list[tuple[models.DatasetItem, float, dict[str, Any]]]:
        raw_metric = context.parameters.get("metric", "uncertainty")
        if not isinstance(raw_metric, str) or raw_metric not in _UNCERTAINTY_METRIC_SIGNALS:
            raise ValidationError(
                f"Unsupported uncertainty metric {raw_metric!r}; expected one of "
                "uncertainty, least_confidence, margin_uncertainty, normalized_entropy"
            )
        signal_name = _UNCERTAINTY_METRIC_SIGNALS[raw_metric]
        allow_candidate_score = signal_name == "uncertainty"
        item_by_id, groups = _require_feedback_coverage(context, strategy=self.key)
        signals, missing_item_ids = _best_scalar_signals(
            groups,
            signal_name,
            allow_candidate_score=allow_candidate_score,
        )
        if not signals:
            raise ValidationError(
                f"No eligible feedback candidates provide a finite {signal_name} signal"
            )
        if missing_item_ids:
            raise ValidationError(
                f"{self.key} selection requires {signal_name} for every "
                "candidate-covered item; missing dataset item IDs: "
                + ", ".join(str(item_id) for item_id in missing_item_ids[:5])
            )
        ranked = [
            (
                item_by_id[item_id],
                score,
                _signal_reason(self.key, signal_name, score, candidate, source),
            )
            for item_id, (score, candidate, source) in signals.items()
        ]
        ranked.sort(key=lambda value: (-value[1], value[0].stable_key, value[0].id))
        return ranked


@dataclass(frozen=True)
class _ResolvedHybridComponent:
    signal: str
    raw_weight: float
    normalized_weight: float
    raw_scores: dict[int, float]
    normalized_scores: dict[int, float]
    normalization_meta: dict[str, Any]
    item_details: dict[int, dict[str, Any]]


@dataclass(frozen=True)
class HybridMultiSignalPlugin:
    key: str = "hybrid_multi_signal"
    descriptor: PluginDescriptor = PluginDescriptor(
        key="hybrid_multi_signal",
        kind="utility",
        label="Hybrid Multi-Signal",
        description=(
            "Weighted min-max normalized combination of arbitrary scalar signals, "
            "confidence_complement, and embedding_diversity."
        ),
        parameter_schema={
            "properties": {
                "components": {"type": "array"},
                "candidate_key": {"type": "string"},
            }
        },
    )

    def score(
        self, context: UtilityContext
    ) -> list[tuple[models.DatasetItem, float, dict[str, Any]]]:
        raw_components = context.parameters.get("components")
        if not isinstance(raw_components, list) or not raw_components:
            raise ValidationError("hybrid_multi_signal requires a non-empty 'components' list")

        parsed_specs: list[tuple[str, float]] = []
        seen_signals: set[str] = set()
        for index, entry in enumerate(raw_components):
            if not isinstance(entry, Mapping):
                raise ValidationError(
                    f"hybrid_multi_signal components[{index}] must be an object"
                )
            unknown_keys = set(entry) - {"signal", "weight"}
            if unknown_keys:
                raise ValidationError(
                    f"Unsupported keys in hybrid_multi_signal components[{index}]: "
                    + ", ".join(sorted(str(k) for k in unknown_keys))
                )
            signal_name = entry.get("signal")
            if not isinstance(signal_name, str) or not signal_name.strip():
                raise ValidationError(
                    f"hybrid_multi_signal components[{index}].signal must be a non-empty string"
                )
            signal_name = signal_name.strip()
            if signal_name in seen_signals:
                raise ValidationError(
                    f"Duplicate signal {signal_name!r} in hybrid_multi_signal components"
                )
            seen_signals.add(signal_name)

            weight = _finite_float(entry.get("weight"))
            if weight is None or weight <= 0.0:
                raise ValidationError(
                    f"hybrid_multi_signal components[{index}].weight must be a positive "
                    "finite number"
                )
            parsed_specs.append((signal_name, weight))

        total_weight = sum(weight for _, weight in parsed_specs)
        if not math.isfinite(total_weight) or total_weight <= 0.0:
            raise ValidationError("hybrid_multi_signal total component weight must be finite")

        item_by_id, groups = _require_feedback_coverage(context, strategy=self.key)
        if not context.candidates:
            raise ValidationError(
                "hybrid_multi_signal selection requires eligible feedback candidates"
            )

        resolved_components: list[_ResolvedHybridComponent] = []
        for signal_name, raw_weight in parsed_specs:
            norm_weight = raw_weight / total_weight
            raw_scores: dict[int, float]
            item_details: dict[int, dict[str, Any]]

            if signal_name == "embedding_diversity":
                embeddings, missing_embeddings = _best_embeddings(groups)
                if not embeddings or missing_embeddings:
                    raise ValidationError(
                        "hybrid_multi_signal 'embedding_diversity' requires same-dimension "
                        "embedding signals for every eligible item; missing dataset item IDs: "
                        + ", ".join(str(item_id) for item_id in missing_embeddings[:5])
                    )
                from al_medlit.workflow.services import selection as selection_service

                raw_scores, dimension = selection_service._embedding_centroid_scores(embeddings)
                item_details = {
                    item_id: {
                        "signal_source": source,
                        "feedback_candidate_id": candidate.id,
                        "candidate_key": candidate.candidate_key,
                        "embedding_dimension": dimension,
                        "distance_metric": "euclidean",
                    }
                    for item_id, (_, candidate, source) in embeddings.items()
                }
            elif signal_name == "confidence_complement":
                complements, missing_comp = _best_confidence_complements(groups)
                if not complements or missing_comp:
                    raise ValidationError(
                        "hybrid_multi_signal 'confidence_complement' requires a confidence "
                        "score in [0, 1] for every eligible item; missing dataset item IDs: "
                        + ", ".join(str(item_id) for item_id in missing_comp[:5])
                    )
                raw_scores = {item_id: val[0] for item_id, val in complements.items()}
                item_details = {
                    item_id: {
                        "signal_source": source,
                        "feedback_candidate_id": candidate.id,
                        "candidate_key": candidate.candidate_key,
                        **_confidence_fallback_reason(candidate, source),
                    }
                    for item_id, (_, candidate, source) in complements.items()
                }
            else:
                scalars, missing_scalars = _best_scalar_signals(
                    groups,
                    signal_name,
                    allow_candidate_score=(signal_name == "uncertainty"),
                )
                if not scalars or missing_scalars:
                    raise ValidationError(
                        f"hybrid_multi_signal requires {signal_name!r} for every eligible "
                        "item; missing dataset item IDs: "
                        + ", ".join(str(item_id) for item_id in missing_scalars[:5])
                    )
                raw_scores = {item_id: val[0] for item_id, val in scalars.items()}
                item_details = {
                    item_id: {
                        "signal_source": source,
                        "feedback_candidate_id": candidate.id,
                        "candidate_key": candidate.candidate_key,
                        **_confidence_fallback_reason(candidate, source),
                    }
                    for item_id, (_, candidate, source) in scalars.items()
                }

            norm_scores, norm_meta = _min_max_normalize(raw_scores)
            resolved_components.append(
                _ResolvedHybridComponent(
                    signal=signal_name,
                    raw_weight=raw_weight,
                    normalized_weight=norm_weight,
                    raw_scores=raw_scores,
                    normalized_scores=norm_scores,
                    normalization_meta=norm_meta,
                    item_details=item_details,
                )
            )

        ranked: list[tuple[models.DatasetItem, float, dict[str, Any]]] = []
        for item_id, item in item_by_id.items():
            combined = sum(
                comp.normalized_weight * comp.normalized_scores[item_id]
                for comp in resolved_components
            )
            ranked.append(
                (
                    item,
                    combined,
                    {
                        "strategy": "hybrid_multi_signal",
                        "selection_basis": "deterministic_rank",
                        "probability_basis": "deterministic_rank",
                        "score_formula": "weighted_min_max_normalized_sum",
                        "total_weight": total_weight,
                        "components": {
                            comp.signal: {
                                "signal": comp.signal,
                                "weight": comp.raw_weight,
                                "normalized_weight": comp.normalized_weight,
                                "raw_score": comp.raw_scores[item_id],
                                "normalized_score": comp.normalized_scores[item_id],
                                "weighted_contribution": (
                                    comp.normalized_weight * comp.normalized_scores[item_id]
                                ),
                                "normalization": comp.normalization_meta,
                                **comp.item_details[item_id],
                            }
                            for comp in resolved_components
                        },
                    },
                )
            )
        ranked.sort(key=lambda value: (-value[1], value[0].stable_key, value[0].id))
        return ranked


def register_builtin_classic_utilities(registry: AcquisitionPluginRegistry) -> None:
    registry.register(AllUtilityPlugin(), replace=True)
    registry.register(RandomUtilityPlugin(), replace=True)
    registry.register(UncertaintyUtilityPlugin(), replace=True)
    registry.register(DiversityUtilityPlugin(), replace=True)
    registry.register(
        ScalarSignalUtilityPlugin(
            key="disagreement",
            signal_name="disagreement_score",
            allow_candidate_score=False,
            descriptor=PluginDescriptor(
                key="disagreement",
                kind="utility",
                label="Disagreement",
                description="Ranks items by ensemble or multi-producer disagreement_score.",
                parameter_schema={"properties": {"candidate_key": {"type": "string"}}},
                required_signals=("disagreement_score",),
            ),
        ),
        replace=True,
    )
    registry.register(
        ScalarSignalUtilityPlugin(
            key="error_based",
            signal_name="error_score",
            allow_candidate_score=False,
            descriptor=PluginDescriptor(
                key="error_based",
                kind="utility",
                label="Error-Based",
                description="Ranks items by predicted error propensity error_score.",
                parameter_schema={"properties": {"candidate_key": {"type": "string"}}},
                required_signals=("error_score",),
            ),
        ),
        replace=True,
    )
    registry.register(HybridUncertaintyDiversityPlugin(), replace=True)
    registry.register(HybridMultiSignalPlugin(), replace=True)
