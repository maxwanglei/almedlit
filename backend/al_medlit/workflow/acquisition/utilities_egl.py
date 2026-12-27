"""Error-Guided Learning signal producer, Repair-Delta utility, and Contextual Bandit utility."""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from al_medlit.co_learning.error_guideline_learning.models import ErrorPattern, GuidelineAtom
from al_medlit.core.database import register_models
from al_medlit.core.exceptions import ConflictError, ValidationError
from al_medlit.corpus.models import Document
from al_medlit.workflow import models

from .contracts import PluginDescriptor, UtilityContext
from .producers import (
    _candidate_payload,
    _canonical_json_bytes,
    _canonical_json_str,
    _extract_structured_records,
    _iter_dataset_items,
    _synthesize_valid_task_output,
    _validate_common_run_scope,
)
from .registries import AcquisitionPluginRegistry

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from al_medlit.core.storage import ObjectStorage

_WORD_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.+-]*")
_SEVERITY_WEIGHTS: dict[str, float] = {
    "low": 0.5,
    "medium": 1.0,
    "high": 1.5,
    "critical": 2.0,
}
_EGL_SIGNAL_KEYS = {
    "error_similarity",
    "raw_error_similarity",
    "value_error_similarity",
    "condition_error_similarity",
    "cluster_repair_leverage",
    "output_flipped",
    "output_flip_score",
    "stubborn_error_score",
    "repair_discount",
}
_EGL_OVERRIDE_PARAM_KEYS = {
    "prior_feedback_set_version_id",
    "current_feedback_set_version_id",
    "value_role_weight",
    "condition_role_weight",
    "default_role_weight",
    "similarity_threshold",
}


def _finite_float(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValidationError(f"{label} must be a finite number")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValidationError(f"{label} must be a finite number")
    return parsed


def _non_negative_float(value: Any, *, label: str) -> float:
    parsed = _finite_float(value, label=label)
    if parsed < 0.0:
        raise ValidationError(f"{label} must be non-negative")
    return parsed


def canonical_task_output_signature(task: models.TaskVersion, output: Any) -> str:
    """Compute canonical semantic output signature for Repair-Delta and Blast-Radius checks."""
    from al_medlit.workflow.services.common import _canonical_hash, _task_output_hash

    if task.task_kind == "structured_record":
        records = _extract_structured_records(output)
        return _canonical_hash(sorted(_canonical_json_str(r) for r in records))
    if (
        task.task_kind == "multilabel_classification"
        and isinstance(output, list)
        and all(isinstance(x, str) for x in output)
    ):
        return _canonical_hash(sorted(output))
    return _task_output_hash(task, output)


def _flatten_text_fragments(value: Any) -> list[str]:
    fragments: list[str] = []
    if isinstance(value, str):
        if value.strip():
            fragments.append(value)
    elif isinstance(value, int | float) and not isinstance(value, bool):
        if math.isfinite(float(value)):
            fragments.append(str(value))
    elif isinstance(value, Mapping):
        for k, v in value.items():
            if k in {"document_id", "id", "content_hash", "embedding"}:
                continue
            fragments.extend(_flatten_text_fragments(v))
    elif isinstance(value, list | tuple):
        for entry in value:
            fragments.extend(_flatten_text_fragments(entry))
    return fragments


def _text_feature_counter(text: str) -> tuple[Counter[str], float]:
    lowered = text.lower()
    counts: Counter[str] = Counter()
    words = _WORD_TOKEN_RE.findall(lowered)
    for word in words:
        counts[f"w:{word}"] += 2
    compact = re.sub(r"\s+", " ", lowered).strip()
    if len(compact) >= 3:
        # Cap char n-grams length for deterministic bounded cost on huge documents
        window = compact[:2000]
        for idx in range(len(window) - 2):
            counts[f"c:{window[idx : idx + 3]}"] += 1
    norm = math.sqrt(sum(float(v * v) for v in counts.values()))
    return counts, norm


def _counter_cosine(
    left: tuple[Counter[str], float],
    right: tuple[Counter[str], float],
) -> float:
    l_counts, l_norm = left
    r_counts, r_norm = right
    if l_norm <= 0.0 or r_norm <= 0.0:
        return 0.0
    if len(l_counts) > len(r_counts):
        l_counts, r_counts = r_counts, l_counts
    dot = sum(float(val * r_counts[key]) for key, val in l_counts.items() if key in r_counts)
    return max(0.0, min(1.0, dot / (l_norm * r_norm)))


def _vector_cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    l_norm = math.sqrt(sum(x * x for x in left))
    r_norm = math.sqrt(sum(y * y for y in right))
    if l_norm <= 0.0 or r_norm <= 0.0:
        return 0.0
    dot = sum(x * y for x, y in zip(left, right, strict=True))
    return max(0.0, min(1.0, dot / (l_norm * r_norm)))


def _extract_embedding(candidate: models.FeedbackCandidate | None) -> tuple[float, ...] | None:
    if candidate is None:
        return None
    for container in (candidate.explanation, candidate.output):
        if isinstance(container, Mapping) and isinstance(container.get("embedding"), list):
            raw = container["embedding"]
            if raw and all(
                not isinstance(v, bool) and isinstance(v, int | float) and math.isfinite(float(v))
                for v in raw
            ):
                return tuple(float(v) for v in raw)
    return None


@dataclass(frozen=True)
class _PreparedPatternMemory:
    pattern: ErrorPattern
    discount: float
    text_profiles: tuple[tuple[Counter[str], float], ...]
    embeddings: tuple[tuple[float, ...], ...]


def _is_unclear_source_pattern(pattern: ErrorPattern) -> bool:
    if pattern.causal_stage == "unclear_source":
        return True
    meta = pattern.metadata_ if isinstance(pattern.metadata_, Mapping) else {}
    return (
        meta.get("attribution") == "unclear_source"
        or meta.get("causal_stage") == "unclear_source"
    )


def _load_pattern_memories(
    db: Session,
    *,
    project_id: int,
    task_version_id: int,
    candidate_by_item_id: Mapping[int, models.FeedbackCandidate],
    task_kind: str | None = None,
) -> list[_PreparedPatternMemory]:
    from al_medlit.workflow.services.common import _chunked
    from al_medlit.workflow.services.holdouts import protected_dataset_item_ids

    effective_task_kind = task_kind
    if effective_task_kind is None:
        task_row = db.get(models.TaskVersion, task_version_id)
        if task_row is not None:
            effective_task_kind = task_row.task_kind

    pattern_query = db.query(ErrorPattern).filter(
        ErrorPattern.project_id == project_id,
        ErrorPattern.status == "active",
    )
    if effective_task_kind:
        pattern_query = pattern_query.filter(ErrorPattern.task_type == effective_task_kind)
    active_patterns = pattern_query.order_by(ErrorPattern.id).all()
    if not active_patterns:
        return []

    accepted_pattern_ids = {
        pid
        for (pid,) in db.query(GuidelineAtom.error_pattern_id)
        .filter(
            GuidelineAtom.project_id == project_id,
            GuidelineAtom.status == "accepted",
            GuidelineAtom.error_pattern_id.isnot(None),
        )
        .all()
        if pid is not None
    }

    referenced_item_ids: set[int] = set()
    referenced_doc_ids: set[int] = set()
    for pat in active_patterns:
        for ex in pat.example_ids or []:
            if isinstance(ex, Mapping):
                raw_item_id = ex.get("dataset_item_id")
                if (
                    not isinstance(raw_item_id, bool)
                    and isinstance(raw_item_id, int)
                    and raw_item_id > 0
                ):
                    referenced_item_ids.add(raw_item_id)
                raw_doc_id = ex.get("document_id")
                if (
                    not isinstance(raw_doc_id, bool)
                    and isinstance(raw_doc_id, int)
                    and raw_doc_id > 0
                ):
                    referenced_doc_ids.add(raw_doc_id)
            elif not isinstance(ex, bool) and isinstance(ex, int) and ex > 0:
                referenced_item_ids.add(ex)

    items_by_id: dict[int, models.DatasetItem] = {}
    if referenced_item_ids:
        loaded_items: list[models.DatasetItem] = []
        for batch in _chunked(sorted(referenced_item_ids)):
            loaded_items.extend(
                db.query(models.DatasetItem)
                .filter(
                    models.DatasetItem.project_id == project_id,
                    models.DatasetItem.id.in_(batch),
                )
                .all()
            )
        protected_ids = protected_dataset_item_ids(db, loaded_items, task_version_id)
        items_by_id = {
            item.id: item for item in loaded_items if item.id not in protected_ids
        }

    docs_by_id: dict[int, Document] = {}
    if referenced_doc_ids:
        from al_medlit.workflow.services.holdout_queries import workflow_protected_document_exists

        for batch in _chunked(sorted(referenced_doc_ids)):
            for doc in (
                db.query(Document)
                .filter(
                    Document.project_id == project_id,
                    Document.id.in_(batch),
                    ~workflow_protected_document_exists(db, Document),
                )
                .all()
            ):
                docs_by_id[doc.id] = doc

    memories: list[_PreparedPatternMemory] = []
    for pat in active_patterns:
        discount = (
            0.25
            if (pat.id in accepted_pattern_ids or _is_unclear_source_pattern(pat))
            else 1.0
        )
        profiles: list[tuple[Counter[str], float]] = []
        embeddings: list[tuple[float, ...]] = []

        for ex in pat.example_ids or []:
            ex_item_id: int | None = None
            ex_doc_id: int | None = None
            if isinstance(ex, Mapping):
                if not isinstance(ex.get("dataset_item_id"), bool) and isinstance(
                    ex.get("dataset_item_id"), int
                ):
                    ex_item_id = ex["dataset_item_id"]
                if not isinstance(ex.get("document_id"), bool) and isinstance(
                    ex.get("document_id"), int
                ):
                    ex_doc_id = ex["document_id"]
            elif not isinstance(ex, bool) and isinstance(ex, int):
                ex_item_id = ex

            if ex_item_id is not None and ex_item_id in items_by_id:
                ex_item = items_by_id[ex_item_id]
                cand = candidate_by_item_id.get(ex_item_id)
                fragments = _flatten_text_fragments(ex_item.payload)
                if cand is not None:
                    fragments.extend(_flatten_text_fragments(cand.output))
                if fragments:
                    profiles.append(_text_feature_counter(" ".join(fragments)))
                emb = _extract_embedding(cand)
                if emb is not None:
                    embeddings.append(emb)
            elif ex_doc_id is not None and ex_doc_id in docs_by_id:
                doc = docs_by_id[ex_doc_id]
                if doc.text:
                    profiles.append(_text_feature_counter(doc.text))

        # Include pattern description / label / metadata keywords when no item profile exists
        meta_fragments = [
            pat.description or "",
            pat.label_type or "",
            *(_flatten_text_fragments(pat.metadata_) if isinstance(pat.metadata_, Mapping) else []),
        ]
        joined_meta = " ".join(part for part in meta_fragments if part).strip()
        if joined_meta and not profiles:
            profiles.append(_text_feature_counter(joined_meta))

        memories.append(
            _PreparedPatternMemory(
                pattern=pat,
                discount=discount,
                text_profiles=tuple(profiles),
                embeddings=tuple(embeddings),
            )
        )
    return memories


def _load_candidates_map_for_set(
    db: Session,
    *,
    project_id: int,
    dataset_version_id: int,
    task_version_id: int,
    feedback_set_version_id: int,
    candidate_key: str,
) -> dict[int, models.FeedbackCandidate]:
    from al_medlit.workflow.services.common import _scoped

    fsv = _scoped(
        db,
        models.FeedbackSetVersion,
        feedback_set_version_id,
        project_id,
        "Feedback set version",
    )
    if fsv.dataset_version_id != dataset_version_id or fsv.task_version_id != task_version_id:
        raise ValidationError(
            "Compared feedback_set_version_id must match the run dataset_version_id and "
            "task_version_id"
        )
    rows = (
        db.query(models.FeedbackCandidate)
        .filter(
            models.FeedbackCandidate.project_id == project_id,
            models.FeedbackCandidate.feedback_set_version_id == fsv.id,
        )
        .order_by(models.FeedbackCandidate.id)
        .all()
    )
    by_item: dict[int, models.FeedbackCandidate] = {}
    for row in rows:
        if row.output_is_placeholder:
            # Placeholders are not predictions; the item has no prediction in this set.
            continue
        if row.candidate_key == candidate_key:
            by_item.setdefault(row.dataset_item_id, row)
        elif row.dataset_item_id not in by_item:
            by_item[row.dataset_item_id] = row
    return by_item


MAX_EGL_SIMILARITY_CALCULATIONS = 20_000_000


def _compute_egl_signals_for_items(
    db: Session,
    *,
    project_id: int,
    dataset_version_id: int,
    task: models.TaskVersion,
    items: Sequence[models.DatasetItem],
    candidates: Sequence[models.FeedbackCandidate],
    parameters: Mapping[str, Any],
    default_current_fsv_id: int | None = None,
    cluster_eligible_item_ids: set[int] | None = None,
) -> dict[int, dict[str, Any]]:
    cand_key = str(parameters.get("candidate_key") or "primary")
    value_weight = _non_negative_float(
        parameters.get("value_role_weight", 1.0),
        label="value_role_weight",
    )
    condition_weight = _non_negative_float(
        parameters.get("condition_role_weight", 1.0),
        label="condition_role_weight",
    )
    default_role_weight = _non_negative_float(
        parameters.get("default_role_weight", 1.0),
        label="default_role_weight",
    )
    sim_threshold = _non_negative_float(
        parameters.get("similarity_threshold", 0.05),
        label="similarity_threshold",
    )

    cand_by_item: dict[int, models.FeedbackCandidate] = {}
    for cand in candidates:
        if cand.candidate_key == cand_key:
            cand_by_item.setdefault(cand.dataset_item_id, cand)
        elif cand.dataset_item_id not in cand_by_item:
            cand_by_item[cand.dataset_item_id] = cand

    raw_prior_id = parameters.get("prior_feedback_set_version_id")
    raw_current_id = parameters.get("current_feedback_set_version_id", default_current_fsv_id)

    prior_cands: dict[int, models.FeedbackCandidate] | None = None
    current_cands: dict[int, models.FeedbackCandidate] | None = None
    has_repair_delta = raw_prior_id is not None and raw_current_id is not None
    if raw_prior_id is not None or parameters.get("current_feedback_set_version_id") is not None:
        if (
            raw_prior_id is None
            or isinstance(raw_prior_id, bool)
            or not isinstance(raw_prior_id, int)
            or raw_prior_id <= 0
            or raw_current_id is None
            or isinstance(raw_current_id, bool)
            or not isinstance(raw_current_id, int)
            or raw_current_id <= 0
        ):
            raise ValidationError(
                "Repair-delta requires positive integer prior_feedback_set_version_id and "
                "current_feedback_set_version_id"
            )
        prior_cands = _load_candidates_map_for_set(
            db,
            project_id=project_id,
            dataset_version_id=dataset_version_id,
            task_version_id=task.id,
            feedback_set_version_id=raw_prior_id,
            candidate_key=cand_key,
        )
        current_cands = _load_candidates_map_for_set(
            db,
            project_id=project_id,
            dataset_version_id=dataset_version_id,
            task_version_id=task.id,
            feedback_set_version_id=raw_current_id,
            candidate_key=cand_key,
        )
        for item_id, curr_cand in current_cands.items():
            cand_by_item.setdefault(item_id, curr_cand)
        has_repair_delta = True

    memories = _load_pattern_memories(
        db,
        project_id=project_id,
        task_version_id=task.id,
        candidate_by_item_id=cand_by_item,
        task_kind=getattr(task, "task_kind", None),
    )

    def role_weight_for(pat: ErrorPattern) -> float:
        if pat.field_role == "value":
            return value_weight
        if pat.field_role == "condition":
            return condition_weight
        return default_role_weight

    eligible_for_clusters = (
        {item.id for item in items}
        if cluster_eligible_item_ids is None
        else set(cluster_eligible_item_ids)
    )

    # Enforce the similarity calculation cap before doing text profiling or cosine work.
    text_only_profiles = sum(
        len(mem.text_profiles) for mem in memories if not mem.embeddings
    )
    planned_similarity_calculations = len(items) * text_only_profiles
    if planned_similarity_calculations > MAX_EGL_SIMILARITY_CALCULATIONS:
        raise ValidationError(
            "EGL similarity calculation budget exceeded "
            f"({planned_similarity_calculations:,} > {MAX_EGL_SIMILARITY_CALCULATIONS:,}); "
            "reduce the eligible pool or active error pattern examples"
        )
    embedding_memories = [mem for mem in memories if mem.embeddings]
    if embedding_memories:
        for item in items:
            cand = cand_by_item.get(item.id)
            item_emb = _extract_embedding(cand)
            item_emb_dim = len(item_emb) if item_emb is not None else None
            for mem in embedding_memories:
                if item_emb_dim is not None:
                    matching_count = sum(
                        1 for e in mem.embeddings if len(e) == item_emb_dim
                    )
                    planned_similarity_calculations += (
                        matching_count if matching_count else len(mem.text_profiles)
                    )
                else:
                    planned_similarity_calculations += len(mem.text_profiles)
                if planned_similarity_calculations > MAX_EGL_SIMILARITY_CALCULATIONS:
                    raise ValidationError(
                        "EGL similarity calculation budget exceeded "
                        f"({planned_similarity_calculations:,} > "
                        f"{MAX_EGL_SIMILARITY_CALCULATIONS:,}); "
                        "reduce the eligible pool or active error pattern examples"
                    )

    # First pass: compute per-item similarities and dominant (error_type, causal_stage) cluster
    per_item_matches: dict[int, dict[str, Any]] = {}
    cluster_counts: Counter[tuple[str, str | None]] = Counter()
    similarity_calculations = 0

    for item in items:
        cand = cand_by_item.get(item.id)
        item_emb = _extract_embedding(cand)
        fragments = _flatten_text_fragments(item.payload)
        if cand is not None:
            fragments.extend(_flatten_text_fragments(cand.output))
        item_profile = _text_feature_counter(" ".join(fragments)) if fragments else (Counter(), 0.0)

        best_weighted_sim = 0.0
        best_raw_sim = 0.0
        best_value_sim = 0.0
        best_condition_sim = 0.0
        best_mem: _PreparedPatternMemory | None = None
        best_mem_raw_sim = 0.0

        for mem in memories:
            if item_emb is not None and mem.embeddings:
                matching_embs = [e for e in mem.embeddings if len(e) == len(item_emb)]
                if matching_embs:
                    similarity_calculations += len(matching_embs)
                    if similarity_calculations > MAX_EGL_SIMILARITY_CALCULATIONS:
                        raise ValidationError(
                            "EGL similarity calculation budget exceeded "
                            f"({MAX_EGL_SIMILARITY_CALCULATIONS:,} max calculations)"
                        )
                    raw_sim = max(_vector_cosine(item_emb, e) for e in matching_embs)
                else:
                    similarity_calculations += len(mem.text_profiles)
                    if similarity_calculations > MAX_EGL_SIMILARITY_CALCULATIONS:
                        raise ValidationError(
                            "EGL similarity calculation budget exceeded "
                            f"({MAX_EGL_SIMILARITY_CALCULATIONS:,} max calculations)"
                        )
                    raw_sim = (
                        max(_counter_cosine(item_profile, prof) for prof in mem.text_profiles)
                        if mem.text_profiles
                        else 0.0
                    )
            else:
                similarity_calculations += len(mem.text_profiles)
                if similarity_calculations > MAX_EGL_SIMILARITY_CALCULATIONS:
                    raise ValidationError(
                        "EGL similarity calculation budget exceeded "
                        f"({MAX_EGL_SIMILARITY_CALCULATIONS:,} max calculations)"
                    )
                raw_sim = (
                    max(_counter_cosine(item_profile, prof) for prof in mem.text_profiles)
                    if mem.text_profiles
                    else 0.0
                )

            if mem.pattern.field_role == "value":
                best_value_sim = max(best_value_sim, raw_sim)
            elif mem.pattern.field_role == "condition":
                best_condition_sim = max(best_condition_sim, raw_sim)

            weighted_sim = raw_sim * role_weight_for(mem.pattern)
            best_raw_sim = max(best_raw_sim, raw_sim)
            # Break ties in favor of actionable (undiscounted) patterns
            effective_rank_key = weighted_sim * mem.discount
            prev_rank_key = best_weighted_sim * (best_mem.discount if best_mem else 1.0)
            if effective_rank_key > prev_rank_key or (
                best_mem is None and weighted_sim > 0.0
            ):
                best_weighted_sim = weighted_sim
                best_mem = mem
                best_mem_raw_sim = raw_sim

        dominant_cluster: tuple[str, str | None] | None = None
        if best_mem is not None and best_mem_raw_sim >= sim_threshold:
            dominant_cluster = (best_mem.pattern.error_type, best_mem.pattern.causal_stage)
            if item.id in eligible_for_clusters:
                cluster_counts[dominant_cluster] += 1

        per_item_matches[item.id] = {
            "weighted_sim": best_weighted_sim,
            "raw_sim": best_raw_sim,
            "value_sim": best_value_sim,
            "condition_sim": best_condition_sim,
            "best_mem": best_mem,
            "dominant_cluster": dominant_cluster,
        }

    total_items = max(len(eligible_for_clusters), 1)
    produced: dict[int, dict[str, Any]] = {}
    for item in items:
        match = per_item_matches[item.id]
        best_mem = match["best_mem"]
        dominant_cluster = match["dominant_cluster"]
        weighted_sim = float(match["weighted_sim"])
        raw_sim = float(match["raw_sim"])
        discount = (
            float(best_mem.discount)
            if (best_mem is not None and dominant_cluster is not None)
            else 1.0
        )

        if dominant_cluster is not None and best_mem is not None:
            if item.id in eligible_for_clusters:
                cluster_size = int(cluster_counts[dominant_cluster])
                cluster_share = cluster_size / total_items
                # Expected Cluster Repair Leverage: error risk * unreviewed cluster share * discount
                cluster_leverage = weighted_sim * cluster_share * discount
            else:
                cluster_size = 0
                cluster_leverage = 0.0
            matched_pattern_id: int | None = best_mem.pattern.id
            matched_error_type: str | None = best_mem.pattern.error_type
            matched_causal_stage: str | None = best_mem.pattern.causal_stage
            matched_field_role: str | None = best_mem.pattern.field_role
        else:
            cluster_size = 0
            cluster_leverage = 0.0
            matched_pattern_id = None
            matched_error_type = None
            matched_causal_stage = None
            matched_field_role = None

        output_flipped = 0.0
        output_flip_score = 0.0
        stubborn_error_score = 0.0
        if has_repair_delta and prior_cands is not None and current_cands is not None:
            p_cand = prior_cands.get(item.id)
            c_cand = current_cands.get(item.id)
            if p_cand is None or c_cand is None:
                raise ValidationError(
                    f"Repair-delta feedback sets are missing candidate {cand_key!r} "
                    f"for dataset item {item.stable_key!r}"
                )
            p_sig = canonical_task_output_signature(task, p_cand.output)
            c_sig = canonical_task_output_signature(task, c_cand.output)
            if p_sig != c_sig:
                output_flipped = 1.0
                output_flip_score = 1.0
            stubborn_error_score = weighted_sim * (1.0 - output_flipped)
        else:
            cand = cand_by_item.get(item.id)
            expl = (
                cand.explanation
                if (cand is not None and isinstance(cand.explanation, Mapping))
                else None
            )
            if expl is not None and (
                "output_flipped" in expl or "output_flip_score" in expl
            ):
                if "output_flipped" in expl:
                    output_flipped = _finite_float(
                        expl["output_flipped"],
                        label=f"FeedbackCandidate {cand.id} output_flipped",
                    )
                if "output_flip_score" in expl:
                    output_flip_score = _finite_float(
                        expl["output_flip_score"],
                        label=f"FeedbackCandidate {cand.id} output_flip_score",
                    )
                if "output_flipped" not in expl:
                    output_flipped = 1.0 if output_flip_score > 0.0 else 0.0
                elif "output_flip_score" not in expl:
                    output_flip_score = output_flipped
                if weighted_sim == 0.0 and not memories and "stubborn_error_score" in expl:
                    stubborn_error_score = _finite_float(
                        expl["stubborn_error_score"],
                        label=f"FeedbackCandidate {cand.id} stubborn_error_score",
                    )
                else:
                    stubborn_error_score = weighted_sim * max(0.0, 1.0 - output_flipped)

        produced[item.id] = {
            "error_similarity": weighted_sim,
            "raw_error_similarity": raw_sim,
            "value_error_similarity": float(match["value_sim"]),
            "condition_error_similarity": float(match["condition_sim"]),
            "cluster_repair_leverage": cluster_leverage,
            "unreviewed_cluster_size": cluster_size,
            "repair_discount": discount,
            "matched_error_pattern_id": matched_pattern_id,
            "matched_error_type": matched_error_type,
            "matched_causal_stage": matched_causal_stage,
            "matched_field_role": matched_field_role,
            "output_flipped": output_flipped,
            "output_flip_score": output_flip_score,
            "stubborn_error_score": stubborn_error_score,
            "producer_plugin": "error_memory_and_delta",
        }

    return produced


@dataclass(frozen=True)
class ErrorMemoryAndDeltaProducer:
    key: str = "error_memory_and_delta"
    needs_object_storage: bool = False
    descriptor: PluginDescriptor = PluginDescriptor(
        key="error_memory_and_delta",
        kind="signal_producer",
        label="Typed Error-Memory, Repair-Delta & Cluster Leverage",
        description=(
            "Computes role-weighted similarity to active ErrorPatterns, output flip "
            "and stubborn-error scores across feedback versions, and cluster repair leverage."
        ),
        parameter_schema={
            "properties": {
                "prior_feedback_set_version_id": {"type": "integer"},
                "current_feedback_set_version_id": {"type": "integer"},
                "value_role_weight": {"type": "number"},
                "condition_role_weight": {"type": "number"},
                "default_role_weight": {"type": "number"},
                "similarity_threshold": {"type": "number"},
                "candidate_key": {"type": "string"},
            }
        },
    )

    def produce(self, context: UtilityContext) -> dict[int, dict[str, Any]]:
        from al_medlit.workflow.services.common import _scoped

        register_models()
        task = _scoped(
            context.db,
            models.TaskVersion,
            context.run.task_version_id,
            context.run.project_id,
            "Task version",
        )
        return _compute_egl_signals_for_items(
            context.db,
            project_id=context.run.project_id,
            dataset_version_id=context.run.dataset_version_id,
            task=task,
            items=context.eligible_items,
            candidates=context.candidates,
            parameters=context.parameters,
            default_current_fsv_id=context.run.feedback_set_version_id,
        )

    def validate_feedback_run(self, db: Session, run: models.FeedbackRun) -> Any:
        register_models()
        dataset, task = _validate_common_run_scope(
            db,
            run,
            allowed_producer_types={"rule", "ensemble", "dictionary", "registered_model"},
            producer_label="error_memory_and_delta",
        )
        config = run.configuration or {}
        _non_negative_float(config.get("value_role_weight", 1.0), label="value_role_weight")
        _non_negative_float(
            config.get("condition_role_weight", 1.0), label="condition_role_weight"
        )
        raw_prior = config.get("prior_feedback_set_version_id")
        raw_curr = config.get("current_feedback_set_version_id")
        if raw_prior is not None or raw_curr is not None:
            cand_key = str(config.get("candidate_key") or "primary")
            if (
                raw_prior is None
                or isinstance(raw_prior, bool)
                or not isinstance(raw_prior, int)
                or raw_prior <= 0
                or raw_curr is None
                or isinstance(raw_curr, bool)
                or not isinstance(raw_curr, int)
                or raw_curr <= 0
            ):
                raise ValidationError(
                    "error_memory_and_delta requires both positive integer "
                    "prior_feedback_set_version_id and current_feedback_set_version_id"
                )
            _load_candidates_map_for_set(
                db,
                project_id=run.project_id,
                dataset_version_id=dataset.id,
                task_version_id=task.id,
                feedback_set_version_id=raw_prior,
                candidate_key=cand_key,
            )
            _load_candidates_map_for_set(
                db,
                project_id=run.project_id,
                dataset_version_id=dataset.id,
                task_version_id=task.id,
                feedback_set_version_id=raw_curr,
                candidate_key=cand_key,
            )
        return dataset, task

    def normalize_run_configuration(self, configuration: Mapping[str, Any] | None) -> dict:
        from al_medlit.workflow.services.feedback_scoring import SCORING_CONFIGURATION_KEY

        normalized = dict(configuration or {})
        expected = {
            "scorer_key": self.key,
            "scorer_version": "1",
            "producer_plugin": self.key,
            "candidate_key": "primary",
        }
        existing = normalized.get(SCORING_CONFIGURATION_KEY)
        if existing is not None:
            if not isinstance(existing, Mapping) or any(
                existing.get(k) != v for k, v in expected.items()
            ):
                raise ValidationError(
                    f"configuration.{SCORING_CONFIGURATION_KEY} is reserved for server scoring"
                )
            expected = {**dict(existing), **expected}
        normalized[SCORING_CONFIGURATION_KEY] = expected
        return normalized

    def execute_feedback_run(
        self,
        db: Session,
        storage: ObjectStorage | None,
        run: models.FeedbackRun,
        *,
        root: Path,
        model_loader: Callable[[Path], Any] | None = None,
    ) -> tuple[models.TaskVersion, Path, int]:
        del storage, model_loader

        register_models()
        dataset, task = self.validate_feedback_run(db, run)
        config = run.configuration or {}
        cand_key = str(config.get("candidate_key") or "primary")
        current_cands: dict[int, models.FeedbackCandidate] = {}
        if isinstance(config.get("current_feedback_set_version_id"), int):
            current_cands = _load_candidates_map_for_set(
                db,
                project_id=run.project_id,
                dataset_version_id=dataset.id,
                task_version_id=task.id,
                feedback_set_version_id=config["current_feedback_set_version_id"],
                candidate_key=cand_key,
            )

        all_items: list[models.DatasetItem] = []
        for batch in _iter_dataset_items(
            db,
            project_id=run.project_id,
            dataset_version_id=dataset.id,
        ):
            all_items.extend(batch)

        from al_medlit.workflow.acquisition.pool_governance import protected_pool_splits
        from al_medlit.workflow.services.common import _scoped
        from al_medlit.workflow.services.holdouts import protected_dataset_item_ids
        from al_medlit.workflow.services.selection import _unavailable_selection_item_ids

        protected_ids = protected_dataset_item_ids(db, all_items, task.id)
        unavailable_ids = _unavailable_selection_item_ids(db, run, include_submitted=True)
        split_maps = (
            db.query(models.SplitMap)
            .filter(
                models.SplitMap.project_id == run.project_id,
                models.SplitMap.dataset_version_id == dataset.id,
            )
            .order_by(models.SplitMap.id)
            .all()
        )
        pinned_sm: models.SplitMap | None = None
        raw_sm_id = config.get("split_map_id")
        if not isinstance(raw_sm_id, bool) and isinstance(raw_sm_id, int):
            pinned_sm = _scoped(db, models.SplitMap, raw_sm_id, run.project_id, "Split map")
            if pinned_sm.dataset_version_id != dataset.id:
                raise ValidationError(
                    "error_memory_and_delta split_map_id must match run dataset_version_id"
                )
        elif len(split_maps) == 1:
            pinned_sm = split_maps[0]

        excluded_by_splits: set[int] = set()
        by_stable = {item.stable_key: item.id for item in all_items}
        for sm in split_maps:
            sm_assign = dict(sm.assignments or {})
            sm_prot = protected_pool_splits(sm) | {"test", "check", "reserve"}
            for s_key, split_name in sm_assign.items():
                if split_name in sm_prot and s_key in by_stable:
                    excluded_by_splits.add(by_stable[s_key])
        if pinned_sm is not None and isinstance(pinned_sm.pool_policy, Mapping):
            working_splits = set(pinned_sm.pool_policy.get("working_splits") or [])
            if working_splits:
                pinned_assign = dict(pinned_sm.assignments or {})
                for item in all_items:
                    if pinned_assign.get(item.stable_key) not in working_splits:
                        excluded_by_splits.add(item.id)

        working_eligible_ids = {
            item.id
            for item in all_items
            if item.id not in protected_ids
            and item.id not in unavailable_ids
            and item.id not in excluded_by_splits
        }

        signals_by_item = _compute_egl_signals_for_items(
            db,
            project_id=run.project_id,
            dataset_version_id=dataset.id,
            task=task,
            items=all_items,
            candidates=list(current_cands.values()),
            parameters=config,
            cluster_eligible_item_ids=working_eligible_ids,
        )

        spool_path = root / "candidates.jsonl"
        candidate_count = 0
        with spool_path.open("xb") as sink:
            for item in all_items:
                sig = signals_by_item[item.id]
                curr_cand = current_cands.get(item.id)
                preferred = (
                    [curr_cand.output]
                    if curr_cand is not None and not curr_cand.output_is_placeholder
                    else []
                )
                output, is_placeholder = _synthesize_valid_task_output(task, preferred)
                risk = min(1.0, max(0.0, float(sig["error_similarity"])))
                confidence = max(0.0, min(1.0, 1.0 - risk))
                payload = _candidate_payload(
                    dataset_item_id=item.id,
                    output=output,
                    output_is_placeholder=is_placeholder,
                    score=confidence,
                    explanation={
                        **sig,
                        "uncertainty": risk,
                    },
                )
                sink.write(_canonical_json_bytes(payload))
                sink.write(b"\n")
                candidate_count += 1

        if candidate_count != dataset.item_count:
            raise ConflictError(
                "Dataset item count changed or does not match the immutable dataset version"
            )
        return task, spool_path, candidate_count


def _item_uncertainty_from_candidate(cand: models.FeedbackCandidate | None) -> float:
    if cand is None:
        return 0.0
    for container in (cand.explanation, cand.output):
        if isinstance(container, Mapping) and "uncertainty" in container:
            return _finite_float(
                container["uncertainty"],
                label=f"FeedbackCandidate {cand.id} uncertainty",
            )
    if cand.score is not None:
        conf = _finite_float(cand.score, label=f"FeedbackCandidate {cand.id} score")
        if 0.0 <= conf <= 1.0:
            return 1.0 - conf
    return 0.0


@dataclass(frozen=True)
class ErrorGuidedUtilityPlugin:
    key: str = "error_guided"
    descriptor: PluginDescriptor = PluginDescriptor(
        key="error_guided",
        kind="utility",
        label="Error-Guided Repair-Delta & Cluster Leverage",
        description=(
            "Prioritizes items with high role-weighted error-pattern similarity, "
            "unaddressed (error_type, causal_stage) cluster repair leverage, and "
            "post-repair flip / stubborn-error diagnostics."
        ),
        parameter_schema={
            "properties": {
                "prior_feedback_set_version_id": {"type": "integer"},
                "current_feedback_set_version_id": {"type": "integer"},
                "value_role_weight": {"type": "number"},
                "condition_role_weight": {"type": "number"},
                "default_role_weight": {"type": "number"},
                "similarity_threshold": {"type": "number"},
                "leverage_weight": {"type": "number"},
                "error_similarity_weight": {"type": "number"},
                "uncertainty_weight": {"type": "number"},
                "flip_weight": {"type": "number"},
                "stubborn_weight": {"type": "number"},
                "candidate_key": {"type": "string"},
            }
        },
        required_signals=("error_similarity", "cluster_repair_leverage"),
    )

    def score(
        self,
        context: UtilityContext,
    ) -> list[tuple[models.DatasetItem, float, dict[str, Any]]]:
        register_models()
        params = context.parameters
        w_leverage = _non_negative_float(
            params.get("leverage_weight", 0.45), label="leverage_weight"
        )
        w_sim = _non_negative_float(
            params.get("error_similarity_weight", 0.25), label="error_similarity_weight"
        )
        w_unc = _non_negative_float(
            params.get("uncertainty_weight", 0.15), label="uncertainty_weight"
        )
        w_flip = _non_negative_float(params.get("flip_weight", 0.10), label="flip_weight")
        w_stubborn = _non_negative_float(
            params.get("stubborn_weight", 0.15), label="stubborn_weight"
        )
        if w_leverage + w_sim + w_unc + w_flip + w_stubborn <= 0.0:
            raise ValidationError("error_guided component weights must have a positive total")

        cand_key = str(params.get("candidate_key") or "primary")
        cand_by_item: dict[int, models.FeedbackCandidate] = {}
        for cand in context.candidates:
            if cand.candidate_key == cand_key:
                cand_by_item.setdefault(cand.dataset_item_id, cand)
            elif cand.dataset_item_id not in cand_by_item:
                cand_by_item[cand.dataset_item_id] = cand

        if context.run.feedback_set_version_id is not None:
            missing_ids = [
                item.id for item in context.eligible_items if item.id not in cand_by_item
            ]
            if missing_ids:
                raise ValidationError(
                    "Feedback selection requires predictions for every eligible item"
                )

        egl_signals = ErrorMemoryAndDeltaProducer().produce(context)

        ranked: list[tuple[models.DatasetItem, float, dict[str, Any]]] = []
        for item in context.eligible_items:
            cand = cand_by_item.get(item.id)
            sig = egl_signals[item.id]
            uncertainty = _item_uncertainty_from_candidate(cand)
            discount = float(sig["repair_discount"])
            error_sim = float(sig["error_similarity"])
            leverage = float(sig["cluster_repair_leverage"])
            flip_score = float(sig["output_flip_score"])
            stubborn = float(sig["stubborn_error_score"])

            utility = (
                w_leverage * leverage
                + w_sim * (error_sim * discount)
                + w_unc * uncertainty
                + w_flip * flip_score
                + w_stubborn * (stubborn * discount)
            )
            feature_values = {
                "uncertainty": uncertainty,
                "error_similarity": error_sim,
                "cluster_repair_leverage": leverage,
                "output_flip_score": flip_score,
                "stubborn_error_score": stubborn,
                "value_error_similarity": float(sig["value_error_similarity"]),
                "condition_error_similarity": float(sig["condition_error_similarity"]),
            }
            reason: dict[str, Any] = {
                "strategy": self.key,
                "selection_basis": "error_guided_leverage",
                "uncertainty": uncertainty,
                **sig,
                "feature_values": feature_values,
            }
            if cand is not None and cand.id:
                reason["feedback_candidate_id"] = cand.id
                reason["candidate_key"] = cand.candidate_key
            ranked.append((item, utility, reason))

        ranked.sort(key=lambda row: (-row[1], row[0].stable_key, row[0].id))
        return ranked


def _cholesky_spd(matrix: list[list[float]]) -> list[list[float]]:
    n = len(matrix)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            acc = sum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                diag = matrix[i][i] - acc
                if diag <= 1e-15:
                    diag = 1e-15
                lower[i][j] = math.sqrt(diag)
            else:
                lower[i][j] = (matrix[i][j] - acc) / lower[j][j]
    return lower


def _solve_cholesky(lower: list[list[float]], rhs: Sequence[float]) -> list[float]:
    n = len(lower)
    y = [0.0] * n
    for i in range(n):
        y[i] = (rhs[i] - sum(lower[i][k] * y[k] for k in range(i))) / lower[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(lower[k][i] * x[k] for k in range(i + 1, n))) / lower[i][i]
    return x


def _invert_spd_via_cholesky(lower: list[list[float]]) -> list[list[float]]:
    n = len(lower)
    inv_cols: list[list[float]] = []
    for col_idx in range(n):
        e = [1.0 if i == col_idx else 0.0 for i in range(n)]
        inv_cols.append(_solve_cholesky(lower, e))
    return [[inv_cols[j][i] for j in range(n)] for i in range(n)]


def _extract_signal_from_sources(
    signal_name: str,
    *,
    cand: models.FeedbackCandidate | None,
    selection_reason: Mapping[str, Any] | None,
    item_payload: Mapping[str, Any] | None,
    extra_signals: Mapping[str, Any] | None = None,
) -> float:
    if extra_signals is not None and signal_name in extra_signals:
        return _finite_float(extra_signals[signal_name], label=f"Signal {signal_name!r}")

    if isinstance(selection_reason, Mapping):
        fv = selection_reason.get("feature_values")
        if isinstance(fv, Mapping) and signal_name in fv:
            return _finite_float(
                fv[signal_name],
                label=f"selection_reason.feature_values.{signal_name}",
            )
        if signal_name in selection_reason and not isinstance(
            selection_reason[signal_name], Mapping | list
        ):
            val = selection_reason[signal_name]
            if not isinstance(val, bool) and isinstance(val, int | float):
                return _finite_float(val, label=f"selection_reason.{signal_name}")

    if cand is not None:
        for container in (cand.explanation, cand.output):
            if isinstance(container, Mapping) and signal_name in container:
                return _finite_float(
                    container[signal_name],
                    label=f"FeedbackCandidate {cand.id} {signal_name}",
                )
        if signal_name == "uncertainty" and cand.score is not None:
            conf = _finite_float(cand.score, label=f"FeedbackCandidate {cand.id} score")
            if 0.0 <= conf <= 1.0:
                return 1.0 - conf

    if isinstance(item_payload, Mapping) and signal_name in item_payload:
        raw_val = item_payload[signal_name]
        if not isinstance(raw_val, bool) and isinstance(raw_val, int | float):
            return _finite_float(raw_val, label=f"payload.{signal_name}")

    return 0.0


def _decision_error_and_reward(
    *,
    task: models.TaskVersion,
    decision: models.RoundAnnotationDecision,
    candidate: models.FeedbackCandidate | None,
    feedback_decision_str: str | None,
    dataset_item: models.DatasetItem,
    default_minutes: float,
) -> tuple[bool, float]:
    tags = decision.error_tags if isinstance(decision.error_tags, Mapping) else {}
    if isinstance(tags.get("error_found"), bool):
        error_found = bool(tags["error_found"])
    elif (
        (isinstance(tags.get("error_type"), str) and tags["error_type"].strip())
        or (isinstance(tags.get("error_types"), list) and bool(tags["error_types"]))
        or (isinstance(tags.get("errors"), list) and bool(tags["errors"]))
    ):
        error_found = True
    elif feedback_decision_str in {"modified", "rejected"}:
        error_found = True
    elif feedback_decision_str == "accepted":
        error_found = False
    elif candidate is not None:
        error_found = canonical_task_output_signature(
            task, candidate.output
        ) != canonical_task_output_signature(task, decision.output)
    else:
        error_found = decision.decision_kind == "correction"

    raw_sev_weight = tags.get("severity_weight")
    if not isinstance(raw_sev_weight, bool) and isinstance(raw_sev_weight, int | float):
        severity_weight = max(0.0, float(raw_sev_weight))
    else:
        sev_label = str(tags.get("severity") or "medium").strip().lower()
        severity_weight = _SEVERITY_WEIGHTS.get(sev_label, 1.0)

    has_timer = (
        decision.active_review_seconds is not None
        or decision.evidence_marking_seconds is not None
    )
    if has_timer:
        total_seconds = float(decision.active_review_seconds or 0.0) + float(
            decision.evidence_marking_seconds or 0.0
        )
        review_minutes = total_seconds / 60.0
    else:
        payload = dataset_item.payload if isinstance(dataset_item.payload, Mapping) else {}
        pred_min = payload.get("predicted_review_minutes")
        if not isinstance(pred_min, bool) and isinstance(pred_min, int | float) and pred_min > 0:
            review_minutes = float(pred_min)
        else:
            review_minutes = default_minutes

    reward = ((1.0 if error_found else 0.0) * severity_weight) / max(review_minutes, 0.25)
    return error_found, reward


def _build_bandit_posterior(
    db: Session,
    *,
    run: models.SelectionRun,
    task: models.TaskVersion,
    feature_signals: Sequence[str],
    ridge_lambda: float,
    history_scope: str,
    default_minutes: float,
) -> tuple[list[list[float]], list[float], int]:
    from al_medlit.workflow.services.common import _chunked
    from al_medlit.workflow.services.holdouts import protected_dataset_item_ids

    dim = len(feature_signals) + 1  # +1 intercept bias feature
    design_a = [
        [ridge_lambda if i == j else 0.0 for j in range(dim)]
        for i in range(dim)
    ]
    reward_b = [0.0 for _ in range(dim)]

    superseded_subquery = (
        db.query(models.RoundAnnotationDecision.supersedes_decision_id)
        .filter(
            models.RoundAnnotationDecision.project_id == run.project_id,
            models.RoundAnnotationDecision.supersedes_decision_id.isnot(None),
        )
    )
    query = (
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
            models.RoundAnnotationDecision.project_id == run.project_id,
            models.AnnotationRound.project_id == run.project_id,
            models.AnnotationRound.task_version_id == task.id,
            models.AnnotationRound.status != "cancelled",
            models.RoundAnnotationDecision.review_origin == "protocol_sampled",
            models.RoundAnnotationDecision.is_initial_checkpoint.is_(False),
            ~models.RoundAnnotationDecision.id.in_(superseded_subquery),
        )
        .order_by(models.RoundAnnotationDecision.id)
    )
    if history_scope == "cycle" and run.cycle_id is not None:
        query = query.filter(models.AnnotationRound.cycle_id == run.cycle_id)

    rows = query.all()
    if not rows:
        return design_a, reward_b, 0

    all_hist_items = [row[3] for row in rows]
    protected_ids = protected_dataset_item_ids(db, all_hist_items, task.id)
    filtered_rows = [row for row in rows if row[3].id not in protected_ids]
    if not filtered_rows:
        return design_a, reward_b, 0

    fsv_ids = sorted(
        {
            row[2].feedback_set_version_id
            for row in filtered_rows
            if row[2].feedback_set_version_id is not None
        }
    )
    cands_by_fsv_and_item: dict[tuple[int, int], models.FeedbackCandidate] = {}
    if fsv_ids:
        for batch in _chunked(fsv_ids):
            for cand in (
                db.query(models.FeedbackCandidate)
                .filter(
                    models.FeedbackCandidate.project_id == run.project_id,
                    models.FeedbackCandidate.feedback_set_version_id.in_(batch),
                )
                .order_by(models.FeedbackCandidate.id)
                .all()
            ):
                if cand.output_is_placeholder:
                    continue
                key = (cand.feedback_set_version_id, cand.dataset_item_id)
                if cand.candidate_key == "primary" or key not in cands_by_fsv_and_item:
                    cands_by_fsv_and_item[key] = cand

    dec_ids = [row[0].id for row in filtered_rows]
    fb_dec_by_decision_id: dict[int, str] = {}
    for batch in _chunked(dec_ids):
        for dec_id, verdict in (
            db.query(
                models.FeedbackDecision.round_annotation_decision_id,
                models.FeedbackDecision.decision,
            )
            .filter(
                models.FeedbackDecision.project_id == run.project_id,
                models.FeedbackDecision.round_annotation_decision_id.in_(batch),
            )
            .all()
        ):
            if dec_id is not None:
                fb_dec_by_decision_id[dec_id] = verdict

    observation_count = 0
    for decision, round_item, ann_round, ds_item in filtered_rows:
        cand = (
            cands_by_fsv_and_item.get((ann_round.feedback_set_version_id, ds_item.id))
            if ann_round.feedback_set_version_id is not None
            else None
        )
        x_vec = [
            _extract_signal_from_sources(
                sig_name,
                cand=cand,
                selection_reason=(
                    round_item.selection_reason
                    if isinstance(round_item.selection_reason, Mapping)
                    else None
                ),
                item_payload=(
                    ds_item.payload if isinstance(ds_item.payload, Mapping) else None
                ),
            )
            for sig_name in feature_signals
        ] + [1.0]

        _err, reward = _decision_error_and_reward(
            task=task,
            decision=decision,
            candidate=cand,
            feedback_decision_str=fb_dec_by_decision_id.get(decision.id),
            dataset_item=ds_item,
            default_minutes=default_minutes,
        )
        for i in range(dim):
            reward_b[i] += reward * x_vec[i]
            xi = x_vec[i]
            for j in range(dim):
                design_a[i][j] += xi * x_vec[j]
        observation_count += 1

    return design_a, reward_b, observation_count


@dataclass(frozen=True)
class ContextualBanditUtilityPlugin:
    key: str = "contextual_bandit"
    descriptor: PluginDescriptor = PluginDescriptor(
        key="contextual_bandit",
        kind="utility",
        label="Contextual Bandit (LinUCB & Linear Thompson Sampling)",
        description=(
            "Fits ridge-regression posterior over feature signals from protocol_sampled "
            "review yield per expert minute and scores items via LinUCB or Thompson Sampling."
        ),
        parameter_schema={
            "properties": {
                "method": {
                    "type": "string",
                    "enum": ["linucb", "thompson_sampling", "linear_thompson_sampling"],
                },
                "alpha": {"type": "number"},
                "ridge_lambda": {"type": "number"},
                "feature_signals": {"type": "array"},
                "history_scope": {"type": "string", "enum": ["project", "cycle"]},
                "seed": {"type": "integer"},
                "prior_feedback_set_version_id": {"type": "integer"},
                "current_feedback_set_version_id": {"type": "integer"},
                "value_role_weight": {"type": "number"},
                "condition_role_weight": {"type": "number"},
                "candidate_key": {"type": "string"},
            }
        },
    )

    def score(
        self,
        context: UtilityContext,
    ) -> list[tuple[models.DatasetItem, float, dict[str, Any]]]:
        from al_medlit.workflow.services.common import _scoped

        register_models()
        params = context.parameters
        raw_method = str(params.get("method", "linucb")).strip().lower()
        if raw_method == "linear_thompson_sampling":
            method = "thompson_sampling"
        elif raw_method in {"linucb", "thompson_sampling"}:
            method = raw_method
        else:
            raise ValidationError(
                f"Unsupported contextual_bandit method {raw_method!r}; expected 'linucb' "
                "or 'thompson_sampling'"
            )

        alpha = _non_negative_float(params.get("alpha", 1.0), label="contextual_bandit alpha")
        ridge_lambda = _finite_float(
            params.get("ridge_lambda", 1.0),
            label="contextual_bandit ridge_lambda",
        )
        if ridge_lambda <= 0.0:
            raise ValidationError("contextual_bandit ridge_lambda must be > 0")

        raw_features = params.get("feature_signals")
        if raw_features is None:
            feature_signals = [
                "uncertainty",
                "error_similarity",
                "cluster_repair_leverage",
            ]
        else:
            if (
                not isinstance(raw_features, list)
                or not raw_features
                or any(not isinstance(s, str) or not s.strip() for s in raw_features)
            ):
                raise ValidationError(
                    "contextual_bandit feature_signals must be a non-empty list of signal names"
                )
            feature_signals = list(dict.fromkeys(s.strip() for s in raw_features))

        history_scope = str(params.get("history_scope", "project"))
        if history_scope not in {"project", "cycle"}:
            raise ValidationError("contextual_bandit history_scope must be 'project' or 'cycle'")

        raw_seed = params.get("seed", context.run.seed)
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
            raise ValidationError("contextual_bandit seed must be an integer")
        seed = int(raw_seed)

        default_minutes = _finite_float(
            params.get("default_item_minutes", 1.0),
            label="default_item_minutes",
        )
        if default_minutes <= 0.0:
            raise ValidationError("default_item_minutes must be positive")

        task = _scoped(
            context.db,
            models.TaskVersion,
            context.run.task_version_id,
            context.run.project_id,
            "Task version",
        )

        cand_key = str(params.get("candidate_key") or "primary")
        cand_by_item: dict[int, models.FeedbackCandidate] = {}
        for cand in context.candidates:
            if cand.candidate_key == cand_key:
                cand_by_item.setdefault(cand.dataset_item_id, cand)
            elif cand.dataset_item_id not in cand_by_item:
                cand_by_item[cand.dataset_item_id] = cand

        if context.run.feedback_set_version_id is not None:
            missing_ids = [
                item.id for item in context.eligible_items if item.id not in cand_by_item
            ]
            if missing_ids:
                raise ValidationError(
                    "Feedback selection requires predictions for every eligible item"
                )

        requested_egl_keys = set(feature_signals) & _EGL_SIGNAL_KEYS
        raw_producers = params.get("signal_producers")
        explicit_emd_producer = isinstance(raw_producers, list) and (
            "error_memory_and_delta" in raw_producers
        )
        has_egl_overrides = (
            bool(set(params) & _EGL_OVERRIDE_PARAM_KEYS) or explicit_emd_producer
        )

        def _cand_has_signal(cand: models.FeedbackCandidate | None, sig_name: str) -> bool:
            if cand is None:
                return False
            for container in (cand.explanation, cand.output):
                if isinstance(container, Mapping) and sig_name in container:
                    val = container[sig_name]
                    if not isinstance(val, bool) and isinstance(val, int | float):
                        return math.isfinite(float(val))
            return False

        missing_any_egl = any(
            not _cand_has_signal(cand_by_item.get(item.id), sig_name)
            for item in context.eligible_items
            for sig_name in requested_egl_keys
        )
        should_produce_egl = bool(requested_egl_keys) and (
            has_egl_overrides or missing_any_egl
        )
        egl_by_item = (
            ErrorMemoryAndDeltaProducer().produce(context) if should_produce_egl else {}
        )

        if raw_features is not None:
            def _item_has_signal(item: models.DatasetItem, sig_name: str) -> bool:
                cand = cand_by_item.get(item.id)
                if _cand_has_signal(cand, sig_name):
                    return True
                if (
                    sig_name == "uncertainty"
                    and cand is not None
                    and cand.score is not None
                    and not isinstance(cand.score, bool)
                    and isinstance(cand.score, int | float)
                    and math.isfinite(float(cand.score))
                    and 0.0 <= float(cand.score) <= 1.0
                ):
                    return True
                extra_item = egl_by_item.get(item.id)
                if isinstance(extra_item, Mapping) and sig_name in extra_item:
                    val = extra_item[sig_name]
                    if (
                        not isinstance(val, bool)
                        and isinstance(val, int | float)
                        and math.isfinite(float(val))
                    ):
                        return True
                if isinstance(item.payload, Mapping) and sig_name in item.payload:
                    val = item.payload[sig_name]
                    if (
                        not isinstance(val, bool)
                        and isinstance(val, int | float)
                        and math.isfinite(float(val))
                    ):
                        return True
                return False

            missing_signals = [
                sig_name
                for sig_name in feature_signals
                if not any(_item_has_signal(item, sig_name) for item in context.eligible_items)
            ]
            if missing_signals:
                raise ValidationError(
                    "contextual_bandit feature_signals not found in eligible feedback "
                    "candidates or item signals: " + ", ".join(missing_signals)
                )

        design_a, reward_b, obs_count = _build_bandit_posterior(
            context.db,
            run=context.run,
            task=task,
            feature_signals=feature_signals,
            ridge_lambda=ridge_lambda,
            history_scope=history_scope,
            default_minutes=default_minutes,
        )
        chol_a = _cholesky_spd(design_a)
        theta_hat = _solve_cholesky(chol_a, reward_b)
        a_inv = _invert_spd_via_cholesky(chol_a)

        sampled_theta: list[float] | None = None
        if method == "thompson_sampling":
            chol_cov = _cholesky_spd(a_inv)
            rng_digest = hashlib.sha256(f"{seed}\x00contextual_bandit_ts".encode()).digest()
            rng = random.Random(int.from_bytes(rng_digest[:8], "big"))
            z = [rng.gauss(0.0, 1.0) for _ in range(len(theta_hat))]
            sampled_theta = [
                theta_hat[i] + alpha * sum(chol_cov[i][k] * z[k] for k in range(i + 1))
                for i in range(len(theta_hat))
            ]

        ranked: list[tuple[models.DatasetItem, float, dict[str, Any]]] = []
        dim = len(theta_hat)
        for item in context.eligible_items:
            cand = cand_by_item.get(item.id)
            raw_extra = egl_by_item.get(item.id)
            if has_egl_overrides or raw_extra is None:
                extra = raw_extra
            else:
                extra = {
                    k: v for k, v in raw_extra.items() if not _cand_has_signal(cand, k)
                }
            feature_map = {
                sig_name: _extract_signal_from_sources(
                    sig_name,
                    cand=cand,
                    selection_reason=None,
                    item_payload=(
                        item.payload if isinstance(item.payload, Mapping) else None
                    ),
                    extra_signals=extra,
                )
                for sig_name in feature_signals
            }
            x_vec = [feature_map[s] for s in feature_signals] + [1.0]
            mean_pred = sum(x_vec[i] * theta_hat[i] for i in range(dim))
            quad = max(
                0.0,
                sum(
                    x_vec[i] * sum(a_inv[i][j] * x_vec[j] for j in range(dim))
                    for i in range(dim)
                ),
            )
            bonus = alpha * math.sqrt(quad)
            if method == "linucb":
                score = mean_pred + bonus
            else:
                assert sampled_theta is not None
                score = sum(x_vec[i] * sampled_theta[i] for i in range(dim))

            reason: dict[str, Any] = {
                "strategy": self.key,
                "bandit_method": method,
                "alpha": alpha,
                "ridge_lambda": ridge_lambda,
                "historical_observations": obs_count,
                "posterior_mean": mean_pred,
                "exploration_bonus": bonus,
                "feature_signals": list(feature_signals),
                "feature_values": feature_map,
            }
            if cand is not None and cand.id:
                reason["feedback_candidate_id"] = cand.id
                reason["candidate_key"] = cand.candidate_key
            ranked.append((item, score, reason))

        ranked.sort(key=lambda row: (-row[1], row[0].stable_key, row[0].id))
        return ranked


def register_builtin_egl_plugins(
    *,
    producers_registry: AcquisitionPluginRegistry,
    utilities_registry: AcquisitionPluginRegistry,
) -> None:
    producers_registry.register(ErrorMemoryAndDeltaProducer(), replace=True)
    utilities_registry.register(ErrorGuidedUtilityPlugin(), replace=True)
    utilities_registry.register(ContextualBanditUtilityPlugin(), replace=True)
