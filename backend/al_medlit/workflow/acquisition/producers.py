"""Built-in SignalProducerPlugin implementations for multi-source and structural acquisition."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, Any

from jsonschema import Draft202012Validator

from al_medlit.core.exceptions import ConflictError, ValidationError

from .contracts import PluginDescriptor, UtilityContext
from .registries import AcquisitionPluginRegistry

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from al_medlit.core.storage import ObjectStorage
    from al_medlit.workflow import models

UNCERTAINTY_METHOD_ALIASES: dict[str, str] = {
    "least_confidence": "least_confidence",
    "margin": "margin_uncertainty",
    "margin_uncertainty": "margin_uncertainty",
    "entropy": "normalized_entropy",
    "normalized_entropy": "normalized_entropy",
}

_UNCERTAINTY_DEFINITIONS: dict[str, str] = {
    "least_confidence": (
        "1 - max(class probabilities); rank-equivalent to binary margin "
        "uncertainty, but not numerically equal"
    ),
    "margin_uncertainty": "1 - (p_top1 - p_top2) across ordered class probabilities",
    "normalized_entropy": "-sum(p * ln(p)) / ln(K) normalized to [0, 1]",
}

_NUMERIC_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])[+-]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)%?(?![A-Za-z0-9_])"
)
_FOOTNOTE_MARKER_RE = re.compile(r"(?:[*†‡§]|\[[a-z]\]|\b(?:note|footnote)\s*:)", re.IGNORECASE)
_DOC_KEY_PREFIXES = ("project-document:", "document:", "doc:", "document-", "doc-")
_REQUIRED_FEEDBACK_RUN_HOOKS = (
    "validate_feedback_run",
    "normalize_run_configuration",
    "execute_feedback_run",
)


def resolve_materializable_signal_producer(
    plugin_key: Any,
    *,
    registry: AcquisitionPluginRegistry | None = None,
) -> Any:
    from .registries import signal_producers as default_registry

    if not isinstance(plugin_key, str) or not plugin_key.strip():
        raise ValidationError("configuration.producer_plugin must be a non-empty string")
    target_registry = default_registry if registry is None else registry
    plugin = target_registry.get(plugin_key)
    missing_hooks = [
        hook
        for hook in _REQUIRED_FEEDBACK_RUN_HOOKS
        if not callable(getattr(plugin, hook, None))
    ]
    if missing_hooks:
        raise ValidationError(
            f"Signal producer {plugin_key!r} is on-the-fly only and does not support "
            "server-side FeedbackRun materialization"
        )
    return plugin


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    num = float(value)
    return num if math.isfinite(num) else None


def _unit_interval_float(value: Any, *, label: str) -> float:
    parsed = _finite_number(value)
    if parsed is None or parsed < 0.0 or parsed > 1.0:
        raise ValidationError(f"{label} must be a finite number in [0, 1]")
    return parsed


def _assert_finite_json_value(value: Any, *, label: str) -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValidationError(f"{label} contains a non-finite numeric value")
        return
    if isinstance(value, Mapping):
        for k, v in value.items():
            _assert_finite_json_value(v, label=f"{label}.{k}")
    elif isinstance(value, list | tuple):
        for idx, item in enumerate(value):
            _assert_finite_json_value(item, label=f"{label}[{idx}]")


def resolve_uncertainty_method(raw_method: Any) -> str:
    if not isinstance(raw_method, str) or raw_method not in UNCERTAINTY_METHOD_ALIASES:
        raise ValidationError(
            f"Unsupported uncertainty_method {raw_method!r}; expected one of "
            "least_confidence, margin_uncertainty, normalized_entropy"
        )
    return UNCERTAINTY_METHOD_ALIASES[raw_method]


def compute_probability_uncertainties(
    probabilities: Sequence[float],
    *,
    uncertainty_method: str = "least_confidence",
) -> dict[str, Any]:
    canonical_method = resolve_uncertainty_method(uncertainty_method)
    if len(probabilities) < 2:
        raise ValidationError("Probability uncertainty computation requires at least 2 classes")
    validated_probs = [
        _unit_interval_float(p, label="Class probability") for p in probabilities
    ]
    if not math.isclose(sum(validated_probs), 1.0, rel_tol=1e-4, abs_tol=1e-4):
        raise ValidationError("Class probabilities must sum to 1.0")
    sorted_probs = sorted(validated_probs, reverse=True)
    p_top1 = sorted_probs[0]
    p_top2 = sorted_probs[1]

    least_confidence = max(0.0, min(1.0, 1.0 - p_top1))
    margin_uncertainty = max(0.0, min(1.0, 1.0 - (p_top1 - p_top2)))
    raw_entropy = -sum(p * math.log(p) for p in sorted_probs if p > 0.0)
    normalized_entropy = (
        0.0
        if raw_entropy <= 0.0
        else min(1.0, raw_entropy / math.log(len(sorted_probs)))
    )

    by_method = {
        "least_confidence": least_confidence,
        "margin_uncertainty": margin_uncertainty,
        "normalized_entropy": normalized_entropy,
    }
    return {
        "uncertainty": by_method[canonical_method],
        "least_confidence": least_confidence,
        "margin_uncertainty": margin_uncertainty,
        "normalized_entropy": normalized_entropy,
        "signal_basis": canonical_method,
        "uncertainty_definition": _UNCERTAINTY_DEFINITIONS[canonical_method],
    }


def _canonical_json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError) as exc:
        raise ValidationError("Feedback candidate content must be canonical finite JSON") from exc


def _canonical_json_str(value: Any) -> str:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValidationError("Feedback candidate content must be canonical finite JSON") from exc


def _default_value_for_json_schema(schema: Mapping[str, Any]) -> Any:
    if "const" in schema:
        return schema["const"]
    enum_vals = schema.get("enum")
    if isinstance(enum_vals, list) and enum_vals:
        return enum_vals[0]
    raw_type = schema.get("type")
    if isinstance(raw_type, list) and raw_type:
        raw_type = raw_type[0]
    if raw_type == "string":
        min_len = int(schema.get("minLength") or 0)
        return "x" * max(min_len, 1) if min_len > 0 else ""
    if raw_type == "integer":
        return int(schema.get("minimum", 0))
    if raw_type == "number":
        return float(schema.get("minimum", 0.0))
    if raw_type == "boolean":
        return False
    if raw_type == "null":
        return None
    if raw_type == "array":
        min_items = int(schema.get("minItems") or 0)
        item_schema = schema.get("items") if isinstance(schema.get("items"), Mapping) else {}
        return [_default_value_for_json_schema(item_schema) for _ in range(min_items)]
    if raw_type == "object" or "properties" in schema or "required" in schema:
        props = schema.get("properties") if isinstance(schema.get("properties"), Mapping) else {}
        required = schema.get("required") if isinstance(schema.get("required"), list) else []
        result: dict[str, Any] = {}
        for key in required:
            if isinstance(key, str):
                prop_schema = props.get(key) if isinstance(props.get(key), Mapping) else {}
                result[key] = _default_value_for_json_schema(prop_schema)
        return result
    return {}


def _synthesize_valid_task_output(
    task: models.TaskVersion,
    preferred_candidates: Sequence[Any],
) -> tuple[Any, bool]:
    """Return a schema-valid output and whether it is an invented fallback.

    The flag is true when none of the preferred candidates validated, so the output is
    a placeholder that only satisfies the schema. Callers must store the flag so the
    placeholder is never treated as a real prediction.
    """
    from al_medlit.workflow.services.common import _validate_task_output

    schema = task.output_schema if isinstance(task.output_schema, dict) else {}
    for candidate in preferred_candidates:
        try:
            _validate_task_output(task, candidate, label="Generated feedback candidate")
            return candidate, False
        except ValidationError:
            continue

    if task.task_kind == "concept_linking":
        fallback: Any = {"concept_ids": [], "mapping_relation": "unmapped_new_concept"}
    elif task.task_kind == "structured_record":
        if schema.get("type") == "array":
            fallback = []
        else:
            fallback = _default_value_for_json_schema(schema)
            raw_fields = schema.get("fields")
            field_entries: list[tuple[str, Mapping[str, Any]]] = []
            if isinstance(raw_fields, Mapping):
                field_entries = [
                    (str(k), v) for k, v in raw_fields.items() if isinstance(v, Mapping)
                ]
            elif isinstance(raw_fields, list):
                field_entries = [
                    (str(entry.get("name") or entry.get("key")), entry)
                    for entry in raw_fields
                    if isinstance(entry, Mapping)
                    and isinstance(entry.get("name") or entry.get("key"), str)
                ]
            if isinstance(fallback, dict):
                for fname, fspec in field_entries:
                    if fspec.get("required") and fname not in fallback:
                        fallback[fname] = None if fspec.get("nullable") else "placeholder"
    else:
        fallback = _default_value_for_json_schema(schema)

    _validate_task_output(task, fallback, label="Generated feedback candidate")
    return fallback, True


def _candidate_payload(
    *,
    dataset_item_id: int,
    output: Any,
    output_is_placeholder: bool,
    score: float | None,
    explanation: dict[str, Any],
) -> dict[str, Any]:
    """Build a spooled candidate; the placeholder flag is written only when true.

    Omitting a false flag keeps content hashes of real predictions unchanged.
    """
    from al_medlit.workflow.services.common import _canonical_hash

    payload: dict[str, Any] = {
        "dataset_item_id": dataset_item_id,
        "candidate_key": "primary",
        "output": output,
        "score": score,
        "explanation": explanation,
    }
    if output_is_placeholder:
        payload["output_is_placeholder"] = True
    payload["content_hash"] = _canonical_hash(payload)
    return payload


def _iter_dataset_items(
    db: Session,
    *,
    project_id: int,
    dataset_version_id: int,
    batch_size: int = 512,
):
    from sqlalchemy import and_, or_

    from al_medlit.workflow import models

    last_stable_key: str | None = None
    last_id = 0
    while True:
        query = db.query(models.DatasetItem).filter(
            models.DatasetItem.project_id == project_id,
            models.DatasetItem.dataset_version_id == dataset_version_id,
        )
        if last_stable_key is not None:
            query = query.filter(
                or_(
                    models.DatasetItem.stable_key > last_stable_key,
                    and_(
                        models.DatasetItem.stable_key == last_stable_key,
                        models.DatasetItem.id > last_id,
                    ),
                )
            )
        items = (
            query.order_by(models.DatasetItem.stable_key, models.DatasetItem.id)
            .limit(batch_size)
            .all()
        )
        if not items:
            break
        yield items
        last_stable_key = items[-1].stable_key
        last_id = items[-1].id


def _validate_common_run_scope(
    db: Session,
    run: models.FeedbackRun,
    *,
    allowed_producer_types: set[str],
    producer_label: str,
) -> tuple[models.DatasetVersion, models.TaskVersion]:
    from al_medlit.workflow import models
    from al_medlit.workflow.services.common import _scoped

    if run.producer_type not in allowed_producer_types:
        allowed_list = ", ".join(sorted(allowed_producer_types))
        raise ValidationError(
            f"{producer_label} requires producer_type in {{{allowed_list}}}, "
            f"got {run.producer_type!r}"
        )
    dataset = _scoped(
        db,
        models.DatasetVersion,
        run.dataset_version_id,
        run.project_id,
        "Dataset version",
    )
    if dataset.item_count <= 0:
        raise ValidationError("Feedback scoring requires a non-empty dataset version")
    task = _scoped(
        db,
        models.TaskVersion,
        run.task_version_id,
        run.project_id,
        "Task version",
    )
    if run.model_version_id is not None:
        model_version = _scoped(
            db,
            models.ModelVersion,
            run.model_version_id,
            run.project_id,
            "Model version",
        )
        if model_version.task_version_id != task.id:
            raise ValidationError("Feedback model must use the feedback task version")
    if run.cycle_id is not None:
        cycle = _scoped(
            db,
            models.LearningCycle,
            run.cycle_id,
            run.project_id,
            "Learning cycle",
        )
        if cycle.source_dataset_version_id != dataset.id or cycle.task_version_id != task.id:
            raise ValidationError(
                "Cycle-linked scoring must use the cycle dataset and task versions"
            )
    return dataset, task


def _resolve_item_document_id(item: models.DatasetItem) -> int | None:
    payload = item.payload if isinstance(item.payload, Mapping) else {}
    raw_doc_id = payload.get("document_id")
    if not isinstance(raw_doc_id, bool) and isinstance(raw_doc_id, int) and raw_doc_id > 0:
        return raw_doc_id
    if isinstance(raw_doc_id, str) and raw_doc_id.strip().isdigit():
        parsed = int(raw_doc_id.strip())
        if parsed > 0:
            return parsed

    stable_key = (item.stable_key or "").strip()
    if stable_key.isdigit():
        parsed = int(stable_key)
        if parsed > 0:
            return parsed
    lower_key = stable_key.lower()
    for prefix in _DOC_KEY_PREFIXES:
        if lower_key.startswith(prefix):
            suffix = stable_key[len(prefix) :].strip()
            if suffix.isdigit():
                parsed = int(suffix)
                if parsed > 0:
                    return parsed
    return None


def _aggregate_inference_predictions(
    preds: Sequence[Any],
    *,
    inference_run_id: int,
    checkpoint_id: int,
    document_id: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    uncertainties: list[float] = []
    block_confs: list[float] = []
    boundary_vals: list[float] = []

    for p in preds:
        pred_id = getattr(p, "id", "?")
        u_val = _unit_interval_float(
            getattr(p, "uncertainty", None),
            label=f"EvidenceCandidatePrediction {pred_id} uncertainty",
        )
        b_val = _unit_interval_float(
            getattr(p, "block_confidence", None),
            label=f"EvidenceCandidatePrediction {pred_id} block_confidence",
        )
        raw_bounds = getattr(p, "boundary_confidence", None)
        if not isinstance(raw_bounds, Mapping):
            raise ValidationError(
                f"EvidenceCandidatePrediction {pred_id} boundary_confidence must be a mapping"
            )
        for b_key, b_entry in raw_bounds.items():
            boundary_vals.append(
                _unit_interval_float(
                    b_entry,
                    label=f"EvidenceCandidatePrediction {pred_id} boundary_confidence.{b_key}",
                )
            )
        uncertainties.append(u_val)
        block_confs.append(b_val)
        spans.append(
            {
                "prediction_id": p.id,
                "target_version_id": p.target_version_id,
                "start_char": p.start_char,
                "end_char": p.end_char,
                "start_sentence_ordinal": p.start_sentence_ordinal,
                "end_sentence_ordinal": p.end_sentence_ordinal,
                "block_confidence": b_val,
                "uncertainty": u_val,
            }
        )

    if preds:
        max_uncertainty = max(uncertainties)
        mean_uncertainty = sum(uncertainties) / len(uncertainties)
        min_block_confidence = min(block_confs)
        min_boundary_confidence = min(boundary_vals) if boundary_vals else min_block_confidence
    else:
        max_uncertainty = 0.0
        mean_uncertainty = 0.0
        min_block_confidence = 1.0
        min_boundary_confidence = 1.0

    signals: dict[str, Any] = {
        "uncertainty": max_uncertainty,
        "mean_uncertainty": mean_uncertainty,
        "min_block_confidence": min_block_confidence,
        "min_boundary_confidence": min_boundary_confidence,
        "boundary_uncertainty": max(0.0, min(1.0, 1.0 - min_boundary_confidence)),
        "candidate_span_count": len(preds),
        "inference_run_id": inference_run_id,
        "checkpoint_id": checkpoint_id,
        "document_id": document_id,
        "candidate_spans": spans,
        "producer_plugin": "inference_checkpoint_bridge",
    }
    return spans, signals


def _extract_structured_records(output: Any) -> list[dict[str, Any]]:
    if isinstance(output, list):
        raw_records = [entry for entry in output if isinstance(entry, Mapping)]
    elif isinstance(output, Mapping):
        if isinstance(output.get("records"), list):
            raw_records = [
                entry for entry in output["records"] if isinstance(entry, Mapping)
            ]
        elif not output:
            raw_records = []
        else:
            raw_records = [output]
    else:
        return []

    normalized: list[dict[str, Any]] = []
    for rec in raw_records:
        fields_obj = (
            rec["fields"]
            if isinstance(rec.get("fields"), Mapping)
            else rec
        )
        cleaned = {
            str(k): v
            for k, v in fields_obj.items()
            if k != "anchors"
        }
        normalized.append(cleaned)
    return normalized


def _multiset_tokens(values: Sequence[str]) -> set[tuple[str, int]]:
    counts: dict[str, int] = {}
    tokens: set[tuple[str, int]] = set()
    for val in values:
        idx = counts.get(val, 0)
        counts[val] = idx + 1
        tokens.add((val, idx))
    return tokens


def _multiset_jaccard_distance(left: set[tuple[str, int]], right: set[tuple[str, int]]) -> float:
    union = left | right
    if not union:
        return 0.0
    return 1.0 - (len(left & right) / len(union))


def _compare_source_candidates(
    task: models.TaskVersion,
    item_sources: Sequence[tuple[models.FeedbackSetVersion, models.FeedbackCandidate]],
) -> tuple[Any, float, dict[str, Any]]:
    from al_medlit.workflow.services.common import _canonical_hash, _task_output_hash

    for _, cand in item_sources:
        cand_id = getattr(cand, "id", "?")
        if cand.score is not None and _finite_number(cand.score) is None:
            raise ValidationError(f"FeedbackCandidate {cand_id} has a non-finite score")
        _assert_finite_json_value(
            cand.output,
            label=f"FeedbackCandidate {cand_id} output",
        )

    source_count = len(item_sources)
    if task.task_kind == "structured_record":
        per_source_records = [
            _extract_structured_records(cand.output) for _, cand in item_sources
        ]
        counts = [len(recs) for recs in per_source_records]
        max_records = max(counts)
        min_records = min(counts)
        record_count_gap = (max_records - min_records) / max(max_records, 1)

        record_sets = [
            _multiset_tokens([_canonical_json_str(rec) for rec in recs])
            for recs in per_source_records
        ]
        field_sets = [
            _multiset_tokens(
                [
                    f"{fname}={_canonical_json_str(fval)}"
                    for rec in recs
                    for fname, fval in sorted(rec.items())
                ]
            )
            for recs in per_source_records
        ]
        pair_record_dists: list[float] = []
        pair_field_dists: list[float] = []
        for i, j in combinations(range(source_count), 2):
            pair_record_dists.append(_multiset_jaccard_distance(record_sets[i], record_sets[j]))
            pair_field_dists.append(_multiset_jaccard_distance(field_sets[i], field_sets[j]))

        mean_rec_dist = sum(pair_record_dists) / len(pair_record_dists)
        mean_field_dist = sum(pair_field_dists) / len(pair_field_dists)
        field_value_disagreement = 0.5 * mean_field_dist + 0.5 * mean_rec_dist
        disagreement_score = min(1.0, max(field_value_disagreement, record_count_gap))

        # Plurality whole-record-set vote (tie-broken by earliest source)
        vote_keys = [
            _canonical_hash(sorted(_canonical_json_str(r) for r in recs))
            for recs in per_source_records
        ]
        vote_counts = Counter(vote_keys)
        best_key = max(
            range(source_count),
            key=lambda idx: (vote_counts[vote_keys[idx]], -idx),
        )
        max_vote_fraction = max(vote_counts.values()) / source_count
        consensus_output = item_sources[best_key][1].output
        per_source_summary = [
            {
                "feedback_set_version_id": fsv.id,
                "feedback_candidate_id": cand.id,
                "candidate_key": cand.candidate_key,
                "score": cand.score,
                "record_count": counts[idx],
                "output": cand.output,
            }
            for idx, (fsv, cand) in enumerate(item_sources)
        ]
        explanation = {
            "disagreement_score": disagreement_score,
            "uncertainty": disagreement_score,
            "field_value_disagreement": field_value_disagreement,
            "record_count_gap": record_count_gap,
            "tier_conflict": 0.0,
            "source_count": source_count,
            "max_vote_fraction": max_vote_fraction,
            "per_source_summary": per_source_summary,
            "producer_plugin": "multi_source_comparator",
        }
        return consensus_output, max(0.0, min(1.0, 1.0 - disagreement_score)), explanation

    if task.task_kind == "concept_linking":
        concept_votes: list[tuple[tuple[str, ...], str]] = []
        for _, cand in item_sources:
            out = cand.output if isinstance(cand.output, Mapping) else {}
            raw_ids = out.get("concept_ids")
            cids = (
                tuple(sorted(str(cid) for cid in raw_ids))
                if isinstance(raw_ids, list)
                else ()
            )
            rel = str(out.get("mapping_relation") or "exact")
            concept_votes.append((cids, rel))
        vote_counts = Counter(concept_votes)
        max_votes = max(vote_counts.values())
        max_vote_fraction = max_votes / source_count
        disagreement_score = 1.0 - max_vote_fraction
        tier_conflict = 1.0 if len(set(concept_votes)) > 1 else 0.0
        best_idx = max(
            range(source_count),
            key=lambda idx: (vote_counts[concept_votes[idx]], -idx),
        )
        consensus_output = item_sources[best_idx][1].output
    else:
        str_votes: list[str] = []
        for _, cand in item_sources:
            out = cand.output
            if (
                task.task_kind == "multilabel_classification"
                and isinstance(out, list)
                and all(isinstance(x, str) for x in out)
            ):
                str_votes.append(_canonical_hash(sorted(out)))
            else:
                str_votes.append(_task_output_hash(task, out))
        vote_counts_str = Counter(str_votes)
        max_votes = max(vote_counts_str.values())
        max_vote_fraction = max_votes / source_count
        disagreement_score = 1.0 - max_vote_fraction
        tier_conflict = 0.0
        best_idx = max(
            range(source_count),
            key=lambda idx: (vote_counts_str[str_votes[idx]], -idx),
        )
        consensus_output = item_sources[best_idx][1].output

    per_source_summary = [
        {
            "feedback_set_version_id": fsv.id,
            "feedback_candidate_id": cand.id,
            "candidate_key": cand.candidate_key,
            "score": cand.score,
            "output": cand.output,
        }
        for fsv, cand in item_sources
    ]
    explanation = {
        "disagreement_score": disagreement_score,
        "uncertainty": disagreement_score,
        "record_count_gap": 0.0,
        "tier_conflict": tier_conflict,
        "source_count": source_count,
        "max_vote_fraction": max_vote_fraction,
        "per_source_summary": per_source_summary,
        "producer_plugin": "multi_source_comparator",
    }
    return consensus_output, max(0.0, min(1.0, 1.0 - disagreement_score)), explanation


def _has_concept_linking_candidates(payload: Mapping[str, Any]) -> bool:
    raw_candidates = payload.get("candidates")
    if not isinstance(raw_candidates, list) or not raw_candidates:
        return False
    for entry in raw_candidates:
        if not isinstance(entry, Mapping):
            return False
        if "concept_id" not in entry or "score" not in entry:
            return False
        cid = entry.get("concept_id")
        if not isinstance(cid, str) or not cid.strip():
            return False
        score = _finite_number(entry.get("score"))
        if score is None or score < 0.0 or score > 1.0:
            return False
        ancestors = entry.get("ancestors")
        if ancestors is not None and (
            not isinstance(ancestors, list)
            or not all(isinstance(a, str) and a.strip() for a in ancestors)
        ):
            return False
    return True


def _score_concept_linking_topology(
    payload: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_candidates = payload.get("candidates")
    parsed: list[dict[str, Any]] = []
    if raw_candidates is not None:
        if not isinstance(raw_candidates, list):
            raise ValidationError(
                "concept_linking payload.candidates must be a list of candidate objects"
            )
        for idx, entry in enumerate(raw_candidates):
            if not isinstance(entry, Mapping):
                raise ValidationError(
                    f"concept_linking payload.candidates[{idx}] must be an object"
                )
            cid = entry.get("concept_id")
            if not isinstance(cid, str) or not cid.strip():
                raise ValidationError(
                    f"concept_linking payload.candidates[{idx}].concept_id must be a "
                    "non-empty string"
                )
            score_val = _unit_interval_float(
                entry.get("score"),
                label=f"concept_linking payload.candidates[{idx}].score",
            )
            ancestors_raw = entry.get("ancestors")
            if ancestors_raw is None:
                ancestors: list[str] = []
            elif isinstance(ancestors_raw, list) and all(
                isinstance(a, str) and a.strip() for a in ancestors_raw
            ):
                ancestors = [a.strip() for a in ancestors_raw]
            else:
                raise ValidationError(
                    f"concept_linking payload.candidates[{idx}].ancestors must be a "
                    "list of non-empty strings"
                )
            parsed.append(
                {
                    "concept_id": cid.strip(),
                    "score": score_val,
                    "source_tier": entry.get("source_tier"),
                    "ancestors": ancestors,
                }
            )

    ranked = [
        cand
        for _, cand in sorted(
            enumerate(parsed),
            key=lambda pair: (-pair[1]["score"], pair[0]),
        )
    ]

    if not ranked:
        top1_score = 0.0
        margin_uncertainty = 1.0
        hierarchy_dispersion = 1.0
        new_concept_risk = 1.0
    elif len(ranked) == 1:
        top1_score = ranked[0]["score"]
        margin_uncertainty = max(0.0, min(1.0, 1.0 - top1_score))
        hierarchy_dispersion = 0.0
        new_concept_risk = max(0.0, min(1.0, 1.0 - top1_score))
    else:
        top1_score = ranked[0]["score"]
        top2_score = ranked[1]["score"]
        margin_uncertainty = max(0.0, min(1.0, 1.0 - (top1_score - top2_score)))
        new_concept_risk = max(0.0, min(1.0, 1.0 - top1_score))

        top3 = ranked[:3]
        ancestor_sets = [set(cand["ancestors"]) for cand in top3]
        union_ancestors = set().union(*ancestor_sets)
        if union_ancestors:
            shared_ancestors = set.intersection(*ancestor_sets)
            shared_ratio = len(shared_ancestors) / len(union_ancestors)
            hierarchy_dispersion = max(0.0, min(1.0, 1.0 - shared_ratio))
        else:
            distinct_ids = {cand["concept_id"] for cand in top3}
            hierarchy_dispersion = 0.0 if len(distinct_ids) <= 1 else 1.0

    ambiguity_score = max(
        0.0,
        min(
            1.0,
            0.40 * margin_uncertainty
            + 0.35 * hierarchy_dispersion
            + 0.25 * new_concept_risk,
        ),
    )
    signals: dict[str, Any] = {
        "top1_top2_margin_uncertainty": margin_uncertainty,
        "hierarchy_dispersion": hierarchy_dispersion,
        "low_coverage_new_concept_risk": new_concept_risk,
        "ambiguity_score": ambiguity_score,
        "uncertainty": ambiguity_score,
        "candidate_count": len(ranked),
        "top1_score": top1_score,
        "producer_plugin": "candidate_topology_and_ambiguity_scorer",
    }
    return ranked, signals


def _collect_payload_text_and_structure(
    payload: Mapping[str, Any],
) -> tuple[list[str], int, int, int]:
    fragments: list[str] = []
    header_count = 0
    row_count = 0
    footnote_count = 0

    def inspect_table(table_obj: Mapping[str, Any]) -> None:
        nonlocal header_count, row_count, footnote_count
        headers = table_obj.get("headers")
        if isinstance(headers, list):
            for h in headers:
                if isinstance(h, list):
                    header_count += len(h)
                    fragments.extend(str(cell) for cell in h if cell is not None)
                elif h is not None:
                    header_count += 1
                    fragments.append(str(h))
        rows = table_obj.get("rows")
        if isinstance(rows, list):
            row_count += len(rows)
            for row in rows:
                if isinstance(row, list):
                    fragments.extend(str(cell) for cell in row if cell is not None)
                elif isinstance(row, Mapping):
                    if not headers:
                        header_count = max(header_count, len(row))
                    fragments.extend(str(val) for val in row.values() if val is not None)
                elif row is not None:
                    fragments.append(str(row))
        cells = table_obj.get("cells")
        if isinstance(cells, list):
            for cell in cells:
                if isinstance(cell, Mapping):
                    text_val = cell.get("text", cell.get("value"))
                    if text_val is not None:
                        fragments.append(str(text_val))
                elif cell is not None:
                    fragments.append(str(cell))
        footnotes = table_obj.get("footnotes")
        if isinstance(footnotes, list):
            footnote_count += len(footnotes)
            fragments.extend(str(fn) for fn in footnotes if fn is not None)
        elif isinstance(footnotes, str) and footnotes.strip():
            footnote_count += 1
            fragments.append(footnotes)

    if isinstance(payload.get("table"), Mapping):
        inspect_table(payload["table"])
    if isinstance(payload.get("tables"), list):
        for tbl in payload["tables"]:
            if isinstance(tbl, Mapping):
                inspect_table(tbl)
    if any(k in payload for k in ("headers", "rows", "cells", "footnotes")):
        inspect_table(payload)

    for key in ("text", "passage", "abstract", "content", "caption", "title"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            fragments.append(val)
            for line in val.splitlines():
                stripped = line.strip()
                if stripped.count("|") >= 2 or "\t" in stripped:
                    if set(stripped.replace("|", "").replace("-", "").replace(":", "").strip()):
                        row_count += 1
            footnote_count += len(_FOOTNOTE_MARKER_RE.findall(val))

    if not fragments:
        for key, val in payload.items():
            if key in {"document_id", "id", "stable_key"}:
                continue
            if isinstance(val, str) and val.strip():
                fragments.append(val)

    return fragments, header_count, row_count, footnote_count


def _score_structured_record_ambiguity(
    payload: Mapping[str, Any],
    *,
    near_dup_rel_tol: float = 0.02,
) -> dict[str, Any]:
    fragments, header_count, row_count, footnote_count = _collect_payload_text_and_structure(
        payload
    )
    combined_text = "\n".join(fragments)

    numeric_values: list[float] = []
    for match in _NUMERIC_TOKEN_RE.finditer(combined_text):
        token = match.group(0).rstrip("%").replace(",", "")
        try:
            parsed = float(token)
        except ValueError:
            continue
        if math.isfinite(parsed):
            numeric_values.append(parsed)

    n = len(numeric_values)
    if n <= 1:
        colliding_count = 0
        numeric_collision_score = 0.0
    else:
        def _is_near_dup(left: float, right: float) -> bool:
            if left == right:
                return True
            scale = max(abs(left), abs(right))
            return scale > 0.0 and (abs(left - right) / scale) <= near_dup_rel_tol

        colliding_count = sum(
            1
            for i in range(n)
            if any(
                i != j and _is_near_dup(numeric_values[i], numeric_values[j])
                for j in range(n)
            )
        )
        numeric_collision_score = colliding_count / n

    table_density = (
        0.45 * min(1.0, row_count / 8.0)
        + 0.30 * min(1.0, header_count / 6.0)
        + 0.25 * min(1.0, footnote_count / 3.0)
    )
    clause_markers = sum(combined_text.count(ch) for ch in (";", "(", "|"))
    prose_density = 0.15 * min(1.0, clause_markers / 10.0)
    structural_complexity_score = min(
        1.0,
        max(table_density, prose_density)
        if (row_count or header_count or footnote_count)
        else prose_density,
    )
    weak_alignment_ambiguity = max(
        0.0,
        min(
            1.0,
            0.60 * numeric_collision_score + 0.40 * structural_complexity_score,
        ),
    )
    return {
        "numeric_collision_score": numeric_collision_score,
        "numeric_token_count": n,
        "colliding_numeric_token_count": colliding_count,
        "structural_complexity_score": structural_complexity_score,
        "weak_alignment_ambiguity": weak_alignment_ambiguity,
        "ambiguity_score": weak_alignment_ambiguity,
        "uncertainty": weak_alignment_ambiguity,
        "header_count": header_count,
        "row_count": row_count,
        "footnote_count": footnote_count,
        "producer_plugin": "candidate_topology_and_ambiguity_scorer",
    }


@dataclass(frozen=True)
class SklearnProbaScorerPlugin:
    key: str = "sklearn_proba_scorer"
    needs_object_storage: bool = True
    descriptor: PluginDescriptor = PluginDescriptor(
        key="sklearn_proba_scorer",
        kind="signal_producer",
        label="Scikit-Learn Probability Scorer",
        description=(
            "Computes least_confidence, margin_uncertainty, and normalized_entropy "
            "from conventional scikit-learn predict_proba checkpoints."
        ),
        compatible_task_kinds=("classification",),
        parameter_schema={
            "properties": {
                "uncertainty_method": {
                    "type": "string",
                    "enum": [
                        "least_confidence",
                        "margin",
                        "margin_uncertainty",
                        "entropy",
                        "normalized_entropy",
                    ],
                }
            }
        },
    )

    def produce(self, context: UtilityContext) -> dict[int, dict[str, Any]]:
        method = resolve_uncertainty_method(
            context.parameters.get("uncertainty_method", "least_confidence")
        )
        target_key = context.parameters.get("candidate_key")
        scored_by_item: dict[
            int, list[tuple[float, int, int, str, dict[str, Any]]]
        ] = {}
        for candidate in context.candidates:
            if target_key is not None and candidate.candidate_key != target_key:
                continue
            if not isinstance(candidate.explanation, Mapping):
                continue
            if "class_probabilities" not in candidate.explanation:
                continue
            class_probs = candidate.explanation["class_probabilities"]
            if not isinstance(class_probs, list) or len(class_probs) < 2:
                raise ValidationError(
                    f"FeedbackCandidate {candidate.id} explanation.class_probabilities "
                    "must be a list of at least 2 class probability entries"
                )
            probs: list[float] = []
            for idx, entry in enumerate(class_probs):
                if not isinstance(entry, Mapping):
                    raise ValidationError(
                        f"FeedbackCandidate {candidate.id} class_probabilities[{idx}] "
                        "must be an object"
                    )
                probs.append(
                    _unit_interval_float(
                        entry.get("probability"),
                        label=(
                            f"FeedbackCandidate {candidate.id} "
                            f"class_probabilities[{idx}].probability"
                        ),
                    )
                )
            signals = compute_probability_uncertainties(
                probs,
                uncertainty_method=method,
            )
            cand_id = int(candidate.id or 0)
            is_primary = 1 if candidate.candidate_key == "primary" else 0
            scored_by_item.setdefault(candidate.dataset_item_id, []).append(
                (
                    float(signals["uncertainty"]),
                    is_primary,
                    -cand_id,
                    str(candidate.candidate_key),
                    signals,
                )
            )
        return {
            item_id: max(entries, key=lambda row: (row[0], row[1], row[2], row[3]))[4]
            for item_id, entries in scored_by_item.items()
        }

    def validate_feedback_run(self, db: Session, run: models.FeedbackRun) -> Any:
        from al_medlit.workflow.services.feedback_scoring import _validate_scoring_context

        resolve_uncertainty_method(
            (run.configuration or {}).get("uncertainty_method", "least_confidence")
        )
        return _validate_scoring_context(db, run)

    def normalize_run_configuration(self, configuration: Mapping[str, Any] | None) -> dict:
        from al_medlit.workflow.services.feedback_scoring import _normalized_configuration

        return _normalized_configuration(configuration)

    def execute_feedback_run(
        self,
        db: Session,
        storage: ObjectStorage | None,
        run: models.FeedbackRun,
        *,
        root: Path,
        model_loader: Callable[[Path], Any] | None = None,
    ) -> tuple[models.TaskVersion, Path, int]:
        from al_medlit.core.storage import get_object_storage
        from al_medlit.training.artifact_loading import (
            load_safe_skops_model,
            stage_artifact_package,
        )
        from al_medlit.workflow.services.feedback_scoring import (
            _attempt_token_for_run,
            _record_runtime_versions,
            _score_to_spool,
        )

        claimed_attempt_token = _attempt_token_for_run(run)
        context = self.validate_feedback_run(db, run)
        effective_storage = get_object_storage() if storage is None else storage
        model_root = stage_artifact_package(
            db,
            effective_storage,
            package=context.package,
            destination=root / "checkpoint",
        )
        model = load_safe_skops_model(
            model_root / "model.skops",
            model_loader=model_loader,
        )
        _record_runtime_versions(
            db,
            run.id,
            attempt_token=claimed_attempt_token,
        )
        spool_path = root / "candidates.jsonl"
        candidate_count = _score_to_spool(db, context, model, spool_path)
        return context.task, spool_path, candidate_count


@dataclass(frozen=True)
class InferenceCheckpointBridgePlugin:
    key: str = "inference_checkpoint_bridge"
    needs_object_storage: bool = False
    descriptor: PluginDescriptor = PluginDescriptor(
        key="inference_checkpoint_bridge",
        kind="signal_producer",
        label="Inference Checkpoint Bridge",
        description=(
            "Maps completed InferenceRun EvidenceCandidatePrediction rows onto "
            "DatasetItems and aggregates span and boundary uncertainty signals."
        ),
        compatible_task_kinds=(
            "span_extraction",
            "token_labeling",
            "structured_record",
            "classification",
        ),
        parameter_schema={
            "properties": {
                "inference_run_id": {"type": "integer"},
            }
        },
    )

    def _load_validated_inference_run(
        self,
        db: Session,
        *,
        project_id: int,
        raw_inference_run_id: Any,
    ) -> Any:
        from al_medlit.inference.models import InferenceRun
        from al_medlit.workflow.services.common import _scoped

        if (
            isinstance(raw_inference_run_id, bool)
            or not isinstance(raw_inference_run_id, int)
            or raw_inference_run_id <= 0
        ):
            raise ValidationError(
                "inference_checkpoint_bridge requires a positive integer inference_run_id"
            )
        inference_run = _scoped(
            db,
            InferenceRun,
            raw_inference_run_id,
            project_id,
            "Inference run",
        )
        if inference_run.status not in {"completed", "succeeded"}:
            raise ValidationError(
                f"Inference run {inference_run.id} must be completed before bridging "
                f"feedback, got status {inference_run.status!r}"
            )
        return inference_run

    def _predictions_by_document(
        self,
        db: Session,
        *,
        project_id: int,
        inference_run_id: int,
    ) -> dict[int, list[Any]]:
        from al_medlit.inference.models import EvidenceCandidatePrediction

        rows = (
            db.query(EvidenceCandidatePrediction)
            .filter(
                EvidenceCandidatePrediction.project_id == project_id,
                EvidenceCandidatePrediction.run_id == inference_run_id,
            )
            .order_by(
                EvidenceCandidatePrediction.document_id,
                EvidenceCandidatePrediction.start_sentence_ordinal,
                EvidenceCandidatePrediction.end_sentence_ordinal,
                EvidenceCandidatePrediction.id,
            )
            .all()
        )
        grouped: dict[int, list[Any]] = {}
        for row in rows:
            grouped.setdefault(row.document_id, []).append(row)
        return grouped

    def _validate_bridged_document_ids(
        self,
        db: Session,
        *,
        project_id: int,
        inference_run: Any,
        doc_ids: set[int],
    ) -> None:
        from al_medlit.corpus.models import Document
        from al_medlit.lineage.models import CorpusSnapshotDocument
        from al_medlit.workflow.services.common import _chunked

        if not doc_ids:
            return
        project_doc_ids: set[int] = set()
        for batch in _chunked(sorted(doc_ids)):
            project_doc_ids.update(
                doc_id
                for (doc_id,) in db.query(Document.id)
                .filter(
                    Document.project_id == project_id,
                    Document.id.in_(batch),
                )
                .all()
            )
        missing_project_docs = sorted(doc_ids - project_doc_ids)
        if missing_project_docs:
            preview = ", ".join(str(d) for d in missing_project_docs[:5])
            raise ValidationError(
                f"Dataset items reference document_id values not found in project "
                f"{project_id}: {preview}"
            )

        snapshot_doc_ids = {
            doc_id
            for (doc_id,) in db.query(CorpusSnapshotDocument.document_id)
            .filter(CorpusSnapshotDocument.snapshot_id == inference_run.corpus_snapshot_id)
            .all()
        }
        if snapshot_doc_ids:
            outside_snapshot = sorted(doc_ids - snapshot_doc_ids)
            if outside_snapshot:
                preview = ", ".join(str(d) for d in outside_snapshot[:5])
                raise ValidationError(
                    "Dataset items reference document_id values not included in "
                    f"inference run corpus snapshot {inference_run.corpus_snapshot_id}: "
                    f"{preview}"
                )

    def produce(self, context: UtilityContext) -> dict[int, dict[str, Any]]:
        inference_run = self._load_validated_inference_run(
            context.db,
            project_id=context.run.project_id,
            raw_inference_run_id=context.parameters.get("inference_run_id"),
        )
        preds_by_doc = self._predictions_by_document(
            context.db,
            project_id=context.run.project_id,
            inference_run_id=inference_run.id,
        )
        resolved_by_item: list[tuple[int, int]] = []
        for item in context.eligible_items:
            doc_id = _resolve_item_document_id(item)
            if doc_id is None:
                raise ValidationError(
                    f"Dataset item {item.stable_key!r} cannot be mapped to a document_id "
                    "for inference_checkpoint_bridge"
                )
            resolved_by_item.append((item.id, doc_id))

        self._validate_bridged_document_ids(
            context.db,
            project_id=context.run.project_id,
            inference_run=inference_run,
            doc_ids={doc_id for _, doc_id in resolved_by_item},
        )
        produced: dict[int, dict[str, Any]] = {}
        for item_id, doc_id in resolved_by_item:
            _, signals = _aggregate_inference_predictions(
                preds_by_doc.get(doc_id, ()),
                inference_run_id=inference_run.id,
                checkpoint_id=inference_run.checkpoint_id,
                document_id=doc_id,
            )
            produced[item_id] = signals
        return produced

    def validate_feedback_run(self, db: Session, run: models.FeedbackRun) -> Any:
        dataset, task = _validate_common_run_scope(
            db,
            run,
            allowed_producer_types={"registered_model", "ensemble", "rule"},
            producer_label="inference_checkpoint_bridge",
        )
        inference_run = self._load_validated_inference_run(
            db,
            project_id=run.project_id,
            raw_inference_run_id=(run.configuration or {}).get("inference_run_id"),
        )
        return dataset, task, inference_run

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

        dataset, task, inference_run = self.validate_feedback_run(db, run)
        preds_by_doc = self._predictions_by_document(
            db,
            project_id=run.project_id,
            inference_run_id=inference_run.id,
        )

        spool_path = root / "candidates.jsonl"
        candidate_count = 0
        seen_doc_ids: set[int] = set()
        with spool_path.open("xb") as sink:
            for batch in _iter_dataset_items(
                db,
                project_id=run.project_id,
                dataset_version_id=dataset.id,
            ):
                batch_doc_ids: list[tuple[models.DatasetItem, int]] = []
                for item in batch:
                    doc_id = _resolve_item_document_id(item)
                    if doc_id is None:
                        raise ValidationError(
                            f"Dataset item {item.stable_key!r} cannot be mapped to a "
                            "document_id for inference_checkpoint_bridge"
                        )
                    batch_doc_ids.append((item, doc_id))

                new_doc_ids = {doc_id for _, doc_id in batch_doc_ids} - seen_doc_ids
                if new_doc_ids:
                    self._validate_bridged_document_ids(
                        db,
                        project_id=run.project_id,
                        inference_run=inference_run,
                        doc_ids=new_doc_ids,
                    )
                    seen_doc_ids.update(new_doc_ids)

                for item, doc_id in batch_doc_ids:
                    preds = preds_by_doc.get(doc_id, ())
                    spans, signals = _aggregate_inference_predictions(
                        preds,
                        inference_run_id=inference_run.id,
                        checkpoint_id=inference_run.checkpoint_id,
                        document_id=doc_id,
                    )
                    output, is_placeholder = _synthesize_valid_task_output(
                        task,
                        ({"spans": spans}, spans),
                    )
                    confidence = max(0.0, min(1.0, 1.0 - float(signals["uncertainty"])))
                    payload = _candidate_payload(
                        dataset_item_id=item.id,
                        output=output,
                        output_is_placeholder=is_placeholder,
                        score=confidence,
                        explanation=signals,
                    )
                    sink.write(_canonical_json_bytes(payload))
                    sink.write(b"\n")
                    candidate_count += 1

        if candidate_count != dataset.item_count:
            raise ConflictError(
                "Dataset item count changed or does not match the immutable dataset version"
            )
        return task, spool_path, candidate_count


@dataclass(frozen=True)
class MultiSourceComparatorPlugin:
    key: str = "multi_source_comparator"
    needs_object_storage: bool = False
    descriptor: PluginDescriptor = PluginDescriptor(
        key="multi_source_comparator",
        kind="signal_producer",
        label="Multi-Source Comparator",
        description=(
            "Computes cross-source disagreement, concept_linking tier_conflict, "
            "and structured_record omission record_count_gap across FeedbackSetVersions."
        ),
        parameter_schema={
            "properties": {
                "feedback_set_version_ids": {"type": "array"},
                "candidate_key": {"type": "string"},
            }
        },
    )

    def _load_validated_sources(
        self,
        db: Session,
        *,
        project_id: int,
        dataset_version_id: int,
        task_version_id: int,
        raw_ids: Any,
    ) -> list[models.FeedbackSetVersion]:
        from al_medlit.workflow import models
        from al_medlit.workflow.services.common import _scoped

        if (
            not isinstance(raw_ids, list)
            or len(raw_ids) < 2
            or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in raw_ids)
            or len(set(raw_ids)) != len(raw_ids)
        ):
            raise ValidationError(
                "multi_source_comparator requires at least two distinct positive integer "
                "feedback_set_version_ids"
            )
        sources: list[models.FeedbackSetVersion] = []
        for fsv_id in raw_ids:
            fsv = _scoped(
                db,
                models.FeedbackSetVersion,
                fsv_id,
                project_id,
                "Feedback set version",
            )
            if (
                fsv.dataset_version_id != dataset_version_id
                or fsv.task_version_id != task_version_id
            ):
                raise ValidationError(
                    "All compared feedback_set_version_ids must belong to the run's "
                    "dataset_version_id and task_version_id"
                )
            sources.append(fsv)
        return sources

    def _candidates_by_source_and_item(
        self,
        db: Session,
        *,
        project_id: int,
        sources: Sequence[models.FeedbackSetVersion],
        candidate_key: str,
    ) -> dict[int, dict[int, models.FeedbackCandidate]]:
        from al_medlit.workflow import models

        fsv_ids = [s.id for s in sources]
        rows = (
            db.query(models.FeedbackCandidate)
            .filter(
                models.FeedbackCandidate.project_id == project_id,
                models.FeedbackCandidate.feedback_set_version_id.in_(fsv_ids),
                models.FeedbackCandidate.candidate_key == candidate_key,
            )
            .order_by(models.FeedbackCandidate.id)
            .all()
        )
        by_source: dict[int, dict[int, models.FeedbackCandidate]] = {
            fsv_id: {} for fsv_id in fsv_ids
        }
        for row in rows:
            if row.output_is_placeholder:
                # A placeholder is not a prediction: the source has none for this item.
                continue
            by_source[row.feedback_set_version_id].setdefault(row.dataset_item_id, row)
        return by_source

    def produce(self, context: UtilityContext) -> dict[int, dict[str, Any]]:
        from al_medlit.workflow import models
        from al_medlit.workflow.services.common import _scoped

        task = _scoped(
            context.db,
            models.TaskVersion,
            context.run.task_version_id,
            context.run.project_id,
            "Task version",
        )
        sources = self._load_validated_sources(
            context.db,
            project_id=context.run.project_id,
            dataset_version_id=context.run.dataset_version_id,
            task_version_id=context.run.task_version_id,
            raw_ids=context.parameters.get("feedback_set_version_ids"),
        )
        cand_key = str(context.parameters.get("candidate_key") or "primary")
        by_source = self._candidates_by_source_and_item(
            context.db,
            project_id=context.run.project_id,
            sources=sources,
            candidate_key=cand_key,
        )
        produced: dict[int, dict[str, Any]] = {}
        for item in context.eligible_items:
            item_sources: list[tuple[models.FeedbackSetVersion, models.FeedbackCandidate]] = []
            for fsv in sources:
                cand = by_source[fsv.id].get(item.id)
                if cand is None:
                    raise ValidationError(
                        f"FeedbackSetVersion {fsv.id} is missing candidate {cand_key!r} "
                        f"for dataset item {item.stable_key!r}"
                    )
                item_sources.append((fsv, cand))
            _, _, explanation = _compare_source_candidates(task, item_sources)
            produced[item.id] = explanation
        return produced

    def validate_feedback_run(self, db: Session, run: models.FeedbackRun) -> Any:
        dataset, task = _validate_common_run_scope(
            db,
            run,
            allowed_producer_types={"ensemble"},
            producer_label="multi_source_comparator",
        )
        config = run.configuration or {}
        cand_key = config.get("candidate_key", "primary")
        if not isinstance(cand_key, str) or not cand_key.strip():
            raise ValidationError("multi_source_comparator candidate_key must be non-empty")
        sources = self._load_validated_sources(
            db,
            project_id=run.project_id,
            dataset_version_id=dataset.id,
            task_version_id=task.id,
            raw_ids=config.get("feedback_set_version_ids"),
        )
        return dataset, task, sources, cand_key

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
        from al_medlit.workflow.services.common import _canonical_hash, _validate_task_output

        dataset, task, sources, cand_key = self.validate_feedback_run(db, run)
        by_source = self._candidates_by_source_and_item(
            db,
            project_id=run.project_id,
            sources=sources,
            candidate_key=cand_key,
        )

        spool_path = root / "candidates.jsonl"
        candidate_count = 0
        with spool_path.open("xb") as sink:
            for batch in _iter_dataset_items(
                db,
                project_id=run.project_id,
                dataset_version_id=dataset.id,
            ):
                for item in batch:
                    item_sources: list[
                        tuple[models.FeedbackSetVersion, models.FeedbackCandidate]
                    ] = []
                    for fsv in sources:
                        cand = by_source[fsv.id].get(item.id)
                        if cand is None:
                            raise ValidationError(
                                f"FeedbackSetVersion {fsv.id} is missing candidate "
                                f"{cand_key!r} for dataset item {item.stable_key!r}"
                            )
                        item_sources.append((fsv, cand))
                    consensus_output, confidence, explanation = _compare_source_candidates(
                        task,
                        item_sources,
                    )
                    _validate_task_output(
                        task,
                        consensus_output,
                        label=f"Ensemble consensus output for item {item.stable_key!r}",
                    )
                    payload = {
                        "dataset_item_id": item.id,
                        "candidate_key": "primary",
                        "output": consensus_output,
                        "score": confidence,
                        "explanation": explanation,
                    }
                    payload["content_hash"] = _canonical_hash(payload)
                    sink.write(_canonical_json_bytes(payload))
                    sink.write(b"\n")
                    candidate_count += 1

        if candidate_count != dataset.item_count:
            raise ConflictError(
                "Dataset item count changed or does not match the immutable dataset version"
            )
        return task, spool_path, candidate_count


@dataclass(frozen=True)
class CandidateTopologyAndAmbiguityScorerPlugin:
    key: str = "candidate_topology_and_ambiguity_scorer"
    needs_object_storage: bool = False
    descriptor: PluginDescriptor = PluginDescriptor(
        key="candidate_topology_and_ambiguity_scorer",
        kind="signal_producer",
        label="Candidate Topology & Ambiguity Scorer",
        description=(
            "Zero-label rule producer computing concept_linking ontology dispersion "
            "and new-concept risk, plus structured_record numeric collision and "
            "weak-alignment ambiguity."
        ),
        compatible_task_kinds=(
            "concept_linking",
            "structured_record",
            "span_extraction",
            "classification",
        ),
    )

    def _score_item(
        self,
        task: models.TaskVersion,
        item: models.DatasetItem,
    ) -> tuple[list[Any], float, dict[str, Any]]:
        payload = item.payload if isinstance(item.payload, Mapping) else {}
        if task.task_kind == "concept_linking":
            ranked, signals = _score_concept_linking_topology(payload)
            if ranked:
                top_id = ranked[0]["concept_id"]
                preferred = [
                    {"concept_ids": [top_id], "mapping_relation": "exact"},
                    {"concept_ids": [top_id]},
                ]
            else:
                # No candidates means no prediction; the fallback is a placeholder.
                preferred = []
            confidence = max(0.0, min(1.0, 1.0 - float(signals["ambiguity_score"])))
            return preferred, confidence, signals

        signals = _score_structured_record_ambiguity(payload)
        if _has_concept_linking_candidates(payload):
            _, cl_signals = _score_concept_linking_topology(payload)
            for k in (
                "top1_top2_margin_uncertainty",
                "hierarchy_dispersion",
                "low_coverage_new_concept_risk",
            ):
                signals.setdefault(k, cl_signals[k])
        # The scorer measures ambiguity only and never extracts records, so any output
        # stored for these tasks is a placeholder.
        preferred_sr: list[Any] = []
        confidence = max(0.0, min(1.0, 1.0 - float(signals["weak_alignment_ambiguity"])))
        return preferred_sr, confidence, signals

    def produce(self, context: UtilityContext) -> dict[int, dict[str, Any]]:
        from al_medlit.workflow import models
        from al_medlit.workflow.services.common import _scoped

        task = _scoped(
            context.db,
            models.TaskVersion,
            context.run.task_version_id,
            context.run.project_id,
            "Task version",
        )
        produced: dict[int, dict[str, Any]] = {}
        for item in context.eligible_items:
            _, _, signals = self._score_item(task, item)
            produced[item.id] = signals
        return produced

    def validate_feedback_run(self, db: Session, run: models.FeedbackRun) -> Any:
        return _validate_common_run_scope(
            db,
            run,
            allowed_producer_types={"rule", "dictionary", "ensemble"},
            producer_label="candidate_topology_and_ambiguity_scorer",
        )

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

        dataset, task = self.validate_feedback_run(db, run)
        # Check schema once so synthesis stays fast across large datasets
        schema_is_valid = isinstance(task.output_schema, dict)
        if schema_is_valid:
            Draft202012Validator.check_schema(task.output_schema)

        spool_path = root / "candidates.jsonl"
        candidate_count = 0
        with spool_path.open("xb") as sink:
            for batch in _iter_dataset_items(
                db,
                project_id=run.project_id,
                dataset_version_id=dataset.id,
            ):
                for item in batch:
                    preferred, confidence, signals = self._score_item(task, item)
                    output, is_placeholder = _synthesize_valid_task_output(task, preferred)
                    payload = _candidate_payload(
                        dataset_item_id=item.id,
                        output=output,
                        output_is_placeholder=is_placeholder,
                        score=confidence,
                        explanation=signals,
                    )
                    sink.write(_canonical_json_bytes(payload))
                    sink.write(b"\n")
                    candidate_count += 1

        if candidate_count != dataset.item_count:
            raise ConflictError(
                "Dataset item count changed or does not match the immutable dataset version"
            )
        return task, spool_path, candidate_count


def register_builtin_signal_producers(registry: AcquisitionPluginRegistry) -> None:
    registry.register(SklearnProbaScorerPlugin(), replace=True)
    registry.register(InferenceCheckpointBridgePlugin(), replace=True)
    registry.register(MultiSourceComparatorPlugin(), replace=True)
    registry.register(CandidateTopologyAndAmbiguityScorerPlugin(), replace=True)
