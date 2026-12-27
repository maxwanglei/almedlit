"""Stage-agnostic Error-Guided Learning taxonomy presets, project overrides, and output diffing."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from al_medlit.co_learning.error_guideline_learning.constants import ERROR_TYPES
from al_medlit.core.exceptions import ValidationError

BUILTIN_NON_PIPELINE_ATTRIBUTIONS: tuple[dict[str, str], ...] = (
    {"key": "unclear_guideline", "label": "Unclear Guideline"},
    {"key": "unclear_source", "label": "Unclear Source"},
)


@dataclass(frozen=True)
class ErrorTypeSpec:
    key: str
    label: str
    description: str
    is_omission: bool = False
    default_field_role: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "description": self.description,
            "is_omission": self.is_omission,
            "default_field_role": self.default_field_role,
        }


@dataclass(frozen=True)
class ErrorTaxonomyPreset:
    key: str
    label: str
    description: str
    compatible_task_kinds: tuple[str, ...]
    error_types: tuple[ErrorTypeSpec, ...]
    default_stages: tuple[dict[str, str], ...] = ()
    non_pipeline_attributions: tuple[dict[str, str], ...] = BUILTIN_NON_PIPELINE_ATTRIBUTIONS

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "description": self.description,
            "compatible_task_kinds": list(self.compatible_task_kinds),
            "error_types": [et.to_dict() for et in self.error_types],
            "default_stages": [dict(s) for s in self.default_stages],
            "non_pipeline_attributions": [dict(a) for a in self.non_pipeline_attributions],
        }


class ErrorTaxonomyPresetRegistry:
    def __init__(self) -> None:
        self._presets: dict[str, ErrorTaxonomyPreset] = {}

    def register(self, preset: ErrorTaxonomyPreset, *, replace: bool = False) -> None:
        if not isinstance(preset.key, str) or not preset.key.strip():
            raise ValidationError("Error taxonomy preset key cannot be empty")
        if preset.key in self._presets and not replace:
            raise ValidationError(f"Error taxonomy preset {preset.key!r} is already registered")
        self._presets[preset.key] = preset

    def get(self, key: str) -> ErrorTaxonomyPreset:
        try:
            return self._presets[key]
        except KeyError as exc:
            raise ValidationError(f"Unknown error taxonomy preset {key!r}") from exc

    def list(self) -> tuple[ErrorTaxonomyPreset, ...]:
        return tuple(self._presets[k] for k in sorted(self._presets))

    def keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._presets))

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self._presets


BUILTIN_TAXONOMY_PRESETS: tuple[ErrorTaxonomyPreset, ...] = (
    ErrorTaxonomyPreset(
        key="structured_extraction_10",
        label="Structured Extraction (10-Type Omission & Precision)",
        description=(
            "5 structural omissions and 5 precision/attachment/normalization errors "
            "for multi-field table and passage record extraction."
        ),
        compatible_task_kinds=("structured_record",),
        error_types=(
            ErrorTypeSpec(
                key="missing_record",
                label="Missing Record",
                description="A ground-truth record present in the source was completely omitted.",
                is_omission=True,
            ),
            ErrorTypeSpec(
                key="detached_field",
                label="Detached Field",
                description="A record-level field or condition was omitted or left unattached.",
                is_omission=True,
                default_field_role="condition",
            ),
            ErrorTypeSpec(
                key="dropped_shared_context",
                label="Dropped Shared Context",
                description=(
                    "Shared table header, footnote, or study-wide condition was omitted "
                    "across extracted records."
                ),
                is_omission=True,
                default_field_role="condition",
            ),
            ErrorTypeSpec(
                key="collapsed_record",
                label="Collapsed Record",
                description="Multiple distinct records were merged into a single record.",
                is_omission=True,
            ),
            ErrorTypeSpec(
                key="truncation",
                label="Truncation",
                description="Extracted text, list, or numeric range was prematurely truncated.",
                is_omission=True,
            ),
            ErrorTypeSpec(
                key="wrong_value_or_unit",
                label="Wrong Value or Unit",
                description="Numeric reading, qualifier, or measurement unit is incorrect.",
                is_omission=False,
                default_field_role="value",
            ),
            ErrorTypeSpec(
                key="wrong_entity_attachment",
                label="Wrong Entity Attachment",
                description="Measurement or attribute was attached to the wrong entity identifier.",
                is_omission=False,
                default_field_role="identifier",
            ),
            ErrorTypeSpec(
                key="invented_record",
                label="Invented Record",
                description="Predicted record is unsupported or hallucinated relative to source.",
                is_omission=False,
            ),
            ErrorTypeSpec(
                key="wrong_concept",
                label="Wrong Concept",
                description="Field value was normalized to an incorrect controlled concept.",
                is_omission=False,
            ),
            ErrorTypeSpec(
                key="concept_too_general",
                label="Concept Too General",
                description="Field value was normalized to an overly broad parent concept.",
                is_omission=False,
            ),
        ),
    ),
    ErrorTaxonomyPreset(
        key="concept_linking_ontology",
        label="Concept Linking & Ontology Granularity",
        description=(
            "Ontology normalization errors distinguishing wrong concept, broader/narrower "
            "granularity mismatches, missing synonyms, and out-of-ontology concepts."
        ),
        compatible_task_kinds=("concept_linking",),
        error_types=(
            ErrorTypeSpec(
                key="wrong_concept",
                label="Wrong Concept",
                description="Mention was linked to an incorrect ontology concept ID.",
                is_omission=False,
            ),
            ErrorTypeSpec(
                key="concept_too_general",
                label="Concept Too General",
                description="Mention was linked to a broader ancestor instead of specific concept.",
                is_omission=False,
            ),
            ErrorTypeSpec(
                key="concept_too_narrow",
                label="Concept Too Narrow",
                description="Mention was linked to an overly specific child concept.",
                is_omission=False,
            ),
            ErrorTypeSpec(
                key="missing_synonym",
                label="Missing Synonym",
                description="In-ontology concept was missed due to lexical or synonym gap.",
                is_omission=True,
            ),
            ErrorTypeSpec(
                key="out_of_ontology_new_concept",
                label="Out-of-Ontology New Concept",
                description="Mention represents a novel concept absent from target ontology.",
                is_omission=False,
            ),
        ),
    ),
    ErrorTaxonomyPreset(
        key="classic_nlp_spans",
        label="Classic NLP Spans & Classification",
        description=(
            "Span boundary, entity omission/false-positive, role, ontology, and label errors."
        ),
        compatible_task_kinds=(
            "span_extraction",
            "token_labeling",
            "relation_extraction",
            "classification",
            "multilabel_classification",
        ),
        error_types=(
            ErrorTypeSpec(
                key="boundary_error",
                label="Boundary Error",
                description=ERROR_TYPES["boundary_error"],
                is_omission=False,
            ),
            ErrorTypeSpec(
                key="label_confusion",
                label="Label Confusion",
                description=ERROR_TYPES["label_confusion"],
                is_omission=False,
            ),
            ErrorTypeSpec(
                key="ontology_error",
                label="Ontology Error",
                description=ERROR_TYPES["ontology_error"],
                is_omission=False,
            ),
            ErrorTypeSpec(
                key="role_confusion",
                label="Role Confusion",
                description=ERROR_TYPES["role_confusion"],
                is_omission=False,
            ),
            ErrorTypeSpec(
                key="evidence_error",
                label="Evidence Error",
                description=ERROR_TYPES["evidence_error"],
                is_omission=False,
            ),
            ErrorTypeSpec(
                key="missing_entity",
                label="Missing Entity",
                description=ERROR_TYPES["missing_entity"],
                is_omission=True,
            ),
            ErrorTypeSpec(
                key="false_positive",
                label="False Positive",
                description=ERROR_TYPES["false_positive"],
                is_omission=False,
            ),
            ErrorTypeSpec(
                key="guideline_ambiguity",
                label="Guideline Ambiguity",
                description=ERROR_TYPES["guideline_ambiguity"],
                is_omission=False,
            ),
        ),
    ),
)

error_taxonomy_presets = ErrorTaxonomyPresetRegistry()
for _preset in BUILTIN_TAXONOMY_PRESETS:
    error_taxonomy_presets.register(_preset, replace=True)

_ALL_BUILTIN_DESCRIPTIONS: dict[str, str] = {
    **ERROR_TYPES,
    **{
        et.key: et.description
        for preset in BUILTIN_TAXONOMY_PRESETS
        for et in preset.error_types
    },
}


def describe_taxonomy_error_type(error_type: str) -> str:
    return _ALL_BUILTIN_DESCRIPTIONS.get(
        error_type,
        f"Recurring {error_type.replace('_', ' ')} error pattern.",
    )


def default_preset_key_for_task_kind(task_kind: str | None) -> str:
    if task_kind == "structured_record":
        return "structured_extraction_10"
    if task_kind == "concept_linking":
        return "concept_linking_ontology"
    return "classic_nlp_spans"


def resolve_project_learning_schema(
    project_settings: Mapping[str, Any] | None,
    *,
    task_kind: str | None = None,
) -> dict[str, Any]:
    """Resolve effective error taxonomy + 0..N pipeline stages for a project."""
    raw_override = (project_settings or {}).get("learning_schema")
    if raw_override is None:
        override: Mapping[str, Any] = {}
    elif isinstance(raw_override, Mapping):
        override = raw_override
    else:
        raise ValidationError("project.settings.learning_schema must be a JSON object")

    preset_key = override.get("preset") or default_preset_key_for_task_kind(task_kind)
    if not isinstance(preset_key, str) or not preset_key.strip():
        raise ValidationError("learning_schema.preset must be a non-empty string")
    preset = error_taxonomy_presets.get(preset_key.strip())

    raw_stages = override.get("stages")
    stages: list[dict[str, str]] = []
    if raw_stages is None:
        stages = [dict(s) for s in preset.default_stages]
    else:
        if not isinstance(raw_stages, list):
            raise ValidationError("learning_schema.stages must be a list of {key, label} objects")
        seen_stage_keys: set[str] = set()
        for idx, entry in enumerate(raw_stages):
            if not isinstance(entry, Mapping):
                raise ValidationError(f"learning_schema.stages[{idx}] must be an object")
            s_key = entry.get("key")
            s_label = entry.get("label")
            if not isinstance(s_key, str) or not s_key.strip():
                raise ValidationError(
                    f"learning_schema.stages[{idx}].key must be a non-empty string"
                )
            if not isinstance(s_label, str) or not s_label.strip():
                raise ValidationError(
                    f"learning_schema.stages[{idx}].label must be a non-empty string"
                )
            clean_key = s_key.strip()
            if clean_key in seen_stage_keys:
                raise ValidationError(f"Duplicate pipeline stage key {clean_key!r}")
            seen_stage_keys.add(clean_key)
            stages.append({"key": clean_key, "label": s_label.strip()})

    error_types = [et.to_dict() for et in preset.error_types]
    raw_custom_errors = override.get("error_types")
    if raw_custom_errors is not None:
        if not isinstance(raw_custom_errors, list) or not raw_custom_errors:
            raise ValidationError("learning_schema.error_types must be a non-empty list")
        parsed_errors: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_custom_errors):
            if isinstance(item, str) and item.strip():
                key = item.strip()
                parsed_errors.append(
                    {
                        "key": key,
                        "label": key.replace("_", " ").title(),
                        "description": describe_taxonomy_error_type(key),
                        "is_omission": False,
                        "default_field_role": None,
                    }
                )
            elif (
                isinstance(item, Mapping)
                and isinstance(item.get("key"), str)
                and item["key"].strip()
            ):
                key = item["key"].strip()
                parsed_errors.append(
                    {
                        "key": key,
                        "label": str(item.get("label") or key.replace("_", " ").title()),
                        "description": str(
                            item.get("description") or describe_taxonomy_error_type(key)
                        ),
                        "is_omission": bool(item.get("is_omission", False)),
                        "default_field_role": item.get("default_field_role"),
                    }
                )
            else:
                raise ValidationError(
                    f"learning_schema.error_types[{idx}] must be a non-empty string or object"
                )
        error_types = parsed_errors

    non_pipeline = [dict(a) for a in BUILTIN_NON_PIPELINE_ATTRIBUTIONS]
    return {
        "preset": preset.key,
        "label": preset.label,
        "error_types": error_types,
        "stages": stages,
        "non_pipeline_attributions": non_pipeline,
        "valid_attributions": [s["key"] for s in stages] + [a["key"] for a in non_pipeline],
    }


def _extract_field_roles(output_schema: Mapping[str, Any] | None) -> dict[str, str]:
    if not isinstance(output_schema, Mapping):
        return {}
    raw_fields = output_schema.get("fields")
    roles: dict[str, str] = {}
    if isinstance(raw_fields, Mapping):
        for fname, spec in raw_fields.items():
            if isinstance(fname, str) and isinstance(spec, Mapping):
                role = spec.get("role")
                if isinstance(role, str) and role:
                    roles[fname] = role
    elif isinstance(raw_fields, list):
        for entry in raw_fields:
            if isinstance(entry, Mapping):
                fname = entry.get("name") or entry.get("key")
                role = entry.get("role")
                if isinstance(fname, str) and fname and isinstance(role, str) and role:
                    roles[fname] = role
    return roles


def _normalize_structured_records(output: Any) -> list[dict[str, Any]]:
    if isinstance(output, list):
        raw_records = [r for r in output if isinstance(r, Mapping)]
    elif isinstance(output, Mapping):
        if isinstance(output.get("records"), list):
            raw_records = [r for r in output["records"] if isinstance(r, Mapping)]
        elif not output:
            raw_records = []
        else:
            raw_records = [output]
    else:
        return []

    records: list[dict[str, Any]] = []
    for rec in raw_records:
        fields_obj = rec["fields"] if isinstance(rec.get("fields"), Mapping) else rec
        records.append({str(k): v for k, v in fields_obj.items() if k != "anchors"})
    return records


def _is_empty_val(val: Any) -> bool:
    return val is None or val == "" or val == [] or val == {}


def _diff_structured_records(
    predicted_output: Any,
    corrected_output: Any,
    *,
    output_schema: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    pred_records = _normalize_structured_records(predicted_output)
    corr_records = _normalize_structured_records(corrected_output)
    if pred_records == corr_records:
        return []

    field_roles = _extract_field_roles(output_schema)
    identifier_fields = [k for k, role in field_roles.items() if role == "identifier"]

    # Detect shared condition values appearing across >= 2 corrected records
    shared_condition_values: Counter[tuple[str, str]] = Counter()
    for rec in corr_records:
        for fname, fval in rec.items():
            if field_roles.get(fname) == "condition" and not _is_empty_val(fval):
                shared_condition_values[(fname, repr(fval))] += 1

    # Remove exact 1-to-1 record matches first
    unmatched_pred = list(range(len(pred_records)))
    unmatched_corr = list(range(len(corr_records)))
    for p_idx in list(unmatched_pred):
        for c_idx in list(unmatched_corr):
            if pred_records[p_idx] == corr_records[c_idx]:
                unmatched_pred.remove(p_idx)
                unmatched_corr.remove(c_idx)
                break

    # Greedy similarity pairing on remaining records
    candidate_pairs: list[tuple[float, int, int]] = []
    for p_idx in unmatched_pred:
        p_rec = pred_records[p_idx]
        for c_idx in unmatched_corr:
            c_rec = corr_records[c_idx]
            all_keys = set(p_rec) | set(c_rec)
            id_matches = sum(
                1
                for k in identifier_fields
                if not _is_empty_val(p_rec.get(k)) and p_rec.get(k) == c_rec.get(k)
            )
            id_conflicts = sum(
                1
                for k in identifier_fields
                if not _is_empty_val(p_rec.get(k))
                and not _is_empty_val(c_rec.get(k))
                and p_rec.get(k) != c_rec.get(k)
            )
            other_matches = sum(
                1
                for k in all_keys
                if k not in identifier_fields
                and not _is_empty_val(p_rec.get(k))
                and p_rec.get(k) == c_rec.get(k)
            )
            if id_matches > 0:
                score = 10.0 * id_matches + float(other_matches) - 0.5 * id_conflicts
            elif id_conflicts > 0:
                score = float(other_matches) if other_matches > 0 else -1.0
            else:
                if other_matches > 0:
                    score = float(other_matches)
                elif len(unmatched_pred) == 1 and len(unmatched_corr) == 1 and (
                    set(p_rec) & set(c_rec)
                ):
                    score = 0.25
                else:
                    score = -1.0
            if score > 0.0:
                candidate_pairs.append((score, -p_idx, -c_idx))

    candidate_pairs.sort(reverse=True)
    paired_pred: set[int] = set()
    paired_corr: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for _score, neg_p, neg_c in candidate_pairs:
        p_idx, c_idx = -neg_p, -neg_c
        if p_idx in paired_pred or c_idx in paired_corr:
            continue
        paired_pred.add(p_idx)
        paired_corr.add(c_idx)
        pairs.append((p_idx, c_idx))

    diffs: list[dict[str, Any]] = []
    for p_idx, c_idx in sorted(pairs):
        p_rec = pred_records[p_idx]
        c_rec = corr_records[c_idx]
        for fname in sorted(set(p_rec) | set(c_rec)):
            p_val = p_rec.get(fname)
            c_val = c_rec.get(fname)
            if p_val == c_val:
                continue
            role = field_roles.get(fname)
            if role == "condition":
                is_shared = (
                    not _is_empty_val(c_val)
                    and shared_condition_values[(fname, repr(c_val))] >= 2
                )
                err_type = "dropped_shared_context" if is_shared else "detached_field"
                diffs.append(
                    {
                        "error_type": err_type,
                        "field_role": "condition",
                        "label_type": fname,
                        "causal_stage": None,
                        "attribution_method": "rule_diff",
                        "is_omission": True,
                        "details": {"field": fname},
                    }
                )
            elif role == "identifier":
                diffs.append(
                    {
                        "error_type": "wrong_entity_attachment",
                        "field_role": "identifier",
                        "label_type": fname,
                        "causal_stage": None,
                        "attribution_method": "rule_diff",
                        "is_omission": False,
                        "details": {"field": fname},
                    }
                )
            else:
                effective_role = role or "value"
                if _is_empty_val(p_val) and not _is_empty_val(c_val):
                    diffs.append(
                        {
                            "error_type": "detached_field",
                            "field_role": effective_role,
                            "label_type": fname,
                            "causal_stage": None,
                            "attribution_method": "rule_diff",
                            "is_omission": True,
                            "details": {"field": fname},
                        }
                    )
                else:
                    diffs.append(
                        {
                            "error_type": "wrong_value_or_unit",
                            "field_role": effective_role,
                            "label_type": fname,
                            "causal_stage": None,
                            "attribution_method": "rule_diff",
                            "is_omission": False,
                            "details": {"field": fname},
                        }
                    )

    for c_idx in unmatched_corr:
        if c_idx not in paired_corr:
            diffs.append(
                {
                    "error_type": "missing_record",
                    "field_role": None,
                    "label_type": None,
                    "causal_stage": None,
                    "attribution_method": "rule_diff",
                    "is_omission": True,
                    "details": {"record_index": c_idx},
                }
            )

    for p_idx in unmatched_pred:
        if p_idx not in paired_pred:
            diffs.append(
                {
                    "error_type": "invented_record",
                    "field_role": None,
                    "label_type": None,
                    "causal_stage": None,
                    "attribution_method": "rule_diff",
                    "is_omission": False,
                    "details": {"record_index": p_idx},
                }
            )

    return diffs


def _diff_concept_linking(predicted_output: Any, corrected_output: Any) -> list[dict[str, Any]]:
    pred = predicted_output if isinstance(predicted_output, Mapping) else {}
    corr = corrected_output if isinstance(corrected_output, Mapping) else {}

    p_ids = sorted(
        {str(cid).strip() for cid in (pred.get("concept_ids") or []) if str(cid).strip()}
    )
    c_ids = sorted(
        {str(cid).strip() for cid in (corr.get("concept_ids") or []) if str(cid).strip()}
    )
    p_rel = str(pred.get("mapping_relation") or "exact")
    c_rel = str(corr.get("mapping_relation") or "exact")

    if p_ids == c_ids and p_rel == c_rel:
        return []

    label_type = c_ids[0] if c_ids else (p_ids[0] if p_ids else None)
    if c_rel == "unmapped_new_concept" or (not c_ids and p_ids):
        err_type = "out_of_ontology_new_concept"
        is_omission = False
    elif p_rel == "broader" or c_rel == "broader":
        err_type = "concept_too_general"
        is_omission = False
    elif p_rel == "narrower" or c_rel == "narrower":
        err_type = "concept_too_narrow"
        is_omission = False
    elif not p_ids and c_ids:
        err_type = "missing_synonym"
        is_omission = True
    else:
        err_type = "wrong_concept"
        is_omission = False

    return [
        {
            "error_type": err_type,
            "field_role": None,
            "label_type": label_type,
            "causal_stage": None,
            "attribution_method": "rule_diff",
            "is_omission": is_omission,
            "details": {"predicted_relation": p_rel, "corrected_relation": c_rel},
        }
    ]


MAX_LABEL_TYPE_LENGTH = 120


def _span_tuple(item: Mapping[str, Any]) -> tuple[int, int, str] | None:
    start: Any = None
    for key in ("start", "start_char", "start_offset"):
        if key in item and item[key] is not None:
            start = item[key]
            break
    end: Any = None
    for key in ("end", "end_char", "end_offset"):
        if key in item and item[key] is not None:
            end = item[key]
            break
    if (
        isinstance(start, bool)
        or isinstance(end, bool)
        or not isinstance(start, int)
        or not isinstance(end, int)
    ):
        return None
    label = str(
        item.get("label")
        or item.get("tag")
        or item.get("type")
        or item.get("target_version_id")
        or "span"
    )
    return (start, end, label)


def _extract_spans(output: Any) -> list[tuple[int, int, str]]:
    raw_list: Sequence[Any] = ()
    if isinstance(output, Mapping):
        if isinstance(output.get("entities"), list):
            raw_list = output["entities"]
        elif isinstance(output.get("spans"), list):
            raw_list = output["spans"]
        elif isinstance(output.get("span"), Mapping):
            raw_list = [output["span"]]
        elif _span_tuple(output) is not None:
            raw_list = [output]
    elif isinstance(output, list):
        raw_list = output

    spans: list[tuple[int, int, str]] = []
    for item in raw_list:
        if not isinstance(item, Mapping):
            continue
        parsed = _span_tuple(item)
        if parsed is not None:
            spans.append(parsed)
    return spans


def _diff_span_tuples(
    p_spans: Sequence[tuple[int, int, str]],
    c_spans: Sequence[tuple[int, int, str]],
) -> list[dict[str, Any]]:
    if sorted(p_spans) == sorted(c_spans):
        return []

    unmatched_p = list(p_spans)
    unmatched_c = list(c_spans)
    for span in list(unmatched_p):
        if span in unmatched_c:
            unmatched_p.remove(span)
            unmatched_c.remove(span)

    diffs: list[dict[str, Any]] = []
    paired_p: set[int] = set()
    paired_c: set[int] = set()
    for p_i, (ps, pe, pl) in enumerate(unmatched_p):
        for c_i, (cs, ce, cl) in enumerate(unmatched_c):
            if c_i in paired_c:
                continue
            if max(ps, cs) < min(pe, ce):
                paired_p.add(p_i)
                paired_c.add(c_i)
                err_type = "label_confusion" if (ps == cs and pe == ce) else "boundary_error"
                diffs.append(
                    {
                        "error_type": err_type,
                        "field_role": None,
                        "label_type": cl or pl,
                        "causal_stage": None,
                        "attribution_method": "rule_diff",
                        "is_omission": False,
                        "details": {},
                    }
                )
                break

    for c_i, (_cs, _ce, cl) in enumerate(unmatched_c):
        if c_i not in paired_c:
            diffs.append(
                {
                    "error_type": "missing_entity",
                    "field_role": None,
                    "label_type": cl,
                    "causal_stage": None,
                    "attribution_method": "rule_diff",
                    "is_omission": True,
                    "details": {},
                }
            )
    for p_i, (_ps, _pe, pl) in enumerate(unmatched_p):
        if p_i not in paired_p:
            diffs.append(
                {
                    "error_type": "false_positive",
                    "field_role": None,
                    "label_type": pl,
                    "causal_stage": None,
                    "attribution_method": "rule_diff",
                    "is_omission": False,
                    "details": {},
                }
            )
    return diffs


def _diff_spans(predicted_output: Any, corrected_output: Any) -> list[dict[str, Any]]:
    return _diff_span_tuples(
        _extract_spans(predicted_output),
        _extract_spans(corrected_output),
    )


def _extract_token_tags(output: Any) -> list[str] | None:
    if isinstance(output, Mapping):
        for key in ("labels", "tags"):
            raw = output.get(key)
            if isinstance(raw, list) and all(isinstance(item, str) for item in raw):
                return list(raw)
        raw_tokens = output.get("tokens")
        if (
            isinstance(raw_tokens, list)
            and raw_tokens
            and all(
                isinstance(item, Mapping)
                and _span_tuple(item) is None
                and (item.get("label") is not None or item.get("tag") is not None)
                for item in raw_tokens
            )
        ):
            return [
                str(item["label"] if item.get("label") is not None else item["tag"])
                for item in raw_tokens
            ]
        return None
    if isinstance(output, list) and output:
        if all(isinstance(item, str) for item in output):
            return list(output)
        if all(
            isinstance(item, Mapping)
            and _span_tuple(item) is None
            and (item.get("label") is not None or item.get("tag") is not None)
            for item in output
        ):
            return [
                str(item["label"] if item.get("label") is not None else item["tag"])
                for item in output
            ]
    return None


def _parse_bio_tag(tag: str) -> tuple[str | None, str]:
    clean = tag.strip()
    if not clean or clean == "O":
        return "O", ""
    if len(clean) >= 3 and clean[1] == "-" and clean[0] in {"B", "I", "E", "S", "L", "U"}:
        return clean[0], clean[2:]
    return None, clean


def _token_tags_to_spans(tags: Sequence[str]) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    active_start: int | None = None
    active_label: str | None = None

    def flush(end_idx: int) -> None:
        nonlocal active_start, active_label
        if active_start is not None and active_label is not None:
            spans.append((active_start, end_idx, active_label))
        active_start = None
        active_label = None

    for idx, raw_tag in enumerate(tags):
        prefix, label = _parse_bio_tag(raw_tag)
        if prefix == "O":
            flush(idx)
        elif prefix == "B":
            flush(idx)
            active_start = idx
            active_label = label
        elif prefix in {"S", "U"}:
            flush(idx)
            spans.append((idx, idx + 1, label))
        elif prefix == "I":
            if active_label != label:
                flush(idx)
                active_start = idx
                active_label = label
        elif prefix in {"E", "L"}:
            if active_label != label:
                flush(idx)
                active_start = idx
                active_label = label
            flush(idx + 1)
        else:
            flush(idx)
            spans.append((idx, idx + 1, label))

    flush(len(tags))
    return spans


def _diff_token_labeling(predicted_output: Any, corrected_output: Any) -> list[dict[str, Any]]:
    p_tags = _extract_token_tags(predicted_output)
    c_tags = _extract_token_tags(corrected_output)
    if (
        (p_tags is not None or c_tags is not None)
        and (p_tags is not None or predicted_output in (None, [], {}))
        and (c_tags is not None or corrected_output in (None, [], {}))
    ):
        pred_seq = p_tags or []
        corr_seq = c_tags or []
        if pred_seq == corr_seq:
            return []
        diffs = _diff_span_tuples(
            _token_tags_to_spans(pred_seq),
            _token_tags_to_spans(corr_seq),
        )
        if diffs:
            return diffs
        for idx in range(max(len(pred_seq), len(corr_seq))):
            p_tag = pred_seq[idx] if idx < len(pred_seq) else "O"
            c_tag = corr_seq[idx] if idx < len(corr_seq) else "O"
            if p_tag == c_tag:
                continue
            _, p_label = _parse_bio_tag(p_tag)
            _, c_label = _parse_bio_tag(c_tag)
            err_type = "boundary_error" if p_label == c_label else "label_confusion"
            return [
                {
                    "error_type": err_type,
                    "field_role": None,
                    "label_type": c_label or p_label or None,
                    "causal_stage": None,
                    "attribution_method": "rule_diff",
                    "is_omission": False,
                    "details": {},
                }
            ]
        return []
    return _diff_spans(predicted_output, corrected_output)


def _cap_diff_label_types(diffs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for entry in diffs:
        label_type = entry.get("label_type")
        if isinstance(label_type, str) and len(label_type) > MAX_LABEL_TYPE_LENGTH:
            entry["label_type"] = label_type[:MAX_LABEL_TYPE_LENGTH]
    return diffs


def diff_prediction_and_decision(
    task_kind: str,
    predicted_output: Any,
    corrected_output: Any,
    *,
    output_schema: dict | None = None,
) -> list[dict[str, Any]]:
    """Automatically diff predicted vs corrected task outputs into typed error records."""
    diffs: list[dict[str, Any]]
    if task_kind == "structured_record":
        diffs = _diff_structured_records(
            predicted_output,
            corrected_output,
            output_schema=output_schema,
        )
    elif task_kind == "concept_linking":
        diffs = _diff_concept_linking(predicted_output, corrected_output)
    elif task_kind in {"span_extraction", "span_labeling"}:
        diffs = _diff_spans(predicted_output, corrected_output)
    elif task_kind in {"token_labeling", "token_classification"}:
        diffs = _diff_token_labeling(predicted_output, corrected_output)
    elif (
        task_kind == "multilabel_classification"
        and isinstance(predicted_output, list)
        and isinstance(corrected_output, list)
    ):
        p_set = {str(x) for x in predicted_output}
        c_set = {str(x) for x in corrected_output}
        if p_set == c_set:
            diffs = []
        else:
            missed = sorted(c_set - p_set)
            extra = sorted(p_set - c_set)
            if missed and extra:
                diffs = [
                    {
                        "error_type": "label_confusion",
                        "field_role": None,
                        "label_type": missed[0],
                        "causal_stage": None,
                        "attribution_method": "rule_diff",
                        "is_omission": False,
                        "details": {},
                    }
                ]
            elif missed:
                diffs = [
                    {
                        "error_type": "missing_entity",
                        "field_role": None,
                        "label_type": missed[0],
                        "causal_stage": None,
                        "attribution_method": "rule_diff",
                        "is_omission": True,
                        "details": {},
                    }
                ]
            else:
                diffs = [
                    {
                        "error_type": "false_positive",
                        "field_role": None,
                        "label_type": extra[0],
                        "causal_stage": None,
                        "attribution_method": "rule_diff",
                        "is_omission": False,
                        "details": {},
                    }
                ]
    elif predicted_output == corrected_output:
        diffs = []
    else:
        label_val: str | None = None
        if isinstance(corrected_output, str):
            label_val = corrected_output
        elif isinstance(corrected_output, Mapping) and isinstance(
            corrected_output.get("label"), str
        ):
            label_val = corrected_output["label"]
        diffs = [
            {
                "error_type": "label_confusion",
                "field_role": None,
                "label_type": label_val,
                "causal_stage": None,
                "attribution_method": "rule_diff",
                "is_omission": False,
                "details": {},
            }
        ]
    return _cap_diff_label_types(diffs)
