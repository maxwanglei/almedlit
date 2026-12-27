from collections.abc import Mapping
from typing import Any

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from al_medlit.annotation.models import Annotation, AnnotationCorrection
from al_medlit.co_learning.error_guideline_learning.error_schema import (
    describe_taxonomy_error_type,
    diff_prediction_and_decision,
)
from al_medlit.co_learning.error_guideline_learning.guideline_writer import (
    draft_guideline_atom_from_pattern,
)
from al_medlit.co_learning.error_guideline_learning.models import (
    ErrorPattern,
    GuidelineAtom,
    MicroQuestionTemplate,
    TrainingAction,
)
from al_medlit.co_learning.error_guideline_learning.phenotyper import (
    describe_error_type,
    infer_error_type_from_correction,
)
from al_medlit.co_learning.error_guideline_learning.schemas import (
    ErrorPatternCreate,
    MicroQuestionTemplateCreate,
    TrainingActionCreate,
)
from al_medlit.core.database import begin_savepoint
from al_medlit.core.exceptions import ConflictError, ValidationError
from al_medlit.corpus.models import Document
from al_medlit.lineage.models import CorpusSnapshot, CorpusSnapshotDocument
from al_medlit.workflow import models as wf_models
from al_medlit.workflow.acquisition.pool_governance import protected_pool_splits
from al_medlit.workflow.acquisition.producers import _resolve_item_document_id
from al_medlit.workflow.services.holdout_queries import workflow_protected_document_exists
from al_medlit.workflow.services.holdouts import protected_dataset_item_ids


def create_error_pattern(db: Session, data: ErrorPatternCreate) -> ErrorPattern:
    existing_pattern = _find_matching_error_pattern(db, data)
    if existing_pattern is not None:
        return existing_pattern

    if data.status == "active" and _find_active_error_pattern(
        db,
        project_id=data.project_id,
        task_type=data.task_type,
        error_type=data.error_type,
        label_type=data.label_type,
        causal_stage=data.causal_stage,
        field_role=data.field_role,
    ) is not None:
        raise ConflictError("An active error pattern already exists for this scope")

    pattern = ErrorPattern(**data.model_dump())
    try:
        with begin_savepoint(db):
            db.add(pattern)
            db.flush()
    except IntegrityError:
        existing_pattern = _find_matching_error_pattern(db, data)
        if existing_pattern is not None:
            return existing_pattern
        if data.status == "active" and _find_active_error_pattern(
            db,
            project_id=data.project_id,
            task_type=data.task_type,
            error_type=data.error_type,
            label_type=data.label_type,
            causal_stage=data.causal_stage,
            field_role=data.field_role,
        ) is not None:
            raise ConflictError("An active error pattern already exists for this scope") from None
        raise
    db.commit()
    db.refresh(pattern)
    return pattern


def _apply_pagination(query, *, limit: int, offset: int):
    safe_offset = max(offset, 0)
    safe_limit = min(max(limit, 1), 500)
    return query.offset(safe_offset).limit(safe_limit)


def list_error_patterns(
    db: Session,
    project_id: int,
    status: str | None = None,
    *,
    limit: int = 100,
    offset: int = 0,
) -> list[ErrorPattern]:
    query = db.query(ErrorPattern).filter(ErrorPattern.project_id == project_id)
    if status:
        query = query.filter(ErrorPattern.status == status)
    return _apply_pagination(
        query.order_by(ErrorPattern.updated_at.desc(), ErrorPattern.id.desc()),
        limit=limit,
        offset=offset,
    ).all()


def _assert_document_not_holdout_protected(
    db: Session,
    *,
    project_id: int,
    document_id: int,
) -> None:
    has_test_snapshot = (
        db.query(CorpusSnapshotDocument.id)
        .join(CorpusSnapshot, CorpusSnapshot.id == CorpusSnapshotDocument.snapshot_id)
        .filter(
            CorpusSnapshot.project_id == project_id,
            CorpusSnapshotDocument.document_id == document_id,
            CorpusSnapshotDocument.split == "test",
        )
        .first()
        is not None
    )
    if has_test_snapshot:
        raise ValidationError(
            "Corrections on holdout test split documents cannot update co-learning patterns"
        )

    has_protected_identity = (
        db.query(Document.id)
        .filter(
            Document.project_id == project_id,
            Document.id == document_id,
            workflow_protected_document_exists(db, Document),
        )
        .first()
        is not None
    )
    if has_protected_identity:
        raise ValidationError(
            "Corrections on protected holdout documents cannot update co-learning patterns"
        )


def upsert_pattern_from_correction(
    db: Session,
    correction: AnnotationCorrection,
    *,
    commit: bool = True,
) -> ErrorPattern:
    """Create or increment an ErrorPattern from an AnnotationCorrection.

    This is the first production hook: every adjudication/correction can feed the
    error-guideline learning loop.
    """
    _assert_document_not_holdout_protected(
        db,
        project_id=correction.project_id,
        document_id=correction.document_id,
    )

    original = (
        db.get(Annotation, correction.original_annotation_id)
        if correction.original_annotation_id else None
    )
    corrected = (
        db.get(Annotation, correction.corrected_annotation_id)
        if correction.corrected_annotation_id
        else None
    )

    source_annotation = corrected or original
    task_type = source_annotation.annotation_type if source_annotation else "unknown"
    label_type = source_annotation.label if source_annotation else None
    original_offsets = (
        (original.start_offset, original.end_offset)
        if original is not None
        and (original.start_offset is not None or original.end_offset is not None)
        else None
    )
    corrected_offsets = (
        (corrected.start_offset, corrected.end_offset)
        if corrected is not None
        and (corrected.start_offset is not None or corrected.end_offset is not None)
        else None
    )
    original_endpoints = (
        (original.head_annotation_id, original.tail_annotation_id)
        if original is not None and original.annotation_type == "relation"
        else None
    )
    corrected_endpoints = (
        (corrected.head_annotation_id, corrected.tail_annotation_id)
        if corrected is not None and corrected.annotation_type == "relation"
        else None
    )
    evidence_changed = bool(
        original is not None
        and corrected is not None
        and (original.evidence or {}) != (corrected.evidence or {})
    )
    error_type = correction.error_type or infer_error_type_from_correction(
        original_span=original.text_span if original else None,
        corrected_span=corrected.text_span if corrected else None,
        original_label=original.label if original else None,
        corrected_label=corrected.label if corrected else None,
        evidence_changed=evidence_changed,
        original_offsets=original_offsets,
        corrected_offsets=corrected_offsets,
        original_type=original.annotation_type if original else None,
        corrected_type=corrected.annotation_type if corrected else None,
        original_relation_endpoints=original_endpoints,
        corrected_relation_endpoints=corrected_endpoints,
        original_attributes=original.attributes if original else None,
        corrected_attributes=corrected.attributes if corrected else None,
        original_present=original is not None,
        corrected_present=corrected is not None,
    )

    pattern = _find_active_error_pattern(
        db,
        project_id=correction.project_id,
        task_type=task_type,
        error_type=error_type,
        label_type=label_type,
        for_update=True,
    )

    if pattern:
        if _append_correction_example(pattern, correction) and _has_accepted_repair(
            db, pattern.id
        ):
            pattern.repeat_count_after_repair = int(pattern.repeat_count_after_repair or 0) + 1
    else:
        pattern = ErrorPattern(
            project_id=correction.project_id,
            task_type=task_type,
            error_type=error_type,
            label_type=label_type,
            description=describe_error_type(error_type),
            example_count=1,
            severity=correction.severity,
            detected_from=correction.correction_source,
            example_ids=[{"correction_id": correction.id, "document_id": correction.document_id}],
        )
        try:
            with begin_savepoint(db):
                db.add(pattern)
                db.flush()
        except IntegrityError:
            pattern = _find_active_error_pattern(
                db,
                project_id=correction.project_id,
                task_type=task_type,
                error_type=error_type,
                label_type=label_type,
                for_update=True,
            )
            if pattern is None:
                raise
            if _append_correction_example(pattern, correction) and _has_accepted_repair(
                db, pattern.id
            ):
                pattern.repeat_count_after_repair = (
                    int(pattern.repeat_count_after_repair or 0) + 1
                )

    if commit:
        db.commit()
        db.refresh(pattern)
    else:
        db.flush()
    return pattern


def _has_accepted_repair(db: Session, pattern_id: int) -> bool:
    has_atom = (
        db.query(GuidelineAtom.id)
        .filter(
            GuidelineAtom.error_pattern_id == pattern_id,
            GuidelineAtom.status == "accepted",
        )
        .first()
        is not None
    )
    if has_atom:
        return True
    return (
        db.query(TrainingAction.id)
        .filter(
            TrainingAction.error_pattern_id == pattern_id,
            TrainingAction.status.in_(("completed", "applied")),
        )
        .first()
        is not None
    )


def _is_round_item_holdout_or_protected(
    db: Session,
    *,
    project_id: int,
    dataset_item: wf_models.DatasetItem,
    task_version_id: int,
) -> bool:
    if dataset_item.id in protected_dataset_item_ids(db, [dataset_item], task_version_id):
        return True

    for split_map in (
        db.query(wf_models.SplitMap)
        .filter(
            wf_models.SplitMap.project_id == project_id,
            wf_models.SplitMap.dataset_version_id == dataset_item.dataset_version_id,
        )
        .all()
    ):
        assigned = (split_map.assignments or {}).get(dataset_item.stable_key)
        if assigned in (protected_pool_splits(split_map) | {"test", "check", "reserve"}):
            return True

    doc_id = _resolve_item_document_id(dataset_item)
    if doc_id is not None:
        try:
            _assert_document_not_holdout_protected(
                db,
                project_id=project_id,
                document_id=doc_id,
            )
        except ValidationError:
            return True
    return False


def _resolve_reference_candidate_for_decision(
    db: Session,
    *,
    decision: wf_models.RoundAnnotationDecision,
    round_item: wf_models.RoundItem,
    annotation_round: wf_models.AnnotationRound,
) -> wf_models.FeedbackCandidate | None:
    linked_fb_dec = (
        db.query(wf_models.FeedbackDecision)
        .filter(
            wf_models.FeedbackDecision.project_id == decision.project_id,
            wf_models.FeedbackDecision.round_annotation_decision_id == decision.id,
        )
        .first()
    )
    if linked_fb_dec is not None:
        exposure = db.get(wf_models.FeedbackExposure, linked_fb_dec.feedback_exposure_id)
        if exposure is not None:
            cand = db.get(wf_models.FeedbackCandidate, exposure.feedback_candidate_id)
            if (
                cand is not None
                and cand.project_id == decision.project_id
                and not cand.output_is_placeholder
            ):
                return cand

    if annotation_round.feedback_set_version_id is None:
        return None
    candidates = (
        db.query(wf_models.FeedbackCandidate)
        .filter(
            wf_models.FeedbackCandidate.project_id == decision.project_id,
            wf_models.FeedbackCandidate.feedback_set_version_id
            == annotation_round.feedback_set_version_id,
            wf_models.FeedbackCandidate.dataset_item_id == round_item.dataset_item_id,
        )
        .order_by(wf_models.FeedbackCandidate.id)
        .all()
    )
    # Placeholders are not predictions, so they cannot be the reference for an error.
    candidates = [cand for cand in candidates if not cand.output_is_placeholder]
    for cand in candidates:
        if cand.candidate_key == "primary":
            return cand
    return candidates[0] if candidates else None


def _extract_error_entries_for_round_decision(
    *,
    task: wf_models.TaskVersion,
    decision: wf_models.RoundAnnotationDecision,
    candidate: wf_models.FeedbackCandidate | None,
) -> list[dict[str, Any]]:
    tags = decision.error_tags if isinstance(decision.error_tags, Mapping) else {}
    default_stage = tags.get("causal_stage", tags.get("attribution"))
    clean_default_stage = (
        default_stage.strip()
        if isinstance(default_stage, str) and default_stage.strip()
        else None
    )
    default_role = tags.get("field_role")
    clean_default_role = (
        default_role.strip()
        if isinstance(default_role, str) and default_role.strip()
        else None
    )
    default_label = tags.get("label_type")
    clean_default_label = (
        default_label.strip()
        if isinstance(default_label, str) and default_label.strip()
        else None
    )
    default_severity = (
        tags["severity"].strip()
        if isinstance(tags.get("severity"), str) and tags["severity"].strip()
        else "medium"
    )
    default_method = (
        tags["attribution_method"].strip()
        if isinstance(tags.get("attribution_method"), str) and tags["attribution_method"].strip()
        else ("human_tagged" if tags else "rule_diff")
    )

    explicit_entries: list[dict[str, Any]] = []
    if isinstance(tags.get("errors"), list):
        for raw_err in tags["errors"]:
            if isinstance(raw_err, Mapping) and isinstance(raw_err.get("error_type"), str):
                et = raw_err["error_type"].strip()
                if not et:
                    continue
                st = raw_err.get("causal_stage", raw_err.get("attribution", clean_default_stage))
                fr = raw_err.get("field_role", clean_default_role)
                lt = raw_err.get("label_type", clean_default_label)
                sev = raw_err.get("severity", default_severity)
                meth = raw_err.get("attribution_method", "human_tagged")
                explicit_entries.append(
                    {
                        "error_type": et,
                        "causal_stage": st.strip() if isinstance(st, str) and st.strip() else None,
                        "field_role": fr.strip() if isinstance(fr, str) and fr.strip() else None,
                        "label_type": lt.strip() if isinstance(lt, str) and lt.strip() else None,
                        "severity": (
                            sev.strip() if isinstance(sev, str) and sev.strip() else "medium"
                        ),
                        "attribution_method": (
                            meth.strip()
                            if isinstance(meth, str) and meth.strip()
                            else "human_tagged"
                        ),
                    }
                )
    elif isinstance(tags.get("error_types"), list):
        for raw_et in tags["error_types"]:
            if isinstance(raw_et, str) and raw_et.strip():
                explicit_entries.append(
                    {
                        "error_type": raw_et.strip(),
                        "causal_stage": clean_default_stage,
                        "field_role": clean_default_role,
                        "label_type": clean_default_label,
                        "severity": default_severity,
                        "attribution_method": "human_tagged",
                    }
                )
    elif isinstance(tags.get("error_type"), str) and tags["error_type"].strip():
        explicit_entries.append(
            {
                "error_type": tags["error_type"].strip(),
                "causal_stage": clean_default_stage,
                "field_role": clean_default_role,
                "label_type": clean_default_label,
                "severity": default_severity,
                "attribution_method": "human_tagged",
            }
        )

    if explicit_entries:
        return explicit_entries

    if candidate is None:
        return []

    diffed = diff_prediction_and_decision(
        task.task_kind,
        candidate.output,
        decision.output,
        output_schema=task.output_schema if isinstance(task.output_schema, dict) else None,
    )
    resolved: list[dict[str, Any]] = []
    for entry in diffed:
        resolved.append(
            {
                "error_type": entry["error_type"],
                "causal_stage": clean_default_stage or entry.get("causal_stage"),
                "field_role": entry.get("field_role") or clean_default_role,
                "label_type": entry.get("label_type") or clean_default_label,
                "severity": default_severity,
                "attribution_method": (
                    default_method
                    if clean_default_stage is not None
                    else entry.get("attribution_method", "rule_diff")
                ),
            }
        )
    return resolved


def _append_decision_example(
    pattern: ErrorPattern,
    *,
    decision: wf_models.RoundAnnotationDecision,
    round_item: wf_models.RoundItem,
    dataset_item: wf_models.DatasetItem,
) -> bool:
    example_ids = list(pattern.example_ids or [])
    if any(
        isinstance(ex, Mapping) and ex.get("decision_id") == decision.id
        for ex in example_ids
    ):
        return False
    example_ids.append(
        {
            "decision_id": decision.id,
            "round_item_id": round_item.id,
            "dataset_item_id": dataset_item.id,
            "stable_key": dataset_item.stable_key,
        }
    )
    pattern.example_count = int(pattern.example_count or 0) + 1
    pattern.example_ids = example_ids
    return True


def upsert_patterns_from_round_decision(
    db: Session,
    decision: wf_models.RoundAnnotationDecision,
    *,
    commit: bool = True,
) -> list[ErrorPattern]:
    """Record or increment stage-aware ErrorPatterns from a RoundAnnotationDecision.

    Strictly skips any holdout, protected, check, or reserve dataset items.
    """
    round_item = db.get(wf_models.RoundItem, decision.round_item_id)
    if round_item is None or round_item.project_id != decision.project_id:
        return []
    annotation_round = db.get(wf_models.AnnotationRound, round_item.annotation_round_id)
    if annotation_round is None or annotation_round.project_id != decision.project_id:
        return []
    dataset_item = db.get(wf_models.DatasetItem, round_item.dataset_item_id)
    if dataset_item is None or dataset_item.project_id != decision.project_id:
        return []
    task = db.get(wf_models.TaskVersion, annotation_round.task_version_id)
    if task is None or task.project_id != decision.project_id:
        return []

    if _is_round_item_holdout_or_protected(
        db,
        project_id=decision.project_id,
        dataset_item=dataset_item,
        task_version_id=task.id,
    ):
        return []

    candidate = _resolve_reference_candidate_for_decision(
        db,
        decision=decision,
        round_item=round_item,
        annotation_round=annotation_round,
    )
    entries = _extract_error_entries_for_round_decision(
        task=task,
        decision=decision,
        candidate=candidate,
    )
    if not entries:
        return []

    deduped_entries: dict[tuple[str, str | None, str | None, str | None], dict[str, Any]] = {}
    for entry in entries:
        scope_key = (
            entry["error_type"],
            entry["label_type"],
            entry["causal_stage"],
            entry["field_role"],
        )
        deduped_entries.setdefault(scope_key, entry)

    upserted: list[ErrorPattern] = []
    task_type = task.task_kind
    for entry in deduped_entries.values():
        pattern = _find_active_error_pattern(
            db,
            project_id=decision.project_id,
            task_type=task_type,
            error_type=entry["error_type"],
            label_type=entry["label_type"],
            causal_stage=entry["causal_stage"],
            field_role=entry["field_role"],
            for_update=True,
        )
        if pattern is not None:
            added = _append_decision_example(
                pattern,
                decision=decision,
                round_item=round_item,
                dataset_item=dataset_item,
            )
            if added and _has_accepted_repair(db, pattern.id):
                pattern.repeat_count_after_repair = (
                    int(pattern.repeat_count_after_repair or 0) + 1
                )
        else:
            pattern = ErrorPattern(
                project_id=decision.project_id,
                task_type=task_type,
                error_type=entry["error_type"],
                label_type=entry["label_type"],
                causal_stage=entry["causal_stage"],
                field_role=entry["field_role"],
                attribution_method=entry["attribution_method"],
                repeat_count_after_repair=0,
                description=describe_taxonomy_error_type(entry["error_type"]),
                example_count=1,
                severity=entry["severity"],
                detected_from=f"round_{decision.decision_kind}",
                example_ids=[
                    {
                        "decision_id": decision.id,
                        "round_item_id": round_item.id,
                        "dataset_item_id": dataset_item.id,
                        "stable_key": dataset_item.stable_key,
                    }
                ],
            )
            try:
                with begin_savepoint(db):
                    db.add(pattern)
                    db.flush()
            except IntegrityError:
                pattern = _find_active_error_pattern(
                    db,
                    project_id=decision.project_id,
                    task_type=task_type,
                    error_type=entry["error_type"],
                    label_type=entry["label_type"],
                    causal_stage=entry["causal_stage"],
                    field_role=entry["field_role"],
                    for_update=True,
                )
                if pattern is None:
                    raise
                added = _append_decision_example(
                    pattern,
                    decision=decision,
                    round_item=round_item,
                    dataset_item=dataset_item,
                )
                if added and _has_accepted_repair(db, pattern.id):
                    pattern.repeat_count_after_repair = (
                        int(pattern.repeat_count_after_repair or 0) + 1
                    )
        upserted.append(pattern)

    if commit:
        db.commit()
        for pattern in upserted:
            db.refresh(pattern)
    else:
        db.flush()
    return upserted


def _find_active_error_pattern(
    db: Session,
    *,
    project_id: int,
    task_type: str,
    error_type: str,
    label_type: str | None,
    causal_stage: str | None = None,
    field_role: str | None = None,
    for_update: bool = False,
) -> ErrorPattern | None:
    query = db.query(ErrorPattern).filter(
        ErrorPattern.project_id == project_id,
        ErrorPattern.task_type == task_type,
        ErrorPattern.error_type == error_type,
        ErrorPattern.status == "active",
    )
    query = _filter_optional_value(query, ErrorPattern.label_type, label_type)
    query = _filter_optional_value(query, ErrorPattern.causal_stage, causal_stage)
    query = _filter_optional_value(query, ErrorPattern.field_role, field_role)
    if for_update:
        query = query.populate_existing().with_for_update()
    return query.one_or_none()


def _append_correction_example(
    pattern: ErrorPattern,
    correction: AnnotationCorrection,
) -> bool:
    example_ids = list(pattern.example_ids or [])
    if any(
        isinstance(example, dict) and example.get("correction_id") == correction.id
        for example in example_ids
    ):
        return False
    example_ids.append(
        {"correction_id": correction.id, "document_id": correction.document_id}
    )
    pattern.example_count += 1
    pattern.example_ids = example_ids
    return True


def draft_guideline_atom(
    db: Session,
    pattern_id: int,
    manager_id: str | None = None,
    rule_text_override: str | None = None,
) -> GuidelineAtom:
    normalized_override: str | None = None
    if rule_text_override is not None:
        normalized_override = rule_text_override.strip()
        if not normalized_override:
            raise ValidationError("rule_text_override must not be blank")
        if len(normalized_override) > 10_000:
            raise ValidationError("rule_text_override must be at most 10000 characters")

    pattern = db.get(ErrorPattern, pattern_id)
    if pattern is None:
        raise ValueError("ErrorPattern not found")

    rule_text, rationale = draft_guideline_atom_from_pattern(pattern)
    if normalized_override is not None:
        rule_text = normalized_override

    existing_atom = (
        db.query(GuidelineAtom)
        .filter(
            GuidelineAtom.project_id == pattern.project_id,
            GuidelineAtom.error_pattern_id == pattern.id,
            GuidelineAtom.task_type == pattern.task_type,
            GuidelineAtom.error_type == pattern.error_type,
            GuidelineAtom.rule_text == rule_text,
            GuidelineAtom.status.in_(("pending", "accepted")),
        )
        .order_by(GuidelineAtom.created_at.desc())
        .first()
    )
    if existing_atom is not None:
        return existing_atom

    atom = GuidelineAtom(
        project_id=pattern.project_id,
        error_pattern_id=pattern.id,
        task_type=pattern.task_type,
        error_type=pattern.error_type,
        rule_text=rule_text,
        rationale=rationale,
        positive_examples=[],
        negative_examples=pattern.example_ids or [],
        applies_to=[
            "guideline",
            "annotation_ui_hint",
            "llm_prompt",
            "active_learning",
            "training",
            "calibration",
        ],
        status="pending",
        approved_by=None,
    )
    db.add(atom)
    db.commit()
    db.refresh(atom)
    return atom


def approve_guideline_atom(db: Session, atom_id: int, approved_by: str) -> GuidelineAtom:
    atom = (
        db.query(GuidelineAtom).filter(GuidelineAtom.id == atom_id)
        .populate_existing().with_for_update().first()
    )
    if atom is None:
        raise ValueError("GuidelineAtom not found")

    if atom.status == "rejected":
        raise ConflictError("Rejected guideline atoms cannot be approved")
    if atom.status != "accepted":
        atom.status = "accepted"
        atom.approved_by = approved_by

    # When a guideline atom is accepted, create a default micro-question and training action.
    _ensure_default_micro_question_template(db, atom)
    _ensure_default_training_action(db, atom)

    db.commit()
    db.refresh(atom)
    return atom


def reject_guideline_atom(db: Session, atom_id: int) -> GuidelineAtom:
    atom = (
        db.query(GuidelineAtom)
        .filter(GuidelineAtom.id == atom_id)
        .populate_existing()
        .with_for_update()
        .first()
    )
    if atom is None:
        raise ValueError("GuidelineAtom not found")

    if atom.status == "accepted":
        raise ConflictError("Accepted guideline atoms cannot be rejected")
    if atom.status != "rejected":
        atom.status = "rejected"

    db.commit()
    db.refresh(atom)
    return atom


def list_guideline_atoms(
    db: Session,
    project_id: int,
    status: str | None = None,
    *,
    limit: int = 100,
    offset: int = 0,
) -> list[GuidelineAtom]:
    query = db.query(GuidelineAtom).filter(GuidelineAtom.project_id == project_id)
    if status:
        query = query.filter(GuidelineAtom.status == status)
    return _apply_pagination(
        query.order_by(GuidelineAtom.updated_at.desc(), GuidelineAtom.id.desc()),
        limit=limit,
        offset=offset,
    ).all()


def create_training_action(db: Session, data: TrainingActionCreate) -> TrainingAction:
    existing_action = _find_matching_training_action(db, data)
    if existing_action is not None:
        return existing_action

    action = TrainingAction(**data.model_dump())
    db.add(action)
    db.commit()
    db.refresh(action)
    return action


def list_training_actions(
    db: Session,
    project_id: int,
    *,
    limit: int = 100,
    offset: int = 0,
) -> list[TrainingAction]:
    query = (
        db.query(TrainingAction)
        .filter(TrainingAction.project_id == project_id)
        .order_by(TrainingAction.created_at.desc(), TrainingAction.id.desc())
    )
    return _apply_pagination(query, limit=limit, offset=offset).all()


def create_micro_question_template(
    db: Session,
    data: MicroQuestionTemplateCreate,
) -> MicroQuestionTemplate:
    existing_template = _find_matching_micro_question_template(db, data)
    if existing_template is not None:
        return existing_template

    template = MicroQuestionTemplate(**data.model_dump())
    db.add(template)
    db.commit()
    db.refresh(template)
    return template


def list_micro_question_templates(
    db: Session,
    project_id: int | None = None,
    *,
    limit: int = 100,
    offset: int = 0,
) -> list[MicroQuestionTemplate]:
    query = db.query(MicroQuestionTemplate)
    if project_id is not None:
        query = query.filter(
            (MicroQuestionTemplate.project_id == project_id)
            | (MicroQuestionTemplate.project_id.is_(None))
        )
    else:
        query = query.filter(MicroQuestionTemplate.project_id.is_(None))
    return _apply_pagination(
        query.order_by(MicroQuestionTemplate.created_at.desc(), MicroQuestionTemplate.id.desc()),
        limit=limit,
        offset=offset,
    ).all()


def _default_question_for_error(error_type: str | None) -> str:
    if error_type == "boundary_error":
        return "What is the correct span boundary?"
    if error_type == "ontology_error":
        return "Which normalized concept is correct?"
    if error_type == "role_confusion":
        return "What role does this mention play in the study context?"
    if error_type == "evidence_error":
        return "Does the evidence span directly support this annotation?"
    return "How should this recurring annotation case be handled?"


def _training_action_for_error(error_type: str | None) -> str:
    if error_type == "boundary_error":
        return "add_boundary_hard_examples"
    if error_type == "ontology_error":
        return "improve_normalization_examples"
    if error_type == "role_confusion":
        return "train_role_classifier"
    if error_type == "evidence_error":
        return "train_evidence_verifier"
    return "add_hard_examples"


def _target_model_for_task(task_type: str, error_type: str | None) -> str:
    if error_type == "evidence_error":
        return "evidence_verifier"
    if error_type == "ontology_error":
        return "ontology_linker"
    if error_type == "role_confusion":
        return "role_classifier"
    if task_type == "entity":
        return "bert_ner"
    return f"{task_type}_model"


def _ensure_default_micro_question_template(
    db: Session,
    atom: GuidelineAtom,
) -> MicroQuestionTemplate:
    error_type = atom.error_type or "guideline_ambiguity"
    question_text = _default_question_for_error(atom.error_type)

    existing_template = (
        db.query(MicroQuestionTemplate)
        .filter(
            MicroQuestionTemplate.guideline_atom_id == atom.id,
            MicroQuestionTemplate.error_type == error_type,
            MicroQuestionTemplate.target_annotation_type == atom.task_type,
            MicroQuestionTemplate.question_text == question_text,
        )
        .first()
    )
    if existing_template is not None:
        return existing_template

    template = MicroQuestionTemplate(
        project_id=atom.project_id,
        guideline_atom_id=atom.id,
        error_type=error_type,
        target_annotation_type=atom.task_type,
        question_text=question_text,
        answer_options=["Yes", "No", "Unsure"] if error_type == "evidence_error" else [],
        status="active" if error_type == "evidence_error" else "draft",
    )
    db.add(template)
    return template


def _ensure_default_training_action(db: Session, atom: GuidelineAtom) -> TrainingAction:
    action_type = _training_action_for_error(atom.error_type)
    target_model = _target_model_for_task(atom.task_type, atom.error_type)

    existing_action = (
        db.query(TrainingAction)
        .filter(
            TrainingAction.guideline_atom_id == atom.id,
            TrainingAction.error_pattern_id == atom.error_pattern_id,
            TrainingAction.action_type == action_type,
            TrainingAction.target_model == target_model,
        )
        .first()
    )
    if existing_action is not None:
        return existing_action

    action = TrainingAction(
        project_id=atom.project_id,
        error_pattern_id=atom.error_pattern_id,
        guideline_atom_id=atom.id,
        action_type=action_type,
        target_model=target_model,
        example_ids=atom.negative_examples or [],
        priority="medium",
        status="planned",
        notes="Automatically planned after guideline atom approval.",
    )
    db.add(action)
    return action


def _find_matching_error_pattern(
    db: Session,
    data: ErrorPatternCreate,
) -> ErrorPattern | None:
    query = (
        db.query(ErrorPattern)
        .filter(
            ErrorPattern.project_id == data.project_id,
            ErrorPattern.task_type == data.task_type,
            ErrorPattern.error_type == data.error_type,
            ErrorPattern.status == data.status,
        )
        .order_by(ErrorPattern.created_at.desc())
    )
    query = _filter_optional_value(query, ErrorPattern.label_type, data.label_type)
    query = _filter_optional_value(query, ErrorPattern.causal_stage, data.causal_stage)
    query = _filter_optional_value(query, ErrorPattern.field_role, data.field_role)

    for pattern in query.all():
        if (
            pattern.description == data.description
            and pattern.example_count == data.example_count
            and pattern.severity == data.severity
            and pattern.detected_from == data.detected_from
            and pattern.attribution_method == data.attribution_method
            and pattern.repeat_count_after_repair == data.repeat_count_after_repair
            and pattern.example_ids == data.example_ids
            and pattern.metadata_ == data.metadata_
        ):
            return pattern

    return None


def _find_matching_training_action(
    db: Session,
    data: TrainingActionCreate,
) -> TrainingAction | None:
    query = (
        db.query(TrainingAction)
        .filter(
            TrainingAction.project_id == data.project_id,
            TrainingAction.action_type == data.action_type,
            TrainingAction.target_model == data.target_model,
            TrainingAction.priority == data.priority,
            TrainingAction.status == data.status,
        )
        .order_by(TrainingAction.created_at.desc())
    )
    query = _filter_optional_value(
        query, TrainingAction.error_pattern_id, data.error_pattern_id
    )
    query = _filter_optional_value(
        query, TrainingAction.guideline_atom_id, data.guideline_atom_id
    )

    for action in query.all():
        if action.example_ids == data.example_ids and action.notes == data.notes:
            return action

    return None


def _find_matching_micro_question_template(
    db: Session,
    data: MicroQuestionTemplateCreate,
) -> MicroQuestionTemplate | None:
    query = (
        db.query(MicroQuestionTemplate)
        .filter(
            MicroQuestionTemplate.error_type == data.error_type,
            MicroQuestionTemplate.target_annotation_type == data.target_annotation_type,
            MicroQuestionTemplate.question_text == data.question_text,
            MicroQuestionTemplate.status == data.status,
        )
        .order_by(MicroQuestionTemplate.created_at.desc())
    )
    query = _filter_optional_value(
        query, MicroQuestionTemplate.project_id, data.project_id
    )
    query = _filter_optional_value(
        query, MicroQuestionTemplate.guideline_atom_id, data.guideline_atom_id
    )

    for template in query.all():
        if template.answer_options == data.answer_options:
            return template

    return None


def _filter_optional_value(query, column, value):
    if value is None:
        return query.filter(column.is_(None))
    return query.filter(column == value)
