from collections.abc import Collection

from sqlalchemy import or_
from sqlalchemy.orm import Session, joinedload, selectinload

from al_medlit.annotation import types as annotation_types
from al_medlit.annotation.models import Annotation, AnnotationCorrection
from al_medlit.annotation.schemas import (
    AnnotationCorrectionCreate,
    AnnotationCreate,
    AnnotationUpdate,
)
from al_medlit.auth.models import User
from al_medlit.auth.tenancy import (
    annotation_reference_access_clause,
    resource_access_clause,
)
from al_medlit.core.database import begin_savepoint
from al_medlit.core.events import event_bus
from al_medlit.core.exceptions import ConflictError, ForbiddenError, ValidationError
from al_medlit.corpus.models import Document, DocumentSection, DocumentStructureVersion
from al_medlit.evidence.models import EvidenceBlockAnnotation
from al_medlit.guideline.models import GuidelineVersion
from al_medlit.project.models import Project, ProjectTask, TaskAssignment
from al_medlit.submission.models import AnnotationSubmission

_FINALIZED_ASSIGNMENT_STATUSES = (
    "submitted",
    "adjudication_ready",
    "adjudicated",
    "completed",
)


class AnnotationInUseError(ConflictError):
    pass


def _validate_annotation_shape(values: dict) -> None:
    annotation_types.validate_create(values)


def _validate_relation_targets(
    db: Session,
    values: dict,
    *,
    self_id: int | None = None,
    prelocked_targets: dict[int, Annotation] | None = None,
) -> None:
    target_fields = ("head_annotation_id", "tail_annotation_id")
    target_ids = {
        field: values.get(field)
        for field in target_fields
        if values.get(field) is not None
    }
    if not target_ids:
        return

    if self_id is not None:
        self_referencing = sorted(
            field for field, target_id in target_ids.items() if target_id == self_id
        )
        if self_referencing:
            raise annotation_types.AnnotationValidationError(
                "Annotation cannot reference itself: "
                f"{', '.join(self_referencing)}"
            )

    if prelocked_targets is not None:
        targets = {
            field: prelocked_targets.get(annotation_id)
            for field, annotation_id in target_ids.items()
        }
    else:
        locked_targets = {
            annotation.id: annotation
            for annotation in (
                db.query(Annotation)
                .filter(Annotation.id.in_(sorted(set(target_ids.values()))))
                .order_by(Annotation.id)
                .populate_existing()
                .with_for_update()
                .all()
            )
        }
        targets = {
            field: locked_targets.get(annotation_id)
            for field, annotation_id in target_ids.items()
        }
    missing = [field for field, target in targets.items() if target is None]
    if missing:
        missing_list = ", ".join(sorted(missing))
        raise annotation_types.AnnotationValidationError(
            f"Referenced annotations not found: {missing_list}"
        )

    non_span = sorted(
        field
        for field, target in targets.items()
        if target is not None
        and not getattr(
            annotation_types.REGISTRY.get(target.annotation_type),
            "relation_endpoint_allowed",
            False,
        )
    )
    if non_span:
        raise annotation_types.AnnotationValidationError(
            "Relation head/tail must reference span annotations "
            f"(types with offsets): {', '.join(non_span)}"
        )

    project_id = values.get("project_id")
    document_id = values.get("document_id")
    mismatched = [
        field
        for field, target in targets.items()
        if target is not None
        and (target.project_id != project_id or target.document_id != document_id)
    ]
    if mismatched:
        mismatched_list = ", ".join(sorted(mismatched))
        raise annotation_types.AnnotationValidationError(
            "Referenced annotations must belong to the same project and document: "
            f"{mismatched_list}"
        )
    if any(
        target is not None
        and target.source == "human"
        and target.status != "gold"
        and target.annotator_user_id != values.get("annotator_user_id")
        for target in targets.values()
    ):
        raise annotation_types.AnnotationValidationError(
            "Referenced annotations must belong to the same annotator"
        )
    version_mismatched = [
        field
        for field, target in targets.items()
        if target is not None
        and (
            target.structure_version_id != values.get("structure_version_id")
            or target.guideline_version_id != values.get("guideline_version_id")
        )
    ]
    if version_mismatched:
        raise annotation_types.AnnotationValidationError(
            "Referenced annotations must belong to the same structure and guideline "
            f"round: {', '.join(sorted(version_mismatched))}"
        )


def _validate_relation_uniqueness(
    db: Session, values: dict, *, self_id: int | None = None
) -> None:
    head_id = values.get("head_annotation_id")
    tail_id = values.get("tail_annotation_id")
    if head_id is None or tail_id is None:
        return

    query = db.query(Annotation.id).filter(
        Annotation.project_id == values["project_id"],
        Annotation.document_id == values["document_id"],
        Annotation.annotation_type == values["annotation_type"],
        Annotation.label == values["label"],
        Annotation.head_annotation_id == head_id,
        Annotation.tail_annotation_id == tail_id,
    )
    structure_version_id = values.get("structure_version_id")
    query = query.filter(
        Annotation.structure_version_id.is_(None)
        if structure_version_id is None
        else Annotation.structure_version_id == structure_version_id
    )
    guideline_version_id = values.get("guideline_version_id")
    query = query.filter(
        Annotation.guideline_version_id.is_(None)
        if guideline_version_id is None
        else Annotation.guideline_version_id == guideline_version_id
    )
    status_val = values.get("status", "draft")
    source_val = values.get("source", "human")
    if status_val == "gold":
        query = query.filter(Annotation.status == "gold")
    elif source_val == "human":
        query = query.filter(
            Annotation.source == "human",
            Annotation.status != "gold",
        )
        annotator_user_id = values.get("annotator_user_id")
        annotator_id = values.get("annotator_id")
        if annotator_user_id is not None:
            query = query.filter(Annotation.annotator_user_id == annotator_user_id)
        elif annotator_id is not None:
            query = query.filter(
                Annotation.annotator_user_id.is_(None),
                Annotation.annotator_id == annotator_id,
            )
        else:
            query = query.filter(
                Annotation.annotator_user_id.is_(None),
                Annotation.annotator_id.is_(None),
            )
    else:
        checkpoint_id = values.get("model_checkpoint_id")
        query = query.filter(
            Annotation.source == source_val,
            Annotation.status != "gold",
            Annotation.model_checkpoint_id.is_(None)
            if checkpoint_id is None
            else Annotation.model_checkpoint_id == checkpoint_id,
        )
    if self_id is not None:
        query = query.filter(Annotation.id != self_id)
    if query.first() is not None:
        raise annotation_types.AnnotationValidationError(
            f"An identical '{values['label']}' relation between these "
            "annotations already exists"
        )


def _validate_annotation_values(
    db: Session,
    values: dict,
    *,
    self_id: int | None = None,
    prelocked_targets: dict[int, Annotation] | None = None,
) -> None:
    _validate_annotation_shape(values)
    _validate_relation_targets(
        db,
        values,
        self_id=self_id,
        prelocked_targets=prelocked_targets,
    )
    _validate_relation_uniqueness(db, values, self_id=self_id)


def _validate_project_annotation_config(
    db: Session,
    values: dict,
    *,
    endpoint_label_overrides: dict[int, str] | None = None,
    prelocked_targets: dict[int, Annotation] | None = None,
) -> None:
    project = db.get(Project, values["project_id"])
    if project is None or project.annotation_validation_mode != "strict":
        return

    annotation_type = values["annotation_type"]
    task = (
        db.query(ProjectTask)
        .filter(
            ProjectTask.project_id == project.id,
            ProjectTask.annotation_type == annotation_type,
            ProjectTask.enabled.is_(True),
        )
        .first()
    )
    if task is None:
        raise annotation_types.AnnotationValidationError(
            f"Annotation type '{annotation_type}' is not enabled for project {project.id}"
        )

    label = values["label"]
    allowed_labels = {
        label_def.get("name")
        for label_def in (task.labels or [])
        if isinstance(label_def, dict)
    }
    if annotation_type == "evidence_block" and label == "evidence_block":
        evidence_block = values.get("evidence_block")
        block_labels = (
            evidence_block.get("labels")
            if isinstance(evidence_block, dict)
            else None
        )
        for block_label in block_labels or ():
            if block_label not in allowed_labels:
                raise ValidationError(
                    f"Label '{block_label}' is not enabled for {annotation_type} "
                    f"task in project {project.id}"
                )
    elif label not in allowed_labels:
        raise annotation_types.AnnotationValidationError(
            f"Label '{label}' is not enabled for {annotation_type} task in project {project.id}"
        )

    if annotation_type != "relation":
        return

    constraints = (task.settings or {}).get("relation_constraints") or {}
    constraint = constraints.get(label)
    if not isinstance(constraint, dict):
        return

    sides = (
        ("head", values.get("head_annotation_id")),
        ("tail", values.get("tail_annotation_id")),
    )
    for side, annotation_id in sides:
        allowed_side_labels = constraint.get(side) or []
        if not allowed_side_labels:
            continue
        if endpoint_label_overrides and annotation_id in endpoint_label_overrides:
            target_label = endpoint_label_overrides[annotation_id]
        elif prelocked_targets is not None and annotation_id in prelocked_targets:
            target_label = prelocked_targets[annotation_id].label
        else:
            target = db.get(Annotation, annotation_id)
            target_label = target.label if target is not None else "missing"
        if target_label not in allowed_side_labels:
            raise annotation_types.AnnotationValidationError(
                f"Relation '{label}' requires a {side} annotation labeled one of "
                f"{sorted(allowed_side_labels)}; got '{target_label}'"
            )


def _validate_scope(
    db: Session,
    *,
    project_id: int,
    document_id: int,
    guideline_version_id: int | None = None,
    structure_version_id: int | None = None,
) -> Document:
    document = db.get(Document, document_id)
    if document is None:
        raise annotation_types.AnnotationValidationError(
            f"Document {document_id} not found"
        )
    if document.project_id != project_id:
        raise annotation_types.AnnotationValidationError(
            f"Document {document_id} does not belong to project {project_id}"
        )

    if guideline_version_id is not None:
        guideline_version = db.get(GuidelineVersion, guideline_version_id)
        if guideline_version is None:
            raise annotation_types.AnnotationValidationError(
                f"GuidelineVersion {guideline_version_id} not found"
            )
        if guideline_version.project_id != project_id:
            raise annotation_types.AnnotationValidationError(
                "GuidelineVersion "
                f"{guideline_version_id} does not belong to project {project_id}"
            )

    if structure_version_id is not None:
        structure_version = db.get(DocumentStructureVersion, structure_version_id)
        if structure_version is None:
            raise annotation_types.AnnotationValidationError(
                f"DocumentStructureVersion {structure_version_id} not found"
            )
        if structure_version.document_id != document_id:
            raise annotation_types.AnnotationValidationError(
                "DocumentStructureVersion "
                f"{structure_version_id} does not belong to document {document_id}"
            )

    return document


def _validate_span(values: dict, document: Document) -> None:
    start = values.get("start_offset")
    end = values.get("end_offset")
    text_span = values.get("text_span")

    if start is None and end is None:
        if text_span is not None:
            raise annotation_types.AnnotationValidationError(
                "text_span requires start_offset and end_offset"
            )
        return
    if start is None or end is None:
        raise annotation_types.AnnotationValidationError(
            "start_offset and end_offset must both be set when one is provided"
        )

    if start < 0 or end < 0:
        raise annotation_types.AnnotationValidationError(
            f"Offsets must be non-negative: start_offset={start}, end_offset={end}"
        )
    if start >= end:
        raise annotation_types.AnnotationValidationError(
            "start_offset must be less than end_offset: "
            f"start_offset={start}, end_offset={end}"
        )

    text = document.text or ""
    if end > len(text):
        raise annotation_types.AnnotationValidationError(
            f"end_offset {end} exceeds document length {len(text)}"
        )

    if text_span is not None and text_span != text[start:end]:
        raise annotation_types.AnnotationValidationError(
            "text_span does not match document text at the given offsets"
        )


def _document_table_locators(
    db: Session,
    document: Document,
    structure_version_id: int | None,
) -> dict[str, dict]:
    resolved_sv_id = (
        structure_version_id
        if structure_version_id is not None
        else document.active_structure_version_id
    )
    tables: dict[str, dict] = {}
    if resolved_sv_id is not None:
        rows = (
            db.query(DocumentSection.locator)
            .filter(
                DocumentSection.structure_version_id == resolved_sv_id,
                DocumentSection.kind == "table",
            )
            .all()
        )
        for (locator,) in rows:
            if isinstance(locator, dict):
                raw_id = locator.get("table_id")
                if isinstance(raw_id, str) and raw_id.strip():
                    tables[raw_id.strip()] = locator
    if not tables:
        metadata = document.metadata_ if isinstance(document.metadata_, dict) else {}
        source = metadata.get("structure_source")
        raw_tables = source.get("tables") if isinstance(source, dict) else None
        if isinstance(raw_tables, list):
            for raw_table in raw_tables:
                if isinstance(raw_table, dict):
                    raw_id = raw_table.get("table_id")
                    if isinstance(raw_id, str) and raw_id.strip():
                        tables[raw_id.strip()] = raw_table
    return tables


def _validate_table_cell_document_locator(
    db: Session,
    values: dict,
    document: Document,
) -> None:
    if values.get("annotation_type") != "table_cell":
        return
    attributes = values.get("attributes")
    if not isinstance(attributes, dict) or "cell_locator" not in attributes:
        return
    locator = attributes["cell_locator"]
    if not isinstance(locator, dict):
        return
    table_id = str(locator["table_id"]).strip()
    row_index = int(locator["row_index"])
    col_index = int(locator["col_index"])

    tables = _document_table_locators(
        db,
        document,
        values.get("structure_version_id"),
    )
    table = tables.get(table_id)
    if table is None:
        raise annotation_types.AnnotationValidationError(
            f"table_cell cell_locator.table_id '{table_id}' does not match any "
            f"table on document {document.id}"
        )

    raw_headers = table.get("headers")
    headers = raw_headers if isinstance(raw_headers, list) else []
    raw_rows = table.get("rows")
    rows = raw_rows if isinstance(raw_rows, list) else []
    row_limit = len(rows) + (1 if headers else 0)
    col_limit = max(
        [
            len(headers),
            *(len(row) for row in rows if isinstance(row, (list, dict))),
        ],
        default=0,
    )
    if row_index < 0 or row_index >= row_limit:
        raise annotation_types.AnnotationValidationError(
            f"table_cell cell_locator.row_index {row_index} is out of bounds "
            f"for table '{table_id}' (rows: {row_limit})"
        )
    if col_index < 0 or col_index >= col_limit:
        raise annotation_types.AnnotationValidationError(
            f"table_cell cell_locator.col_index {col_index} is out of bounds "
            f"for table '{table_id}' (cols: {col_limit})"
        )


def _validate_correction_references(db: Session, values: dict) -> None:
    project_id = values["project_id"]
    document_id = values["document_id"]
    ref_fields = ("original_annotation_id", "corrected_annotation_id")
    ref_ids = {
        field: values.get(field)
        for field in ref_fields
        if values.get(field) is not None
    }
    if not ref_ids:
        return

    locked_targets = {
        annotation.id: annotation
        for annotation in (
            db.query(Annotation)
            .filter(Annotation.id.in_(sorted(set(ref_ids.values()))))
            .order_by(Annotation.id)
            .populate_existing()
            .with_for_update()
            .all()
        )
    }
    targets = {
        field: locked_targets.get(annotation_id)
        for field, annotation_id in ref_ids.items()
    }
    missing = sorted(field for field, target in targets.items() if target is None)
    if missing:
        raise annotation_types.AnnotationValidationError(
            f"Referenced annotations not found: {', '.join(missing)}"
        )

    mismatched = sorted(
        field
        for field, target in targets.items()
        if target is not None
        and (target.project_id != project_id or target.document_id != document_id)
    )
    if mismatched:
        raise annotation_types.AnnotationValidationError(
            "Referenced annotations must belong to the same project and document: "
            f"{', '.join(mismatched)}"
        )


def create_annotation(
    db: Session,
    data: AnnotationCreate,
    *,
    required_assignment_id: int | None = None,
) -> Annotation:
    payload = data.model_dump()
    evidence_payload = payload.pop("evidence_block", None)
    document = _validate_scope(
        db,
        project_id=payload["project_id"],
        document_id=payload["document_id"],
        guideline_version_id=payload.get("guideline_version_id"),
        structure_version_id=payload.get("structure_version_id"),
    )
    if payload.get("structure_version_id") is None:
        payload["structure_version_id"] = document.active_structure_version_id
    if payload["annotation_type"] == "evidence_block":
        if evidence_payload is None:
            raise annotation_types.AnnotationValidationError(
                "evidence_block payload is required for evidence annotations"
            )
        payload["structure_version_id"] = evidence_payload["structure_version_id"]
        _validate_project_annotation_config(
            db,
            {
                **payload,
                "label": "evidence_block",
                "evidence_block": evidence_payload,
            },
        )
        from al_medlit.evidence.schemas import EvidenceBlockPayloadV1
        from al_medlit.evidence.service import create_evidence_block

        return create_evidence_block(
            db,
            payload,
            EvidenceBlockPayloadV1.model_validate(evidence_payload),
            actor_user_id=payload.get("annotator_user_id"),
            required_assignment_id=required_assignment_id,
        )
    if evidence_payload is not None:
        raise annotation_types.AnnotationValidationError(
            "evidence_block payload is only valid for evidence_block annotations"
        )
    _validate_annotation_values(db, payload)
    _validate_project_annotation_config(db, payload)
    _validate_span(payload, document)
    _validate_table_cell_document_locator(db, payload, document)

    annotation = Annotation(**payload)
    db.add(annotation)
    db.commit()
    db.refresh(annotation)
    return annotation


def get_annotation(db: Session, annotation_id: int) -> Annotation | None:
    return db.get(Annotation, annotation_id)


def list_annotations(
    db: Session,
    project_id: int | None = None,
    document_id: int | None = None,
    annotator_user_id: int | None = None,
    annotator_id: str | None = None,
    user: User | None = None,
    target_version_id: int | None = None,
    structure_version_id: int | None = None,
    guideline_version_id: int | None = None,
    filter_guideline_version: bool = False,
    annotation_type: str | None = None,
    *,
    excluded_project_ids: Collection[int] = (),
    limit: int | None = None,
    offset: int = 0,
) -> list[Annotation]:
    query = db.query(Annotation).options(
        selectinload(Annotation.evidence_block).options(
            joinedload(EvidenceBlockAnnotation.start_sentence),
            joinedload(EvidenceBlockAnnotation.end_sentence),
        )
    )
    if project_id is not None:
        query = query.filter(Annotation.project_id == project_id)
    if excluded_project_ids:
        query = query.filter(Annotation.project_id.not_in(excluded_project_ids))
    if document_id is not None:
        query = query.filter(Annotation.document_id == document_id)
    if annotation_type is not None:
        query = query.filter(Annotation.annotation_type == annotation_type)
    if annotator_user_id is not None:
        query = query.filter(Annotation.annotator_user_id == annotator_user_id)
    elif annotator_id is not None:
        query = query.filter(Annotation.annotator_id == annotator_id)
    evidence_joined = target_version_id is not None
    if evidence_joined:
        query = query.join(
            EvidenceBlockAnnotation,
            EvidenceBlockAnnotation.annotation_id == Annotation.id,
        )
    if target_version_id is not None:
        query = query.filter(
            EvidenceBlockAnnotation.target_version_id == target_version_id
        )
    if structure_version_id is not None:
        query = query.filter(Annotation.structure_version_id == structure_version_id)
    if filter_guideline_version or guideline_version_id is not None:
        query = query.filter(
            Annotation.guideline_version_id == guideline_version_id
        )
    if user is not None:
        if not evidence_joined:
            query = query.outerjoin(
                EvidenceBlockAnnotation,
                EvidenceBlockAnnotation.annotation_id == Annotation.id,
            )
        query = query.join(
            Project,
            Project.id == Annotation.project_id,
        ).join(
            Document,
            Document.id == Annotation.document_id,
        ).filter(
            Document.project_id == Annotation.project_id,
            resource_access_clause(
                user,
                workspace_id=Project.workspace_id,
                project_id=Annotation.project_id,
                document_id=Annotation.document_id,
                annotation_type=Annotation.annotation_type,
                owner_user_id=Annotation.annotator_user_id,
                target_version_id=EvidenceBlockAnnotation.target_version_id,
                structure_version_id=EvidenceBlockAnnotation.structure_version_id,
            )
        )
    query = query.order_by(Annotation.created_at.desc(), Annotation.id.desc())
    safe_offset = max(offset, 0)
    if safe_offset:
        query = query.offset(safe_offset)
    if limit is not None:
        query = query.limit(min(max(limit, 1), 500))
    return query.all()


def _query_dependent_relation_ids(
    db: Session,
    *,
    project_id: int,
    document_id: int,
    target_annotation_id: int,
) -> list[int]:
    return [
        row[0]
        for row in db.query(Annotation.id)
        .filter(
            Annotation.project_id == project_id,
            Annotation.document_id == document_id,
            Annotation.annotation_type == "relation",
            or_(
                Annotation.head_annotation_id == target_annotation_id,
                Annotation.tail_annotation_id == target_annotation_id,
            ),
        )
        .order_by(Annotation.id.asc())
        .all()
    ]


def _discover_related_annotation_ids(
    db: Session,
    *,
    annotation: Annotation,
    updates: dict,
) -> set[int]:
    if annotation.annotation_type != "relation":
        return set(
            _query_dependent_relation_ids(
                db,
                project_id=annotation.project_id,
                document_id=annotation.document_id,
                target_annotation_id=annotation.id,
            )
        )
    return {
        aid
        for aid in (
            annotation.head_annotation_id,
            annotation.tail_annotation_id,
            updates.get("head_annotation_id"),
            updates.get("tail_annotation_id"),
        )
        if isinstance(aid, int) and not isinstance(aid, bool)
    }


def _lock_annotation_with_related(
    db: Session,
    *,
    annotation_id: int,
    candidate: Annotation,
    updates: dict,
    max_attempts: int = 3,
) -> tuple[Annotation | None, dict[int, Annotation], set[int]]:
    """Lock the target annotation and its related rows in ascending ID order.

    Uses a savepoint retry loop so outer locks remain intact when newly
    discovered lower-ID dependencies force a canonical re-lock.
    """
    lock_ids: set[int] = {
        annotation_id,
        *_discover_related_annotation_ids(db, annotation=candidate, updates=updates),
    }
    for _attempt in range(max_attempts):
        savepoint = begin_savepoint(db)
        try:
            attempted_lock_ids = set(lock_ids)
            locked_rows = {
                row.id: row
                for row in (
                    db.query(Annotation)
                    .filter(Annotation.id.in_(sorted(attempted_lock_ids)))
                    .order_by(Annotation.id.asc())
                    .populate_existing()
                    .with_for_update()
                    .all()
                )
            }
            annotation = locked_rows.get(annotation_id)
            if annotation is None:
                savepoint.commit()
                return None, {}, set()
            actual_related_ids = _discover_related_annotation_ids(
                db, annotation=annotation, updates=updates
            )
            missing_lock_ids = actual_related_ids - attempted_lock_ids
            if not missing_lock_ids:
                savepoint.commit()
                return annotation, locked_rows, actual_related_ids
            savepoint.rollback()
            lock_ids |= missing_lock_ids
        except Exception:
            if savepoint.is_active:
                savepoint.rollback()
            raise
    raise ConflictError(
        "Concurrent annotation dependency changes prevented consistent locking; please retry"
    )


def _is_annotation_in_finalized_submission_scope(
    db: Session, target: Annotation
) -> bool:
    if target.annotator_user_id is not None:
        assignment_query = (
            db.query(TaskAssignment.id)
            .join(ProjectTask, ProjectTask.id == TaskAssignment.task_id)
            .filter(
                TaskAssignment.project_id == target.project_id,
                TaskAssignment.document_id == target.document_id,
                TaskAssignment.assignee_user_id == target.annotator_user_id,
                TaskAssignment.structure_version_id == target.structure_version_id,
                TaskAssignment.guideline_version_id == target.guideline_version_id,
                TaskAssignment.status.in_(_FINALIZED_ASSIGNMENT_STATUSES),
                ProjectTask.project_id == target.project_id,
                ProjectTask.annotation_type == target.annotation_type,
            )
        )
        if (
            target.annotation_type == "evidence_block"
            and target.evidence_block is not None
        ):
            assignment_query = assignment_query.filter(
                TaskAssignment.target_version_id
                == target.evidence_block.target_version_id
            )
        if assignment_query.first() is not None:
            return True

    submission_query = db.query(AnnotationSubmission).filter(
        AnnotationSubmission.project_id == target.project_id,
        AnnotationSubmission.document_id == target.document_id,
        AnnotationSubmission.kind == "submission",
        AnnotationSubmission.assignment_id.is_(None),
    )
    if target.annotator_user_id is not None:
        submission_query = submission_query.filter(
            AnnotationSubmission.annotator_user_id == target.annotator_user_id
        )
    elif target.annotator_id is not None:
        submission_query = submission_query.filter(
            AnnotationSubmission.annotator_user_id.is_(None),
            AnnotationSubmission.annotator_id == target.annotator_id,
        )
    else:
        return False

    for submission in submission_query.all():
        if submission.annotation_count <= 0:
            continue
        meta_types = (submission.metadata_ or {}).get("annotation_types")
        if meta_types is not None and target.annotation_type not in meta_types:
            continue
        return True
    return False


def _assert_not_in_finalized_submission_scope(
    db: Session,
    annotation: Annotation,
    dependent_relations: Collection[Annotation] = (),
    *,
    action: str,
) -> None:
    if _is_annotation_in_finalized_submission_scope(db, annotation):
        raise ConflictError(
            f"Annotation belongs to a finalized submission and cannot be {action}"
        )
    for dependent in dependent_relations:
        if _is_annotation_in_finalized_submission_scope(db, dependent):
            raise ConflictError(
                f"Annotation is referenced by a submitted relation and cannot be {action}"
            )


def update_annotation(
    db: Session,
    annotation_id: int,
    data: AnnotationUpdate,
    *,
    actor_user_id: int | None = None,
    required_assignment_id: int | None = None,
) -> Annotation | None:
    candidate = db.get(Annotation, annotation_id)
    if candidate is None:
        return None

    updates = data.model_dump(exclude_unset=True)
    expected_revision = updates.pop("expected_revision", None)
    evidence_payload = updates.pop("evidence_block", None)
    if candidate.annotation_type == "evidence_block":
        from al_medlit.evidence.schemas import EvidenceBlockPayloadV1
        from al_medlit.evidence.service import update_evidence_block

        disallowed = set(updates) - {"label"}
        if disallowed:
            raise annotation_types.AnnotationValidationError(
                "Evidence annotations can only be changed through evidence_block payload"
            )
        if "label" in updates and updates["label"] != "evidence_block":
            raise annotation_types.AnnotationValidationError(
                "Evidence annotation label is fixed as 'evidence_block'"
            )
        return update_evidence_block(
            db,
            annotation_id,
            (
                EvidenceBlockPayloadV1.model_validate(evidence_payload)
                if evidence_payload is not None
                else None
            ),
            expected_revision=expected_revision,
            actor_user_id=actor_user_id,
            required_assignment_id=required_assignment_id,
        )
    annotation, locked_rows, actual_related_ids = _lock_annotation_with_related(
        db,
        annotation_id=annotation_id,
        candidate=candidate,
        updates=updates,
    )
    if annotation is None:
        return None
    if actor_user_id is not None:
        if annotation.annotator_user_id != actor_user_id:
            raise ForbiddenError("Annotation belongs to another annotator")
        if annotation.source != "human" or annotation.status == "gold":
            raise ConflictError("Model and gold annotations are read-only")
    dependent_relations = (
        [
            locked_rows[rid]
            for rid in sorted(actual_related_ids)
            if rid in locked_rows
        ]
        if annotation.annotation_type != "relation"
        else []
    )
    _assert_not_in_finalized_submission_scope(
        db, annotation, dependent_relations, action="modified"
    )
    if actor_user_id is not None or annotation.source == "human":
        if "confidence" in updates:
            updates["confidence"] = None
    if evidence_payload is not None or expected_revision is not None:
        raise annotation_types.AnnotationValidationError(
            "Evidence mutation fields are only valid for evidence_block annotations"
        )
    merged_values = {
        "project_id": annotation.project_id,
        "source": annotation.source,
        "status": annotation.status,
        "annotator_user_id": annotation.annotator_user_id,
        "annotator_id": annotation.annotator_id,
        "model_checkpoint_id": annotation.model_checkpoint_id,
        "document_id": annotation.document_id,
        "annotation_type": annotation.annotation_type,
        "label": annotation.label,
        "structure_version_id": annotation.structure_version_id,
        "guideline_version_id": annotation.guideline_version_id,
        "start_offset": annotation.start_offset,
        "end_offset": annotation.end_offset,
        "text_span": annotation.text_span,
        "head_annotation_id": annotation.head_annotation_id,
        "tail_annotation_id": annotation.tail_annotation_id,
        "evidence": annotation.evidence,
        "attributes": annotation.attributes,
        **updates,
    }
    _validate_annotation_values(
        db,
        merged_values,
        self_id=annotation.id,
        prelocked_targets=locked_rows,
    )
    _validate_project_annotation_config(
        db,
        merged_values,
        prelocked_targets=locked_rows,
    )
    if annotation.annotation_type != "relation":
        for dependent in dependent_relations:
            _validate_project_annotation_config(
                db,
                {
                    "project_id": dependent.project_id,
                    "document_id": dependent.document_id,
                    "annotation_type": dependent.annotation_type,
                    "label": dependent.label,
                    "head_annotation_id": dependent.head_annotation_id,
                    "tail_annotation_id": dependent.tail_annotation_id,
                },
                endpoint_label_overrides={annotation.id: merged_values["label"]},
                prelocked_targets=locked_rows,
            )
    document = db.get(Document, annotation.document_id)
    if document is not None:
        if {"start_offset", "end_offset"} & updates.keys() and "text_span" not in updates:
            start, end = merged_values["start_offset"], merged_values["end_offset"]
            updates["text_span"] = (
                document.text[start:end] if start is not None and end is not None else None
            )
            merged_values["text_span"] = updates["text_span"]
        _validate_span(merged_values, document)
        _validate_table_cell_document_locator(db, merged_values, document)

    for field, value in updates.items():
        setattr(annotation, field, value)
    if actor_user_id is not None or annotation.source == "human":
        annotation.confidence = None

    db.commit()
    db.refresh(annotation)
    return annotation


def delete_annotation(
    db: Session,
    annotation_id: int,
    *,
    expected_revision: int | None = None,
    actor_user_id: int | None = None,
    required_assignment_id: int | None = None,
) -> bool:
    candidate = db.get(Annotation, annotation_id)
    if candidate is None:
        return False
    if candidate.annotation_type == "evidence_block":
        from al_medlit.evidence.service import delete_evidence_block

        return delete_evidence_block(
            db,
            annotation_id,
            expected_revision=expected_revision,
            actor_user_id=actor_user_id,
            required_assignment_id=required_assignment_id,
        )
    annotation, locked_rows, actual_related_ids = _lock_annotation_with_related(
        db,
        annotation_id=annotation_id,
        candidate=candidate,
        updates={},
    )
    if annotation is None:
        return False
    if actor_user_id is not None:
        if annotation.annotator_user_id != actor_user_id:
            raise ForbiddenError("Annotation belongs to another annotator")
        if annotation.source != "human" or annotation.status == "gold":
            raise ConflictError("Model and gold annotations are read-only")
    dependent_relations = (
        [
            locked_rows[rid]
            for rid in sorted(actual_related_ids)
            if rid in locked_rows
        ]
        if annotation.annotation_type != "relation"
        else []
    )
    _assert_not_in_finalized_submission_scope(
        db, annotation, dependent_relations, action="deleted"
    )
    assert_annotations_deletable(db, (annotation_id,))

    db.delete(annotation)
    db.commit()
    return True


def assert_annotations_deletable(
    db: Session,
    annotation_ids: tuple[int, ...] | list[int],
) -> None:
    """Reject deletion when records outside the delete set still reference annotations."""

    ids = tuple(sorted(set(annotation_ids)))
    if not ids:
        return
    dependent_relation = (
        db.query(Annotation.id)
        .filter(
            ~Annotation.id.in_(ids),
            or_(
                Annotation.head_annotation_id.in_(ids),
                Annotation.tail_annotation_id.in_(ids),
            ),
        )
        .first()
    )
    if dependent_relation is not None:
        raise AnnotationInUseError(
            "Annotation is referenced by relation annotations; delete those relations first."
        )

    dependent_correction = (
        db.query(AnnotationCorrection.id)
        .filter(
            or_(
                AnnotationCorrection.original_annotation_id.in_(ids),
                AnnotationCorrection.corrected_annotation_id.in_(ids),
            ),
        )
        .first()
    )
    if dependent_correction is not None:
        raise AnnotationInUseError(
            "Annotation is referenced by annotation corrections; delete those corrections first."
        )

    from al_medlit.inference.models import EvidencePredictionReview
    from al_medlit.lineage.models import AnnotationSetItem

    dependent_prediction_review = (
        db.query(EvidencePredictionReview.id)
        .filter(EvidencePredictionReview.resulting_annotation_id.in_(ids))
        .first()
    )
    if dependent_prediction_review is not None:
        raise AnnotationInUseError(
            "Annotation is referenced by an inference review and must remain auditable."
        )
    dependent_annotation_set = (
        db.query(AnnotationSetItem.id)
        .filter(AnnotationSetItem.source_annotation_id.in_(ids))
        .first()
    )
    if dependent_annotation_set is not None:
        raise AnnotationInUseError(
            "Annotation is referenced by a lineage annotation set and must remain auditable."
        )


def get_correction_locked_annotation_ids(
    db: Session,
    document_id: int,
    *,
    user: User | None = None,
) -> list[int]:
    """Annotation ids in a document that a correction references and so cannot be deleted."""
    document_project_id = db.query(Document.project_id).filter(
        Document.id == document_id
    ).scalar()
    if document_project_id is None:
        return []
    rows = db.query(
        AnnotationCorrection.original_annotation_id,
        AnnotationCorrection.corrected_annotation_id,
    ).filter(
        AnnotationCorrection.document_id == document_id,
        AnnotationCorrection.project_id == document_project_id,
    ).all()
    locked = {
        annotation_id
        for original_id, corrected_id in rows
        for annotation_id in (original_id, corrected_id)
        if annotation_id is not None
    }
    if user is not None:
        visible_annotation_ids = {
            annotation_id
            for (annotation_id,) in (
                db.query(Annotation.id)
                .join(Project, Project.id == Annotation.project_id)
                .filter(
                    Annotation.document_id == document_id,
                    resource_access_clause(
                        user,
                        workspace_id=Project.workspace_id,
                        project_id=Annotation.project_id,
                        document_id=Annotation.document_id,
                        annotation_type=Annotation.annotation_type,
                        owner_user_id=Annotation.annotator_user_id,
                    ),
                )
                .all()
            )
        }
        locked.intersection_update(visible_annotation_ids)
    return sorted(locked)


def create_correction(
    db: Session,
    data: AnnotationCorrectionCreate,
    *,
    created_by_user_id: int | None,
) -> AnnotationCorrection:
    payload = data.model_dump()
    payload["created_by_user_id"] = created_by_user_id
    _validate_scope(
        db,
        project_id=payload["project_id"],
        document_id=payload["document_id"],
    )
    _validate_correction_references(db, payload)

    correction = AnnotationCorrection(**payload)
    db.add(correction)
    db.commit()
    db.refresh(correction)

    event_bus.publish(
        "annotation.correction.created",
        {
            "correction_id": correction.id,
            "project_id": correction.project_id,
            "document_id": correction.document_id,
            "created_by_user_id": correction.created_by_user_id,
            "error_type": correction.error_type,
            "db": db,
        },
    )
    db.refresh(correction)
    return correction


def list_corrections(
    db: Session,
    project_id: int | None = None,
    user: User | None = None,
    *,
    excluded_project_ids: Collection[int] = (),
    limit: int = 100,
    offset: int = 0,
) -> list[AnnotationCorrection]:
    query = db.query(AnnotationCorrection)
    if project_id is not None:
        query = query.filter(AnnotationCorrection.project_id == project_id)
    if excluded_project_ids:
        query = query.filter(AnnotationCorrection.project_id.not_in(excluded_project_ids))
    if user is not None:
        query = query.join(
            Project,
            Project.id == AnnotationCorrection.project_id,
        ).join(
            Document,
            Document.id == AnnotationCorrection.document_id,
        ).filter(
            Document.project_id == AnnotationCorrection.project_id,
            resource_access_clause(
                user,
                workspace_id=Project.workspace_id,
                project_id=AnnotationCorrection.project_id,
                document_id=AnnotationCorrection.document_id,
                owner_user_id=AnnotationCorrection.created_by_user_id,
            ),
            annotation_reference_access_clause(
                user,
                AnnotationCorrection.original_annotation_id,
                project_id=AnnotationCorrection.project_id,
                document_id=AnnotationCorrection.document_id,
            ),
            annotation_reference_access_clause(
                user,
                AnnotationCorrection.corrected_annotation_id,
                project_id=AnnotationCorrection.project_id,
                document_id=AnnotationCorrection.document_id,
            ),
        )
    safe_offset = max(offset, 0)
    safe_limit = min(max(limit, 1), 500)
    return (
        query.order_by(AnnotationCorrection.created_at.desc(), AnnotationCorrection.id.desc())
        .offset(safe_offset)
        .limit(safe_limit)
        .all()
    )
