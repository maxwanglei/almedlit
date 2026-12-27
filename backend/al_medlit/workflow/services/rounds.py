"""Domain operations for the canonical learning workflow."""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from al_medlit.auth.models import User
from al_medlit.core.exceptions import (
    ConflictError,
    ForbiddenError,
    NotFoundError,
    ValidationError,
)
from al_medlit.corpus.models import Document
from al_medlit.project.models import Project
from al_medlit.workflow import models, schemas
from al_medlit.workflow.acquisition import operating_modes
from al_medlit.workspace import service as workspace_service
from al_medlit.workspace.models import WorkspaceMember

from .common import (
    _actor_has_role,
    _canonical_hash,
    _chunked,
    _commit,
    _next_sequence,
    _project,
    _require_actor_role,
    _scoped,
    _scoped_many,
    _validate_task_input,
    _validate_task_output,
)
from .feedback import create_feedback_decision
from .holdout_queries import _array_values
from .holdouts import lock_holdout_policy, validate_annotation_assistance
from .workspace_training import (
    _workspace_projects_with_modules,
)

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


@dataclass(frozen=True)
class _RoundContextReferences:
    project: Project
    task_version: models.TaskVersion
    task: models.TaskDefinition
    cycle: models.LearningCycle | None
    revision: models.GuidelineRevision | None
    guideline: models.Guideline | None


class RoundAssigneesChangedError(ConflictError):
    """Raised when round assignees expand before the round row lock is acquired."""


def _lock_and_validate_active_round_annotators(
    db: Session,
    annotator_user_ids: list[int],
) -> None:
    if not annotator_user_ids:
        return
    unique_ids = sorted(set(annotator_user_ids))
    annotators: list[User] = []
    for batch in _chunked(unique_ids):
        annotators.extend(
            db.query(User)
            .filter(User.id.in_(batch))
            .order_by(User.id)
            .populate_existing()
            .with_for_update()
            .all()
        )
    active_annotator_ids = {user.id for user in annotators if user.is_active}
    inactive_or_missing = sorted(set(annotator_user_ids) - active_annotator_ids)
    if inactive_or_missing:
        raise ValidationError("All round annotators must be active users")


def _validate_locked_round_annotators(
    db: Session,
    workspace_id: int,
    annotator_user_ids: list[int],
) -> None:
    if not annotator_user_ids:
        return
    unique_ids = sorted(set(annotator_user_ids))
    active_annotator_ids: set[int] = set()
    member_user_ids: set[int] = set()
    for batch in _chunked(unique_ids):
        active_annotator_ids.update(
            user.id
            for user in db.query(User)
            .filter(User.id.in_(batch))
            .populate_existing()
            .all()
            if user.is_active
        )
    if set(unique_ids) - active_annotator_ids:
        raise ValidationError("All round annotators must be active users")
    for batch in _chunked(unique_ids):
        member_user_ids.update(
            user_id
            for (user_id,) in db.query(WorkspaceMember.user_id)
            .filter(
                WorkspaceMember.workspace_id == workspace_id,
                WorkspaceMember.user_id.in_(batch),
            )
            .populate_existing()
            .all()
        )
    if set(unique_ids) - member_user_ids:
        raise ValidationError("All round annotators must be project workspace members")


def _lock_round_annotators_and_workspace(
    db: Session,
    workspace_id: int,
    annotator_user_ids: list[int],
) -> None:
    if annotator_user_ids:
        _lock_and_validate_active_round_annotators(db, annotator_user_ids)
    workspace_service.lock_workspace_for_share(db, workspace_id)
    if annotator_user_ids:
        unique_ids = sorted(set(annotator_user_ids))
        member_user_ids: set[int] = set()
        for batch in _chunked(unique_ids):
            member_user_ids.update(
                user_id
                for (user_id,) in db.query(WorkspaceMember.user_id)
                .filter(
                    WorkspaceMember.workspace_id == workspace_id,
                    WorkspaceMember.user_id.in_(batch),
                )
                .order_by(WorkspaceMember.workspace_id, WorkspaceMember.user_id)
                .with_for_update()
                .all()
            )
        if set(unique_ids) - member_user_ids:
            raise ValidationError("All round annotators must be project workspace members")


def _share_lock_round(db: Session, annotation_round_id: int) -> models.AnnotationRound:
    # FOR SHARE lets annotators work concurrently while a transition's FOR UPDATE waits.
    return (
        db.query(models.AnnotationRound)
        .filter(models.AnnotationRound.id == annotation_round_id)
        .populate_existing()
        .with_for_update(read=True)
        .one()
    )


def _uses_document_entities(task: models.TaskVersion) -> bool:
    return task.annotation_ui.get("preset") == "document_entities"


def _document_entities_text(task: models.TaskVersion, item: models.DatasetItem) -> str:
    if task.task_kind != "span_extraction":
        raise ValidationError("Paper entity annotation requires a span-extraction task version")
    if (
        task.annotation_ui.get("offset_unit") != "utf16_code_unit"
        or task.annotation_ui.get("end_offset") != "exclusive"
    ):
        raise ValidationError(
            "Paper entity annotation must specify UTF-16 offsets with exclusive ends; "
            "create a compatible task version"
        )
    allowed_labels = task.label_rules.get("values", [])
    if not isinstance(allowed_labels, list) or any(
        not isinstance(label, str) or not label.strip() for label in allowed_labels
    ):
        raise ValidationError("Paper entity task labels must be a list of nonempty names")
    text = item.payload.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValidationError(
            f"Source item {item.stable_key!r} has no paper text; choose a text source dataset"
        )
    _validate_task_input(task, item.payload, label=f"Source item {item.stable_key!r}")
    return text


def _dataset_items_for_selection(
    db: Session,
    *,
    project_id: int,
    dataset_version_id: int,
    selection_set: models.SelectionSetVersion | None,
) -> tuple[list[models.DatasetItem], set[int]]:
    """Fetch dataset items for a round or validated selection set in bounded ID batches."""
    base_query = db.query(models.DatasetItem).filter(
        models.DatasetItem.project_id == project_id,
        models.DatasetItem.dataset_version_id == dataset_version_id,
    )
    if selection_set is None:
        return base_query.all(), set()
    selected_ids = sorted({item["dataset_item_id"] for item in selection_set.items})
    items: list[models.DatasetItem] = []
    for batch in _chunked(selected_ids):
        items.extend(base_query.filter(models.DatasetItem.id.in_(batch)).all())
    return items, set(selected_ids)


def _validate_document_entity_source(
    db: Session,
    task: models.TaskVersion,
    dataset: models.DatasetVersion,
    selection_set: models.SelectionSetVersion | None,
) -> None:
    items, selected_ids = _dataset_items_for_selection(
        db,
        project_id=task.project_id,
        dataset_version_id=dataset.id,
        selection_set=selection_set,
    )
    if selection_set is not None and {item.id for item in items} != selected_ids:
        raise ValidationError("Selected papers must belong to the pinned source dataset")
    document_ids: set[int] = set()
    for item in items:
        _document_entities_text(task, item)
        document_id = item.payload.get("document_id")
        if document_id is not None:
            if type(document_id) is not int or document_id <= 0:
                raise ValidationError("Paper source document IDs must be positive integers")
            document_ids.add(document_id)
    if document_ids:
        allowed_ids: set[int] = set()
        for batch in _chunked(sorted(document_ids)):
            allowed_ids.update(
                document_id
                for (document_id,) in db.query(Document.id)
                .filter(Document.project_id == task.project_id, Document.id.in_(batch))
                .all()
            )
        if allowed_ids != document_ids:
            raise ValidationError("All referenced paper documents must belong to this project")


def _validate_document_entity_output(
    task: models.TaskVersion, item: models.DatasetItem, output: object,
) -> None:
    text = _document_entities_text(task, item)
    entities = output.get("entities") if isinstance(output, dict) else None
    if not isinstance(entities, list):
        raise ValidationError("Paper entity annotations must contain an entities array")

    # Browser selections use UTF-16 code units. Pin that convention in the task
    # instead of borrowing the legacy corpus's Unicode code-point offsets.
    # Only complete Unicode characters are valid selection boundaries.
    boundaries = {0}
    cursor = 0
    for character in text:
        cursor += 2 if ord(character) > 0xFFFF else 1
        boundaries.add(cursor)
    allowed_labels = task.label_rules.get("values", [])
    for index, entity in enumerate(entities, start=1):
        if not isinstance(entity, dict):
            raise ValidationError(f"Entity {index} must contain start, end, and label")
        start, end, label = entity.get("start"), entity.get("end"), entity.get("label")
        if type(start) is not int or type(end) is not int or start >= end:
            raise ValidationError(f"Entity {index} must have integer offsets with start < end")
        if start not in boundaries or end not in boundaries:
            raise ValidationError(
                f"Entity {index} offsets must stay within the pinned paper text "
                "and cannot split a Unicode character"
            )
        if not isinstance(label, str) or not label.strip():
            raise ValidationError(f"Entity {index} must have a nonempty label")
        if (allowed_labels or task.label_rules.get("closed_set")) and label not in allowed_labels:
            raise ValidationError(f"Entity {index} label {label!r} is not allowed by this task")




def _round_creation_replay(
    db: Session, data: schemas.AnnotationRoundCreate, actor: User, request_hash: str
) -> models.AnnotationRound | None:
    if data.request_key is None:
        return None
    existing = (
        db.query(models.AnnotationRound)
        .filter(
            models.AnnotationRound.project_id == data.project_id,
            models.AnnotationRound.created_by_user_id == actor.id,
            models.AnnotationRound.request_key == data.request_key,
        )
        .populate_existing()
        .first()
    )
    if existing is not None and existing.request_hash != request_hash:
        raise ConflictError("The round request key was already used with different inputs")
    return existing


def create_annotation_round(
    db: Session,
    data: schemas.AnnotationRoundCreate,
    actor: User,
    *,
    annotators_locked: bool = False,
) -> models.AnnotationRound:
    request_hash = _canonical_hash({
        **data.model_dump(exclude={"request_key"}),
        "annotator_user_ids": sorted(data.annotator_user_ids),
    })
    existing = _round_creation_replay(db, data, actor, request_hash)
    if existing is not None:
        return existing
    if len(data.annotator_user_ids) != len(set(data.annotator_user_ids)):
        raise ValidationError("annotator_user_ids must be unique")
    if data.annotator_user_ids and data.open_to_all_annotators:
        raise ValidationError("Choose explicit annotators or an open round, not both")
    if not data.annotator_user_ids and not data.open_to_all_annotators:
        raise ValidationError(
            "Annotation rounds require explicit annotators or open_to_all_annotators"
        )
    project = _project(db, data.project_id)
    if annotators_locked:
        _validate_locked_round_annotators(
            db, project.workspace_id, data.annotator_user_ids
        )
    else:
        _lock_round_annotators_and_workspace(
            db, project.workspace_id, data.annotator_user_ids
        )
    db.query(Project.id).filter(Project.id == data.project_id).with_for_update().one()
    existing = _round_creation_replay(db, data, actor, request_hash)
    if existing is not None:
        return existing
    dataset = _scoped(
        db,
        models.DatasetVersion,
        data.dataset_version_id,
        data.project_id,
        "Dataset version",
    )
    task = _scoped(db, models.TaskVersion, data.task_version_id, data.project_id, "Task version")
    if data.parent_round_id is not None:
        parent = _scoped(
            db,
            models.AnnotationRound,
            data.parent_round_id,
            data.project_id,
            "Parent annotation round",
        )
        if parent.task_version_id != task.id:
            raise ValidationError("Parent annotation round must use the same task version")
    cycle = None
    if data.cycle_id is not None:
        cycle = _scoped(db, models.LearningCycle, data.cycle_id, data.project_id, "Learning cycle")
        if cycle.source_dataset_version_id != dataset.id or cycle.task_version_id != task.id:
            raise ValidationError("Annotation round must match its learning cycle")
        if cycle.status == "cancelled":
            raise ConflictError("Cannot create an annotation round on a cancelled learning cycle")
    if data.guideline_revision_id is not None:
        guideline = _scoped(
            db,
            models.GuidelineRevision,
            data.guideline_revision_id,
            data.project_id,
            "Guideline revision",
        )
        if guideline.task_version_id != task.id:
            raise ValidationError("Guideline revision must use the annotation task version")
        if guideline.status == "retired":
            raise ConflictError(
                "Cannot create an annotation round with a retired guideline revision"
            )
    selection_set = None
    selection_run = None
    if data.selection_set_version_id is not None:
        selection_set = _scoped(
            db,
            models.SelectionSetVersion,
            data.selection_set_version_id,
            data.project_id,
            "Selection set version",
        )
        selection_run = _scoped(
            db,
            models.SelectionRun,
            selection_set.selection_run_id,
            data.project_id,
            "Selection run",
        )
        if (
            selection_run.dataset_version_id != dataset.id
            or selection_run.task_version_id != task.id
        ):
            raise ValidationError("Selection set must use the annotation task and dataset")
        if selection_run.cycle_id != data.cycle_id:
            raise ValidationError("Selection set must belong to the annotation round's exact cycle")

    governing_mode_keys: list[str] = []
    if cycle is not None and cycle.operating_mode:
        governing_mode_keys.append(cycle.operating_mode)
    if selection_run is not None and selection_run.operating_mode:
        governing_mode_keys.append(selection_run.operating_mode)
    for mode_key in governing_mode_keys:
        mode = operating_modes.get(mode_key)
        if mode.lock_assistance_policy and data.assistance_policy != mode.default_assistance_policy:
            raise ValidationError(
                f"Operating mode {mode.key!r} locks assistance_policy to "
                f"{mode.default_assistance_policy!r}"
            )
    if data.reannotation_mode == "targeted_subset" and selection_set is None:
        raise ValidationError("targeted_subset rounds require a selection_set_version_id")
    if data.feedback_set_version_id is not None:
        feedback_set = _scoped(
            db,
            models.FeedbackSetVersion,
            data.feedback_set_version_id,
            data.project_id,
            "Feedback set version",
        )
        if feedback_set.dataset_version_id != dataset.id or feedback_set.task_version_id != task.id:
            raise ValidationError("Feedback set must use the annotation task and dataset")
        feedback_run = _scoped(
            db,
            models.FeedbackRun,
            feedback_set.feedback_run_id,
            data.project_id,
            "Feedback run",
        )
        if feedback_run.cycle_id != data.cycle_id:
            raise ValidationError("Feedback set must belong to the annotation round's exact cycle")
    elif data.assistance_policy != "blind":
        raise ValidationError("Assisted annotation rounds require a pinned feedback set version")

    if _uses_document_entities(task):
        _validate_document_entity_source(db, task, dataset, selection_set)

    if data.assistance_policy != "blind":
        lock_holdout_policy(db, data.project_id)
        source_items, selected_ids = _dataset_items_for_selection(
            db,
            project_id=data.project_id,
            dataset_version_id=dataset.id,
            selection_set=selection_set,
        )
        if selection_set is not None and len(source_items) != len(selected_ids):
            raise ValidationError("Selected items must belong to the round's pinned source dataset")
        validate_annotation_assistance(db, source_items, task.id, data.assistance_policy)

    if data.reannotation_mode == "unassigned":
        if selection_set is not None:
            raise ValidationError("Unassigned rounds cannot use a selection set")
        if data.assistance_policy != "blind":
            raise ValidationError("Unassigned rounds must use blind annotation")
        (
            db.query(models.TaskVersion)
            .filter(models.TaskVersion.id == task.id)
            .with_for_update()
            .one()
        )

    source_item_ids: list[int] = []
    if selection_set is None:
        available_items = db.query(models.DatasetItem.id).filter(
            models.DatasetItem.dataset_version_id == dataset.id,
        )
        if data.reannotation_mode == "unassigned":
            covered_keys = (
                db.query(models.DatasetItem.stable_key)
                .join(
                    models.DatasetVersion,
                    models.DatasetItem.dataset_version_id == models.DatasetVersion.id,
                )
                .join(models.RoundItem, models.RoundItem.dataset_item_id == models.DatasetItem.id)
                .join(
                    models.AnnotationRound,
                    models.RoundItem.annotation_round_id == models.AnnotationRound.id,
                )
                .filter(
                    models.DatasetVersion.dataset_id == dataset.dataset_id,
                    models.AnnotationRound.task_version_id == task.id,
                    models.AnnotationRound.status != "cancelled",
                )
            )
            available_items = available_items.filter(
                models.DatasetItem.stable_key.notin_(covered_keys),
            )
        source_item_ids = [
            item_id for (item_id,) in available_items.order_by(models.DatasetItem.id).all()
        ]
    if not (selection_set.items if selection_set is not None else source_item_ids):
        raise ValidationError(
            "No unassigned source items remain"
            if data.reannotation_mode == "unassigned"
            else "Annotation rounds require at least one source item"
        )

    sequence = _next_sequence(
        db,
        models.AnnotationRound,
        data.project_id,
        cycle_id=data.cycle_id,
    )
    annotation_round = models.AnnotationRound(
        **data.model_dump(),
        request_hash=request_hash if data.request_key is not None else None,
        sequence=sequence,
        created_by_user_id=actor.id,
    )
    db.add(annotation_round)
    db.flush()

    if selection_set is not None:
        item_payloads = selection_set.items
        for selected in item_payloads:
            db.add(
                models.RoundItem(
                    project_id=data.project_id,
                    annotation_round_id=annotation_round.id,
                    dataset_item_id=selected["dataset_item_id"],
                    selection_rank=selected.get("rank"),
                    selection_score=selected.get("score"),
                    selection_probability=selected.get("probability"),
                    selection_reason=selected.get("reason") or {},
                    metadata_={},
                )
            )
    elif data.reannotation_mode in ("full_dataset", "unassigned"):
        for item_id in source_item_ids:
            db.add(
                models.RoundItem(
                    project_id=data.project_id,
                    annotation_round_id=annotation_round.id,
                    dataset_item_id=item_id,
                    selection_reason={
                        "strategy": (
                            "unassigned" if data.reannotation_mode == "unassigned" else "all"
                        )
                    },
                    metadata_={},
                )
            )
    _commit(db, "Could not create the annotation round")
    db.refresh(annotation_round)
    return annotation_round


def list_annotation_rounds(
    db: Session, project_id: int, cycle_id: int | None = None,
    *, limit: int | None = None, offset: int = 0,
) -> list[models.AnnotationRound]:
    _project(db, project_id)
    query = db.query(models.AnnotationRound).filter(models.AnnotationRound.project_id == project_id)
    if cycle_id is not None:
        _scoped(db, models.LearningCycle, cycle_id, project_id, "Learning cycle")
        query = query.filter(models.AnnotationRound.cycle_id == cycle_id)
    return query.order_by(models.AnnotationRound.created_at, models.AnnotationRound.id).offset(
        offset
    ).limit(limit).all()


def get_annotation_round(
    db: Session,
    annotation_round_id: int,
    *, actor: User | None = None,
) -> models.AnnotationRound:
    query = db.query(models.AnnotationRound).filter(
        models.AnnotationRound.id == annotation_round_id
    )
    if actor is not None and not actor.is_superuser:
        query = query.join(Project, Project.id == models.AnnotationRound.project_id).join(
            WorkspaceMember, WorkspaceMember.workspace_id == Project.workspace_id,
        ).filter(WorkspaceMember.user_id == actor.id)
    annotation_round = query.first()
    if annotation_round is None:
        raise NotFoundError("Annotation round not found")
    return annotation_round


def require_annotation_round_actor_access(
    db: Session,
    annotation_round: models.AnnotationRound,
    actor: User,
) -> models.AnnotationRound:
    _resolve_round_history_annotator_id(
        db,
        annotation_round=annotation_round,
        project_id=annotation_round.project_id,
        actor=actor,
        annotator_user_id=None,
    )
    return annotation_round


def get_round_work_context(
    db: Session,
    annotation_round: models.AnnotationRound,
    actor: User,
) -> dict:
    require_annotation_round_actor_access(db, annotation_round, actor)
    return _round_work_context_payload(db, annotation_round)


def _round_work_context_payload(
    db: Session,
    annotation_round: models.AnnotationRound,
    *,
    references: _RoundContextReferences | None = None,
) -> dict:
    project = references.project if references else _project(db, annotation_round.project_id)
    task_version = references.task_version if references else _scoped(
        db,
        models.TaskVersion,
        annotation_round.task_version_id,
        annotation_round.project_id,
        "Task version",
    )
    task = references.task if references else _scoped(
        db,
        models.TaskDefinition,
        task_version.task_definition_id,
        annotation_round.project_id,
        "Task definition",
    )

    cycle_payload = None
    if annotation_round.cycle_id is not None:
        cycle = references.cycle if references else _scoped(
            db,
            models.LearningCycle,
            annotation_round.cycle_id,
            annotation_round.project_id,
            "Learning cycle",
        )
        if cycle is None or cycle.project_id != project.id:
            raise NotFoundError("Learning cycle not found")
        if cycle.task_version_id != task_version.id:
            raise ValidationError("Annotation round cycle does not match its pinned task version")
        cycle_payload = {
            "id": cycle.id,
            "name": cycle.name,
            "sequence": cycle.sequence,
        }

    guideline_payload = None
    if annotation_round.guideline_revision_id is not None:
        revision = references.revision if references else _scoped(
            db,
            models.GuidelineRevision,
            annotation_round.guideline_revision_id,
            annotation_round.project_id,
            "Guideline revision",
        )
        if revision is None or revision.project_id != project.id:
            raise NotFoundError("Guideline revision not found")
        guideline = references.guideline if references else _scoped(
            db,
            models.Guideline,
            revision.guideline_id,
            annotation_round.project_id,
            "Guideline",
        )
        if guideline is None or guideline.project_id != project.id:
            raise NotFoundError("Guideline not found")
        if revision.task_version_id != task_version.id or guideline.task_definition_id != task.id:
            raise ValidationError(
                "Annotation round guideline does not match its pinned task version"
            )
        guideline_payload = {
            "guideline_id": guideline.id,
            "guideline_revision_id": revision.id,
            "name": guideline.name,
            "version_number": revision.version_number,
            "status": revision.status,
            "markdown": revision.markdown,
        }

    return {
        "project": {
            "id": project.id,
            "name": project.name,
        },
        "round": {
            "id": annotation_round.id,
            "created_at": annotation_round.created_at,
            "updated_at": annotation_round.updated_at,
            "project_id": annotation_round.project_id,
            "name": annotation_round.name,
            "sequence": annotation_round.sequence,
            "dataset_version_id": annotation_round.dataset_version_id,
            "task_version_id": annotation_round.task_version_id,
            "assistance_policy": annotation_round.assistance_policy,
            "feedback_available": (
                annotation_round.feedback_set_version_id is not None
                and annotation_round.assistance_policy != "blind"
            ),
            "status": annotation_round.status,
            "opened_at": annotation_round.opened_at,
            "closed_at": annotation_round.closed_at,
        },
        "task": {
            "id": task.id,
            "key": task.key,
            "name": task.name,
        },
        "task_version": task_version,
        "cycle": cycle_payload,
        "guideline": guideline_payload,
    }


def list_workspace_round_work_contexts(
    db: Session,
    *,
    workspace_id: int,
    actor: User,
    limit: int = 100,
    offset: int = 0,
) -> list[dict]:
    eligible_projects = _workspace_projects_with_modules(
        db,
        workspace_id=workspace_id,
        required_modules={"annotate"},
    )
    project_ids = [project.id for project, _modules in eligible_projects]
    if not project_ids:
        return []

    if len(project_ids) <= 500:
        project_filter = models.AnnotationRound.project_id.in_(project_ids)
    else:
        project_filter = models.AnnotationRound.project_id.in_(
            _array_values(db, project_ids, integer=True)
        )

    rounds = (
        db.query(
            models.AnnotationRound, Project, models.TaskVersion, models.TaskDefinition,
            models.LearningCycle, models.GuidelineRevision, models.Guideline,
        )
        .join(Project, Project.id == models.AnnotationRound.project_id)
        .join(models.TaskVersion, models.TaskVersion.id == models.AnnotationRound.task_version_id)
        .join(models.TaskDefinition,
              models.TaskDefinition.id == models.TaskVersion.task_definition_id)
        .outerjoin(models.LearningCycle,
                   models.LearningCycle.id == models.AnnotationRound.cycle_id)
        .outerjoin(models.GuidelineRevision,
                   models.GuidelineRevision.id == models.AnnotationRound.guideline_revision_id)
        .outerjoin(models.Guideline, models.Guideline.id == models.GuidelineRevision.guideline_id)
        .filter(
            project_filter,
            models.AnnotationRound.status == "open",
        )
        .order_by(
            models.AnnotationRound.opened_at.desc(),
            models.AnnotationRound.id.desc(),
        )
        .yield_per(100)
    )
    contexts = []
    visible_count = 0
    for annotation_round, project, task_version, task, cycle, revision, guideline in rounds:
        if not annotation_round.open_to_all_annotators and actor.id not in (
            annotation_round.annotator_user_ids
        ):
            continue
        visible_count += 1
        if visible_count <= offset:
            continue
        if task_version.project_id != project.id or task.project_id != project.id:
            raise ValidationError("Annotation round task does not belong to its project")
        contexts.append(_round_work_context_payload(
            db, annotation_round, references=_RoundContextReferences(
                project, task_version, task, cycle, revision, guideline,
            ),
        ))
        if len(contexts) == limit:
            break
    return contexts


def build_round_work_item_identity(
    db: Session,
    annotation_round: models.AnnotationRound,
    round_item: models.RoundItem,
    *,
    actor: User | None = None,
) -> schemas.RoundWorkItemIdentityRead:
    identity = schemas.RoundWorkItemIdentityRead.model_validate(round_item)
    if (
        annotation_round.assistance_policy == "blind"
        and actor is not None
        and not _actor_has_role(
            db,
            project_id=annotation_round.project_id,
            actor=actor,
            minimum_role="manager",
        )
    ):
        return identity.model_copy(
            update={
                "selection_score": None,
                "selection_reason": {"redacted": "blind_round"},
            }
        )
    return identity


def load_round_work(
    db: Session,
    project_id: int,
    annotation_round_id: int,
    actor: User,
    *,
    limit: int | None = None,
    offset: int = 0,
) -> list[tuple[schemas.RoundWorkItemIdentityRead, models.DatasetItem]]:
    annotation_round = _scoped(
        db,
        models.AnnotationRound,
        annotation_round_id,
        project_id,
        "Annotation round",
    )
    raw_items = list_round_work_items(
        db,
        project_id,
        annotation_round_id,
        limit=limit,
        offset=offset,
    )
    has_manager_bypass = _actor_has_role(
        db,
        project_id=project_id,
        actor=actor,
        minimum_role="manager",
    )
    redact_blind = annotation_round.assistance_policy == "blind" and not has_manager_bypass
    results: list[tuple[schemas.RoundWorkItemIdentityRead, models.DatasetItem]] = []
    for round_item, dataset_item in raw_items:
        identity = schemas.RoundWorkItemIdentityRead.model_validate(round_item)
        if redact_blind:
            identity = identity.model_copy(
                update={
                    "selection_score": None,
                    "selection_reason": {"redacted": "blind_round"},
                }
            )
        results.append((identity, dataset_item))
    return results


def list_round_items(
    db: Session, project_id: int, annotation_round_id: int,
    *, limit: int | None = None, offset: int = 0,
) -> list[models.RoundItem]:
    _scoped(
        db,
        models.AnnotationRound,
        annotation_round_id,
        project_id,
        "Annotation round",
    )
    return (
        db.query(models.RoundItem)
        .filter(models.RoundItem.annotation_round_id == annotation_round_id)
        .order_by(models.RoundItem.selection_rank, models.RoundItem.id)
        .offset(offset)
        .limit(limit)
        .all()
    )


def list_round_work_items(
    db: Session,
    project_id: int,
    annotation_round_id: int,
    *, limit: int | None = None, offset: int = 0,
) -> list[tuple[models.RoundItem, models.DatasetItem]]:
    annotation_round = _scoped(
        db,
        models.AnnotationRound,
        annotation_round_id,
        project_id,
        "Annotation round",
    )
    invalid_item = (
        db.query(models.RoundItem.id)
        .outerjoin(models.DatasetItem, models.DatasetItem.id == models.RoundItem.dataset_item_id)
        .filter(
            models.RoundItem.project_id == project_id,
            models.RoundItem.annotation_round_id == annotation_round.id,
            or_(models.DatasetItem.id.is_(None), models.DatasetItem.project_id != project_id,
                models.DatasetItem.dataset_version_id != annotation_round.dataset_version_id),
        )
        .first()
    )
    if invalid_item is not None:
        raise ValidationError(
            "Annotation round item lineage does not match its pinned dataset version"
        )
    work_items = (
        db.query(models.RoundItem, models.DatasetItem)
        .join(
            models.DatasetItem,
            models.DatasetItem.id == models.RoundItem.dataset_item_id,
        )
        .filter(
            models.RoundItem.project_id == project_id,
            models.RoundItem.annotation_round_id == annotation_round.id,
            models.DatasetItem.project_id == project_id,
            models.DatasetItem.dataset_version_id == annotation_round.dataset_version_id,
        )
        .order_by(models.RoundItem.selection_rank, models.RoundItem.id)
        .offset(offset)
        .limit(limit)
        .all()
    )
    validate_annotation_assistance(
        db,
        [item for _round_item, item in work_items],
        annotation_round.task_version_id,
        annotation_round.assistance_policy,
    )
    return work_items


def _resolve_round_history_annotator_id(
    db: Session,
    *,
    annotation_round: models.AnnotationRound,
    project_id: int,
    actor: User,
    annotator_user_id: int | None,
) -> int | None:
    if _actor_has_role(
        db,
        project_id=project_id,
        actor=actor,
        minimum_role="manager",
    ):
        return annotator_user_id
    if annotator_user_id is not None and annotator_user_id != actor.id:
        raise ForbiddenError("Only managers may view another annotator's round history")
    if (
        not annotation_round.open_to_all_annotators
        and actor.id not in annotation_round.annotator_user_ids
    ):
        raise ForbiddenError("Current user is not assigned to this annotation round")
    if annotation_round.status not in {"open", "closed"}:
        raise ForbiddenError("Draft and cancelled rounds are accessible only to managers")
    return actor.id


def list_round_annotation_decisions(
    db: Session,
    project_id: int,
    annotation_round_id: int,
    actor: User,
    annotator_user_id: int | None = None,
    *, limit: int | None = None, offset: int = 0,
) -> list[models.RoundAnnotationDecision]:
    annotation_round = _scoped(
        db,
        models.AnnotationRound,
        annotation_round_id,
        project_id,
        "Annotation round",
    )
    scoped_annotator_id = _resolve_round_history_annotator_id(
        db,
        annotation_round=annotation_round,
        project_id=project_id,
        actor=actor,
        annotator_user_id=annotator_user_id,
    )
    query = (
        db.query(models.RoundAnnotationDecision)
        .join(
            models.RoundItem,
            models.RoundItem.id == models.RoundAnnotationDecision.round_item_id,
        )
        .filter(
            models.RoundItem.annotation_round_id == annotation_round.id,
            models.RoundAnnotationDecision.project_id == project_id,
        )
    )
    if scoped_annotator_id is not None:
        query = query.filter(
            models.RoundAnnotationDecision.annotator_user_id == scoped_annotator_id
        )
    return query.order_by(
        models.RoundAnnotationDecision.created_at,
        models.RoundAnnotationDecision.id,
    ).offset(offset).limit(limit).all()


def list_round_submissions(
    db: Session,
    project_id: int,
    annotation_round_id: int,
    actor: User,
    annotator_user_id: int | None = None,
    *, limit: int | None = None, offset: int = 0,
) -> list[models.RoundSubmission]:
    annotation_round = _scoped(
        db,
        models.AnnotationRound,
        annotation_round_id,
        project_id,
        "Annotation round",
    )
    scoped_annotator_id = _resolve_round_history_annotator_id(
        db,
        annotation_round=annotation_round,
        project_id=project_id,
        actor=actor,
        annotator_user_id=annotator_user_id,
    )
    query = db.query(models.RoundSubmission).filter(
        models.RoundSubmission.annotation_round_id == annotation_round.id,
        models.RoundSubmission.project_id == project_id,
    )
    if scoped_annotator_id is not None:
        query = query.filter(models.RoundSubmission.annotator_user_id == scoped_annotator_id)
    return query.order_by(
        models.RoundSubmission.submitted_at,
        models.RoundSubmission.id,
    ).offset(offset).limit(limit).all()


def update_annotation_round_assignees(
    db: Session,
    project_id: int,
    annotation_round_id: int,
    data: schemas.AnnotationRoundAssigneesUpdate,
    *,
    annotators_locked: bool = False,
) -> models.AnnotationRound:
    user_ids = data.annotator_user_ids
    if len(user_ids) != len(set(user_ids)):
        raise ValidationError("annotator_user_ids must be unique")
    if bool(user_ids) == data.open_to_all_annotators:
        raise ValidationError("Choose explicit annotators or an open round")
    project = _project(db, project_id)
    if annotators_locked:
        _validate_locked_round_annotators(db, project.workspace_id, user_ids)
    else:
        _lock_round_annotators_and_workspace(db, project.workspace_id, user_ids)
    annotation_round = db.query(models.AnnotationRound).filter(
        models.AnnotationRound.id == annotation_round_id,
        models.AnnotationRound.project_id == project_id,
    ).populate_existing().with_for_update().first()
    if annotation_round is None:
        raise NotFoundError("Annotation round not found")
    if annotation_round.status not in {"draft", "open"}:
        raise ConflictError("Only draft or open rounds can change annotators")
    annotation_round.annotator_user_ids = list(user_ids)
    annotation_round.open_to_all_annotators = data.open_to_all_annotators
    _commit(db, "Could not update round annotators")
    db.refresh(annotation_round)
    return annotation_round


def _lock_round_for_open_transition(
    db: Session,
    project_id: int,
    annotation_round_id: int,
    *,
    locked_user_ids: Iterable[int] | None,
) -> tuple[Project, models.AnnotationRound, list[int]]:
    if locked_user_ids is not None:
        locked_set = set(locked_user_ids)
        project = (
            db.query(Project)
            .filter(Project.id == project_id)
            .populate_existing()
            .with_for_update()
            .first()
        )
        if project is None:
            raise NotFoundError("Project not found")
        annotation_round = (
            db.query(models.AnnotationRound)
            .filter(
                models.AnnotationRound.id == annotation_round_id,
                models.AnnotationRound.project_id == project_id,
            )
            .populate_existing()
            .with_for_update()
            .first()
        )
        if annotation_round is None:
            raise NotFoundError("Annotation round not found")
        actual_ids = list(annotation_round.annotator_user_ids or [])
        if set(actual_ids) - locked_set:
            db.rollback()
            raise RoundAssigneesChangedError(
                "Annotation round assignments changed; retry the transition"
            )
        return project, annotation_round, actual_ids

    for _attempt in range(3):
        candidate = (
            db.query(models.AnnotationRound)
            .filter(
                models.AnnotationRound.id == annotation_round_id,
                models.AnnotationRound.project_id == project_id,
            )
            .populate_existing()
            .first()
        )
        if candidate is None:
            raise NotFoundError("Annotation round not found")
        candidate_ids = sorted(set(candidate.annotator_user_ids or []))
        project = (
            db.query(Project)
            .filter(Project.id == project_id)
            .populate_existing()
            .first()
        )
        if project is None:
            raise NotFoundError("Project not found")
        if candidate_ids:
            for batch in _chunked(candidate_ids):
                (
                    db.query(User)
                    .filter(User.id.in_(batch))
                    .order_by(User.id)
                    .populate_existing()
                    .with_for_update()
                    .all()
                )
        workspace_service.lock_workspace_for_share(db, project.workspace_id)
        if candidate_ids:
            for batch in _chunked(candidate_ids):
                (
                    db.query(WorkspaceMember)
                    .filter(
                        WorkspaceMember.workspace_id == project.workspace_id,
                        WorkspaceMember.user_id.in_(batch),
                    )
                    .order_by(WorkspaceMember.workspace_id, WorkspaceMember.user_id)
                    .populate_existing()
                    .with_for_update()
                    .all()
                )
        locked_project = (
            db.query(Project)
            .filter(Project.id == project_id)
            .populate_existing()
            .with_for_update()
            .first()
        )
        if locked_project is None:
            raise NotFoundError("Project not found")
        annotation_round = (
            db.query(models.AnnotationRound)
            .filter(
                models.AnnotationRound.id == annotation_round_id,
                models.AnnotationRound.project_id == project_id,
            )
            .populate_existing()
            .with_for_update()
            .first()
        )
        if annotation_round is None:
            raise NotFoundError("Annotation round not found")
        actual_ids = list(annotation_round.annotator_user_ids or [])
        if (
            locked_project.workspace_id != project.workspace_id
            or set(actual_ids) - set(candidate_ids)
        ):
            db.rollback()
            continue
        return locked_project, annotation_round, actual_ids

    raise ConflictError("Annotation round assignments changed; retry the transition")


def _require_real_feedback_for_assisted_round(
    db: Session, annotation_round: models.AnnotationRound
) -> None:
    """Refuse an assisted round whose pinned set has only placeholders for its items."""
    if annotation_round.feedback_set_version_id is None:
        return
    real_prediction = (
        db.query(models.FeedbackCandidate.id)
        .join(
            models.RoundItem,
            models.RoundItem.dataset_item_id == models.FeedbackCandidate.dataset_item_id,
        )
        .filter(
            models.RoundItem.annotation_round_id == annotation_round.id,
            models.FeedbackCandidate.feedback_set_version_id
            == annotation_round.feedback_set_version_id,
            models.FeedbackCandidate.output_is_placeholder.is_(False),
        )
        .first()
    )
    if real_prediction is None:
        raise ValidationError(
            "The pinned feedback set has no real predictions for this round's items, only "
            "placeholders. Open the round blind or pin a feedback set with predictions."
        )


def transition_annotation_round(
    db: Session,
    project_id: int,
    annotation_round_id: int,
    status: str,
    *,
    locked_user_ids: Iterable[int] | None = None,
) -> models.AnnotationRound:
    if status == "open":
        project, annotation_round, actual_ids = _lock_round_for_open_transition(
            db,
            project_id,
            annotation_round_id,
            locked_user_ids=locked_user_ids,
        )
        _validate_locked_round_annotators(db, project.workspace_id, actual_ids)
        if not annotation_round.open_to_all_annotators and not actual_ids:
            raise ValidationError(
                "Annotation rounds require explicit active annotators or "
                "open_to_all_annotators"
            )
    else:
        annotation_round = (
            db.query(models.AnnotationRound)
            .filter(
                models.AnnotationRound.id == annotation_round_id,
                models.AnnotationRound.project_id == project_id,
            )
            .populate_existing()
            .with_for_update()
            .first()
        )
        if annotation_round is None:
            raise NotFoundError("Annotation round not found")
    allowed = {
        "draft": {"open", "cancelled"},
        "open": {"closed", "cancelled"},
        "closed": set(),
        "cancelled": set(),
    }
    if status not in allowed.get(annotation_round.status, set()):
        raise ConflictError(
            f"Cannot transition annotation round from {annotation_round.status} to {status}"
        )
    if status == "open":
        if annotation_round.cycle_id is not None:
            cycle = (
                db.query(models.LearningCycle)
                .filter(
                    models.LearningCycle.id == annotation_round.cycle_id,
                    models.LearningCycle.project_id == project_id,
                )
                .populate_existing()
                .first()
            )
            if cycle is None:
                raise NotFoundError("Learning cycle not found")
            if cycle.status == "cancelled":
                raise ConflictError(
                    "Cannot open an annotation round on a cancelled learning cycle"
                )
        if annotation_round.guideline_revision_id is not None:
            guideline_revision = (
                db.query(models.GuidelineRevision)
                .filter(
                    models.GuidelineRevision.id == annotation_round.guideline_revision_id,
                    models.GuidelineRevision.project_id == project_id,
                )
                .populate_existing()
                .first()
            )
            if guideline_revision is None:
                raise NotFoundError("Guideline revision not found")
            if guideline_revision.status == "retired":
                raise ConflictError(
                    "Cannot open an annotation round with a retired guideline revision"
                )
        has_items = (
            db.query(models.RoundItem.id)
            .filter(models.RoundItem.annotation_round_id == annotation_round.id)
            .first()
        )
        if has_items is None:
            raise ValidationError("An annotation round must contain items before it opens")
        if annotation_round.assistance_policy != "blind":
            list_round_work_items(db, project_id, annotation_round.id)
            _require_real_feedback_for_assisted_round(db, annotation_round)
        annotation_round.opened_at = datetime.now(UTC)
    elif status == "closed":
        round_item_ids = {
            item_id
            for (item_id,) in db.query(models.RoundItem.id)
            .filter(models.RoundItem.annotation_round_id == annotation_round.id)
            .all()
        }
        submissions = (
            db.query(models.RoundSubmission)
            .filter(models.RoundSubmission.annotation_round_id == annotation_round.id)
            .all()
        )
        submitted_decisions = _scoped_many(
            db, models.RoundAnnotationDecision,
            (decision_id for submission in submissions for decision_id in submission.decision_ids),
            project_id, "Submitted annotation decision",
        )
        human_decisions = [
            decision
            for decision in submitted_decisions.values()
            if decision.decision_kind != "adjudication"
        ]
        submitted_item_ids = {decision.round_item_id for decision in human_decisions}
        if not submissions or submitted_item_ids != round_item_ids:
            raise ValidationError(
                "A round can close only after finalized submissions cover every item"
            )
        for annotator_id in annotation_round.annotator_user_ids or []:
            submitted_ids = {
                decision.round_item_id for decision in human_decisions
                if decision.annotator_user_id == annotator_id
            }
            if submitted_ids != round_item_ids:
                raise ValidationError("Every assigned annotator must submit every round item")
        annotation_round.closed_at = datetime.now(UTC)
    elif status == "cancelled":
        annotation_round.closed_at = datetime.now(UTC)
    annotation_round.status = status
    _commit(db, "Could not transition the annotation round")
    db.refresh(annotation_round)
    return annotation_round


def _should_upsert_egl_from_round_decision(
    db: Session,
    *,
    annotation_round: models.AnnotationRound,
    data: schemas.AnnotationDecisionCreate,
    decision: models.RoundAnnotationDecision,
) -> bool:
    if decision.is_initial_checkpoint and not decision.error_tags and (
        decision.decision_kind == "annotation"
    ):
        return False

    from al_medlit.workflow import access
    from al_medlit.workspace.capability_service import effective_capabilities_for_workspace

    project = db.get(Project, annotation_round.project_id)
    if project is None or project.workspace_id is None:
        return False
    ws_caps = effective_capabilities_for_workspace(db, project.workspace_id)
    if "co_learning" not in ws_caps:
        return False
    eff_modules = access.effective_project_modules_for_capabilities(project, ws_caps)
    if not ({"learning", "guidelines"} & eff_modules):
        return False

    if decision.error_tags:
        return True
    if decision.decision_kind in {"correction", "adjudication"}:
        return True
    if data.feedback_decision is not None and data.feedback_decision.decision in {
        "modified",
        "rejected",
    }:
        return True

    mode_keys: list[str] = []
    if annotation_round.cycle_id is not None:
        cycle = db.get(models.LearningCycle, annotation_round.cycle_id)
        if cycle is not None and cycle.operating_mode:
            mode_keys.append(cycle.operating_mode)
    if annotation_round.selection_set_version_id is not None:
        sel_set = db.get(models.SelectionSetVersion, annotation_round.selection_set_version_id)
        if sel_set is not None:
            sel_run = db.get(models.SelectionRun, sel_set.selection_run_id)
            if sel_run is not None and sel_run.operating_mode:
                mode_keys.append(sel_run.operating_mode)

    return any(
        mode_key in operating_modes and operating_modes.get(mode_key).enable_error_tagging
        for mode_key in mode_keys
    )


def create_annotation_decision(
    db: Session, data: schemas.AnnotationDecisionCreate, actor: User
) -> models.RoundAnnotationDecision:
    item = _scoped(db, models.RoundItem, data.round_item_id, data.project_id, "Round item")
    annotation_round = _scoped(
        db,
        models.AnnotationRound,
        item.annotation_round_id,
        data.project_id,
        "Annotation round",
    )
    if annotation_round.assistance_policy != "blind":
        lock_holdout_policy(db, data.project_id)
    # The decision's foreign key locks this item; take it before the round, as
    # feedback reveal does, so the two cannot deadlock.
    db.query(models.RoundItem.id).filter(models.RoundItem.id == item.id).with_for_update(
        read=True
    ).one()
    annotation_round = _share_lock_round(db, annotation_round.id)
    is_adjudication = data.decision_kind == "adjudication"
    if is_adjudication:
        _require_actor_role(
            db,
            project_id=data.project_id,
            actor=actor,
            minimum_role="manager",
        )
    elif (
        not annotation_round.open_to_all_annotators
        and actor.id not in annotation_round.annotator_user_ids
    ):
        raise ConflictError("Current user is not assigned to this annotation round")
    if annotation_round.status != "open" and not (
        is_adjudication and annotation_round.status == "closed"
    ):
        raise ConflictError(
            "Annotation decisions require an open round; only adjudication may follow closure"
        )
    if annotation_round.assistance_policy != "blind":
        source_item = _scoped(
            db, models.DatasetItem, item.dataset_item_id, data.project_id, "Source item"
        )
        validate_annotation_assistance(
            db, [source_item], annotation_round.task_version_id, annotation_round.assistance_policy
        )
    task_version = _scoped(
        db,
        models.TaskVersion,
        annotation_round.task_version_id,
        data.project_id,
        "Task version",
    )
    _validate_task_output(
        task_version,
        data.output,
        label="Annotation decision",
    )
    if _uses_document_entities(task_version):
        source_item = _scoped(
            db, models.DatasetItem, item.dataset_item_id, data.project_id, "Source item"
        )
        if source_item.dataset_version_id != annotation_round.dataset_version_id:
            raise ValidationError("The paper must belong to the round's pinned source dataset")
        _validate_document_entity_output(task_version, source_item, data.output)
    if data.supersedes_decision_id is not None:
        prior = _scoped(
            db,
            models.RoundAnnotationDecision,
            data.supersedes_decision_id,
            data.project_id,
            "Superseded annotation decision",
        )
        if prior.round_item_id != item.id or prior.annotator_user_id != actor.id:
            raise ValidationError(
                "A revision may only supersede the actor's decision for the same round item"
            )
        already_superseded = (
            db.query(models.RoundAnnotationDecision.id)
            .filter(models.RoundAnnotationDecision.supersedes_decision_id == prior.id)
            .first()
        )
        if already_superseded is not None:
            raise ConflictError("The selected annotation decision was already superseded")
    if item.selection_probability is not None:
        # Sampled items are reviewed because the protocol drew them; the client cannot
        # relabel them as opportunistic and remove them from the estimate.
        if data.review_origin != "protocol_sampled":
            raise ValidationError(
                "Items drawn by the sampling protocol are always protocol_sampled; "
                f"review_origin {data.review_origin!r} is not allowed for this item"
            )
    server_is_initial_checkpoint = False
    if (
        data.decision_kind == "annotation"
        and annotation_round.assistance_policy == "reveal_after_first_pass"
    ):
        has_exposure = (
            db.query(models.FeedbackExposure.id)
            .filter(
                models.FeedbackExposure.project_id == data.project_id,
                models.FeedbackExposure.round_item_id == item.id,
                models.FeedbackExposure.user_id == actor.id,
            )
            .first()
            is not None
        )
        has_prior_decision = (
            db.query(models.RoundAnnotationDecision.id)
            .filter(
                models.RoundAnnotationDecision.project_id == data.project_id,
                models.RoundAnnotationDecision.round_item_id == item.id,
                models.RoundAnnotationDecision.annotator_user_id == actor.id,
            )
            .first()
            is not None
        )
        server_is_initial_checkpoint = not has_exposure and not has_prior_decision
    decision_data = data.model_dump(exclude={"feedback_decision"})
    decision_data["is_initial_checkpoint"] = server_is_initial_checkpoint
    content = {key: value for key, value in decision_data.items() if key != "project_id"}
    decision = models.RoundAnnotationDecision(
        **decision_data,
        annotator_user_id=actor.id,
        content_hash=_canonical_hash(
            {
                **content,
                "annotator_user_id": actor.id,
            }
        ),
    )
    db.add(decision)
    try:
        db.flush()
        if data.feedback_decision is not None:
            create_feedback_decision(db, schemas.FeedbackDecisionCreate(
                project_id=data.project_id,
                feedback_exposure_id=data.feedback_decision.exposure_id,
                round_annotation_decision_id=decision.id,
                decision=data.feedback_decision.decision,
            ), actor, commit=False)
        if _should_upsert_egl_from_round_decision(
            db,
            annotation_round=annotation_round,
            data=data,
            decision=decision,
        ):
            from al_medlit.co_learning.error_guideline_learning.service import (
                upsert_patterns_from_round_decision,
            )

            upsert_patterns_from_round_decision(db, decision, commit=False)
        _commit(db, "Could not add the annotation decision")
    except Exception:
        db.rollback()
        raise
    db.refresh(decision)
    return decision


def create_round_submission(
    db: Session, data: schemas.RoundSubmissionCreate, actor: User
) -> models.RoundSubmission:
    annotation_round = _scoped(
        db,
        models.AnnotationRound,
        data.annotation_round_id,
        data.project_id,
        "Annotation round",
    )
    if annotation_round.assistance_policy != "blind":
        lock_holdout_policy(db, data.project_id)
    annotation_round = _share_lock_round(db, annotation_round.id)
    if len(data.decision_ids) != len(set(data.decision_ids)):
        raise ValidationError("decision_ids must be unique")
    decisions = list(_scoped_many(
        db, models.RoundAnnotationDecision, data.decision_ids,
        data.project_id, "Annotation decision",
    ).values())
    adjudication_only = bool(decisions) and all(
        decision.decision_kind == "adjudication" for decision in decisions
    )
    if any(decision.decision_kind == "adjudication" for decision in decisions):
        _require_actor_role(
            db,
            project_id=data.project_id,
            actor=actor,
            minimum_role="manager",
        )
    if annotation_round.status != "open" and not (
        adjudication_only and annotation_round.status == "closed"
    ):
        raise ConflictError(
            "Only open rounds accept annotation submissions; "
            "closed rounds accept adjudication submissions"
        )
    if (
        not adjudication_only
        and not annotation_round.open_to_all_annotators
        and actor.id not in annotation_round.annotator_user_ids
    ):
        raise ConflictError("Current user is not assigned to this annotation round")
    if len({decision.round_item_id for decision in decisions}) != len(decisions):
        raise ValidationError("A submission must contain only one current decision per item")
    items_by_id = _scoped_many(
        db, models.RoundItem, (decision.round_item_id for decision in decisions),
        data.project_id, "Round item",
    )
    superseded_ids: set[int] = set()
    for batch in _chunked(data.decision_ids):
        superseded_ids.update(decision_id for (decision_id,) in db.query(
            models.RoundAnnotationDecision.supersedes_decision_id,
        ).filter(models.RoundAnnotationDecision.supersedes_decision_id.in_(batch)).all())
    source_items = _scoped_many(
        db, models.DatasetItem,
        (item.dataset_item_id for item in items_by_id.values())
        if annotation_round.assistance_policy != "blind" else (),
        data.project_id, "Source item",
    )
    assisted_items = []
    for decision in decisions:
        item = items_by_id[decision.round_item_id]
        if (
            item.annotation_round_id != annotation_round.id
            or decision.annotator_user_id != actor.id
        ):
            raise ValidationError(
                "Submissions may contain only the actor's decisions from this round"
            )
        if decision.id in superseded_ids:
            raise ValidationError("Submissions cannot include a superseded annotation decision")
        if annotation_round.assistance_policy != "blind":
            assisted_items.append(source_items[item.dataset_item_id])
    validate_annotation_assistance(
        db, assisted_items, annotation_round.task_version_id, annotation_round.assistance_policy
    )
    latest = (
        db.query(func.max(models.RoundSubmission.sequence))
        .filter(
            models.RoundSubmission.annotation_round_id == annotation_round.id,
            models.RoundSubmission.annotator_user_id == actor.id,
        )
        .scalar()
    )
    submission = models.RoundSubmission(
        **data.model_dump(),
        annotator_user_id=actor.id,
        sequence=int(latest or 0) + 1,
        content_hash=_canonical_hash(
            {
                "annotation_round_id": annotation_round.id,
                "annotator_user_id": actor.id,
                "decision_ids": sorted(data.decision_ids),
            }
        ),
    )
    db.add(submission)
    _commit(db, "Could not finalize the round submission")
    db.refresh(submission)
    return submission
