"""Domain operations for the canonical learning workflow."""

import math
import re
from datetime import UTC, datetime

from sqlalchemy.orm import Session

from al_medlit.auth.models import User
from al_medlit.auth.tenancy import has_assignment_bypass
from al_medlit.core.exceptions import (
    ConflictError,
    ForbiddenError,
    ValidationError,
)
from al_medlit.project.models import Project
from al_medlit.workflow import models, schemas
from al_medlit.workflow.acquisition import (
    acquisition_utilities,
    operating_modes,
    protected_pool_splits,
    sampling_laws,
)
from al_medlit.workflow.acquisition.producers import (
    resolve_materializable_signal_producer,
)
from al_medlit.workspace.models import WorkspaceMember

from .common import (
    _canonical_hash,
    _commit,
    _next_sequence,
    _optional_package,
    _project,
    _require_actor_role,
    _scoped,
    _scoped_many,
    _validate_task_output,
)
from .feedback_sets import persist_feedback_set_version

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




def create_learning_cycle(
    db: Session, data: schemas.LearningCycleCreate, actor: User
) -> models.LearningCycle:
    _project(db, data.project_id)
    (
        db.query(Project)
        .filter(Project.id == data.project_id)
        .populate_existing()
        .with_for_update()
        .one()
    )
    task = _scoped(db, models.TaskVersion, data.task_version_id, data.project_id, "Task version")
    dataset = _scoped(
        db,
        models.DatasetVersion,
        data.source_dataset_version_id,
        data.project_id,
        "Dataset version",
    )
    if data.parent_cycle_id is not None:
        parent = _scoped(
            db,
            models.LearningCycle,
            data.parent_cycle_id,
            data.project_id,
            "Parent learning cycle",
        )
        parent_task = _scoped(
            db,
            models.TaskVersion,
            parent.task_version_id,
            data.project_id,
            "Parent task version",
        )
        parent_dataset = _scoped(
            db,
            models.DatasetVersion,
            parent.source_dataset_version_id,
            data.project_id,
            "Parent dataset version",
        )
        if (
            parent_task.task_definition_id != task.task_definition_id
            or parent_dataset.dataset_id != dataset.dataset_id
        ):
            raise ValidationError(
                "Parent cycle must use versions of the same task and dataset identities"
            )
    if data.baseline_model_version_id is not None:
        baseline = _scoped(
            db,
            models.ModelVersion,
            data.baseline_model_version_id,
            data.project_id,
            "Baseline model version",
        )
        if baseline.task_version_id != task.id:
            raise ValidationError("Baseline model must use the cycle task version")
    operating_modes.get(data.operating_mode)
    cycle = models.LearningCycle(
        project_id=data.project_id,
        parent_cycle_id=data.parent_cycle_id,
        name=data.name,
        sequence=_next_sequence(db, models.LearningCycle, data.project_id),
        goal=data.goal,
        operating_mode=data.operating_mode,
        task_version_id=task.id,
        source_dataset_version_id=dataset.id,
        baseline_model_version_id=data.baseline_model_version_id,
        feedback_sources=[source.model_dump(mode="json") for source in data.feedback_sources],
        metadata_=data.metadata,
        created_by_user_id=actor.id,
    )
    db.add(cycle)
    _commit(db, "Could not create the learning cycle")
    db.refresh(cycle)
    return cycle


def list_learning_cycles(db: Session, project_id: int) -> list[models.LearningCycle]:
    _project(db, project_id)
    return (
        db.query(models.LearningCycle)
        .filter(models.LearningCycle.project_id == project_id)
        .order_by(models.LearningCycle.sequence)
        .all()
    )


_CYCLE_TRANSITIONS = {
    "planned": {"active", "cancelled"},
    "active": {"completed", "cancelled"},
    "completed": set(),
    "cancelled": set(),
}
_CYCLE_STAGES = (
    "pool",
    "select",
    "annotate",
    "resolve",
    "reflect",
    "publish_guideline",
    "train",
    "evaluate",
    "complete",
)


def transition_learning_cycle(
    db: Session,
    project_id: int,
    cycle_id: int,
    data: schemas.CycleTransition,
) -> models.LearningCycle:
    cycle = _scoped(db, models.LearningCycle, cycle_id, project_id, "Learning cycle")
    cycle = (
        db.query(models.LearningCycle)
        .filter(models.LearningCycle.id == cycle.id)
        .populate_existing()
        .with_for_update()
        .one()
    )
    if data.status != cycle.status and data.status not in _CYCLE_TRANSITIONS.get(
        cycle.status, set()
    ):
        raise ConflictError(
            f"Cannot transition learning cycle from {cycle.status} to {data.status}"
        )
    current_stage_index = _CYCLE_STAGES.index(cycle.current_stage)
    next_stage_index = _CYCLE_STAGES.index(data.current_stage)
    if data.status == "cancelled":
        if data.current_stage != cycle.current_stage:
            raise ValidationError("Cancelling a cycle cannot change its current stage")
    elif data.status == "completed":
        if data.current_stage != "complete" or cycle.current_stage != "evaluate":
            raise ValidationError("A cycle may complete only from evaluate into the complete stage")
    elif next_stage_index not in {current_stage_index, current_stage_index + 1}:
        raise ValidationError("Learning cycle stages must advance one canonical step at a time")
    if data.status != "completed" and data.current_stage == "complete":
        raise ValidationError("The complete stage requires completed cycle status")
    if cycle.status == "planned" and data.status == "planned" and next_stage_index != 0:
        raise ValidationError("A planned cycle must remain at the pool stage")
    if data.output_training_dataset_version_id is not None:
        output_training_dataset = _scoped(
            db,
            models.TrainingDatasetVersion,
            data.output_training_dataset_version_id,
            project_id,
            "Output training dataset version",
        )
        if (
            output_training_dataset.task_version_id != cycle.task_version_id
            or (
                output_training_dataset.dataset_version_id != cycle.source_dataset_version_id
                and not (
                    (output_training_dataset.preparation_manifest or {}).get("kind")
                    == "training_preparation_v1"
                    and any(
                        source.get("dataset_version_id") == cycle.source_dataset_version_id
                        for source in (
                            output_training_dataset.preparation_manifest.get("sources", [])
                        )
                    )
                )
            )
        ):
            raise ValidationError(
                "Cycle output training data must use the pinned task and dataset versions"
            )
    if data.output_model_version_id is not None:
        output_model = _scoped(
            db,
            models.ModelVersion,
            data.output_model_version_id,
            project_id,
            "Output model version",
        )
        if output_model.task_version_id != cycle.task_version_id:
            raise ValidationError("Cycle output model must use the pinned task version")
        if (
            output_model.training_dataset_version_id is not None
            and data.output_training_dataset_version_id is not None
            and output_model.training_dataset_version_id != data.output_training_dataset_version_id
        ):
            raise ValidationError(
                "Cycle output model must use the recorded output training dataset"
            )
    if data.status != "completed" and (
        data.output_training_dataset_version_id is not None
        or data.output_model_version_id is not None
    ):
        raise ValidationError("Cycle outputs may be attached only on completion")
    if data.status == "completed" and (
        data.output_training_dataset_version_id is None and data.output_model_version_id is None
    ):
        raise ValidationError("A completed learning cycle must record at least one output")
    cycle.status = data.status
    cycle.current_stage = data.current_stage
    cycle.output_training_dataset_version_id = data.output_training_dataset_version_id
    cycle.output_model_version_id = data.output_model_version_id
    _commit(db, "Could not transition the learning cycle")
    db.refresh(cycle)
    return cycle


def _cycle_declares_feedback_source(
    cycle: models.LearningCycle,
    data: schemas.FeedbackRunCreate,
) -> bool:
    if data.producer_type == "registered_model":
        return (
            data.model_version_id is not None
            and cycle.baseline_model_version_id == data.model_version_id
        )
    for source in cycle.feedback_sources or []:
        if source.get("producer_type") != data.producer_type:
            continue
        if data.producer_type != "external_llm":
            return True
        if (
            source.get("provider") == data.provider
            and source.get("external_model_id") == data.external_model_id
            and source.get("exact_revision") == data.exact_revision
        ):
            return True
    return False


def create_feedback_run(
    db: Session, data: schemas.FeedbackRunCreate, actor: User
) -> models.FeedbackRun:
    if data.producer_type == "external_llm":
        _require_actor_role(
            db,
            project_id=data.project_id,
            actor=actor,
            minimum_role="manager",
        )
    dataset = _scoped(
        db,
        models.DatasetVersion,
        data.dataset_version_id,
        data.project_id,
        "Dataset version",
    )
    task = _scoped(db, models.TaskVersion, data.task_version_id, data.project_id, "Task version")
    if data.cycle_id is not None:
        cycle = _scoped(db, models.LearningCycle, data.cycle_id, data.project_id, "Learning cycle")
        if cycle.source_dataset_version_id != dataset.id or cycle.task_version_id != task.id:
            raise ValidationError("Feedback run must match its learning cycle task and dataset")
        if not _cycle_declares_feedback_source(cycle, data):
            raise ValidationError("Feedback run producer is not declared by its learning cycle")
    if data.model_version_id is not None:
        model_version = _scoped(
            db,
            models.ModelVersion,
            data.model_version_id,
            data.project_id,
            "Model version",
        )
        if model_version.task_version_id != task.id:
            raise ValidationError("Feedback model must use the feedback task version")
    if "producer_plugin" in (data.configuration or {}):
        resolve_materializable_signal_producer(data.configuration.get("producer_plugin"))
    run = models.FeedbackRun(**data.model_dump(), created_by_user_id=actor.id)
    db.add(run)
    _commit(db, "Could not create the feedback run")
    db.refresh(run)
    return run


def list_feedback_runs(db: Session, project_id: int) -> list[models.FeedbackRun]:
    _project(db, project_id)
    return (
        db.query(models.FeedbackRun)
        .filter(models.FeedbackRun.project_id == project_id)
        .order_by(models.FeedbackRun.created_at.desc(), models.FeedbackRun.id.desc())
        .all()
    )


def create_feedback_set(
    db: Session,
    data: schemas.FeedbackSetCreate,
    actor: User,
    *,
    member: WorkspaceMember | None = None,
) -> models.FeedbackSetVersion:
    run = _scoped(db, models.FeedbackRun, data.feedback_run_id, data.project_id, "Feedback run")
    run = (
        db.query(models.FeedbackRun)
        .filter(models.FeedbackRun.id == run.id)
        .populate_existing()
        .with_for_update()
        .one()
    )
    if run.producer_type == "external_llm":
        if member is not None:
            if not has_assignment_bypass(actor, member):
                raise ForbiddenError("Manager role is required")
        else:
            _require_actor_role(
                db,
                project_id=data.project_id,
                actor=actor,
                minimum_role="manager",
            )
    if run.producer_type == "registered_model":
        raise ConflictError("Registered-model feedback runs cannot accept manual results")
    if run.status != "planned":
        raise ConflictError("Only planned feedback runs can accept manual results")
    if "server_scoring" in (run.configuration or {}) or "producer_plugin" in (
        run.configuration or {}
    ):
        raise ConflictError("A server-materialized feedback run cannot be rewritten manually")
    task_version = _scoped(
        db,
        models.TaskVersion,
        run.task_version_id,
        data.project_id,
        "Task version",
    )
    _optional_package(db, data.project_id, data.artifact_package_id)
    seen: set[tuple[int, str]] = set()
    candidate_payloads = []
    items_by_id = _scoped_many(
        db, models.DatasetItem, (candidate.dataset_item_id for candidate in data.candidates),
        data.project_id, "Dataset item",
    )
    for candidate in data.candidates:
        item = items_by_id[candidate.dataset_item_id]
        if item.dataset_version_id != run.dataset_version_id:
            raise ValidationError("Feedback candidates must belong to the run dataset version")
        identity = (candidate.dataset_item_id, candidate.candidate_key)
        if identity in seen:
            raise ValidationError("Feedback candidate item/key pairs must be unique")
        seen.add(identity)
        _validate_task_output(
            task_version,
            candidate.output,
            label=f"Feedback candidate for dataset item {item.stable_key!r}",
        )
        payload = candidate.model_dump()
        payload["content_hash"] = _canonical_hash(payload)
        candidate_payloads.append(payload)
    content = {
        "feedback_run_id": run.id,
        "output_schema": data.output_schema,
        "candidates": candidate_payloads,
    }
    feedback_set = persist_feedback_set_version(
        db,
        run=run,
        output_schema=data.output_schema,
        candidate_payloads=candidate_payloads,
        candidate_count=len(candidate_payloads),
        content_hash=_canonical_hash(content),
        artifact_package_id=data.artifact_package_id,
        created_by_user_id=actor.id,
    )
    run.status = "completed"
    run.output_feedback_set_version_id = feedback_set.id
    run.completed_at = datetime.now(UTC)
    run.failure_code = None
    run.failure_reason = None
    _commit(db, "Could not finalize the feedback set")
    db.refresh(feedback_set)
    return feedback_set


def list_feedback_sets(
    db: Session, project_id: int, feedback_run_id: int | None = None
) -> list[models.FeedbackSetVersion]:
    _project(db, project_id)
    query = db.query(models.FeedbackSetVersion).filter(
        models.FeedbackSetVersion.project_id == project_id
    )
    if feedback_run_id is not None:
        _scoped(db, models.FeedbackRun, feedback_run_id, project_id, "Feedback run")
        query = query.filter(models.FeedbackSetVersion.feedback_run_id == feedback_run_id)
    return query.order_by(
        models.FeedbackSetVersion.created_at.desc(),
        models.FeedbackSetVersion.id.desc(),
    ).all()


def list_feedback_candidates(
    db: Session, project_id: int, feedback_set_version_id: int
) -> list[models.FeedbackCandidate]:
    _scoped(
        db,
        models.FeedbackSetVersion,
        feedback_set_version_id,
        project_id,
        "Feedback set version",
    )
    return (
        db.query(models.FeedbackCandidate)
        .filter(models.FeedbackCandidate.feedback_set_version_id == feedback_set_version_id)
        .order_by(models.FeedbackCandidate.dataset_item_id, models.FeedbackCandidate.id)
        .all()
    )


def create_selection_run(
    db: Session, data: schemas.SelectionRunCreate, actor: User
) -> models.SelectionRun:
    dataset = _scoped(
        db,
        models.DatasetVersion,
        data.dataset_version_id,
        data.project_id,
        "Dataset version",
    )
    task = _scoped(db, models.TaskVersion, data.task_version_id, data.project_id, "Task version")
    effective_mode_key = data.operating_mode
    if data.cycle_id is not None:
        cycle = _scoped(db, models.LearningCycle, data.cycle_id, data.project_id, "Learning cycle")
        if cycle.source_dataset_version_id != dataset.id or cycle.task_version_id != task.id:
            raise ValidationError("Selection run must match its learning cycle task and dataset")
        if "operating_mode" not in data.model_fields_set:
            effective_mode_key = cycle.operating_mode
        elif data.operating_mode != cycle.operating_mode:
            raise ValidationError(
                "Selection run operating_mode must match its learning cycle operating_mode"
            )
    mode = operating_modes.get(effective_mode_key)
    acquisition_utilities.get(data.strategy)

    if data.feedback_set_version_id is not None:
        feedback_set = _scoped(
            db,
            models.FeedbackSetVersion,
            data.feedback_set_version_id,
            data.project_id,
            "Feedback set version",
        )
        if feedback_set.dataset_version_id != dataset.id or feedback_set.task_version_id != task.id:
            raise ValidationError("Selection feedback must use the selected task and dataset")
    if data.split_map_id is None:
        raise ValidationError("Active-learning selection requires a governed split map")
    split_map = _scoped(db, models.SplitMap, data.split_map_id, data.project_id, "Split map")
    if split_map.dataset_version_id != dataset.id:
        raise ValidationError("Selection split map must use the selected dataset")

    params = data.parameters or {}
    sampling_law_key = params.get("sampling_law", mode.default_sampling_law)
    if not isinstance(sampling_law_key, str) or not sampling_law_key:
        raise ValidationError("Selection sampling_law must be a non-empty string")
    law = sampling_laws.get(sampling_law_key)
    epsilon_floor = params.get("epsilon_floor", mode.default_epsilon_floor)
    if epsilon_floor is not None:
        if (
            isinstance(epsilon_floor, bool)
            or not isinstance(epsilon_floor, int | float)
            or not math.isfinite(float(epsilon_floor))
            or float(epsilon_floor) <= 0.0
            or float(epsilon_floor) > 1.0
        ):
            raise ValidationError("Selection epsilon_floor must be a finite number in (0, 1]")

    if mode.require_positive_propensity:
        if sampling_law_key == "deterministic_top_k" or not law.descriptor.certified_propensity:
            raise ValidationError(
                f"Operating mode {mode.key!r} requires a certified positive-propensity "
                f"sampling law, got {sampling_law_key!r}"
            )
        if epsilon_floor is None or float(epsilon_floor) <= 0.0:
            raise ValidationError(
                f"Operating mode {mode.key!r} requires a positive epsilon_floor > 0"
            )

    if mode.require_pool_governance:
        governed_splits = protected_pool_splits(split_map)
        assigned_splits = set((split_map.assignments or {}).values())
        if not governed_splits or (assigned_splits and not (assigned_splits & governed_splits)):
            raise ValidationError(
                f"Operating mode {mode.key!r} requires SplitMap pool governance with "
                "non-empty check_splits, reserve_splits, or protected_splits"
            )

    payload = data.model_dump()
    payload["operating_mode"] = effective_mode_key
    run = models.SelectionRun(**payload, created_by_user_id=actor.id)
    db.add(run)
    _commit(db, "Could not create the selection run")
    db.refresh(run)
    return run


def list_selection_runs(db: Session, project_id: int) -> list[models.SelectionRun]:
    _project(db, project_id)
    return (
        db.query(models.SelectionRun)
        .filter(models.SelectionRun.project_id == project_id)
        .order_by(models.SelectionRun.created_at.desc(), models.SelectionRun.id.desc())
        .all()
    )
