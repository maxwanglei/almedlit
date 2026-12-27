"""Domain operations for the canonical learning workflow."""

import re
from collections.abc import Mapping
from typing import Any

from sqlalchemy.orm import Session

from al_medlit.auth.models import User
from al_medlit.core.exceptions import (
    ConflictError,
    NotFoundError,
    ValidationError,
)
from al_medlit.model_artifacts import quota as artifact_quota
from al_medlit.project.models import Project
from al_medlit.workflow import models, schemas

from .common import (
    _canonical_hash,
    _commit,
    _project,
    _reject_sensitive_training_config,
    _scoped,
)
from .training_setup import (
    _validated_environment_readiness,
    _validated_storage_policy,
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




def _validate_task_trainer_contract(
    task: models.TaskVersion,
    recipe_definition: models.TrainingRecipe,
    recipe_version: models.TrainingRecipeVersion,
) -> Any:
    compatible_trainers = {
        identifier.strip()
        for identifier in task.trainer_compatibility
        if isinstance(identifier, str) and identifier.strip()
    }
    selected_identifiers = {
        recipe_definition.key,
        recipe_version.trainer_plugin_key,
    }
    if not compatible_trainers.intersection(selected_identifiers):
        raise ValidationError(
            "Training recipe and trainer plugin are not allowed by the task "
            "trainer compatibility contract"
        )

    from al_medlit.training.recipe_registry import training_recipes

    try:
        trusted = training_recipes.get(recipe_definition.key)
    except NotFoundError as exc:
        raise ValidationError(
            "Custom training recipes require a registered trusted worker contract "
            "before they can be launched"
        ) from exc
    trusted_task_kinds = {task_kind.value for task_kind in trusted.supported_task_kinds}
    if task.task_kind not in trusted_task_kinds:
        raise ValidationError("Training recipe is not compatible with the selected task kind")
    if recipe_version.trainer_plugin_key != trusted.trainer_key:
        raise ValidationError("Training recipe version does not use the trusted trainer plugin")
    if recipe_version.environment_class != trusted.environment.runtime_class.value:
        raise ValidationError("Training recipe version does not use the trusted runtime class")
    if recipe_version.config_schema != trusted.config_schema:
        raise ValidationError(
            "Training recipe version does not match the trusted configuration schema"
        )
    return trusted


def parse_evaluation_plan_splits(
    evaluation_plan: Mapping[str, Any] | None,
) -> tuple[str, ...]:
    if evaluation_plan is None:
        return ()
    if not isinstance(evaluation_plan, Mapping):
        raise ValidationError("Evaluation plan must be an object")

    def _validate_split_list(raw: Any, field_name: str) -> tuple[str, ...]:
        if not isinstance(raw, (list, tuple)) or any(
            not isinstance(split, str) or not split.strip() for split in raw
        ):
            raise ValidationError(
                f"Evaluation plan {field_name} must be a list of split names"
            )
        normalized = tuple(dict.fromkeys(split.strip() for split in raw))
        unsupported = sorted(set(normalized) - {"validation", "test"})
        if unsupported:
            raise ValidationError(
                "Evaluation plan contains unsupported splits: "
                + ", ".join(unsupported)
            )
        return normalized

    selected: tuple[str, ...] | None = None
    if "splits" in evaluation_plan:
        selected = _validate_split_list(evaluation_plan["splits"], "splits")
    if "protected_splits" in evaluation_plan:
        protected = _validate_split_list(
            evaluation_plan["protected_splits"], "protected_splits"
        )
        if selected is None:
            selected = protected
    return selected or ()


def create_training_run_with_status(
    db: Session, data: schemas.TrainingRunCreate, actor: User
) -> tuple[models.TrainingRun, bool]:
    """Create a training run idempotently, returning ``(run, created)``.

    Idempotent hits release all acquired locks before returning so callers never
    hold row locks across post-commit broker dispatch.
    """
    if data.parent_model_version_id is not None:
        raise ValidationError(
            "Parent model version launches are not supported until parent "
            "checkpoint execution is available"
        )
    launch_hash = _canonical_hash(data.model_dump(exclude={"idempotency_key"}))
    project = _project(db, data.project_id)
    artifact_quota.lock_workspace_artifact_quota(db, workspace_id=project.workspace_id)
    existing = (
        db.query(models.TrainingRun)
        .filter(
            models.TrainingRun.project_id == data.project_id,
            models.TrainingRun.idempotency_key == data.idempotency_key,
        )
        .first()
    )
    if existing is not None:
        existing_id = existing.id
        mismatch = existing.launch_hash != launch_hash
        db.rollback()
        if mismatch:
            raise ConflictError("The training-run idempotency key was reused with new inputs")
        reloaded = db.get(models.TrainingRun, existing_id)
        if reloaded is None:
            raise NotFoundError("Training run not found")
        return reloaded, False

    project = _project(db, data.project_id)
    _scoped(
        db,
        models.RegisteredModel,
        data.registered_model_id,
        data.project_id,
        "Registered model",
    )
    task = _scoped(db, models.TaskVersion, data.task_version_id, data.project_id, "Task version")
    training_dataset = _scoped(
        db,
        models.TrainingDatasetVersion,
        data.training_dataset_version_id,
        data.project_id,
        "Training dataset version",
    )
    recipe = _scoped(
        db,
        models.TrainingRecipeVersion,
        data.recipe_version_id,
        data.project_id,
        "Training recipe version",
    )
    recipe_definition = _scoped(
        db,
        models.TrainingRecipe,
        recipe.training_recipe_id,
        data.project_id,
        "Training recipe",
    )
    if "test" in parse_evaluation_plan_splits(data.evaluation_plan):
        from al_medlit.training.evaluators import evaluator_plugins

        if evaluator_plugins.find_for_recipe(recipe_definition.key) is None:
            raise ValidationError(
                f"No trusted protected-test evaluator is registered for recipe "
                f"'{recipe_definition.key}'"
            )
    environment = _scoped(
        db,
        models.ExecutionEnvironment,
        data.environment_id,
        data.project_id,
        "Execution environment",
    )
    storage_policy = _scoped(
        db,
        models.StoragePolicy,
        data.storage_policy_id,
        data.project_id,
        "Storage policy",
    )
    storage_encryption = _validated_storage_policy(
        storage_policy,
        project=project,
    )
    if training_dataset.task_version_id != task.id:
        raise ValidationError("Training dataset and launch task versions must match")
    if task.task_kind not in recipe.compatible_task_kinds:
        raise ValidationError("Training recipe is not compatible with the selected task kind")
    trusted_recipe = _validate_task_trainer_contract(
        task,
        recipe_definition,
        recipe,
    )
    _reject_sensitive_training_config(data.config)
    from al_medlit.training.recipe_registry import training_recipes

    config_validation = training_recipes.validate(
        trusted_recipe.key,
        {
            **recipe.default_config,
            **data.config,
        },
    )
    if not config_validation.valid:
        raise ValidationError(
            "Training recipe configuration is invalid: " + "; ".join(config_validation.errors)
        )
    if recipe.environment_class != environment.environment_class:
        raise ValidationError("Training recipe and execution environment classes must match")
    _validated_environment_readiness(environment)
    training_run = models.TrainingRun(
        **data.model_dump(exclude={"artifact_reservation_bytes"}),
        launch_hash=launch_hash,
        runtime_snapshot={
            "environment_class": environment.environment_class,
            "image_digest": environment.image_digest,
            "package_manifest": environment.package_manifest,
            "hardware_constraints": environment.hardware_constraints,
            "verification_report": environment.verification_report,
            "verified_at": (
                environment.verified_at.isoformat() if environment.verified_at else None
            ),
        },
        storage_snapshot={
            "backend": storage_policy.backend,
            "artifact_prefix": storage_policy.artifact_prefix,
            "retention_class": storage_policy.retention_class,
            "encryption": storage_encryption,
            "cache_policy": storage_policy.cache_policy,
        },
        created_by_user_id=actor.id,
    )
    # The insert's registered-model foreign key also takes a model row lock.
    # Publication holds quota before that model, so launches must do the same.
    artifact_quota.lock_workspace_artifact_quota(db, workspace_id=project.workspace_id)
    db.add(training_run)
    db.flush()
    reservation = artifact_quota.reserve_artifact_bytes(
        db,
        project_id=data.project_id,
        owner_type="training_run",
        owner_id=training_run.id,
        idempotency_key=f"training:{data.project_id}:{data.idempotency_key}",
        requested_bytes=data.artifact_reservation_bytes,
        actor_user_id=actor.id,
    )
    training_run.artifact_reservation_id = reservation.id
    training_run.storage_snapshot = {
        **training_run.storage_snapshot,
        "artifact_reservation_id": reservation.id,
        "artifact_reservation_bytes": reservation.reserved_bytes,
        "artifact_reservation_expires_at": reservation.expires_at.isoformat(),
    }
    _commit(db, "Could not launch the training run")
    db.refresh(training_run)
    return training_run, True


def create_training_run(
    db: Session, data: schemas.TrainingRunCreate, actor: User
) -> models.TrainingRun:
    """Create or idempotently retrieve a training run."""
    training_run, _ = create_training_run_with_status(db, data, actor)
    return training_run


def list_training_runs(db: Session, project_id: int) -> list[models.TrainingRun]:
    _project(db, project_id)
    return (
        db.query(models.TrainingRun)
        .filter(models.TrainingRun.project_id == project_id)
        .order_by(models.TrainingRun.created_at.desc(), models.TrainingRun.id.desc())
        .all()
    )


def get_training_run(db: Session, project_id: int, training_run_id: int) -> models.TrainingRun:
    return _scoped(db, models.TrainingRun, training_run_id, project_id, "Training run")


def lock_training_run_for_mutation(
    db: Session,
    training_run_id: int,
    *,
    project_id: int | None = None,
) -> models.TrainingRun:
    """Lock quota before the run, matching artifact publication's lock order."""

    workspace_query = (
        db.query(Project.workspace_id)
        .join(models.TrainingRun, models.TrainingRun.project_id == Project.id)
        .filter(models.TrainingRun.id == training_run_id)
    )
    if project_id is not None:
        workspace_query = workspace_query.filter(models.TrainingRun.project_id == project_id)
    workspace_id = workspace_query.scalar()
    if workspace_id is None:
        raise NotFoundError("Training run not found")
    artifact_quota.lock_workspace_artifact_quota(db, workspace_id=workspace_id)
    # A caller may have loaded the run before waiting for publication to commit.
    # Refresh its status and heartbeat under the lock before making a decision.
    run = (
        db.query(models.TrainingRun)
        .filter(models.TrainingRun.id == training_run_id)
        .populate_existing()
        .with_for_update()
        .one_or_none()
    )
    if run is None:
        raise NotFoundError("Training run not found")
    return run


def list_training_run_evaluations(
    db: Session,
    project_id: int,
    training_run_id: int,
) -> list[models.ModelEvaluation]:
    get_training_run(db, project_id, training_run_id)
    return (
        db.query(models.ModelEvaluation)
        .filter(models.ModelEvaluation.training_run_id == training_run_id)
        .order_by(models.ModelEvaluation.split_name, models.ModelEvaluation.id)
        .all()
    )


def get_model_evaluation(
    db: Session,
    project_id: int,
    evaluation_id: int,
) -> models.ModelEvaluation:
    return _scoped(
        db,
        models.ModelEvaluation,
        evaluation_id,
        project_id,
        "Model evaluation",
    )
