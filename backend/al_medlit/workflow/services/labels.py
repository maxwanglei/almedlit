"""Domain operations for the canonical learning workflow."""

import hashlib
import re
from collections.abc import Iterable
from typing import Any

from sqlalchemy import func
from sqlalchemy.orm import Session

from al_medlit.auth.models import User
from al_medlit.core.exceptions import (
    ConflictError,
    ValidationError,
)
from al_medlit.core.storage import ObjectStorage
from al_medlit.model_artifacts import quota as artifact_quota
from al_medlit.model_artifacts import service as artifact_service
from al_medlit.model_artifacts.schemas import ArtifactPackageCreate
from al_medlit.project.models import Project
from al_medlit.workflow import models, schemas
from al_medlit.workflow.acquisition.pool_governance import (
    protected_pool_splits,
    validate_pool_policy,
)

from .common import (
    _canonical_hash,
    _optional_package,
    _persist,
    _project,
    _scoped,
    _scoped_many,
    _task_output_hash,
    _validate_task_input,
    _validate_task_output,
)
from .holdouts import validate_source_split_assignments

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




def create_label_set_version(
    db: Session,
    data: schemas.LabelSetVersionCreate,
    actor: User,
    *,
    storage: ObjectStorage | None = None,
    source_annotation_round_id: int | None = None,
    source_submission_ids: Iterable[int] = (),
    source_decision_ids: Iterable[int] = (),
    commit: bool = True,
) -> models.LabelSetVersion:
    dataset_version = _scoped(
        db,
        models.DatasetVersion,
        data.dataset_version_id,
        data.project_id,
        "Dataset version",
    )
    task_version = _scoped(
        db,
        models.TaskVersion,
        data.task_version_id,
        data.project_id,
        "Task version",
    )
    submission_ids = sorted(set(source_submission_ids))
    decision_ids = sorted(set(source_decision_ids))
    if data.source_kind in {"human", "adjudicated"}:
        if source_annotation_round_id is None or not submission_ids or not decision_ids:
            raise ValidationError(
                "Human and adjudicated label sets must be derived from finalized round submissions"
            )
    elif source_annotation_round_id is not None or submission_ids or decision_ids:
        raise ValidationError(
            "Only human or adjudicated label sets may reference annotation decisions"
        )
    if data.source_kind == "derived" and data.composition_policy != "exclude":
        raise ValidationError(
            "Derived label sets may only exclude items; predictions require an "
            "explicit human or adjudication decision before becoming labels"
        )
    _optional_package(db, data.project_id, data.artifact_package_id)
    parent = None
    if data.parent_version_id is not None:
        parent = _scoped(
            db,
            models.LabelSetVersion,
            data.parent_version_id,
            data.project_id,
            "Parent label set version",
        )
        if (
            parent.dataset_version_id != data.dataset_version_id
            or parent.task_version_id != data.task_version_id
        ):
            raise ValidationError("Parent label set must use the same dataset and task versions")

    known_keys = {
        key
        for (key,) in db.query(models.DatasetItem.stable_key)
        .filter(models.DatasetItem.dataset_version_id == dataset_version.id)
        .all()
    }
    unknown_keys = sorted(set(data.labels) - known_keys)
    if unknown_keys and dataset_version.item_count:
        raise ValidationError(
            f"Labels reference unknown dataset item keys: {', '.join(unknown_keys[:5])}"
        )
    if data.composition_policy != "exclude":
        for stable_key, output in data.labels.items():
            _validate_task_output(
                task_version,
                output,
                label=f"Label for dataset item {stable_key!r}",
            )

    if storage is not None and data.artifact_package_id is None:
        artifact_quota.lock_workspace_artifact_quota(
            db,
            workspace_id=_project(db, data.project_id).workspace_id,
        )

    db.query(models.DatasetVersion).filter(
        models.DatasetVersion.id == dataset_version.id
    ).with_for_update().one()
    latest = (
        db.query(func.max(models.LabelSetVersion.version_number))
        .filter(
            models.LabelSetVersion.dataset_version_id == data.dataset_version_id,
            models.LabelSetVersion.task_version_id == data.task_version_id,
            models.LabelSetVersion.name == data.name,
        )
        .scalar()
    )
    content = data.model_dump(exclude={"project_id", "parent_version_id", "artifact_package_id"})
    content["source_annotation_round_id"] = source_annotation_round_id
    content["source_submission_ids"] = submission_ids
    content["source_decision_ids"] = decision_ids
    artifact_package_id = data.artifact_package_id
    if storage is not None and artifact_package_id is None:
        label_bytes = artifact_service.canonical_json_bytes(data.labels)
        label_digest = hashlib.sha256(label_bytes).hexdigest()
        package = artifact_service.publish_artifact_package(
            db,
            storage,
            project_id=data.project_id,
            data=ArtifactPackageCreate(
                package_kind="label_set",
                package_format="json",
                schema_version="label-set-v1",
                display_name=data.name,
                loader_policy="safe",
                task_contract={
                    "dataset_version_id": data.dataset_version_id,
                    "task_version_id": data.task_version_id,
                    "composition_policy": data.composition_policy,
                },
                sensitivity="project",
                license_info=dataset_version.license_info,
                metadata={
                    "source_kind": data.source_kind,
                    "label_count": len(data.labels),
                    "source_annotation_round_id": source_annotation_round_id,
                    "source_submission_ids": submission_ids,
                    "source_decision_ids": decision_ids,
                },
            ),
            files=[
                artifact_service.PackageFileUpload(
                    relative_path="labels.json",
                    source=label_bytes,
                    role="label_set",
                    content_type="application/json",
                    expected_checksum_sha256=label_digest,
                    expected_size_bytes=len(label_bytes),
                )
            ],
            actor_user_id=actor.id,
            commit=False,
        )
        artifact_package_id = package.id
    label_set = models.LabelSetVersion(
        **data.model_dump(exclude={"artifact_package_id"}),
        artifact_package_id=artifact_package_id,
        source_annotation_round_id=source_annotation_round_id,
        source_submission_ids=submission_ids,
        source_decision_ids=decision_ids,
        version_number=int(latest or 0) + 1,
        label_count=len(data.labels),
        content_hash=_canonical_hash(content),
        created_by_user_id=actor.id,
    )
    db.add(label_set)
    _persist(
        db,
        "This label set version already exists",
        commit=commit,
    )
    db.refresh(label_set)
    return label_set


def create_imported_label_set_from_field(
    db: Session,
    data: schemas.ImportedLabelSetFromFieldCreate,
    actor: User,
    *,
    storage: ObjectStorage | None = None,
    commit: bool = True,
) -> models.LabelSetVersion:
    dataset_version = _scoped(
        db,
        models.DatasetVersion,
        data.dataset_version_id,
        data.project_id,
        "Dataset version",
    )
    items = (
        db.query(models.DatasetItem)
        .filter(models.DatasetItem.dataset_version_id == dataset_version.id)
        .order_by(models.DatasetItem.id)
        .all()
    )
    if not items:
        raise ValidationError("Imported labels require a materialized dataset snapshot")
    missing = [item.stable_key for item in items if data.label_field not in item.payload]
    if missing:
        raise ValidationError(
            f"Label field {data.label_field!r} is missing from dataset items: "
            + ", ".join(missing[:5])
        )
    labels = {item.stable_key: item.payload[data.label_field] for item in items}
    return create_label_set_version(
        db,
        schemas.LabelSetVersionCreate(
            project_id=data.project_id,
            dataset_version_id=dataset_version.id,
            task_version_id=data.task_version_id,
            parent_version_id=data.parent_version_id,
            name=data.name,
            source_kind="imported",
            composition_policy=data.composition_policy,
            labels=labels,
        ),
        actor,
        storage=storage,
        commit=commit,
    )


def resolve_round_labels(
    db: Session,
    annotation_round_id: int,
    data: schemas.RoundLabelSetCreate,
    *,
    allow_open: bool = False,
) -> dict:
    """Resolve immutable submitted decisions without publishing or closing a round."""
    annotation_round = _scoped(
        db,
        models.AnnotationRound,
        annotation_round_id,
        data.project_id,
        "Annotation round",
    )
    snapshot = allow_open or data.publication_mode == "submitted_snapshot"
    if snapshot and annotation_round.status not in {"open", "closed"}:
        raise ConflictError("Only open or closed rounds have publishable submitted annotations")
    if not snapshot and annotation_round.status != "closed":
        raise ConflictError(
            "A round must be closed before its finalized decisions become a label set"
        )
    if len(data.submission_ids) != len(set(data.submission_ids)):
        raise ValidationError("submission_ids must be unique")
    submissions = list(_scoped_many(
        db, models.RoundSubmission, data.submission_ids, data.project_id, "Round submission"
    ).values())
    if any(submission.annotation_round_id != annotation_round.id for submission in submissions):
        raise ValidationError("All submissions must belong to the selected round")

    latest_by_item: dict[tuple[int, int, bool], tuple[int, models.RoundAnnotationDecision]] = {}
    accepted_kinds = {"annotation", "correction"}
    if data.source_kind == "adjudicated":
        accepted_kinds.add("adjudication")
    decisions_by_id = _scoped_many(
        db, models.RoundAnnotationDecision,
        (decision_id for submission in submissions for decision_id in submission.decision_ids),
        data.project_id, "Submitted annotation decision",
    )
    for submission in sorted(submissions, key=lambda item: item.id):
        for decision_id in sorted(set(submission.decision_ids)):
            decision = decisions_by_id[decision_id]
            if (
                decision.annotator_user_id != submission.annotator_user_id
                or decision.decision_kind not in accepted_kinds
            ):
                continue
            latest_by_item[(
                decision.round_item_id,
                decision.annotator_user_id,
                decision.decision_kind == "adjudication",
            )] = (
                submission.id, decision
            )
    selected_decisions = [item[1] for item in latest_by_item.values()]
    if not selected_decisions:
        raise ValidationError(
            f"No submitted {data.source_kind} decisions are available for composition"
        )

    task_version = _scoped(
        db, models.TaskVersion, annotation_round.task_version_id, data.project_id, "Task version"
    )
    output_by_key: dict[str, list[tuple[str, Any]]] = {}
    adjudicated_by_key: dict[str, models.RoundAnnotationDecision] = {}
    round_items = _scoped_many(
        db, models.RoundItem, (decision.round_item_id for decision in selected_decisions),
        data.project_id, "Round item",
    )
    dataset_items = _scoped_many(
        db, models.DatasetItem, (item.dataset_item_id for item in round_items.values()),
        data.project_id, "Dataset item",
    )
    for decision in selected_decisions:
        round_item = round_items[decision.round_item_id]
        if round_item.annotation_round_id != annotation_round.id:
            raise ValidationError("Submitted decision does not belong to the round")
        dataset_item = dataset_items[round_item.dataset_item_id]
        if dataset_item.dataset_version_id != annotation_round.dataset_version_id:
            raise ValidationError("Submitted item does not belong to the pinned dataset")
        if decision.decision_kind == "adjudication":
            current = adjudicated_by_key.get(dataset_item.stable_key)
            if current is None or decision.id > current.id:
                adjudicated_by_key[dataset_item.stable_key] = decision
            continue
        output_by_key.setdefault(dataset_item.stable_key, []).append(
            (_task_output_hash(task_version, decision.output), decision.output)
        )

    labels: dict[str, Any] = {}
    disagreements: list[str] = []
    for stable_key in sorted(output_by_key.keys() | adjudicated_by_key.keys()):
        if stable_key in adjudicated_by_key:
            labels[stable_key] = adjudicated_by_key[stable_key].output
            continue
        unique = {output_hash: output for output_hash, output in output_by_key[stable_key]}
        if len(unique) != 1:
            disagreements.append(stable_key)
            continue
        labels[stable_key] = next(iter(unique.values()))
    if disagreements:
        raise ConflictError(
            "Submitted decisions disagree and require adjudication before training: "
            + ", ".join(disagreements[:5])
        )

    return {
        "labels": labels,
        "source_kind": "adjudicated" if adjudicated_by_key else "human",
        "dataset_version_id": annotation_round.dataset_version_id,
        "task_version_id": annotation_round.task_version_id,
        "source_submission_ids": sorted({item[0] for item in latest_by_item.values()}),
        "source_decision_ids": sorted(decision.id for decision in selected_decisions),
    }


def create_round_label_set(
    db: Session,
    annotation_round_id: int,
    data: schemas.RoundLabelSetCreate,
    actor: User,
    *,
    storage: ObjectStorage | None = None,
    commit: bool = True,
) -> models.LabelSetVersion:
    resolved = resolve_round_labels(db, annotation_round_id, data)
    resolved_source_kind = resolved["source_kind"]
    if storage is not None:
        artifact_quota.lock_workspace_artifact_quota(
            db,
            workspace_id=_project(db, data.project_id).workspace_id,
        )
    db.query(models.DatasetVersion).filter(
        models.DatasetVersion.id == resolved["dataset_version_id"]
    ).with_for_update().one()
    candidates = db.query(models.LabelSetVersion).filter(
        models.LabelSetVersion.dataset_version_id == resolved["dataset_version_id"],
        models.LabelSetVersion.task_version_id == resolved["task_version_id"],
        models.LabelSetVersion.name == data.name,
        models.LabelSetVersion.source_kind.in_((data.source_kind, resolved_source_kind)),
        models.LabelSetVersion.composition_policy == data.composition_policy,
        models.LabelSetVersion.source_annotation_round_id == annotation_round_id,
        models.LabelSetVersion.parent_version_id == data.parent_version_id,
    ).all()
    for candidate in candidates:
        if (
            sorted(candidate.source_submission_ids) == resolved["source_submission_ids"]
            and sorted(candidate.source_decision_ids) == resolved["source_decision_ids"]
            and candidate.labels == resolved["labels"]
        ):
            return candidate

    return create_label_set_version(
        db,
        schemas.LabelSetVersionCreate(
            project_id=data.project_id,
            dataset_version_id=resolved["dataset_version_id"],
            task_version_id=resolved["task_version_id"],
            parent_version_id=data.parent_version_id,
            name=data.name,
            source_kind=resolved_source_kind,
            composition_policy=data.composition_policy,
            labels=resolved["labels"],
        ),
        actor,
        storage=storage,
        source_annotation_round_id=annotation_round_id,
        source_submission_ids=resolved["source_submission_ids"],
        source_decision_ids=resolved["source_decision_ids"],
        commit=commit,
    )


def list_label_set_versions(
    db: Session,
    project_id: int,
    dataset_version_id: int,
    *,
    include_protected: bool = True,
) -> list[models.LabelSetVersion] | list[schemas.LabelSetVersionRead]:
    dataset_version = _scoped(
        db,
        models.DatasetVersion,
        dataset_version_id,
        project_id,
        "Dataset version",
    )
    rows = (
        db.query(models.LabelSetVersion)
        .filter(models.LabelSetVersion.dataset_version_id == dataset_version_id)
        .order_by(
            models.LabelSetVersion.name,
            models.LabelSetVersion.version_number,
        )
        .all()
    )
    if include_protected or not rows:
        return rows

    from .holdouts import protected_keys_for_dataset_version

    protected_by_task: dict[int | None, set[str]] = {
        None: protected_keys_for_dataset_version(db, dataset_version)
    }
    redacted: list[schemas.LabelSetVersionRead] = []
    for label_set in rows:
        if label_set.task_version_id not in protected_by_task:
            protected_by_task[label_set.task_version_id] = protected_keys_for_dataset_version(
                db,
                dataset_version,
                task_version_id=label_set.task_version_id,
            )
        protected_keys = protected_by_task[None] | protected_by_task[label_set.task_version_id]
        redacted.append(
            redact_label_set(db, dataset_version, label_set, protected_keys=protected_keys)
        )
    return redacted


def redact_label_set(
    db: Session,
    dataset_version: models.DatasetVersion,
    label_set: models.LabelSetVersion,
    *,
    protected_keys: set[str] | None = None,
) -> schemas.LabelSetVersionRead:
    """Serialize a label set without labels for protected holdout items."""
    if protected_keys is None:
        from .holdouts import protected_keys_for_dataset_version

        protected_keys = protected_keys_for_dataset_version(
            db, dataset_version
        ) | protected_keys_for_dataset_version(
            db, dataset_version, task_version_id=label_set.task_version_id
        )
    filtered_labels = {
        key: value for key, value in label_set.labels.items() if key not in protected_keys
    }
    serialized = schemas.LabelSetVersionRead.model_validate(label_set)
    return serialized.model_copy(
        update={
            "labels": filtered_labels,
            "label_count": len(filtered_labels),
            "content_hash": _canonical_hash(filtered_labels),
        }
    )


def create_split_map(
    db: Session,
    data: schemas.SplitMapCreate,
    actor: User,
    *,
    commit: bool = True,
    task_version_id: int | None = None,
) -> models.SplitMap:
    dataset_version = _scoped(
        db,
        models.DatasetVersion,
        data.dataset_version_id,
        data.project_id,
        "Dataset version",
    )
    # Serialize governance checks with prepared snapshot creation before
    # publishing another immutable source split.
    db.query(Project).filter(Project.id == data.project_id).with_for_update().one()
    items = (
        db.query(models.DatasetItem)
        .filter(models.DatasetItem.dataset_version_id == dataset_version.id)
        .all()
    )
    item_by_key = {item.stable_key: item for item in items}
    unknown = sorted(set(data.assignments) - set(item_by_key))
    if unknown and dataset_version.item_count:
        raise ValidationError(
            f"Split assignments reference unknown dataset item keys: {', '.join(unknown[:5])}"
        )
    missing = sorted(set(item_by_key) - set(data.assignments))
    if missing:
        raise ValidationError(
            f"Split assignments must cover every dataset item: {', '.join(missing[:5])}"
        )
    protected = set(data.protected_splits)
    supported_splits = {"pool", "train", "validation", "test", "working", "check", "reserve"}
    if not protected.issubset(supported_splits):
        raise ValidationError("protected_splits contains an unsupported split")
    normalized_pool_policy = validate_pool_policy(data.pool_policy)

    group_splits: dict[str, str] = {}
    for stable_key, split in data.assignments.items():
        item = item_by_key.get(stable_key)
        if item is None or item.group_key is None:
            continue
        prior = group_splits.setdefault(item.group_key, split)
        if prior != split:
            raise ValidationError(f"Dataset group {item.group_key!r} cannot span multiple splits")

    effective_protected = (
        protected
        | set(normalized_pool_policy.get("check_splits", []))
        | set(normalized_pool_policy.get("reserve_splits", []))
    )
    validate_source_split_assignments(
        db,
        dataset_version,
        items,
        data.assignments,
        task_version_id=task_version_id,
        prepared_only=True,
        protected_splits=effective_protected,
    )
    dump = data.model_dump()
    dump["pool_policy"] = normalized_pool_policy
    hash_payload = data.model_dump(exclude={"project_id"})
    if not normalized_pool_policy:
        hash_payload.pop("pool_policy", None)
    else:
        hash_payload["pool_policy"] = normalized_pool_policy
    split_map = models.SplitMap(
        **dump,
        content_hash=_canonical_hash(hash_payload),
        created_by_user_id=actor.id,
    )
    db.add(split_map)
    _persist(
        db,
        "A split map with this name already exists for the dataset version",
        commit=commit,
    )
    db.refresh(split_map)
    return split_map


def _validate_training_label_set(label_set: models.LabelSetVersion) -> None:
    """Keep exclusion masks from supplying targets, including historical sets."""
    if label_set.source_kind == "derived" or label_set.composition_policy == "exclude":
        raise ValidationError("Exclusion-only label sets cannot supply training labels")


def _compose_label_sets(
    label_sets: list[models.LabelSetVersion],
    composition: list[dict],
) -> tuple[list[dict], dict]:
    by_id = {label_set.id: label_set for label_set in label_sets}
    if not composition:
        normalized = [
            {
                "label_set_version_id": label_set.id,
                "policy": label_set.composition_policy,
            }
            for label_set in label_sets
        ]
    else:
        normalized = []
        for index, raw_step in enumerate(composition):
            if not isinstance(raw_step, dict):
                raise ValidationError(f"Label composition step {index + 1} must be an object")
            unknown = set(raw_step) - {"label_set_version_id", "policy"}
            if unknown:
                raise ValidationError(
                    f"Label composition step {index + 1} has unsupported fields: "
                    + ", ".join(sorted(unknown))
                )
            label_set_id = raw_step.get("label_set_version_id")
            policy = raw_step.get("policy")
            if (
                isinstance(label_set_id, bool)
                or not isinstance(label_set_id, int)
                or label_set_id not in by_id
            ):
                raise ValidationError(
                    f"Label composition step {index + 1} references an undeclared label set"
                )
            if policy not in {"replace", "inherit", "exclude"}:
                raise ValidationError(
                    f"Label composition step {index + 1} has an unsupported policy"
                )
            normalized.append(
                {
                    "label_set_version_id": label_set_id,
                    "policy": policy,
                }
            )
    step_ids = [step["label_set_version_id"] for step in normalized]
    if len(step_ids) != len(set(step_ids)):
        raise ValidationError("Each label set may appear only once in label composition")
    if set(step_ids) != set(by_id):
        raise ValidationError(
            "Label composition must reference every declared label set exactly once"
        )

    composed: dict = {}
    for step in normalized:
        label_set = by_id[step["label_set_version_id"]]
        policy = step["policy"]
        if policy != "exclude":
            _validate_training_label_set(label_set)
        if policy == "replace":
            composed.update(label_set.labels)
        elif policy == "inherit":
            for stable_key, label in label_set.labels.items():
                composed.setdefault(stable_key, label)
        else:
            for stable_key in label_set.labels:
                composed.pop(stable_key, None)
    return normalized, composed


def _assisted_training_keys(
    db: Session,
    dataset_version: models.DatasetVersion,
    items: list[models.DatasetItem],
    label_sets: list[models.LabelSetVersion],
    composition: list[dict],
) -> set[str]:
    from .holdouts import _item_identity
    from .preparation import _assisted_label_set_keys, _prepared_provenance_items

    label_sets_by_id = {label_set.id: label_set for label_set in label_sets}
    assisted_keys: set[str] = set()
    for step in composition:
        if step["policy"] != "exclude":
            label_set = label_sets_by_id[step["label_set_version_id"]]
            assisted_keys.update(_assisted_label_set_keys(db, label_set)[0])

    provenance_items = _prepared_provenance_items(db, dataset_version)
    for item in items:
        provenance = provenance_items.get(item.stable_key, {})
        if isinstance(provenance, dict) and provenance.get("model_assisted") is True:
            assisted_keys.add(item.stable_key)
    if not assisted_keys:
        return set()

    identities_by_key: dict[str, set[int | str]] = {}
    keys_by_identity: dict[int | str, set[str]] = {}
    for item in items:
        ids, tokens = _item_identity(dataset_version, item, provenance_items)
        identities: set[int | str] = ids | tokens
        identities_by_key[item.stable_key] = identities
        for identity in identities:
            keys_by_identity.setdefault(identity, set()).add(item.stable_key)

    assisted_keys.intersection_update(identities_by_key)
    pending = list(assisted_keys)
    visited_identities: set[int | str] = set()
    while pending:
        for identity in identities_by_key[pending.pop()]:
            if identity in visited_identities:
                continue
            visited_identities.add(identity)
            related = keys_by_identity[identity] - assisted_keys
            assisted_keys.update(related)
            pending.extend(related)
    return assisted_keys


def create_training_dataset_version(
    db: Session,
    data: schemas.TrainingDatasetVersionCreate,
    actor: User,
    *,
    commit: bool = True,
) -> models.TrainingDatasetVersion:
    dataset_version = _scoped(
        db,
        models.DatasetVersion,
        data.dataset_version_id,
        data.project_id,
        "Dataset version",
    )
    db.query(Project).filter(Project.id == data.project_id).with_for_update().one()
    task_version = _scoped(
        db,
        models.TaskVersion,
        data.task_version_id,
        data.project_id,
        "Task version",
    )
    items = (
        db.query(models.DatasetItem)
        .filter(models.DatasetItem.dataset_version_id == dataset_version.id)
        .order_by(models.DatasetItem.id)
        .all()
    )
    for dataset_item in items:
        _validate_task_input(
            task_version,
            dataset_item.payload,
            label=f"Dataset item {dataset_item.stable_key!r}",
        )
    split_map = _scoped(db, models.SplitMap, data.split_map_id, data.project_id, "Split map")
    if split_map.dataset_version_id != data.dataset_version_id:
        raise ValidationError("Split map must use the training dataset version")
    effective_protected = protected_pool_splits(split_map)
    protected_assignments = {
        split
        for split in split_map.assignments.values()
        if split in effective_protected
    }
    if "test" not in effective_protected or "test" not in protected_assignments:
        raise ValidationError("Training datasets require a non-empty protected test split")
    validate_source_split_assignments(
        db,
        dataset_version,
        items,
        split_map.assignments,
        task_version_id=task_version.id,
        protected_splits=sorted(effective_protected),
    )
    label_sets = [
        _scoped(db, models.LabelSetVersion, item_id, data.project_id, "Label set version")
        for item_id in data.label_set_version_ids
    ]
    if len(set(data.label_set_version_ids)) != len(data.label_set_version_ids):
        raise ValidationError("label_set_version_ids must be unique")
    for label_set in label_sets:
        if (
            label_set.dataset_version_id != data.dataset_version_id
            or label_set.task_version_id != data.task_version_id
        ):
            raise ValidationError("All label sets must use the selected dataset and task versions")
    _optional_package(db, data.project_id, data.artifact_package_id)
    normalized_composition, composed_labels = _compose_label_sets(
        label_sets,
        data.composition,
    )
    if not composed_labels:
        raise ValidationError("Training label composition cannot be empty")
    assisted_keys = _assisted_training_keys(
        db, dataset_version, items, label_sets, normalized_composition,
    )
    protected_splits = protected_pool_splits(split_map)
    assisted_protected_keys = sorted(
        key for key in composed_labels
        if key in assisted_keys and split_map.assignments.get(key) in protected_splits
    )
    if assisted_protected_keys:
        raise ValidationError(
            "Model-assisted articles cannot supply protected evaluation labels: "
            + ", ".join(assisted_protected_keys[:5])
        )
    payload = data.model_dump(exclude={"artifact_package_id"})
    payload["composition"] = normalized_composition
    content = {
        **data.model_dump(exclude={"project_id", "artifact_package_id", "composition"}),
        "composition": normalized_composition,
        "composed_labels_hash": _canonical_hash(composed_labels),
    }
    from .preparation import create_legacy_training_series

    series = create_legacy_training_series(
        db, project_id=data.project_id, name=data.name,
        task_version_id=data.task_version_id, actor=actor,
    )
    training_dataset = models.TrainingDatasetVersion(
        **payload,
        training_dataset_id=series.id,
        version_number=1,
        artifact_package_id=data.artifact_package_id,
        content_hash=_canonical_hash(content),
        created_by_user_id=actor.id,
    )
    db.add(training_dataset)
    _persist(
        db,
        "This exact training dataset version already exists",
        commit=commit,
    )
    db.refresh(training_dataset)
    return training_dataset
