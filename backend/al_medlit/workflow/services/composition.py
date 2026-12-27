"""Domain operations for the canonical learning workflow."""

import hashlib
import re

from sqlalchemy.orm import Session

from al_medlit.auth.models import User
from al_medlit.core.exceptions import (
    ConflictError,
    ValidationError,
)
from al_medlit.core.storage import ObjectStorage
from al_medlit.model_artifacts import quota as artifact_quota
from al_medlit.project.models import Project
from al_medlit.workflow import models, schemas
from al_medlit.workflow.acquisition.pool_governance import protected_pool_splits

from .common import (
    _canonical_hash,
    _chunked,
    _commit,
    _project,
    _scoped,
    _validate_task_input,
    _validate_task_output,
)
from .holdouts import (
    protected_keys_for_dataset_version,
    source_split_constraints,
    validate_source_split_assignments,
)
from .labels import (
    _assisted_training_keys,
    _compose_label_sets,
    _validate_training_label_set,
    create_imported_label_set_from_field,
    create_split_map,
    create_training_dataset_version,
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




def _resource_name(name: str, suffix: str) -> str:
    return f"{name[: 255 - len(suffix)]}{suffix}"


def _unified_group_keys(
    dataset_version: models.DatasetVersion | None,
    items: list[models.DatasetItem],
    provenance_items: dict,
) -> dict[str, str]:
    """Union explicit group keys with article/content identities so articles stay together."""
    from .holdouts import _item_identity
    from .preparation import _identity_tokens

    parents = {item.stable_key: item.stable_key for item in items}

    def root(key: str) -> str:
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    identity_owner: dict[int | str, str] = {}
    for item in items:
        tokens: set[int | str] = {f"explicit:{item.group_key or item.stable_key}"}
        if dataset_version is not None:
            ids, item_tokens = _item_identity(dataset_version, item, provenance_items)
            tokens.update(ids)
            tokens.update(item_tokens)
        else:
            tokens.update(_identity_tokens(item.dataset_version_id, item))
        for token in sorted(tokens, key=str):
            owner = identity_owner.setdefault(token, item.stable_key)
            parents[root(item.stable_key)] = root(owner)

    members_by_root: dict[str, list[models.DatasetItem]] = {}
    for item in items:
        members_by_root.setdefault(root(item.stable_key), []).append(item)

    canonical_by_root = {
        component_root: min(member.group_key or member.stable_key for member in members)
        for component_root, members in members_by_root.items()
    }
    return {
        item.stable_key: canonical_by_root[root(item.stable_key)] for item in items
    }


def _deterministic_group_split(
    items: list[models.DatasetItem],
    *,
    seed: int,
    train_percent: float,
    validation_percent: float,
    split_constraints: dict[str, set[str]] | None = None,
    group_key_by_item: dict[str, str] | None = None,
) -> tuple[dict[str, str], dict[str, int], int]:
    resolved_groups = (
        group_key_by_item
        if group_key_by_item is not None
        else _unified_group_keys(None, items, {})
    )
    groups = sorted(
        {
            resolved_groups.get(item.stable_key) or item.group_key or item.stable_key
            for item in items
        },
        key=lambda group: (
            hashlib.sha256(f"{seed}\0{group}".encode()).digest(),
            group,
        ),
    )
    if len(groups) < 3:
        raise ValidationError(
            "At least three independent fully labeled groups are required for train, "
            "validation, and protected test splits"
        )
    requested_train = round(len(groups) * train_percent / 100)
    requested_validation = round(len(groups) * validation_percent / 100)
    train_count = min(max(requested_train, 1), len(groups) - 2)
    validation_count = min(
        max(requested_validation, 1),
        len(groups) - train_count - 1,
    )
    allowed_by_group = {group: {"train", "validation", "test"} for group in groups}
    for item in items:
        item_group = resolved_groups.get(item.stable_key) or item.group_key or item.stable_key
        allowed_by_group[item_group].intersection_update(
            (split_constraints or {}).get(item.stable_key, {"train", "validation", "test"})
        )
    fixed_test = {group for group, allowed in allowed_by_group.items() if allowed == {"test"}}
    if any(not allowed for allowed in allowed_by_group.values()):
        raise ValidationError("Dataset groups have conflicting protected split requirements")
    if fixed_test:
        # Established test membership stays frozen across training series.
        test_groups = fixed_test
    else:
        eligible_test = [group for group in groups if "test" in allowed_by_group[group]]
        if not eligible_test:
            raise ValidationError(
                "Selected groups cannot provide a protected test split; "
                "include the established held-out examples"
            )
        test_count = min(len(groups) - train_count - validation_count, len(eligible_test))
        test_groups = set(eligible_test[-test_count:])
    remaining = [group for group in groups if group not in test_groups]
    if len(remaining) < 2:
        raise ValidationError(
            "At least two independent fully labeled groups outside protected test "
            "membership are required for train and validation"
        )
    train_count = min(max(requested_train, 1), len(remaining) - 1)
    split_by_group = {group: "test" for group in test_groups}
    split_by_group.update({
        group: "train" if index < train_count else "validation"
        for index, group in enumerate(remaining)
    })
    assignments = {
        item.stable_key: split_by_group[
            resolved_groups.get(item.stable_key) or item.group_key or item.stable_key
        ]
        for item in items
    }
    split_counts = {
        split: sum(1 for assigned in assignments.values() if assigned == split)
        for split in ("train", "validation", "test")
    }
    return assignments, split_counts, len(groups)


def compose_training_dataset_version(
    db: Session,
    data: schemas.TrainingDatasetComposeCreate,
    actor: User,
    *,
    storage: ObjectStorage,
) -> dict:
    # Preparation acquires the project before source label snapshots. Keep the
    # legacy composer in the same order when both APIs run for different users,
    # and lock WorkspaceArtifactQuota before Project when publishing a label set.
    project = _project(db, data.project_id)
    if data.label_field is not None and storage is not None:
        artifact_quota.lock_workspace_artifact_quota(db, workspace_id=project.workspace_id)
    db.query(Project).filter(Project.id == data.project_id).with_for_update().one()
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
    items = (
        db.query(models.DatasetItem)
        .filter(models.DatasetItem.dataset_version_id == dataset_version.id)
        .order_by(models.DatasetItem.id)
        .all()
    )
    if not items:
        raise ValidationError("Training composition requires a materialized dataset")
    missing_inputs = [item.stable_key for item in items if data.input_field not in item.payload]
    if missing_inputs:
        raise ValidationError(
            f"Input field {data.input_field!r} is missing from dataset items: "
            + ", ".join(missing_inputs[:5])
        )
    for item in items:
        _validate_task_input(
            task_version,
            item.payload,
            label=f"Dataset item {item.stable_key!r}",
        )
    if data.label_field is not None:
        missing_labels = [item.stable_key for item in items if data.label_field not in item.payload]
        if missing_labels:
            raise ValidationError(
                f"Label field {data.label_field!r} is missing from dataset items: "
                + ", ".join(missing_labels[:5])
            )
        for item in items:
            _validate_task_output(
                task_version,
                item.payload[data.label_field],
                label=f"Label for dataset item {item.stable_key!r}",
            )
        label_set = None
        labeled_items = items
    else:
        assert data.label_set_version_id is not None
        label_set = _scoped(
            db,
            models.LabelSetVersion,
            data.label_set_version_id,
            data.project_id,
            "Label set version",
        )
        if (
            label_set.dataset_version_id != dataset_version.id
            or label_set.task_version_id != task_version.id
        ):
            raise ValidationError(
                "The selected label set must use the selected dataset and task versions"
            )
        _validate_training_label_set(label_set)
        if not label_set.labels:
            raise ValidationError("The selected label set is empty")
        labeled_items = [item for item in items if item.stable_key in label_set.labels]

    from .preparation import _prepared_provenance_items

    provenance_items = _prepared_provenance_items(db, dataset_version)
    group_key_by_item = _unified_group_keys(dataset_version, items, provenance_items)
    if label_set is not None:
        labeled_groups = {group_key_by_item[item.stable_key] for item in labeled_items}
        incomplete_groups = sorted({
            group_key_by_item[item.stable_key]
            for item in items
            if item.stable_key not in label_set.labels
            and group_key_by_item[item.stable_key] in labeled_groups
        })
        if incomplete_groups:
            raise ValidationError(
                "Training composition requires fully labeled groups; "
                "unlabeled items share selected groups: "
                + ", ".join(incomplete_groups[:5])
            )

    split_constraints = source_split_constraints(
        db, dataset_version, items, data.task_version_id
    )
    if label_set is not None:
        assisted_keys = _assisted_training_keys(
            db,
            dataset_version,
            items,
            [label_set],
            [{"label_set_version_id": label_set.id, "policy": label_set.composition_policy}],
        )
    else:
        assisted_keys = _assisted_training_keys(db, dataset_version, items, [], [])
    assisted_groups = {
        group_key_by_item[item.stable_key]
        for item in items
        if (
            item.stable_key in assisted_keys
            or provenance_items.get(item.stable_key, {}).get("model_assisted") is True
        )
    }
    for item in labeled_items:
        if (
            item.stable_key in assisted_keys
            or provenance_items.get(item.stable_key, {}).get("model_assisted") is True
            or group_key_by_item[item.stable_key] in assisted_groups
        ):
            split_constraints.setdefault(
                item.stable_key, {"train", "validation", "test", "pool"},
            ).discard("test")
    assignments, split_counts, group_count = _deterministic_group_split(
        labeled_items,
        seed=data.seed,
        train_percent=data.train_percent,
        validation_percent=data.validation_percent,
        split_constraints=split_constraints,
        group_key_by_item=group_key_by_item,
    )
    # Keep complete source governance while leaving unlabeled groups for future rounds.
    assignments.update({
        item.stable_key: "pool" for item in items if item.stable_key not in assignments
    })
    validate_source_split_assignments(
        db, dataset_version, items, assignments, data.task_version_id
    )
    split_name = _resource_name(data.name, " split")
    if (
        db.query(models.SplitMap.id)
        .filter(
            models.SplitMap.dataset_version_id == dataset_version.id,
            models.SplitMap.name == split_name,
        )
        .first()
        is not None
    ):
        raise ConflictError("A split map with this training dataset name already exists")

    try:
        if label_set is None:
            assert data.label_field is not None
            label_set = create_imported_label_set_from_field(
                db,
                schemas.ImportedLabelSetFromFieldCreate(
                    project_id=data.project_id,
                    dataset_version_id=dataset_version.id,
                    task_version_id=task_version.id,
                    name=_resource_name(data.name, " imported labels"),
                    label_field=data.label_field,
                    composition_policy="replace",
                ),
                actor,
                storage=storage,
                commit=False,
            )
        split_map = create_split_map(
            db,
            schemas.SplitMapCreate(
                project_id=data.project_id,
                dataset_version_id=dataset_version.id,
                name=split_name,
                strategy="deterministic_group_hash_percentages_v1",
                seed=data.seed,
                group_key_field=(
                    "group_key" if any(item.group_key is not None for item in items) else None
                ),
                assignments=assignments,
                protected_splits=["test"],
            ),
            actor,
            commit=False,
            task_version_id=data.task_version_id,
        )
        training_dataset = create_training_dataset_version(
            db,
            schemas.TrainingDatasetVersionCreate(
                project_id=data.project_id,
                name=data.name,
                dataset_version_id=dataset_version.id,
                task_version_id=task_version.id,
                label_set_version_ids=[label_set.id],
                split_map_id=split_map.id,
                composition=[
                    {
                        "label_set_version_id": label_set.id,
                        "policy": "replace",
                    }
                ],
                preprocessing={
                    "input_field": data.input_field,
                    "target_field": data.label_field or "label",
                    **(
                        {}
                        if data.label_field is not None
                        else {"target_label_set_version_id": label_set.id}
                    ),
                },
            ),
            actor,
            commit=False,
        )
        _commit(db, "Could not compose the training dataset")
    except Exception:
        db.rollback()
        raise
    db.refresh(label_set)
    db.refresh(split_map)
    db.refresh(training_dataset)
    return {
        "training_dataset_version": training_dataset,
        "label_set_version_id": label_set.id,
        "split_map_id": split_map.id,
        "split_counts": split_counts,
        "group_count": group_count,
    }


def compose_training_dataset_labels(
    db: Session,
    project_id: int,
    training_dataset_version_id: int,
    *,
    include_protected: bool = True,
) -> schemas.ComposedTrainingLabelsRead:
    training_dataset = _scoped(
        db,
        models.TrainingDatasetVersion,
        training_dataset_version_id,
        project_id,
        "Training dataset version",
    )
    label_sets = [
        _scoped(
            db,
            models.LabelSetVersion,
            label_set_id,
            project_id,
            "Label set version",
        )
        for label_set_id in training_dataset.label_set_version_ids
    ]
    composition, labels = _compose_label_sets(label_sets, training_dataset.composition)
    if not include_protected:
        dataset_version = _scoped(
            db,
            models.DatasetVersion,
            training_dataset.dataset_version_id,
            project_id,
            "Dataset version",
        )
        protected_keys = protected_keys_for_dataset_version(
            db,
            dataset_version,
            task_version_id=training_dataset.task_version_id,
        )
        if protected_keys:
            labels = {
                key: value
                for key, value in labels.items()
                if key not in protected_keys
            }
    return schemas.ComposedTrainingLabelsRead(
        training_dataset_version_id=training_dataset.id,
        labels=labels,
        label_count=len(labels),
        content_hash=_canonical_hash(labels),
        composition=composition,
    )


def list_training_dataset_versions(
    db: Session, project_id: int
) -> list[models.TrainingDatasetVersion]:
    _project(db, project_id)
    return (
        db.query(models.TrainingDatasetVersion)
        .filter(models.TrainingDatasetVersion.project_id == project_id)
        .order_by(
            models.TrainingDatasetVersion.created_at.desc(),
            models.TrainingDatasetVersion.id.desc(),
        )
        .all()
    )


def list_split_maps(
    db: Session,
    project_id: int,
    dataset_version_id: int | None = None,
    *,
    include_protected: bool = True,
) -> list[models.SplitMap] | list[schemas.SplitMapRead]:
    _project(db, project_id)
    query = db.query(models.SplitMap).filter(models.SplitMap.project_id == project_id)
    if dataset_version_id is not None:
        _scoped(
            db,
            models.DatasetVersion,
            dataset_version_id,
            project_id,
            "Dataset version",
        )
        query = query.filter(models.SplitMap.dataset_version_id == dataset_version_id)
    rows = query.order_by(models.SplitMap.name, models.SplitMap.id).all()
    if include_protected or not rows:
        return rows

    version_ids = sorted({row.dataset_version_id for row in rows})
    versions: dict[int, models.DatasetVersion] = {}
    for batch in _chunked(version_ids):
        for version in db.query(models.DatasetVersion).filter(
            models.DatasetVersion.project_id == project_id,
            models.DatasetVersion.id.in_(batch),
        ):
            versions[version.id] = version
    protected_by_version = {
        version_id: protected_keys_for_dataset_version(db, version)
        for version_id, version in versions.items()
    }
    redacted: list[schemas.SplitMapRead] = []
    for split_map in rows:
        full_counts: dict[str, int] = {}
        for split_name in split_map.assignments.values():
            full_counts[split_name] = full_counts.get(split_name, 0) + 1
        protected_splits = protected_pool_splits(split_map)
        protected_keys = protected_by_version.get(split_map.dataset_version_id, set())
        filtered_assignments = {
            key: split_name
            for key, split_name in split_map.assignments.items()
            if split_name not in protected_splits and key not in protected_keys
        }
        serialized = schemas.SplitMapRead.model_validate(split_map)
        redacted.append(
            serialized.model_copy(
                update={
                    "assignments": filtered_assignments,
                    "split_counts": full_counts,
                }
            )
        )
    return redacted
