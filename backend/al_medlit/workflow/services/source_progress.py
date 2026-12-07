"""Distinct source-item progress from finalized annotation submissions."""

from collections import defaultdict

from sqlalchemy import and_, func, or_
from sqlalchemy.orm import Session

from al_medlit.workflow import models
from al_medlit.workflow.services.common import _chunked, _scoped

_PROGRESS_PARAM_BUDGET = 400


def _grouped_dataset_item_counts(
    db: Session,
    *,
    project_id: int,
    submitted_keys_by_dataset: dict[int, set[str]],
) -> dict[int, int]:
    """Count matching items per dataset version via batched GROUP BY queries."""
    items_by_version: dict[int, int] = defaultdict(int)
    pending_clauses = []
    param_count = 0

    def _flush_clauses() -> None:
        nonlocal param_count
        if not pending_clauses:
            return
        rows = (
            db.query(
                models.DatasetItem.dataset_version_id,
                func.count(models.DatasetItem.id),
            )
            .join(
                models.DatasetVersion,
                models.DatasetItem.dataset_version_id == models.DatasetVersion.id,
            )
            .filter(
                models.DatasetItem.project_id == project_id,
                models.DatasetVersion.project_id == project_id,
                or_(*pending_clauses),
            )
            .group_by(models.DatasetItem.dataset_version_id)
            .all()
        )
        for version_id, count in rows:
            items_by_version[version_id] += count
        pending_clauses.clear()
        param_count = 0

    for dataset_id, submitted_keys in submitted_keys_by_dataset.items():
        if not submitted_keys:
            continue
        sorted_keys = sorted(submitted_keys)
        offset = 0
        while offset < len(sorted_keys):
            available = _PROGRESS_PARAM_BUDGET - param_count - 1
            if available <= 0:
                _flush_clauses()
                available = _PROGRESS_PARAM_BUDGET - 1
            key_slice = sorted_keys[offset : offset + available]
            pending_clauses.append(
                and_(
                    models.DatasetVersion.dataset_id == dataset_id,
                    models.DatasetItem.stable_key.in_(key_slice),
                )
            )
            param_count += 1 + len(key_slice)
            offset += len(key_slice)
            if param_count >= _PROGRESS_PARAM_BUDGET:
                _flush_clauses()
    _flush_clauses()
    return items_by_version


def annotation_progress(
    db: Session, project_id: int, task_version_id: int | None = None,
) -> list[dict]:
    if task_version_id is not None:
        _scoped(db, models.TaskVersion, task_version_id, project_id, "Task version")
    versions = (
        db.query(models.DatasetVersion)
        .filter(models.DatasetVersion.project_id == project_id)
        .order_by(models.DatasetVersion.dataset_id, models.DatasetVersion.version_number)
        .all()
    )
    if not versions:
        return []
    submitted_decisions: dict[tuple[int, int], set[int]] = defaultdict(set)
    submissions = (
        db.query(
            models.RoundSubmission.annotation_round_id,
            models.RoundSubmission.annotator_user_id,
            models.RoundSubmission.decision_ids,
        )
        .join(
            models.AnnotationRound,
            models.RoundSubmission.annotation_round_id == models.AnnotationRound.id,
        )
        .filter(
            models.RoundSubmission.project_id == project_id,
            models.AnnotationRound.project_id == project_id,
            models.AnnotationRound.status.in_(("open", "closed")),
        )
    )
    if task_version_id is not None:
        submissions = submissions.filter(models.AnnotationRound.task_version_id == task_version_id)
    for round_id, annotator_user_id, decision_ids in submissions:
        submitted_decisions[(round_id, annotator_user_id)].update(decision_ids)

    all_decision_ids = sorted(
        {decision_id for ids in submitted_decisions.values() for decision_id in ids}
    )
    submitted_keys_by_dataset: dict[int, set[str]] = defaultdict(set)
    for decision_batch in _chunked(all_decision_ids, 400):
        decisions = (
            db.query(
                models.RoundAnnotationDecision.id,
                models.RoundAnnotationDecision.annotator_user_id,
                models.RoundItem.annotation_round_id,
                models.DatasetVersion.dataset_id,
                models.DatasetItem.stable_key,
            )
            .join(
                models.RoundItem,
                models.RoundAnnotationDecision.round_item_id == models.RoundItem.id,
            )
            .join(models.DatasetItem, models.RoundItem.dataset_item_id == models.DatasetItem.id)
            .join(
                models.DatasetVersion,
                models.DatasetItem.dataset_version_id == models.DatasetVersion.id,
            )
            .filter(
                models.RoundAnnotationDecision.project_id == project_id,
                models.RoundAnnotationDecision.id.in_(decision_batch),
                models.RoundItem.project_id == project_id,
                models.DatasetItem.project_id == project_id,
                models.RoundAnnotationDecision.decision_kind.in_(
                    ("annotation", "correction", "adjudication")
                ),
            )
            .all()
        )
        for decision_id, actor_id, round_id, dataset_id, stable_key in decisions:
            if decision_id in submitted_decisions.get((round_id, actor_id), ()):
                submitted_keys_by_dataset[dataset_id].add(stable_key)

    items_by_version = (
        _grouped_dataset_item_counts(
            db,
            project_id=project_id,
            submitted_keys_by_dataset=submitted_keys_by_dataset,
        )
        if submitted_keys_by_dataset
        else {}
    )
    return [
        {
            "dataset_id": version.dataset_id,
            "dataset_version_id": version.id,
            "total": version.item_count,
            "submitted": items_by_version.get(version.id, 0),
        }
        for version in versions
    ]
