import pytest
from test_round_adjudication_permissions import _decision, _round, _submit
from test_round_adjudication_permissions import paper_tasks as paper_tasks
from test_round_adjudication_permissions import scope as scope
from test_round_adjudication_permissions import workflow_scope as workflow_scope
from test_training_preparation import _source
from test_workflow import _headers

from al_medlit.workflow import models


@pytest.mark.parametrize("state", ["open", "closed"])
@pytest.mark.parametrize("explicit_submissions", [False, True], ids=["automatic", "explicit"])
def test_training_preparation_combines_consensus_with_finalized_adjudication(
    client, db, scope, state, explicit_submissions,
):
    client.headers.update(_headers(scope.manager))
    annotation_round, items = _round(client, scope)
    ordinary_decisions = []
    submission_ids = []
    for actor, disputed_output in zip(scope.annotators, ("relevant", "irrelevant"), strict=True):
        decision_ids = []
        for index, item in enumerate(items):
            response = _decision(
                client, scope, actor, item,
                kind="correction" if index else "annotation",
                output="relevant" if index else disputed_output,
            )
            assert response.status_code == 201, response.text
            decision_ids.append(response.json()["id"])
        ordinary_decisions.extend(decision_ids)
        response = _submit(client, scope, actor, annotation_round, decision_ids)
        assert response.status_code == 201, response.text
        submission_ids.append(response.json()["id"])
    if state == "closed":
        response = client.post(
            f"/api/rounds/{annotation_round['id']}/transition",
            params={"project_id": scope.project.id}, json={"status": state},
        )
        assert response.status_code == 200, response.text
    response = _decision(
        client, scope, scope.manager, items[0], kind="adjudication", output="irrelevant",
    )
    assert response.status_code == 201, response.text
    adjudication_id = response.json()["id"]
    external = _source(client, {"id": scope.project.id}, "External labels", [
        {"key": "external", "text": "Independent training article", "label": "relevant"},
    ])
    round_source = {
        "dataset_version_id": scope.source.id, "annotation_round_id": annotation_round["id"],
    }
    if explicit_submissions:
        round_source["submission_ids"] = list(submission_ids)
    payload = {
        "name": "Adjudicated training", "task_version_id": scope.task.id,
        "sources": [round_source, {"dataset_version_id": external["id"], "label_field": "label"}],
        "idempotency_key": "adjudicated-training",
    }
    path = f"/api/projects/{scope.project.id}/training-datasets"
    unresolved = client.post(f"{path}/preview", json=payload)
    assert unresolved.status_code == 200, unresolved.text
    assert not unresolved.json()["ready"]
    assert any(
        issue["code"] == "invalid_labels" and "disagree" in issue["message"]
        for issue in unresolved.json()["issues"]
    )
    rejected = client.post(f"{path}/prepare", json=payload)
    assert rejected.status_code == 422, rejected.text
    assert "disagree" in rejected.json()["detail"]
    finalized = _submit(client, scope, scope.manager, annotation_round, [adjudication_id])
    assert finalized.status_code == 201, finalized.text
    submission_ids.append(finalized.json()["id"])
    if explicit_submissions:
        excluded_adjudication = client.post(f"{path}/preview", json=payload)
        assert excluded_adjudication.status_code == 200, excluded_adjudication.text
        assert not excluded_adjudication.json()["ready"]
        assert any(
            issue["code"] == "invalid_labels" and "disagree" in issue["message"]
            for issue in excluded_adjudication.json()["issues"]
        )
        round_source["submission_ids"] = list(submission_ids)
    preview = client.post(f"{path}/preview", json=payload)
    assert preview.status_code == 200, preview.text
    assert preview.json()["ready"], preview.text
    assert preview.json()["item_count"] == 3
    assert preview.json()["excluded_unlabeled_count"] == 0
    payload["sources"] = preview.json()["resolved_sources"]
    payload["preview_manifest_hash"] = preview.json()["manifest_hash"]
    prepared = client.post(f"{path}/prepare", json=payload)
    assert prepared.status_code == 201, prepared.text
    version = prepared.json()["training_dataset_version"]
    round_ref = next(
        ref for ref in version["preparation_manifest"]["sources"]
        if ref.get("annotation_round_id") == annotation_round["id"]
    )
    expected_decisions = sorted([*ordinary_decisions, adjudication_id])
    assert round_ref["source_kind"] == "adjudicated"
    assert round_ref["submission_ids"] == sorted(submission_ids)
    assert round_ref["source_decision_ids"] == expected_decisions
    label_set = db.get(models.LabelSetVersion, round_ref["label_set_version_id"])
    expected_labels = {
        db.get(models.DatasetItem, item["dataset_item_id"]).stable_key:
        "relevant" if index else "irrelevant"
        for index, item in enumerate(items)
    }
    assert label_set.labels == expected_labels
    assert label_set.source_kind == "adjudicated"
    assert label_set.source_submission_ids == sorted(submission_ids)
    assert label_set.source_decision_ids == expected_decisions
    db.expire_all()
    assert db.get(models.AnnotationRound, annotation_round["id"]).status == state


def test_compose_training_dataset_with_label_field_locks_quota_before_project(
    client, db, scope, tmp_path, monkeypatch,
):
    from sqlalchemy.orm import Query

    from al_medlit.core.storage import LocalObjectStorage
    from al_medlit.model_artifacts.models import WorkspaceArtifactQuota
    from al_medlit.project.models import Project
    from al_medlit.workflow import schemas
    from al_medlit.workflow.services import composition

    client.headers.update(_headers(scope.manager))
    external = _source(
        client,
        {"id": scope.project.id},
        "Compose lock source",
        [
            {"key": f"doc-{idx}", "text": f"Medical abstract {idx}", "label": "relevant"}
            for idx in range(5)
        ],
    )
    storage = LocalObjectStorage(tmp_path / "compose-lock-storage")

    locked_entities: list[object] = []
    real_with_for_update = Query.with_for_update

    def track_with_for_update(query, *args, **kwargs):
        locked_entities.append(query.column_descriptions[0].get("entity"))
        return real_with_for_update(query, *args, **kwargs)

    monkeypatch.setattr(Query, "with_for_update", track_with_for_update)

    result = composition.compose_training_dataset_version(
        db,
        schemas.TrainingDatasetComposeCreate(
            project_id=scope.project.id,
            name="Compose canonical lock order",
            dataset_version_id=external["id"],
            task_version_id=scope.task.id,
            input_field="text",
            label_field="label",
            train_percent=60,
            validation_percent=20,
            seed=42,
        ),
        scope.manager,
        storage=storage,
    )
    assert result["training_dataset_version"].id is not None
    assert WorkspaceArtifactQuota in locked_entities
    assert Project in locked_entities
    assert locked_entities.index(WorkspaceArtifactQuota) < locked_entities.index(Project)


def test_create_learning_cycle_locks_project_before_next_sequence(db, scope, monkeypatch):
    from sqlalchemy.orm import Query

    from al_medlit.project.models import Project
    from al_medlit.workflow import schemas
    from al_medlit.workflow.services import cycles

    locked_before_next_sequence: list[object] = []
    locked_entities: list[object] = []
    real_with_for_update = Query.with_for_update
    real_next_sequence = cycles._next_sequence

    def track_with_for_update(query, *args, **kwargs):
        locked_entities.append(query.column_descriptions[0].get("entity"))
        return real_with_for_update(query, *args, **kwargs)

    def track_next_sequence(*args, **kwargs):
        locked_before_next_sequence.extend(locked_entities)
        return real_next_sequence(*args, **kwargs)

    monkeypatch.setattr(Query, "with_for_update", track_with_for_update)
    monkeypatch.setattr(cycles, "_next_sequence", track_next_sequence)

    first = cycles.create_learning_cycle(
        db,
        schemas.LearningCycleCreate(
            project_id=scope.project.id,
            name="Cycle one",
            task_version_id=scope.task.id,
            source_dataset_version_id=scope.source.id,
            feedback_sources=[
                schemas.LearningFeedbackSource(
                    producer_type="human_disagreement",
                    name="Annotator disagreement",
                )
            ],
        ),
        scope.manager,
    )
    second = cycles.create_learning_cycle(
        db,
        schemas.LearningCycleCreate(
            project_id=scope.project.id,
            name="Cycle two",
            task_version_id=scope.task.id,
            source_dataset_version_id=scope.source.id,
            feedback_sources=[
                schemas.LearningFeedbackSource(
                    producer_type="human_disagreement",
                    name="Annotator disagreement",
                )
            ],
        ),
        scope.manager,
    )

    assert Project in locked_before_next_sequence
    assert (first.sequence, second.sequence) == (1, 2)


def _assisted_exposure_round(client, db, scope, *, annotator_ids):
    from al_medlit.workflow import schemas, service

    items = (
        db.query(models.DatasetItem)
        .filter_by(dataset_version_id=scope.source.id)
        .order_by(models.DatasetItem.id)
        .all()
    )
    feedback_run = service.create_feedback_run(
        db,
        schemas.FeedbackRunCreate(
            project_id=scope.project.id,
            dataset_version_id=scope.source.id,
            task_version_id=scope.task.id,
            producer_type="external_llm",
            provider="approved-local",
            external_model_id="reviewer",
            exact_revision="r1",
            prompt_template_hash="a" * 64,
            configuration={"temperature": 0},
            data_egress_policy={"mode": "local_only"},
        ),
        scope.manager,
    )
    feedback_set = service.create_feedback_set(
        db,
        schemas.FeedbackSetCreate(
            project_id=scope.project.id,
            feedback_run_id=feedback_run.id,
            candidates=[
                schemas.FeedbackCandidateCreate(
                    dataset_item_id=item.id,
                    output="relevant",
                    score=0.9,
                )
                for item in items
            ],
        ),
        scope.manager,
    )
    candidates = service.list_feedback_candidates(db, scope.project.id, feedback_set.id)
    annotation_round = service.create_annotation_round(
        db,
        schemas.AnnotationRoundCreate(
            project_id=scope.project.id,
            name="Assisted exposure round",
            dataset_version_id=scope.source.id,
            task_version_id=scope.task.id,
            feedback_set_version_id=feedback_set.id,
            assistance_policy="immediate_suggestions",
            reannotation_mode="full_dataset",
            annotator_user_ids=annotator_ids,
        ),
        scope.manager,
    )
    service.transition_annotation_round(db, scope.project.id, annotation_round.id, "open")
    round_items = service.list_round_items(db, scope.project.id, annotation_round.id)
    return annotation_round, round_items[0], candidates[0]


def test_unassigned_create_feedback_decision_is_rejected_with_403(client, db, scope):
    from al_medlit.workflow import schemas, service

    annotation_round, round_item, candidate = _assisted_exposure_round(
        client, db, scope, annotator_ids=[scope.annotators[0].id]
    )
    exposure = service.create_feedback_exposure(
        db,
        schemas.FeedbackExposureCreate(
            project_id=scope.project.id,
            round_item_id=round_item.id,
            feedback_candidate_id=candidate.id,
            exposure_mode="immediate_suggestions",
        ),
        scope.annotators[0],
    )
    reassign = client.patch(
        f"/api/rounds/{annotation_round.id}/annotators",
        params={"project_id": scope.project.id},
        json={"annotator_user_ids": [scope.annotators[1].id], "open_to_all_annotators": False},
        headers=_headers(scope.manager),
    )
    assert reassign.status_code == 200, reassign.text

    rejected = client.post(
        "/api/feedback-runs/decisions",
        json={
            "project_id": scope.project.id,
            "feedback_exposure_id": exposure.id,
            "decision": "accepted",
        },
        headers=_headers(scope.annotators[0]),
    )
    assert rejected.status_code == 403, rejected.text
    assert "assigned" in rejected.json()["detail"].lower()


def test_create_feedback_exposure_locks_item_then_round_after_project(
    client, db, scope, monkeypatch
):
    from sqlalchemy.orm import Query

    from al_medlit.project.models import Project
    from al_medlit.workflow import schemas, service

    annotation_round, round_item, candidate = _assisted_exposure_round(
        client, db, scope, annotator_ids=[scope.annotators[0].id]
    )

    locked: list[tuple[object, bool]] = []
    real_with_for_update = Query.with_for_update

    def track_with_for_update(query, *args, **kwargs):
        locked.append((query.column_descriptions[0].get("entity"), bool(kwargs.get("read"))))
        return real_with_for_update(query, *args, **kwargs)

    monkeypatch.setattr(Query, "with_for_update", track_with_for_update)

    exposure = service.create_feedback_exposure(
        db,
        schemas.FeedbackExposureCreate(
            project_id=scope.project.id,
            round_item_id=round_item.id,
            feedback_candidate_id=candidate.id,
            exposure_mode="immediate_suggestions",
        ),
        scope.annotators[0],
    )
    assert exposure.id is not None
    assert annotation_round.id is not None
    assert locked == [
        (Project, True),
        (models.RoundItem, True),
        (models.AnnotationRound, True),
    ]


@pytest.mark.parametrize("status", ["draft", "cancelled"])
def test_draft_and_cancelled_round_work_context_and_work_items_blocked_for_non_managers(
    client, db, scope, status
):
    from al_medlit.workflow import schemas, service

    annotation_round = service.create_annotation_round(
        db,
        schemas.AnnotationRoundCreate(
            project_id=scope.project.id,
            name=f"Restricted {status} round",
            dataset_version_id=scope.source.id,
            task_version_id=scope.task.id,
            assistance_policy="blind",
            reannotation_mode="full_dataset",
            annotator_user_ids=[scope.annotators[0].id],
        ),
        scope.manager,
    )
    if status == "cancelled":
        service.transition_annotation_round(db, scope.project.id, annotation_round.id, "open")
        service.transition_annotation_round(db, scope.project.id, annotation_round.id, "cancelled")

    for actor, expected_status in ((scope.annotators[0], 403), (scope.manager, 200)):
        ctx_resp = client.get(
            f"/api/rounds/{annotation_round.id}/work-context",
            headers=_headers(actor),
        )
        assert ctx_resp.status_code == expected_status, ctx_resp.text
        items_resp = client.get(
            f"/api/rounds/{annotation_round.id}/work-items",
            params={"project_id": scope.project.id},
            headers=_headers(actor),
        )
        assert items_resp.status_code == expected_status, items_resp.text


def test_compose_training_dataset_checks_unified_group_keys_before_partial_label_check(
    client, db, scope, tmp_path
):
    from al_medlit.core.exceptions import ValidationError
    from al_medlit.core.storage import LocalObjectStorage
    from al_medlit.workflow import schemas, service
    from al_medlit.workflow.services import composition

    records = [
        {"key": "shared-a", "group": "group-alpha", "text": "Shared study A", "pmid": "777001"},
        {"key": "shared-b", "group": "group-beta", "text": "Shared study B", "pmid": "777001"},
        *[
            {"key": f"ind-{i}", "group": f"ind-group-{i}", "text": f"Independent paper {i}"}
            for i in range(6)
        ],
    ]
    client.headers.update(_headers(scope.manager))
    source = _source(client, {"id": scope.project.id}, "Unified group partial source", records)
    labels = service.create_label_set_version(
        db,
        schemas.LabelSetVersionCreate(
            project_id=scope.project.id,
            dataset_version_id=source["id"],
            task_version_id=scope.task.id,
            name="Partial unified labels",
            source_kind="imported",
            labels={
                "shared-a": "relevant",
                **{f"ind-{i}": "relevant" for i in range(6)},
            },
        ),
        scope.manager,
    )
    with pytest.raises(ValidationError, match="fully labeled groups"):
        composition.compose_training_dataset_version(
            db,
            schemas.TrainingDatasetComposeCreate(
                project_id=scope.project.id,
                name="Partial unified compose",
                dataset_version_id=source["id"],
                task_version_id=scope.task.id,
                input_field="text",
                label_set_version_id=labels.id,
                train_percent=60,
                validation_percent=20,
                seed=42,
            ),
            scope.manager,
            storage=LocalObjectStorage(tmp_path / "unified-compose"),
        )


@pytest.mark.parametrize(
    "bad_value",
    ["16GB", -1, True, False, 1.5, None, [], {}],
)
def test_create_execution_environment_rejects_invalid_minimum_device_memory_bytes_with_422(
    client, db, scope, bad_value
):
    from al_medlit.workspace.models import WorkspaceMember

    membership = (
        db.query(WorkspaceMember)
        .filter_by(workspace_id=scope.project.workspace_id, user_id=scope.manager.id)
        .one()
    )
    membership.role = "admin"
    db.commit()

    response = client.post(
        "/api/environments",
        json={
            "project_id": scope.project.id,
            "name": f"Bad mem env {type(bad_value).__name__}-{bad_value!r}",
            "environment_class": "classical-cpu",
            "image_digest": "a" * 64,
            "package_manifest": {},
            "hardware_constraints": {"minimum_device_memory_bytes": bad_value},
        },
        headers=_headers(scope.manager),
    )
    assert response.status_code == 422, response.text


def test_workflow_in_queries_handle_over_1000_ids_on_sqlite(db, scope, paper_tasks):
    import sqlite3

    from al_medlit.core.exceptions import ValidationError
    from al_medlit.corpus.models import Document
    from al_medlit.project.models import Project
    from al_medlit.workflow import prediction_schemas, schemas, service
    from al_medlit.workflow.services import composition, predictions, selection
    from al_medlit.workflow.services.common import _canonical_hash

    count = 1100
    dataset = service.create_dataset(
        db,
        schemas.DatasetCreate(
            project_id=scope.project.id,
            name="Large IN dataset",
            source_type="upload",
        ),
        scope.manager,
    )
    version = service.create_dataset_version(
        db,
        schemas.DatasetVersionCreate(
            project_id=scope.project.id,
            dataset_id=dataset.id,
            source_revision="v1",
            source_format="jsonl",
            items=[
                schemas.DatasetItemCreate(
                    stable_key=f"large-item-{idx:04d}",
                    payload={"text": f"Paper text {idx}"},
                )
                for idx in range(count)
            ],
        ),
        scope.manager,
    )
    items = (
        db.query(models.DatasetItem)
        .filter_by(dataset_version_id=version.id)
        .order_by(models.DatasetItem.id)
        .all()
    )
    item_ids = [item.id for item in items]

    # Seed an open round with all 1,100 items, plus a selection run and selection set.
    open_round = service.create_annotation_round(
        db,
        schemas.AnnotationRoundCreate(
            project_id=scope.project.id,
            name="Large open round",
            dataset_version_id=version.id,
            task_version_id=scope.task.id,
            assistance_policy="blind",
            reannotation_mode="full_dataset",
            annotator_user_ids=[scope.annotators[0].id],
        ),
        scope.manager,
    )
    service.transition_annotation_round(db, scope.project.id, open_round.id, "open")
    sel_run = models.SelectionRun(
        project_id=scope.project.id,
        dataset_version_id=version.id,
        task_version_id=scope.task.id,
        strategy="all",
        created_by_user_id=scope.manager.id,
    )
    db.add(sel_run)
    db.flush()

    # Seed a completed prediction run with 1,100 candidates and a split map across 1,050 versions.
    pred_run = models.FeedbackRun(
        project_id=scope.project.id,
        dataset_version_id=version.id,
        task_version_id=scope.task.id,
        producer_type="registered_model",
        status="completed",
        created_by_user_id=scope.manager.id,
        configuration={
            "standalone_prediction_v1": {
                "name": "Large review run",
                "request_key": "large-pred-key",
                "request_hash": "0" * 64,
            }
        },
    )
    db.add(pred_run)
    db.flush()
    fb_set = models.FeedbackSetVersion(
        project_id=scope.project.id,
        feedback_run_id=pred_run.id,
        dataset_version_id=version.id,
        task_version_id=scope.task.id,
        candidate_count=count,
        content_hash=_canonical_hash({"count": count}),
    )
    db.add(fb_set)
    db.flush()
    pred_run.output_feedback_set_version_id = fb_set.id
    db.add_all(
        [
            models.FeedbackCandidate(
                project_id=scope.project.id,
                feedback_set_version_id=fb_set.id,
                dataset_item_id=item.id,
                candidate_key="primary",
                output="relevant",
                score=0.8,
                content_hash=_canonical_hash({"item": item.id}),
            )
            for item in items
        ]
    )

    # Create 1,050 DatasetVersions and SplitMaps for composition.list_split_maps.
    extra_versions = [
        models.DatasetVersion(
            project_id=scope.project.id,
            dataset_id=dataset.id,
            version_number=idx + 2,
            source_revision=f"rev-{idx + 2}",
            source_format="jsonl",
            item_count=0,
            content_hash=_canonical_hash({"rev": idx + 2}),
        )
        for idx in range(1050)
    ]
    db.add_all(extra_versions)
    db.flush()
    db.add_all(
        [
            models.SplitMap(
                project_id=scope.project.id,
                dataset_version_id=ver.id,
                name=f"split-{ver.id}",
                strategy="manual",
                assignments={},
                protected_splits=["test"],
                content_hash=_canonical_hash({"ver": ver.id}),
            )
            for ver in extra_versions
        ]
    )

    # Create 1,050 Document rows + paper entity selection set for document-entity validation.
    docs = [
        Document(project_id=scope.project.id, text=f"Doc {idx}", source="test", metadata_={})
        for idx in range(1050)
    ]
    db.add_all(docs)
    db.flush()
    entity_dataset = service.create_dataset(
        db,
        schemas.DatasetCreate(
            project_id=scope.project.id,
            name="Large entity docs",
            source_type="project_corpus",
        ),
        scope.manager,
    )
    entity_version = models.DatasetVersion(
        project_id=scope.project.id,
        dataset_id=entity_dataset.id,
        version_number=1,
        source_revision="v1",
        source_format="project_corpus",
        item_count=len(docs),
        content_hash=_canonical_hash({"docs": len(docs)}),
    )
    db.add(entity_version)
    db.flush()
    entity_items = [
        models.DatasetItem(
            project_id=scope.project.id,
            dataset_version_id=entity_version.id,
            stable_key=f"doc-{doc.id}",
            payload={"text": doc.text, "document_id": doc.id},
            content_hash=_canonical_hash({"doc_id": doc.id}),
        )
        for doc in docs
    ]
    db.add_all(entity_items)
    db.flush()
    entity_sel_run = models.SelectionRun(
        project_id=scope.project.id,
        dataset_version_id=entity_version.id,
        task_version_id=paper_tasks.entities.id,
        strategy="all",
        created_by_user_id=scope.manager.id,
    )
    db.add(entity_sel_run)
    db.flush()
    entity_sel_set = models.SelectionSetVersion(
        project_id=scope.project.id,
        selection_run_id=entity_sel_run.id,
        version_number=1,
        items=[
            {"dataset_item_id": item.id, "rank": idx + 1} for idx, item in enumerate(entity_items)
        ],
        item_count=len(entity_items),
        content_hash=_canonical_hash({"entity_items": len(entity_items)}),
    )
    db.add(entity_sel_set)
    # Create 1,010 extra projects for rounds.list_workspace_round_work_contexts (>500 & >999).
    db.add_all(
        [
            Project(
                workspace_id=scope.project.workspace_id,
                name=f"Extra work context project {idx}",
                settings={"modules": ["annotate"]},
            )
            for idx in range(1010)
        ]
    )
    db.commit()

    raw_conn = db.connection().connection.driver_connection
    previous_limit = raw_conn.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER)
    raw_conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
    try:
        unavailable = selection._unavailable_selection_item_ids(db, sel_run)
        assert unavailable == set(item_ids)

        assert predictions._submitted_items(db, pred_run, item_ids) == set()

        with pytest.raises(ValidationError, match="No eligible items remain"):
            predictions.create_review_round(
                db,
                scope.project.id,
                pred_run.id,
                prediction_schemas.PredictionReviewCreate(
                    name="Large review",
                    request_key="large-review",
                    dataset_item_ids=item_ids,
                ),
                scope.manager,
            )

        from al_medlit.workflow.services import rounds as round_service

        round_service._validate_document_entity_source(
            db, paper_tasks.entities, entity_version, entity_sel_set
        )

        work_contexts = round_service.list_workspace_round_work_contexts(
            db, workspace_id=scope.project.workspace_id, actor=scope.annotators[0], limit=10
        )
        assert [ctx["round"]["id"] for ctx in work_contexts] == [open_round.id]

        split_maps = composition.list_split_maps(
            db, scope.project.id, include_protected=False
        )
        assert len(split_maps) >= 1050
    finally:
        raw_conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, previous_limit)
