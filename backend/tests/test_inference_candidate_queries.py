from dataclasses import dataclass

import pytest
from sqlalchemy import event

from al_medlit.auth.models import User
from al_medlit.core.exceptions import ValidationError
from al_medlit.core.storage import StoredObject
from al_medlit.corpus import service as corpus_service
from al_medlit.corpus.models import DocumentSentence
from al_medlit.corpus.schemas import DocumentCreate
from al_medlit.evidence.models import EvidenceTarget, EvidenceTargetVersion
from al_medlit.inference import service as inference_service
from al_medlit.inference.decoder import DecodedBlock, DecodedSentence, DecoderResult
from al_medlit.inference.models import (
    EvidencePredictionReview,
    InferenceRun,
    InferenceWindow,
)
from al_medlit.lineage.models import (
    AnnotationSet,
    CorpusSnapshot,
    CorpusSnapshotDocument,
    LineageArtifact,
)
from al_medlit.project.models import Project, ProjectTask, TaskAssignment
from al_medlit.training.models import (
    ComputeProfile,
    ModelCheckpoint,
    TrainingExperiment,
    TrainingJob,
)
from al_medlit.workspace.models import Workspace, WorkspaceMember


@dataclass
class InferenceScope:
    user: User
    project: Project
    target_version: EvidenceTargetVersion
    sentences: list[DocumentSentence]
    run: InferenceRun
    window: InferenceWindow | None


def _inference_scope(
    db,
    *,
    checkpoint_manifest: dict | None = None,
    checkpoint_object: StoredObject | None = None,
    window_config: dict | None = None,
    decoder_config: dict | None = None,
    run_status: str = "succeeded",
    with_window: bool = True,
    document_text: str = "Alpha improved. Beta improved. Gamma improved. Delta improved.",
) -> InferenceScope:
    manifest = {"synthetic_mode": True} if checkpoint_manifest is None else checkpoint_manifest
    model_type = manifest.get("model_type", "evidence_block_sentence_tagger")
    user = User(
        username="candidate-query-reviewer",
        password_hash="unused",
        display_name="Candidate reviewer",
    )
    db.add(user)
    db.flush()
    workspace = Workspace(
        name="Candidate query workspace",
        kind="team",
        created_by=user.id,
    )
    db.add(workspace)
    db.flush()
    db.add(WorkspaceMember(workspace_id=workspace.id, user_id=user.id, role="annotator"))
    project = Project(
        workspace_id=workspace.id,
        name="Candidate query project",
        annotation_schema={},
        settings={},
    )
    db.add(project)
    db.flush()
    task = ProjectTask(
        project_id=project.id,
        annotation_type="evidence_block",
        display_name="Evidence blocks",
    )
    db.add(task)
    db.flush()
    target = EvidenceTarget(
        project_id=project.id,
        task_id=task.id,
        key="benefit",
        name="Benefit",
        is_active=True,
        created_by_user_id=user.id,
    )
    db.add(target)
    db.flush()
    target_version = EvidenceTargetVersion(
        target_id=target.id,
        version_number=1,
        text="Does the treatment help?",
        created_by_user_id=user.id,
    )
    db.add(target_version)
    db.flush()

    document = corpus_service.create_document(
        db,
        DocumentCreate(
            project_id=project.id,
            text=document_text,
        ),
    )
    structure = document.active_structure_version
    sentences = (
        db.query(DocumentSentence)
        .filter(DocumentSentence.structure_version_id == structure.id)
        .order_by(DocumentSentence.ordinal)
        .all()
    )
    assert len(sentences) == 4

    artifacts = [
        LineageArtifact(
            project_id=project.id,
            artifact_type=artifact_type,
            content_hash=content_hash * 64,
            storage_key=f"candidate-query/{artifact_type}.json",
            content_type="application/json",
            size_bytes=1,
            manifest={},
            created_by_user_id=user.id,
        )
        for artifact_type, content_hash in (
            ("corpus_snapshot", "c"),
            ("annotation_set", "a"),
            ("model_checkpoint", "m"),
        )
    ]
    if checkpoint_object is not None:
        artifacts[2].storage_key = checkpoint_object.key
        artifacts[2].content_hash = checkpoint_object.checksum_sha256
        artifacts[2].content_type = checkpoint_object.content_type
        artifacts[2].size_bytes = checkpoint_object.size_bytes
    db.add_all(artifacts)
    db.flush()
    snapshot = CorpusSnapshot(
        project_id=project.id,
        artifact_id=artifacts[0].id,
        name="Candidate query snapshot",
        document_count=1,
    )
    db.add(snapshot)
    db.flush()
    db.add(
        CorpusSnapshotDocument(
            snapshot_id=snapshot.id,
            document_id=document.id,
            structure_version_id=structure.id,
            split="inference",
            group_key=str(document.id),
            source_hash="s" * 64,
        )
    )
    annotation_set = AnnotationSet(
        project_id=project.id,
        artifact_id=artifacts[1].id,
        corpus_snapshot_id=snapshot.id,
        name="Candidate query annotations",
        target_version_ids=[target_version.id],
        block_count=0,
        reviewed_region_count=0,
    )
    profile = ComputeProfile(
        project_id=project.id,
        name="candidate-query-local",
        backend="local",
        config={},
        status="active",
        created_by_user_id=user.id,
    )
    db.add_all([annotation_set, profile])
    db.flush()
    experiment = TrainingExperiment(
        project_id=project.id,
        annotation_set_id=annotation_set.id,
        compute_profile_id=profile.id,
        name="Candidate query experiment",
        model_type=model_type,
        mode="conditioned",
        target_version_ids=[target_version.id],
        config={},
        idempotency_key="candidate-query-experiment",
        created_by_user_id=user.id,
    )
    db.add(experiment)
    db.flush()
    job = TrainingJob(
        experiment_id=experiment.id,
        compute_profile_id=profile.id,
        idempotency_key="candidate-query-job",
        status="succeeded",
    )
    db.add(job)
    db.flush()
    checkpoint = ModelCheckpoint(
        project_id=project.id,
        training_job_id=job.id,
        artifact_id=artifacts[2].id,
        model_type=model_type,
        training_mode="conditioned",
        trained_target_version_ids=[target_version.id],
        max_context_tokens=512,
        manifest=manifest,
        readiness="ready",
    )
    db.add(checkpoint)
    db.flush()
    run = InferenceRun(
        project_id=project.id,
        corpus_snapshot_id=snapshot.id,
        checkpoint_id=checkpoint.id,
        compute_profile_id=profile.id,
        name="Candidate query run",
        target_version_ids=[target_version.id],
        window_config=window_config or {},
        decoder_config=decoder_config or {},
        status=run_status,
        idempotency_key="candidate-query-run",
        created_by_user_id=user.id,
    )
    db.add(run)
    db.flush()
    window = None
    if with_window:
        window = InferenceWindow(
            run_id=run.id,
            document_id=document.id,
            structure_version_id=structure.id,
            target_version_id=target_version.id,
            stable_key="candidate-query-window",
            start_sentence_ordinal=0,
            end_sentence_ordinal=3,
            token_count=12,
            status="pending",
        )
        db.add(window)
    db.commit()
    return InferenceScope(
        user=user,
        project=project,
        target_version=target_version,
        sentences=sentences,
        run=run,
        window=window,
    )


def _decoder_result(sentences: list[DocumentSentence]) -> DecoderResult:
    blocks = tuple(
        DecodedBlock(
            start_sentence_id=sentence.id,
            end_sentence_id=sentence.id,
            start_ordinal=sentence.ordinal,
            end_ordinal=sentence.ordinal,
            start_char=sentence.start_offset,
            end_char=sentence.end_offset,
            confidence=0.9,
            start_confidence=0.9,
            end_confidence=0.9,
            uncertainty=0.1,
            sentence_ordinals=(sentence.ordinal,),
        )
        for sentence in sentences
    )
    decoded_sentences = tuple(
        DecodedSentence(
            id=sentence.id,
            ordinal=sentence.ordinal,
            raw_label="B",
            decoded_label="B",
            probabilities=(0.05, 0.9, 0.05),
            contribution_count=1,
            entropy=0.1,
        )
        for sentence in sentences
    )
    return DecoderResult(
        blocks=blocks,
        suppressed_blocks=(),
        sentences=decoded_sentences,
    )


def _selected_statements(db, operation):
    statements: list[str] = []

    def capture(_connection, _cursor, statement, _parameters, _context, _executemany):
        if statement.lstrip().upper().startswith("SELECT"):
            statements.append(statement)

    bind = db.get_bind()
    event.listen(bind, "before_cursor_execute", capture)
    try:
        result = operation()
    finally:
        event.remove(bind, "before_cursor_execute", capture)
    return result, statements


def test_persist_decoder_result_bulk_fetches_and_reloads_candidates(db):
    scope = _inference_scope(db)
    result = _decoder_result(scope.sentences)
    run_id = scope.run.id
    document_id = scope.sentences[0].structure_version.document_id
    structure_version_id = scope.sentences[0].structure_version_id
    target_version_id = scope.target_version.id
    window_id = scope.window.id

    candidates, statements = _selected_statements(
        db,
        lambda: inference_service.persist_decoder_result(
            db,
            run_id=run_id,
            document_id=document_id,
            structure_version_id=structure_version_id,
            target_version_id=target_version_id,
            result=result,
            source_window_ids=[window_id],
        ),
    )

    candidate_selects = [
        statement
        for statement in statements
        if "FROM evidence_candidate_predictions" in statement
    ]
    assert len(candidates) == 4
    assert len({candidate.id for candidate in candidates}) == 4
    assert len(candidate_selects) == 2


def test_list_candidates_filters_before_bounded_paging_without_n_plus_one(db):
    scope = _inference_scope(db)
    result = _decoder_result(scope.sentences)
    candidates = inference_service.persist_decoder_result(
        db,
        run_id=scope.run.id,
        document_id=scope.sentences[0].structure_version.document_id,
        structure_version_id=scope.sentences[0].structure_version_id,
        target_version_id=scope.target_version.id,
        result=result,
        source_window_ids=[scope.window.id],
    )
    assignment = TaskAssignment(
        project_id=scope.project.id,
        task_id=scope.target_version.target.task_id,
        document_id=candidates[0].document_id,
        assignee_user_id=scope.user.id,
        target_version_id=scope.target_version.id,
        structure_version_id=candidates[0].structure_version_id,
        assignment_scope_key=f"target:{scope.target_version.id}",
        annotator_id=scope.user.username,
        status="assigned",
    )
    db.add(assignment)
    db.flush()
    for candidate, action in zip(
        candidates,
        ("accept", "reject", None, "modify"),
        strict=True,
    ):
        if action is not None:
            db.add(
                EvidencePredictionReview(
                    prediction_id=candidate.id,
                    assignment_id=assignment.id,
                    reviewer_user_id=scope.user.id,
                    action=action,
                    revision=1,
                    metadata_={},
                )
            )
    db.commit()
    expected_ids = [candidate.id for candidate in candidates]
    run_id = scope.run.id
    db.refresh(scope.user)

    page, statements = _selected_statements(
        db,
        lambda: inference_service.list_candidates(
            db,
            run_id=run_id,
            user=scope.user,
            limit=2,
            offset=1,
        ),
    )

    assert [candidate.id for candidate in page] == expected_ids[1:3]
    assert [candidate.review_status for candidate in page] == ["rejected", "pending"]
    assert len(statements) == 2

    accepted = inference_service.list_candidates(
        db,
        run_id=run_id,
        user=scope.user,
        status="accepted",
        limit=1,
        offset=0,
    )
    assert [candidate.id for candidate in accepted] == expected_ids[:1]

    with pytest.raises(ValidationError, match="page size"):
        inference_service.list_candidates(
            db,
            run_id=run_id,
            user=scope.user,
            limit=inference_service.MAX_CANDIDATE_PAGE_SIZE + 1,
        )


def test_download_predictions_uses_single_precomputation_and_keyset_pagination(
    client, db, monkeypatch
):
    import json

    from test_training_run_execution import (
        FakeProbabilityModel,
        MemoryObjectStorage,
        _completed_tfidf_model,
    )

    from al_medlit.auth.security import create_access_token
    from al_medlit.workflow import models, prediction_schemas, schemas, service
    from al_medlit.workflow.services import predictions
    from al_medlit.workflow.services.feedback_scoring import (
        execute_feedback_scoring_run,
        request_feedback_run_materialization,
    )

    monkeypatch.setenv("AL_MEDLIT_WORKER_IMAGE_DIGEST", "a" * 64)
    storage = MemoryObjectStorage()
    scope = _completed_tfidf_model(db, storage, suffix="download-keyset")
    scope.project.settings = {"modules": ["data", "models", "annotate"]}
    orig_items = (
        db.query(models.DatasetItem)
        .filter_by(dataset_version_id=scope.dataset.id)
        .order_by(models.DatasetItem.id)
        .all()
    )
    large_version = service.create_dataset_version(
        db,
        schemas.DatasetVersionCreate(
            project_id=scope.project.id,
            dataset_id=scope.dataset.dataset_id,
            source_revision="large-download-rev",
            source_format="jsonl",
            items=[
                schemas.DatasetItemCreate(
                    stable_key=item.stable_key,
                    group_key=item.group_key,
                    payload=item.payload,
                )
                for item in orig_items
            ]
            + [
                schemas.DatasetItemCreate(
                    stable_key=f"dl-item-{idx:04d}",
                    payload={"text": f"Abstract {idx} positive sample"},
                )
                for idx in range(420)
            ],
        ),
        scope.actor,
    )
    db.commit()

    run = predictions.create_prediction_run(
        db,
        scope.project.id,
        prediction_schemas.PredictionRunCreate(
            name="Keyset download predictions",
            dataset_version_id=large_version.id,
            model_version_id=scope.model_version.id,
            request_key="keyset-download-req",
        ),
        scope.actor,
    )
    request_feedback_run_materialization(
        db, project_id=scope.project.id, feedback_run_id=run.id, actor=scope.actor
    )
    run = execute_feedback_scoring_run(
        db, storage, feedback_run_id=run.id, model_loader=lambda _: FakeProbabilityModel()
    )
    assert run.status == "completed"

    protected_calls = 0
    real_protected_candidate_item_ids = predictions._protected_candidate_item_ids

    def spy_protected(*args, **kwargs):
        nonlocal protected_calls
        protected_calls += 1
        return real_protected_candidate_item_ids(*args, **kwargs)

    monkeypatch.setattr(predictions, "_protected_candidate_item_ids", spy_protected)

    statements: list[tuple[str, tuple | dict]] = []

    def capture(_connection, _cursor, statement, parameters, _context, _executemany):
        if statement.lstrip().upper().startswith("SELECT"):
            statements.append((statement, parameters))

    def assert_keyset_queries() -> None:
        candidate_queries = [
            (stmt, params) for stmt, params in statements if "FROM feedback_candidates" in stmt
        ]
        assert len(candidate_queries) >= 3
        for stmt, params in candidate_queries:
            # SQLAlchemy compiles `.limit(n)` on SQLite as `LIMIT ? OFFSET ?` with offset=0.
            if " OFFSET " in stmt.upper():
                assert stmt.rstrip().upper().endswith("LIMIT ? OFFSET ?")
                assert tuple(params)[-1] == 0
        assert all("dataset_items.stable_key >" in stmt for stmt, _ in candidate_queries[1:])
        assert not any("COUNT(" in stmt.upper() for stmt, _ in statements), statements

    # First verify trainer (include_protected=False) download.
    membership = db.query(WorkspaceMember).filter_by(
        workspace_id=scope.workspace.id, user_id=scope.actor.id
    ).one()
    membership.role = "trainer"
    db.commit()

    headers = {"Authorization": f"Bearer {create_access_token(str(scope.actor.id))}"}
    bind = db.get_bind()
    event.listen(bind, "before_cursor_execute", capture)
    try:
        resp = client.get(
            f"/api/projects/{scope.project.id}/prediction-runs/{run.id}/download?format=jsonl",
            headers=headers,
        )
    finally:
        event.remove(bind, "before_cursor_execute", capture)

    assert resp.status_code == 200, resp.text
    rows = [json.loads(line) for line in resp.text.splitlines()]
    assert len(rows) > 400
    assert protected_calls == 1
    assert_keyset_queries()
    keys = [(row["stable_key"], row["dataset_item_id"]) for row in rows]
    assert keys == sorted(keys)
    assert len(set(keys)) == len(keys)

    # Also verify CSV download works with manager (include_protected=True).
    membership.role = "manager"
    db.commit()
    protected_calls = 0
    statements.clear()
    event.listen(bind, "before_cursor_execute", capture)
    try:
        csv_resp = client.get(
            f"/api/projects/{scope.project.id}/prediction-runs/{run.id}/download?format=csv",
            headers=headers,
        )
    finally:
        event.remove(bind, "before_cursor_execute", capture)
    assert csv_resp.status_code == 200, csv_resp.text
    assert protected_calls == 1
    assert_keyset_queries()
    assert len(csv_resp.text.splitlines()) == len(rows) + 2  # header + at least 1 protected item
