"""Regression coverage for Phase 5-8 audit fixes."""

from test_evidence_blocks import _block_payload, _setup_evidence_project
from test_inference_candidate_queries import _decoder_result, _inference_scope, _selected_statements
from test_paper_entity_rounds import paper_tasks as paper_tasks
from test_round_adjudication_permissions import _decision, _round, _submit
from test_round_adjudication_permissions import scope as scope
from test_workflow import _headers
from test_workflow import workflow_scope as workflow_scope

from al_medlit.corpus import service as corpus_service
from al_medlit.corpus.models import Document, DocumentSentence
from al_medlit.corpus.schemas import DocumentCreate
from al_medlit.inference import service as inference_service
from al_medlit.inference.models import InferenceWindow
from al_medlit.lineage.models import CorpusSnapshotDocument
from al_medlit.project.models import Project, TaskAssignment
from al_medlit.workflow import models, schemas
from al_medlit.workspace.models import WorkspaceMember


def test_evidence_adjudication_exposes_reviewed_coverage_and_allows_negative_reviewer(
    client, db
):
    ctx = _setup_evidence_project(client, "evidence-negative-reviewer")
    project_id = ctx["project"]["id"]
    document_id = ctx["document"]["id"]
    structure_id = ctx["structure"]["structure_version"]["id"]
    target_id = ctx["version"]["id"]
    guideline_id = ctx["guideline"]["id"]
    sentences = ctx["structure"]["sentences"]

    project = db.get(Project, project_id)
    assert project is not None
    project.workspace.kind = "team"
    db.commit()

    for username in ("alice", "bob"):
        assignment = client.post(
            f"/api/projects/{project_id}/assignments",
            json={
                "task_id": ctx["task"]["id"],
                "document_id": document_id,
                "annotator_id": username,
                "target_version_id": target_id,
                "guideline_version_id": guideline_id,
            },
        )
        assert assignment.status_code == 200, assignment.text

    alice_block = client.post(
        "/api/annotations",
        json=_block_payload(ctx, 0, 0, annotator_id="alice"),
    ).json()

    coverage_url = (
        f"/api/projects/{project_id}/documents/{document_id}"
        "/evidence-review-coverage/mark-reviewed"
    )
    alice_token = client._token_for("alice")
    bob_token = client._token_for("bob")

    alice_reviewed = client.post(
        coverage_url,
        json={
            "target_version_id": target_id,
            "structure_version_id": structure_id,
            "guideline_version_id": guideline_id,
            "start_sentence_id": sentences[0]["id"],
            "end_sentence_id": sentences[0]["id"],
        },
        headers={"Authorization": f"Bearer {alice_token}"},
    )
    assert alice_reviewed.status_code == 200, alice_reviewed.text

    # Bob submits zero evidence blocks and only partially reviews sentence 1 (not sentence 0).
    bob_partial = client.post(
        coverage_url,
        json={
            "target_version_id": target_id,
            "structure_version_id": structure_id,
            "guideline_version_id": guideline_id,
            "start_sentence_id": sentences[1]["id"],
            "end_sentence_id": sentences[1]["id"],
        },
        headers={"Authorization": f"Bearer {bob_token}"},
    )
    assert bob_partial.status_code == 200, bob_partial.text

    for assignment in client.get(f"/api/projects/{project_id}/assignments").json():
        db.get(TaskAssignment, assignment["id"]).status = "submitted"
    db.commit()

    adjudication_url = (
        f"/api/projects/{project_id}/documents/{document_id}/evidence-adjudication"
    )
    comparison = client.get(
        adjudication_url,
        params={
            "target_version_id": target_id,
            "structure_version_id": structure_id,
            "guideline_version_id": guideline_id,
        },
    )
    assert comparison.status_code == 200, comparison.text
    payload = comparison.json()
    assert [block["annotation_id"] for block in payload["blocks"]] == [alice_block["id"]]
    assert len(payload["reviewed_coverage"]) >= 2

    partial_rejected = client.post(
        adjudication_url,
        json={
            "target_version_id": target_id,
            "structure_version_id": structure_id,
            "guideline_version_id": guideline_id,
            "strategy": "a",
            "source_annotation_ids": [alice_block["id"]],
        },
    )
    assert partial_rejected.status_code == 422
    assert "at least two annotators" in partial_rejected.json()["detail"].lower()

    # Once Bob marks full document coverage with zero blocks, team adjudication succeeds.
    bob_assignment_id = next(
        assignment["id"]
        for assignment in client.get(f"/api/projects/{project_id}/assignments").json()
        if assignment["annotator_id"] == "bob"
    )
    db.get(TaskAssignment, bob_assignment_id).status = "in_progress"
    db.commit()

    bob_full = client.post(
        coverage_url,
        json={
            "target_version_id": target_id,
            "structure_version_id": structure_id,
            "guideline_version_id": guideline_id,
            "start_sentence_id": sentences[0]["id"],
            "end_sentence_id": sentences[-1]["id"],
        },
        headers={"Authorization": f"Bearer {bob_token}"},
    )
    assert bob_full.status_code == 200, bob_full.text

    db.get(TaskAssignment, bob_assignment_id).status = "submitted"
    db.commit()

    promoted = client.post(
        adjudication_url,
        json={
            "target_version_id": target_id,
            "structure_version_id": structure_id,
            "guideline_version_id": guideline_id,
            "strategy": "a",
            "source_annotation_ids": [alice_block["id"]],
        },
    )
    assert promoted.status_code == 201, promoted.text


def test_closed_round_allows_subset_adjudication_and_rejects_ordinary_annotation_submission(
    client, db, scope
):
    annotation_round, items = _round(client, scope)
    assert len(items) == 2

    for actor, first_output in zip(scope.annotators, ("relevant", "irrelevant"), strict=True):
        decision_ids = []
        for index, item in enumerate(items):
            decision = _decision(
                client,
                scope,
                actor,
                item,
                output=first_output if index == 0 else "relevant",
            )
            assert decision.status_code == 201, decision.text
            decision_ids.append(decision.json()["id"])
        submission = _submit(client, scope, actor, annotation_round, decision_ids)
        assert submission.status_code == 201, submission.text

    pending_annotation = _decision(
        client, scope, scope.annotators[0], items[1], kind="annotation", output="relevant"
    )
    assert pending_annotation.status_code == 201, pending_annotation.text

    closed = client.post(
        f"/api/rounds/{annotation_round['id']}/transition",
        params={"project_id": scope.project.id},
        json={"status": "closed"},
        headers=_headers(scope.manager),
    )
    assert closed.status_code == 200, closed.text

    rejected_closed_decision = _decision(
        client, scope, scope.annotators[0], items[0], kind="annotation", output="relevant"
    )
    assert rejected_closed_decision.status_code == 409, rejected_closed_decision.text

    rejected_closed_submission = _submit(
        client, scope, scope.annotators[0], annotation_round, [pending_annotation.json()["id"]]
    )
    assert rejected_closed_submission.status_code == 409, rejected_closed_submission.text

    subset_adjudication = _decision(
        client, scope, scope.manager, items[0], kind="adjudication", output="relevant"
    )
    assert subset_adjudication.status_code == 201, subset_adjudication.text

    subset_submitted = _submit(
        client, scope, scope.manager, annotation_round, [subset_adjudication.json()["id"]]
    )
    assert subset_submitted.status_code == 201, subset_submitted.text
    assert db.query(models.RoundSubmission).count() == 3


def test_split_map_read_populates_and_preserves_split_counts():
    computed = schemas.SplitMapRead.model_validate(
        {
            "id": 1,
            "project_id": 7,
            "dataset_version_id": 22,
            "name": "Patient split",
            "strategy": "deterministic_group_hash",
            "seed": 42,
            "group_key_field": "patient_id",
            "assignments": {
                "101": "train",
                "102": "train",
                "103": "validation",
                "104": "test",
            },
            "protected_splits": ["test"],
            "content_hash": "hash",
            "created_by_user_id": 1,
        }
    )
    assert computed.split_counts == {"train": 2, "validation": 1, "test": 1}

    preserved = schemas.SplitMapRead.model_validate(
        {
            "id": 2,
            "project_id": 7,
            "dataset_version_id": 22,
            "name": "Summarized split",
            "strategy": "deterministic_group_hash",
            "seed": 42,
            "group_key_field": None,
            "assignments": {},
            "split_counts": {"train": 10, "validation": 2, "test": 3},
            "protected_splits": ["test"],
            "content_hash": "hash",
            "created_by_user_id": 1,
        }
    )
    assert preserved.split_counts == {"train": 10, "validation": 2, "test": 3}


def test_list_candidates_excludes_workflow_split_holdouts_in_bounded_sql(db):
    scope = _inference_scope(db)
    held_doc_id = scope.sentences[0].structure_version.document_id
    held_doc = db.get(Document, held_doc_id)
    assert held_doc is not None
    held_doc.metadata_ = {"doi": "https://doi.org/10.1000/Held.1"}

    open_doc = corpus_service.create_document(
        db,
        DocumentCreate(
            project_id=scope.project.id,
            text="First open. Second open. Third open. Fourth open.",
        ),
    )
    open_structure = open_doc.active_structure_version
    open_sentences = (
        db.query(DocumentSentence)
        .filter(DocumentSentence.structure_version_id == open_structure.id)
        .order_by(DocumentSentence.ordinal)
        .all()
    )
    db.add(
        CorpusSnapshotDocument(
            snapshot_id=scope.run.corpus_snapshot_id,
            document_id=open_doc.id,
            structure_version_id=open_structure.id,
            split="inference",
            group_key=str(open_doc.id),
            source_hash="o" * 64,
        )
    )
    open_window = InferenceWindow(
        run_id=scope.run.id,
        document_id=open_doc.id,
        structure_version_id=open_structure.id,
        target_version_id=scope.target_version.id,
        stable_key="open-doc-window",
        start_sentence_ordinal=0,
        end_sentence_ordinal=3,
        token_count=12,
        status="pending",
    )
    db.add(open_window)
    db.flush()

    held_candidates = inference_service.persist_decoder_result(
        db,
        run_id=scope.run.id,
        document_id=held_doc_id,
        structure_version_id=scope.sentences[0].structure_version_id,
        target_version_id=scope.target_version.id,
        result=_decoder_result(scope.sentences),
        source_window_ids=[scope.window.id],
    )
    open_candidates = inference_service.persist_decoder_result(
        db,
        run_id=scope.run.id,
        document_id=open_doc.id,
        structure_version_id=open_structure.id,
        target_version_id=scope.target_version.id,
        result=_decoder_result(open_sentences),
        source_window_ids=[open_window.id],
    )

    dataset = models.Dataset(
        project_id=scope.project.id,
        name="Holdout corpus source",
        source_type="upload",
        created_by_user_id=scope.user.id,
    )
    db.add(dataset)
    db.flush()
    dataset_version = models.DatasetVersion(
        project_id=scope.project.id,
        dataset_id=dataset.id,
        version_number=1,
        source_revision="rev-1",
        source_format="jsonl",
        content_hash="v" * 64,
        item_count=2,
        created_by_user_id=scope.user.id,
    )
    db.add(dataset_version)
    db.flush()
    db.add_all(
        [
            models.DatasetItem(
                project_id=scope.project.id,
                dataset_version_id=dataset_version.id,
                stable_key="held-item",
                payload={"doi": "DOI:10.1000/HELD.1"},
                content_hash="h" * 64,
            ),
            models.DatasetItem(
                project_id=scope.project.id,
                dataset_version_id=dataset_version.id,
                stable_key="open-item",
                payload={"doi": "10.1000/open.1"},
                content_hash="p" * 64,
            ),
        ]
    )
    db.add(
        models.SplitMap(
            project_id=scope.project.id,
            dataset_version_id=dataset_version.id,
            name="Governance holdout split",
            strategy="deterministic_group_hash",
            seed=42,
            assignments={"held-item": "test", "open-item": "train"},
            protected_splits=["test"],
            content_hash="s" * 64,
            created_by_user_id=scope.user.id,
        )
    )
    db.commit()
    run_id = scope.run.id
    db.refresh(scope.user)

    visible, statements = _selected_statements(
        db,
        lambda: inference_service.list_candidates(
            db,
            run_id=run_id,
            user=scope.user,
        ),
    )
    assert [candidate.id for candidate in visible] == [c.id for c in open_candidates]
    assert len(statements) == 2

    db.query(WorkspaceMember).filter_by(user_id=scope.user.id).update({"role": "manager"})
    db.commit()
    db.refresh(scope.user)

    manager_visible = inference_service.list_candidates(
        db,
        run_id=run_id,
        user=scope.user,
    )
    assert {candidate.id for candidate in manager_visible} == {
        *(c.id for c in held_candidates),
        *(c.id for c in open_candidates),
    }
