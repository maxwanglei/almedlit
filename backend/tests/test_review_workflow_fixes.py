import pytest
from test_workflow import workflow_scope as workflow_scope

from al_medlit.annotation.models import Annotation, AnnotationCorrection
from al_medlit.co_learning.error_guideline_learning import service as error_service
from al_medlit.co_learning.error_guideline_learning.models import ErrorPattern
from al_medlit.core.exceptions import ValidationError
from al_medlit.corpus import service as corpus_service
from al_medlit.corpus.schemas import DocumentCreate
from al_medlit.iaa import service as iaa_service
from al_medlit.submission import service as submission_service
from al_medlit.submission.schemas import SubmissionCreate
from al_medlit.workflow import schemas, service


@pytest.mark.parametrize(
    ("metadata", "expected_status"),
    [
        ({}, "ok"),
        ({"annotation_types": ["entity"]}, "ok"),
        ({"annotation_types": ["doc_label"]}, "insufficient_annotators"),
        ({"annotation_types": []}, "insufficient_annotators"),
    ],
)
def test_empty_assignmentless_review_preserves_unknown_and_explicit_type_scope(
    db, object_storage, workflow_scope, metadata, expected_status
):
    scope = workflow_scope
    document = corpus_service.create_document(
        db,
        DocumentCreate(project_id=scope.project.id, text="Aspirin helps."),
    )
    db.add(
        Annotation(
            project_id=scope.project.id,
            document_id=document.id,
            annotation_type="entity",
            label="Drug",
            source="human",
            status="draft",
            start_offset=0,
            end_offset=7,
            text_span="Aspirin",
            annotator_user_id=scope.manager.id,
            annotator_id=scope.manager.username,
            structure_version_id=document.active_structure_version_id,
        )
    )
    db.commit()
    submission_service.create_submission(
        db,
        object_storage,
        project_id=scope.project.id,
        document_id=document.id,
        data=SubmissionCreate(annotator_user_id=scope.manager.id),
        actor=scope.manager,
    )
    submission_service.create_submission(
        db,
        object_storage,
        project_id=scope.project.id,
        document_id=document.id,
        data=SubmissionCreate(annotator_user_id=scope.annotator.id, metadata_=metadata),
        actor=scope.annotator,
    )

    report = iaa_service.compute_iaa(
        db,
        project_id=scope.project.id,
        annotation_type="entity",
        document_id=document.id,
    )

    assert report.status == expected_status
    if expected_status == "ok":
        assert set(report.annotator_ids) == {scope.manager.username, scope.annotator.username}
        assert report.percent_agreement == 0.0
        assert report.span_detection_f1 == 0.0
    else:
        assert report.annotator_ids == [scope.manager.username]


@pytest.mark.parametrize(
    ("document_identity", "item_identity"),
    [
        ({"metadata_": {"doi": "https://doi.org/10.1000/ABC"}}, {"doi": "10.1000/abc"}),
        (
            {"metadata_": {"doi": " DOI:10.1000/ABC "}},
            {"metadata": {"doi": "https://dx.doi.org/10.1000/abc"}},
        ),
        ({"source": "doi", "external_id": "10.1000/ABC"}, {"doi": "10.1000/abc"}),
    ],
)
def test_doi_holdout_cannot_update_co_learning_patterns(
    db, workflow_scope, document_identity, item_identity
):
    scope = workflow_scope
    document = corpus_service.create_document(
        db,
        DocumentCreate(
            project_id=scope.project.id,
            text="A protected DOI article.",
            **document_identity,
        ),
    )
    dataset = service.create_dataset(
        db,
        schemas.DatasetCreate(project_id=scope.project.id, name="DOI source", source_type="upload"),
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
                    stable_key="doi-paper",
                    payload={"text": document.text, **item_identity},
                )
            ],
        ),
        scope.manager,
    )
    service.create_split_map(
        db,
        schemas.SplitMapCreate(
            project_id=scope.project.id,
            dataset_version_id=version.id,
            name="Protected",
            strategy="manual",
            assignments={"doi-paper": "test"},
        ),
        scope.manager,
    )
    correction = AnnotationCorrection(
        project_id=scope.project.id,
        document_id=document.id,
        correction_source="human",
        error_type="missed",
        correction_note="A protected correction.",
    )
    db.add(correction)
    db.commit()

    with pytest.raises(ValidationError, match="protected holdout"):
        error_service.upsert_pattern_from_correction(db, correction)

    assert db.query(ErrorPattern).count() == 0


def test_unprotected_doi_document_can_update_co_learning_patterns(db, workflow_scope):
    scope = workflow_scope
    document = corpus_service.create_document(
        db,
        DocumentCreate(
            project_id=scope.project.id,
            text="A training article.",
            metadata_={"doi": "https://doi.org/10.1000/abc"},
        ),
    )
    correction = AnnotationCorrection(
        project_id=scope.project.id,
        document_id=document.id,
        correction_source="human",
        error_type="missed",
        correction_note="An ordinary correction.",
    )
    db.add(correction)
    db.commit()

    pattern = error_service.upsert_pattern_from_correction(db, correction)

    assert pattern.example_count == 1
    assert db.query(ErrorPattern).count() == 1


def _setup_evidence_api_context(client, name: str) -> dict:
    project_resp = client.post(
        "/api/projects",
        json={"name": name, "tasks": [{"annotation_type": "evidence_block"}], "settings": {}},
    )
    assert project_resp.status_code == 200, project_resp.text
    project = project_resp.json()
    task = project["tasks"][0]

    guideline_resp = client.post(
        "/api/guidelines",
        json={
            "project_id": project["id"],
            "version_label": "v1",
            "markdown": "Select sentence-aligned evidence.",
        },
    )
    assert guideline_resp.status_code == 200, guideline_resp.text
    guideline = guideline_resp.json()

    document_resp = client.post(
        "/api/documents",
        json={
            "project_id": project["id"],
            "title": "Two-paragraph document",
            "text": "Alpha improves outcomes.\n\nBeta is contextual. Gamma confirms benefit.",
            "source": "manual",
            "metadata_": {},
        },
    )
    assert document_resp.status_code == 200, document_resp.text
    document = document_resp.json()
    structure_resp = client.get(f"/api/documents/{document['id']}/structure")
    assert structure_resp.status_code == 200, structure_resp.text
    structure = structure_resp.json()
    assert len(structure["sentences"]) == 3

    target_resp = client.post(
        f"/api/projects/{project['id']}/evidence-targets",
        json={
            "task_id": task["id"],
            "key": "benefit",
            "name": "Treatment benefit",
            "description": "Evidence of benefit",
            "initial_version": {
                "text": "Does the treatment improve outcomes?",
                "guidance": "Select complete supporting sentences.",
            },
        },
    )
    assert target_resp.status_code == 200, target_resp.text
    target = target_resp.json()
    version = target["versions"][0]
    activate_resp = client.post(
        f"/api/projects/{project['id']}/evidence-targets/{target['id']}/activate",
        json={"version_id": version["id"]},
    )
    assert activate_resp.status_code == 200, activate_resp.text

    return {
        "project": project,
        "task": task,
        "guideline": guideline,
        "document": document,
        "structure": structure,
        "version": version,
    }


def _evidence_block_payload(ctx: dict, start_idx: int, end_idx: int) -> dict:
    sentences = ctx["structure"]["sentences"]
    return {
        "project_id": ctx["project"]["id"],
        "document_id": ctx["document"]["id"],
        "annotation_type": "evidence_block",
        "label": "supporting",
        "guideline_version_id": ctx["guideline"]["id"],
        "evidence_block": {
            "structure_version_id": ctx["structure"]["structure_version"]["id"],
            "target_version_id": ctx["version"]["id"],
            "start_sentence_id": sentences[start_idx]["id"],
            "end_sentence_id": sentences[end_idx]["id"],
            "labels": ["supporting"],
            "note": "note",
            "boundary_policy": "sentence",
        },
    }


def _update_task_settings(client, ctx: dict, **overrides) -> None:
    resp = client.patch(
        f"/api/projects/{ctx['project']['id']}/tasks/{ctx['task']['id']}",
        json={"settings": {**ctx["task"]["settings"], **overrides}},
    )
    assert resp.status_code == 200, resp.text
    ctx["task"] = resp.json()


def test_evidence_undo_validation_error_returns_422(client):
    ctx = _setup_evidence_api_context(client, "evidence-undo-422")
    created = client.post("/api/annotations", json=_evidence_block_payload(ctx, 0, 1))
    assert created.status_code == 200, created.text
    annotation_id = created.json()["id"]

    deleted = client.delete(
        f"/api/annotations/{annotation_id}",
        params={"expected_revision": 1},
    )
    assert deleted.status_code == 204, deleted.text
    commands = client.get(
        "/api/annotations/evidence-blocks/commands",
        params={"project_id": ctx["project"]["id"], "document_id": ctx["document"]["id"]},
    )
    assert commands.status_code == 200, commands.text
    delete_key = commands.json()[0]["command_group_key"]

    _update_task_settings(client, ctx, multi_paragraph_allowed=False)
    resp = client.post(f"/api/annotations/evidence-blocks/commands/{delete_key}/undo")
    assert resp.status_code == 422, resp.text
    assert "may not cross paragraphs" in resp.json()["detail"]


def test_evidence_redo_validation_error_returns_422(client):
    ctx = _setup_evidence_api_context(client, "evidence-redo-422")
    created = client.post("/api/annotations", json=_evidence_block_payload(ctx, 0, 1))
    assert created.status_code == 200, created.text
    cmd_key = created.json()["evidence_block"]["last_command_group_key"]

    undone = client.post(f"/api/annotations/evidence-blocks/commands/{cmd_key}/undo")
    assert undone.status_code == 200, undone.text

    _update_task_settings(client, ctx, multi_paragraph_allowed=False)
    resp = client.post(f"/api/annotations/evidence-blocks/commands/{cmd_key}/redo")
    assert resp.status_code == 422, resp.text
    assert "may not cross paragraphs" in resp.json()["detail"]


def test_evidence_merge_validation_error_returns_422(client):
    ctx = _setup_evidence_api_context(client, "evidence-merge-422")
    _update_task_settings(client, ctx, multi_paragraph_allowed=False)
    first = client.post("/api/annotations", json=_evidence_block_payload(ctx, 0, 0))
    second = client.post("/api/annotations", json=_evidence_block_payload(ctx, 1, 1))
    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    first_id = first.json()["id"]
    second_id = second.json()["id"]

    resp = client.post(
        "/api/annotations/evidence-blocks/merge",
        json={
            "annotation_ids": [first_id, second_id],
            "expected_revisions": {str(first_id): 1, str(second_id): 1},
        },
    )
    assert resp.status_code == 422, resp.text
    assert "may not cross paragraphs" in resp.json()["detail"]


def test_evidence_split_validation_error_returns_422(client):
    ctx = _setup_evidence_api_context(client, "evidence-split-422")
    created = client.post("/api/annotations", json=_evidence_block_payload(ctx, 1, 2))
    assert created.status_code == 200, created.text
    annotation_id = created.json()["id"]

    _update_task_settings(client, ctx, adjacency_allowed=False)
    resp = client.post(
        f"/api/annotations/{annotation_id}/split",
        json={
            "expected_revision": 1,
            "split_before_sentence_id": ctx["structure"]["sentences"][2]["id"],
        },
    )
    assert resp.status_code == 422, resp.text
    assert "Adjacent evidence blocks are disabled" in resp.json()["detail"]


def test_evidence_mark_reviewed_validation_error_returns_422(client):
    ctx = _setup_evidence_api_context(client, "evidence-mark-reviewed-422")
    sentences = ctx["structure"]["sentences"]
    resp = client.post(
        f"/api/projects/{ctx['project']['id']}/documents/{ctx['document']['id']}/evidence-review-coverage/mark-reviewed",
        json={
            "target_version_id": ctx["version"]["id"],
            "structure_version_id": ctx["structure"]["structure_version"]["id"],
            "guideline_version_id": ctx["guideline"]["id"],
            "start_sentence_id": sentences[1]["id"],
            "end_sentence_id": sentences[0]["id"],
        },
    )
    assert resp.status_code == 422, resp.text
    assert "must not follow" in resp.json()["detail"]


def test_evidence_reopen_validation_error_returns_422(client):
    ctx = _setup_evidence_api_context(client, "evidence-reopen-422")
    sentences = ctx["structure"]["sentences"]
    resp = client.post(
        f"/api/projects/{ctx['project']['id']}/documents/{ctx['document']['id']}/evidence-review-coverage/reopen",
        json={
            "target_version_id": ctx["version"]["id"],
            "structure_version_id": ctx["structure"]["structure_version"]["id"],
            "guideline_version_id": ctx["guideline"]["id"],
            "start_sentence_id": sentences[1]["id"],
            "end_sentence_id": sentences[0]["id"],
        },
    )
    assert resp.status_code == 422, resp.text
    assert "must not follow" in resp.json()["detail"]


def test_evidence_adjudicate_validation_error_returns_422(client):
    ctx = _setup_evidence_api_context(client, "evidence-adjudicate-422")
    sentences = ctx["structure"]["sentences"]
    resp = client.post(
        f"/api/projects/{ctx['project']['id']}/documents/{ctx['document']['id']}/evidence-adjudication",
        json={
            "target_version_id": ctx["version"]["id"],
            "structure_version_id": ctx["structure"]["structure_version"]["id"],
            "guideline_version_id": ctx["guideline"]["id"],
            "strategy": "custom",
            "start_sentence_id": sentences[1]["id"],
            "end_sentence_id": sentences[0]["id"],
            "labels": ["supporting"],
        },
    )
    assert resp.status_code == 422, resp.text
    assert "must not follow" in resp.json()["detail"]
