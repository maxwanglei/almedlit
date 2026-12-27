"""Regression tests for Phase 4 annotation, evidence, and inference fixes."""

from __future__ import annotations

from test_assignment_enforcement import _create_assignment_fixture
from test_evidence_blocks import _block_payload, _setup_evidence_project
from test_inference_candidate_queries import _decoder_result, _inference_scope

from al_medlit.annotation.models import Annotation
from al_medlit.auth.models import User
from al_medlit.auth.security import create_access_token
from al_medlit.guideline.models import GuidelineVersion
from al_medlit.inference import service as inference_service
from al_medlit.project import service as project_service
from al_medlit.project.models import Project, ProjectTask
from al_medlit.project.schemas import TaskAssignmentCreate
from al_medlit.workspace.models import Workspace, WorkspaceMember


def test_submitted_relation_endpoint_patch_and_delete_return_409(client, db):
    """Editing or deleting an endpoint of a submitted relation must be refused with 409."""
    fixture = _create_assignment_fixture(db)
    relation_assignment = project_service.create_task_assignment(
        db,
        fixture.project_id,
        TaskAssignmentCreate(
            task_id=fixture.relation_task_id,
            document_id=fixture.shared_document_id,
            assignee_user_id=fixture.alice_user_id,
        ),
        assigned_by_user=db.get(User, fixture.owner_user_id),
    )

    headers = fixture.alice_headers
    base = {
        "project_id": fixture.project_id,
        "document_id": fixture.shared_document_id,
    }

    head_resp = client.post(
        "/api/annotations",
        json={
            **base,
            "annotation_type": "entity",
            "label": "Drug",
            "start_offset": 0,
            "end_offset": 5,
        },
        headers=headers,
    )
    assert head_resp.status_code == 200, head_resp.text
    head_id = head_resp.json()["id"]
    orig_head_span = head_resp.json()["text_span"]

    tail_resp = client.post(
        "/api/annotations",
        json={
            **base,
            "annotation_type": "entity",
            "label": "Dose",
            "start_offset": 6,
            "end_offset": 10,
        },
        headers=headers,
    )
    assert tail_resp.status_code == 200, tail_resp.text
    tail_id = tail_resp.json()["id"]

    rel_resp = client.post(
        "/api/annotations",
        json={
            **base,
            "annotation_type": "relation",
            "label": "treats",
            "head_annotation_id": head_id,
            "tail_annotation_id": tail_id,
        },
        headers=headers,
    )
    assert rel_resp.status_code == 200, rel_resp.text

    submit_resp = client.post(
        f"/api/projects/{fixture.project_id}/documents/{fixture.shared_document_id}/submissions",
        json={"assignment_id": relation_assignment.id},
        headers=headers,
    )
    assert submit_resp.status_code == 200, submit_resp.text

    patch_head = client.patch(
        f"/api/annotations/{head_id}",
        json={"start_offset": 11, "end_offset": 16, "label": "Placebo"},
        headers=headers,
    )
    assert patch_head.status_code == 409, patch_head.text

    patch_tail = client.patch(
        f"/api/annotations/{tail_id}",
        json={"label": "ChangedDose"},
        headers=headers,
    )
    assert patch_tail.status_code == 409, patch_tail.text

    delete_head = client.delete(f"/api/annotations/{head_id}", headers=headers)
    assert delete_head.status_code == 409, delete_head.text

    delete_tail = client.delete(f"/api/annotations/{tail_id}", headers=headers)
    assert delete_tail.status_code == 409, delete_tail.text

    db.expire_all()
    persisted_head = db.get(Annotation, head_id)
    assert persisted_head is not None
    assert persisted_head.label == "Drug"
    assert persisted_head.start_offset == 0
    assert persisted_head.end_offset == 5
    assert persisted_head.text_span == orig_head_span


def test_open_project_submitted_relation_endpoint_and_annotation_mutation_return_409(
    client, db
):
    """In an open project without assignments, a submitted annotation scope is locked (409)."""
    project_resp = client.post(
        "/api/projects",
        json={
            "name": "open-submitted-relation-lock",
            "tasks": [
                {"annotation_type": "entity", "labels": [{"name": "Drug"}, {"name": "Dose"}]},
                {"annotation_type": "relation", "labels": [{"name": "treats"}]},
            ],
            "settings": {},
        },
    )
    assert project_resp.status_code == 200, project_resp.text
    project_id = project_resp.json()["id"]

    doc_resp = client.post(
        "/api/documents",
        json={
            "project_id": project_id,
            "title": "Open relation doc",
            "text": "Aspirin 500mg reduces fever in adults.",
            "source": "manual",
            "metadata_": {},
        },
    )
    assert doc_resp.status_code == 200, doc_resp.text
    document_id = doc_resp.json()["id"]

    base = {"project_id": project_id, "document_id": document_id}
    head = client.post(
        "/api/annotations",
        json={
            **base,
            "annotation_type": "entity",
            "label": "Drug",
            "start_offset": 0,
            "end_offset": 7,
        },
    ).json()
    tail = client.post(
        "/api/annotations",
        json={
            **base,
            "annotation_type": "entity",
            "label": "Dose",
            "start_offset": 8,
            "end_offset": 13,
        },
    ).json()
    rel = client.post(
        "/api/annotations",
        json={
            **base,
            "annotation_type": "relation",
            "label": "treats",
            "head_annotation_id": head["id"],
            "tail_annotation_id": tail["id"],
        },
    ).json()

    submit_resp = client.post(
        f"/api/projects/{project_id}/documents/{document_id}/submissions",
        json={"kind": "submission"},
    )
    assert submit_resp.status_code == 200, submit_resp.text

    patch_head = client.patch(
        f"/api/annotations/{head['id']}",
        json={"label": "Mutated"},
    )
    assert patch_head.status_code == 409, patch_head.text

    patch_rel = client.patch(
        f"/api/annotations/{rel['id']}",
        json={"label": "mutated_rel"},
    )
    assert patch_rel.status_code == 409, patch_rel.text

    delete_rel = client.delete(f"/api/annotations/{rel['id']}")
    assert delete_rel.status_code == 409, delete_rel.text

    delete_head = client.delete(f"/api/annotations/{head['id']}")
    assert delete_head.status_code == 409, delete_head.text


def test_strict_mode_rejects_unknown_evidence_block_labels_on_create_update_merge(
    client, db
):
    """Strict validation mode must reject unknown evidence_block.labels on create, update, merge."""
    ctx = _setup_evidence_project(client, "strict-ev-crud")
    project = db.get(Project, ctx["project"]["id"])
    project.annotation_validation_mode = "strict"
    task = db.get(ProjectTask, ctx["task"]["id"])
    task.labels = [{"name": "supporting"}, {"name": "refuting"}]
    db.commit()

    bad_create_payload = _block_payload(ctx, 0, 0)
    bad_create_payload["evidence_block"]["labels"] = ["totally-made-up"]
    bad_create = client.post("/api/annotations", json=bad_create_payload)
    assert bad_create.status_code == 422, bad_create.text
    assert "totally-made-up" in bad_create.json()["detail"]

    ok_create_0_payload = _block_payload(ctx, 0, 0)
    ok_create_0_payload["evidence_block"]["labels"] = ["supporting"]
    ok_create_0 = client.post("/api/annotations", json=ok_create_0_payload)
    assert ok_create_0.status_code == 200, ok_create_0.text
    block_0 = ok_create_0.json()

    ok_create_1_payload = _block_payload(ctx, 1, 1)
    ok_create_1_payload["evidence_block"]["labels"] = ["supporting"]
    ok_create_1 = client.post("/api/annotations", json=ok_create_1_payload)
    assert ok_create_1.status_code == 200, ok_create_1.text
    block_1 = ok_create_1.json()

    empty_labels_payload = _block_payload(ctx, 2, 2)
    empty_labels_payload["evidence_block"]["labels"] = []
    empty_labels_create = client.post("/api/annotations", json=empty_labels_payload)
    assert empty_labels_create.status_code == 200, empty_labels_create.text

    bad_update_eb = {**ok_create_0_payload["evidence_block"], "labels": ["unknown-update"]}
    bad_update = client.patch(
        f"/api/annotations/{block_0['id']}",
        json={"expected_revision": 1, "evidence_block": bad_update_eb},
    )
    assert bad_update.status_code == 422, bad_update.text
    assert "unknown-update" in bad_update.json()["detail"]

    good_update_eb = {**ok_create_0_payload["evidence_block"], "labels": ["refuting"]}
    good_update = client.patch(
        f"/api/annotations/{block_0['id']}",
        json={"expected_revision": 1, "evidence_block": good_update_eb},
    )
    assert good_update.status_code == 200, good_update.text
    block_0 = good_update.json()
    assert block_0["evidence_block"]["labels"] == ["refuting"]

    bad_merge = client.post(
        "/api/annotations/evidence-blocks/merge",
        json={
            "annotation_ids": [block_0["id"], block_1["id"]],
            "expected_revisions": {
                str(block_0["id"]): block_0["evidence_block"]["revision"],
                str(block_1["id"]): block_1["evidence_block"]["revision"],
            },
            "labels": ["unknown-merged"],
        },
    )
    assert bad_merge.status_code == 422, bad_merge.text
    assert "unknown-merged" in bad_merge.json()["detail"]

    good_merge = client.post(
        "/api/annotations/evidence-blocks/merge",
        json={
            "annotation_ids": [block_0["id"], block_1["id"]],
            "expected_revisions": {
                str(block_0["id"]): block_0["evidence_block"]["revision"],
                str(block_1["id"]): block_1["evidence_block"]["revision"],
            },
            "labels": ["supporting"],
        },
    )
    assert good_merge.status_code == 200, good_merge.text
    assert good_merge.json()["evidence_block"]["labels"] == ["supporting"]


def test_strict_mode_rejects_unknown_evidence_block_labels_on_prediction_accept_and_modify(
    client, db
):
    """Strict validation mode must reject unknown labels on prediction accept and modify."""
    scope = _inference_scope(db, run_status="succeeded")
    workspace = db.get(Workspace, scope.project.workspace_id)
    workspace.capability_preset = "annotate_train"
    scope.project.settings = {"modules": ["annotate", "models"]}
    scope.project.annotation_validation_mode = "strict"
    task = db.query(ProjectTask).filter(ProjectTask.project_id == scope.project.id).one()
    task.labels = [{"name": "supporting"}]
    db.commit()

    structure = scope.sentences[0].structure_version
    candidates = inference_service.persist_decoder_result(
        db,
        run_id=scope.run.id,
        document_id=structure.document_id,
        structure_version_id=structure.id,
        target_version_id=scope.target_version.id,
        result=_decoder_result([scope.sentences[0], scope.sentences[2]]),
        source_window_ids=[scope.window.id],
    )
    db.commit()

    headers = {"Authorization": f"Bearer {create_access_token(str(scope.user.id))}"}

    bad_accept = client.post(
        f"/api/inference/predictions/{candidates[0].id}/review",
        headers=headers,
        json={"action": "accept", "labels": ["bogus-accept"]},
    )
    assert bad_accept.status_code == 422, bad_accept.text
    assert "bogus-accept" in bad_accept.json()["detail"]

    good_accept = client.post(
        f"/api/inference/predictions/{candidates[0].id}/review",
        headers=headers,
        json={"action": "accept", "labels": ["supporting"]},
    )
    assert good_accept.status_code == 200, good_accept.text

    bad_modify = client.post(
        f"/api/inference/predictions/{candidates[1].id}/review",
        headers=headers,
        json={
            "action": "modify",
            "start_sentence_id": scope.sentences[2].id,
            "end_sentence_id": scope.sentences[3].id,
            "labels": ["bogus-modify"],
        },
    )
    assert bad_modify.status_code == 422, bad_modify.text
    assert "bogus-modify" in bad_modify.json()["detail"]

    good_modify = client.post(
        f"/api/inference/predictions/{candidates[1].id}/review",
        headers=headers,
        json={
            "action": "modify",
            "start_sentence_id": scope.sentences[2].id,
            "end_sentence_id": scope.sentences[3].id,
            "labels": ["supporting"],
        },
    )
    assert good_modify.status_code == 200, good_modify.text


def _setup_unassigned_prediction_scope(db, *, role: str):
    scope = _inference_scope(db, run_status="succeeded")
    workspace = db.get(Workspace, scope.project.workspace_id)
    workspace.capability_preset = "annotate_train"
    scope.project.settings = {"modules": ["annotate", "models"]}
    db.query(WorkspaceMember).filter_by(
        workspace_id=workspace.id,
        user_id=scope.user.id,
    ).update({"role": role})
    guideline = GuidelineVersion(
        project_id=scope.project.id,
        version_label="v1",
        status="active",
    )
    db.add(guideline)
    db.commit()

    structure = scope.sentences[0].structure_version
    candidates = inference_service.persist_decoder_result(
        db,
        run_id=scope.run.id,
        document_id=structure.document_id,
        structure_version_id=structure.id,
        target_version_id=scope.target_version.id,
        result=_decoder_result([scope.sentences[0], scope.sentences[2]]),
        source_window_ids=[scope.window.id],
    )
    db.commit()
    return scope, guideline, structure, candidates


def test_unassigned_manager_with_active_guideline_review_prediction_unblocks_mark_reviewed(
    client, db
):
    """Unassigned manager reviewing predictions resolves active guideline and unblocks review."""
    scope, guideline, structure, candidates = _setup_unassigned_prediction_scope(
        db, role="manager"
    )
    headers = {"Authorization": f"Bearer {create_access_token(str(scope.user.id))}"}

    reject_resp = client.post(
        f"/api/inference/predictions/{candidates[0].id}/review",
        headers=headers,
        json={"action": "reject"},
    )
    assert reject_resp.status_code == 200, reject_resp.text
    assert reject_resp.json()["guideline_version_id"] == guideline.id

    accept_resp = client.post(
        f"/api/inference/predictions/{candidates[1].id}/review",
        headers=headers,
        json={"action": "accept", "labels": []},
    )
    assert accept_resp.status_code == 200, accept_resp.text
    accept_body = accept_resp.json()
    assert accept_body["guideline_version_id"] == guideline.id
    resulting = db.get(Annotation, accept_body["resulting_annotation_id"])
    assert resulting is not None
    assert resulting.guideline_version_id == guideline.id

    mark_resp = client.post(
        f"/api/projects/{scope.project.id}/documents/{structure.document_id}"
        "/evidence-review-coverage/mark-reviewed",
        headers=headers,
        json={
            "structure_version_id": structure.id,
            "target_version_id": scope.target_version.id,
            "start_sentence_id": scope.sentences[0].id,
            "end_sentence_id": scope.sentences[-1].id,
        },
    )
    assert mark_resp.status_code == 200, mark_resp.text
    assert mark_resp.json()["fully_reviewed"] is True


def test_open_project_annotator_with_active_guideline_review_prediction_unblocks_mark_reviewed(
    client, db
):
    """Open-project annotator reviewing predictions resolves active guideline and unblocks."""
    scope, guideline, structure, candidates = _setup_unassigned_prediction_scope(
        db, role="annotator"
    )
    headers = {"Authorization": f"Bearer {create_access_token(str(scope.user.id))}"}

    reject_resp = client.post(
        f"/api/inference/predictions/{candidates[0].id}/review",
        headers=headers,
        json={"action": "reject"},
    )
    assert reject_resp.status_code == 200, reject_resp.text
    assert reject_resp.json()["guideline_version_id"] == guideline.id

    modify_resp = client.post(
        f"/api/inference/predictions/{candidates[1].id}/review",
        headers=headers,
        json={
            "action": "modify",
            "start_sentence_id": scope.sentences[2].id,
            "end_sentence_id": scope.sentences[3].id,
            "labels": [],
        },
    )
    assert modify_resp.status_code == 200, modify_resp.text
    modify_body = modify_resp.json()
    assert modify_body["guideline_version_id"] == guideline.id
    resulting = db.get(Annotation, modify_body["resulting_annotation_id"])
    assert resulting is not None
    assert resulting.guideline_version_id == guideline.id

    mark_resp = client.post(
        f"/api/projects/{scope.project.id}/documents/{structure.document_id}"
        "/evidence-review-coverage/mark-reviewed",
        headers=headers,
        json={
            "structure_version_id": structure.id,
            "target_version_id": scope.target_version.id,
            "start_sentence_id": scope.sentences[0].id,
            "end_sentence_id": scope.sentences[-1].id,
        },
    )
    assert mark_resp.status_code == 200, mark_resp.text
    assert mark_resp.json()["fully_reviewed"] is True
