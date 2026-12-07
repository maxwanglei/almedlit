"""Submission lifecycle: snapshot file creation, assignment finalization, re-export."""

import hashlib
import json

import pytest


def _setup_project_with_annotation(client) -> dict:
    """Create project + entity task + document + assignment + one annotation."""
    project = client.post(
        "/api/projects",
        json={
            "name": "submission-flow",
            "description": "submission tests",
            "tasks": [
                {
                    "annotation_type": "entity",
                    "labels": [{"name": "Drug", "color": "#3366ff"}],
                }
            ],
            "settings": {},
        },
    ).json()
    document = client.post(
        "/api/documents",
        json={
            "project_id": project["id"],
            "external_id": "PMID:sub-1",
            "title": "Submission test document",
            "text": "Aspirin reduces fever.",
            "source": "manual",
            "metadata_": {},
        },
    ).json()
    task_id = project["tasks"][0]["id"]
    assignment = client.post(
        f"/api/projects/{project['id']}/assignments",
        json={
            "task_id": task_id,
            "document_id": document["id"],
            "annotator_id": "alice",
            "status": "in_progress",
        },
    ).json()
    annotation = client.post(
        "/api/annotations",
        json={
            "project_id": project["id"],
            "document_id": document["id"],
            "annotation_type": "entity",
            "label": "Drug",
            "start_offset": 0,
            "end_offset": 7,
            "text_span": "Aspirin",
            "annotator_id": "alice",
        },
    ).json()
    return {
        "project": project,
        "document": document,
        "assignment": assignment,
        "annotation": annotation,
    }


def test_submit_creates_file_record_and_finalizes_assignments(client, object_storage):
    ctx = _setup_project_with_annotation(client)
    project_id = ctx["project"]["id"]
    document_id = ctx["document"]["id"]

    response = client.post(
        f"/api/projects/{project_id}/documents/{document_id}/submissions",
        json={"annotator_id": "alice"},
    )
    assert response.status_code == 200
    submission = response.json()
    assert submission["project_id"] == project_id
    assert submission["document_id"] == document_id
    assert submission["annotator_id"] == "alice"
    assert submission["kind"] == "submission"
    assert submission["annotation_count"] == 1
    assert submission["content_type"] == "application/json"

    payload = object_storage.get_bytes(submission["storage_key"])
    assert len(payload) == submission["size_bytes"]
    assert hashlib.sha256(payload).hexdigest() == submission["checksum_sha256"]

    snapshot = json.loads(payload)
    assert snapshot["format_version"] == 1
    assert snapshot["document"]["id"] == document_id
    assert snapshot["document"]["text"] == "Aspirin reduces fever."
    assert snapshot["annotator_id"] == "alice"
    assert len(snapshot["annotations"]) == 1
    assert snapshot["annotations"][0]["label"] == "Drug"

    assignments = client.get(
        f"/api/projects/{project_id}/assignments",
        params={"document_id": document_id},
    ).json()
    assert [assignment["status"] for assignment in assignments] == ["submitted"]


def test_submitted_ordinary_assignment_is_immutable_and_not_resubmittable(client):
    ctx = _setup_project_with_annotation(client)
    project_id = ctx["project"]["id"]
    document_id = ctx["document"]["id"]
    assignment_id = ctx["assignment"]["id"]
    alice_headers = {"Authorization": f"Bearer {client._token_for('alice')}"}
    submission_url = f"/api/projects/{project_id}/documents/{document_id}/submissions"

    submitted = client.post(
        submission_url,
        json={"assignment_id": assignment_id},
        headers=alice_headers,
    )
    assert submitted.status_code == 200, submitted.text

    create_after_submit = client.post(
        "/api/annotations",
        json={
            "project_id": project_id,
            "document_id": document_id,
            "annotation_type": "entity",
            "label": "Drug",
            "start_offset": 8,
            "end_offset": 15,
            "text_span": "reduces",
        },
        headers=alice_headers,
    )
    update_after_submit = client.patch(
        f"/api/annotations/{ctx['annotation']['id']}",
        json={"label": "Changed"},
        headers=alice_headers,
    )
    delete_after_submit = client.delete(
        f"/api/annotations/{ctx['annotation']['id']}",
        headers=alice_headers,
    )
    assert {
        create_after_submit.status_code,
        update_after_submit.status_code,
        delete_after_submit.status_code,
    } == {403}

    repeated = client.post(
        submission_url,
        json={"assignment_id": assignment_id},
        headers=alice_headers,
    )
    assert repeated.status_code == 409
    assert "final status" in repeated.json()["detail"]


def test_new_versions_allow_a_fresh_assignment_round_and_scoped_snapshot(
    client,
    object_storage,
):
    project = client.post(
        "/api/projects",
        json={
            "name": "versioned-assignment-rounds",
            "tasks": [{"annotation_type": "entity", "labels": []}],
        },
    ).json()
    document = client.post(
        "/api/documents",
        json={
            "project_id": project["id"],
            "title": "Versioned rounds",
            "text": "Aspirin improves outcomes.",
        },
    ).json()
    first_guideline = client.post(
        "/api/guidelines",
        json={
            "project_id": project["id"],
            "version_label": "v1",
            "markdown": "First-round policy.",
        },
    ).json()
    assignment_url = f"/api/projects/{project['id']}/assignments"
    first_assignment = client.post(
        assignment_url,
        json={
            "task_id": project["tasks"][0]["id"],
            "document_id": document["id"],
            "annotator_id": "alice",
        },
    ).json()
    alice_headers = {"Authorization": f"Bearer {client._token_for('alice')}"}
    first_annotation = client.post(
        "/api/annotations",
        json={
            "project_id": project["id"],
            "document_id": document["id"],
            "annotation_type": "entity",
            "label": "Drug-v1",
            "start_offset": 0,
            "end_offset": 7,
            "text_span": "Aspirin",
        },
        headers=alice_headers,
    ).json()
    assert first_annotation["guideline_version_id"] == first_guideline["id"]
    finalized = client.post(
        f"/api/projects/{project['id']}/documents/{document['id']}/submissions",
        json={"assignment_id": first_assignment["id"], "annotator_id": "alice"},
        headers=alice_headers,
    )
    assert finalized.status_code == 200, finalized.text

    second_guideline = client.post(
        "/api/guidelines",
        json={
            "project_id": project["id"],
            "version_label": "v2",
            "markdown": "Second-round policy.",
        },
    ).json()
    rebuilt = client.post(
        f"/api/documents/{document['id']}/structure/rebuild",
        json={"activate": True},
    )
    assert rebuilt.status_code == 200, rebuilt.text
    second_assignment_response = client.post(
        assignment_url,
        json={
            "task_id": project["tasks"][0]["id"],
            "document_id": document["id"],
            "annotator_id": "alice",
        },
    )
    assert second_assignment_response.status_code == 200, second_assignment_response.text
    second_assignment = second_assignment_response.json()
    assert second_assignment["assignment_scope_key"] != first_assignment["assignment_scope_key"]
    assert second_assignment["guideline_version_id"] == second_guideline["id"]
    assert second_assignment["structure_version_id"] == rebuilt.json()["structure_version"]["id"]

    second_annotation = client.post(
        "/api/annotations",
        json={
            "project_id": project["id"],
            "document_id": document["id"],
            "annotation_type": "entity",
            "label": "Drug-v2",
            "start_offset": 0,
            "end_offset": 7,
            "text_span": "Aspirin",
        },
        headers=alice_headers,
    )
    assert second_annotation.status_code == 200, second_annotation.text
    assert second_annotation.json()["guideline_version_id"] == second_guideline["id"]

    submitted = client.post(
        f"/api/projects/{project['id']}/documents/{document['id']}/submissions",
        json={"assignment_id": second_assignment["id"]},
        headers=alice_headers,
    )
    assert submitted.status_code == 200, submitted.text
    snapshot = json.loads(object_storage.get_bytes(submitted.json()["storage_key"]))
    assert [item["id"] for item in snapshot["annotations"]] == [second_annotation.json()["id"]]


def test_open_assignment_keeps_its_version_pin_until_the_round_is_finalized(
    client,
    object_storage,
):
    ctx = _setup_project_with_annotation(client)
    alice_headers = {"Authorization": f"Bearer {client._token_for('alice')}"}
    old_structure_id = ctx["assignment"]["structure_version_id"]
    rebuilt = client.post(
        f"/api/documents/{ctx['document']['id']}/structure/rebuild",
        json={"activate": True},
    )
    assert rebuilt.status_code == 200, rebuilt.text
    assert rebuilt.json()["structure_version"]["id"] != old_structure_id

    continued = client.post(
        "/api/annotations",
        json={
            "project_id": ctx["project"]["id"],
            "document_id": ctx["document"]["id"],
            "annotation_type": "entity",
            "label": "Finding",
            "start_offset": 8,
            "end_offset": 15,
            "text_span": "reduces",
            "structure_version_id": rebuilt.json()["structure_version"]["id"],
        },
        headers=alice_headers,
    )
    assert continued.status_code == 200, continued.text
    assert continued.json()["structure_version_id"] == old_structure_id

    assignment_url = f"/api/projects/{ctx['project']['id']}/assignments"
    premature_round = client.post(
        assignment_url,
        json={
            "task_id": ctx["project"]["tasks"][0]["id"],
            "document_id": ctx["document"]["id"],
            "annotator_id": "alice",
        },
    )
    assert premature_round.status_code == 409
    assert "current assignment round" in premature_round.json()["detail"]

    finalized = client.post(
        f"/api/projects/{ctx['project']['id']}/documents/{ctx['document']['id']}/submissions",
        json={"assignment_id": ctx["assignment"]["id"], "annotator_id": "alice"},
        headers=alice_headers,
    )
    assert finalized.status_code == 200, finalized.text
    next_round = client.post(
        assignment_url,
        json={
            "task_id": ctx["project"]["tasks"][0]["id"],
            "document_id": ctx["document"]["id"],
            "annotator_id": "alice",
        },
    )
    assert next_round.status_code == 200, next_round.text
    assert next_round.json()["structure_version_id"] == rebuilt.json()["structure_version"]["id"]
    next_annotation = client.post(
        "/api/annotations",
        json={
            "project_id": ctx["project"]["id"],
            "document_id": ctx["document"]["id"],
            "annotation_type": "entity",
            "label": "Finding-v2",
            "start_offset": 0,
            "end_offset": 7,
            "text_span": "Aspirin",
        },
        headers=alice_headers,
    )
    assert next_annotation.status_code == 200, next_annotation.text
    submitted = client.post(
        (f"/api/projects/{ctx['project']['id']}/documents/{ctx['document']['id']}/submissions"),
        json={"assignment_id": next_round.json()["id"]},
        headers=alice_headers,
    )
    assert submitted.status_code == 200, submitted.text
    snapshot = json.loads(object_storage.get_bytes(submitted.json()["storage_key"]))
    assert [item["id"] for item in snapshot["annotations"]] == [next_annotation.json()["id"]]


def test_submit_uses_token_identity_and_leaves_other_assignments_open(client):
    ctx = _setup_project_with_annotation(client)
    project_id = ctx["project"]["id"]
    document_id = ctx["document"]["id"]
    task_id = ctx["project"]["tasks"][0]["id"]
    client.post(
        f"/api/projects/{project_id}/assignments",
        json={
            "task_id": task_id,
            "document_id": document_id,
            "annotator_id": "bob",
            "status": "in_progress",
        },
    )
    client.post(
        f"/api/projects/{project_id}/assignments",
        json={
            "task_id": task_id,
            "document_id": document_id,
            "annotator_id": "tester",
            "status": "in_progress",
        },
    )

    response = client.post(
        f"/api/projects/{project_id}/documents/{document_id}/submissions",
        json={},
    )
    assert response.status_code == 200
    assert response.json()["annotator_id"] == "tester"

    assignments = client.get(
        f"/api/projects/{project_id}/assignments",
        params={"document_id": document_id},
    ).json()
    statuses = {assignment["annotator_id"]: assignment["status"] for assignment in assignments}
    assert statuses == {
        "alice": "in_progress",
        "bob": "in_progress",
        "tester": "submitted",
    }
    assert len(client.get(f"/api/projects/{project_id}/submissions").json()) == 1


def test_assignment_managed_team_rejects_assignmentless_manager_submission(client):
    ctx = _setup_project_with_annotation(client)
    response = client.post(
        (f"/api/projects/{ctx['project']['id']}/documents/{ctx['document']['id']}/submissions"),
        json={},
    )
    assert response.status_code == 422
    assert "assignment_id is required" in response.json()["detail"]


def test_submit_only_finalizes_matching_annotator(client, object_storage):
    ctx = _setup_project_with_annotation(client)
    project_id = ctx["project"]["id"]
    document_id = ctx["document"]["id"]
    task_id = ctx["project"]["tasks"][0]["id"]
    client.post(
        f"/api/projects/{project_id}/assignments",
        json={
            "task_id": task_id,
            "document_id": document_id,
            "annotator_id": "bob",
            "status": "in_progress",
        },
    )
    client.post(
        "/api/annotations",
        json={
            "project_id": project_id,
            "document_id": document_id,
            "annotation_type": "entity",
            "label": "Drug",
            "start_offset": 8,
            "end_offset": 15,
            "text_span": "reduces",
            "annotator_id": "bob",
        },
    )

    response = client.post(
        f"/api/projects/{project_id}/documents/{document_id}/submissions",
        json={"annotator_id": "alice"},
    )
    assert response.status_code == 200
    snapshot = json.loads(object_storage.get_bytes(response.json()["storage_key"]))
    assert [annotation["annotator_id"] for annotation in snapshot["annotations"]] == ["alice"]

    assignments = client.get(
        f"/api/projects/{project_id}/assignments",
        params={"document_id": document_id},
    ).json()
    statuses = {assignment["annotator_id"]: assignment["status"] for assignment in assignments}
    assert statuses == {"alice": "submitted", "bob": "in_progress"}


def test_reexport_leaves_assignments_untouched(client):
    ctx = _setup_project_with_annotation(client)
    project_id = ctx["project"]["id"]
    document_id = ctx["document"]["id"]

    response = client.post(
        f"/api/projects/{project_id}/documents/{document_id}/submissions",
        json={"kind": "re_export"},
    )
    assert response.status_code == 200
    assert response.json()["kind"] == "re_export"

    assignments = client.get(
        f"/api/projects/{project_id}/assignments",
        params={"document_id": document_id},
    ).json()
    assert [assignment["status"] for assignment in assignments] == ["in_progress"]


def test_submit_unknown_document_returns_404(client):
    ctx = _setup_project_with_annotation(client)
    project_id = ctx["project"]["id"]
    response = client.post(
        f"/api/projects/{project_id}/documents/999999/submissions",
        json={},
    )
    assert response.status_code == 404


def test_submission_commit_failure_defers_object_cleanup_and_rolls_back(
    client,
    db,
    object_storage,
    monkeypatch,
):
    from sqlalchemy.orm import Session

    from al_medlit.project.models import TaskAssignment
    from al_medlit.storage_reclaim.models import OrphanedStorageObject
    from al_medlit.submission.models import AnnotationSubmission

    ctx = _setup_project_with_annotation(client)
    original_commit = Session.commit

    failed = False

    def fail_commit(_session):
        nonlocal failed
        if not failed:
            failed = True
            raise RuntimeError("forced submission commit failure")
        return original_commit(_session)

    monkeypatch.setattr(Session, "commit", fail_commit)
    with pytest.raises(RuntimeError, match="forced submission commit failure"):
        client.post(
            (f"/api/projects/{ctx['project']['id']}/documents/{ctx['document']['id']}/submissions"),
            json={"annotator_id": "alice"},
        )
    monkeypatch.setattr(Session, "commit", original_commit)

    queued = db.query(OrphanedStorageObject).one()
    assert object_storage.get_bytes(queued.storage_key)
    assert db.query(AnnotationSubmission).count() == 0
    assignment = db.get(TaskAssignment, ctx["assignment"]["id"])
    db.refresh(assignment)
    assert assignment.status == "in_progress"


def test_submission_storage_failure_after_publish_cleans_object_and_rolls_back(
    client,
    db,
    object_storage,
    monkeypatch,
):
    from al_medlit.project.models import TaskAssignment
    from al_medlit.submission.models import AnnotationSubmission

    ctx = _setup_project_with_annotation(client)
    original_put = object_storage.put_bytes

    def store_then_fail(key, data, *, content_type=None):
        original_put(key, data, content_type=content_type)
        raise RuntimeError("forced post-publish storage failure")

    monkeypatch.setattr(object_storage, "put_bytes", store_then_fail)
    with pytest.raises(RuntimeError, match="post-publish storage failure"):
        client.post(
            (f"/api/projects/{ctx['project']['id']}/documents/{ctx['document']['id']}/submissions"),
            json={"annotator_id": "alice"},
        )

    assert not [path for path in object_storage.root.rglob("*") if path.is_file()]
    assert db.query(AnnotationSubmission).count() == 0
    assignment = db.get(TaskAssignment, ctx["assignment"]["id"])
    db.refresh(assignment)
    assert assignment.status == "in_progress"


def test_submission_create_queues_object_when_rollback_cleanup_fails(
    client,
    db,
    object_storage,
    monkeypatch,
):
    from al_medlit.storage_reclaim.models import OrphanedStorageObject
    from al_medlit.submission.models import AnnotationSubmission

    ctx = _setup_project_with_annotation(client)
    original_put = object_storage.put_bytes

    def store_then_fail(key, data, *, content_type=None):
        original_put(key, data, content_type=content_type)
        raise RuntimeError("forced post-publish storage failure")

    def fail_delete(_key):
        raise RuntimeError("forced storage cleanup failure")

    monkeypatch.setattr(object_storage, "put_bytes", store_then_fail)
    monkeypatch.setattr(object_storage, "delete", fail_delete)
    with pytest.raises(RuntimeError, match="post-publish storage failure"):
        client.post(
            (f"/api/projects/{ctx['project']['id']}/documents/{ctx['document']['id']}/submissions"),
            json={"annotator_id": "alice"},
        )

    assert db.query(AnnotationSubmission).count() == 0
    queued = db.query(OrphanedStorageObject).one()
    assert queued.origin == "submission.create_rollback"
    assert object_storage.get_bytes(queued.storage_key)


def test_submission_lock_refresh_rejects_cached_finalized_assignment(
    client,
    object_storage,
    testing_session_factory,
):
    from al_medlit.core.exceptions import ConflictError
    from al_medlit.project.models import TaskAssignment
    from al_medlit.submission.schemas import SubmissionCreate
    from al_medlit.submission.service import create_submission

    ctx = _setup_project_with_annotation(client)
    waiting_session = testing_session_factory()
    winner_session = testing_session_factory()
    try:
        cached = waiting_session.get(TaskAssignment, ctx["assignment"]["id"])
        assert cached.status == "in_progress"

        finalized = winner_session.get(TaskAssignment, cached.id)
        finalized.status = "submitted"
        winner_session.commit()

        with pytest.raises(ConflictError, match="final status"):
            create_submission(
                waiting_session,
                object_storage,
                project_id=ctx["project"]["id"],
                document_id=ctx["document"]["id"],
                data=SubmissionCreate(
                    assignment_id=cached.id,
                    annotator_user_id=cached.assignee_user_id,
                ),
            )
    finally:
        waiting_session.rollback()
        waiting_session.close()
        winner_session.close()


def test_list_submissions_with_filters(client):
    ctx = _setup_project_with_annotation(client)
    project_id = ctx["project"]["id"]
    document_id = ctx["document"]["id"]
    client.post(
        f"/api/projects/{project_id}/documents/{document_id}/submissions",
        json={"annotator_id": "alice"},
    )
    client.post(
        f"/api/projects/{project_id}/documents/{document_id}/submissions",
        json={"kind": "re_export"},
    )

    all_rows = client.get(f"/api/projects/{project_id}/submissions").json()
    assert len(all_rows) == 2

    alice_rows = client.get(
        f"/api/projects/{project_id}/submissions",
        params={"annotator_id": "alice"},
    ).json()
    assert len(alice_rows) == 1
    assert alice_rows[0]["annotator_id"] == "alice"

    reexports = client.get(
        f"/api/projects/{project_id}/submissions",
        params={"kind": "re_export"},
    ).json()
    assert len(reexports) == 1

    missing_document = client.get(
        f"/api/projects/{project_id}/submissions",
        params={"document_id": 999999},
    )
    assert missing_document.status_code == 404


def test_download_submission(client):
    ctx = _setup_project_with_annotation(client)
    project_id = ctx["project"]["id"]
    document_id = ctx["document"]["id"]
    submission = client.post(
        f"/api/projects/{project_id}/documents/{document_id}/submissions",
        json={"annotator_id": "alice"},
    ).json()

    response = client.get(f"/api/submissions/{submission['id']}/download")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert submission["file_name"] in response.headers["content-disposition"]
    snapshot = response.json()
    assert snapshot["document"]["id"] == document_id


def test_download_submission_rejects_tampered_snapshot(client, object_storage):
    ctx = _setup_project_with_annotation(client)
    project_id = ctx["project"]["id"]
    document_id = ctx["document"]["id"]
    submission = client.post(
        f"/api/projects/{project_id}/documents/{document_id}/submissions",
        json={"annotator_id": "alice"},
    ).json()
    object_storage.put_bytes(
        submission["storage_key"],
        b'{"annotations": [], "tampered": true}',
        content_type="application/json",
    )

    response = client.get(f"/api/submissions/{submission['id']}/download")
    assert response.status_code == 409


def test_delete_submission_removes_record_and_file(client, object_storage):
    ctx = _setup_project_with_annotation(client)
    project_id = ctx["project"]["id"]
    document_id = ctx["document"]["id"]
    submission = client.post(
        f"/api/projects/{project_id}/documents/{document_id}/submissions",
        json={"kind": "re_export"},
    ).json()

    response = client.delete(f"/api/submissions/{submission['id']}")
    assert response.status_code == 204

    assert client.get(f"/api/projects/{project_id}/submissions").json() == []
    assert client.get(f"/api/submissions/{submission['id']}/download").status_code == 404

    from al_medlit.core.storage import ObjectNotFoundError

    with pytest.raises(ObjectNotFoundError):
        object_storage.get_bytes(submission["storage_key"])


def test_submission_delete_remains_committed_when_storage_cleanup_fails(
    client,
    db,
    object_storage,
    monkeypatch,
):
    from al_medlit.storage_reclaim.models import OrphanedStorageObject

    ctx = _setup_project_with_annotation(client)
    submission = client.post(
        (f"/api/projects/{ctx['project']['id']}/documents/{ctx['document']['id']}/submissions"),
        json={"kind": "re_export"},
    ).json()

    def fail_delete(_key):
        raise RuntimeError("forced storage cleanup failure")

    monkeypatch.setattr(object_storage, "delete", fail_delete)
    response = client.delete(f"/api/submissions/{submission['id']}")
    assert response.status_code == 204
    assert client.get(f"/api/submissions/{submission['id']}").status_code == 404
    # The unreferenced object survives the failed delete, so it must be queued
    # for the reclaim sweep rather than left to leak.
    assert object_storage.get_bytes(submission["storage_key"])
    queued = (
        db.query(OrphanedStorageObject)
        .filter(OrphanedStorageObject.storage_key == submission["storage_key"])
        .one()
    )
    assert queued.origin == "submission.delete"
    assert queued.attempts == 1
    assert "forced storage cleanup failure" in queued.last_error


def test_download_unknown_submission_returns_404(client):
    assert client.get("/api/submissions/424242/download").status_code == 404


def test_submission_reference_blocks_assignment_delete_and_reassignment(client):
    project = client.post(
        "/api/projects",
        json={
            "name": "submission-assignment-integrity",
            "tasks": [{"annotation_type": "entity"}],
        },
    ).json()
    document = client.post(
        "/api/documents",
        json={
            "project_id": project["id"],
            "title": "No annotations required",
            "text": "Document text.",
        },
    ).json()
    assignment = client.post(
        f"/api/projects/{project['id']}/assignments",
        json={
            "task_id": project["tasks"][0]["id"],
            "document_id": document["id"],
            "annotator_id": "alice",
        },
    ).json()
    submitted = client.post(
        f"/api/projects/{project['id']}/documents/{document['id']}/submissions",
        json={"assignment_id": assignment["id"], "annotator_id": "alice"},
    )
    assert submitted.status_code == 200, submitted.text
    assert submitted.json()["annotation_count"] == 0

    client._token_for("bob")
    reassigned = client.patch(
        f"/api/projects/{project['id']}/assignments/{assignment['id']}",
        json={"annotator_id": "bob"},
    )
    assert reassigned.status_code == 409
    deleted = client.delete(f"/api/projects/{project['id']}/assignments/{assignment['id']}")
    assert deleted.status_code == 409


def test_submission_overwrites_client_annotation_types_on_server(
    client, db, object_storage
):
    from al_medlit.submission.schemas import SubmissionCreate
    from al_medlit.submission.service import create_submission

    ctx = _setup_project_with_annotation(client)
    project_id = ctx["project"]["id"]
    document_id = ctx["document"]["id"]
    alice_headers = {"Authorization": f"Bearer {client._token_for('alice')}"}

    forged_http = client.post(
        f"/api/projects/{project_id}/documents/{document_id}/submissions",
        json={
            "assignment_id": ctx["assignment"]["id"],
            "metadata_": {"annotation_types": ["doc_label"], "note": "keep"},
        },
        headers=alice_headers,
    )
    assert forged_http.status_code == 200, forged_http.text
    assert forged_http.json()["metadata_"] == {
        "annotation_types": ["entity"],
        "note": "keep",
    }

    # Open assignmentless project with existing entity annotation: client cannot
    # overwrite annotation_types over HTTP or via direct service call.
    open_project = client.post(
        "/api/projects",
        json={
            "name": "open-annotation-types-overwrite",
            "tasks": [{"annotation_type": "entity", "labels": []}],
        },
    ).json()
    open_doc = client.post(
        "/api/documents",
        json={"project_id": open_project["id"], "title": "Doc", "text": "Aspirin helps."},
    ).json()
    client.post(
        "/api/annotations",
        json={
            "project_id": open_project["id"],
            "document_id": open_doc["id"],
            "annotation_type": "entity",
            "label": "Drug",
            "start_offset": 0,
            "end_offset": 7,
            "text_span": "Aspirin",
            "annotator_id": "bob",
        },
    )
    bob_headers = {"Authorization": f"Bearer {client._token_for('bob')}"}
    service_sub = create_submission(
        db,
        object_storage,
        project_id=open_project["id"],
        document_id=open_doc["id"],
        data=SubmissionCreate(
            annotator_id="bob",
            kind="submission",
            metadata_={"annotation_types": ["doc_label"]},
        ),
    )
    assert service_sub.metadata_["annotation_types"] == ["entity"]

    # Empty assignmentless HTTP submission must strip client-supplied annotation_types.
    empty_doc = client.post(
        "/api/documents",
        json={"project_id": open_project["id"], "title": "Empty", "text": "No marks."},
    ).json()
    empty_http = client.post(
        f"/api/projects/{open_project['id']}/documents/{empty_doc['id']}/submissions",
        json={"kind": "submission", "metadata_": {"annotation_types": ["doc_label"]}},
        headers=bob_headers,
    )
    assert empty_http.status_code == 200, empty_http.text
    assert "annotation_types" not in empty_http.json()["metadata_"]


def test_workbench_excludes_withdrawn_assignments_and_enforces_submission_reexport_rules(
    client, db
):
    from al_medlit.annotation_workbench import service as workbench_service
    from al_medlit.auth.models import User
    from al_medlit.project.models import ProjectTask, TaskAssignment
    from al_medlit.workspace.models import WorkspaceMember

    project = client.post(
        "/api/projects",
        json={
            "name": "withdrawn-disabled-submission-rules",
            "tasks": [
                {"annotation_type": "entity", "labels": [{"name": "Drug", "color": "#111"}]},
                {"annotation_type": "doc_label", "labels": [{"name": "RCT", "color": "#222"}]},
                {"annotation_type": "evidence_block", "labels": []},
            ],
        },
    ).json()
    tasks = {task["annotation_type"]: task for task in project["tasks"]}
    document = client.post(
        "/api/documents",
        json={
            "project_id": project["id"],
            "title": "Multi-task doc",
            "text": "Aspirin reduces fever. Outcomes improved.",
        },
    ).json()
    target = client.post(
        f"/api/projects/{project['id']}/evidence-targets",
        json={
            "task_id": tasks["evidence_block"]["id"],
            "key": "benefit",
            "name": "Benefit",
            "initial_version": {"text": "Does aspirin help?"},
        },
    ).json()
    client.post(
        f"/api/projects/{project['id']}/evidence-targets/{target['id']}/activate",
        json={"version_id": target["versions"][0]["id"]},
    )

    alice_headers = {"Authorization": f"Bearer {client._token_for('alice-rules')}"}
    alice_user = db.query(User).filter(User.username == "alice-rules").one()
    member = (
        db.query(WorkspaceMember)
        .filter_by(workspace_id=project["workspace_id"], user_id=alice_user.id)
        .one()
    )
    member.role = "annotator"
    db.commit()

    entity_assign = client.post(
        f"/api/projects/{project['id']}/assignments",
        json={
            "task_id": tasks["entity"]["id"],
            "document_id": document["id"],
            "assignee_user_id": alice_user.id,
        },
    ).json()
    doc_assign = client.post(
        f"/api/projects/{project['id']}/assignments",
        json={
            "task_id": tasks["doc_label"]["id"],
            "document_id": document["id"],
            "assignee_user_id": alice_user.id,
        },
    ).json()
    ev_assign = client.post(
        f"/api/projects/{project['id']}/assignments",
        json={
            "task_id": tasks["evidence_block"]["id"],
            "document_id": document["id"],
            "assignee_user_id": alice_user.id,
            "target_version_id": target["versions"][0]["id"],
        },
    ).json()

    # Withdraw doc_label and evidence_block assignments; entity stays active.
    db.get(TaskAssignment, doc_assign["id"]).status = "withdrawn"
    db.get(TaskAssignment, ev_assign["id"]).status = "withdrawn"
    db.commit()

    workbench = workbench_service.get_annotation_workbench(
        db, document["id"], current_user=alice_user, member=member
    )
    assert [task.id for task in workbench.tasks] == [tasks["entity"]["id"]]
    assert [task.id for task in workbench.project.tasks] == [tasks["entity"]["id"]]
    assert [a.id for a in workbench.assignments] == [entity_assign["id"]]

    # Non-bypass annotator cannot re-export withdrawn assignment, while manager can.
    sub_url = f"/api/projects/{project['id']}/documents/{document['id']}/submissions"
    denied_reexport = client.post(
        sub_url,
        json={"kind": "re_export", "assignment_id": doc_assign["id"]},
        headers=alice_headers,
    )
    assert denied_reexport.status_code == 403

    manager_withdrawn_reexport = client.post(
        sub_url,
        json={"kind": "re_export", "assignment_id": doc_assign["id"]},
    )
    assert manager_withdrawn_reexport.status_code == 200, manager_withdrawn_reexport.text

    # Manager can re-export an open evidence assignment without full review coverage,
    # whereas submission still requires full coverage.
    ev_open_assign = client.post(
        f"/api/projects/{project['id']}/assignments",
        json={
            "task_id": tasks["evidence_block"]["id"],
            "document_id": document["id"],
            "annotator_id": "bob-rules",
            "target_version_id": target["versions"][0]["id"],
        },
    ).json()
    ev_reexport = client.post(
        sub_url,
        json={"kind": "re_export", "assignment_id": ev_open_assign["id"]},
    )
    assert ev_reexport.status_code == 200, ev_reexport.text

    # Withdrawn evidence_block assignment must not block assignmentless submit of entity.
    submitted_entity = client.post(sub_url, json={}, headers=alice_headers)
    assert submitted_entity.status_code == 200, submitted_entity.text
    assert submitted_entity.json()["assignment_id"] == entity_assign["id"]

    # Disabled task cannot be submitted or re-exported by restricted annotator.
    active_doc_assign = client.post(
        f"/api/projects/{project['id']}/assignments",
        json={
            "task_id": tasks["doc_label"]["id"],
            "document_id": document["id"],
            "assignee_user_id": alice_user.id,
        },
    ).json()
    active_entity_assign = client.post(
        f"/api/projects/{project['id']}/assignments",
        json={
            "task_id": tasks["entity"]["id"],
            "document_id": document["id"],
            "assignee_user_id": alice_user.id,
            "guideline_version_id": client.post(
                "/api/guidelines",
                json={"project_id": project["id"], "version_label": "v2"},
            ).json()["id"],
        },
    ).json()
    db.get(ProjectTask, tasks["doc_label"]["id"]).enabled = False
    db.commit()

    disabled_submit = client.post(
        sub_url,
        json={"assignment_id": active_doc_assign["id"]},
        headers=alice_headers,
    )
    assert disabled_submit.status_code == 422

    disabled_reexport = client.post(
        sub_url,
        json={"kind": "re_export", "assignment_id": active_doc_assign["id"]},
        headers=alice_headers,
    )
    assert disabled_reexport.status_code == 403

    # Disabled task assignment must not trigger "multiple tasks are open" on assignmentless submit.
    single_enabled_submit = client.post(sub_url, json={}, headers=alice_headers)
    assert single_enabled_submit.status_code == 200, single_enabled_submit.text
    assert single_enabled_submit.json()["assignment_id"] == active_entity_assign["id"]


def test_deleting_sole_assignment_withdraws_instead_of_reopening_project(client, db):
    from al_medlit.auth.models import User
    from al_medlit.project.models import TaskAssignment
    from al_medlit.workspace.models import WorkspaceMember

    project = client.post(
        "/api/projects",
        json={
            "name": "sole-assignment-delete",
            "tasks": [{"annotation_type": "entity", "labels": []}],
        },
    ).json()
    doc = client.post(
        "/api/documents",
        json={"project_id": project["id"], "title": "Doc", "text": "Aspirin."},
    ).json()
    alice_token = client._token_for("sole-alice")
    bob_token = client._token_for("sole-bob")
    for username in ("sole-alice", "sole-bob"):
        user = db.query(User).filter_by(username=username).one()
        db.query(WorkspaceMember).filter_by(
            workspace_id=project["workspace_id"], user_id=user.id
        ).update({"role": "annotator"})
    db.commit()

    alice_assign = client.post(
        f"/api/projects/{project['id']}/assignments",
        json={
            "task_id": project["tasks"][0]["id"],
            "document_id": doc["id"],
            "annotator_id": "sole-alice",
        },
    ).json()

    # Bob is forbidden while project is assignment-managed.
    assert (
        client.get(
            f"/api/documents/{doc['id']}",
            headers={"Authorization": f"Bearer {bob_token}"},
        ).status_code
        == 403
    )

    deleted = client.delete(
        f"/api/projects/{project['id']}/assignments/{alice_assign['id']}"
    )
    assert deleted.status_code == 204, deleted.text

    db.expire_all()
    preserved = db.get(TaskAssignment, alice_assign["id"])
    assert preserved is not None
    assert preserved.status == "withdrawn"

    # Deleting the sole assignment must NOT reopen the project to Bob or Alice.
    assert (
        client.get(
            f"/api/documents/{doc['id']}",
            headers={"Authorization": f"Bearer {bob_token}"},
        ).status_code
        == 403
    )
    assert (
        client.get(
            f"/api/documents/{doc['id']}",
            headers={"Authorization": f"Bearer {alice_token}"},
        ).status_code
        == 403
    )


def test_reopen_personal_assignment_requires_enabled_task_and_active_versions(
    auth_client, auth_user, db
):
    from al_medlit.project.models import ProjectTask, TaskAssignment

    project = auth_client.post(
        "/api/projects",
        json={
            "name": "personal-reopen-checks",
            "workspace_id": auth_user["workspace_id"],
            "tasks": [
                {"annotation_type": "entity", "labels": []},
                {"annotation_type": "evidence_block", "labels": []},
            ],
        },
    ).json()
    tasks = {t["annotation_type"]: t for t in project["tasks"]}
    doc = auth_client.post(
        "/api/documents",
        json={"project_id": project["id"], "title": "Paper", "text": "Aspirin helps."},
    ).json()
    guideline_v1 = auth_client.post(
        "/api/guidelines",
        json={"project_id": project["id"], "version_label": "v1"},
    ).json()
    target = auth_client.post(
        f"/api/projects/{project['id']}/evidence-targets",
        json={
            "task_id": tasks["evidence_block"]["id"],
            "key": "benefit",
            "name": "Benefit",
            "initial_version": {"text": "v1"},
        },
    ).json()
    tv1 = target["versions"][0]["id"]
    auth_client.post(
        f"/api/projects/{project['id']}/evidence-targets/{target['id']}/activate",
        json={"version_id": tv1},
    )
    structure = auth_client.get(f"/api/documents/{doc['id']}/structure").json()
    assignments = auth_client.get(
        f"/api/projects/{project['id']}/assignments", params={"scope": "mine"}
    ).json()
    entity_assign = next(
        a for a in assignments if a["task_id"] == tasks["entity"]["id"]
    )
    ev_assign = next(
        a for a in assignments if a["task_id"] == tasks["evidence_block"]["id"]
    )

    # Submit both assignments cleanly.
    assert (
        auth_client.post(
            f"/api/projects/{project['id']}/documents/{doc['id']}/submissions",
            json={"assignment_id": entity_assign["id"]},
        ).status_code
        == 200
    )
    assert (
        auth_client.post(
            f"/api/projects/{project['id']}/documents/{doc['id']}/evidence-review-coverage/mark-reviewed",
            json={
                "target_version_id": tv1,
                "structure_version_id": structure["structure_version"]["id"],
                "guideline_version_id": guideline_v1["id"],
                "start_sentence_id": structure["sentences"][0]["id"],
                "end_sentence_id": structure["sentences"][0]["id"],
            },
        ).status_code
        == 200
    )
    assert (
        auth_client.post(
            f"/api/projects/{project['id']}/documents/{doc['id']}/submissions",
            json={"assignment_id": ev_assign["id"]},
        ).status_code
        == 200
    )

    # 1. Disabled task cannot be reopened.
    db.get(ProjectTask, tasks["entity"]["id"]).enabled = False
    db.commit()
    resp = auth_client.post(
        f"/api/projects/{project['id']}/assignments/{entity_assign['id']}/reopen"
    )
    assert resp.status_code == 409
    db.get(ProjectTask, tasks["entity"]["id"]).enabled = True
    db.commit()

    # 2. Deactivated evidence target cannot be reopened.
    auth_client.post(
        f"/api/projects/{project['id']}/evidence-targets/{target['id']}/deactivate"
    )
    resp = auth_client.post(
        f"/api/projects/{project['id']}/assignments/{ev_assign['id']}/reopen"
    )
    assert resp.status_code == 409

    # 3. Superseded target version cannot be reopened.
    tv2 = auth_client.post(
        f"/api/projects/{project['id']}/evidence-targets/{target['id']}/versions",
        json={"text": "v2"},
    ).json()["id"]
    auth_client.post(
        f"/api/projects/{project['id']}/evidence-targets/{target['id']}/activate",
        json={"version_id": tv2},
    )
    resp = auth_client.post(
        f"/api/projects/{project['id']}/assignments/{ev_assign['id']}/reopen"
    )
    assert resp.status_code == 409

    # 4. Superseded guideline version cannot be reopened (even if open v2 is removed/not open).
    auth_client.post(
        "/api/guidelines",
        json={"project_id": project["id"], "version_label": "v2"},
    )
    # Remove any auto-provisioned v2 round so only the version pin check triggers.
    db.query(TaskAssignment).filter(
        TaskAssignment.project_id == project["id"],
        TaskAssignment.id.notin_([entity_assign["id"], ev_assign["id"]]),
    ).delete(synchronize_session=False)
    db.commit()
    resp = auth_client.post(
        f"/api/projects/{project['id']}/assignments/{entity_assign['id']}/reopen"
    )
    assert resp.status_code == 409

    # 5. Superseded document structure cannot be reopened.
    auth_client.post(
        f"/api/documents/{doc['id']}/structure/rebuild",
        json={"activate": True},
    )
    db.query(TaskAssignment).filter(
        TaskAssignment.project_id == project["id"],
        TaskAssignment.id.notin_([entity_assign["id"], ev_assign["id"]]),
    ).delete(synchronize_session=False)
    db.commit()
    resp = auth_client.post(
        f"/api/projects/{project['id']}/assignments/{entity_assign['id']}/reopen"
    )
    assert resp.status_code == 409


def test_list_submissions_supports_bounded_pagination(client):
    project = client.post("/api/projects", json={"name": "sub-pagination"}).json()
    doc = client.post(
        "/api/documents",
        json={"project_id": project["id"], "text": "Aspirin reduces fever."},
    ).json()
    for _ in range(3):
        resp = client.post(
            f"/api/projects/{project['id']}/documents/{doc['id']}/submissions",
            json={"kind": "re_export"},
        )
        assert resp.status_code == 200, resp.text

    page1 = client.get(
        f"/api/projects/{project['id']}/submissions",
        params={"limit": 2, "offset": 0},
    )
    page2 = client.get(
        f"/api/projects/{project['id']}/submissions",
        params={"limit": 2, "offset": 2},
    )
    assert page1.status_code == 200
    assert page2.status_code == 200
    assert len(page1.json()) == 2
    assert len(page2.json()) == 1
    assert {s["id"] for s in page1.json()}.isdisjoint({s["id"] for s in page2.json()})
    assert (
        client.get(
            f"/api/projects/{project['id']}/submissions", params={"limit": 501}
        ).status_code
        == 422
    )
    assert (
        client.get(
            f"/api/projects/{project['id']}/submissions", params={"limit": 0}
        ).status_code
        == 422
    )
