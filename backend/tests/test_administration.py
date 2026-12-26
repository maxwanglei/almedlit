from datetime import UTC, datetime, timedelta

import pytest


def _make_user(
    db,
    username: str,
    *,
    password: str = "a-secure-password",
    is_active: bool = True,
    is_superuser: bool = False,
):
    from al_medlit.auth.models import User
    from al_medlit.auth.security import hash_password

    user = User(
        username=username,
        password_hash=hash_password(password),
        display_name=username.title(),
        email=f"{username}@example.test",
        is_active=is_active,
        is_superuser=is_superuser,
    )
    db.add(user)
    db.flush()
    return user


def _headers(user) -> dict[str, str]:
    from al_medlit.auth.security import create_access_token

    return {
        "Authorization": (
            "Bearer "
            + create_access_token(user.id, session_version=user.session_version)
        )
    }


def _create_admin(db, username: str = "system-admin"):
    admin = _make_user(db, username, is_superuser=True)
    db.commit()
    return admin


def _token_from_action(action: dict) -> str:
    return action["url"].split("#token=", 1)[1]


def test_membershipless_superuser_can_list_users_but_workspace_admin_cannot(client, db):
    from al_medlit.workspace import service as workspace_service

    admin = _create_admin(db)
    workspace_admin = _make_user(db, "workspace-admin")
    workspace_service.create_team_workspace(db, workspace_admin, "Managed Team")
    db.commit()

    response = client.get("/api/admin/users", headers=_headers(admin))

    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] == 2
    assert payload["page"] == 1
    assert payload["page_size"] == 25
    assert {item["username"] for item in payload["items"]} == {
        "system-admin",
        "workspace-admin",
    }

    forbidden = client.get("/api/admin/users", headers=_headers(workspace_admin))
    assert forbidden.status_code == 403


def test_administration_locks_superusers_and_target_in_one_canonical_user_query(
    db,
    monkeypatch,
):
    from sqlalchemy.orm import Query

    from al_medlit.administration import service
    from al_medlit.auth.models import User

    target = _make_user(db, "lower-id-target")
    admin = _make_user(db, "higher-id-admin", is_superuser=True)
    db.commit()
    assert target.id < admin.id
    user_lock_queries: list[str] = []
    real_with_for_update = Query.with_for_update

    def track_with_for_update(query, *args, **kwargs):
        locked_query = real_with_for_update(query, *args, **kwargs)
        entity = query.column_descriptions[0].get("entity")
        if entity is User:
            user_lock_queries.append(str(locked_query.statement))
        return locked_query

    monkeypatch.setattr(Query, "with_for_update", track_with_for_update)
    _actor, active_superusers, locked_users = (
        service._lock_and_require_active_superuser(
            db,
            admin.id,
            target_user_ids=(target.id,),
        )
    )

    assert [user.id for user in active_superusers] == [admin.id]
    assert list(locked_users) == [target.id, admin.id]
    assert len(user_lock_queries) == 1
    assert "ORDER BY users.id" in user_lock_queries[0]


def test_password_reset_link_reuses_canonically_locked_target(db, monkeypatch):
    from sqlalchemy.orm import Query

    from al_medlit.administration import service
    from al_medlit.auth.models import User

    target = _make_user(db, "reset-lock-target")
    admin = _make_user(db, "reset-lock-admin", is_superuser=True)
    db.commit()
    user_lock_count = 0
    real_with_for_update = Query.with_for_update

    def track_with_for_update(query, *args, **kwargs):
        nonlocal user_lock_count
        if query.column_descriptions[0].get("entity") is User:
            user_lock_count += 1
        return real_with_for_update(query, *args, **kwargs)

    monkeypatch.setattr(Query, "with_for_update", track_with_for_update)
    service.issue_password_reset_link(
        db,
        actor_user_id=admin.id,
        user_id=target.id,
    )

    assert user_lock_count == 1


def test_user_list_filters_and_detail_include_all_memberships(client, db):
    from al_medlit.workspace import service as workspace_service

    admin = _create_admin(db)
    member = _make_user(db, "study-member")
    first = workspace_service.create_team_workspace(db, admin, "Alpha Team")
    second = workspace_service.create_team_workspace(db, admin, "Beta Team")
    workspace_service.add_member(db, first.id, member.id, role="annotator")
    workspace_service.add_member(db, second.id, member.id, role="trainer")
    db.commit()

    response = client.get(
        f"/api/admin/users?search=study&workspace_id={first.id}&is_active=true",
        headers=_headers(admin),
    )
    assert response.status_code == 200
    assert response.json()["total"] == 1
    assert response.json()["items"][0]["membership_count"] == 2

    detail = client.get(f"/api/admin/users/{member.id}", headers=_headers(admin))
    assert detail.status_code == 200
    assert detail.json()["membership_count"] == 2
    assert {
        (membership["workspace_name"], membership["workspace_kind"], membership["role"])
        for membership in detail.json()["memberships"]
    } == {
        ("Alpha Team", "team", "annotator"),
        ("Beta Team", "team", "trainer"),
    }


def test_instance_policy_is_safe_and_immediately_controls_registration(
    client,
    db,
    monkeypatch,
):
    from al_medlit.core.config import settings

    monkeypatch.setattr(settings, "allow_self_registration", True)
    admin = _create_admin(db)
    response = client.get("/api/admin/settings", headers=_headers(admin))

    assert response.status_code == 200
    assert response.json()["allow_self_registration"] is True
    assert response.json()["default_invite_expiry_minutes"] == 10_080
    assert response.json()["account_action_expiry_minutes"] == 60
    assert set(response.json()) == {
        "allow_self_registration",
        "default_invite_expiry_minutes",
        "account_action_expiry_minutes",
        "deployment_profile",
        "storage_backend",
        "storage_encryption",
        "task_execution",
        "jwt_lifetime_minutes",
    }

    public_before = client.get("/api/auth/policy", headers={"Authorization": ""})
    assert public_before.status_code == 200
    assert public_before.json() == {"allow_self_registration": True}

    updated = client.patch(
        "/api/admin/settings",
        headers=_headers(admin),
        json={
            "allow_self_registration": False,
            "default_invite_expiry_minutes": 1_440,
            "account_action_expiry_minutes": 30,
        },
    )
    assert updated.status_code == 200
    assert updated.json()["allow_self_registration"] is False

    public_after = client.get("/api/auth/policy", headers={"Authorization": ""})
    assert public_after.status_code == 200
    assert public_after.json() == {"allow_self_registration": False}

    registration = client.post(
        "/api/auth/register",
        json={"username": "blocked-signup", "password": "a-secure-password"},
    )
    assert registration.status_code == 403


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("default_invite_expiry_minutes", 59),
        ("default_invite_expiry_minutes", 43_201),
        ("account_action_expiry_minutes", 14),
        ("account_action_expiry_minutes", 1_441),
    ],
)
def test_instance_policy_rejects_expiry_outside_safe_ranges(client, db, field, value):
    admin = _create_admin(db)
    response = client.patch(
        "/api/admin/settings",
        headers=_headers(admin),
        json={field: value},
    )
    assert response.status_code == 422


def test_admin_created_account_uses_hashed_single_use_activation_link(client, db):
    from al_medlit.administration.models import AccountActionToken
    from al_medlit.auth import service as auth_service

    admin = _create_admin(db)
    created = client.post(
        "/api/admin/users",
        headers=_headers(admin),
        json={
            "username": "new-user",
            "display_name": "New User",
            "email": "new-user@example.test",
        },
    )
    assert created.status_code == 201
    body = created.json()
    assert body["user"]["is_active"] is False
    assert body["user"]["is_initialized"] is False
    assert body["action"]["purpose"] == "activation"
    raw_token = _token_from_action(body["action"])

    db.expire_all()
    stored = db.query(AccountActionToken).one()
    assert stored.token_hash != raw_token
    assert len(stored.token_hash) == 64

    preview = client.get(
        f"/api/account-actions/{raw_token}",
        headers={"Authorization": ""},
    )
    assert preview.status_code == 200
    assert preview.json()["username"] == "new-user"

    completed = client.post(
        f"/api/account-actions/{raw_token}",
        headers={"Authorization": ""},
        json={"password": "new-secure-password"},
    )
    assert completed.status_code == 200
    assert completed.json()["completed"] is True
    assert completed.json()["purpose"] == "activation"
    assert "access_token" not in completed.json()
    assert client.get(
        "/api/auth/me",
        headers={"Authorization": ""},
    ).status_code == 200
    assert client.get(
        f"/api/account-actions/{raw_token}",
        headers={"Authorization": ""},
    ).status_code == 404

    db.expire_all()
    activated = auth_service.get_user_by_username(db, "new-user")
    assert activated is not None
    assert activated.is_active is True
    assert auth_service.authenticate_user(db, "new-user", "new-secure-password") is not None

    detail = client.get(
        f"/api/admin/users/{activated.id}",
        headers=_headers(admin),
    )
    assert detail.json()["is_initialized"] is True


def test_replacing_activation_link_revokes_previous_link(client, db):
    admin = _create_admin(db)
    created = client.post(
        "/api/admin/users",
        headers=_headers(admin),
        json={"username": "replace-link"},
    ).json()
    old_token = _token_from_action(created["action"])
    user_id = created["user"]["id"]

    replacement = client.post(
        f"/api/admin/users/{user_id}/activation-link",
        headers=_headers(admin),
    )
    assert replacement.status_code == 200
    new_token = _token_from_action(replacement.json())
    assert new_token != old_token
    assert client.get(
        f"/api/account-actions/{old_token}",
        headers={"Authorization": ""},
    ).status_code == 404
    assert client.get(
        f"/api/account-actions/{new_token}",
        headers={"Authorization": ""},
    ).status_code == 200


def test_expired_account_action_is_rejected(client, db):
    from al_medlit.administration.models import AccountActionToken

    admin = _create_admin(db)
    created = client.post(
        "/api/admin/users",
        headers=_headers(admin),
        json={"username": "expired-link"},
    ).json()
    raw_token = _token_from_action(created["action"])
    db.expire_all()
    action = db.query(AccountActionToken).one()
    action.expires_at = datetime.now(UTC) - timedelta(seconds=1)
    db.commit()

    assert client.get(
        f"/api/account-actions/{raw_token}",
        headers={"Authorization": ""},
    ).status_code == 404


def test_account_action_completion_revalidates_token_after_user_lock(db, monkeypatch):
    from al_medlit.administration import service
    from al_medlit.administration.schemas import AdminUserCreate

    admin = _create_admin(db)
    created = service.create_inactive_user(
        db,
        actor_user_id=admin.id,
        data=AdminUserCreate(username="lock-order-target"),
    )
    db.commit()
    token = _token_from_action(created.action.model_dump(mode="json"))
    validation_modes: list[bool] = []
    real_validate = service._valid_account_action

    def track_validation(session, raw_token, *, for_update):
        validation_modes.append(for_update)
        return real_validate(session, raw_token, for_update=for_update)

    monkeypatch.setattr(service, "_valid_account_action", track_validation)
    service.complete_account_action(
        db,
        token=token,
        password="lock-order-password",
    )
    db.commit()

    assert validation_modes == [False, True]


def test_password_reset_invalidates_existing_sessions_and_updates_login_time(client, db):
    from al_medlit.auth.models import User

    admin = _create_admin(db)
    target = _make_user(db, "reset-target", password="old-secure-password")
    db.commit()
    old_headers = _headers(target)

    issued = client.post(
        f"/api/admin/users/{target.id}/password-reset-link",
        headers=_headers(admin),
    )
    assert issued.status_code == 200
    raw_token = _token_from_action(issued.json())
    completed = client.post(
        f"/api/account-actions/{raw_token}",
        headers={"Authorization": ""},
        json={"password": "replacement-password"},
    )
    assert completed.status_code == 200

    assert client.get("/api/auth/me", headers=old_headers).status_code == 401
    assert client.post(
        "/api/auth/login",
        json={"username": "reset-target", "password": "old-secure-password"},
    ).status_code == 401
    login = client.post(
        "/api/auth/login",
        json={"username": "reset-target", "password": "replacement-password"},
    )
    assert login.status_code == 200

    db.expire_all()
    refreshed = db.query(User).filter(User.username == "reset-target").one()
    assert refreshed.session_version == 1
    assert refreshed.last_login_at is not None


def test_legacy_session_token_is_valid_only_while_user_version_is_zero(client, db):
    import jwt

    from al_medlit.auth.security import create_access_token
    from al_medlit.core.config import settings

    user = _make_user(db, "legacy-session")
    db.commit()
    modern_token = create_access_token(user.id)
    claims = jwt.decode(
        modern_token,
        settings.jwt_secret,
        algorithms=[settings.jwt_algorithm],
    )
    claims.pop("sv")
    legacy_token = jwt.encode(claims, settings.jwt_secret, algorithm=settings.jwt_algorithm)
    headers = {"Authorization": f"Bearer {legacy_token}"}

    assert client.get("/api/auth/me", headers=headers).status_code == 200
    user.session_version = 1
    db.commit()
    assert client.get("/api/auth/me", headers=headers).status_code == 401


def test_deactivation_preserves_membership_and_history_but_withdraws_mutable_work(
    client,
    db,
):
    from al_medlit.administration.models import AccountActionToken, AdminAuditEvent
    from al_medlit.corpus.models import Document
    from al_medlit.project.models import Project, ProjectTask, TaskAssignment
    from al_medlit.workflow.models import (
        AnnotationRound,
        Dataset,
        DatasetVersion,
        FeedbackEvent,
        ReviewCase,
        TaskDefinition,
        TaskVersion,
    )
    from al_medlit.workspace import service as workspace_service
    from al_medlit.workspace.models import WorkspaceMember

    admin = _create_admin(db)
    target = _make_user(db, "offboard-target")
    workspace = workspace_service.create_team_workspace(db, admin, "Offboarding Team")
    workspace_service.add_member(db, workspace.id, target.id, role="annotator")
    project = Project(name="Offboarding Project", workspace_id=workspace.id)
    db.add(project)
    db.flush()
    task = ProjectTask(
        project_id=project.id,
        annotation_type="entity",
        display_name="Entities",
    )
    mutable_document = Document(project_id=project.id, title="Mutable", text="mutable")
    completed_document = Document(project_id=project.id, title="Done", text="done")
    db.add_all([task, mutable_document, completed_document])
    db.flush()
    mutable = TaskAssignment(
        project_id=project.id,
        task_id=task.id,
        document_id=mutable_document.id,
        assignee_user_id=target.id,
        annotator_id=target.username,
        status="in_progress",
        metadata_={"existing": "value"},
    )
    completed = TaskAssignment(
        project_id=project.id,
        task_id=task.id,
        document_id=completed_document.id,
        assignee_user_id=target.id,
        annotator_id=target.username,
        status="completed",
    )
    db.add_all([mutable, completed])
    feedback_event = FeedbackEvent(
        project_id=project.id,
        event_type="manual_review",
        payload={},
    )
    db.add(feedback_event)
    db.flush()
    open_review_case = ReviewCase(
        project_id=project.id,
        feedback_event_id=feedback_event.id,
        assigned_to_user_id=target.id,
        case_type="quality",
        status="open",
        resolution={"existing": "review-context"},
    )
    resolved_review_case = ReviewCase(
        project_id=project.id,
        feedback_event_id=feedback_event.id,
        assigned_to_user_id=target.id,
        case_type="quality",
        status="resolved",
        resolution={"outcome": "kept"},
        resolved_at=datetime.now(UTC),
    )
    db.add_all([open_review_case, resolved_review_case])
    other_annotator = _make_user(db, "remaining-round-annotator")
    workspace_service.add_member(
        db,
        workspace.id,
        other_annotator.id,
        role="annotator",
    )
    task_definition = TaskDefinition(
        project_id=project.id,
        key="offboarding-task",
        name="Offboarding Task",
    )
    dataset = Dataset(
        project_id=project.id,
        name="Offboarding Dataset",
        source_type="test",
    )
    db.add_all([task_definition, dataset])
    db.flush()
    task_version = TaskVersion(
        project_id=project.id,
        task_definition_id=task_definition.id,
        version_number=1,
        task_kind="classification",
        content_hash="offboarding-task-v1",
    )
    dataset_version = DatasetVersion(
        project_id=project.id,
        dataset_id=dataset.id,
        version_number=1,
        source_revision="test-v1",
        source_format="jsonl",
        content_hash="offboarding-dataset-v1",
        item_count=0,
    )
    db.add_all([task_version, dataset_version])
    db.flush()
    open_round = AnnotationRound(
        project_id=project.id,
        name="Open Round",
        sequence=1,
        dataset_version_id=dataset_version.id,
        task_version_id=task_version.id,
        assistance_policy="blind",
        reannotation_mode="full_dataset",
        annotator_user_ids=[target.id, other_annotator.id],
        status="open",
        opened_at=datetime.now(UTC),
    )
    closed_round = AnnotationRound(
        project_id=project.id,
        name="Closed Round",
        sequence=2,
        dataset_version_id=dataset_version.id,
        task_version_id=task_version.id,
        assistance_policy="blind",
        reannotation_mode="full_dataset",
        annotator_user_ids=[target.id],
        status="closed",
        opened_at=datetime.now(UTC),
        closed_at=datetime.now(UTC),
    )
    draft_round = AnnotationRound(
        project_id=project.id,
        name="Draft Round",
        sequence=3,
        dataset_version_id=dataset_version.id,
        task_version_id=task_version.id,
        assistance_policy="blind",
        reannotation_mode="full_dataset",
        annotator_user_ids=[target.id],
        status="draft",
    )
    db.add_all([open_round, closed_round, draft_round])
    db.commit()
    old_headers = _headers(target)

    reset = client.post(
        f"/api/admin/users/{target.id}/password-reset-link",
        headers=_headers(admin),
    )
    assert reset.status_code == 200
    response = client.patch(
        f"/api/admin/users/{target.id}/status",
        headers=_headers(admin),
        json={"is_active": False},
    )
    assert response.status_code == 200
    assert response.json()["is_active"] is False
    assert client.get("/api/auth/me", headers=old_headers).status_code == 401

    db.expire_all()
    assert db.get(WorkspaceMember, workspace.members[1].id) is not None
    withdrawn = db.get(TaskAssignment, mutable.id)
    assert withdrawn.status == "withdrawn"
    assert withdrawn.metadata_["existing"] == "value"
    assert withdrawn.metadata_["account_deactivation"]["reason"] == "user_deactivated"
    assert db.get(TaskAssignment, completed.id).status == "completed"
    unassigned_review = db.get(ReviewCase, open_review_case.id)
    assert unassigned_review.status == "open"
    assert unassigned_review.assigned_to_user_id is None
    assert unassigned_review.resolution["existing"] == "review-context"
    assert (
        unassigned_review.resolution["account_deactivation"]["reason"]
        == "user_deactivated"
    )
    preserved_review = db.get(ReviewCase, resolved_review_case.id)
    assert preserved_review.status == "resolved"
    assert preserved_review.assigned_to_user_id == target.id
    assert preserved_review.resolution == {"outcome": "kept"}
    assert db.get(AnnotationRound, open_round.id).annotator_user_ids == [
        other_annotator.id
    ]
    assert db.get(AnnotationRound, open_round.id).status == "open"
    assert db.get(AnnotationRound, draft_round.id).annotator_user_ids == []
    assert db.get(AnnotationRound, draft_round.id).status == "draft"
    assert db.get(AnnotationRound, closed_round.id).annotator_user_ids == [target.id]
    assert db.query(AccountActionToken).one().revoked_at is not None
    event = (
        db.query(AdminAuditEvent)
        .filter(AdminAuditEvent.event_type == "account.deactivated")
        .one()
    )
    assert event.details["withdrawn_assignment_count"] == 1
    assert event.details["withdrawn_annotation_round_count"] == 2
    assert event.details["withdrawn_annotation_round_ids"] == [
        open_round.id,
        draft_round.id,
    ]
    assert event.details["unassigned_review_case_count"] == 1
    round_events = (
        db.query(AdminAuditEvent)
        .filter(
            AdminAuditEvent.event_type
            == "workflow.annotation_round_annotator_withdrawn"
        )
        .order_by(AdminAuditEvent.id)
        .all()
    )
    assert len(round_events) == 2
    assert {round_event.details["reason"] for round_event in round_events} == {
        "user_deactivated"
    }
    assert {
        (round_event.details["annotation_round_id"], round_event.details["round_status"])
        for round_event in round_events
    } == {(open_round.id, "open"), (draft_round.id, "draft")}

    reactivated = client.patch(
        f"/api/admin/users/{target.id}/status",
        headers=_headers(admin),
        json={"is_active": True},
    )
    assert reactivated.status_code == 200
    db.expire_all()
    assert db.get(TaskAssignment, mutable.id).status == "withdrawn"
    assert db.get(AnnotationRound, open_round.id).annotator_user_ids == [
        other_annotator.id
    ]
    assert db.get(AnnotationRound, draft_round.id).annotator_user_ids == []


@pytest.mark.parametrize("personal", [False, True])
def test_reactivated_user_can_receive_same_assignment_with_history_preserved(client, db, personal):
    from al_medlit.corpus import service as corpus_service
    from al_medlit.corpus.schemas import DocumentCreate
    from al_medlit.project import service as project_service
    from al_medlit.project.models import TaskAssignment
    from al_medlit.project.schemas import ProjectCreate, ProjectTaskCreate, TaskAssignmentCreate
    from al_medlit.workspace import service as workspace_service

    admin = _create_admin(db)
    target = _make_user(db, "reassignment-target")
    if personal:
        workspace = workspace_service.create_personal_workspace(db, target)
    else:
        workspace = workspace_service.create_team_workspace(db, admin, "Reassignment Team")
        workspace_service.add_member(db, workspace.id, target.id, role="annotator")
    project = project_service.create_project(
        db,
        ProjectCreate(
            name="Reassignment Project",
            workspace_id=workspace.id,
            tasks=[ProjectTaskCreate(annotation_type="entity")],
        ),
    )
    task_id = project.tasks[0].id
    document = corpus_service.create_document(
        db, DocumentCreate(project_id=project.id, text="Alpha beta.")
    )
    original = project_service.create_task_assignment(
        db,
        project.id,
        TaskAssignmentCreate(
            task_id=task_id,
            document_id=document.id,
            assignee_user_id=target.id,
            metadata_={"audit_seed": "preserved"},
        ),
        assigned_by_user=admin,
    )
    original_id = original.id
    original_scope = original.assignment_scope_key
    for is_active in (False, True):
        response = client.patch(
            f"/api/admin/users/{target.id}/status",
            json={"is_active": is_active},
            headers=_headers(admin),
        )
        assert response.status_code == 200, response.text
    db.expire_all()
    db.refresh(target)
    db.refresh(original)
    original_metadata = original.metadata_
    assert original.status == "withdrawn"

    for attempt in range(2):
        if personal:
            response = client.patch(
                f"/api/projects/{project.id}/tasks/{task_id}",
                json={"enabled": True},
                headers=_headers(target),
            )
            assert response.status_code == 200, response.text
        else:
            response = client.post(
                f"/api/projects/{project.id}/assignments",
                json={
                    "task_id": task_id,
                    "document_id": document.id,
                    "assignee_user_id": target.id,
                },
                headers=_headers(admin),
            )
            assert response.status_code == (200 if attempt == 0 else 409), response.text

    db.expire_all()
    assignments = (
        db.query(TaskAssignment)
        .filter(TaskAssignment.task_id == task_id, TaskAssignment.document_id == document.id)
        .order_by(TaskAssignment.id)
        .all()
    )
    assert len(assignments) == 2
    assert assignments[0].id == original_id
    assert assignments[0].status == "withdrawn"
    assert assignments[0].assignment_scope_key == original_scope
    assert assignments[0].metadata_ == original_metadata
    assert assignments[1].status == "assigned"
    assert assignments[1].assignment_scope_key == original_scope


def test_superuser_cannot_deactivate_self(client, db):
    admin = _create_admin(db)
    response = client.patch(
        f"/api/admin/users/{admin.id}/status",
        headers=_headers(admin),
        json={"is_active": False},
    )
    assert response.status_code == 409


def test_audit_events_are_append_only(db):
    from al_medlit.administration.events import record_admin_event

    event = record_admin_event(db, event_type="test.created", details={"safe": True})
    db.commit()
    event.details = {"safe": False}
    with pytest.raises(ValueError, match="append-only"):
        db.flush()


def _workflow_lock_scope(db):
    from uuid import uuid4

    from al_medlit.project.models import Project
    from al_medlit.workflow import models as workflow_models
    from al_medlit.workspace import capability_service
    from al_medlit.workspace import service as workspace_service

    manager = _make_user(db, f"wf-manager-{uuid4().hex[:6]}")
    first = _make_user(db, f"wf-ann-1-{uuid4().hex[:6]}")
    second = _make_user(db, f"wf-ann-2-{uuid4().hex[:6]}")
    third = _make_user(db, f"wf-ann-3-{uuid4().hex[:6]}")
    workspace = workspace_service.create_team_workspace(db, manager, f"WF Lock {uuid4().hex[:6]}")
    capability_service.set_capability(db, workspace.id, preset="full", actor_user_id=manager.id)
    for user, role in ((first, "annotator"), (second, "annotator"), (third, "annotator")):
        workspace_service.add_member(db, workspace.id, user.id, role=role)
    project = Project(name=f"wf-lock-{uuid4().hex[:6]}", workspace_id=workspace.id)
    db.add(project)
    db.flush()
    task_def = workflow_models.TaskDefinition(
        project_id=project.id, key="cls", name="Classification",
    )
    dataset = workflow_models.Dataset(
        project_id=project.id, name="DS", source_type="upload",
    )
    db.add_all([task_def, dataset])
    db.flush()
    task_ver = workflow_models.TaskVersion(
        project_id=project.id,
        task_definition_id=task_def.id,
        version_number=1,
        task_kind="classification",
        input_schema={"type": "object", "properties": {"text": {"type": "string"}}},
        output_schema={"type": "string"},
        content_hash=uuid4().hex,
    )
    dataset_ver = workflow_models.DatasetVersion(
        project_id=project.id,
        dataset_id=dataset.id,
        version_number=1,
        source_revision="v1",
        source_format="jsonl",
        content_hash=uuid4().hex,
        item_count=1,
    )
    db.add_all([task_ver, dataset_ver])
    db.flush()
    item = workflow_models.DatasetItem(
        project_id=project.id,
        dataset_version_id=dataset_ver.id,
        stable_key="k1",
        payload={"text": "Sample clinical sentence"},
        content_hash=uuid4().hex,
    )
    event = workflow_models.FeedbackEvent(
        project_id=project.id,
        event_type="manual_review",
        payload={},
    )
    db.add_all([item, event])
    db.commit()
    return {
        "manager": manager,
        "annotators": [first, second, third],
        "workspace": workspace,
        "project": project,
        "task_version": task_ver,
        "dataset_version": dataset_ver,
        "item": item,
        "feedback_event": event,
    }


def test_create_review_case_locks_user_then_workspace_share_and_rejects_concurrent_removal(
    client, db, testing_session_factory, monkeypatch,
):
    from sqlalchemy.orm import Query

    from al_medlit.auth.models import User
    from al_medlit.core.exceptions import ValidationError
    from al_medlit.workflow import models as workflow_models
    from al_medlit.workflow import schemas as workflow_schemas
    from al_medlit.workflow.services import feedback as feedback_service
    from al_medlit.workspace import service as workspace_service
    from al_medlit.workspace.models import Workspace, WorkspaceMember

    scope = _workflow_lock_scope(db)
    manager = scope["manager"]
    assignee = scope["annotators"][0]
    second_assignee = scope["annotators"][1]

    recorded: list[tuple[object, bool]] = []
    real_with_for_update = Query.with_for_update

    def track_with_for_update(query, *args, **kwargs):
        if not query.session.info.get("ignore_lock_trace"):
            recorded.append((
                query.column_descriptions[0].get("entity"),
                bool(kwargs.get("read", False)),
            ))
        return real_with_for_update(query, *args, **kwargs)

    monkeypatch.setattr(Query, "with_for_update", track_with_for_update)

    # 1) HTTP route path: User (FOR UPDATE) -> Workspace (FOR SHARE) -> WorkspaceMember (FOR UPDATE)
    recorded.clear()
    response = client.post(
        "/api/feedback-runs/review-cases",
        json={
            "project_id": scope["project"].id,
            "feedback_event_id": scope["feedback_event"].id,
            "assigned_to_user_id": assignee.id,
            "case_type": "quality",
        },
        headers=_headers(manager),
    )
    assert response.status_code == 201, response.text
    assert (Workspace, True) in recorded
    assert recorded.index((User, False)) < recorded.index((Workspace, True))
    assert recorded.index((Workspace, True)) < recorded.index((WorkspaceMember, False))

    # 2) Direct service call: User -> Workspace (FOR SHARE), and concurrent remove_member
    #    before lock acquisition must prevent creating an open case on a removed member.
    recorded.clear()
    real_lock_share = workspace_service.lock_workspace_for_share
    injected = False

    def remove_member_before_share_lock(session, workspace_id):
        nonlocal injected
        if not injected:
            injected = True
            with testing_session_factory() as other_db:
                other_db.info["ignore_lock_trace"] = True
                workspace_service.remove_member(
                    other_db,
                    workspace_id,
                    second_assignee.id,
                    actor_user_id=manager.id,
                )
                other_db.commit()
        return real_lock_share(session, workspace_id)

    monkeypatch.setattr(
        workspace_service, "lock_workspace_for_share", remove_member_before_share_lock
    )
    with pytest.raises(ValidationError, match="workspace member"):
        feedback_service.create_review_case(
            db,
            workflow_schemas.ReviewCaseCreate(
                project_id=scope["project"].id,
                feedback_event_id=scope["feedback_event"].id,
                assigned_to_user_id=second_assignee.id,
                case_type="quality",
            ),
        )
    assert injected is True
    assert recorded[:2] == [(User, False), (Workspace, True)]
    assert (
        db.query(workflow_models.ReviewCase)
        .filter_by(project_id=scope["project"].id, assigned_to_user_id=second_assignee.id)
        .count()
        == 0
    )


def test_round_mutations_follow_canonical_lock_order_and_retry_transition_on_expansion(
    client, db, testing_session_factory, monkeypatch,
):
    from sqlalchemy.orm import Query

    from al_medlit.auth.models import User
    from al_medlit.core.exceptions import ConflictError
    from al_medlit.project.models import Project
    from al_medlit.workflow import models as workflow_models
    from al_medlit.workflow import schemas as workflow_schemas
    from al_medlit.workflow.services import rounds as round_service
    from al_medlit.workspace.models import Workspace, WorkspaceMember

    scope = _workflow_lock_scope(db)
    manager = scope["manager"]
    ann1, ann2, ann3 = scope["annotators"]

    recorded: list[tuple[object, bool, str]] = []
    real_with_for_update = Query.with_for_update

    def track_with_for_update(query, *args, **kwargs):
        locked = real_with_for_update(query, *args, **kwargs)
        if not query.session.info.get("ignore_lock_trace"):
            recorded.append((
                query.column_descriptions[0].get("entity"),
                bool(kwargs.get("read", False)),
                str(locked.statement),
            ))
        return locked

    monkeypatch.setattr(Query, "with_for_update", track_with_for_update)

    # 1) POST /api/rounds locks User -> Workspace (FOR SHARE) -> WorkspaceMember -> Project
    recorded.clear()
    create_resp = client.post(
        "/api/rounds",
        json={
            "project_id": scope["project"].id,
            "name": "Canonical round",
            "dataset_version_id": scope["dataset_version"].id,
            "task_version_id": scope["task_version"].id,
            "assistance_policy": "blind",
            "reannotation_mode": "full_dataset",
            "annotator_user_ids": [ann1.id],
        },
        headers=_headers(manager),
    )
    assert create_resp.status_code == 201, create_resp.text
    round_id = create_resp.json()["id"]
    entities = [(e, r) for e, r, _ in recorded]
    assert entities == [
        (User, False),
        (Workspace, True),
        (WorkspaceMember, False),
        (Project, False),
    ]

    # 2) PATCH /api/rounds/{id}/annotators locks
    #    User -> Workspace (FOR SHARE) -> WorkspaceMember -> AnnotationRound
    recorded.clear()
    patch_resp = client.patch(
        f"/api/rounds/{round_id}/annotators",
        params={"project_id": scope["project"].id},
        json={"annotator_user_ids": [ann2.id, ann1.id]},
        headers=_headers(manager),
    )
    assert patch_resp.status_code == 200, patch_resp.text
    entities = [(e, r) for e, r, _ in recorded]
    assert entities == [
        (User, False),
        (Workspace, True),
        (WorkspaceMember, False),
        (workflow_models.AnnotationRound, False),
    ]
    user_sql = next(sql for e, _, sql in recorded if e is User)
    member_sql = next(sql for e, _, sql in recorded if e is WorkspaceMember)
    assert "ORDER BY users.id" in user_sql
    assert "workspace_members.workspace_id" in member_sql
    assert "workspace_members.user_id" in member_sql

    # 3) POST /api/rounds/{id}/transition (status="open") retries when assignees expand
    #    concurrently between read and AnnotationRound FOR UPDATE, locking all refreshed users.
    expansion_attempts = 0
    original_first = Query.first

    def expand_assignees_once(query):
        nonlocal expansion_attempts
        if (
            not query.session.info.get("ignore_lock_trace")
            and query.column_descriptions[0].get("entity") is workflow_models.AnnotationRound
            and getattr(query, "_for_update_arg", None) is not None
            and expansion_attempts == 0
        ):
            expansion_attempts += 1
            with testing_session_factory() as other_db:
                other_db.info["ignore_lock_trace"] = True
                round_service.update_annotation_round_assignees(
                    other_db,
                    scope["project"].id,
                    round_id,
                    workflow_schemas.AnnotationRoundAssigneesUpdate(
                        annotator_user_ids=[ann2.id, ann1.id, ann3.id]
                    ),
                )
        return original_first(query)

    monkeypatch.setattr(Query, "first", expand_assignees_once)
    recorded.clear()
    open_resp = client.post(
        f"/api/rounds/{round_id}/transition",
        params={"project_id": scope["project"].id},
        json={"status": "open"},
        headers=_headers(manager),
    )
    assert open_resp.status_code == 200, open_resp.text
    assert open_resp.json()["status"] == "open"
    assert expansion_attempts == 1
    # Last attempt must follow:
    # User -> Workspace (FOR SHARE) -> WorkspaceMember -> Project -> AnnotationRound
    tail_entities = [(e, r) for e, r, _ in recorded[-5:]]
    assert tail_entities == [
        (User, False),
        (Workspace, True),
        (WorkspaceMember, False),
        (Project, False),
        (workflow_models.AnnotationRound, False),
    ]

    # 4) Direct service call raises ConflictError after 3 expansion retries
    second_round = round_service.create_annotation_round(
        db,
        workflow_schemas.AnnotationRoundCreate(
            project_id=scope["project"].id,
            name="Retry limit round",
            dataset_version_id=scope["dataset_version"].id,
            task_version_id=scope["task_version"].id,
            assistance_policy="blind",
            reannotation_mode="full_dataset",
            annotator_user_ids=[ann1.id],
        ),
        manager,
    )

    always_expand_count = 0
    extra_users = [_make_user(db, f"wf-extra-{i}") for i in range(4)]
    from al_medlit.workspace import service as workspace_service
    for extra_user in extra_users:
        workspace_service.add_member(db, scope["workspace"].id, extra_user.id, role="annotator")
    db.commit()

    def expand_every_attempt(query):
        nonlocal always_expand_count
        if (
            not query.session.info.get("ignore_lock_trace")
            and query.column_descriptions[0].get("entity") is workflow_models.AnnotationRound
            and getattr(query, "_for_update_arg", None) is not None
        ):
            extra_user = extra_users[always_expand_count]
            always_expand_count += 1
            with testing_session_factory() as other_db:
                other_db.info["ignore_lock_trace"] = True
                current = other_db.get(workflow_models.AnnotationRound, second_round.id)
                round_service.update_annotation_round_assignees(
                    other_db,
                    scope["project"].id,
                    second_round.id,
                    workflow_schemas.AnnotationRoundAssigneesUpdate(
                        annotator_user_ids=[*current.annotator_user_ids, extra_user.id]
                    ),
                )
        return original_first(query)

    monkeypatch.setattr(Query, "first", expand_every_attempt)
    with pytest.raises(ConflictError, match="assignments changed"):
        round_service.transition_annotation_round(db, scope["project"].id, second_round.id, "open")
    assert always_expand_count == 3


def test_deactivation_commits_db_state_before_remote_inference_cancel(
    db, testing_session_factory, monkeypatch,
):
    from sqlalchemy import event
    from test_inference_candidate_queries import _inference_scope

    from al_medlit.administration import service
    from al_medlit.auth.models import User
    from al_medlit.inference.models import InferenceRun
    from al_medlit.training import compute_profiles

    scope = _inference_scope(db, run_status="running")
    scope.run.compute_profile.backend = "ssh_slurm"
    scope.run.compute_profile.config = {"host": "slurm.example.test"}
    scope.run.external_job_id = "slurm-101"
    second_run = InferenceRun(
        project_id=scope.project.id,
        corpus_snapshot_id=scope.run.corpus_snapshot_id,
        checkpoint_id=scope.run.checkpoint_id,
        compute_profile_id=scope.run.compute_profile_id,
        name="Second remote run",
        target_version_ids=scope.run.target_version_ids,
        window_config={},
        decoder_config={},
        status="submitted",
        idempotency_key="second-remote-run-key",
        external_job_id="slurm-102",
        created_by_user_id=scope.user.id,
    )
    db.add(second_run)
    admin = _make_user(db, "ssh-cancel-admin", is_superuser=True)
    db.commit()
    target_user_id = scope.user.id
    run_1_id = scope.run.id
    run_2_id = second_run.id

    engine = db.get_bind()
    recording = False
    recorded_queries: list[str] = []

    def on_query(_conn, _cursor, statement, _params, _context, _executemany):
        if recording:
            recorded_queries.append(statement)

    event.listen(engine, "before_cursor_execute", on_query)

    cancel_observations: list[dict] = []
    build_in_tx: list[bool] = []

    class FakeRemoteBackend:
        def cancel(self, external_job_id: str) -> None:
            nonlocal recording
            in_tx = db.in_transaction()
            prev_recording = recording
            recording = False
            try:
                with testing_session_factory() as other_db:
                    committed_user = other_db.get(User, target_user_id)
                    committed_run_1 = other_db.get(InferenceRun, run_1_id)
                    committed_run_2 = other_db.get(InferenceRun, run_2_id)
                    cancel_observations.append({
                        "external_job_id": external_job_id,
                        "in_tx": in_tx,
                        "user_active": committed_user.is_active,
                        "run_1_status": committed_run_1.status,
                        "run_2_status": committed_run_2.status,
                    })
            finally:
                recording = prev_recording
            if external_job_id == "slurm-101":
                raise RuntimeError("transient ssh error")

    def checked_build_backend(profile):
        nonlocal recording
        build_in_tx.append(db.in_transaction())
        recording = True
        assert profile.backend == "ssh_slurm"
        assert profile.config == {"host": "slurm.example.test"}
        return FakeRemoteBackend()

    monkeypatch.setattr(compute_profiles, "build_compute_backend", checked_build_backend)
    try:
        detail = service.set_user_status(
            db,
            actor_user_id=admin.id,
            user_id=scope.user.id,
            is_active=False,
        )
    finally:
        event.remove(engine, "before_cursor_execute", on_query)

    assert detail.is_active is False
    assert build_in_tx == [False, False]
    assert recorded_queries == []
    assert cancel_observations == [
        {
            "external_job_id": "slurm-101",
            "in_tx": False,
            "user_active": False,
            "run_1_status": "cancelled",
            "run_2_status": "cancelled",
        },
        {
            "external_job_id": "slurm-102",
            "in_tx": False,
            "user_active": False,
            "run_1_status": "cancelled",
            "run_2_status": "cancelled",
        },
    ]


def _assert_session_cookies_cleared(response):
    headers = response.headers.get_list("set-cookie")
    assert {header.split("=", 1)[0] for header in headers} == {
        "al_medlit_session",
        "al_medlit_csrf",
    }
    assert all("Max-Age=0" in header for header in headers)


@pytest.mark.parametrize(
    ("search", "expected"),
    [
        ("50%", ["50%_off"]),
        ("%", ["50%_off"]),
        ("_", ["50%_off", "under_score"]),
        ("UNDER_", ["under_score"]),
    ],
)
def test_user_search_treats_wildcards_as_literal_text(client, db, search, expected):
    admin = _create_admin(db)
    for username in ("50%_off", "under_score", "plain-name"):
        _make_user(db, username)
    db.commit()

    response = client.get("/api/admin/users", headers=_headers(admin), params={"search": search})

    assert response.status_code == 200
    assert [item["username"] for item in response.json()["items"]] == expected


def test_user_search_length_is_bounded(client, db):
    headers = _headers(_create_admin(db))
    db.commit()

    accepted = client.get("/api/admin/users", headers=headers, params={"search": "x" * 255})
    rejected = client.get("/api/admin/users", headers=headers, params={"search": "x" * 256})

    assert accepted.status_code == 200
    assert rejected.status_code == 422


def test_password_reset_works_for_deactivated_account_without_reactivating_or_setting_cookies(
    client, db,
):
    from al_medlit.administration import service
    from al_medlit.administration.schemas import AdminUserCreate
    from al_medlit.auth.models import User

    admin = _create_admin(db)
    uninitialized = service.create_inactive_user(
        db,
        actor_user_id=admin.id,
        data=AdminUserCreate(username="never-initialized-user"),
    )
    target = _make_user(
        db,
        "deactivated-reset-user",
        password="old-secure-password",
    )
    db.commit()

    # Uninitialized accounts still require activation rather than password reset.
    uninit_reset = client.post(
        f"/api/admin/users/{uninitialized.user.id}/password-reset-link",
        headers=_headers(admin),
    )
    assert uninit_reset.status_code == 409

    deactivated = client.patch(
        f"/api/admin/users/{target.id}/status",
        headers=_headers(admin),
        json={"is_active": False},
    )
    assert deactivated.status_code == 200
    assert deactivated.json()["is_active"] is False

    issued = client.post(
        f"/api/admin/users/{target.id}/password-reset-link",
        headers=_headers(admin),
    )
    assert issued.status_code == 200
    assert issued.json()["purpose"] == "password_reset"
    raw_token = _token_from_action(issued.json())

    preview_post = client.post(
        "/api/account-actions/preview",
        headers={"Authorization": ""},
        json={"token": raw_token},
    )
    assert preview_post.status_code == 200
    assert preview_post.json()["purpose"] == "password_reset"
    assert preview_post.json()["username"] == "deactivated-reset-user"

    preview_get = client.get(
        f"/api/account-actions/{raw_token}",
        headers={"Authorization": ""},
    )
    assert preview_get.status_code == 200

    completed = client.post(
        "/api/account-actions/complete",
        headers={"Authorization": ""},
        json={"token": raw_token, "password": "brand-new-secure-password"},
    )
    assert completed.status_code == 200
    assert completed.json()["completed"] is True
    assert completed.json()["purpose"] == "password_reset"
    assert completed.json()["authenticated"] is False
    assert "al_medlit_session" not in completed.cookies
    assert "al_medlit_csrf" not in completed.cookies
    _assert_session_cookies_cleared(completed)
    assert client.get("/api/auth/me", headers={"Authorization": ""}).status_code == 401

    db.expire_all()
    refreshed = db.get(User, target.id)
    assert refreshed is not None
    assert refreshed.is_active is False
    assert refreshed.session_version == 2

    # Deprecated /{token} completion path also avoids minting cookies or reactivating.
    issued_second = client.post(
        f"/api/admin/users/{target.id}/password-reset-link",
        headers=_headers(admin),
    )
    assert issued_second.status_code == 200
    second_token = _token_from_action(issued_second.json())
    completed_second = client.post(
        f"/api/account-actions/{second_token}",
        headers={"Authorization": ""},
        json={"password": "final-new-secure-password"},
    )
    assert completed_second.status_code == 200
    assert completed_second.json()["authenticated"] is False
    _assert_session_cookies_cleared(completed_second)
    assert client.get("/api/auth/me", headers={"Authorization": ""}).status_code == 401

    # Deactivated user still cannot log in with the new password.
    assert client.post(
        "/api/auth/login",
        json={"username": "deactivated-reset-user", "password": "final-new-secure-password"},
    ).status_code == 401

    # Once reactivated, only the new password works.
    reactivated = client.patch(
        f"/api/admin/users/{target.id}/status",
        headers=_headers(admin),
        json={"is_active": True},
    )
    assert reactivated.status_code == 200
    assert client.post(
        "/api/auth/login",
        json={"username": "deactivated-reset-user", "password": "old-secure-password"},
    ).status_code == 401
    assert client.post(
        "/api/auth/login",
        json={"username": "deactivated-reset-user", "password": "final-new-secure-password"},
    ).status_code == 200
