import json
from pathlib import Path

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Query
from sqlalchemy.pool import StaticPool

from al_medlit.administration.models import AdminAuditEvent
from al_medlit.annotation.models import Annotation
from al_medlit.auth.models import User
from al_medlit.auth.security import (
    create_access_token,
    hash_password,
    verify_password,
    verify_password_and_update,
)
from al_medlit.core.config import Settings, settings
from al_medlit.core.database import ensure_schema_ready, init_db
from al_medlit.core.exceptions import ValidationError
from al_medlit.project import service as project_service
from al_medlit.project.schemas import TaskAssignmentCreate
from al_medlit.workflow import models as workflow_models
from al_medlit.workflow.services import predictions
from al_medlit.workflow.services.feedback_scoring import (
    execute_feedback_scoring_run,
    request_feedback_run_materialization,
)
from al_medlit.workspace import service as workspace_service
from al_medlit.workspace.models import (
    Workspace,
    WorkspaceInvite,
    WorkspaceJoinRequest,
    WorkspaceMember,
)
from scripts.bootstrap_admin import bootstrap_admin
from tests.test_administration import _create_admin, _headers, _make_user
from tests.test_assignment_enforcement import _create_assignment_fixture
from tests.test_standalone_predictions import (
    FakeProbabilityModel,
    draft,
    scope,  # noqa: F401
)


def _raw_client(client) -> TestClient:
    return TestClient(
        client._client.app,
        base_url="https://testserver",
        raise_server_exceptions=False,
    )


# ---------------------------------------------------------------------------
# Item 1: Bad password hashes, weird login passwords, NUL/surrogates, non-ASCII CSRF
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("password", "expected_statuses"),
    [
        ("abc\x00def", (401,)),
        ("x" * 100, (401,)),
        ("\ud800", (401, 422)),
    ],
)
def test_login_weird_passwords_return_401_or_422_not_500(client, db, password, expected_statuses):
    from al_medlit.auth import service as auth_service

    user = _make_user(db, "weird-pw-user", password="correct-horse-battery")
    db.commit()
    raw = _raw_client(client)

    assert auth_service.authenticate_user(db, user.username, password) is None
    assert auth_service.authenticate_user(db, "nobody\ud800", password) is None

    for username in ("nobody", user.username):
        resp = raw.post(
            "/api/auth/login",
            content=json.dumps({"username": username, "password": password}).encode(),
            headers={"content-type": "application/json"},
        )
        assert resp.status_code in expected_statuses, resp.text


def test_login_with_corrupt_stored_password_hash_returns_401_not_500(client, db):
    user = User(
        username="corrupt-hash-user",
        password_hash="$2b$12$corrupt-not-a-real-bcrypt-hash",
        display_name="Corrupt Hash",
        is_active=True,
    )
    db.add(user)
    db.commit()

    raw = _raw_client(client)
    resp = raw.post(
        "/api/auth/login",
        json={"username": user.username, "password": "any-password-here"},
    )
    assert resp.status_code == 401
    assert verify_password("abc\x00def", user.password_hash) is False
    assert verify_password("x" * 100, user.password_hash) is False
    assert verify_password("\ud800", user.password_hash) is False
    assert verify_password_and_update("abc\x00def", user.password_hash) == (False, None)
    assert verify_password_and_update("x" * 100, user.password_hash) == (False, None)
    assert verify_password_and_update("\ud800", user.password_hash) == (False, None)


@pytest.mark.parametrize(
    "bad_password",
    [
        "abcdefghijkl\x00mnop",
        "abcdefghijkl\ud800mnop",
        "a" * 73,
    ],
)
def test_register_and_hash_password_reject_nul_surrogate_and_overlong(
    client,
    db,
    monkeypatch,
    bad_password,
):
    monkeypatch.setattr(settings, "allow_self_registration", True)
    raw = _raw_client(client)

    resp = raw.post(
        "/api/auth/register",
        content=json.dumps({"username": "bad-reg-user", "password": bad_password}).encode(),
        headers={"content-type": "application/json"},
    )
    assert resp.status_code == 422, resp.text

    with pytest.raises(ValidationError):
        hash_password(bad_password)


def test_non_ascii_csrf_header_returns_403_not_500(client, db):
    user = _make_user(db, "csrf-nonascii-user", password="correct-horse-battery")
    db.commit()
    raw = _raw_client(client)

    login_resp = raw.post(
        "/api/auth/login",
        json={"username": user.username, "password": "correct-horse-battery"},
    )
    assert login_resp.status_code == 200

    resp = raw.post(
        "/api/workspaces",
        json={"name": "Blocked Team"},
        headers={"X-CSRF-Token": "é".encode("latin-1")},
    )
    assert resp.status_code == 403, resp.text


# ---------------------------------------------------------------------------
# Item 2: Cancel removed member's / deactivated user's queued scoring runs
# ---------------------------------------------------------------------------


def test_removed_member_queued_feedback_run_is_cancelled(client, db, scope):  # noqa: F811
    admin = _make_user(db, "scoring-offboard-admin")
    db.add(
        WorkspaceMember(
            workspace_id=scope.project.workspace_id,
            user_id=admin.id,
            role="admin",
        )
    )
    db.commit()

    run = predictions.create_prediction_run(
        db,
        scope.project.id,
        draft(scope),
        scope.actor,
    )
    request_feedback_run_materialization(
        db,
        project_id=scope.project.id,
        feedback_run_id=run.id,
        actor=scope.actor,
    )

    resp = client.delete(
        f"/api/workspaces/{scope.project.workspace_id}/members/{scope.actor.id}",
        headers=_headers(admin),
    )
    assert resp.status_code == 204

    db.expire_all()
    refreshed = db.get(workflow_models.FeedbackRun, run.id)
    assert refreshed.status == "failed"
    assert refreshed.failure_code == "owner_removed"
    assert refreshed.completed_at is not None

    event = (
        db.query(AdminAuditEvent)
        .filter(
            AdminAuditEvent.event_type == "workspace.member_removed",
            AdminAuditEvent.target_user_id == scope.actor.id,
        )
        .one()
    )
    assert event.details["cancelled_feedback_run_count"] == 1

    out = execute_feedback_scoring_run(
        db,
        scope.storage,
        feedback_run_id=run.id,
        model_loader=lambda _: FakeProbabilityModel(),
    )
    assert out.status == "failed"


def test_deactivated_user_queued_feedback_run_is_cancelled(client, db, scope):  # noqa: F811
    admin = _create_admin(db, "scoring-deactivate-admin")
    db.commit()

    run = predictions.create_prediction_run(
        db,
        scope.project.id,
        draft(scope),
        scope.actor,
    )
    request_feedback_run_materialization(
        db,
        project_id=scope.project.id,
        feedback_run_id=run.id,
        actor=scope.actor,
    )

    resp = client.patch(
        f"/api/admin/users/{scope.actor.id}/status",
        headers=_headers(admin),
        json={"is_active": False},
    )
    assert resp.status_code == 200

    db.expire_all()
    refreshed = db.get(workflow_models.FeedbackRun, run.id)
    assert refreshed.status == "failed"
    assert refreshed.failure_code == "owner_deactivated"
    assert refreshed.completed_at is not None

    event = (
        db.query(AdminAuditEvent)
        .filter(
            AdminAuditEvent.event_type == "account.deactivated",
            AdminAuditEvent.target_user_id == scope.actor.id,
        )
        .one()
    )
    assert event.details["cancelled_feedback_run_count"] == 1

    out = execute_feedback_scoring_run(
        db,
        scope.storage,
        feedback_run_id=run.id,
        model_loader=lambda _: FakeProbabilityModel(),
    )
    assert out.status == "failed"


# ---------------------------------------------------------------------------
# Item 3: Missing audit events
# ---------------------------------------------------------------------------


def test_self_registration_team_workspace_and_capability_updates_are_audited(
    client,
    db,
    monkeypatch,
):
    monkeypatch.setattr(settings, "allow_self_registration", True)
    raw = _raw_client(client)

    reg = raw.post(
        "/api/auth/register",
        json={"username": "audited-reg-user", "password": "correct-horse-battery"},
    )
    assert reg.status_code == 200
    csrf = raw.cookies.get("al_medlit_csrf")

    team = raw.post(
        "/api/workspaces",
        json={"name": "Audited Team"},
        headers={"X-CSRF-Token": csrf},
    )
    assert team.status_code == 200
    wid = team.json()["id"]

    cap = raw.patch(
        f"/api/workspaces/{wid}/capability",
        json={"preset": "full"},
        headers={"X-CSRF-Token": csrf},
    )
    assert cap.status_code == 200

    db.expire_all()
    user = db.query(User).filter(User.username == "audited-reg-user").one()
    events = db.query(AdminAuditEvent).order_by(AdminAuditEvent.id).all()
    by_type = {event.event_type: event for event in events}

    assert "account.self_registered" in by_type
    assert by_type["account.self_registered"].actor_user_id == user.id
    assert by_type["account.self_registered"].target_user_id == user.id

    assert "workspace.team_created" in by_type
    assert by_type["workspace.team_created"].actor_user_id == user.id
    assert by_type["workspace.team_created"].workspace_id == wid

    assert "workspace.capability_updated" in by_type
    assert by_type["workspace.capability_updated"].actor_user_id == user.id
    assert by_type["workspace.capability_updated"].workspace_id == wid
    assert by_type["workspace.capability_updated"].details["preset"] == "full"


def test_bootstrap_admin_audits_creation_and_reactivation(client, db, monkeypatch):
    monkeypatch.setattr(settings, "bootstrap_admin_username", "audited-bootstrap-root")
    monkeypatch.setattr(settings, "bootstrap_admin_password", "a-Strong-unique-pw-1")

    admin = bootstrap_admin(db)
    db.expire_all()
    created_events = (
        db.query(AdminAuditEvent)
        .filter(
            AdminAuditEvent.event_type == "account.bootstrap_created",
            AdminAuditEvent.target_user_id == admin.id,
        )
        .all()
    )
    assert len(created_events) == 1

    # Idempotent re-run while active with unchanged password appends no new bootstrap events.
    before_noop = db.query(AdminAuditEvent).count()
    bootstrap_admin(db)
    db.expire_all()
    assert db.query(AdminAuditEvent).count() == before_noop

    other_admin = _create_admin(db, "second-bootstrap-admin")
    db.commit()
    deactivate = client.patch(
        f"/api/admin/users/{admin.id}/status",
        headers=_headers(other_admin),
        json={"is_active": False},
    )
    assert deactivate.status_code == 200

    reactivated = bootstrap_admin(db)
    assert reactivated.is_active is True
    db.expire_all()
    reactivated_events = (
        db.query(AdminAuditEvent)
        .filter(
            AdminAuditEvent.event_type == "account.bootstrap_reactivated",
            AdminAuditEvent.target_user_id == admin.id,
        )
        .all()
    )
    assert len(reactivated_events) == 1

    # Demoting the bootstrap admin's Default workspace role and re-running bootstrap_admin
    # restores admin role and emits an audit event.
    default_ws = workspace_service.ensure_default_workspace(db)
    membership = workspace_service.get_member(db, default_ws.id, admin.id)
    assert membership is not None
    membership.role = "annotator"
    db.commit()

    bootstrap_admin(db)
    db.expire_all()
    restored_member = workspace_service.get_member(db, default_ws.id, admin.id)
    assert restored_member is not None and restored_member.role == "admin"
    restored_events = (
        db.query(AdminAuditEvent)
        .filter(
            AdminAuditEvent.event_type == "account.bootstrap_admin_restored",
            AdminAuditEvent.target_user_id == admin.id,
        )
        .all()
    )
    assert len(restored_events) == 1
    assert restored_events[0].workspace_id == default_ws.id
    assert restored_events[0].details["previous_role"] == "annotator"

    # A non-superuser account with the bootstrap username is refused rather than escalated.
    db.query(User).filter(User.id == admin.id).update({User.is_superuser: False})
    db.commit()
    with pytest.raises(RuntimeError, match="existing non-superuser account"):
        bootstrap_admin(db)


# ---------------------------------------------------------------------------
# Item 4: Refuse published dev & weak JWT secrets in lab profile
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "weak_secret",
    [
        "local-dev-jwt-secret-not-for-production-0123456789",
        "a" * 32,
        "change-me" * 4,
        "changeme-0123456789abcdef0123456789",
    ],
)
def test_lab_profile_rejects_published_dev_and_weak_jwt_secrets(weak_secret, monkeypatch):
    monkeypatch.delenv("MINIO_ROOT_PASSWORD", raising=False)
    configured = Settings(
        jwt_secret=weak_secret,
        deployment_profile="lab",
        storage_secret_key="k3y-Unique-Strong-Value-1",
        database_url="postgresql+psycopg2://u:k3y-Unique-Strong-Value-1@db/x",
        auth_cookie_secure=True,
    )
    with pytest.raises(RuntimeError, match="AL_MEDLIT_JWT_SECRET"):
        configured.validate_runtime_secrets()
    with pytest.raises(RuntimeError, match="AL_MEDLIT_JWT_SECRET"):
        configured.validate_deployment_secrets()


def test_laptop_allows_dev_secret_and_lab_accepts_strong_secret(monkeypatch):
    monkeypatch.delenv("MINIO_ROOT_PASSWORD", raising=False)
    laptop_settings = Settings(
        jwt_secret="local-dev-jwt-secret-not-for-production-0123456789",
        deployment_profile="laptop",
        storage_backend="local",
        database_url="sqlite:///./local.db",
    )
    laptop_settings.validate_runtime_secrets()

    lab_settings = Settings(
        jwt_secret="9f4c2e8a71b0d53e6a1c8b4f02d9e741c3b5a6d8e9f01234",
        deployment_profile="lab",
        storage_secret_key="k3y-Unique-Strong-Value-1",
        database_url="postgresql+psycopg2://u:k3y-Unique-Strong-Value-1@db/x",
        auth_cookie_secure=True,
    )
    lab_settings.validate_runtime_secrets()
    lab_settings.validate_deployment_secrets()


# ---------------------------------------------------------------------------
# Item 5: Refuse to delete a task that has annotations
# ---------------------------------------------------------------------------


def test_delete_project_task_with_annotations_returns_409(client, db):
    owner = _make_user(db, "task-del-owner")
    ws = workspace_service.create_team_workspace(db, owner, "Task Del Team")
    db.commit()
    headers = _headers(owner)

    project = client.post(
        "/api/projects",
        json={
            "name": "Annotated Task Project",
            "workspace_id": ws.id,
            "tasks": [
                {"annotation_type": "entity", "labels": [{"name": "Drug"}]},
                {"annotation_type": "doc_label", "labels": [{"name": "RCT"}]},
            ],
        },
        headers=headers,
    ).json()
    doc = client.post(
        "/api/documents",
        json={"project_id": project["id"], "title": "t", "text": "Aspirin works."},
        headers=headers,
    ).json()

    created_ann = client.post(
        "/api/annotations",
        json={
            "project_id": project["id"],
            "document_id": doc["id"],
            "annotation_type": "entity",
            "label": "Drug",
            "start_offset": 0,
            "end_offset": 7,
            "text_span": "Aspirin",
        },
        headers=headers,
    )
    assert created_ann.status_code == 200

    tasks_by_type = {task["annotation_type"]: task for task in project["tasks"]}
    blocked = client.delete(
        f"/api/projects/{project['id']}/tasks/{tasks_by_type['entity']['id']}",
        headers=headers,
    )
    assert blocked.status_code == 409
    assert "annotations" in blocked.json()["detail"].lower()

    # Unannotated task without assignments can still be deleted.
    allowed = client.delete(
        f"/api/projects/{project['id']}/tasks/{tasks_by_type['doc_label']['id']}",
        headers=headers,
    )
    assert allowed.status_code == 204


# ---------------------------------------------------------------------------
# Item 6: Consistent lock order when accepting invites with existing credentials
# ---------------------------------------------------------------------------


def test_accept_invite_existing_credentials_locks_users_in_ascending_id_order(
    client,
    db,
    monkeypatch,
):
    inviter = _make_user(db, "invite-lock-inviter", password="correct-horse-battery")
    invitee = _make_user(db, "invite-lock-invitee", password="correct-horse-battery")
    assert inviter.id < invitee.id
    ws = workspace_service.create_team_workspace(db, inviter, "Invite Lock Order Team")
    invite = workspace_service.create_invite(
        db,
        ws.id,
        created_by=inviter.id,
        role="annotator",
        expires_minutes=None,
    )
    db.commit()

    locked_entities: list[object] = []
    user_lock_statements: list[tuple[str, dict]] = []
    real_with_for_update = Query.with_for_update

    def track_with_for_update(query, *args, **kwargs):
        locked = real_with_for_update(query, *args, **kwargs)
        entity = query.column_descriptions[0].get("entity")
        locked_entities.append(entity)
        if entity is User:
            compiled = locked.statement.compile()
            user_lock_statements.append((str(compiled), dict(compiled.params)))
        return locked

    monkeypatch.setattr(Query, "with_for_update", track_with_for_update)

    raw = _raw_client(client)
    resp = raw.post(
        "/api/invites/accept",
        json={
            "token": invite.token,
            "username": invitee.username,
            "password": "correct-horse-battery",
            "create_account": False,
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["workspace_id"] == ws.id

    # First User lock must already lock both inviter.id and invitee.id in ORDER BY users.id
    # so User(invitee.id) is never locked alone before User(inviter.id).
    assert user_lock_statements, "expected User row locks during invite acceptance"
    first_sql, first_params = user_lock_statements[0]
    assert "ORDER BY users.id" in first_sql
    locked_ids: set[int] = set()
    for val in first_params.values():
        if isinstance(val, int):
            locked_ids.add(val)
        elif isinstance(val, (list, tuple, set)):
            locked_ids.update(v for v in val if isinstance(v, int))
    assert {inviter.id, invitee.id}.issubset(locked_ids)

    # Canonical order: all User locks precede Workspace -> WorkspaceInvite -> JoinRequest.
    ws_idx = locked_entities.index(Workspace)
    inv_idx = locked_entities.index(WorkspaceInvite)
    jr_idx = locked_entities.index(WorkspaceJoinRequest)
    assert all(entity is User for entity in locked_entities[:ws_idx])
    assert ws_idx < inv_idx < jr_idx


# ---------------------------------------------------------------------------
# Item 7: Relation-only assignments referencing gold entity endpoints
# ---------------------------------------------------------------------------


def test_relation_only_annotator_can_link_gold_entities_and_submit(client, db):
    fx = _create_assignment_fixture(db)
    carol = User(username="carol-rel-only", password_hash="x", is_active=True)
    db.add(carol)
    db.flush()
    workspace_service.add_member(db, fx.workspace_id, carol.id, role="annotator")
    assignment = project_service.create_task_assignment(
        db,
        fx.project_id,
        TaskAssignmentCreate(
            task_id=fx.relation_task_id,
            document_id=fx.shared_document_id,
            assignee_user_id=carol.id,
        ),
        assigned_by_user=db.get(User, fx.owner_user_id),
    )

    sample = db.get(Annotation, fx.alice_annotation_ids[0])
    gold_ids: list[int] = []
    for start, end in ((0, 5), (6, 10)):
        gold = Annotation(
            project_id=fx.project_id,
            document_id=fx.shared_document_id,
            annotation_type="entity",
            label="Drug",
            start_offset=start,
            end_offset=end,
            status="gold",
            source="human",
            structure_version_id=sample.structure_version_id,
            guideline_version_id=sample.guideline_version_id,
            annotator_user_id=fx.manager_user_id,
        )
        db.add(gold)
        db.flush()
        gold_ids.append(gold.id)
    db.commit()

    carol_headers = {"Authorization": f"Bearer {create_access_token(str(carol.id))}"}

    # Creating a relation between two gold entities succeeds.
    rel_resp = client.post(
        "/api/annotations",
        json={
            "project_id": fx.project_id,
            "document_id": fx.shared_document_id,
            "annotation_type": "relation",
            "label": "treats",
            "head_annotation_id": gold_ids[0],
            "tail_annotation_id": gold_ids[1],
        },
        headers=carol_headers,
    )
    assert rel_resp.status_code == 200, rel_resp.text

    # Submitting the relation-only assignment succeeds.
    submit_resp = client.post(
        f"/api/projects/{fx.project_id}/documents/{fx.shared_document_id}/submissions",
        json={"assignment_id": assignment.id},
        headers=carol_headers,
    )
    assert submit_resp.status_code in (200, 201), submit_resp.text

    # Creating an entity annotation without an entity assignment remains forbidden.
    ent_resp = client.post(
        "/api/annotations",
        json={
            "project_id": fx.project_id,
            "document_id": fx.shared_document_id,
            "annotation_type": "entity",
            "label": "Drug",
            "start_offset": 0,
            "end_offset": 5,
        },
        headers=carol_headers,
    )
    assert ent_resp.status_code == 403

    # Referencing another annotator's non-gold private entity stays 422.
    # Give carol a fresh open relation assignment or test before submission via a second user.
    dave = User(username="dave-rel-only", password_hash="x", is_active=True)
    db.add(dave)
    db.flush()
    workspace_service.add_member(db, fx.workspace_id, dave.id, role="annotator")
    project_service.create_task_assignment(
        db,
        fx.project_id,
        TaskAssignmentCreate(
            task_id=fx.relation_task_id,
            document_id=fx.shared_document_id,
            assignee_user_id=dave.id,
        ),
        assigned_by_user=db.get(User, fx.owner_user_id),
    )
    db.commit()
    dave_headers = {"Authorization": f"Bearer {create_access_token(str(dave.id))}"}
    private_ref = client.post(
        "/api/annotations",
        json={
            "project_id": fx.project_id,
            "document_id": fx.shared_document_id,
            "annotation_type": "relation",
            "label": "treats",
            "head_annotation_id": fx.alice_annotation_ids[0],
            "tail_annotation_id": gold_ids[1],
        },
        headers=dave_headers,
    )
    assert private_ref.status_code == 422


# ---------------------------------------------------------------------------
# Item 8: ensure_schema_ready compares Alembic revision against head
# ---------------------------------------------------------------------------


def test_ensure_schema_ready_checks_alembic_revision_against_head():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    try:
        # Tables created via metadata without alembic_version must fail.
        init_db(bind=engine)
        with pytest.raises(RuntimeError, match="alembic upgrade head"):
            ensure_schema_ready(bind=engine)

        # Stale revision in alembic_version must fail.
        with engine.begin() as conn:
            conn.execute(text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)"))
            conn.execute(text("INSERT INTO alembic_version (version_num) VALUES ('0001_stale')"))
        with pytest.raises(RuntimeError, match="alembic upgrade head"):
            ensure_schema_ready(bind=engine)

        # Updating alembic_version to the real head revision must succeed.
        backend_root = Path(__file__).resolve().parents[1]
        cfg = Config(str(backend_root / "alembic.ini"))
        cfg.set_main_option("script_location", str(backend_root / "migrations"))
        heads = ScriptDirectory.from_config(cfg).get_heads()
        assert heads
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM alembic_version"))
            for head in heads:
                conn.execute(
                    text("INSERT INTO alembic_version (version_num) VALUES (:rev)"),
                    {"rev": head},
                )
        ensure_schema_ready(bind=engine)
    finally:
        engine.dispose()


def _create_head_migrated_sqlite_engine():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(bind=engine)
    backend_root = Path(__file__).resolve().parents[1]
    cfg = Config(str(backend_root / "alembic.ini"))
    cfg.set_main_option("script_location", str(backend_root / "migrations"))
    heads = ScriptDirectory.from_config(cfg).get_heads()
    assert heads
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)"))
        for head in heads:
            conn.execute(
                text("INSERT INTO alembic_version (version_num) VALUES (:rev)"),
                {"rev": head},
            )
    return engine, backend_root


@pytest.mark.parametrize("cwd_kind", ["backend", "repo_root"])
def test_ensure_schema_ready_resolves_alembic_from_cwd_when_imported_from_site_packages(
    tmp_path,
    monkeypatch,
    cwd_kind,
):
    from al_medlit.core import database as database_module

    fake_db_file = tmp_path / "site-packages" / "al_medlit" / "core" / "database.py"
    fake_db_file.parent.mkdir(parents=True)
    fake_db_file.write_text("# fake installed wheel module\n")

    engine, backend_root = _create_head_migrated_sqlite_engine()
    try:
        monkeypatch.setattr(database_module, "__file__", str(fake_db_file))
        monkeypatch.chdir(backend_root if cwd_kind == "backend" else backend_root.parent)
        ensure_schema_ready(bind=engine)
    finally:
        engine.dispose()


def test_ensure_schema_ready_raises_clear_error_when_alembic_config_missing(
    tmp_path,
    monkeypatch,
):
    from al_medlit.core import database as database_module

    fake_db_file = tmp_path / "site-packages" / "al_medlit" / "core" / "database.py"
    fake_db_file.parent.mkdir(parents=True)
    fake_db_file.write_text("# fake installed wheel module\n")
    empty_cwd = tmp_path / "empty-workdir"
    empty_cwd.mkdir()

    engine, _backend_root = _create_head_migrated_sqlite_engine()
    try:
        monkeypatch.setattr(database_module, "__file__", str(fake_db_file))
        monkeypatch.chdir(empty_cwd)
        with pytest.raises(RuntimeError, match="alembic\\.ini"):
            ensure_schema_ready(bind=engine)
    finally:
        engine.dispose()
