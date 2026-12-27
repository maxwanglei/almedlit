"""Login auditing, per-account backoff, and administrative read auditing.

These cover the controls that make a credential-stuffing run visible and
bounded, plus the audit trail over the two superuser reads that expose the
cross-workspace user directory.
"""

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
            "Bearer " + create_access_token(user.id, session_version=user.session_version)
        )
    }


def _events(db, event_type: str):
    from al_medlit.administration.models import AdminAuditEvent

    return (
        db.query(AdminAuditEvent)
        .filter(AdminAuditEvent.event_type == event_type)
        .order_by(AdminAuditEvent.id)
        .all()
    )


def _login(client, username: str, password: str):
    return client.post(
        "/api/auth/login",
        json={"username": username, "password": password},
        headers={"Authorization": ""},
    )


def _open_invite(db):
    from al_medlit.workspace import service

    owner = _make_user(db, "invite-owner")
    workspace = service.create_team_workspace(db, owner, "Login audit team")
    invite = service.create_invite(
        db,
        workspace.id,
        created_by=owner.id,
        role="annotator",
        expires_minutes=60,
    )
    db.commit()
    return invite


def _invite_login(client, token: str, username: str, password: str):
    return client.post(
        f"/api/invites/{token}/accept",
        json={"username": username, "password": password, "create_account": False},
        headers={"Authorization": ""},
    )


@pytest.mark.parametrize("account", ["active", "inactive", "unknown"])
def test_invite_login_failures_are_persisted_without_consuming_invite(client, db, account):
    user = None
    if account != "unknown":
        user = _make_user(db, "invite-target", is_active=account == "active")
    invite = _open_invite(db)

    response = _invite_login(client, invite.token, "invite-target", "incorrect")

    assert response.status_code == 401
    events = _events(db, "auth.login_failed")
    assert len(events) == 1
    assert events[0].target_user_id == (user.id if user is not None else None)
    assert events[0].details["reason"] == {
        "active": "bad_password",
        "inactive": "inactive_account",
        "unknown": "unknown_user",
    }[account]
    db.refresh(invite)
    assert invite.accepted_at is None


@pytest.mark.parametrize("first_endpoint", ["login", "invite"])
def test_invite_and_regular_login_share_the_failure_threshold(
    client, db, monkeypatch, first_endpoint
):
    from al_medlit.core.config import settings

    monkeypatch.setattr(settings, "login_failure_threshold", 2)
    _make_user(db, "shared-login-target")
    invite = _open_invite(db)

    def login(password):
        return _login(client, "shared-login-target", password)

    def invite_login(password):
        return _invite_login(client, invite.token, "shared-login-target", password)

    first, second = (login, invite_login) if first_endpoint == "login" else (invite_login, login)

    assert first("incorrect").status_code == 401
    assert second("incorrect").status_code == 401
    assert login("incorrect").status_code == 429
    assert invite_login("incorrect").status_code == 429
    assert len(_events(db, "auth.login_failed")) == 2
    db.refresh(invite)
    assert invite.accepted_at is None
    assert login("a-secure-password").status_code == 200
    assert invite_login("a-secure-password").status_code == 200


def test_successful_invite_login_audits_and_clears_the_failure_streak(
    client, db, monkeypatch
):
    from al_medlit.core.config import settings

    monkeypatch.setattr(settings, "login_failure_threshold", 2)
    user = _make_user(db, "invite-success")
    invite = _open_invite(db)
    assert _login(client, user.username, "incorrect").status_code == 401

    accepted = _invite_login(client, invite.token, user.username, "a-secure-password")

    assert accepted.status_code == 200
    events = _events(db, "auth.login_succeeded")
    assert len(events) == 1
    assert events[0].actor_user_id == events[0].target_user_id == user.id
    db.refresh(user)
    assert user.last_login_at is not None
    assert _login(client, user.username, "incorrect").status_code == 401
    assert _login(client, user.username, "a-secure-password").status_code == 200


def test_rejected_invite_acceptance_rolls_back_login_success_and_hash_upgrade(
    client, db, monkeypatch
):
    from passlib.context import CryptContext

    from al_medlit.core.exceptions import ConflictError
    from al_medlit.workspace import service

    user = _make_user(db, "invite-race")
    original_hash = CryptContext(schemes=["pbkdf2_sha256"]).hash("a-secure-password")
    user.password_hash = original_hash
    invite = _open_invite(db)

    def reject_acceptance(*_args):
        raise ConflictError("Invite was revoked before acceptance")

    monkeypatch.setattr(service, "accept_invite", reject_acceptance)
    response = _invite_login(client, invite.token, user.username, "a-secure-password")

    assert response.status_code == 409
    assert not response.cookies
    assert _events(db, "auth.login_succeeded") == []
    db.refresh(user)
    db.refresh(invite)
    assert user.password_hash == original_hash
    assert user.last_login_at is None
    assert invite.accepted_at is None


def test_unknown_account_login_still_verifies_a_password_hash(db, monkeypatch):
    """The unknown-account path must not short-circuit ahead of bcrypt.

    Wall-clock timing is too flaky to assert on, so this pins the behaviour that
    produces the equal timing: a hash comparison happens either way.
    """
    from al_medlit.auth import service

    calls = []
    real_verify = service.verify_password

    def counting_verify(password, password_hash):
        calls.append(password_hash)
        return real_verify(password, password_hash)

    monkeypatch.setattr(service, "verify_password", counting_verify)

    assert service.authenticate_user(db, "no-such-account", "whatever") is None
    assert len(calls) == 1
    assert calls[0].startswith("$")


def test_inactive_account_login_also_verifies_a_password_hash(db, monkeypatch):
    from al_medlit.auth import service

    _make_user(db, "dormant", is_active=False)
    db.commit()

    calls = []
    monkeypatch.setattr(
        service,
        "verify_password",
        lambda password, password_hash: calls.append(password_hash) or False,
    )

    assert service.authenticate_user(db, "dormant", "a-secure-password") is None
    assert len(calls) == 1


def test_failed_login_on_real_account_is_audited(client, db):
    user = _make_user(db, "target-account")
    db.commit()

    assert _login(client, "target-account", "wrong-password").status_code == 401

    events = _events(db, "auth.login_failed")
    assert len(events) == 1
    event = events[0]
    assert event.target_user_id == user.id
    # The attempt is unauthenticated, so nobody is named as the actor.
    assert event.actor_user_id is None
    assert event.details["reason"] == "bad_password"
    assert event.details["username"] == "target-account"


def test_failed_login_on_unknown_account_records_only_a_fingerprint(client, db):
    # A password mistyped into the username box must not be retained verbatim.
    assert _login(client, "hunter2-not-a-user", "whatever").status_code == 401

    events = _events(db, "auth.login_failed")
    assert len(events) == 1
    assert events[0].target_user_id is None
    assert events[0].details["reason"] == "unknown_user"
    assert "username" not in events[0].details
    assert len(events[0].details["username_fingerprint"]) == 16


def test_failed_login_on_inactive_account_records_that_reason(client, db):
    _make_user(db, "suspended-account", is_active=False)
    db.commit()

    assert _login(client, "suspended-account", "a-secure-password").status_code == 401

    events = _events(db, "auth.login_failed")
    assert len(events) == 1
    assert events[0].details["reason"] == "inactive_account"


def test_successful_login_is_audited(client, db):
    user = _make_user(db, "good-login", is_superuser=True)
    db.commit()

    assert _login(client, "good-login", "a-secure-password").status_code == 200

    events = _events(db, "auth.login_succeeded")
    assert len(events) == 1
    assert events[0].actor_user_id == user.id
    assert events[0].details["is_superuser"] is True


def test_repeated_failures_throttle_the_account_then_lapse_after_the_window(
    client, db, monkeypatch
):
    from al_medlit.core.config import settings

    monkeypatch.setattr(settings, "login_failure_threshold", 3)
    _make_user(db, "stuffed-account")
    db.commit()

    for _ in range(3):
        assert _login(client, "stuffed-account", "wrong-password").status_code == 401

    throttled = _login(client, "stuffed-account", "wrong-password")
    assert throttled.status_code == 429
    # The backoff is a window, never a sticky lockout: an operator must not be
    # lockable out of their own instance by a stranger.
    monkeypatch.setattr(settings, "login_failure_window_minutes", 0)
    assert _login(client, "stuffed-account", "wrong-password").status_code == 401
    assert _login(client, "stuffed-account", "a-secure-password").status_code == 200


def test_successful_login_clears_the_failure_streak(client, db, monkeypatch):
    from al_medlit.core.config import settings

    monkeypatch.setattr(settings, "login_failure_threshold", 3)
    _make_user(db, "recovering-account")
    db.commit()

    for _ in range(2):
        assert _login(client, "recovering-account", "wrong-password").status_code == 401
    assert _login(client, "recovering-account", "a-secure-password").status_code == 200

    # Two more failures would have tripped the old streak; the success retired it.
    for _ in range(2):
        assert _login(client, "recovering-account", "wrong-password").status_code == 401
    assert _login(client, "recovering-account", "a-secure-password").status_code == 200


def test_throttle_can_be_disabled(client, db, monkeypatch):
    from al_medlit.core.config import settings

    monkeypatch.setattr(settings, "login_failure_threshold", 0)
    _make_user(db, "unthrottled-account")
    db.commit()

    for _ in range(4):
        assert _login(client, "unthrottled-account", "wrong-password").status_code == 401
    assert _login(client, "unthrottled-account", "wrong-password").status_code == 401


def test_unknown_usernames_share_the_failure_backoff(client, db, monkeypatch):
    from al_medlit.core.config import settings

    monkeypatch.setattr(settings, "login_failure_threshold", 2)

    statuses = [_login(client, "ghost-account", "whatever").status_code for _ in range(4)]
    assert statuses == [401, 401, 429, 429]


def test_workspace_scoped_user_listing_is_audited(client, db):
    from al_medlit.workspace import service as workspace_service

    admin = _make_user(db, "audit-admin", is_superuser=True)
    member = _make_user(db, "audit-member")
    workspace = workspace_service.create_team_workspace(db, member, "Audited Team")
    db.commit()

    response = client.get(
        f"/api/admin/users?workspace_id={workspace.id}",
        headers=_headers(admin),
    )
    assert response.status_code == 200

    events = _events(db, "directory.users_listed")
    assert len(events) == 1
    assert events[0].actor_user_id == admin.id
    assert events[0].workspace_id == workspace.id
    assert events[0].details["returned"] == response.json()["total"]


def test_user_detail_read_is_audited(client, db):
    admin = _make_user(db, "detail-admin", is_superuser=True)
    subject = _make_user(db, "detail-subject")
    db.commit()

    response = client.get(f"/api/admin/users/{subject.id}", headers=_headers(admin))
    assert response.status_code == 200

    events = _events(db, "directory.user_viewed")
    assert len(events) == 1
    assert events[0].actor_user_id == admin.id
    assert events[0].target_user_id == subject.id


def test_status_mutation_does_not_emit_a_directory_read_event(client, db):
    """A status change renders the detail payload but is not a directory read."""
    admin = _make_user(db, "mutating-admin", is_superuser=True)
    subject = _make_user(db, "mutated-subject")
    db.commit()

    response = client.patch(
        f"/api/admin/users/{subject.id}/status",
        json={"is_active": False},
        headers=_headers(admin),
    )
    assert response.status_code == 200

    assert _events(db, "directory.user_viewed") == []
    assert len(_events(db, "account.deactivated")) == 1


@pytest.mark.parametrize(
    "event_type",
    ["auth.login_failed", "auth.login_succeeded", "auth.login_throttled"],
)
def test_login_audit_events_are_append_only(client, db, monkeypatch, event_type):
    from al_medlit.core.config import settings

    monkeypatch.setattr(settings, "login_failure_threshold", 1)
    _make_user(db, "immutable-audit")
    db.commit()
    assert _login(client, "immutable-audit", "wrong-password").status_code == 401
    assert _login(client, "immutable-audit", "wrong-password").status_code == 429
    assert _login(client, "immutable-audit", "a-secure-password").status_code == 200

    event = _events(db, event_type)[0]
    event.details = {"tampered": True}
    with pytest.raises(ValueError, match="append-only"):
        db.flush()
    db.rollback()


def test_invite_login_rejects_an_oversized_password_with_422(client, db):
    invite = _open_invite(db)

    response = _invite_login(client, invite.token, "invite-target", "p" * 257)

    assert response.status_code == 422
    assert _events(db, "auth.login_failed") == []


@pytest.mark.parametrize(
    ("username", "password"),
    [
        ("u" * 256, "valid-password"),
        ("valid-user", "p" * 257),
    ],
)
def test_login_request_rejects_oversized_fields_with_422(client, db, username, password):
    response = _login(client, username, password)
    assert response.status_code == 422
    assert _events(db, "auth.login_failed") == []


def test_login_request_accepts_maximum_length_fields(client):
    response = _login(client, "u" * 255, "p" * 256)
    assert response.status_code == 401


@pytest.mark.parametrize("known", [True, False])
def test_throttled_login_streak_emits_one_audit_event_with_subject_fingerprint(
    client, db, monkeypatch, known
):
    from al_medlit.auth.service import _username_fingerprint
    from al_medlit.core.config import settings

    monkeypatch.setattr(settings, "login_failure_threshold", 2)
    username = "throttle-audited" if known else "ghost-throttle-audited"
    user = _make_user(db, username) if known else None
    db.commit()

    assert _login(client, username, "wrong-1").status_code == 401
    assert _login(client, username, "wrong-2").status_code == 401
    assert _login(client, username, "wrong-3").status_code == 429
    assert _login(client, username, "wrong-4").status_code == 429

    expected_fp = _username_fingerprint(username)
    failed = _events(db, "auth.login_failed")
    throttled = _events(db, "auth.login_throttled")
    assert len(failed) == 2
    assert len(throttled) == 1
    for row in failed + throttled:
        assert row.actor_user_id is None
        assert row.target_user_id == (user.id if known else None)
        assert row.subject_fingerprint == expected_fp
        assert row.details["username_fingerprint"] == expected_fp
        if known:
            assert row.details["username"] == username
        else:
            assert "username" not in row.details

    if known:
        assert _login(client, username, "a-secure-password").status_code == 200
        succeeded = _events(db, "auth.login_succeeded")
        assert len(succeeded) == 1
        assert succeeded[0].subject_fingerprint == expected_fp

        # A later streak is a separate incident and leaves its own marker.
        statuses = [_login(client, username, "wrong").status_code for _ in range(4)]
        assert statuses == [401, 401, 429, 429]
        assert len(_events(db, "auth.login_throttled")) == 2


def test_recent_login_failure_count_uses_indexed_subject_fingerprint(db, monkeypatch):
    from datetime import UTC, datetime, timedelta

    from al_medlit.administration.models import AdminAuditEvent
    from al_medlit.auth import service
    from al_medlit.core.config import settings

    monkeypatch.setattr(settings, "login_failure_threshold", 3)
    _make_user(db, "indexed-lookup")
    db.commit()

    # Record events without JSON details["username_fingerprint"] or target_user_id
    # to confirm both failure-count and last-success queries filter on indexed
    # AdminAuditEvent.subject_fingerprint rather than scanning JSON details.
    fp = service._username_fingerprint("indexed-lookup")
    now = datetime.now(UTC)
    db.add(
        AdminAuditEvent(
            event_type=service.LOGIN_FAILED_EVENT,
            actor_user_id=None,
            target_user_id=None,
            subject_fingerprint=fp,
            details={"reason": "bad_password"},
            created_at=now - timedelta(seconds=2),
        )
    )
    db.commit()

    assert service._recent_login_failure_count(db, "indexed-lookup") == 1

    db.add(
        AdminAuditEvent(
            event_type=service.LOGIN_SUCCEEDED_EVENT,
            actor_user_id=None,
            target_user_id=None,
            subject_fingerprint=fp,
            details={},
            created_at=now - timedelta(seconds=1),
        )
    )
    db.commit()

    assert service._recent_login_failure_count(db, "indexed-lookup") == 0


@pytest.mark.parametrize(
    ("raw_path", "expected_path"),
    [
        (
            "/api/workspaces/by-code/SECRET/join-requests",
            "/api/workspaces/by-code/[redacted]/join-requests",
        ),
        (
            "/api/workspaces/by-code/SECRET/join-requests/",
            "/api/workspaces/by-code/[redacted]/join-requests/",
        ),
        (
            "/api/workspaces/by-code/SECRET/join-requests?source=ui",
            "/api/workspaces/by-code/[redacted]/join-requests?source=ui",
        ),
        (
            "/api/workspaces/by-code/SECRET",
            "/api/workspaces/by-code/[redacted]",
        ),
        (
            "/api/workspaces/by-code/SECRET?check=1",
            "/api/workspaces/by-code/[redacted]?check=1",
        ),
        (
            "/api/workspaces/42/join-requests",
            "/api/workspaces/42/join-requests",
        ),
    ],
)
def test_access_log_filter_redacts_workspace_join_code(raw_path: str, expected_path: str):
    import logging

    from al_medlit.auth.logging import ActionTokenAccessFilter

    record = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        "",
        0,
        '%s - "%s %s HTTP/%s" %s',
        ("127.0.0.1:1234", "POST", raw_path, "1.1", 200),
        None,
    )
    assert ActionTokenAccessFilter().filter(record)
    assert record.args[2] == expected_path
    if "SECRET" in raw_path:
        assert "SECRET" not in record.getMessage()
