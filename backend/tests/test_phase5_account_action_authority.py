"""Phase 5 regression tests for account action issuer authority and lock ordering."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.orm import Query

from al_medlit.administration import service as admin_service
from al_medlit.administration.models import AccountActionToken
from al_medlit.administration.schemas import AdminUserCreate
from al_medlit.auth import service as auth_service
from al_medlit.auth.models import User
from al_medlit.auth.security import create_access_token, hash_password
from al_medlit.core.exceptions import ForbiddenError


def _make_user(
    db,
    username: str,
    *,
    is_superuser: bool = False,
    is_active: bool = True,
    password: str = "correct-horse-battery",
) -> User:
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


def _headers(user: User) -> dict[str, str]:
    return {
        "Authorization": (
            f"Bearer {create_access_token(user.id, session_version=user.session_version)}"
        )
    }


def _token_from_action(action: dict) -> str:
    return action["url"].split("token=", 1)[1]


def _anonymous_client(client) -> TestClient:
    return TestClient(client._client.app, base_url="https://testserver")


def _issue_link(client, db, *, purpose: str, issuer: User, suffix: str) -> tuple[str, User]:
    if purpose == "password_reset":
        target = _make_user(db, f"target-reset-{suffix}", is_superuser=True)
        db.commit()
        resp = client.post(
            f"/api/admin/users/{target.id}/password-reset-link",
            headers=_headers(issuer),
        )
        assert resp.status_code == 200, resp.text
        return _token_from_action(resp.json()), target

    resp = client.post(
        "/api/admin/users",
        headers=_headers(issuer),
        json={
            "username": f"target-activate-{suffix}",
            "display_name": "Pending User",
            "email": f"pending-{suffix}@example.test",
        },
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    target = db.get(User, body["user"]["id"])
    assert target is not None
    return _token_from_action(body["action"]), target


@pytest.mark.parametrize("purpose", ["password_reset", "activation"])
@pytest.mark.parametrize("revocation", ["deactivated", "demoted", "deleted"])
def test_account_action_rejected_after_issuer_loses_authority(
    client,
    db,
    purpose: str,
    revocation: str,
):
    issuer = _make_user(db, f"issuer-{purpose}-{revocation}", is_superuser=True)
    peer_admin = _make_user(db, f"peer-{purpose}-{revocation}", is_superuser=True)
    db.commit()

    token, target = _issue_link(
        client, db, purpose=purpose, issuer=issuer, suffix=f"{purpose}-{revocation}"
    )

    if revocation == "deactivated":
        status_resp = client.patch(
            f"/api/admin/users/{issuer.id}/status",
            headers=_headers(peer_admin),
            json={"is_active": False},
        )
        assert status_resp.status_code == 200, status_resp.text
    elif revocation == "demoted":
        # Update directly without synchronizing session identity map to verify populate_existing().
        db.query(User).filter(User.id == issuer.id).update(
            {User.is_superuser: False},
            synchronize_session=False,
        )
        db.commit()
    else:
        db.commit()
        with db.get_bind().connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            conn.exec_driver_sql("PRAGMA foreign_keys = OFF")
            try:
                conn.execute(text("DELETE FROM users WHERE id = :uid"), {"uid": issuer.id})
            finally:
                conn.exec_driver_sql("PRAGMA foreign_keys = ON")
        db.expire_all()

    anon = _anonymous_client(client)

    preview_get = anon.get(f"/api/account-actions/{token}")
    assert preview_get.status_code == 403, preview_get.text

    preview_post = anon.post("/api/account-actions/preview", json={"token": token})
    assert preview_post.status_code == 403, preview_post.text

    complete_post = anon.post(
        "/api/account-actions/complete",
        json={"token": token, "password": "attacker-chosen-password"},
    )
    assert complete_post.status_code == 403, complete_post.text

    complete_legacy = anon.post(
        f"/api/account-actions/{token}",
        json={"password": "attacker-chosen-password"},
    )
    assert complete_legacy.status_code == 403, complete_legacy.text

    # No session minted, no password mutated, and token was not consumed.
    assert anon.get("/api/admin/users").status_code == 401
    db.expire_all()
    refreshed_target = db.get(User, target.id)
    assert refreshed_target is not None
    if purpose == "password_reset":
        assert (
            auth_service.authenticate_user(db, refreshed_target.username, "correct-horse-battery")
            is not None
        )
        assert (
            auth_service.authenticate_user(
                db, refreshed_target.username, "attacker-chosen-password"
            )
            is None
        )
    else:
        assert refreshed_target.is_active is False
        assert (
            auth_service.authenticate_user(
                db, refreshed_target.username, "attacker-chosen-password"
            )
            is None
        )

    stored = db.query(AccountActionToken).filter_by(user_id=target.id).one()
    assert stored.consumed_at is None


def test_account_action_with_no_issuer_remains_valid_for_system_links(db, monkeypatch):
    admin = _make_user(db, "sys-link-admin", is_superuser=True)
    target = _make_user(db, "sys-link-target", password="initial-secure-password")
    db.commit()

    link = admin_service.issue_password_reset_link(
        db, actor_user_id=admin.id, user_id=target.id
    )
    db.commit()
    token = _token_from_action(link.model_dump(mode="json"))

    # Direct check: a system/bootstrap token with created_by=None is permitted.
    admin_service._require_account_action_creator_authority(
        db, SimpleNamespace(created_by=None)  # type: ignore[arg-type]
    )

    # Simulate a system/bootstrap link (created_by=None) through preview and complete.
    stored = db.query(AccountActionToken).filter_by(user_id=target.id).one()
    real_valid = admin_service._valid_account_action

    def system_action_wrapper(session, raw_token, *, for_update):
        action = real_valid(session, raw_token, for_update=for_update)
        return SimpleNamespace(
            id=action.id,
            user_id=action.user_id,
            purpose=action.purpose,
            created_by=None,
            expires_at=action.expires_at,
            consumed_at=action.consumed_at,
            revoked_at=action.revoked_at,
        )

    monkeypatch.setattr(admin_service, "_valid_account_action", system_action_wrapper)

    preview = admin_service.preview_account_action(db, token)
    assert preview.username == target.username
    assert preview.purpose == "password_reset"

    # Even if the original admin is deactivated, a system link (created_by=None) works.
    db.query(User).filter(User.id == admin.id).update(
        {User.is_active: False}, synchronize_session=False
    )
    completed = admin_service.complete_account_action(
        db, token=token, password="system-reset-password"
    )
    db.commit()
    assert completed.user_id == target.id
    assert stored.user_id == target.id
    assert (
        auth_service.authenticate_user(db, target.username, "system-reset-password")
        is not None
    )


def test_complete_account_action_locks_target_and_issuer_in_ascending_user_id_order(
    db, monkeypatch
):
    # Case 1: target.id < issuer.id (reverse creation order vs lock order)
    lower_target = _make_user(db, "lock-lower-target", password="old-secure-password")
    higher_issuer = _make_user(db, "lock-higher-issuer", is_superuser=True)
    db.commit()
    assert lower_target.id < higher_issuer.id

    link = admin_service.issue_password_reset_link(
        db, actor_user_id=higher_issuer.id, user_id=lower_target.id
    )
    db.commit()
    token = _token_from_action(link.model_dump(mode="json"))

    user_queries: list[str] = []
    locked_entities: list[object] = []
    real_with_for_update = Query.with_for_update

    def track_with_for_update(query, *args, **kwargs):
        locked = real_with_for_update(query, *args, **kwargs)
        entity = query.column_descriptions[0].get("entity")
        locked_entities.append(entity)
        if entity is User:
            user_queries.append(str(locked.statement))
        return locked

    monkeypatch.setattr(Query, "with_for_update", track_with_for_update)

    result = admin_service.complete_account_action(
        db, token=token, password="new-secure-password-1"
    )
    db.commit()
    assert result.user_id == lower_target.id
    assert locked_entities[:2] == [User, AccountActionToken]
    assert len(user_queries) == 1
    assert "ORDER BY users.id" in user_queries[0]
    assert "users.id IN" in user_queries[0]

    # Case 2: issuer.id < target.id and issuer deactivated via stale-session update
    created = admin_service.create_inactive_user(
        db,
        actor_user_id=higher_issuer.id,
        data=AdminUserCreate(username="lock-higher-target"),
    )
    db.commit()
    assert higher_issuer.id < created.user.id
    second_token = _token_from_action(created.action.model_dump(mode="json"))

    # Keep higher_issuer cached as active in session while deactivating in DB.
    assert higher_issuer.is_active is True
    db.query(User).filter(User.id == higher_issuer.id).update(
        {User.is_active: False}, synchronize_session=False
    )

    user_queries.clear()
    locked_entities.clear()
    with pytest.raises(ForbiddenError, match="no longer authorized"):
        admin_service.complete_account_action(
            db, token=second_token, password="should-not-succeed"
        )
    assert locked_entities[:2] == [User, AccountActionToken]
    assert len(user_queries) == 1
    assert "ORDER BY users.id" in user_queries[0]
    assert "users.id IN" in user_queries[0]


def test_active_superuser_issuer_links_continue_to_work(client, db):
    issuer = _make_user(db, "healthy-issuer", is_superuser=True)
    db.commit()

    token, target = _issue_link(
        client, db, purpose="password_reset", issuer=issuer, suffix="healthy"
    )
    anon = _anonymous_client(client)

    preview = anon.get(f"/api/account-actions/{token}")
    assert preview.status_code == 200, preview.text
    assert preview.json()["username"] == target.username
    assert preview.json()["expires_at"]
    expires_at = datetime.fromisoformat(preview.json()["expires_at"])
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    assert expires_at > datetime.now(UTC) - timedelta(seconds=5)

    complete = anon.post(
        "/api/account-actions/complete",
        json={"token": token, "password": "brand-new-secure-password"},
    )
    assert complete.status_code == 200, complete.text
    assert complete.json()["completed"] is True
    assert complete.json()["authenticated"] is True
