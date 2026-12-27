"""The login identity lock covers failure accounting, never password hashing."""

import hashlib
from types import SimpleNamespace

import pytest

from al_medlit.auth import service
from al_medlit.core.exceptions import UnauthorizedError


@pytest.mark.parametrize("account", ["known_valid", "known_invalid", "unknown"])
def test_postgres_login_locks_normalized_identity_after_verifying(monkeypatch, account):
    events = []

    class Session:
        def get_bind(self):
            return SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))

        def execute(self, statement, parameters):
            events.append(("sql", str(statement), parameters))

        def commit(self):
            events.append(("commit",))

        def rollback(self):
            events.append(("rollback",))

        def flush(self):
            events.append(("flush",))

    def verify(db, username, password):
        events.append(("verify", username))
        return SimpleNamespace(id=1) if account == "known_valid" else None

    monkeypatch.setattr(service, "authenticate_user", verify)
    monkeypatch.setattr(service, "_assert_failed_login_not_throttled", lambda *a: None)
    monkeypatch.setattr(service, "record_login_failure", lambda *a: events.append(("audit",)))
    monkeypatch.setattr(service, "record_login_success", lambda *a: events.append(("audit",)))
    if account == "known_valid":
        service.authenticate_login(Session(), "  Alice  ", "password")
    else:
        with pytest.raises(UnauthorizedError):
            service.authenticate_login(Session(), "  Alice  ", "password")
    assert events[0] == ("verify", "Alice")
    assert events[1][0] == "sql", events
    assert "pg_advisory_xact_lock" in events[1][1]
    key = int.from_bytes(hashlib.sha256(b"al-medlit:login:Alice").digest()[:8], "big", signed=True)
    assert events[1][2] == {"identity_key": key}
    assert [event[0] for event in events] == [
        "verify",
        "sql",
        "audit",
        "flush" if account == "known_valid" else "commit",
    ]


@pytest.mark.parametrize("already_audited", [False, True])
def test_postgres_login_audits_throttled_streak_once_and_commits_before_raising(
    monkeypatch, already_audited
):
    from al_medlit.core.config import settings

    events = []

    class Session:
        def get_bind(self):
            return SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))

        def execute(self, statement, parameters):
            events.append(("sql", str(statement), parameters))

        def commit(self):
            events.append(("commit",))

        def rollback(self):
            events.append(("rollback",))

        def flush(self):
            events.append(("flush",))

    monkeypatch.setattr(settings, "login_failure_threshold", 2)
    monkeypatch.setattr(service, "authenticate_user", lambda *_a: None)
    monkeypatch.setattr(service, "_recent_login_failure_count", lambda *_a: 2)
    monkeypatch.setattr(service, "_throttling_already_audited", lambda *_a: already_audited)
    monkeypatch.setattr(
        service,
        "record_login_throttled",
        lambda _db, username: events.append(("throttled_audit", username)),
    )

    with pytest.raises(service.RateLimitedError):
        service.authenticate_login(Session(), "  Alice  ", "wrong-password")

    audits = [] if already_audited else [("throttled_audit", "Alice")]
    assert events[0][0] == "sql"
    assert events[1:] == [*audits, ("commit",)]


@pytest.mark.parametrize(
    "case",
    ["wrong_password", "inactive_user", "unknown_user", "forbidden_bootstrap_admin"],
)
def test_authenticate_user_does_not_lock_user_row_on_failed_auth(db, monkeypatch, case):
    from sqlalchemy.orm import Query

    from al_medlit.auth.models import User
    from al_medlit.auth.security import hash_password
    from al_medlit.core.config import DEFAULT_BOOTSTRAP_ADMIN_PASSWORD, settings

    if case == "forbidden_bootstrap_admin":
        monkeypatch.setattr(settings, "bootstrap_admin_username", "locked-fail-admin")
        db.add(
            User(
                username="locked-fail-admin",
                password_hash=hash_password(DEFAULT_BOOTSTRAP_ADMIN_PASSWORD),
                display_name="Bootstrap Admin",
                is_active=True,
                is_superuser=True,
            )
        )
        db.commit()
        username = "locked-fail-admin"
        password = DEFAULT_BOOTSTRAP_ADMIN_PASSWORD
    elif case in {"wrong_password", "inactive_user"}:
        db.add(
            User(
                username=f"user-{case}",
                password_hash=hash_password("correct-password"),
                display_name="Target",
                is_active=(case != "inactive_user"),
            )
        )
        db.commit()
        username = f"user-{case}"
        password = "wrong-password" if case == "wrong_password" else "correct-password"
    else:
        username = "missing-user"
        password = "any-password"

    lock_calls = 0
    real_with_for_update = Query.with_for_update

    def track_with_for_update(query, *args, **kwargs):
        nonlocal lock_calls
        lock_calls += 1
        return real_with_for_update(query, *args, **kwargs)

    monkeypatch.setattr(Query, "with_for_update", track_with_for_update)

    assert service.authenticate_user(db, username, password) is None
    assert lock_calls == 0


@pytest.mark.parametrize("account", ["valid", "wrong_password", "inactive", "unknown"])
def test_password_hashing_holds_no_database_transaction(db, monkeypatch, account):
    from al_medlit.auth.models import User
    from al_medlit.auth.security import hash_password

    db.add(
        User(
            username="hashing-target",
            password_hash=hash_password("correct-password"),
            display_name="Hashing Target",
            is_active=account != "inactive",
        )
    )
    db.commit()
    in_transaction = []

    def observed(verify):
        def wrapper(*args):
            in_transaction.append(db.in_transaction())
            return verify(*args)

        return wrapper

    for name in ("verify_password", "verify_password_and_update"):
        monkeypatch.setattr(service, name, observed(getattr(service, name)))
    username = "missing-target" if account == "unknown" else "hashing-target"
    password = "wrong-password" if account == "wrong_password" else "correct-password"

    if account == "valid":
        assert service.authenticate_login(db, username, password).username == username
    else:
        with pytest.raises(UnauthorizedError):
            service.authenticate_login(db, username, password)

    assert in_transaction == [False]


def test_authenticate_user_catches_concurrent_password_rotation_before_hash_upgrade(
    db, monkeypatch
):
    from passlib.context import CryptContext
    from sqlalchemy import text
    from sqlalchemy.orm import Query

    from al_medlit.auth.models import User
    from al_medlit.auth.security import hash_password, verify_password

    legacy_hash = CryptContext(schemes=["pbkdf2_sha256"]).hash("old-password")
    rotated_hash = hash_password("new-password")
    user = User(
        username="concurrent-reset",
        password_hash=legacy_hash,
        display_name="Concurrent Reset",
        is_active=True,
    )
    db.add(user)
    db.commit()

    verify_calls = 0
    lock_calls = 0
    real_verify_and_update = service.verify_password_and_update
    real_with_for_update = Query.with_for_update

    def simulate_reset_during_unlocked_verify(password, password_hash):
        nonlocal verify_calls
        verify_calls += 1
        result = real_verify_and_update(password, password_hash)
        if verify_calls == 1:
            # Simulate a concurrent password reset that committed after the
            # unlocked read and before authenticate_user acquires User FOR UPDATE.
            db.execute(
                text("UPDATE users SET password_hash = :rotated WHERE id = :user_id"),
                {"rotated": rotated_hash, "user_id": user.id},
            )
        return result

    def track_with_for_update(query, *args, **kwargs):
        nonlocal lock_calls
        lock_calls += 1
        return real_with_for_update(query, *args, **kwargs)

    monkeypatch.setattr(
        service, "verify_password_and_update", simulate_reset_during_unlocked_verify
    )
    monkeypatch.setattr(Query, "with_for_update", track_with_for_update)

    assert service.authenticate_user(db, "concurrent-reset", "old-password") is None
    assert verify_calls == 2
    assert lock_calls == 1

    db.expire_all()
    refreshed = db.get(User, user.id)
    assert refreshed.password_hash == rotated_hash
    assert verify_password("new-password", refreshed.password_hash) is True
    assert verify_password("old-password", refreshed.password_hash) is False


def test_authenticate_user_avoids_redundant_upgrade_after_concurrent_hash_upgrade(
    db, monkeypatch
):
    from passlib.context import CryptContext
    from sqlalchemy import text
    from sqlalchemy.orm import Query

    from al_medlit.auth.models import User

    legacy_hash = CryptContext(schemes=["pbkdf2_sha256"]).hash("same-password")
    concurrent_bcrypt_hash = CryptContext(schemes=["bcrypt"]).hash("same-password")
    user = User(
        username="concurrent-upgrade",
        password_hash=legacy_hash,
        display_name="Concurrent Upgrade",
        is_active=True,
    )
    db.add(user)
    db.commit()

    verify_calls = 0
    lock_calls = 0
    real_verify_and_update = service.verify_password_and_update
    real_with_for_update = Query.with_for_update

    def simulate_concurrent_upgrade(password, password_hash):
        nonlocal verify_calls
        verify_calls += 1
        result = real_verify_and_update(password, password_hash)
        if verify_calls == 1:
            db.execute(
                text("UPDATE users SET password_hash = :upgraded WHERE id = :user_id"),
                {"upgraded": concurrent_bcrypt_hash, "user_id": user.id},
            )
        return result

    def track_with_for_update(query, *args, **kwargs):
        nonlocal lock_calls
        lock_calls += 1
        return real_with_for_update(query, *args, **kwargs)

    monkeypatch.setattr(service, "verify_password_and_update", simulate_concurrent_upgrade)
    monkeypatch.setattr(Query, "with_for_update", track_with_for_update)

    authenticated = service.authenticate_user(db, "concurrent-upgrade", "same-password")
    assert authenticated is not None
    assert verify_calls == 2
    assert lock_calls == 1
    assert authenticated.password_hash == concurrent_bcrypt_hash
