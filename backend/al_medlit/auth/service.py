import hashlib
import secrets
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from typing import NamedTuple

from sqlalchemy import func, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from al_medlit.auth.models import User
from al_medlit.auth.schemas import UserCreate
from al_medlit.auth.security import hash_password, verify_password, verify_password_and_update
from al_medlit.core.config import FORBIDDEN_BOOTSTRAP_ADMIN_PASSWORDS, settings
from al_medlit.core.exceptions import ConflictError, RateLimitedError, UnauthorizedError

LOGIN_FAILED_EVENT = "auth.login_failed"
LOGIN_SUCCEEDED_EVENT = "auth.login_succeeded"
LOGIN_THROTTLED_EVENT = "auth.login_throttled"
# The username field is attacker-controlled free text, so cap what reaches the
# audit row.
MAX_AUDITED_USERNAME_LENGTH = 120


def _is_valid_lookup_username(username: str) -> bool:
    if "\x00" in username:
        return False
    try:
        username.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def get_user_by_username(db: Session, username: str) -> User | None:
    if not _is_valid_lookup_username(username):
        return None
    return db.query(User).filter(User.username == username).first()


def register_user(db: Session, data: UserCreate, *, is_active: bool = True) -> User:
    username = data.username.strip()
    if not username:
        raise ConflictError("Username is required")
    if get_user_by_username(db, username) is not None:
        raise ConflictError(f"Username {username!r} is already taken")
    user = User(
        username=username,
        email=data.email,
        password_hash=hash_password(data.password),
        display_name=data.display_name or "",
        is_active=is_active,
    )
    try:
        # The read above gives a friendly fast path, while the unique index is
        # the authority when two registrations race. Do not release a SAVEPOINT
        # here: on SQLite, an outer transaction may not yet have emitted BEGIN,
        # so releasing the first savepoint can accidentally persist the user
        # before workspace provisioning succeeds.
        db.add(user)
        db.flush()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError(f"Username {username!r} is already taken") from exc
    return user


@lru_cache(maxsize=1)
def _timing_equalizer_hash() -> str:
    """Return a throwaway hash used to keep the unknown-account path expensive.

    Hashing through the shared password context rather than hardcoding a digest
    keeps the cost identical to a real verification even if the bcrypt work
    factor is retuned later.
    """

    return hash_password(secrets.token_urlsafe(32))


class _LoginAccount(NamedTuple):
    """The account columns password verification reads, detached from a session."""

    id: int
    username: str
    password_hash: str
    is_active: bool
    is_superuser: bool


def _load_login_account(db: Session, username: str) -> _LoginAccount | None:
    if not _is_valid_lookup_username(username):
        return None
    row = (
        db.query(
            User.id,
            User.username,
            User.password_hash,
            User.is_active,
            User.is_superuser,
        )
        .filter(User.username == username)
        .first()
    )
    return _LoginAccount(*row) if row is not None else None


def authenticate_user(
    db: Session,
    username: str,
    password: str,
    *,
    extra_lock_user_ids: Iterable[int] = (),
) -> User | None:
    """Return the locked account when the password is right, or None.

    This ends the caller's transaction, so call it before staging any change.
    bcrypt is slow on purpose. A login that kept its connection while hashing
    would let a few concurrent attempts drain the pool for every other request.
    """

    account = _load_login_account(db, username)
    db.rollback()
    if account is None or not account.is_active:
        # Burn an equivalent bcrypt round before giving up. Returning here
        # directly would make the unknown-account path measurably faster than a
        # wrong password, turning login into a username oracle.
        verify_password(password, _timing_equalizer_hash())
        return None
    valid, updated_hash = verify_password_and_update(password, account.password_hash)
    if not valid or user_has_forbidden_bootstrap_password(account):
        return None

    # Password reset, invite acceptance, and bootstrap password rotation share
    # canonical ascending User.id lock ordering. Acquire the lock(s) only after
    # verification passes so failed logins cannot hold User row locks during
    # bcrypt, then refresh via populate_existing() and re-verify if the hash
    # rotated concurrently so an old password can never succeed or overwrite a
    # newer password with a legacy-hash upgrade.
    lock_user_ids = sorted(
        {account.id, *(uid for uid in extra_lock_user_ids if uid is not None)}
    )
    locked_users = {
        candidate.id: candidate
        for candidate in (
            db.query(User)
            .filter(User.id.in_(lock_user_ids))
            .order_by(User.id)
            .populate_existing()
            .with_for_update()
            .all()
        )
    }
    locked_user = locked_users.get(account.id)
    if locked_user is None or not locked_user.is_active:
        return None
    if locked_user.password_hash != account.password_hash:
        valid, updated_hash = verify_password_and_update(
            password, locked_user.password_hash
        )
        if not valid:
            return None
    if user_has_forbidden_bootstrap_password(locked_user):
        return None
    if updated_hash is not None and updated_hash != locked_user.password_hash:
        locked_user.password_hash = updated_hash
        db.flush()
    return locked_user


def _aware(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value


def _username_fingerprint(username: str) -> str:
    """Correlate attempts on one name without retaining the name itself.

    A password mistyped into the username box would otherwise land in the audit
    log in the clear, so unresolvable attempts are recorded only as a digest.
    """

    return hashlib.sha256(username.encode("utf-8", errors="surrogatepass")).hexdigest()[:16]


def _lock_login_identity(db: Session, username: str) -> None:
    # Unknown accounts have no User row to serialize failure accounting.
    if db.get_bind().dialect.name == "postgresql":
        digest = hashlib.sha256(
            f"al-medlit:login:{username}".encode("utf-8", errors="surrogatepass")
        ).digest()
        identity_key = int.from_bytes(digest[:8], "big", signed=True)
        db.execute(
            text("SELECT pg_advisory_xact_lock(:identity_key)"),
            {"identity_key": identity_key},
        )


def _failure_streak_start(db: Session, fingerprint: str) -> datetime:
    # Imported lazily: the administration package imports this module, so a
    # module-level import would close a cycle.
    from al_medlit.administration.models import AdminAuditEvent

    cutoff = datetime.now(UTC) - timedelta(
        minutes=settings.login_failure_window_minutes
    )
    # A successful login is the owner demonstrating control of the account, so
    # it retires the failures that preceded it. The audit table is append-only,
    # which makes "count since the last success" the only way to clear a streak.
    last_success = (
        db.query(func.max(AdminAuditEvent.created_at))
        .filter(
            AdminAuditEvent.event_type == LOGIN_SUCCEEDED_EVENT,
            AdminAuditEvent.subject_fingerprint == fingerprint,
            AdminAuditEvent.created_at >= cutoff,
        )
        .scalar()
    )
    return cutoff if last_success is None else max(cutoff, _aware(last_success))


def _count_login_events_in_streak(db: Session, username: str, event_type: str) -> int:
    from al_medlit.administration.models import AdminAuditEvent

    fingerprint = _username_fingerprint(username.strip())
    return (
        db.query(func.count(AdminAuditEvent.id))
        .filter(
            AdminAuditEvent.event_type == event_type,
            AdminAuditEvent.subject_fingerprint == fingerprint,
            AdminAuditEvent.created_at > _failure_streak_start(db, fingerprint),
        )
        .scalar()
        or 0
    )


def _recent_login_failure_count(db: Session, username: str) -> int:
    return _count_login_events_in_streak(db, username, LOGIN_FAILED_EVENT)


def _throttling_already_audited(db: Session, username: str) -> bool:
    return _count_login_events_in_streak(db, username, LOGIN_THROTTLED_EVENT) > 0


def _assert_failed_login_not_throttled(db: Session, username: str) -> None:
    """Apply the same failed-credential response policy to every submitted name."""
    threshold = settings.login_failure_threshold
    if threshold <= 0:
        return
    if _recent_login_failure_count(db, username) < threshold:
        return
    raise RateLimitedError(
        "Too many failed login attempts for this account. Try again later."
    )


def _resolve_login_audit_subject(
    db: Session, username: str
) -> tuple[User | None, str, dict[str, object]]:
    normalized_username = username.strip()
    candidate = get_user_by_username(db, normalized_username)
    fingerprint = _username_fingerprint(normalized_username)
    details: dict[str, object] = {"username_fingerprint": fingerprint}
    if candidate is not None:
        details["username"] = candidate.username[:MAX_AUDITED_USERNAME_LENGTH]
    return candidate, fingerprint, details


def record_login_failure(db: Session, username: str) -> None:
    """Stage an audit event for a rejected login attempt.

    Without this row, a credential-stuffing run against one account leaves no
    trace an operator can query after the fact, and the backoff above has
    nothing to count.
    """

    from al_medlit.administration.events import record_admin_event

    candidate, fingerprint, details = _resolve_login_audit_subject(db, username)
    if candidate is None:
        reason = "unknown_user"
    elif not candidate.is_active:
        reason = "inactive_account"
    else:
        reason = "bad_password"
    details["reason"] = reason
    record_admin_event(
        db,
        event_type=LOGIN_FAILED_EVENT,
        # The attempt is unauthenticated, so there is no actor to name. The
        # account under attack is the target.
        actor_user_id=None,
        target_user_id=candidate.id if candidate is not None else None,
        subject_fingerprint=fingerprint,
        details=details,
    )


def record_login_throttled(db: Session, username: str) -> None:
    """Stage an audit event when a login attempt is rejected by rate throttling."""

    from al_medlit.administration.events import record_admin_event

    candidate, fingerprint, details = _resolve_login_audit_subject(db, username)
    details["reason"] = "throttled"
    details["threshold"] = settings.login_failure_threshold
    record_admin_event(
        db,
        event_type=LOGIN_THROTTLED_EVENT,
        actor_user_id=None,
        target_user_id=candidate.id if candidate is not None else None,
        subject_fingerprint=fingerprint,
        details=details,
    )


def record_login_success(db: Session, user: User) -> None:
    from al_medlit.administration.events import record_admin_event

    fingerprint = _username_fingerprint(user.username)
    record_admin_event(
        db,
        event_type=LOGIN_SUCCEEDED_EVENT,
        actor_user_id=user.id,
        target_user_id=user.id,
        subject_fingerprint=fingerprint,
        details={
            "is_superuser": user.is_superuser,
            "username_fingerprint": fingerprint,
        },
    )


def authenticate_login(
    db: Session,
    username: str,
    password: str,
    *,
    extra_lock_user_ids: Iterable[int] = (),
) -> User:
    """Apply password-login controls before any other request mutations.

    Rejected credentials commit their failure audit before raising. Successful
    logins remain in the caller's transaction so invite acceptance, the password
    hash upgrade, and the success audit either commit together or roll back.
    """

    username = username.strip()
    extra_lock_ids = tuple(extra_lock_user_ids)
    if extra_lock_ids:
        user = authenticate_user(
            db,
            username,
            password,
            extra_lock_user_ids=extra_lock_ids,
        )
    else:
        user = authenticate_user(db, username, password)
    # Taken only after bcrypt, so attempts on one name queue for the few audit
    # queries below and not for each other's password hashing.
    _lock_login_identity(db, username)
    if user is None:
        try:
            _assert_failed_login_not_throttled(db, username)
        except RateLimitedError:
            # One row marks the throttled streak. A row per attempt would let
            # an unauthenticated caller grow the append-only log without bound.
            if not _throttling_already_audited(db, username):
                record_login_throttled(db, username)
            db.commit()
            raise
        record_login_failure(db, username)
        db.commit()
        raise UnauthorizedError("Invalid username or password")
    user.last_login_at = datetime.now(UTC)
    record_login_success(db, user)
    # Invite acceptance refreshes the locked account. With autoflush disabled,
    # its refresh would otherwise discard the new last-login timestamp.
    db.flush()
    return user


@lru_cache(maxsize=8)
def _hash_matches_forbidden_bootstrap_password(password_hash: str) -> bool:
    """Memoize the bcrypt comparison against the fixed forbidden password list.

    ``verify_password`` over a fixed password is a pure function of the stored
    hash, so this is safe to cache: rotating the bootstrap admin's password
    produces a new hash and therefore a new cache key. Callers check the
    username first, so only bootstrap-admin hashes ever reach this cache.
    """

    return any(
        verify_password(password, password_hash)
        for password in FORBIDDEN_BOOTSTRAP_ADMIN_PASSWORDS
    )


def user_has_forbidden_bootstrap_password(user: User | _LoginAccount) -> bool:
    # Every authenticated request reaches this check, so the cheap identity
    # guards run before the deliberately expensive password comparison.
    if user.username != settings.bootstrap_admin_username.strip():
        return False
    if not user.is_active or not user.is_superuser:
        return False
    return _hash_matches_forbidden_bootstrap_password(user.password_hash)


def assert_no_vulnerable_bootstrap_admin(db: Session) -> None:
    user = get_user_by_username(db, settings.bootstrap_admin_username.strip())
    if user is None or not user_has_forbidden_bootstrap_password(user):
        return
    raise RuntimeError(
        "The bootstrap admin account still uses a known default password. "
        "Rotate or disable that account before starting the API."
    )
