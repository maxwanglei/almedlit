from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy.orm import Session

from al_medlit.administration.events import record_admin_event
from al_medlit.administration.service import revoke_unused_account_actions
from al_medlit.auth.models import User
from al_medlit.auth.security import hash_password, verify_password
from al_medlit.core.config import settings
from al_medlit.core.database import SessionLocal, ensure_schema_ready
from al_medlit.workspace import service as workspace_service


def bootstrap_admin(db: Session) -> User:
    settings.validate_bootstrap_admin_password(require_configured=True)
    username = settings.bootstrap_admin_username.strip()
    if not username:
        raise RuntimeError("AL_MEDLIT_BOOTSTRAP_ADMIN_USERNAME must not be blank")
    password = settings.bootstrap_admin_password

    user = (
        db.query(User)
        .filter(User.username == username)
        .populate_existing()
        .with_for_update()
        .first()
    )
    if user is not None and not user.is_superuser:
        raise RuntimeError(
            f"Refusing to bootstrap {username!r}: that username belongs to an "
            "existing non-superuser account"
        )

    created_new_user = user is None
    if user is None:
        user = User(
            username=username,
            email=None,
            password_hash=hash_password(password),
            display_name=username,
            is_active=True,
            is_superuser=True,
        )
        db.add(user)
        db.flush()
        record_admin_event(
            db,
            event_type="account.bootstrap_created",
            target_user_id=user.id,
            details={"username": user.username},
        )
    else:
        # Line 30 already refuses existing non-superuser accounts, so this path
        # only ever maintains an existing superuser account.
        was_inactive = not user.is_active
        if not verify_password(password, user.password_hash):
            user.password_hash = hash_password(password)
            user.session_version += 1
            # An outstanding reset link would let its holder replace the
            # password that was just rotated.
            revoked_actions = revoke_unused_account_actions(
                db, user.id, now=datetime.now(UTC)
            )
            record_admin_event(
                db,
                event_type="account.bootstrap_password_rotated",
                target_user_id=user.id,
                details={"revoked_account_actions": revoked_actions},
            )
        user.display_name = user.display_name or username
        user.is_active = True
        if was_inactive:
            record_admin_event(
                db,
                event_type="account.bootstrap_reactivated",
                target_user_id=user.id,
                details={"username": user.username},
            )
        db.flush()

    default_workspace = workspace_service.ensure_default_workspace(db)
    member = workspace_service.get_member(db, default_workspace.id, user.id)
    if member is None:
        workspace_service.add_member(db, default_workspace.id, user.id, role="admin")
        if not created_new_user:
            record_admin_event(
                db,
                event_type="account.bootstrap_admin_restored",
                target_user_id=user.id,
                workspace_id=default_workspace.id,
                details={
                    "username": user.username,
                    "previous_role": None,
                    "role": "admin",
                },
            )
    elif member.role != "admin":
        previous_role = member.role
        member.role = "admin"
        record_admin_event(
            db,
            event_type="account.bootstrap_admin_restored",
            target_user_id=user.id,
            workspace_id=default_workspace.id,
            details={
                "username": user.username,
                "previous_role": previous_role,
                "role": "admin",
            },
        )
        db.flush()

    db.commit()
    db.refresh(user)
    return user


def main() -> None:
    ensure_schema_ready()
    with SessionLocal() as db:
        user = bootstrap_admin(db)
    print(f"Bootstrap admin {user.username!r} is ready.")


if __name__ == "__main__":
    main()
