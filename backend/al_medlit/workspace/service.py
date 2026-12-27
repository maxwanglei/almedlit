import hashlib
import secrets
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from sqlalchemy import and_, or_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, contains_eager, joinedload

from al_medlit.auth.models import User
from al_medlit.auth.schemas import MembershipRead, MeResponse, UserRead
from al_medlit.core.database import begin_savepoint
from al_medlit.core.exceptions import (
    ConflictError,
    ForbiddenError,
    NotFoundError,
    ValidationError,
)
from al_medlit.workspace.models import (
    Workspace,
    WorkspaceInvite,
    WorkspaceJoinRequest,
    WorkspaceMember,
)

if TYPE_CHECKING:
    from al_medlit.administration.service import PendingRemoteInferenceCancel

VALID_ROLES = ("annotator", "trainer", "manager", "admin")
ROLE_RANK = {role: rank for rank, role in enumerate(VALID_ROLES)}
MIN_INVITE_EXPIRY_MINUTES = 60
MAX_INVITE_EXPIRY_MINUTES = 43_200


def _validate_role(role: str) -> None:
    if role not in VALID_ROLES:
        raise ConflictError(f"Unknown role {role!r}")


def _aware(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value


def _new_join_code() -> str:
    return secrets.token_urlsafe(12)[:40]


def hash_invite_token(token: str) -> str:
    """Return the SHA-256 hex digest persisted for a workspace invite token."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _record_admin_event(
    db: Session,
    *,
    event_type: str,
    actor_user_id: int | None = None,
    target_user_id: int | None = None,
    workspace_id: int | None = None,
    details: dict | None = None,
) -> None:
    # Keep the workspace module independent of administration models while
    # writing events in the same transaction as the governed mutation.
    from al_medlit.administration.events import record_admin_event

    record_admin_event(
        db,
        event_type=event_type,
        actor_user_id=actor_user_id,
        target_user_id=target_user_id,
        workspace_id=workspace_id,
        details=details,
    )


def _default_invite_expiry_minutes(db: Session) -> int:
    from al_medlit.administration.policy import get_effective_policy

    return get_effective_policy(db).default_invite_expiry_minutes


def lock_workspace_for_update(db: Session, workspace_id: int) -> Workspace:
    """Lock and refresh the stable row used to serialize workspace changes."""

    workspace = (
        db.query(Workspace)
        .filter(Workspace.id == workspace_id)
        .populate_existing()
        .with_for_update()
        .first()
    )
    if workspace is None:
        raise NotFoundError("Workspace not found")
    return workspace


def lock_workspace_for_share(db: Session, workspace_id: int) -> Workspace:
    """Lock and refresh the workspace row in shared mode to serialize with offboarding."""

    workspace = (
        db.query(Workspace)
        .filter(Workspace.id == workspace_id)
        .populate_existing()
        .with_for_update(read=True)
        .first()
    )
    if workspace is None:
        raise NotFoundError("Workspace not found")
    return workspace


def lock_actor_and_workspace_for_update(
    db: Session,
    workspace_id: int,
    *,
    actor_user_id: int | None,
) -> Workspace:
    """Lock the actor user in shared mode before locking the workspace exclusively."""

    if actor_user_id is not None:
        actor = (
            db.query(User)
            .filter(User.id == actor_user_id)
            .populate_existing()
            .with_for_update(read=True)
            .first()
        )
        if actor is None or not actor.is_active:
            raise ForbiddenError("Workspace mutation actor is not active")
    return lock_workspace_for_update(db, workspace_id)


def require_actor_role_after_workspace_lock(
    db: Session,
    workspace_id: int,
    *,
    actor_user_id: int,
    minimum_role: str,
) -> WorkspaceMember | None:
    """Revalidate a workspace mutation actor after its workspace is locked.

    Route dependencies provide an early rejection, but their membership object
    can be stale by the time a request waits for a concurrent role change. All
    membership-changing callers acquire ``lock_workspace_for_update`` first,
    so this refreshed read remains stable through the current transaction.
    Superusers are authorized without requiring a workspace membership.
    """

    _validate_role(minimum_role)
    actor = (
        db.query(User)
        .filter(User.id == actor_user_id)
        .populate_existing()
        .first()
    )
    if actor is None or not actor.is_active:
        raise ForbiddenError("Workspace mutation actor is not active")
    if actor.is_superuser:
        return None
    member = (
        db.query(WorkspaceMember)
        .filter(
            WorkspaceMember.workspace_id == workspace_id,
            WorkspaceMember.user_id == actor_user_id,
        )
        .populate_existing()
        .first()
    )
    if member is None or ROLE_RANK.get(member.role, -1) < ROLE_RANK[minimum_role]:
        raise ForbiddenError("Insufficient workspace role")
    return member


def _lock_member(
    db: Session,
    workspace_id: int,
    user_id: int,
) -> WorkspaceMember | None:
    return (
        db.query(WorkspaceMember)
        .filter(
            WorkspaceMember.workspace_id == workspace_id,
            WorkspaceMember.user_id == user_id,
        )
        .populate_existing()
        .with_for_update()
        .first()
    )


def _require_team_workspace(workspace: Workspace) -> None:
    if workspace.kind != "team":
        raise ConflictError("Individual workspaces cannot have additional members")


def create_personal_workspace(db: Session, user: User) -> Workspace:
    # The creator of a personal workspace always owns it outright, so the role is
    # fixed to "admin" rather than accepted from the caller. Roles are a
    # multi-person permission ladder and are meaningless in a solo workspace.
    label = user.display_name or user.username
    # Workspace names are scoped to their creator, so two users may use the
    # same friendly display name without competing for a global namespace.
    # Keep the SAVEPOINT so a duplicate personal-workspace attempt does not
    # roll back a surrounding registration transaction.
    ws = Workspace(name=f"{label}'s Workspace", kind="individual", created_by=user.id)
    try:
        with begin_savepoint(db):
            db.add(ws)
            db.flush()
    except IntegrityError as exc:
        raise ConflictError("User already has a personal workspace with this name") from exc
    add_member(db, ws.id, user.id, role="admin")
    return ws


def create_team_workspace(db: Session, user: User, name: str) -> Workspace:
    actor = (
        db.query(User)
        .filter(User.id == user.id)
        .populate_existing()
        .with_for_update(read=True)
        .first()
    )
    if actor is None or not actor.is_active:
        raise ForbiddenError("An inactive user cannot create a team workspace")
    workspace_name = name.strip()
    if not workspace_name:
        label = actor.display_name or actor.username
        workspace_name = f"{label}'s Team"
    ws = Workspace(
        name=workspace_name,
        kind="team",
        created_by=actor.id,
        join_code=_new_join_code(),
    )
    try:
        with begin_savepoint(db):
            db.add(ws)
            db.flush()
    except IntegrityError as exc:
        raise ConflictError(
            f"You already have a team workspace named {workspace_name!r}"
        ) from exc
    add_member(db, ws.id, actor.id, role="admin")
    _record_admin_event(
        db,
        event_type="workspace.team_created",
        actor_user_id=actor.id,
        workspace_id=ws.id,
        details={"name": ws.name},
    )
    db.flush()
    return ws


def get_default_workspace(db: Session) -> Workspace | None:
    """Return the system-owned Default workspace without creating it."""
    return (
        db.query(Workspace)
        .filter(
            Workspace.name == "Default",
            Workspace.kind == "team",
            Workspace.created_by.is_(None),
        )
        .order_by(Workspace.id)
        .first()
    )


def ensure_default_workspace(db: Session) -> Workspace:
    """Create the default workspace without changing an existing capability policy."""
    ws = get_default_workspace(db)
    if ws is not None:
        return ws

    ws = Workspace(
        name="Default",
        kind="team",
        created_by=None,
        capability_preset="full",
        capability_overrides=[],
    )
    try:
        with begin_savepoint(db):
            db.add(ws)
            db.flush()
    except IntegrityError:
        ws = get_default_workspace(db)
        if ws is None:
            raise
    return ws


def get_member(db: Session, workspace_id: int, user_id: int) -> WorkspaceMember | None:
    return (
        db.query(WorkspaceMember)
        .filter(
            WorkspaceMember.workspace_id == workspace_id,
            WorkspaceMember.user_id == user_id,
        )
        .first()
    )


def add_member(db: Session, workspace_id: int, user_id: int, *, role: str) -> WorkspaceMember:
    _validate_role(role)
    workspace = require_workspace(db, workspace_id)
    target_user = (
        db.query(User)
        .filter(User.id == user_id)
        .populate_existing()
        .first()
    )
    if target_user is None:
        raise NotFoundError("User not found")
    if not target_user.is_active:
        raise ConflictError("Inactive users cannot be added to a workspace")
    if workspace.kind == "individual":
        if workspace.created_by != user_id:
            raise ConflictError("Individual workspaces cannot have additional members")
        if role != "admin":
            raise ConflictError("An individual workspace owner must remain an admin")
    if get_member(db, workspace_id, user_id) is not None:
        raise ConflictError("User is already a member of this workspace")
    member = WorkspaceMember(workspace_id=workspace_id, user_id=user_id, role=role)
    try:
        with begin_savepoint(db):
            db.add(member)
            db.flush()
    except IntegrityError as exc:
        raise ConflictError("User is already a member of this workspace") from exc
    return member


def _active_admin_count(db: Session, workspace_id: int) -> int:
    return (
        db.query(WorkspaceMember)
        .join(User, User.id == WorkspaceMember.user_id)
        .filter(
            WorkspaceMember.workspace_id == workspace_id,
            WorkspaceMember.role == "admin",
            User.is_active.is_(True),
        )
        .count()
    )


def _is_active_user(db: Session, user_id: int) -> bool:
    return (
        db.query(User.id)
        .filter(User.id == user_id, User.is_active.is_(True))
        .first()
        is not None
    )


def change_role(
    db: Session,
    workspace_id: int,
    user_id: int,
    *,
    role: str,
    actor_user_id: int,
) -> WorkspaceMember:
    _validate_role(role)
    # Serialize membership transitions per workspace on PostgreSQL so two
    # concurrent admin demotions cannot both observe the same stale count. The
    # actor check must happen after this lock; the dependency's earlier role
    # read may have waited behind another request and become stale.
    workspace = lock_actor_and_workspace_for_update(
        db,
        workspace_id,
        actor_user_id=actor_user_id,
    )
    _require_team_workspace(workspace)
    require_actor_role_after_workspace_lock(
        db,
        workspace_id,
        actor_user_id=actor_user_id,
        minimum_role="admin",
    )
    member = _lock_member(db, workspace_id, user_id)
    if member is None:
        raise NotFoundError("Membership not found")
    previous_role = member.role
    if (
        previous_role == "admin"
        and role != "admin"
        and _is_active_user(db, user_id)
        and _active_admin_count(db, workspace_id) <= 1
    ):
        raise ConflictError("A team workspace must keep at least one admin")
    member.role = role
    if previous_role != role:
        details: dict[str, object] = {"previous_role": previous_role, "role": role}
        if ROLE_RANK[role] < min(ROLE_RANK[previous_role], ROLE_RANK["manager"]):
            # Below manager, a member can neither see nor resolve review cases.
            details["unassigned_review_case_count"] = _unassign_open_review_cases(
                db, workspace_id, user_id
            )
        _record_admin_event(
            db,
            event_type="workspace.member_role_changed",
            actor_user_id=actor_user_id,
            target_user_id=user_id,
            workspace_id=workspace_id,
            details=details,
        )
    db.flush()
    return member


def _unassign_open_review_cases(db: Session, workspace_id: int, user_id: int) -> int:
    from al_medlit.project.models import Project
    from al_medlit.workflow.models import ReviewCase

    cases = (
        db.query(ReviewCase)
        .filter(
            ReviewCase.project_id.in_(
                db.query(Project.id).filter(Project.workspace_id == workspace_id)
            ),
            ReviewCase.assigned_to_user_id == user_id,
            ReviewCase.status != "resolved",
        )
        .order_by(ReviewCase.id)
        .with_for_update()
        .all()
    )
    for case in cases:
        case.assigned_to_user_id = None
    return len(cases)


def _close_pending_join_requests(
    db: Session,
    workspace_id: int,
    user_id: int,
    *,
    status: str,
    decided_by: int | None,
    now: datetime,
) -> int:
    requests = (
        db.query(WorkspaceJoinRequest)
        .filter(
            WorkspaceJoinRequest.workspace_id == workspace_id,
            WorkspaceJoinRequest.user_id == user_id,
            WorkspaceJoinRequest.status == "pending",
        )
        .order_by(WorkspaceJoinRequest.id)
        .populate_existing()
        .with_for_update()
        .all()
    )
    for request in requests:
        request.status = status
        request.decided_by = decided_by
        request.decided_at = now
    return len(requests)


def remove_member(
    db: Session,
    workspace_id: int,
    user_id: int,
    *,
    actor_user_id: int,
) -> list["PendingRemoteInferenceCancel"]:
    """Remove a member and stop everything they still had open in the workspace.

    Returns the remote inference jobs to cancel once the caller has committed.
    """

    # Use the same deterministic lock as change_role to protect the last-admin
    # invariant across concurrent removals and demotions. Assignment creation
    # also takes this lock before validating assignee membership, preventing a
    # removal and a new assignment from both succeeding on stale observations.
    workspace = lock_actor_and_workspace_for_update(
        db,
        workspace_id,
        actor_user_id=actor_user_id,
    )
    _require_team_workspace(workspace)
    require_actor_role_after_workspace_lock(
        db,
        workspace_id,
        actor_user_id=actor_user_id,
        minimum_role="admin",
    )
    member = _lock_member(db, workspace_id, user_id)
    if member is None:
        raise NotFoundError("Membership not found")
    if (
        member.role == "admin"
        and _is_active_user(db, user_id)
        and _active_admin_count(db, workspace_id) <= 1
    ):
        raise ConflictError("A team workspace must keep at least one admin")

    # Preserve the removed member's annotation history while ensuring no work
    # remains misleadingly writable after their workspace access is revoked.
    # Assignment creation/update takes the workspace lock first as well, so the
    # ordered assignment locks below form one atomic boundary with offboarding.
    from al_medlit.project.models import Project, TaskAssignment

    mutable_assignments = (
        db.query(TaskAssignment)
        .join(Project, Project.id == TaskAssignment.project_id)
        .filter(
            Project.workspace_id == workspace_id,
            TaskAssignment.assignee_user_id == user_id,
            TaskAssignment.status.in_(("assigned", "in_progress", "blocked")),
        )
        .order_by(TaskAssignment.id)
        .populate_existing()
        .with_for_update(of=TaskAssignment)
        .all()
    )
    now = datetime.now(UTC)
    withdrawn_at = now.isoformat()
    for assignment in mutable_assignments:
        prior_status = assignment.status
        metadata = dict(assignment.metadata_ or {})
        metadata["workspace_offboarding"] = {
            "reason": "workspace_member_removed",
            "workspace_id": workspace_id,
            "removed_user_id": user_id,
            "removed_by_user_id": actor_user_id,
            "withdrawn_at": withdrawn_at,
            "prior_status": prior_status,
        }
        assignment.metadata_ = metadata
        assignment.status = "withdrawn"

    from al_medlit.administration.service import (
        _unassign_user_annotation_rounds,
        cancel_user_compute_work,
    )
    from al_medlit.workflow.models import AnnotationRound

    project_ids = db.query(Project.id).filter(Project.workspace_id == workspace_id)
    round_ids = [
        round_id
        for round_id, annotator_user_ids in db.query(
            AnnotationRound.id,
            AnnotationRound.annotator_user_ids,
        )
        .filter(
            AnnotationRound.project_id.in_(project_ids),
            AnnotationRound.status.in_(("draft", "open")),
        )
        .order_by(AnnotationRound.id)
        .all()
        if user_id in (annotator_user_ids or [])
    ]
    _unassign_user_annotation_rounds(
        db,
        annotation_round_ids=round_ids,
        user_id=user_id,
        actor_user_id=actor_user_id,
        now=now,
        reason="member_removed",
    )
    _unassign_open_review_cases(db, workspace_id, user_id)
    open_invites = (
        db.query(WorkspaceInvite)
        .filter(
            WorkspaceInvite.workspace_id == workspace_id,
            WorkspaceInvite.created_by == user_id,
            WorkspaceInvite.accepted_at.is_(None),
            WorkspaceInvite.revoked_at.is_(None),
        )
        .order_by(WorkspaceInvite.id)
        .populate_existing()
        .with_for_update()
        .all()
    )
    for invite in open_invites:
        _revoke_locked_invite(db, invite, actor_user_id=actor_user_id, now=now)
    # Approving a request the member filed earlier would let them straight back in.
    rejected_join_request_count = _close_pending_join_requests(
        db,
        workspace_id,
        user_id,
        status="rejected",
        decided_by=actor_user_id,
        now=now,
    )
    cancelled = cancel_user_compute_work(
        db,
        user_id=user_id,
        workspace_id=workspace_id,
        now=now,
        failure_code="owner_removed",
        reason="owner removed from the workspace",
    )

    removed_role = member.role
    db.delete(member)
    _record_admin_event(
        db,
        event_type="workspace.member_removed",
        actor_user_id=actor_user_id,
        target_user_id=user_id,
        workspace_id=workspace_id,
        details={
            "role": removed_role,
            "revoked_invite_count": len(open_invites),
            "rejected_join_request_count": rejected_join_request_count,
            "cancelled_training_run_count": cancelled.training_run_count,
            "cancelled_training_experiment_count": cancelled.training_experiment_count,
            "cancelled_inference_run_count": cancelled.inference_run_count,
            "cancelled_feedback_run_count": cancelled.feedback_run_count,
        },
    )
    db.flush()
    return cancelled.remote_inference


def list_members(db: Session, workspace_id: int) -> list[WorkspaceMember]:
    return (
        db.query(WorkspaceMember)
        .options(joinedload(WorkspaceMember.user))
        .filter(WorkspaceMember.workspace_id == workspace_id)
        .order_by(WorkspaceMember.id)
        .all()
    )


def list_workspaces_for_user(db: Session, user: User) -> list[Workspace]:
    memberships = (
        db.query(WorkspaceMember)
        .filter(WorkspaceMember.user_id == user.id)
        .order_by(WorkspaceMember.id)
        .all()
    )
    workspace_ids = [membership.workspace_id for membership in memberships]
    if not workspace_ids:
        return []
    return db.query(Workspace).filter(Workspace.id.in_(workspace_ids)).order_by(Workspace.id).all()


def me_response(db: Session, user: User) -> MeResponse:
    memberships = (
        db.query(WorkspaceMember)
        .join(Workspace)
        .options(contains_eager(WorkspaceMember.workspace))
        .filter(WorkspaceMember.user_id == user.id)
        .order_by(WorkspaceMember.id)
        .all()
    )
    return MeResponse(
        user=UserRead.model_validate(user),
        memberships=[
            MembershipRead(
                workspace_id=membership.workspace_id,
                workspace_name=membership.workspace.name,
                workspace_kind=membership.workspace.kind,
                role=membership.role,
            )
            for membership in memberships
        ],
    )


def require_workspace(db: Session, workspace_id: int) -> Workspace:
    ws = db.get(Workspace, workspace_id)
    if ws is None:
        raise NotFoundError("Workspace not found")
    return ws


def create_invite(
    db: Session,
    workspace_id: int,
    *,
    created_by: int,
    role: str,
    expires_minutes: int | None,
) -> WorkspaceInvite:
    _validate_role(role)
    # Serialize the inviter-role check with membership changes. After waiting
    # for the workspace lock, populate_existing ensures this request cannot use
    # a role cached by FastAPI's earlier authorization dependency.
    workspace = lock_actor_and_workspace_for_update(
        db,
        workspace_id,
        actor_user_id=created_by,
    )
    _require_team_workspace(workspace)
    creator_member = require_actor_role_after_workspace_lock(
        db,
        workspace_id,
        actor_user_id=created_by,
        minimum_role="admin",
    )
    if creator_member is not None:
        if ROLE_RANK[role] > ROLE_RANK.get(creator_member.role, -1):
            raise ForbiddenError("Cannot invite a member with a higher role")
    expiry_minutes = (
        expires_minutes
        if expires_minutes is not None
        else _default_invite_expiry_minutes(db)
    )
    if not MIN_INVITE_EXPIRY_MINUTES <= expiry_minutes <= MAX_INVITE_EXPIRY_MINUTES:
        raise ValidationError(
            "Invite expiry must be between 60 and 43200 minutes"
        )
    expires_at = datetime.now(UTC) + timedelta(minutes=expiry_minutes)
    raw_token = secrets.token_urlsafe(24)
    invite = WorkspaceInvite(
        workspace_id=workspace_id,
        token_hash=hash_invite_token(raw_token),
        role=role,
        created_by=created_by,
        expires_at=expires_at,
    )
    invite._raw_token = raw_token
    db.add(invite)
    db.flush()
    _record_admin_event(
        db,
        event_type="workspace.invite_created",
        actor_user_id=created_by,
        workspace_id=workspace_id,
        details={
            "invite_id": invite.id,
            "role": role,
            "expires_at": expires_at.isoformat(),
        },
    )
    return invite


def list_open_invites(db: Session, workspace_id: int) -> list[WorkspaceInvite]:
    """List invites that could still be accepted.

    The creator filter states the rule of ``_require_invite_creator_authority``
    in SQL: a demoted, removed, or deactivated creator's invites no longer work.
    """

    workspace = require_workspace(db, workspace_id)
    _require_team_workspace(workspace)
    now = datetime.now(UTC)
    return (
        db.query(WorkspaceInvite)
        .join(User, User.id == WorkspaceInvite.created_by)
        .outerjoin(
            WorkspaceMember,
            and_(
                WorkspaceMember.workspace_id == WorkspaceInvite.workspace_id,
                WorkspaceMember.user_id == WorkspaceInvite.created_by,
            ),
        )
        .options(contains_eager(WorkspaceInvite.creator))
        .filter(
            User.is_active.is_(True),
            or_(User.is_superuser.is_(True), WorkspaceMember.role == "admin"),
            WorkspaceInvite.workspace_id == workspace_id,
            WorkspaceInvite.accepted_at.is_(None),
            WorkspaceInvite.revoked_at.is_(None),
            or_(WorkspaceInvite.expires_at.is_(None), WorkspaceInvite.expires_at > now),
        )
        .order_by(WorkspaceInvite.id)
        .all()
    )


def _revoke_locked_invite(
    db: Session,
    invite: WorkspaceInvite,
    *,
    actor_user_id: int,
    now: datetime,
) -> None:
    invite.revoked_at = now
    invite.revoked_by = actor_user_id
    _record_admin_event(
        db,
        event_type="workspace.invite_revoked",
        actor_user_id=actor_user_id,
        workspace_id=invite.workspace_id,
        details={"invite_id": invite.id, "role": invite.role},
    )


def revoke_invite(
    db: Session,
    workspace_id: int,
    invite_id: int,
    *,
    actor_user_id: int,
) -> WorkspaceInvite:
    workspace = lock_actor_and_workspace_for_update(
        db,
        workspace_id,
        actor_user_id=actor_user_id,
    )
    _require_team_workspace(workspace)
    require_actor_role_after_workspace_lock(
        db,
        workspace_id,
        actor_user_id=actor_user_id,
        minimum_role="admin",
    )
    invite = (
        db.query(WorkspaceInvite)
        .filter(
            WorkspaceInvite.id == invite_id,
            WorkspaceInvite.workspace_id == workspace_id,
        )
        .populate_existing()
        .with_for_update()
        .first()
    )
    if invite is None:
        raise NotFoundError("Invite not found")
    if invite.accepted_at is not None:
        raise ConflictError("Accepted invites cannot be revoked")
    if invite.revoked_at is None:
        _revoke_locked_invite(
            db, invite, actor_user_id=actor_user_id, now=datetime.now(UTC)
        )
        db.flush()
    return invite


def _require_invite_creator_authority(
    db: Session,
    invite: WorkspaceInvite,
) -> None:
    inviter_query = (
        db.query(User)
        .filter(User.id == invite.created_by)
        .populate_existing()
    )
    inviter = inviter_query.first()
    if inviter is None or not inviter.is_active:
        raise ForbiddenError("Invite is no longer authorized by its creator")
    if inviter.is_superuser:
        return
    inviter_member = (
        db.query(WorkspaceMember)
        .filter(
            WorkspaceMember.workspace_id == invite.workspace_id,
            WorkspaceMember.user_id == inviter.id,
        )
        .populate_existing()
        .first()
    )
    if (
        inviter_member is None
        or ROLE_RANK.get(inviter_member.role, -1) < ROLE_RANK["admin"]
        or ROLE_RANK.get(invite.role, len(ROLE_RANK))
        > ROLE_RANK.get(inviter_member.role, -1)
    ):
        raise ForbiddenError("Invite is no longer authorized by its creator")


def get_open_invite(db: Session, token: str) -> WorkspaceInvite:
    invite = (
        db.query(WorkspaceInvite)
        .filter(WorkspaceInvite.token_hash == hash_invite_token(token))
        .first()
    )
    if (
        invite is None
        or invite.accepted_at is not None
        or invite.revoked_at is not None
    ):
        raise NotFoundError("Invite is invalid or already used")
    if invite.expires_at is not None and _aware(invite.expires_at) < datetime.now(UTC):
        raise NotFoundError("Invite has expired")
    workspace = require_workspace(db, invite.workspace_id)
    _require_team_workspace(workspace)
    _require_invite_creator_authority(db, invite)
    return invite


def accept_invite(
    db: Session,
    invite: WorkspaceInvite,
    user: User,
) -> WorkspaceMember:
    # Lock the accepting user and inviter together in ascending User.id order
    # before locking the workspace. Deactivation uses the same User -> Workspace
    # order, closing non-member superuser inviter races without lock cycles.
    lock_user_ids = sorted(
        {user.id, *([invite.created_by] if invite.created_by is not None else [])}
    )
    locked_users = {
        locked_user.id: locked_user
        for locked_user in (
            db.query(User)
            .filter(User.id.in_(lock_user_ids))
            .order_by(User.id)
            .populate_existing()
            .with_for_update()
            .all()
        )
    }
    accepting_user = locked_users.get(user.id)
    if accepting_user is None or not accepting_user.is_active:
        raise ForbiddenError("An inactive user cannot accept a workspace invite")

    # Membership and role changes serialize on the workspace row. Take that
    # canonical lock before the invite lock so acceptance cannot race an
    # inviter demotion/removal or an invite revocation.
    workspace = lock_workspace_for_update(db, invite.workspace_id)
    locked_invite = (
        db.query(WorkspaceInvite)
        .filter(
            WorkspaceInvite.id == invite.id,
            WorkspaceInvite.workspace_id == workspace.id,
        )
        .populate_existing()
        .with_for_update()
        .first()
    )
    if (
        locked_invite is None
        or locked_invite.accepted_at is not None
        or locked_invite.revoked_at is not None
    ):
        raise NotFoundError("Invite is invalid or already used")
    if locked_invite.expires_at is not None and _aware(locked_invite.expires_at) < datetime.now(
        UTC
    ):
        raise NotFoundError("Invite has expired")
    _require_team_workspace(workspace)

    # An invite is delegated authority, not a durable privilege grant. Recheck
    # the creator at acceptance time so removing, demoting, or deactivating the
    # inviter immediately invalidates outstanding invites. An active superuser
    # remains authorized without a workspace membership.
    # Refresh inviter authority without locking its User row. Deactivation
    # takes User locks before Workspace locks; taking the inverse order here
    # would deadlock. The held workspace lock still establishes whether invite
    # acceptance serialized before or after that authority change.
    _require_invite_creator_authority(db, locked_invite)

    member = get_member(db, locked_invite.workspace_id, accepting_user.id)
    if member is None:
        member = add_member(
            db,
            locked_invite.workspace_id,
            accepting_user.id,
            role=locked_invite.role,
        )
    elif ROLE_RANK[locked_invite.role] > ROLE_RANK[member.role]:
        member.role = locked_invite.role
    now = datetime.now(UTC)
    locked_invite.accepted_at = now
    locked_invite.accepted_by = accepting_user.id
    # The invite answers any request the user filed earlier. Left pending, it
    # could be approved long after they were removed again.
    _close_pending_join_requests(
        db,
        workspace.id,
        accepting_user.id,
        status="approved",
        decided_by=locked_invite.created_by,
        now=now,
    )
    _record_admin_event(
        db,
        event_type="workspace.invite_accepted",
        actor_user_id=accepting_user.id,
        target_user_id=accepting_user.id,
        workspace_id=workspace.id,
        details={"invite_id": locked_invite.id, "role": locked_invite.role},
    )
    db.flush()
    return member


def workspace_governance(db: Session, workspace_id: int) -> dict:
    workspace = require_workspace(db, workspace_id)
    return {
        "workspace_id": workspace.id,
        "workspace_kind": workspace.kind,
        "join_code": workspace.join_code,
        "default_invite_expiry_minutes": _default_invite_expiry_minutes(db),
    }


def rotate_join_code(
    db: Session,
    workspace_id: int,
    *,
    actor_user_id: int,
) -> Workspace:
    workspace = lock_actor_and_workspace_for_update(
        db,
        workspace_id,
        actor_user_id=actor_user_id,
    )
    _require_team_workspace(workspace)
    require_actor_role_after_workspace_lock(
        db,
        workspace_id,
        actor_user_id=actor_user_id,
        minimum_role="admin",
    )
    previous_code = workspace.join_code
    next_code = _new_join_code()
    while next_code == previous_code or (
        db.query(Workspace.id).filter(Workspace.join_code == next_code).first() is not None
    ):
        next_code = _new_join_code()
    workspace.join_code = next_code
    _record_admin_event(
        db,
        event_type="workspace.join_code_rotated",
        actor_user_id=actor_user_id,
        workspace_id=workspace_id,
    )
    db.flush()
    return workspace


def get_workspace_by_join_code(db: Session, join_code: str) -> Workspace:
    ws = db.query(Workspace).filter(Workspace.join_code == join_code).first()
    if ws is None:
        raise NotFoundError("No workspace found for that join code")
    return ws


def create_join_request(
    db: Session,
    workspace_id: int,
    user_id: int,
    *,
    message: str | None,
    expected_join_code: str | None = None,
) -> WorkspaceJoinRequest:
    applicant = (
        db.query(User)
        .filter(User.id == user_id)
        .populate_existing()
        .with_for_update()
        .first()
    )
    if applicant is None or not applicant.is_active:
        raise ForbiddenError("An inactive user cannot request to join a workspace")
    # Serialize with approval and membership changes so an approved member
    # cannot race a second pending request into existence.
    workspace = lock_workspace_for_update(db, workspace_id)
    if expected_join_code is not None and (
        workspace.join_code is None
        or not secrets.compare_digest(
            workspace.join_code.encode("utf-8"),
            expected_join_code.encode("utf-8"),
        )
    ):
        raise NotFoundError("No workspace found for that join code")
    _require_team_workspace(workspace)
    if get_member(db, workspace_id, user_id) is not None:
        raise ConflictError("You are already a member of this workspace")
    existing = (
        db.query(WorkspaceJoinRequest)
        .filter(
            WorkspaceJoinRequest.workspace_id == workspace_id,
            WorkspaceJoinRequest.user_id == user_id,
            WorkspaceJoinRequest.status == "pending",
        )
        .first()
    )
    if existing is not None:
        return existing
    req = WorkspaceJoinRequest(
        workspace_id=workspace_id,
        user_id=user_id,
        message=message,
    )
    try:
        with begin_savepoint(db):
            db.add(req)
            db.flush()
    except IntegrityError:
        # A concurrent request won the partial unique index. Treat applying to
        # join as idempotent and return that request after its transaction wins.
        existing = (
            db.query(WorkspaceJoinRequest)
            .filter(
                WorkspaceJoinRequest.workspace_id == workspace_id,
                WorkspaceJoinRequest.user_id == user_id,
                WorkspaceJoinRequest.status == "pending",
            )
            .first()
        )
        if existing is not None:
            return existing
        raise ConflictError("A pending join request already exists") from None
    return req


def list_pending_join_requests(
    db: Session,
    workspace_id: int,
) -> list[WorkspaceJoinRequest]:
    require_workspace(db, workspace_id)
    return (
        db.query(WorkspaceJoinRequest)
        .options(joinedload(WorkspaceJoinRequest.user))
        .filter(
            WorkspaceJoinRequest.workspace_id == workspace_id,
            WorkspaceJoinRequest.status == "pending",
        )
        .order_by(WorkspaceJoinRequest.id)
        .all()
    )


def decide_join_request(
    db: Session,
    request_id: int,
    *,
    approve: bool,
    decided_by: int,
) -> WorkspaceJoinRequest:
    candidate = db.get(WorkspaceJoinRequest, request_id)
    if candidate is None:
        raise NotFoundError("Join request not found")
    # Acquire User locks in ascending id order before locking the workspace so
    # join-request approval cannot deadlock against account deactivation.
    locked_users = {
        user.id: user
        for user in db.query(User)
        .filter(User.id.in_(sorted({decided_by, candidate.user_id})))
        .order_by(User.id)
        .populate_existing()
        .with_for_update()
        .all()
    }
    deciding_user = locked_users.get(decided_by)
    if deciding_user is None or not deciding_user.is_active:
        raise ForbiddenError("Workspace mutation actor is not active")
    workspace = lock_workspace_for_update(db, candidate.workspace_id)
    _require_team_workspace(workspace)
    require_actor_role_after_workspace_lock(
        db,
        workspace.id,
        actor_user_id=decided_by,
        minimum_role="admin",
    )
    req = (
        db.query(WorkspaceJoinRequest)
        .filter(
            WorkspaceJoinRequest.id == request_id,
            WorkspaceJoinRequest.workspace_id == workspace.id,
        )
        .populate_existing()
        .with_for_update()
        .first()
    )
    if req is None:
        raise NotFoundError("Join request not found")
    if req.status != "pending":
        raise ConflictError("Join request already decided")
    if approve:
        applicant = locked_users.get(req.user_id)
        if applicant is None:
            applicant = (
                db.query(User)
                .filter(User.id == req.user_id)
                .populate_existing()
                .first()
            )
        if applicant is None or not applicant.is_active:
            raise ConflictError("Cannot approve a join request for an inactive user")
    req.status = "approved" if approve else "rejected"
    req.decided_by = decided_by
    req.decided_at = datetime.now(UTC)
    if approve and get_member(db, req.workspace_id, req.user_id) is None:
        add_member(db, req.workspace_id, req.user_id, role="annotator")
    _record_admin_event(
        db,
        event_type="workspace.join_request_decided",
        actor_user_id=decided_by,
        target_user_id=req.user_id,
        workspace_id=workspace.id,
        details={"join_request_id": req.id, "status": req.status},
    )
    db.flush()
    return req
