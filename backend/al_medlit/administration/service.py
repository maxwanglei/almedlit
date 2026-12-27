import hashlib
import logging
import secrets
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import and_, func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from al_medlit.administration.events import record_admin_event
from al_medlit.administration.models import AccountActionToken, InstancePolicy
from al_medlit.administration.policy import (
    DEFAULT_ACCOUNT_ACTION_EXPIRY_MINUTES,
    DEFAULT_INVITE_EXPIRY_MINUTES,
    get_effective_policy,
)
from al_medlit.administration.schemas import (
    AccountActionCompleteResponse,
    AccountActionLink,
    AccountActionPreview,
    AdminMembershipRead,
    AdminUserCreate,
    AdminUserCreateResponse,
    AdminUserDetail,
    AdminUserList,
    AdminUserSummary,
    InstanceSettingsRead,
    InstanceSettingsUpdate,
)
from al_medlit.auth.models import User
from al_medlit.auth.security import hash_password
from al_medlit.core.config import FORBIDDEN_BOOTSTRAP_ADMIN_PASSWORDS, settings
from al_medlit.core.exceptions import (
    ConflictError,
    ForbiddenError,
    NotFoundError,
    ValidationError,
)
from al_medlit.project.models import Project, TaskAssignment
from al_medlit.workspace.models import Workspace, WorkspaceJoinRequest, WorkspaceMember

logger = logging.getLogger(__name__)

ACCOUNT_ACTION_ACTIVATION = "activation"
ACCOUNT_ACTION_PASSWORD_RESET = "password_reset"
ACCOUNT_ACTION_PURPOSES = {
    ACCOUNT_ACTION_ACTIVATION,
    ACCOUNT_ACTION_PASSWORD_RESET,
}
MUTABLE_ASSIGNMENT_STATUSES = ("assigned", "in_progress", "blocked")
MUTABLE_ANNOTATION_ROUND_STATUSES = ("draft", "open")
OPEN_TRAINING_EXPERIMENT_STATUSES = (
    "queued",
    "submitted",
    "starting",
    "running",
    "cancel_requested",
)
OPEN_INFERENCE_RUN_STATUSES = ("queued", "submitted", "running")
OPEN_FEEDBACK_RUN_STATUSES = ("planned", "queued", "running")
UNUSABLE_PASSWORD_PREFIX = "!"


@dataclass(frozen=True, slots=True)
class _DetachedComputeProfile:
    id: int
    backend: str
    config: dict


@dataclass(frozen=True, slots=True)
class PendingRemoteInferenceCancel:
    run_id: int
    external_job_id: str
    profile: _DetachedComputeProfile


@dataclass(frozen=True, slots=True)
class CancelledComputeWork:
    training_run_count: int
    training_experiment_count: int
    inference_run_count: int
    remote_inference: list[PendingRemoteInferenceCancel]
    feedback_run_count: int = 0


def _aware(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _unusable_password_hash() -> str:
    return f"{UNUSABLE_PASSWORD_PREFIX}{secrets.token_urlsafe(32)}"


def _has_usable_password(user: User) -> bool:
    return not user.password_hash.startswith(UNUSABLE_PASSWORD_PREFIX)


def _lock_and_require_active_superuser(
    db: Session,
    actor_user_id: int,
    *,
    target_user_ids: Iterable[int] = (),
) -> tuple[User, list[User], dict[int, User]]:
    """Serialize and revalidate system-administration authority.

    Locking active superusers and every target in one identifier-ordered query
    provides a stable boundary for authority and last-superuser checks. It also
    gives all account and cross-service mutations one canonical User-row order.
    """

    target_ids = set(target_user_ids)
    authority_clause = and_(
        User.is_active.is_(True),
        User.is_superuser.is_(True),
    )
    lock_clause = (
        or_(authority_clause, User.id.in_(target_ids))
        if target_ids
        else authority_clause
    )
    locked_users = (
        db.query(User)
        .filter(lock_clause)
        .order_by(User.id)
        .populate_existing()
        .with_for_update()
        .all()
    )
    locked_by_id = {user.id: user for user in locked_users}
    actor = locked_by_id.get(actor_user_id)
    if actor is None or not actor.is_active or not actor.is_superuser:
        raise ForbiddenError("Active system administrator access is required")
    active_superusers = [
        user for user in locked_users if user.is_active and user.is_superuser
    ]
    return actor, active_superusers, locked_by_id


def _user_summary(db: Session, user: User, membership_count: int | None = None) -> AdminUserSummary:
    if membership_count is None:
        membership_count = (
            db.query(func.count(WorkspaceMember.id))
            .filter(WorkspaceMember.user_id == user.id)
            .scalar()
            or 0
        )
    return AdminUserSummary(
        id=user.id,
        username=user.username,
        display_name=user.display_name,
        email=user.email,
        is_active=user.is_active,
        is_initialized=_has_usable_password(user),
        is_superuser=user.is_superuser,
        last_login_at=user.last_login_at,
        membership_count=int(membership_count),
        created_at=user.created_at,
    )


def list_users(
    db: Session,
    *,
    actor_user_id: int,
    search: str | None,
    is_active: bool | None,
    is_superuser: bool | None,
    workspace_id: int | None,
    page: int,
    page_size: int,
) -> AdminUserList:
    query = db.query(User)
    cleaned_search = search.strip() if search else ""
    if cleaned_search:
        query = query.filter(
            or_(
                User.username.icontains(cleaned_search, autoescape=True),
                User.display_name.icontains(cleaned_search, autoescape=True),
                User.email.icontains(cleaned_search, autoescape=True),
            )
        )
    if is_active is not None:
        query = query.filter(User.is_active.is_(is_active))
    if is_superuser is not None:
        query = query.filter(User.is_superuser.is_(is_superuser))
    if workspace_id is not None:
        query = query.filter(
            User.memberships.any(WorkspaceMember.workspace_id == workspace_id)
        )

    total = query.order_by(None).count()
    rows = (
        query.outerjoin(WorkspaceMember, WorkspaceMember.user_id == User.id)
        .add_columns(func.count(WorkspaceMember.id).label("membership_count"))
        .group_by(User.id)
        .order_by(User.username, User.id)
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    # A superuser reads across every workspace by design -- assert_workspace_member
    # already mints an admin membership for one anywhere. Auditing the read is
    # therefore the control that applies here, not an authorization check: it is
    # what makes "who enumerated this workspace's roster" answerable afterwards.
    record_admin_event(
        db,
        event_type="directory.users_listed",
        actor_user_id=actor_user_id,
        workspace_id=workspace_id,
        details={
            "search": cleaned_search or None,
            "is_active": is_active,
            "is_superuser": is_superuser,
            "page": page,
            "page_size": page_size,
            "returned": len(rows),
            "total": total,
        },
    )
    return AdminUserList(
        items=[_user_summary(db, user, count) for user, count in rows],
        total=total,
        page=page,
        page_size=page_size,
    )


def _user_detail(db: Session, user_id: int) -> AdminUserDetail:
    """Build one account's detail payload without auditing the read.

    Mutation flows reuse this to render their response. They record their own
    event, and emitting a directory read alongside it would file a status change
    as if someone had browsed the directory.
    """

    user = db.get(User, user_id)
    if user is None:
        raise NotFoundError("User not found")
    membership_rows = (
        db.query(WorkspaceMember, Workspace)
        .join(Workspace, Workspace.id == WorkspaceMember.workspace_id)
        .filter(WorkspaceMember.user_id == user.id)
        .order_by(Workspace.name, Workspace.id)
        .all()
    )
    summary = _user_summary(db, user, len(membership_rows))
    return AdminUserDetail(
        **summary.model_dump(),
        memberships=[
            AdminMembershipRead(
                workspace_id=workspace.id,
                workspace_name=workspace.name,
                workspace_kind=workspace.kind,
                role=membership.role,
            )
            for membership, workspace in membership_rows
        ],
    )


def get_user_detail(db: Session, user_id: int, *, actor_user_id: int) -> AdminUserDetail:
    detail = _user_detail(db, user_id)
    # This response is the broadest read in the system: one account's full
    # membership graph across every workspace it belongs to. A superuser is
    # entitled to it by design, so the control that applies is recording who
    # took it, not refusing it.
    record_admin_event(
        db,
        event_type="directory.user_viewed",
        actor_user_id=actor_user_id,
        target_user_id=detail.id,
        details={"membership_count": len(detail.memberships)},
    )
    return detail


def get_instance_settings(db: Session) -> InstanceSettingsRead:
    policy = get_effective_policy(db)
    return InstanceSettingsRead(
        allow_self_registration=policy.allow_self_registration,
        default_invite_expiry_minutes=policy.default_invite_expiry_minutes,
        account_action_expiry_minutes=policy.account_action_expiry_minutes,
        deployment_profile=settings.deployment_profile,
        storage_backend=settings.storage_backend,
        storage_encryption=settings.storage_encryption_mode,
        task_execution="eager" if settings.celery_task_always_eager else "worker",
        jwt_lifetime_minutes=settings.jwt_expire_minutes,
    )


def update_instance_settings(
    db: Session,
    *,
    actor_user_id: int,
    updates: InstanceSettingsUpdate,
) -> InstanceSettingsRead:
    _lock_and_require_active_superuser(db, actor_user_id)
    policy = (
        db.query(InstancePolicy)
        .filter(InstancePolicy.id == 1)
        .populate_existing()
        .with_for_update()
        .first()
    )
    if policy is None:
        policy = InstancePolicy(
            id=1,
            allow_self_registration=None,
            default_invite_expiry_minutes=DEFAULT_INVITE_EXPIRY_MINUTES,
            account_action_expiry_minutes=DEFAULT_ACCOUNT_ACTION_EXPIRY_MINUTES,
        )
        db.add(policy)
        db.flush()

    before = get_effective_policy(db)
    fields = updates.model_fields_set
    if "allow_self_registration" in fields and updates.allow_self_registration is not None:
        policy.allow_self_registration = updates.allow_self_registration
    if (
        "default_invite_expiry_minutes" in fields
        and updates.default_invite_expiry_minutes is not None
    ):
        policy.default_invite_expiry_minutes = updates.default_invite_expiry_minutes
    if (
        "account_action_expiry_minutes" in fields
        and updates.account_action_expiry_minutes is not None
    ):
        policy.account_action_expiry_minutes = updates.account_action_expiry_minutes
    policy.updated_by = actor_user_id
    db.flush()
    after = get_effective_policy(db)
    record_admin_event(
        db,
        event_type="instance.policy_updated",
        actor_user_id=actor_user_id,
        details={
            "before": {
                "allow_self_registration": before.allow_self_registration,
                "default_invite_expiry_minutes": before.default_invite_expiry_minutes,
                "account_action_expiry_minutes": before.account_action_expiry_minutes,
            },
            "after": {
                "allow_self_registration": after.allow_self_registration,
                "default_invite_expiry_minutes": after.default_invite_expiry_minutes,
                "account_action_expiry_minutes": after.account_action_expiry_minutes,
            },
        },
    )
    return get_instance_settings(db)


def revoke_unused_account_actions(
    db: Session,
    user_id: int,
    *,
    now: datetime,
    purpose: str | None = None,
    except_id: int | None = None,
) -> int:
    query = db.query(AccountActionToken).filter(
        AccountActionToken.user_id == user_id,
        AccountActionToken.consumed_at.is_(None),
        AccountActionToken.revoked_at.is_(None),
    )
    if purpose is not None:
        query = query.filter(AccountActionToken.purpose == purpose)
    if except_id is not None:
        query = query.filter(AccountActionToken.id != except_id)
    actions = query.order_by(AccountActionToken.id).with_for_update().all()
    for action in actions:
        action.revoked_at = now
    return len(actions)


def _issue_account_action_locked(
    db: Session,
    *,
    actor_user_id: int,
    user: User,
    purpose: str,
) -> AccountActionLink:
    if purpose not in ACCOUNT_ACTION_PURPOSES:
        raise ValueError(f"Unknown account action purpose: {purpose}")
    now = datetime.now(UTC)
    revoke_unused_account_actions(db, user.id, now=now, purpose=purpose)
    raw_token = secrets.token_urlsafe(32)
    expiry_minutes = get_effective_policy(db).account_action_expiry_minutes
    expires_at = now + timedelta(minutes=expiry_minutes)
    action = AccountActionToken(
        user_id=user.id,
        purpose=purpose,
        token_hash=_token_hash(raw_token),
        created_by=actor_user_id,
        expires_at=expires_at,
    )
    db.add(action)
    db.flush()
    record_admin_event(
        db,
        event_type=f"account.{purpose}_link_created",
        actor_user_id=actor_user_id,
        target_user_id=user.id,
        details={"expires_at": expires_at.isoformat()},
    )
    return AccountActionLink(
        url=f"/account-actions#token={raw_token}",
        expires_at=expires_at,
        purpose=purpose,
    )


def create_inactive_user(
    db: Session,
    *,
    actor_user_id: int,
    data: AdminUserCreate,
) -> AdminUserCreateResponse:
    _lock_and_require_active_superuser(db, actor_user_id)
    username = data.username.strip()
    if not username:
        raise ConflictError("Username is required")
    if db.query(User).filter(User.username == username).first() is not None:
        raise ConflictError(f"Username {username!r} is already taken")
    user = User(
        username=username,
        email=data.email.strip() if data.email else None,
        password_hash=_unusable_password_hash(),
        display_name=data.display_name.strip(),
        is_active=False,
        is_superuser=False,
    )
    db.add(user)
    try:
        db.flush()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError(f"Username {username!r} is already taken") from exc
    record_admin_event(
        db,
        event_type="account.created",
        actor_user_id=actor_user_id,
        target_user_id=user.id,
        details={"initial_status": "inactive"},
    )
    action = _issue_account_action_locked(
        db,
        actor_user_id=actor_user_id,
        user=user,
        purpose=ACCOUNT_ACTION_ACTIVATION,
    )
    return AdminUserCreateResponse(user=_user_summary(db, user, 0), action=action)


def issue_activation_link(
    db: Session,
    *,
    actor_user_id: int,
    user_id: int,
) -> AccountActionLink:
    _actor, _active_superusers, locked_users = _lock_and_require_active_superuser(
        db,
        actor_user_id,
        target_user_ids=(user_id,),
    )
    user = locked_users.get(user_id)
    if user is None:
        raise NotFoundError("User not found")
    if user.is_active or _has_usable_password(user):
        raise ConflictError("Activation links are only available for uninitialized accounts")
    return _issue_account_action_locked(
        db,
        actor_user_id=actor_user_id,
        user=user,
        purpose=ACCOUNT_ACTION_ACTIVATION,
    )


def issue_password_reset_link(
    db: Session,
    *,
    actor_user_id: int,
    user_id: int,
) -> AccountActionLink:
    _actor, _active_superusers, locked_users = _lock_and_require_active_superuser(
        db,
        actor_user_id,
        target_user_ids=(user_id,),
    )
    user = locked_users.get(user_id)
    if user is None:
        raise NotFoundError("User not found")
    if not _has_usable_password(user):
        raise ConflictError("Password reset links require an initialized account")
    return _issue_account_action_locked(
        db,
        actor_user_id=actor_user_id,
        user=user,
        purpose=ACCOUNT_ACTION_PASSWORD_RESET,
    )


def _withdraw_user_assignments(
    db: Session,
    *,
    user_id: int,
    actor_user_id: int,
    now: datetime,
) -> tuple[int, list[int]]:
    from al_medlit.inference.models import InferenceRun
    from al_medlit.training.models import TrainingExperiment, TrainingJob
    from al_medlit.workflow.models import (
        AnnotationRound,
        FeedbackRun,
        ReviewCase,
        TrainingRun,
    )

    membership_workspace_ids = {
        workspace_id
        for (workspace_id,) in db.query(WorkspaceMember.workspace_id)
        .filter(WorkspaceMember.user_id == user_id)
        .all()
    }
    assignment_workspace_ids = {
        workspace_id
        for (workspace_id,) in db.query(Project.workspace_id)
        .join(TaskAssignment, TaskAssignment.project_id == Project.id)
        .filter(
            TaskAssignment.assignee_user_id == user_id,
            TaskAssignment.status.in_(MUTABLE_ASSIGNMENT_STATUSES),
        )
        .all()
    }
    review_case_workspace_ids = {
        workspace_id
        for (workspace_id,) in db.query(Project.workspace_id)
        .join(ReviewCase, ReviewCase.project_id == Project.id)
        .filter(
            ReviewCase.assigned_to_user_id == user_id,
            ReviewCase.status == "open",
        )
        .all()
    }
    join_request_workspace_ids = {
        workspace_id
        for (workspace_id,) in db.query(WorkspaceJoinRequest.workspace_id)
        .filter(
            WorkspaceJoinRequest.user_id == user_id,
            WorkspaceJoinRequest.status == "pending",
        )
        .all()
    }
    training_run_workspace_ids = {
        workspace_id
        for (workspace_id,) in db.query(Project.workspace_id)
        .join(TrainingRun, TrainingRun.project_id == Project.id)
        .filter(
            TrainingRun.created_by_user_id == user_id,
            TrainingRun.status.in_(("queued", "running")),
        )
        .all()
    }
    experiment_workspace_ids = {
        workspace_id
        for (workspace_id,) in db.query(Project.workspace_id)
        .join(TrainingExperiment, TrainingExperiment.project_id == Project.id)
        .outerjoin(TrainingJob, TrainingJob.experiment_id == TrainingExperiment.id)
        .filter(
            TrainingExperiment.created_by_user_id == user_id,
            or_(
                TrainingExperiment.status.in_(OPEN_TRAINING_EXPERIMENT_STATUSES),
                TrainingJob.status.in_(OPEN_TRAINING_EXPERIMENT_STATUSES),
            ),
        )
        .all()
    }
    inference_workspace_ids = {
        workspace_id
        for (workspace_id,) in db.query(Project.workspace_id)
        .join(InferenceRun, InferenceRun.project_id == Project.id)
        .filter(
            InferenceRun.created_by_user_id == user_id,
            InferenceRun.status.in_(OPEN_INFERENCE_RUN_STATUSES),
        )
        .all()
    }
    feedback_run_workspace_ids = {
        workspace_id
        for (workspace_id,) in db.query(Project.workspace_id)
        .join(FeedbackRun, FeedbackRun.project_id == Project.id)
        .filter(
            FeedbackRun.created_by_user_id == user_id,
            FeedbackRun.status.in_(OPEN_FEEDBACK_RUN_STATUSES),
        )
        .all()
    }
    mutable_round_rows = (
        db.query(
            AnnotationRound.id,
            Project.workspace_id,
            AnnotationRound.annotator_user_ids,
        )
        .join(Project, Project.id == AnnotationRound.project_id)
        .filter(AnnotationRound.status.in_(MUTABLE_ANNOTATION_ROUND_STATUSES))
        .all()
    )
    annotation_round_ids = sorted(
        round_id
        for round_id, _workspace_id, annotator_user_ids in mutable_round_rows
        if user_id in (annotator_user_ids or [])
    )
    annotation_round_workspace_ids = {
        workspace_id
        for round_id, workspace_id, annotator_user_ids in mutable_round_rows
        if round_id in annotation_round_ids and user_id in (annotator_user_ids or [])
    }
    workspace_ids = sorted(
        membership_workspace_ids
        | assignment_workspace_ids
        | review_case_workspace_ids
        | join_request_workspace_ids
        | training_run_workspace_ids
        | experiment_workspace_ids
        | inference_workspace_ids
        | feedback_run_workspace_ids
        | annotation_round_workspace_ids
    )
    if workspace_ids:
        (
            db.query(Workspace)
            .filter(Workspace.id.in_(workspace_ids))
            .order_by(Workspace.id)
            .populate_existing()
            .with_for_update()
            .all()
        )

    assignments = (
        db.query(TaskAssignment)
        .join(Project, Project.id == TaskAssignment.project_id)
        .filter(
            TaskAssignment.assignee_user_id == user_id,
            TaskAssignment.status.in_(MUTABLE_ASSIGNMENT_STATUSES),
        )
        .order_by(TaskAssignment.id)
        .populate_existing()
        .with_for_update(of=TaskAssignment)
        .all()
    )
    for assignment in assignments:
        prior_status = assignment.status
        metadata = dict(assignment.metadata_ or {})
        metadata["account_deactivation"] = {
            "reason": "user_deactivated",
            "user_id": user_id,
            "deactivated_by_user_id": actor_user_id,
            "withdrawn_at": now.isoformat(),
            "prior_status": prior_status,
        }
        assignment.metadata_ = metadata
        assignment.status = "withdrawn"
    return len(assignments), annotation_round_ids


def _unassign_user_annotation_rounds(
    db: Session,
    *,
    annotation_round_ids: list[int],
    user_id: int,
    actor_user_id: int,
    now: datetime,
    reason: str = "user_deactivated",
) -> list[int]:
    from al_medlit.workflow.models import AnnotationRound

    if not annotation_round_ids:
        return []
    round_rows = (
        db.query(AnnotationRound, Project.workspace_id)
        .join(Project, Project.id == AnnotationRound.project_id)
        .filter(
            AnnotationRound.id.in_(annotation_round_ids),
            AnnotationRound.status.in_(MUTABLE_ANNOTATION_ROUND_STATUSES),
        )
        .order_by(AnnotationRound.id)
        .populate_existing()
        .with_for_update(of=AnnotationRound)
        .all()
    )
    withdrawn_round_ids: list[int] = []
    for annotation_round, workspace_id in round_rows:
        assigned_user_ids = list(annotation_round.annotator_user_ids or [])
        if user_id not in assigned_user_ids:
            continue
        annotation_round.annotator_user_ids = [
            assigned_user_id
            for assigned_user_id in assigned_user_ids
            if assigned_user_id != user_id
        ]
        withdrawn_round_ids.append(annotation_round.id)
        record_admin_event(
            db,
            event_type="workflow.annotation_round_annotator_withdrawn",
            actor_user_id=actor_user_id,
            target_user_id=user_id,
            workspace_id=workspace_id,
            details={
                "reason": reason,
                "annotation_round_id": annotation_round.id,
                "project_id": annotation_round.project_id,
                "round_status": annotation_round.status,
                "withdrawn_at": now.isoformat(),
            },
        )
    return withdrawn_round_ids


def _unassign_user_review_cases(
    db: Session,
    *,
    user_id: int,
    actor_user_id: int,
    now: datetime,
) -> int:
    from al_medlit.workflow.models import ReviewCase

    review_cases = (
        db.query(ReviewCase)
        .filter(
            ReviewCase.assigned_to_user_id == user_id,
            ReviewCase.status == "open",
        )
        .order_by(ReviewCase.id)
        .populate_existing()
        .with_for_update()
        .all()
    )
    for review_case in review_cases:
        resolution = dict(review_case.resolution or {})
        resolution["account_deactivation"] = {
            "reason": "user_deactivated",
            "user_id": user_id,
            "deactivated_by_user_id": actor_user_id,
            "unassigned_at": now.isoformat(),
        }
        review_case.resolution = resolution
        review_case.assigned_to_user_id = None
    return len(review_cases)


def cancel_user_compute_work(
    db: Session,
    *,
    user_id: int,
    now: datetime,
    failure_code: str,
    reason: str,
    workspace_id: int | None = None,
) -> CancelledComputeWork:
    """Cancel the open training and inference work a departing user owns.

    ``workspace_id`` limits this to one workspace. The caller must commit before
    passing ``remote_inference`` to ``dispatch_remote_inference_cancels``.
    """

    from al_medlit.inference.models import InferenceRun
    from al_medlit.model_artifacts import quota as artifact_quota
    from al_medlit.model_artifacts.models import ArtifactStorageReservation
    from al_medlit.training.models import TrainingExperiment, TrainingJob
    from al_medlit.workflow.models import FeedbackRun, TrainingRun
    from al_medlit.workflow.services.training_runs import lock_training_run_for_mutation
    from al_medlit.workflow.services.workspace_training import (
        _archive_abandoned_training_candidate,
    )

    def owned(model):
        conditions = [model.created_by_user_id == user_id]
        if workspace_id is not None:
            conditions.append(
                model.project_id.in_(
                    select(Project.id).where(Project.workspace_id == workspace_id)
                )
            )
        return and_(*conditions)

    # Lock affected WorkspaceArtifactQuota rows in canonical ascending order
    # before locking TrainingRun, TrainingExperiment, or TrainingJob rows.
    run_quota_ws_ids = {
        ws_id
        for (ws_id,) in db.query(Project.workspace_id)
        .join(TrainingRun, TrainingRun.project_id == Project.id)
        .filter(
            owned(TrainingRun),
            TrainingRun.status.in_(("queued", "running")),
        )
        .all()
    }
    exp_quota_ws_ids = {
        ws_id
        for (ws_id,) in db.query(Project.workspace_id)
        .join(TrainingExperiment, TrainingExperiment.project_id == Project.id)
        .outerjoin(TrainingJob, TrainingJob.experiment_id == TrainingExperiment.id)
        .filter(
            owned(TrainingExperiment),
            or_(
                TrainingExperiment.status.in_(OPEN_TRAINING_EXPERIMENT_STATUSES),
                TrainingJob.status.in_(OPEN_TRAINING_EXPERIMENT_STATUSES),
            ),
        )
        .all()
    }
    job_reservation_ws_ids = {
        ws_id
        for (ws_id,) in db.query(ArtifactStorageReservation.workspace_id)
        .join(TrainingJob, TrainingJob.artifact_reservation_id == ArtifactStorageReservation.id)
        .join(TrainingExperiment, TrainingExperiment.id == TrainingJob.experiment_id)
        .filter(
            owned(TrainingExperiment),
            TrainingJob.status.in_(OPEN_TRAINING_EXPERIMENT_STATUSES),
        )
        .all()
    }
    for ws_id in sorted(run_quota_ws_ids | exp_quota_ws_ids | job_reservation_ws_ids):
        artifact_quota.lock_workspace_artifact_quota(db, workspace_id=ws_id)

    training_run_ids = [run_id for (run_id,) in db.query(TrainingRun.id).filter(
        owned(TrainingRun),
        TrainingRun.status.in_(("queued", "running")),
    ).order_by(TrainingRun.id)]
    training_run_count = 0
    for run_id in training_run_ids:
        run = lock_training_run_for_mutation(db, run_id)
        if run.status not in {"queued", "running"}:
            continue
        artifact_quota.release_owner_artifact_reservation(
            db, owner_type="training_run", owner_id=run.id,
            reason=f"Training {reason}",
        )
        run.status = "cancelled"
        run.completed_at = now
        run.failure_code = failure_code
        run.failure_reason = f"Training {reason}"
        _archive_abandoned_training_candidate(db, run, now=now)
        training_run_count += 1

    open_job_experiment_ids = select(TrainingJob.experiment_id).where(
        TrainingJob.status.in_(OPEN_TRAINING_EXPERIMENT_STATUSES)
    )
    open_experiments = (
        db.query(TrainingExperiment)
        .filter(
            owned(TrainingExperiment),
            or_(
                TrainingExperiment.status.in_(OPEN_TRAINING_EXPERIMENT_STATUSES),
                TrainingExperiment.id.in_(open_job_experiment_ids),
            ),
        )
        .order_by(TrainingExperiment.id)
        .populate_existing()
        .with_for_update()
        .all()
    )
    training_experiment_count = 0
    for experiment in open_experiments:
        open_jobs = (
            db.query(TrainingJob)
            .filter(
                TrainingJob.experiment_id == experiment.id,
                TrainingJob.status.in_(OPEN_TRAINING_EXPERIMENT_STATUSES),
            )
            .order_by(TrainingJob.id)
            .populate_existing()
            .with_for_update()
            .all()
        )
        for job in open_jobs:
            if job.artifact_reservation_id is not None:
                artifact_quota.release_artifact_reservation(
                    db,
                    reservation_id=job.artifact_reservation_id,
                    reason=f"Training {reason}",
                )
            job.status = "cancelled"
            job.completed_at = now
            job.failure_code = failure_code
            job.failure_reason = f"Training {reason}"
        if experiment.status in OPEN_TRAINING_EXPERIMENT_STATUSES:
            experiment.status = "cancelled"
            experiment.cancelled_at = now
            training_experiment_count += 1

    open_inference_runs = (
        db.query(InferenceRun)
        .filter(
            owned(InferenceRun),
            InferenceRun.status.in_(OPEN_INFERENCE_RUN_STATUSES),
        )
        .order_by(InferenceRun.id)
        .populate_existing()
        .with_for_update()
        .all()
    )
    remote_inference: list[PendingRemoteInferenceCancel] = []
    for inf_run in open_inference_runs:
        profile = inf_run.compute_profile
        if (
            inf_run.external_job_id is not None
            and profile is not None
            and profile.backend != "local"
        ):
            remote_inference.append(
                PendingRemoteInferenceCancel(
                    run_id=inf_run.id,
                    external_job_id=inf_run.external_job_id,
                    profile=_DetachedComputeProfile(
                        id=profile.id,
                        backend=profile.backend,
                        config=deepcopy(dict(profile.config or {})),
                    ),
                )
            )
        inf_run.status = "cancelled"
        inf_run.completed_at = now
        inf_run.failure_reason = f"Inference {reason}"

    open_feedback_runs = (
        db.query(FeedbackRun)
        .filter(
            owned(FeedbackRun),
            FeedbackRun.status.in_(OPEN_FEEDBACK_RUN_STATUSES),
        )
        .order_by(FeedbackRun.id)
        .populate_existing()
        .with_for_update()
        .all()
    )
    for feedback_run in open_feedback_runs:
        feedback_run.status = "failed"
        feedback_run.completed_at = now
        feedback_run.failure_code = failure_code
        feedback_run.failure_reason = f"Feedback scoring {reason}"

    return CancelledComputeWork(
        training_run_count=training_run_count,
        training_experiment_count=training_experiment_count,
        inference_run_count=len(open_inference_runs),
        remote_inference=remote_inference,
        feedback_run_count=len(open_feedback_runs),
    )


def dispatch_remote_inference_cancels(pending: Iterable[PendingRemoteInferenceCancel]) -> None:
    """Stop remote jobs after their cancellation committed, holding no locks."""

    from al_medlit.training.compute_profiles import build_compute_backend

    for item in pending:
        try:
            build_compute_backend(item.profile).cancel(item.external_job_id)
        except Exception as exc:
            logger.warning(
                "Best-effort remote cancel failed for inference run %s: %s",
                item.run_id,
                exc,
            )


def set_user_status(
    db: Session,
    *,
    actor_user_id: int,
    user_id: int,
    is_active: bool,
) -> AdminUserDetail:
    _actor, active_superusers, locked_users = _lock_and_require_active_superuser(
        db,
        actor_user_id,
        target_user_ids=(user_id,),
    )
    user = locked_users.get(user_id)
    if user is None:
        raise NotFoundError("User not found")
    if user.is_active == is_active:
        return _user_detail(db, user.id)

    if not is_active:
        if user.id == actor_user_id:
            raise ConflictError("You cannot deactivate your own account")
        if user.is_superuser and len(active_superusers) <= 1:
            raise ConflictError("The deployment must keep at least one active superuser")
        now = datetime.now(UTC)
        withdrawn_count, annotation_round_ids = _withdraw_user_assignments(
            db,
            user_id=user.id,
            actor_user_id=actor_user_id,
            now=now,
        )
        withdrawn_annotation_round_ids = _unassign_user_annotation_rounds(
            db,
            annotation_round_ids=annotation_round_ids,
            user_id=user.id,
            actor_user_id=actor_user_id,
            now=now,
        )
        unassigned_review_case_count = _unassign_user_review_cases(
            db,
            user_id=user.id,
            actor_user_id=actor_user_id,
            now=now,
        )
        pending_join_requests = (
            db.query(WorkspaceJoinRequest)
            .filter(
                WorkspaceJoinRequest.user_id == user.id,
                WorkspaceJoinRequest.status == "pending",
            )
            .order_by(WorkspaceJoinRequest.id)
            .populate_existing()
            .with_for_update()
            .all()
        )
        for join_request in pending_join_requests:
            join_request.status = "rejected"
            join_request.decided_by = actor_user_id
            join_request.decided_at = now
        rejected_join_request_count = len(pending_join_requests)

        cancelled = cancel_user_compute_work(
            db,
            user_id=user.id,
            now=now,
            failure_code="owner_deactivated",
            reason="owner deactivated",
        )
        revoked_action_count = revoke_unused_account_actions(db, user.id, now=now)
        user.is_active = False
        user.session_version += 1
        record_admin_event(
            db,
            event_type="account.deactivated",
            actor_user_id=actor_user_id,
            target_user_id=user.id,
            details={
                "withdrawn_assignment_count": withdrawn_count,
                "withdrawn_annotation_round_count": len(
                    withdrawn_annotation_round_ids
                ),
                "withdrawn_annotation_round_ids": withdrawn_annotation_round_ids,
                "unassigned_review_case_count": unassigned_review_case_count,
                "rejected_join_request_count": rejected_join_request_count,
                "cancelled_training_run_count": cancelled.training_run_count,
                "cancelled_training_experiment_count": cancelled.training_experiment_count,
                "cancelled_inference_run_count": cancelled.inference_run_count,
                "cancelled_feedback_run_count": cancelled.feedback_run_count,
                "revoked_account_action_count": revoked_action_count,
            },
        )
        db.flush()
        detail = _user_detail(db, user.id)
        # Commit DB state and release all locks before running SSH/Slurm cancel().
        db.commit()
        dispatch_remote_inference_cancels(cancelled.remote_inference)
        return detail
    else:
        if not _has_usable_password(user):
            raise ConflictError("Complete account activation before enabling this account")
        user.is_active = True
        record_admin_event(
            db,
            event_type="account.activated",
            actor_user_id=actor_user_id,
            target_user_id=user.id,
        )
    db.flush()
    return _user_detail(db, user.id)


def _valid_account_action(db: Session, token: str, *, for_update: bool) -> AccountActionToken:
    query = db.query(AccountActionToken).filter(AccountActionToken.token_hash == _token_hash(token))
    if for_update:
        query = query.populate_existing().with_for_update()
    action = query.first()
    now = datetime.now(UTC)
    if (
        action is None
        or action.purpose not in ACCOUNT_ACTION_PURPOSES
        or action.consumed_at is not None
        or action.revoked_at is not None
        or _aware(action.expires_at) <= now
    ):
        raise NotFoundError("Account action link is invalid or expired")
    return action


def _require_account_action_creator_authority(
    db: Session,
    action: AccountActionToken,
) -> None:
    if action.created_by is None:
        return
    issuer = (
        db.query(User)
        .filter(User.id == action.created_by)
        .populate_existing()
        .first()
    )
    if issuer is None or not issuer.is_active or not issuer.is_superuser:
        raise ForbiddenError("Account action link is no longer authorized by its creator")


def preview_account_action(db: Session, token: str) -> AccountActionPreview:
    action = _valid_account_action(db, token, for_update=False)
    _require_account_action_creator_authority(db, action)
    user = db.get(User, action.user_id)
    if user is None:
        raise NotFoundError("Account action link is invalid or expired")
    if action.purpose == ACCOUNT_ACTION_ACTIVATION:
        valid_state = not user.is_active and not _has_usable_password(user)
    else:
        valid_state = _has_usable_password(user)
    if not valid_state:
        raise NotFoundError("Account action link is invalid or expired")
    return AccountActionPreview(
        purpose=action.purpose,
        username=user.username,
        display_name=user.display_name,
        expires_at=action.expires_at,
    )


def complete_account_action(
    db: Session,
    *,
    token: str,
    password: str,
) -> AccountActionCompleteResponse:
    # Every account lifecycle path locks User rows in ascending User.id order
    # before AccountActionToken. The first lookup only discovers the subject and
    # issuer; after acquiring both User locks together we lock and fully
    # revalidate the token and issuer authority so replacement, reset, and
    # issuer deactivation cannot deadlock or consume stale authority.
    candidate = _valid_account_action(db, token, for_update=False)
    lock_user_ids = sorted(
        {
            candidate.user_id,
            *([candidate.created_by] if candidate.created_by is not None else []),
        }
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
    user = locked_users.get(candidate.user_id)
    if user is None:
        raise NotFoundError("Account action link is invalid or expired")
    action = _valid_account_action(db, token, for_update=True)
    if action.user_id != user.id or action.created_by != candidate.created_by:
        raise NotFoundError("Account action link is invalid or expired")
    _require_account_action_creator_authority(db, action)
    if action.purpose == ACCOUNT_ACTION_ACTIVATION:
        if user.is_active or _has_usable_password(user):
            raise NotFoundError("Account action link is invalid or expired")
        user.is_active = True
    elif not _has_usable_password(user):
        raise NotFoundError("Account action link is invalid or expired")

    if (
        user.is_superuser
        and user.username == settings.bootstrap_admin_username.strip()
        and password.strip() in FORBIDDEN_BOOTSTRAP_ADMIN_PASSWORDS
    ):
        raise ValidationError(
            "Bootstrap administrator password must not use a known default value"
        )

    now = datetime.now(UTC)
    user.password_hash = hash_password(password)
    user.session_version += 1
    action.consumed_at = now
    revoke_unused_account_actions(db, user.id, now=now, except_id=action.id)
    record_admin_event(
        db,
        event_type=f"account.{action.purpose}_completed",
        target_user_id=user.id,
    )
    db.flush()
    return AccountActionCompleteResponse(
        authenticated=user.is_active,
        purpose=action.purpose,
        user_id=user.id,
    )
