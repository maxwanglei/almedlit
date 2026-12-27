"""HTTP routes for the canonical learning workflow."""

from collections.abc import Iterable
from typing import Literal

from sqlalchemy.orm import Session

from al_medlit.auth.models import User
from al_medlit.core.exceptions import ValidationError
from al_medlit.workflow import access
from al_medlit.workspace.models import WorkspaceMember

PG_INT64_MAX = 2**63 - 1


def _validate_project_id(project_id: int) -> None:
    if isinstance(project_id, bool) or project_id < 1 or project_id > PG_INT64_MAX:
        raise ValidationError(f"project_id must be between 1 and {PG_INT64_MAX}")


def _read(
    db: Session,
    user: User,
    project_id: int,
    *,
    min_role: str | None = None,
    module: str | tuple[str, ...],
) -> None:
    _validate_project_id(project_id)
    access.authorize_project_read(
        db,
        user,
        project_id,
        min_role=min_role,
        module=module,
    )


def _write(
    db: Session,
    user: User,
    project_id: int,
    *,
    min_role: str | None = "manager",
    module: str | tuple[str, ...],
    related_user_ids: Iterable[int] = (),
    lock_workspace: bool | Literal["share"] = False,
) -> WorkspaceMember:
    _validate_project_id(project_id)
    return access.authorize_project_write(
        db,
        user,
        project_id,
        min_role=min_role,
        module=module,
        related_user_ids=related_user_ids,
        lock_workspace=lock_workspace,
    )


def _workspace_training_read(
    db: Session,
    user: User,
    workspace_id: int,
) -> None:
    access.authorize_workspace_capability(
        db,
        user,
        workspace_id,
        capability="training",
        min_role="trainer",
    )


def _workspace_models_read(
    db: Session,
    user: User,
    workspace_id: int,
) -> None:
    access.authorize_workspace_capability(
        db,
        user,
        workspace_id,
        capability=("training", "inference", "lineage"),
        min_role="trainer",
    )


def _workspace_annotation_read(
    db: Session,
    user: User,
    workspace_id: int,
) -> None:
    access.authorize_workspace_capability(
        db,
        user,
        workspace_id,
        capability="annotation",
    )
