from collections.abc import Callable

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from al_medlit.auth.dependencies import get_current_user
from al_medlit.auth.models import User
from al_medlit.auth.tenancy import assert_project_member, route_int
from al_medlit.core.database import get_db
from al_medlit.core.exceptions import ForbiddenError, NotFoundError
from al_medlit.project.models import Project
from al_medlit.workflow.access import enforce_project_module
from al_medlit.workspace.capability_service import effective_capabilities_for_workspace

# A workspace capability is usable in a project only while the project keeps at
# least one of these modules on.
CAPABILITY_MODULES: dict[str, tuple[str, ...]] = {
    "annotation": ("annotate",),
    "multi_annotator_iaa": ("annotate",),
    "training": ("train", "models"),
    "inference": ("models",),
    "active_learning": ("learning",),
    "co_learning": ("learning", "guidelines"),
    "lineage": ("data", "models", "activity"),
    "export": ("data",),
    "hpc_training": ("train", "models"),
    "llm_serving": ("models",),
}


def _workspace_id_for_project(db: Session, project_id: int) -> int:
    project = db.get(Project, project_id)
    if project is None:
        raise NotFoundError("Project not found")
    if project.workspace_id is None:
        raise NotFoundError("Project is not attached to a workspace")
    return project.workspace_id


def enforce_capability(
    db: Session,
    *,
    project_id: int,
    key: str,
    modules: tuple[str, ...] | None = None,
) -> None:
    """Require a workspace capability and a project module that exposes it.

    ``modules`` replaces the default for endpoints another module also reads.
    """
    workspace_id = _workspace_id_for_project(db, project_id)
    effective = effective_capabilities_for_workspace(db, workspace_id)
    if key not in effective:
        raise ForbiddenError(f"Capability '{key}' is not enabled for this workspace")
    enforce_project_module(db, project_id, modules or CAPABILITY_MODULES[key])


def require_capability(key: str) -> Callable[..., None]:
    """Build a dependency for routes with ``project_id`` in the path or query."""

    def _dependency(
        request: Request,
        db: Session = Depends(get_db),
        user: User = Depends(get_current_user),
    ) -> None:
        project_id = route_int(request, "project_id")
        assert_project_member(db, user, project_id)
        enforce_capability(db, project_id=project_id, key=key)

    return _dependency
