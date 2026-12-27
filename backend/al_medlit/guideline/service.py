from sqlalchemy.orm import Session

from al_medlit.core.exceptions import NotFoundError, ValidationError
from al_medlit.guideline.models import GuidelineVersion
from al_medlit.guideline.schemas import GuidelineVersionCreate
from al_medlit.project.models import Project


def create_guideline_version(
    db: Session,
    data: GuidelineVersionCreate,
    *,
    commit: bool = True,
) -> GuidelineVersion:
    payload = data.model_dump()
    project = (
        db.query(Project)
        .filter(Project.id == payload["project_id"])
        .populate_existing()
        .with_for_update()
        .first()
    )
    if project is None:
        raise ValidationError(f"Project {payload['project_id']} not found")

    if payload.get("status") == "active":
        (
            db.query(GuidelineVersion)
            .filter(
                GuidelineVersion.project_id == payload["project_id"],
                GuidelineVersion.status == "active",
            )
            .update({"status": "superseded"}, synchronize_session="fetch")
        )

    version = GuidelineVersion(**payload)
    db.add(version)
    if commit:
        db.commit()
        db.refresh(version)
    else:
        db.flush()
    return version


def activate_guideline_version(
    db: Session,
    guideline_id: int,
    *,
    project_id: int | None = None,
    commit: bool = True,
) -> GuidelineVersion:
    guideline = db.get(GuidelineVersion, guideline_id)
    if guideline is None or (project_id is not None and guideline.project_id != project_id):
        raise NotFoundError("Guideline version not found")

    project = (
        db.query(Project)
        .filter(Project.id == guideline.project_id)
        .populate_existing()
        .with_for_update()
        .first()
    )
    if project is None:
        raise NotFoundError("Guideline version not found")

    locked_guideline = (
        db.query(GuidelineVersion)
        .filter(
            GuidelineVersion.id == guideline_id,
            GuidelineVersion.project_id == project.id,
        )
        .populate_existing()
        .with_for_update()
        .first()
    )
    if locked_guideline is None:
        raise NotFoundError("Guideline version not found")

    (
        db.query(GuidelineVersion)
        .filter(
            GuidelineVersion.project_id == project.id,
            GuidelineVersion.status == "active",
            GuidelineVersion.id != locked_guideline.id,
        )
        .update({"status": "superseded"}, synchronize_session="fetch")
    )
    locked_guideline.status = "active"

    if commit:
        db.commit()
        db.refresh(locked_guideline)
    else:
        db.flush()
    return locked_guideline


def list_guideline_versions(db: Session, project_id: int) -> list[GuidelineVersion]:
    return (
        db.query(GuidelineVersion)
        .filter(GuidelineVersion.project_id == project_id)
        .order_by(GuidelineVersion.created_at.desc())
        .all()
    )


def get_active_guideline(db: Session, project_id: int) -> GuidelineVersion | None:
    return (
        db.query(GuidelineVersion)
        .filter(GuidelineVersion.project_id == project_id, GuidelineVersion.status == "active")
        .order_by(GuidelineVersion.created_at.desc())
        .first()
    )
