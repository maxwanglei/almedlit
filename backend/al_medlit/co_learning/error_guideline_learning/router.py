from fastapi import APIRouter, Body, Depends, Query
from sqlalchemy.orm import Session

from al_medlit.annotation.models import AnnotationCorrection
from al_medlit.auth.dependencies import get_current_user
from al_medlit.auth.models import User
from al_medlit.auth.tenancy import (
    assert_document_resource_access,
    get_member_accessible_project_resource,
    get_project_scoped_resource,
)
from al_medlit.co_learning.error_guideline_learning import service
from al_medlit.co_learning.error_guideline_learning.models import (
    ErrorPattern,
    GuidelineAtom,
)
from al_medlit.co_learning.error_guideline_learning.schemas import (
    ApproveGuidelineAtomRequest,
    ErrorPatternCreate,
    ErrorPatternRead,
    GuidelineAtomRead,
    MicroQuestionTemplateCreate,
    MicroQuestionTemplateRead,
    PatternToGuidelineRequest,
    TrainingActionCreate,
    TrainingActionRead,
)
from al_medlit.core.database import get_db
from al_medlit.core.exceptions import ForbiddenError, NotFoundError
from al_medlit.workflow import access
from al_medlit.workspace.capability_dependencies import (
    enforce_capability,
)

router = APIRouter(
    prefix="/co-learning/error-guideline",
    tags=["co-learning: error-guideline learning"],
)


def _enforce_project_access_and_capability(
    db: Session,
    current_user: User,
    project_id: int,
) -> None:
    # Co-learning surfaces aggregate correction-derived evidence across
    # annotators, so they are part of the manager/adjudication boundary.
    access.authorize_project_read(
        db,
        current_user,
        project_id,
        min_role="manager",
        module=("learning", "guidelines"),
    )
    enforce_capability(db, project_id=project_id, key="co_learning")


def _lock_project_access_and_capability(
    db: Session,
    current_user: User,
    project_id: int,
) -> None:
    access.authorize_project_write(
        db,
        current_user,
        project_id,
        min_role="manager",
        module=("learning", "guidelines"),
    )
    enforce_capability(db, project_id=project_id, key="co_learning")


@router.post("/patterns", response_model=ErrorPatternRead)
def create_error_pattern(
    payload: ErrorPatternCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _lock_project_access_and_capability(db, current_user, payload.project_id)
    return service.create_error_pattern(db, payload)


@router.get("/patterns", response_model=list[ErrorPatternRead])
def list_error_patterns(
    project_id: int = Query(...),
    status: str | None = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _enforce_project_access_and_capability(db, current_user, project_id)
    return service.list_error_patterns(db, project_id, status, limit=limit, offset=offset)


@router.post("/patterns/from-correction/{correction_id}", response_model=ErrorPatternRead)
def create_pattern_from_correction(
    correction_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    correction = get_member_accessible_project_resource(
        db,
        current_user,
        AnnotationCorrection,
        correction_id,
        detail="Correction not found",
    )
    _lock_project_access_and_capability(db, current_user, correction.project_id)
    correction = get_project_scoped_resource(
        db,
        AnnotationCorrection,
        correction_id,
        project_id=correction.project_id,
        detail="Correction not found",
    )
    assert_document_resource_access(
        db,
        current_user,
        project_id=correction.project_id,
        document_id=correction.document_id,
        min_role="manager",
    )
    return service.upsert_pattern_from_correction(db, correction)


@router.post("/patterns/{pattern_id}/draft-guideline-atom", response_model=GuidelineAtomRead)
def draft_guideline_atom(
    pattern_id: int,
    payload: PatternToGuidelineRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    pattern = get_member_accessible_project_resource(
        db,
        current_user,
        ErrorPattern,
        pattern_id,
        detail="ErrorPattern not found",
    )
    _lock_project_access_and_capability(db, current_user, pattern.project_id)
    get_project_scoped_resource(
        db,
        ErrorPattern,
        pattern_id,
        project_id=pattern.project_id,
        detail="ErrorPattern not found",
    )
    try:
        return service.draft_guideline_atom(
            db,
            pattern_id=pattern_id,
            manager_id=current_user.username,
            rule_text_override=payload.rule_text_override,
        )
    except ValueError as exc:
        raise NotFoundError(str(exc)) from exc


@router.get("/guideline-atoms", response_model=list[GuidelineAtomRead])
def list_guideline_atoms(
    project_id: int = Query(...),
    status: str | None = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _enforce_project_access_and_capability(db, current_user, project_id)
    return service.list_guideline_atoms(db, project_id, status, limit=limit, offset=offset)


@router.post("/guideline-atoms/{atom_id}/approve", response_model=GuidelineAtomRead)
def approve_guideline_atom(
    atom_id: int,
    payload: ApproveGuidelineAtomRequest | None = Body(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    del payload  # Acting approver is always derived from authenticated JWT current_user.
    atom = get_member_accessible_project_resource(
        db,
        current_user,
        GuidelineAtom,
        atom_id,
        detail="GuidelineAtom not found",
    )
    _lock_project_access_and_capability(db, current_user, atom.project_id)
    get_project_scoped_resource(
        db,
        GuidelineAtom,
        atom_id,
        project_id=atom.project_id,
        detail="GuidelineAtom not found",
    )
    try:
        return service.approve_guideline_atom(db, atom_id, current_user.username)
    except ValueError as exc:
        raise NotFoundError(str(exc)) from exc


@router.post("/guideline-atoms/{atom_id}/reject", response_model=GuidelineAtomRead)
def reject_guideline_atom(
    atom_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    atom = get_member_accessible_project_resource(
        db,
        current_user,
        GuidelineAtom,
        atom_id,
        detail="GuidelineAtom not found",
    )
    _lock_project_access_and_capability(db, current_user, atom.project_id)
    get_project_scoped_resource(
        db,
        GuidelineAtom,
        atom_id,
        project_id=atom.project_id,
        detail="GuidelineAtom not found",
    )
    try:
        return service.reject_guideline_atom(db, atom_id)
    except ValueError as exc:
        raise NotFoundError(str(exc)) from exc


@router.post("/training-actions", response_model=TrainingActionRead)
def create_training_action(
    payload: TrainingActionCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _lock_project_access_and_capability(db, current_user, payload.project_id)
    if payload.error_pattern_id is not None:
        get_project_scoped_resource(
            db,
            ErrorPattern,
            payload.error_pattern_id,
            project_id=payload.project_id,
            detail="ErrorPattern not found",
        )
    if payload.guideline_atom_id is not None:
        get_project_scoped_resource(
            db,
            GuidelineAtom,
            payload.guideline_atom_id,
            project_id=payload.project_id,
            detail="GuidelineAtom not found",
        )
    return service.create_training_action(db, payload)


@router.get("/training-actions", response_model=list[TrainingActionRead])
def list_training_actions(
    project_id: int = Query(...),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _enforce_project_access_and_capability(db, current_user, project_id)
    return service.list_training_actions(db, project_id, limit=limit, offset=offset)


@router.post("/micro-question-templates", response_model=MicroQuestionTemplateRead)
def create_micro_question_template(
    payload: MicroQuestionTemplateCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if payload.project_id is None:
        if payload.guideline_atom_id is None:
            locked_user = (
                db.query(User)
                .filter(User.id == current_user.id)
                .populate_existing()
                .with_for_update()
                .first()
            )
            if locked_user is None or not locked_user.is_active or not locked_user.is_superuser:
                raise ForbiddenError("Only superusers can create global micro-question templates")
            return service.create_micro_question_template(db, payload)
        atom = get_member_accessible_project_resource(
            db,
            current_user,
            GuidelineAtom,
            payload.guideline_atom_id,
            detail="GuidelineAtom not found",
        )
        payload = payload.model_copy(update={"project_id": atom.project_id})
        _lock_project_access_and_capability(db, current_user, payload.project_id)
        get_project_scoped_resource(
            db,
            GuidelineAtom,
            payload.guideline_atom_id,
            project_id=payload.project_id,
            detail="GuidelineAtom not found",
        )
        return service.create_micro_question_template(db, payload)

    _lock_project_access_and_capability(db, current_user, payload.project_id)
    if payload.guideline_atom_id is not None:
        get_project_scoped_resource(
            db,
            GuidelineAtom,
            payload.guideline_atom_id,
            project_id=payload.project_id,
            detail="GuidelineAtom not found",
        )
    return service.create_micro_question_template(db, payload)


@router.get("/micro-question-templates", response_model=list[MicroQuestionTemplateRead])
def list_micro_question_templates(
    project_id: int | None = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if project_id is not None:
        _enforce_project_access_and_capability(db, current_user, project_id)
    return service.list_micro_question_templates(db, project_id, limit=limit, offset=offset)
