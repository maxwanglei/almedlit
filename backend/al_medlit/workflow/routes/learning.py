"""HTTP routes for the canonical learning workflow."""

from dataclasses import asdict

from fastapi import APIRouter, Depends, Query, Request, status
from sqlalchemy.orm import Session

from al_medlit.auth.dependencies import get_current_user
from al_medlit.auth.models import User
from al_medlit.co_learning.error_guideline_learning.error_schema import (
    error_taxonomy_presets,
)
from al_medlit.core.config import settings
from al_medlit.core.database import get_db
from al_medlit.core.exceptions import ServiceUnavailableError
from al_medlit.core.storage import get_object_storage
from al_medlit.training.tasks import (
    enqueue_feedback_scoring as _default_enqueue_feedback_scoring,
)
from al_medlit.workflow import schemas, service
from al_medlit.workflow.acquisition import (
    acquisition_utilities,
    certificate_evaluators,
    evaluate_project_certificates,
    operating_modes,
    sampling_laws,
    signal_producers,
)

from .shared import (
    _read,
    _write,
)

enqueue_feedback_scoring = _default_enqueue_feedback_scoring

router = APIRouter(tags=["workflow"])




@router.post(
    "/cycles",
    response_model=schemas.LearningCycleRead,
    status_code=status.HTTP_201_CREATED,
)
def create_cycle(
    payload: schemas.LearningCycleCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _write(
        db,
        current_user,
        payload.project_id,
        min_role="trainer",
        module="learning",
    )
    return service.create_learning_cycle(db, payload, current_user)


@router.get("/cycles", response_model=list[schemas.LearningCycleRead])
def list_cycles(
    project_id: int = Query(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _read(
        db,
        current_user,
        project_id,
        min_role="trainer",
        module=("learning", "activity"),
    )
    return service.list_learning_cycles(db, project_id)


@router.post("/cycles/{cycle_id}/transition", response_model=schemas.LearningCycleRead)
def transition_cycle(
    cycle_id: int,
    payload: schemas.CycleTransition,
    project_id: int = Query(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _write(
        db,
        current_user,
        project_id,
        min_role="trainer",
        module="learning",
    )
    return service.transition_learning_cycle(db, project_id, cycle_id, payload)


@router.post(
    "/selection-runs",
    response_model=schemas.SelectionRunRead,
    status_code=status.HTTP_201_CREATED,
)
def create_selection_run(
    payload: schemas.SelectionRunCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _write(
        db,
        current_user,
        payload.project_id,
        min_role="trainer",
        module="learning",
    )
    return service.create_selection_run(db, payload, current_user)


@router.get("/selection-runs", response_model=list[schemas.SelectionRunRead])
def list_selection_runs(
    project_id: int = Query(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _read(
        db,
        current_user,
        project_id,
        min_role="manager",
        module="learning",
    )
    return service.list_selection_runs(db, project_id)


@router.post(
    "/projects/{project_id}/selection-runs/{selection_run_id}/materialize",
    response_model=schemas.SelectionSetRead,
    status_code=status.HTTP_201_CREATED,
)
def materialize_selection_run(
    project_id: int,
    selection_run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    # Materialization acquires write authorization after its read-only ranking
    # phase, so CPU work does not hold actor or membership row locks.
    _read(
        db,
        current_user,
        project_id,
        min_role="trainer",
        module="learning",
    )
    return service.materialize_selection_run(
        db,
        project_id=project_id,
        selection_run_id=selection_run_id,
        actor=current_user,
    )


@router.post(
    "/selection-runs/sets",
    response_model=schemas.SelectionSetRead,
    status_code=status.HTTP_201_CREATED,
)
def create_selection_set(
    payload: schemas.SelectionSetCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _write(
        db,
        current_user,
        payload.project_id,
        min_role="trainer",
        module="learning",
    )
    return service.create_selection_set(db, payload, current_user)


@router.post(
    "/feedback-runs",
    response_model=schemas.FeedbackRunRead,
    status_code=status.HTTP_201_CREATED,
)
def create_feedback_run(
    payload: schemas.FeedbackRunCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    minimum_role = "manager" if payload.producer_type == "external_llm" else "trainer"
    _write(
        db,
        current_user,
        payload.project_id,
        min_role=minimum_role,
        module="learning",
    )
    return service.create_feedback_run(db, payload, current_user)


@router.get("/feedback-runs", response_model=list[schemas.FeedbackRunRead])
def list_feedback_runs(
    project_id: int = Query(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _read(
        db,
        current_user,
        project_id,
        min_role="trainer",
        module=("learning", "annotate"),
    )
    return service.list_feedback_runs(db, project_id)


@router.get(
    "/projects/{project_id}/feedback-runs/{feedback_run_id}",
    response_model=schemas.FeedbackRunRead,
)
def get_feedback_run(
    project_id: int,
    feedback_run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _read(
        db,
        current_user,
        project_id,
        min_role="trainer",
        module="learning",
    )
    return service.get_feedback_run(
        db,
        project_id=project_id,
        feedback_run_id=feedback_run_id,
    )


@router.post(
    "/projects/{project_id}/feedback-runs/{feedback_run_id}/materialize",
    response_model=schemas.FeedbackRunRead,
    status_code=status.HTTP_202_ACCEPTED,
)
def materialize_feedback_run(
    project_id: int,
    feedback_run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    request: Request = None,
):
    _write(
        db,
        current_user,
        project_id,
        min_role="trainer",
        module="learning",
    )
    dispatch = service.request_feedback_run_materialization(
        db,
        project_id=project_id,
        feedback_run_id=feedback_run_id,
        actor=current_user,
    )
    if dispatch.should_enqueue:
        run_id = dispatch.run.id
        if (
            settings.celery_task_always_eager
            and enqueue_feedback_scoring is _default_enqueue_feedback_scoring
        ):
            storage = None
            if (
                request is not None
                and get_object_storage in request.app.dependency_overrides
                and service.feedback_run_needs_object_storage(dispatch.run)
            ):
                storage = request.app.dependency_overrides[get_object_storage]()
            try:
                service.execute_feedback_scoring_run(
                    db,
                    storage,
                    feedback_run_id=run_id,
                )
            except Exception as exc:
                service.handle_feedback_scoring_dispatch_failure(
                    db,
                    run_id,
                    failure_code=type(exc).__name__[:80],
                    failure_reason=str(exc)[:4000] or "Feedback scoring execution failed",
                )
        else:
            try:
                enqueue_feedback_scoring(run_id)
            except Exception as exc:
                if service.handle_feedback_scoring_dispatch_failure(
                    db,
                    run_id,
                    failure_code="broker_dispatch_failed",
                    failure_reason=str(exc)[:4000] or "Feedback scoring dispatch failed",
                ):
                    raise ServiceUnavailableError(
                        "Feedback scoring worker queue is unavailable. Please retry."
                    ) from exc
        db.expire_all()
    return service.get_feedback_run(
        db,
        project_id=project_id,
        feedback_run_id=feedback_run_id,
    )


@router.post(
    "/feedback-runs/sets",
    response_model=schemas.FeedbackSetRead,
    status_code=status.HTTP_201_CREATED,
)
def create_feedback_set(
    payload: schemas.FeedbackSetCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    member = _write(
        db,
        current_user,
        payload.project_id,
        min_role="trainer",
        module="learning",
    )
    return service.create_feedback_set(db, payload, current_user, member=member)


@router.get("/feedback-runs/sets", response_model=list[schemas.FeedbackSetRead])
def list_feedback_sets(
    project_id: int = Query(...),
    feedback_run_id: int | None = Query(None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _read(
        db,
        current_user,
        project_id,
        min_role="trainer",
        module=("learning", "annotate"),
    )
    return service.list_feedback_sets(db, project_id, feedback_run_id)


@router.get(
    "/feedback-runs/candidates",
    response_model=list[schemas.FeedbackCandidateRead],
)
def list_feedback_candidates(
    project_id: int = Query(...),
    feedback_set_version_id: int = Query(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _read(
        db,
        current_user,
        project_id,
        min_role="manager",
        module="learning",
    )
    return service.list_feedback_candidates(db, project_id, feedback_set_version_id)


@router.get(
    "/acquisition/descriptors",
    response_model=schemas.AcquisitionDescriptorsRead,
)
def get_acquisition_descriptors(
    current_user: User = Depends(get_current_user),
):
    del current_user
    return {
        "operating_modes": [asdict(d) for d in operating_modes.list_descriptors()],
        "signal_producers": [asdict(d) for d in signal_producers.list_descriptors()],
        "acquisition_utilities": [asdict(d) for d in acquisition_utilities.list_descriptors()],
        "sampling_laws": [asdict(d) for d in sampling_laws.list_descriptors()],
        "certificate_evaluators": [asdict(d) for d in certificate_evaluators.list_descriptors()],
        "error_taxonomy_presets": [p.to_dict() for p in error_taxonomy_presets.list()],
    }


@router.post(
    "/projects/{project_id}/certificates/evaluate",
    response_model=schemas.CertificateEvaluateRead,
)
def evaluate_certificates(
    project_id: int,
    payload: schemas.CertificateEvaluateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _read(db, current_user, project_id, min_role="trainer", module="learning")
    return evaluate_project_certificates(
        db,
        project_id=project_id,
        round_ids=payload.round_ids,
        cycle_id=payload.cycle_id,
        split_map_id=payload.split_map_id,
        unit_mode=payload.unit_mode,
        estimator=payload.estimator,
        confidence_level=payload.confidence_level,
        target_error_ceiling=payload.target_error_ceiling,
        prior_round_ids=payload.prior_round_ids,
        prior_feedback_set_version_id=payload.prior_feedback_set_version_id,
        current_feedback_set_version_id=payload.current_feedback_set_version_id,
        max_expert_hours=payload.max_expert_hours,
        max_repeat_error_rate=payload.max_repeat_error_rate,
        flip_rate_plateau_threshold=payload.flip_rate_plateau_threshold,
    )
