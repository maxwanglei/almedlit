"""Prediction endpoints with explicit inference access, independent of AL."""

import csv
import io
import json
import math
import re
from typing import Literal

from fastapi import APIRouter, Depends, Path, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from al_medlit.auth.dependencies import get_current_user
from al_medlit.auth.models import User
from al_medlit.auth.tenancy import assert_project_member, has_assignment_bypass
from al_medlit.core.database import get_db
from al_medlit.core.exceptions import ConflictError, ServiceUnavailableError
from al_medlit.project.models import Project
from al_medlit.training.tasks import enqueue_feedback_scoring
from al_medlit.workflow import access
from al_medlit.workflow import prediction_schemas as schemas
from al_medlit.workflow.services import predictions as service
from al_medlit.workflow.services.feedback_scoring import (
    handle_feedback_scoring_dispatch_failure,
    request_feedback_run_materialization,
)

router = APIRouter(tags=["predictions"])
_PG_INT64_MAX = 2**63 - 1
_SIGNED_NUMERIC_RE = re.compile(r"^-?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?$")


def _authorize(
    db: Session, user: User, project_id: int, *, write: bool = False, review: bool = False
) -> None:
    authorize = access.authorize_project_write if write else access.authorize_project_read
    authorize(db, user, project_id, min_role="manager" if review else "trainer", module="data")
    # Tuples mean ANY module; these must both be present.
    access.enforce_project_module(db, project_id, "models")
    project = db.get(Project, project_id)
    access.authorize_workspace_capability(
        db, user, project.workspace_id, capability="inference", min_role="trainer"
    )
    if review:
        access.enforce_project_module(db, project_id, "annotate")


def _dispatch(db: Session, user: User, project_id: int, run_id: int) -> dict:
    dispatch = request_feedback_run_materialization(
        db, project_id=project_id, feedback_run_id=run_id, actor=user
    )
    if dispatch.should_enqueue:
        dispatch_run_id = dispatch.run.id
        try:
            enqueue_feedback_scoring(dispatch_run_id)
        except Exception as exc:
            # The durable failed run can safely be redispatched using Retry.
            if handle_feedback_scoring_dispatch_failure(
                db,
                dispatch_run_id,
                failure_code="dispatch_failed",
                failure_reason=(
                    "The worker could not be reached. Retry this prediction run."
                ),
            ):
                raise ServiceUnavailableError(
                    "The prediction worker could not be reached. Retry this prediction run."
                ) from exc
        db.expire_all()
    return service.prediction_read(db, service.get_prediction_run(db, project_id, run_id))


@router.post(
    "/projects/{project_id}/prediction-runs",
    response_model=schemas.PredictionRunRead,
    status_code=202,
)
def create_prediction_run(
    project_id: int = Path(..., ge=1, le=_PG_INT64_MAX),
    payload: schemas.PredictionRunCreate = ...,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _authorize(db, current_user, project_id, write=True)
    run = service.create_prediction_run(db, project_id, payload, current_user)
    if run.status != "planned":
        return service.prediction_read(db, run)
    return _dispatch(db, current_user, project_id, run.id)


@router.get(
    "/projects/{project_id}/prediction-runs", response_model=list[schemas.PredictionRunRead]
)
def list_prediction_runs(
    project_id: int = Path(..., ge=1, le=_PG_INT64_MAX),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _authorize(db, current_user, project_id)
    return [
        service.prediction_read(db, run) for run in service.list_prediction_runs(db, project_id)
    ]


@router.get(
    "/projects/{project_id}/prediction-runs/{run_id}", response_model=schemas.PredictionRunRead
)
def get_prediction_run(
    project_id: int = Path(..., ge=1, le=_PG_INT64_MAX),
    run_id: int = Path(..., ge=1, le=_PG_INT64_MAX),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _authorize(db, current_user, project_id)
    return service.prediction_read(db, service.get_prediction_run(db, project_id, run_id))


@router.post(
    "/projects/{project_id}/prediction-runs/{run_id}/retry",
    response_model=schemas.PredictionRunRead,
    status_code=202,
)
def retry_prediction_run(
    project_id: int = Path(..., ge=1, le=_PG_INT64_MAX),
    run_id: int = Path(..., ge=1, le=_PG_INT64_MAX),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _authorize(db, current_user, project_id, write=True)
    run = service.get_prediction_run(db, project_id, run_id)
    if run.status not in {"failed", "planned", "queued"}:
        raise ConflictError("Only failed or queued prediction runs can be retried")
    return _dispatch(db, current_user, project_id, run.id)


@router.get(
    "/projects/{project_id}/prediction-runs/{run_id}/results",
    response_model=schemas.PredictionResultPage,
)
def prediction_results(
    project_id: int = Path(..., ge=1, le=_PG_INT64_MAX),
    run_id: int = Path(..., ge=1, le=_PG_INT64_MAX),
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _authorize(db, current_user, project_id)
    run = service.get_prediction_run(db, project_id, run_id)
    include_protected = has_assignment_bypass(
        current_user, assert_project_member(db, current_user, project_id)
    )
    items, visible_total = service.result_page(
        db,
        run,
        offset=offset,
        limit=limit,
        include_protected=include_protected,
    )
    return {
        "items": items,
        "total": visible_total,
        "offset": offset,
        "limit": limit,
    }


def _csv_cell(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and not math.isfinite(value):
            return "'" + str(value)
        return str(value)
    text = (
        json.dumps(value, ensure_ascii=False)
        if isinstance(value, (dict, list))
        else str(value if value is not None else "")
    )
    if _SIGNED_NUMERIC_RE.fullmatch(text):
        try:
            if math.isfinite(float(text)):
                return text
        except ValueError:
            pass
    # Downloaded text is untrusted spreadsheet content.
    if text.startswith(("=", "+", "-", "@", "\t", "\r")) or text.lstrip().startswith(
        ("=", "+", "-", "@")
    ):
        return "'" + text
    return text


@router.get("/projects/{project_id}/prediction-runs/{run_id}/download")
def download_predictions(
    project_id: int = Path(..., ge=1, le=_PG_INT64_MAX),
    run_id: int = Path(..., ge=1, le=_PG_INT64_MAX),
    format: Literal["csv", "jsonl"] = "csv",
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _authorize(db, current_user, project_id)
    run = service.get_prediction_run(db, project_id, run_id)
    include_protected = has_assignment_bypass(
        current_user, assert_project_member(db, current_user, project_id)
    )
    rows = service.iter_result_rows(db, run, include_protected=include_protected)

    def chunks():
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=list(schemas.PredictionResult.model_fields))
        if format == "csv":
            writer.writeheader()
            yield buffer.getvalue()
        for row in rows:
            if format == "jsonl":
                yield json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
            else:
                buffer.seek(0)
                buffer.truncate(0)
                writer.writerow({key: _csv_cell(value) for key, value in row.items()})
                yield buffer.getvalue()

    return StreamingResponse(
        chunks(),
        media_type="application/x-ndjson" if format == "jsonl" else "text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="predictions-{run.id}.{format}"',
            "Cache-Control": "no-store",
        },
    )


@router.post(
    "/projects/{project_id}/prediction-runs/{run_id}/review-round",
    response_model=schemas.PredictionReviewRead,
    status_code=201,
)
def create_prediction_review(
    project_id: int = Path(..., ge=1, le=_PG_INT64_MAX),
    run_id: int = Path(..., ge=1, le=_PG_INT64_MAX),
    payload: schemas.PredictionReviewCreate = ...,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _authorize(db, current_user, project_id, write=True, review=True)
    return service.create_review_round(db, project_id, run_id, payload, current_user)
