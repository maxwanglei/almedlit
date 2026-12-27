import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from al_medlit.administration.router import (
    account_action_router,
    admin_router,
)
from al_medlit.annotation.router import router as annotation_router
from al_medlit.annotation.types import AnnotationValidationError
from al_medlit.annotation_workbench.router import router as annotation_workbench_router
from al_medlit.auth.dependencies import enforce_authentication
from al_medlit.auth.logging import ActionTokenAccessFilter
from al_medlit.auth.router import router as auth_router
from al_medlit.co_learning.error_guideline_learning.events import register_event_handlers
from al_medlit.co_learning.error_guideline_learning.router import (
    router as error_guideline_router,
)
from al_medlit.core.config import settings
from al_medlit.core.exceptions import APIError
from al_medlit.corpus.router import router as corpus_router
from al_medlit.evidence.router import router as evidence_router
from al_medlit.export.router import router as export_router
from al_medlit.guideline.router import router as guideline_router
from al_medlit.iaa.router import router as iaa_router
from al_medlit.importers.router import router as importers_router
from al_medlit.inference.router import router as inference_router
from al_medlit.lineage.router import router as lineage_router
from al_medlit.model_artifacts.quota_router import router as artifact_quota_router
from al_medlit.model_artifacts.router import router as model_artifact_router
from al_medlit.project.router import router as project_router
from al_medlit.storage_reclaim.maintenance import run_reclaim_loop
from al_medlit.submission.router import router as submission_router
from al_medlit.training.maintenance import (
    run_eager_scheduled_maintenance,
    run_training_reconciliation_loop,
)
from al_medlit.workflow.acquisition import load_external_acquisition_plugins
from al_medlit.workflow.router import router as workflow_router
from al_medlit.workspace import router as workspace_routes

API_PREFIX = "/api"


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    settings.validate_runtime_secrets()
    register_event_handlers()
    load_external_acquisition_plugins()
    maintenance_tasks = (
        [
            asyncio.create_task(run_reclaim_loop()),
            asyncio.create_task(run_training_reconciliation_loop()),
            asyncio.create_task(run_eager_scheduled_maintenance()),
        ]
        if settings.celery_task_always_eager
        else []
    )
    try:
        yield
    finally:
        for task in maintenance_tasks:
            task.cancel()
        await asyncio.gather(*maintenance_tasks, return_exceptions=True)


def _sanitize_for_utf8_json(value: Any) -> Any:
    """Escape lone UTF-16 surrogates so 422 validation payloads always encode as UTF-8."""
    if isinstance(value, str):
        try:
            value.encode("utf-8")
            return value
        except UnicodeEncodeError:
            return "".join(
                f"\\u{ord(ch):04x}" if 0xD800 <= ord(ch) <= 0xDFFF else ch
                for ch in value
            )
    if isinstance(value, list):
        return [_sanitize_for_utf8_json(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_for_utf8_json(item) for item in value]
    if isinstance(value, dict):
        return {
            _sanitize_for_utf8_json(k): _sanitize_for_utf8_json(v)
            for k, v in value.items()
        }
    return value


def create_app() -> FastAPI:
    access_logger = logging.getLogger("uvicorn.access")
    if not any(isinstance(item, ActionTokenAccessFilter) for item in access_logger.filters):
        access_logger.addFilter(ActionTokenAccessFilter())
    application = FastAPI(
        title="AL-MedLit Backend",
        description=(
            "Versioned NLP and LLM data, annotation, active-learning, training, "
            "evaluation, and guideline platform."
        ),
        version="0.1.0",
        lifespan=lifespan,
        dependencies=[Depends(enforce_authentication)],
    )

    @application.exception_handler(RequestValidationError)
    async def _handle_request_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": _sanitize_for_utf8_json(jsonable_encoder(exc.errors()))},
        )

    @application.exception_handler(APIError)
    async def _handle_api_error(_request: Request, exc: APIError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message},
        )

    @application.exception_handler(AnnotationValidationError)
    async def _handle_annotation_validation_error(
        _request: Request, exc: AnnotationValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": str(exc)},
        )

    @application.get("/health")
    def health() -> dict:
        return {"status": "ok", "service": "al-medlit-backend"}

    application.include_router(auth_router, prefix=API_PREFIX)
    application.include_router(admin_router, prefix=API_PREFIX)
    application.include_router(account_action_router, prefix=API_PREFIX)
    application.include_router(workspace_routes.router, prefix=API_PREFIX)
    application.include_router(workspace_routes.invite_router, prefix=API_PREFIX)
    application.include_router(workspace_routes.join_request_router, prefix=API_PREFIX)
    application.include_router(project_router, prefix=API_PREFIX)
    application.include_router(corpus_router, prefix=API_PREFIX)
    application.include_router(importers_router, prefix=API_PREFIX)
    application.include_router(annotation_router, prefix=API_PREFIX)
    application.include_router(annotation_workbench_router, prefix=API_PREFIX)
    application.include_router(evidence_router, prefix=API_PREFIX)
    application.include_router(lineage_router, prefix=API_PREFIX)
    application.include_router(model_artifact_router, prefix=API_PREFIX)
    application.include_router(artifact_quota_router, prefix=API_PREFIX)
    application.include_router(export_router, prefix=API_PREFIX)
    application.include_router(inference_router, prefix=API_PREFIX)
    application.include_router(iaa_router, prefix=API_PREFIX)
    application.include_router(submission_router, prefix=API_PREFIX)
    application.include_router(guideline_router, prefix=API_PREFIX)
    application.include_router(error_guideline_router, prefix=API_PREFIX)
    application.include_router(workflow_router, prefix=API_PREFIX)

    return application


app = create_app()
