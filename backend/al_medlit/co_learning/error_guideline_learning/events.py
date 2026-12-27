import logging
from collections.abc import Callable
from typing import cast

from sqlalchemy import String, literal
from sqlalchemy.orm import Session

from al_medlit.annotation.models import AnnotationCorrection
from al_medlit.co_learning.error_guideline_learning.service import upsert_pattern_from_correction
from al_medlit.core.database import SessionLocal, begin_savepoint
from al_medlit.core.events import event_bus
from al_medlit.lineage.models import CorpusSnapshot, CorpusSnapshotDocument
from al_medlit.project.models import Project
from al_medlit.workflow.models import DatasetItem, TaskVersion
from al_medlit.workflow.services.holdout_queries import json_positive_int_str_member
from al_medlit.workflow.services.holdouts import protected_dataset_item_ids
from al_medlit.workspace.capability_service import effective_capabilities_for_workspace

logger = logging.getLogger(__name__)

SessionFactory = Callable[[], Session]

_state: dict[str, object] = {
    "session_factory": SessionLocal,
    "event_handlers_registered": False,
}


def set_event_session_factory(session_factory: SessionFactory) -> None:
    _state["session_factory"] = session_factory


def reset_event_session_factory() -> None:
    set_event_session_factory(SessionLocal)


def _process_correction_event(db: Session, correction_id: int, *, commit: bool) -> bool:
    correction = db.get(AnnotationCorrection, correction_id)
    if correction is None:
        return False
    project = db.get(Project, correction.project_id)
    if project is None or "co_learning" not in effective_capabilities_for_workspace(
        db, project.workspace_id
    ):
        return False
    if (
        db.query(CorpusSnapshotDocument.id)
        .join(CorpusSnapshot)
        .filter(
            CorpusSnapshot.project_id == project.id,
            CorpusSnapshotDocument.document_id == correction.document_id,
            CorpusSnapshotDocument.split == "test",
        )
        .first()
        is not None
    ):
        return False
    items = (
        db.query(DatasetItem)
        .filter(
            DatasetItem.project_id == project.id,
            json_positive_int_str_member(db, DatasetItem.payload, "document_id")
            == literal(str(correction.document_id), type_=String()),
        )
        .all()
    )
    if items and any(
        protected_dataset_item_ids(db, items, task_id)
        for (task_id,) in db.query(TaskVersion.id).filter(
            TaskVersion.project_id == project.id
        )
    ):
        return False
    upsert_pattern_from_correction(db, correction, commit=commit)
    return True


def handle_annotation_correction_created(payload: dict) -> None:
    """Event handler that turns a correction into an error pattern.

    Reuses the caller's active ``db`` session inside a savepoint when provided
    so PostgreSQL requests do not check out a second pool connection, while
    keeping the standalone session-factory path for asynchronous/direct callers.
    """

    correction_id = payload.get("correction_id")
    if correction_id is None:
        return

    caller_db = payload.get("db")
    if isinstance(caller_db, Session):
        try:
            with begin_savepoint(caller_db):
                wrote = _process_correction_event(
                    caller_db,
                    correction_id,
                    commit=False,
                )
            if wrote:
                caller_db.commit()
        except Exception:
            logger.exception(
                "Failed to upsert co-learning pattern for correction %s",
                correction_id,
            )
        return

    session_factory = cast(SessionFactory, _state["session_factory"])
    db = session_factory()
    try:
        _process_correction_event(db, correction_id, commit=True)
    finally:
        db.close()


def register_event_handlers() -> None:
    if _state["event_handlers_registered"]:
        return

    event_bus.subscribe("annotation.correction.created", handle_annotation_correction_created)
    _state["event_handlers_registered"] = True
