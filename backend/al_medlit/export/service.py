import hashlib
import json
from collections.abc import Callable
from uuid import uuid4

from sqlalchemy.orm import Session

from al_medlit.core.exceptions import ConflictError, NotFoundError, ValidationError
from al_medlit.core.storage import ObjectNotFoundError, ObjectStorage
from al_medlit.export.formats import EvidenceBlocksJSONLFormat, TrainingWindowsJSONLFormat
from al_medlit.export.registry import ExportContext, export_formats
from al_medlit.export.schemas import ExportCreate
from al_medlit.lineage.models import AnnotationSet, CorpusSnapshot, ExportArtifact
from al_medlit.lineage.service import IterableBytesReader, register_export_artifact
from al_medlit.storage_reclaim import service as storage_reclaim_service
from al_medlit.training.windowing import WindowBuildError


def register_builtin_export_formats() -> None:
    for plugin in (EvidenceBlocksJSONLFormat(), TrainingWindowsJSONLFormat()):
        try:
            export_formats.register(plugin)
        except ValidationError as exc:
            if "already registered" not in exc.message:
                raise


def create_export(
    db: Session,
    storage: ObjectStorage,
    *,
    project_id: int,
    data: ExportCreate,
    actor_user_id: int | None,
    before_register: Callable[[], None] | None = None,
) -> ExportArtifact:
    register_builtin_export_formats()
    plugin = export_formats.get(data.format_key)
    annotation_set = (
        db.get(AnnotationSet, data.annotation_set_id) if data.annotation_set_id else None
    )
    snapshot = (
        db.get(CorpusSnapshot, data.corpus_snapshot_id)
        if data.corpus_snapshot_id
        else None
    )
    if data.annotation_set_id is not None and annotation_set is None:
        raise NotFoundError("Annotation set not found in project")
    if annotation_set is not None:
        if annotation_set.project_id != project_id:
            raise ValidationError("Annotation set is not in project")
        if (
            data.corpus_snapshot_id is not None
            and annotation_set.corpus_snapshot_id != data.corpus_snapshot_id
        ):
            raise ValidationError("annotation_set_id does not match corpus_snapshot_id")
        snapshot = annotation_set.corpus_snapshot
    if snapshot is None or snapshot.project_id != project_id:
        raise NotFoundError("Corpus snapshot not found in project")

    snapshot_id = snapshot.id
    annotation_set_id = annotation_set.id if annotation_set is not None else None
    context = ExportContext(
        db=db,
        project_id=project_id,
        corpus_snapshot=snapshot,
        annotation_set=annotation_set,
        options=data.options,
    )
    counter = [0]

    def chunks():
        try:
            for row in plugin.iter_rows(context):
                counter[0] += 1
                yield (
                    json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                    + "\n"
                ).encode("utf-8")
        except WindowBuildError as exc:
            raise ValidationError(str(exc)) from exc

    token = uuid4().hex
    file_name = data.file_name or f"{plugin.key}-{token[:8]}.{plugin.extension}"
    storage_key = f"projects/{project_id}/exports/{token}/data.{plugin.extension}"
    stored = storage.put_stream(
        storage_key,
        IterableBytesReader(chunks()),
        content_type=plugin.content_type,
    )
    if before_register is not None:
        # Clear any pre-I/O read snapshot so post-I/O locking and capability
        # validation observe fresh committed authorization state.
        db.rollback()
        try:
            before_register()
        except Exception as exc:
            db.rollback()
            if not storage_reclaim_service.storage_key_is_referenced(db, stored.key):
                storage_reclaim_service.record_orphaned_object(
                    db,
                    stored.key,
                    origin="export.create.authorization_revalidation",
                    error=exc,
                    commit=True,
                )
            raise
    return register_export_artifact(
        db,
        project_id=project_id,
        stored=stored,
        format_key=plugin.key,
        file_name=file_name,
        row_count=counter[0],
        actor_user_id=actor_user_id,
        corpus_snapshot_id=snapshot_id,
        annotation_set_id=annotation_set_id,
        metadata={**data.metadata_, "options": data.options},
    )


def verify_export(storage: ObjectStorage, export: ExportArtifact) -> None:
    digest = hashlib.sha256()
    size = 0
    try:
        for chunk in storage.iter_bytes(export.artifact.storage_key):
            digest.update(chunk)
            size += len(chunk)
    except ObjectNotFoundError as exc:
        raise NotFoundError("Export object not found") from exc
    if size != export.artifact.size_bytes or digest.hexdigest() != export.artifact.content_hash:
        raise ConflictError("Export object checksum does not match immutable metadata")


def list_exports(
    db: Session,
    project_id: int,
    *,
    limit: int = 100,
    offset: int = 0,
) -> list[ExportArtifact]:
    safe_offset = max(offset, 0)
    safe_limit = min(max(limit, 1), 500)
    return (
        db.query(ExportArtifact)
        .filter(ExportArtifact.project_id == project_id)
        .order_by(ExportArtifact.created_at.desc(), ExportArtifact.id.desc())
        .offset(safe_offset)
        .limit(safe_limit)
        .all()
    )


def get_export(db: Session, export_id: int) -> ExportArtifact:
    export = db.get(ExportArtifact, export_id)
    if export is None:
        raise NotFoundError("Export not found")
    return export
