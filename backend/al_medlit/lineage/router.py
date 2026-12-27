from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from al_medlit.auth.dependencies import get_current_user
from al_medlit.auth.models import User
from al_medlit.auth.tenancy import (
    assert_project_member,
    get_member_accessible_project_resource,
    has_assignment_bypass,
    lock_project_member_for_mutation,
)
from al_medlit.core.database import get_db
from al_medlit.core.storage import ObjectStorage, get_object_storage
from al_medlit.lineage import service
from al_medlit.lineage.models import AnnotationSet, CorpusSnapshot, LineageArtifact
from al_medlit.lineage.schemas import (
    AnnotationSetCreate,
    AnnotationSetRead,
    CorpusSnapshotCreate,
    CorpusSnapshotRead,
    LineageArtifactRead,
    LineageGraphRead,
)
from al_medlit.workspace.capability_dependencies import enforce_capability

router = APIRouter(tags=["lineage"])


@router.post(
    "/projects/{project_id}/corpus-snapshots",
    response_model=CorpusSnapshotRead,
)
def create_corpus_snapshot(
    project_id: int,
    payload: CorpusSnapshotCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    storage: ObjectStorage = Depends(get_object_storage),
):
    lock_project_member_for_mutation(
        db, current_user, project_id, min_role="manager", lock_workspace=True
    )
    enforce_capability(db, project_id=project_id, key="lineage")
    return service.freeze_corpus_snapshot(
        db,
        storage,
        project_id=project_id,
        data=payload,
        actor_user_id=current_user.id,
    )


@router.get(
    "/projects/{project_id}/corpus-snapshots",
    response_model=list[CorpusSnapshotRead],
)
def list_corpus_snapshots(
    project_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    assert_project_member(db, current_user, project_id, min_role="trainer")
    enforce_capability(db, project_id=project_id, key="lineage")
    return (
        db.query(CorpusSnapshot)
        .filter(CorpusSnapshot.project_id == project_id)
        .order_by(CorpusSnapshot.created_at.desc())
        .all()
    )


def _require_lineage_resource[T](
    db: Session,
    current_user: User,
    model: type[T],
    resource_id: int,
    *,
    detail: str,
) -> T:
    resource = get_member_accessible_project_resource(
        db,
        current_user,
        model,
        resource_id,
        detail=detail,
    )
    assert_project_member(db, current_user, resource.project_id, min_role="trainer")
    enforce_capability(db, project_id=resource.project_id, key="lineage")
    return resource


@router.get("/corpus-snapshots/{snapshot_id}", response_model=CorpusSnapshotRead)
def get_corpus_snapshot(
    snapshot_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return _require_lineage_resource(
        db,
        current_user,
        CorpusSnapshot,
        snapshot_id,
        detail="Corpus snapshot not found",
    )


@router.post(
    "/projects/{project_id}/annotation-sets",
    response_model=AnnotationSetRead,
)
def create_annotation_set(
    project_id: int,
    payload: AnnotationSetCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    storage: ObjectStorage = Depends(get_object_storage),
):
    lock_project_member_for_mutation(
        db, current_user, project_id, min_role="manager", lock_workspace=True
    )
    enforce_capability(db, project_id=project_id, key="lineage")
    return service.freeze_annotation_set(
        db,
        storage,
        project_id=project_id,
        data=payload,
        actor_user_id=current_user.id,
    )


@router.get(
    "/projects/{project_id}/annotation-sets",
    response_model=list[AnnotationSetRead],
)
def list_annotation_sets(
    project_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    assert_project_member(db, current_user, project_id, min_role="trainer")
    enforce_capability(db, project_id=project_id, key="lineage")
    return (
        db.query(AnnotationSet)
        .filter(AnnotationSet.project_id == project_id)
        .order_by(AnnotationSet.created_at.desc())
        .all()
    )


@router.get("/annotation-sets/{annotation_set_id}", response_model=AnnotationSetRead)
def get_annotation_set(
    annotation_set_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return _require_lineage_resource(
        db,
        current_user,
        AnnotationSet,
        annotation_set_id,
        detail="Annotation set not found",
    )


@router.get(
    "/lineage/artifacts/{artifact_id}/graph",
    response_model=LineageGraphRead,
)
def get_lineage_graph(
    artifact_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    root = _require_lineage_resource(
        db,
        current_user,
        LineageArtifact,
        artifact_id,
        detail="Lineage artifact not found",
    )
    member = assert_project_member(db, current_user, root.project_id, min_role="trainer")
    is_manager = has_assignment_bypass(current_user, member)
    artifacts, edges = service.lineage_graph(db, artifact_id)
    serialized_artifacts = [LineageArtifactRead.model_validate(item) for item in artifacts]
    if not is_manager:
        # Manifests can name protected holdout items; only managers may read them.
        serialized_artifacts = [
            item.model_copy(update={"manifest": None}) for item in serialized_artifacts
        ]
    return {
        "artifacts": serialized_artifacts,
        "edges": [
            {
                "id": edge.id,
                "upstream_artifact_id": edge.upstream_artifact_id,
                "downstream_artifact_id": edge.downstream_artifact_id,
                "relationship_type": edge.relationship_type,
                "metadata": edge.metadata_,
            }
            for edge in edges
        ],
    }
