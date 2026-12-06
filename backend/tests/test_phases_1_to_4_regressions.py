"""Regression tests for Phases 1-4 fixes across auth, tenancy, annotation, evidence,
lineage, IAA, artifacts, and PubMed streaming."""

from __future__ import annotations

import gzip
import io
import json
import os
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from al_medlit.administration import service as admin_service
from al_medlit.administration.models import InstancePolicy
from al_medlit.administration.schemas import AdminUserCreate
from al_medlit.annotation.models import Annotation, AnnotationCorrection
from al_medlit.annotation.schemas import AnnotationCorrectionRead, AnnotationRead
from al_medlit.annotation_workbench import service as workbench_service
from al_medlit.auth.models import User
from al_medlit.auth.security import create_access_token, hash_password
from al_medlit.co_learning.error_guideline_learning import (
    service as error_guideline_service,
)
from al_medlit.core.config import DEFAULT_BOOTSTRAP_ADMIN_PASSWORD, settings
from al_medlit.core.exceptions import ConflictError, ForbiddenError, ValidationError
from al_medlit.corpus import segmentation
from al_medlit.corpus import service as corpus_service
from al_medlit.corpus.models import DocumentSentence
from al_medlit.corpus.schemas import DocumentCreate, DocumentRead
from al_medlit.evidence import service as evidence_service
from al_medlit.evidence.models import (
    EvidenceBlockAnnotation,
    EvidenceReviewCoverage,
    EvidenceTarget,
    EvidenceTargetVersion,
)
from al_medlit.evidence.schemas import EvidenceAdjudicationCreate
from al_medlit.guideline.models import GuidelineVersion
from al_medlit.iaa import service as iaa_service
from al_medlit.importers import pubmed
from al_medlit.inference.models import InferenceRun
from al_medlit.lineage import service as lineage_service
from al_medlit.lineage.models import CorpusSnapshotDocument, LineageArtifact
from al_medlit.lineage.schemas import (
    AnnotationSetCreate,
    CorpusSnapshotCreate,
    CorpusSnapshotDocumentCreate,
)
from al_medlit.model_artifacts import quota as artifact_quota
from al_medlit.model_artifacts import service as model_artifacts_service
from al_medlit.model_artifacts.schemas import ArtifactPackageCreate
from al_medlit.model_artifacts.service import PackageFileUpload
from al_medlit.project.models import Project, ProjectTask, TaskAssignment
from al_medlit.project.schemas import (
    LabelDef,
    LabelSet,
    ProjectRead,
    ProjectTaskUpdate,
    TaskAssignmentRead,
)
from al_medlit.storage_reclaim.models import OrphanedStorageObject
from al_medlit.submission import service as submission_service
from al_medlit.submission.schemas import SubmissionCreate
from al_medlit.training.models import (
    ComputeProfile,
    ModelCheckpoint,
    TrainingExperiment,
    TrainingJob,
)
from al_medlit.workspace import service as workspace_service


def _auth_header(user: User) -> dict[str, str]:
    token = create_access_token(user.id, session_version=user.session_version)
    return {"Authorization": f"Bearer {token}"}


def _make_user(
    db: Session,
    username: str,
    *,
    is_active: bool = True,
    is_superuser: bool = False,
) -> User:
    user = User(
        username=username,
        password_hash=hash_password("pw-secure-12345"),
        display_name=username,
        email=f"{username}@example.test",
        is_active=is_active,
        is_superuser=is_superuser,
    )
    db.add(user)
    db.flush()
    return user


def _make_evidence_project(db: Session, *, owner: User, team: bool = True):
    workspace = (
        workspace_service.create_team_workspace(db, owner, f"{owner.username}-team")
        if team
        else workspace_service.create_personal_workspace(db, owner)
    )
    project = Project(name="Reg Project", workspace_id=workspace.id)
    task = ProjectTask(project=project, annotation_type="evidence_block", display_name="Evidence")
    guideline = GuidelineVersion(project=project, version_label="v1", markdown="Mark evidence.")
    db.add_all([project, task, guideline])
    db.flush()
    target = EvidenceTarget(project_id=project.id, task_id=task.id, key="benefit", name="Benefit")
    target_version = EvidenceTargetVersion(version_number=1, text="Does treatment help?")
    target.versions.append(target_version)
    db.add(target)
    db.flush()
    evidence_service.activate_target(db, project.id, target.id, target_version.id)
    return workspace, project, task, guideline, target, target_version


def test_bootstrap_admin_password_rejected_and_deactivation_cleans_up_resources(
    db: Session,
    object_storage,
):
    root_admin = _make_user(db, "root-admin", is_superuser=True)
    bootstrap_name = settings.bootstrap_admin_username.strip()
    created_bootstrap = admin_service.create_inactive_user(
        db,
        actor_user_id=root_admin.id,
        data=AdminUserCreate(
            username=bootstrap_name,
            display_name="Bootstrap Admin",
        ),
    )
    bootstrap_user = db.get(User, created_bootstrap.user.id)
    bootstrap_user.is_superuser = True
    db.commit()

    token = created_bootstrap.action.url.split("#token=", 1)[1]
    with pytest.raises(ValidationError, match="known default value"):
        admin_service.complete_account_action(
            db,
            token=token,
            password=DEFAULT_BOOTSTRAP_ADMIN_PASSWORD,
        )

    owner = _make_user(db, "team-owner")
    worker = _make_user(db, "offboard-worker")
    ws, project, task, guideline, _target, target_version = _make_evidence_project(
        db, owner=owner, team=True
    )
    target_ws = workspace_service.create_team_workspace(db, owner, "Join Target")
    join_req = workspace_service.create_join_request(
        db, target_ws.id, worker.id, message="let me in"
    )

    doc = corpus_service.create_document(
        db, DocumentCreate(project_id=project.id, text="Sentence one.")
    )
    structure = doc.active_structure_version
    snapshot = lineage_service.freeze_corpus_snapshot(
        db,
        object_storage,
        project_id=project.id,
        actor_user_id=owner.id,
        data=CorpusSnapshotCreate(
            name="snap-offboard",
            documents=[
                CorpusSnapshotDocumentCreate(
                    document_id=doc.id,
                    structure_version_id=structure.id,
                    source_hash=structure.source_hash,
                    group_key="doc",
                )
            ],
        ),
    )
    stored_export = object_storage.put_bytes(
        f"projects/{project.id}/exports/dummy.jsonl", b"{}"
    )
    lineage_art = LineageArtifact(
        project_id=project.id,
        artifact_type="model_checkpoint",
        schema_version="1.0",
        content_hash="a" * 64,
        storage_key=f"projects/{project.id}/lineage/dummy.bin",
        content_type="application/octet-stream",
        size_bytes=2,
        manifest={},
        created_by_user_id=owner.id,
    )
    if stored_export is None:  # put_bytes returns None on LocalObjectStorage
        object_storage.put_bytes(lineage_art.storage_key, b"ok")
    db.add(lineage_art)
    db.flush()

    # Use AnnotationSet with minimal direct rows via coverage so we don't duplicate freezing rules.
    profile = ComputeProfile(
        project_id=project.id,
        name="local-cpu",
        backend="local",
        status="active",
        created_by_user_id=owner.id,
    )
    db.add(profile)
    db.flush()

    # Create a frozen annotation set via coverage
    sentence = db.query(DocumentSentence).filter_by(structure_version_id=structure.id).one()
    db.add_all(
        [
            EvidenceReviewCoverage(
                project_id=project.id,
                document_id=doc.id,
                structure_version_id=structure.id,
                target_version_id=target_version.id,
                guideline_version_id=guideline.id,
                reviewer_user_id=owner.id,
                start_sentence_id=sentence.id,
                end_sentence_id=sentence.id,
                start_sentence_ordinal=0,
                end_sentence_ordinal=0,
            ),
            TaskAssignment(
                project_id=project.id,
                task_id=task.id,
                document_id=doc.id,
                structure_version_id=structure.id,
                target_version_id=target_version.id,
                guideline_version_id=guideline.id,
                assignee_user_id=owner.id,
                annotator_id=owner.username,
                assignment_scope_key=f"target:{target_version.id}",
                status="adjudicated",
            ),
        ]
    )
    db.commit()
    ann_set = lineage_service.freeze_annotation_set(
        db,
        object_storage,
        project_id=project.id,
        actor_user_id=owner.id,
        data=AnnotationSetCreate(
            name="offboard-set",
            corpus_snapshot_id=snapshot.id,
            target_version_ids=[target_version.id],
            guideline_version_ids=[guideline.id],
        ),
    )

    exp = TrainingExperiment(
        project_id=project.id,
        annotation_set_id=ann_set.id,
        compute_profile_id=profile.id,
        name="worker-exp",
        model_type="evidence_transformer",
        mode="binary",
        status="running",
        idempotency_key="exp-offboard-1",
        created_by_user_id=worker.id,
    )
    db.add(exp)
    db.flush()
    reservation = artifact_quota.reserve_artifact_bytes(
        db,
        project_id=project.id,
        owner_type="training_job",
        owner_id=101,
        idempotency_key="res-offboard-1",
        requested_bytes=1024,
        actor_user_id=worker.id,
    )
    job = TrainingJob(
        experiment_id=exp.id,
        compute_profile_id=profile.id,
        artifact_reservation_id=reservation.id,
        status="running",
        idempotency_key="job-offboard-1",
    )
    ckpt = ModelCheckpoint(
        project_id=project.id,
        training_job_id=None,
        artifact_id=lineage_art.id,
        model_type="evidence_transformer",
        training_mode="binary",
        max_context_tokens=512,
    )
    db.add_all([job, ckpt])
    db.flush()
    inf_run = InferenceRun(
        project_id=project.id,
        corpus_snapshot_id=snapshot.id,
        checkpoint_id=ckpt.id,
        compute_profile_id=profile.id,
        name="worker-inf",
        status="queued",
        idempotency_key="inf-offboard-1",
        created_by_user_id=worker.id,
    )
    db.add(inf_run)
    db.commit()

    admin_service.set_user_status(
        db,
        actor_user_id=root_admin.id,
        user_id=worker.id,
        is_active=False,
    )
    db.commit()

    db.refresh(join_req)
    db.refresh(exp)
    db.refresh(job)
    db.refresh(reservation)
    db.refresh(inf_run)
    assert join_req.status == "rejected"
    assert exp.status == "cancelled"
    assert job.status == "cancelled"
    assert reservation.status == "released"
    assert inf_run.status == "cancelled"


def test_inactive_user_rejected_from_workspace_membership(db: Session):
    admin = _make_user(db, "ws-admin")
    ws = workspace_service.create_team_workspace(db, admin, "Active Only")
    inactive = _make_user(db, "ws-inactive", is_active=False)
    candidate = _make_user(db, "ws-candidate", is_active=True)
    db.commit()

    with pytest.raises(ConflictError, match="Inactive users cannot be added"):
        workspace_service.add_member(db, ws.id, inactive.id, role="annotator")

    with pytest.raises(ForbiddenError, match="inactive user cannot request"):
        workspace_service.create_join_request(db, ws.id, inactive.id, message="hi")

    pending = workspace_service.create_join_request(db, ws.id, candidate.id, message="hi")
    candidate.is_active = False
    db.commit()

    with pytest.raises(ConflictError, match="inactive user"):
        workspace_service.decide_join_request(
            db, pending.id, approve=True, decided_by=admin.id
        )


def test_register_integrity_error_returns_409_and_artifact_download_preprobes_404(
    client,
    db: Session,
    object_storage,
    monkeypatch,
):
    db.add(InstancePolicy(id=1, allow_self_registration=True))
    db.commit()

    original_commit = Session.commit

    def flaky_commit(self):
        if any(
            isinstance(obj, User) and obj.username == "raced-user"
            for obj in self.identity_map.values()
        ):
            raise IntegrityError("INSERT INTO users", {}, Exception("duplicate key"))
        return original_commit(self)

    monkeypatch.setattr(Session, "commit", flaky_commit)
    conflict_resp = client.post(
        "/api/auth/register",
        json={
            "username": "raced-user",
            "password": "valid-password-1234",
            "display_name": "Raced User",
        },
    )
    assert conflict_resp.status_code == 409
    monkeypatch.setattr(Session, "commit", original_commit)

    owner = _make_user(db, "artifact-owner")
    ws, project, *_ = _make_evidence_project(db, owner=owner, team=False)
    ws.capability_preset = "full"
    db.commit()
    package = model_artifacts_service.publish_artifact_package(
        db,
        object_storage,
        project_id=project.id,
        data=ArtifactPackageCreate(
            package_kind="trained_model",
            package_format="safetensors",
            display_name="Missing blob test",
            model_family="deep_learning",
            model_type="evidence_transformer",
            readiness="ready",
            deployable=False,
            task_contract={"task": "evidence_block"},
        ),
        files=[
            PackageFileUpload(
                "config.json",
                json.dumps({"ok": True}).encode(),
                role="model_config",
                content_type="application/json",
            )
        ],
        actor_user_id=owner.id,
    )
    pkg_file = package.files[0]
    missing_key = pkg_file.blob.storage_key
    object_storage.delete(missing_key)

    download_resp = client.get(
        f"/api/artifact-packages/{package.id}/files/{pkg_file.id}/download",
        headers=_auth_header(owner),
    )
    assert download_resp.status_code == 404

    # Sweep must clean old unreferenced files under exports/lineage/documents
    # while preserving registered LineageArtifact/AnnotationSubmission objects.
    orphan_export = f"projects/{project.id}/exports/orphan.jsonl"
    orphan_lineage = f"projects/{project.id}/lineage/orphan.json"
    orphan_doc = f"projects/{project.id}/documents/orphan.json"
    kept_lineage = f"projects/{project.id}/lineage/kept.json"
    for key in (orphan_export, orphan_lineage, orphan_doc, kept_lineage):
        object_storage.put_bytes(key, b"data")
        full_path = object_storage.root / key
        old_ts = (datetime.now(UTC) - timedelta(days=3)).timestamp()
        os.utime(full_path, (old_ts, old_ts))

    db.add(
        LineageArtifact(
            project_id=project.id,
            artifact_type="corpus_snapshot",
            schema_version="1.0",
            content_hash="b" * 64,
            storage_key=kept_lineage,
            content_type="application/json",
            size_bytes=4,
            manifest={},
            created_by_user_id=owner.id,
        )
    )
    db.commit()

    reclaimed = model_artifacts_service.sweep_unregistered_artifact_objects(
        db, object_storage, workspace_id=ws.id
    )
    assert reclaimed == 3
    for deleted_key in (orphan_export, orphan_lineage, orphan_doc):
        assert not (object_storage.root / deleted_key).exists()
    assert (object_storage.root / kept_lineage).exists()


def test_personal_assignment_withdrawal_and_schema_null_bounds(client, db: Session):
    owner = _make_user(db, "solo-owner")
    _ws, project, _ev_task, _guideline, target, _tv = _make_evidence_project(
        db, owner=owner, team=False
    )
    headers = _auth_header(owner)

    task_resp = client.post(
        f"/api/projects/{project.id}/tasks",
        headers=headers,
        json={"annotation_type": "entity", "display_name": "Entities", "enabled": True},
    )
    assert task_resp.status_code == 200
    entity_task_id = task_resp.json()["id"]

    doc_resp = client.post(
        "/api/documents",
        headers=headers,
        json={"project_id": project.id, "text": "Aspirin reduces fever."},
    )
    assert doc_resp.status_code == 200
    doc_id = doc_resp.json()["id"]

    # Self-assignments for both tasks must exist while enabled.
    active_assignments = (
        db.query(TaskAssignment)
        .filter_by(project_id=project.id, document_id=doc_id, status="assigned")
        .all()
    )
    assert {a.task_id for a in active_assignments} >= {entity_task_id}

    # Disabling entity task withdraws its untouched self-assignment atomically.
    disable_resp = client.patch(
        f"/api/projects/{project.id}/tasks/{entity_task_id}",
        headers=headers,
        json={"enabled": False},
    )
    assert disable_resp.status_code == 200
    db.expire_all()
    entity_assign = (
        db.query(TaskAssignment)
        .filter_by(project_id=project.id, document_id=doc_id, task_id=entity_task_id)
        .one()
    )
    assert entity_assign.status == "withdrawn"

    # Deactivating evidence target withdraws untouched target self-assignment.
    deactivate_resp = client.post(
        f"/api/projects/{project.id}/evidence-targets/{target.id}/deactivate",
        headers=headers,
    )
    assert deactivate_resp.status_code == 200
    db.expire_all()
    ev_assign = (
        db.query(TaskAssignment)
        .filter_by(project_id=project.id, document_id=doc_id, target_version_id=_tv.id)
        .one()
    )
    assert ev_assign.status == "withdrawn"

    # Update schemas reject explicit None on non-nullable fields.
    with pytest.raises(PydanticValidationError):
        ProjectTaskUpdate(display_name=None)
    with pytest.raises(PydanticValidationError):
        ProjectTaskUpdate(enabled=None)

    # Read schemas stay tolerant of legacy oversized/empty strings without rejecting reads.
    assert TaskAssignmentRead(
        id=1,
        project_id=1,
        task_id=1,
        document_id=1,
        assignee_user_id=1,
        annotator_id="",
        assignment_scope_key="x",
    ).annotator_id == ""
    assert DocumentRead(
        id=1,
        project_id=1,
        title="x" * 2500,
        text="hello",
    ).title == "x" * 2500
    assert ProjectRead(id=1, name="x" * 300).name == "x" * 300
    now = datetime.now(UTC)
    assert AnnotationRead(
        id=1,
        project_id=1,
        document_id=1,
        annotation_type="entity",
        label="x" * 200,
        created_at=now,
        updated_at=now,
    ).label == "x" * 200
    assert AnnotationCorrectionRead(
        id=1,
        project_id=1,
        document_id=1,
        error_type="x" * 200,
        created_at=now,
    ).error_type == "x" * 200


def test_colearning_rejects_holdout_test_snapshot_corrections(db: Session, object_storage):
    owner = _make_user(db, "colearn-owner")
    _ws, project, *_ = _make_evidence_project(db, owner=owner, team=False)
    docs = [
        corpus_service.create_document(
            db, DocumentCreate(project_id=project.id, text=f"Holdout sentence {idx}.")
        )
        for idx in range(3)
    ]
    snapshot = lineage_service.freeze_corpus_snapshot(
        db,
        object_storage,
        project_id=project.id,
        actor_user_id=owner.id,
        data=CorpusSnapshotCreate(
            name="holdout-snap",
            documents=[
                CorpusSnapshotDocumentCreate(
                    document_id=d.id,
                    structure_version_id=d.active_structure_version_id,
                    source_hash=d.active_structure_version.source_hash,
                    group_key=f"g{idx}",
                )
                for idx, d in enumerate(docs)
            ],
        ),
    )
    snap_doc = (
        db.query(CorpusSnapshotDocument)
        .filter_by(snapshot_id=snapshot.id, split="test")
        .first()
    )
    assert snap_doc is not None
    doc = db.get(type(docs[0]), snap_doc.document_id)

    ann = Annotation(
        project_id=project.id,
        document_id=doc.id,
        annotation_type="entity",
        label="Drug",
        start_offset=0,
        end_offset=7,
        text_span="Holdout",
        source="human",
        status="draft",
        annotator_user_id=owner.id,
        annotator_id=owner.username,
    )
    db.add(ann)
    db.flush()
    correction = AnnotationCorrection(
        project_id=project.id,
        document_id=doc.id,
        created_by_user_id=owner.id,
        original_annotation_id=ann.id,
        correction_source="human",
        error_type="boundary_error",
    )
    db.add(correction)
    db.commit()

    with pytest.raises(ValidationError, match="holdout test split"):
        error_guideline_service.upsert_pattern_from_correction(db, correction)


def test_relation_uniqueness_scoped_by_annotator(client, db: Session):
    admin = _make_user(db, "rel-admin")
    u1 = _make_user(db, "rel-u1")
    u2 = _make_user(db, "rel-u2")
    ws = workspace_service.create_team_workspace(db, admin, "Rel Team")
    workspace_service.add_member(db, ws.id, u1.id, role="manager")
    workspace_service.add_member(db, ws.id, u2.id, role="manager")

    project = Project(
        name="Relation Project",
        workspace_id=ws.id,
        annotation_schema=LabelSet(
            labels={
                "entity": [LabelDef(name="Drug"), LabelDef(name="Disease")],
                "relation": [LabelDef(name="treats")],
            }
        ).model_dump(),
    )
    db.add(project)
    db.flush()
    ent_task = ProjectTask(
        project=project,
        annotation_type="entity",
        display_name="Entities",
        labels=[{"name": "Drug"}, {"name": "Disease"}],
    )
    rel_task = ProjectTask(
        project=project,
        annotation_type="relation",
        display_name="Relations",
        labels=[{"name": "treats"}],
    )
    db.add_all([ent_task, rel_task])
    db.commit()

    doc = corpus_service.create_document(
        db, DocumentCreate(project_id=project.id, text="Aspirin treats headache.")
    )
    e1 = Annotation(
        project_id=project.id,
        document_id=doc.id,
        annotation_type="entity",
        label="Drug",
        start_offset=0,
        end_offset=7,
        text_span="Aspirin",
        source="human",
        status="gold",
        structure_version_id=doc.active_structure_version_id,
    )
    e2 = Annotation(
        project_id=project.id,
        document_id=doc.id,
        annotation_type="entity",
        label="Disease",
        start_offset=15,
        end_offset=23,
        text_span="headache",
        source="human",
        status="gold",
        structure_version_id=doc.active_structure_version_id,
    )
    db.add_all([e1, e2])
    db.flush()
    for user in (u1, u2):
        for task in (ent_task, rel_task):
            db.add(
                TaskAssignment(
                    project_id=project.id,
                    task_id=task.id,
                    document_id=doc.id,
                    structure_version_id=doc.active_structure_version_id,
                    assignee_user_id=user.id,
                    annotator_id=user.username,
                    assignment_scope_key=f"task:{task.id}",
                    status="in_progress",
                )
            )
    db.commit()

    r1 = client.post(
        "/api/annotations",
        headers=_auth_header(u1),
        json={
            "project_id": project.id,
            "document_id": doc.id,
            "annotation_type": "relation",
            "label": "treats",
            "head_annotation_id": e1.id,
            "tail_annotation_id": e2.id,
        },
    )
    assert r1.status_code == 200, r1.text

    # Same user duplicate relation rejected with 422
    r1_dup = client.post(
        "/api/annotations",
        headers=_auth_header(u1),
        json={
            "project_id": project.id,
            "document_id": doc.id,
            "annotation_type": "relation",
            "label": "treats",
            "head_annotation_id": e1.id,
            "tail_annotation_id": e2.id,
        },
    )
    assert r1_dup.status_code == 422

    # Distinct annotator creating same relation endpoints succeeds
    r2 = client.post(
        "/api/annotations",
        headers=_auth_header(u2),
        json={
            "project_id": project.id,
            "document_id": doc.id,
            "annotation_type": "relation",
            "label": "treats",
            "head_annotation_id": e1.id,
            "tail_annotation_id": e2.id,
        },
    )
    assert r2.status_code == 200, r2.text


def test_workbench_filters_withdrawn_assignments_and_corrections_require_mutable_assignment(
    client, db: Session
):
    admin = _make_user(db, "wb-admin")
    annotator = _make_user(db, "wb-annotator")
    ws = workspace_service.create_team_workspace(db, admin, "WB Team")
    member = workspace_service.add_member(db, ws.id, annotator.id, role="annotator")
    project = Project(name="WB Project", workspace_id=ws.id)
    task_a = ProjectTask(project=project, annotation_type="entity", display_name="A")
    task_b = ProjectTask(project=project, annotation_type="doc_label", display_name="B")
    db.add_all([project, task_a, task_b])
    db.commit()

    doc = corpus_service.create_document(
        db, DocumentCreate(project_id=project.id, text="Clinical outcome improved.")
    )
    unassigned_doc = corpus_service.create_document(
        db, DocumentCreate(project_id=project.id, text="Unassigned doc.")
    )
    assign_a = TaskAssignment(
        project_id=project.id,
        task_id=task_a.id,
        document_id=doc.id,
        structure_version_id=doc.active_structure_version_id,
        assignee_user_id=annotator.id,
        annotator_id=annotator.username,
        assignment_scope_key="task:a",
        status="assigned",
    )
    assign_b = TaskAssignment(
        project_id=project.id,
        task_id=task_b.id,
        document_id=doc.id,
        structure_version_id=doc.active_structure_version_id,
        assignee_user_id=annotator.id,
        annotator_id=annotator.username,
        assignment_scope_key="task:b",
        status="withdrawn",
    )
    db.add_all([assign_a, assign_b])
    db.commit()

    wb = workbench_service.get_annotation_workbench(
        db, doc.id, current_user=annotator, member=member
    )
    assert [a.id for a in wb.assignments] == [assign_a.id]

    with pytest.raises(ForbiddenError):
        workbench_service.get_annotation_workbench(
            db, unassigned_doc.id, current_user=annotator, member=member
        )

    # Submitting assign_a makes corrections forbidden for the non-bypass annotator
    assign_a.status = "submitted"
    db.commit()

    corr_resp = client.post(
        "/api/annotations/corrections",
        headers=_auth_header(annotator),
        json={
            "project_id": project.id,
            "document_id": doc.id,
            "correction_note": "too late",
        },
    )
    assert corr_resp.status_code == 403


def test_valid_jats_blocks_rejects_malformed_blocks_and_falls_back(db: Session):
    owner = _make_user(db, "jats-owner")
    _ws, project, *_ = _make_evidence_project(db, owner=owner, team=False)
    text = "   First sentence. Second sentence."

    assert segmentation._valid_jats_blocks(
        text,
        {
            "structure_source": {
                "format": "jats-v1",
                "blocks": [{"start_offset": 0, "end_offset": 3}],
            }
        },
    ) == []
    assert segmentation._valid_jats_blocks(
        text,
        {
            "structure_source": {
                "format": "jats-v1",
                "blocks": [
                    {"start_offset": 3, "end_offset": 18, "section_path": "Results"}
                ],
            }
        },
    ) == []

    doc = corpus_service.create_document(
        db,
        DocumentCreate(
            project_id=project.id,
            text=text,
            metadata_={
                "structure_source": {
                    "format": "jats-v1",
                    "blocks": [
                        {"start_offset": 3, "end_offset": 18, "section_path": [123]}
                    ],
                }
            },
        ),
    )
    structure = doc.active_structure_version
    assert structure.sections[0].kind == "unknown"
    assert structure.sections[0].locator["format"] == "plain"


def test_team_adjudication_with_negative_review_coverage_produces_adjudicated_gold(
    db: Session,
    object_storage,
):
    admin = _make_user(db, "adj-admin")
    rev1 = _make_user(db, "adj-rev1")
    rev2 = _make_user(db, "adj-rev2")
    ws, project, task, guideline, _target, target_version = _make_evidence_project(
        db, owner=admin, team=True
    )
    workspace_service.add_member(db, ws.id, rev1.id, role="annotator")
    workspace_service.add_member(db, ws.id, rev2.id, role="annotator")
    doc = corpus_service.create_document(
        db, DocumentCreate(project_id=project.id, text="Treatment helps survival.")
    )
    structure = doc.active_structure_version
    sentence = db.query(DocumentSentence).filter_by(structure_version_id=structure.id).one()

    rev1_block = Annotation(
        project_id=project.id,
        document_id=doc.id,
        annotation_type="evidence_block",
        label="evidence_block",
        start_offset=sentence.start_offset,
        end_offset=sentence.end_offset,
        text_span=doc.text,
        source="human",
        status="draft",
        annotator_user_id=rev1.id,
        annotator_id=rev1.username,
        guideline_version_id=guideline.id,
        structure_version_id=structure.id,
    )
    rev1_block.evidence_block = EvidenceBlockAnnotation(
        structure_version_id=structure.id,
        target_version_id=target_version.id,
        start_sentence_id=sentence.id,
        end_sentence_id=sentence.id,
        start_sentence_ordinal=0,
        end_sentence_ordinal=0,
        labels=["supporting"],
    )
    db.add(rev1_block)
    for idx, reviewer in enumerate((rev1, rev2), start=1):
        db.add_all(
            [
                EvidenceReviewCoverage(
                    project_id=project.id,
                    document_id=doc.id,
                    structure_version_id=structure.id,
                    target_version_id=target_version.id,
                    guideline_version_id=guideline.id,
                    reviewer_user_id=reviewer.id,
                    start_sentence_id=sentence.id,
                    end_sentence_id=sentence.id,
                    start_sentence_ordinal=0,
                    end_sentence_ordinal=0,
                ),
                TaskAssignment(
                    project_id=project.id,
                    task_id=task.id,
                    document_id=doc.id,
                    structure_version_id=structure.id,
                    target_version_id=target_version.id,
                    guideline_version_id=guideline.id,
                    assignee_user_id=reviewer.id,
                    annotator_id=reviewer.username,
                    assignment_scope_key=f"target:{target_version.id}:{idx}",
                    status="submitted",
                ),
            ]
        )
    db.commit()

    comp = evidence_service.comparison(
        db,
        project_id=project.id,
        document_id=doc.id,
        target_version_id=target_version.id,
        structure_version_id=structure.id,
        guideline_version_id=guideline.id,
    )
    assert len(comp["blocks"]) == 1
    assert {row["reviewer_user_id"] for row in comp["reviewed_coverage"]} == {
        rev1.id,
        rev2.id,
    }

    gold = evidence_service.adjudicate(
        db,
        project_id=project.id,
        document_id=doc.id,
        actor_user_id=admin.id,
        actor_username=admin.username,
        data=EvidenceAdjudicationCreate(
            target_version_id=target_version.id,
            structure_version_id=structure.id,
            guideline_version_id=guideline.id,
            strategy="a",
            source_annotation_ids=[rev1_block.id],
            solo_gold=False,
        ),
    )
    assert gold.attributes["adjudication"]["reviewed_annotator_ids"] == sorted(
        [rev1.id, rev2.id]
    )

    snapshot = lineage_service.freeze_corpus_snapshot(
        db,
        object_storage,
        project_id=project.id,
        actor_user_id=admin.id,
        data=CorpusSnapshotCreate(
            name="team-neg-cov-snap",
            documents=[
                CorpusSnapshotDocumentCreate(
                    document_id=doc.id,
                    structure_version_id=structure.id,
                    source_hash=structure.source_hash,
                    group_key="doc",
                )
            ],
        ),
    )
    ann_set = lineage_service.freeze_annotation_set(
        db,
        object_storage,
        project_id=project.id,
        actor_user_id=admin.id,
        data=AnnotationSetCreate(
            name="team-neg-cov-set",
            corpus_snapshot_id=snapshot.id,
            target_version_ids=[target_version.id],
            guideline_version_ids=[guideline.id],
        ),
    )
    assert len(ann_set.items) == 1
    assert ann_set.items[0].source == "adjudicated"


def test_lineage_rejects_overlapping_gold_and_records_orphan_on_rollback(
    db: Session,
    object_storage,
    monkeypatch,
):
    owner = _make_user(db, "lin-owner")
    _ws, project, task, guideline, _target, target_version = _make_evidence_project(
        db, owner=owner, team=False
    )
    doc = corpus_service.create_document(
        db,
        DocumentCreate(
            project_id=project.id,
            text="Treatment helps patients. Recovery improves survival.",
        ),
    )
    structure = doc.active_structure_version
    sentences = (
        db.query(DocumentSentence)
        .filter_by(structure_version_id=structure.id)
        .order_by(DocumentSentence.ordinal)
        .all()
    )
    db.add_all(
        [
            EvidenceReviewCoverage(
                project_id=project.id,
                document_id=doc.id,
                structure_version_id=structure.id,
                target_version_id=target_version.id,
                guideline_version_id=guideline.id,
                reviewer_user_id=owner.id,
                start_sentence_id=sentences[0].id,
                end_sentence_id=sentences[1].id,
                start_sentence_ordinal=0,
                end_sentence_ordinal=1,
            ),
            TaskAssignment(
                project_id=project.id,
                task_id=task.id,
                document_id=doc.id,
                structure_version_id=structure.id,
                target_version_id=target_version.id,
                guideline_version_id=guideline.id,
                assignee_user_id=owner.id,
                annotator_id=owner.username,
                assignment_scope_key=f"target:{target_version.id}",
                status="adjudicated",
            ),
        ]
    )
    for start_ord, end_ord in ((0, 1), (1, 1)):
        gold = Annotation(
            project_id=project.id,
            document_id=doc.id,
            annotation_type="evidence_block",
            label="evidence_block",
            start_offset=sentences[start_ord].start_offset,
            end_offset=sentences[end_ord].end_offset,
            text_span=doc.text[sentences[start_ord].start_offset : sentences[end_ord].end_offset],
            source="human",
            status="gold",
            annotator_user_id=owner.id,
            annotator_id=owner.username,
            guideline_version_id=guideline.id,
            structure_version_id=structure.id,
            attributes={"adjudication": {"solo_gold": True}},
        )
        gold.evidence_block = EvidenceBlockAnnotation(
            structure_version_id=structure.id,
            target_version_id=target_version.id,
            start_sentence_id=sentences[start_ord].id,
            end_sentence_id=sentences[end_ord].id,
            start_sentence_ordinal=start_ord,
            end_sentence_ordinal=end_ord,
            labels=["supporting"],
        )
        db.add(gold)
    db.commit()

    snapshot = lineage_service.freeze_corpus_snapshot(
        db,
        object_storage,
        project_id=project.id,
        actor_user_id=owner.id,
        data=CorpusSnapshotCreate(
            name="overlap-snap",
            documents=[
                CorpusSnapshotDocumentCreate(
                    document_id=doc.id,
                    structure_version_id=structure.id,
                    source_hash=structure.source_hash,
                    group_key="doc",
                )
            ],
        ),
    )

    with pytest.raises(ValidationError, match="Overlapping gold evidence blocks"):
        lineage_service.freeze_annotation_set(
            db,
            object_storage,
            project_id=project.id,
            actor_user_id=owner.id,
            data=AnnotationSetCreate(
                name="overlap-set",
                corpus_snapshot_id=snapshot.id,
                target_version_ids=[target_version.id],
                guideline_version_ids=[guideline.id],
            ),
        )

    # Orphan recorded if DB persistence fails after export/manifest write
    def boom_edge(*_args, **_kwargs):
        raise RuntimeError("forced lineage edge failure")

    monkeypatch.setattr(lineage_service, "add_lineage_edge", boom_edge)
    export_key = f"projects/{project.id}/exports/fail-export.jsonl"
    stored = object_storage.put_stream(
        export_key, io.BytesIO(b"{}\n"), content_type="application/jsonl"
    )
    with pytest.raises(RuntimeError, match="forced lineage edge failure"):
        lineage_service.register_export_artifact(
            db,
            project_id=project.id,
            stored=stored,
            format_key="evidence-blocks-v1",
            file_name="fail.jsonl",
            row_count=1,
            actor_user_id=owner.id,
            corpus_snapshot_id=snapshot.id,
        )
    orphan = (
        db.query(OrphanedStorageObject)
        .filter(OrphanedStorageObject.storage_key == export_key)
        .one_or_none()
    )
    assert orphan is not None
    assert orphan.origin == "lineage.export.commit_rollback"


def test_iaa_rejects_mixed_unpinned_rounds_and_filters_cross_task_submissions(
    db: Session,
    object_storage,
):
    owner = _make_user(db, "iaa-owner")
    a1 = _make_user(db, "iaa-a1")
    a2 = _make_user(db, "iaa-a2")
    ws, project, _ev_task, g1, _target, target_version = _make_evidence_project(
        db, owner=owner, team=True
    )
    workspace_service.add_member(db, ws.id, a1.id, role="annotator")
    workspace_service.add_member(db, ws.id, a2.id, role="annotator")
    g2 = GuidelineVersion(project=project, version_label="v2", markdown="Round 2.")
    ent_task = ProjectTask(
        project=project, annotation_type="entity", display_name="Entity", labels=[{"name": "Drug"}]
    )
    doc_task = ProjectTask(
        project=project, annotation_type="doc_label", display_name="Doc", labels=[{"name": "RCT"}]
    )
    db.add_all([g2, ent_task, doc_task])
    db.commit()

    doc = corpus_service.create_document(
        db, DocumentCreate(project_id=project.id, text="Aspirin reduces events.")
    )
    s1 = doc.active_structure_version
    sent1 = db.query(DocumentSentence).filter_by(structure_version_id=s1.id).one()

    # Two different guideline rounds under same target
    db.add_all(
        [
            EvidenceReviewCoverage(
                project_id=project.id,
                document_id=doc.id,
                structure_version_id=s1.id,
                target_version_id=target_version.id,
                guideline_version_id=g1.id,
                reviewer_user_id=a1.id,
                start_sentence_id=sent1.id,
                end_sentence_id=sent1.id,
                start_sentence_ordinal=0,
                end_sentence_ordinal=0,
            ),
            EvidenceReviewCoverage(
                project_id=project.id,
                document_id=doc.id,
                structure_version_id=s1.id,
                target_version_id=target_version.id,
                guideline_version_id=g2.id,
                reviewer_user_id=a2.id,
                start_sentence_id=sent1.id,
                end_sentence_id=sent1.id,
                start_sentence_ordinal=0,
                end_sentence_ordinal=0,
            ),
        ]
    )
    db.commit()

    with pytest.raises(ValidationError, match="guideline_version_id"):
        iaa_service.compute_iaa(
            db,
            project_id=project.id,
            annotation_type="evidence_block",
            document_id=doc.id,
            target_version_id=target_version.id,
        )

    # Assignment-less submission records annotation_types and is excluded from unrelated IAA tasks
    db.add_all(
        [
            Annotation(
                project_id=project.id,
                document_id=doc.id,
                annotation_type="entity",
                label="Drug",
                start_offset=0,
                end_offset=7,
                text_span="Aspirin",
                source="human",
                status="draft",
                annotator_user_id=a1.id,
                annotator_id=a1.username,
                guideline_version_id=g1.id,
                structure_version_id=s1.id,
            ),
            Annotation(
                project_id=project.id,
                document_id=doc.id,
                annotation_type="doc_label",
                label="RCT",
                source="human",
                status="draft",
                annotator_user_id=a2.id,
                annotator_id=a2.username,
                guideline_version_id=g1.id,
                structure_version_id=s1.id,
            ),
        ]
    )
    db.commit()

    sub = submission_service.create_submission(
        db,
        object_storage,
        project_id=project.id,
        document_id=doc.id,
        data=SubmissionCreate(annotator_user_id=a1.id, kind="submission"),
        actor=a1,
    )
    assert sub.metadata_["annotation_types"] == ["entity"]

    doc_report = iaa_service.compute_iaa(
        db,
        project_id=project.id,
        annotation_type="doc_label",
        document_id=doc.id,
    )
    assert doc_report.annotator_ids == [a2.username]
    assert doc_report.status == "insufficient_annotators"


def test_pubmed_bounded_streaming_and_gzip_headers(ncbi_clock, monkeypatch):
    monkeypatch.setattr(pubmed, "MAX_NCBI_RESPONSE_BYTES", 64)

    def oversized_header_handler(_request):
        return httpx.Response(200, headers={"Content-Length": "128"}, content=b"{}")

    with httpx.Client(transport=httpx.MockTransport(oversized_header_handler)) as client:
        with pytest.raises(pubmed.ImporterFetchError, match="maximum size limit"):
            pubmed.resolve_pmcids(client, ["123"])

    def oversized_stream_handler(_request):
        return httpx.Response(200, content=b"x" * 100)

    with httpx.Client(transport=httpx.MockTransport(oversized_stream_handler)) as client:
        with pytest.raises(pubmed.ImporterFetchError, match="maximum size limit"):
            pubmed.resolve_pmcids(client, ["123"])

    monkeypatch.setattr(pubmed, "MAX_NCBI_RESPONSE_BYTES", 50 * 1024 * 1024)
    compressed_body = gzip.compress(
        json.dumps({"records": [{"pmid": "1", "pmcid": "PMC1"}]}).encode()
    )

    def gzip_handler(_request):
        return httpx.Response(
            200,
            headers={"Content-Encoding": "gzip", "Content-Type": "application/json"},
            content=compressed_body,
        )

    with httpx.Client(transport=httpx.MockTransport(gzip_handler)) as client:
        assert pubmed.resolve_pmcids(client, ["1"]) == {"1": "PMC1"}
