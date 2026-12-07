import io
from urllib.parse import unquote

import pytest
from pydantic import ValidationError

from al_medlit.export.registry import export_formats
from al_medlit.export.schemas import ExportCreate
from al_medlit.lineage.models import ExportArtifact
from al_medlit.lineage.service import register_export_artifact


class _SnapshotExportFormat:
    key = "test-snapshot-export"
    content_type = "application/x-ndjson"
    extension = "jsonl"

    def iter_rows(self, context):
        yield {"project_id": context.project_id}


@pytest.fixture
def export_source(client, monkeypatch):
    monkeypatch.setattr(export_formats, "_formats", dict(export_formats._formats))
    export_formats.register(_SnapshotExportFormat(), replace=True)
    project = client.post("/api/projects", json={"name": "safe-export"}).json()
    document = client.post(
        "/api/documents", json={"project_id": project["id"], "text": "A sentence."}
    ).json()
    structure = client.get(f"/api/documents/{document['id']}/structure").json()["structure_version"]
    snapshot = client.post(
        f"/api/projects/{project['id']}/corpus-snapshots",
        json={
            "name": "export-source",
            "documents": [
                {
                    "document_id": document["id"],
                    "structure_version_id": structure["id"],
                    "source_hash": structure["source_hash"],
                    "group_key": "document",
                }
            ],
        },
    )
    assert snapshot.status_code == 200, snapshot.text
    return project["id"], {
        "format_key": _SnapshotExportFormat.key,
        "corpus_snapshot_id": snapshot.json()["id"],
    }


@pytest.mark.parametrize(
    "file_name",
    [
        "",
        " ",
        ".",
        "..",
        "../other.jsonl",
        "folder/report.jsonl",
        "/report.jsonl",
        "folder\\report.jsonl",
        "C:\\report.jsonl",
        "C:report.jsonl",
        "bad\x00.jsonl",
        "bad\r\nX-Injected: yes.jsonl",
        "bad\x7f.jsonl",
        "bad\x85.jsonl",
    ],
)
def test_export_rejects_names_that_are_not_leaf_filenames(file_name):
    with pytest.raises(ValidationError, match="file_name"):
        ExportCreate(format_key="evidence-blocks-v1", corpus_snapshot_id=1, file_name=file_name)


@pytest.mark.parametrize("file_name", ["报告.jsonl", "résumé.jsonl", 'a "quote".jsonl'])
def test_export_accepts_unicode_and_quoted_leaf_names(file_name):
    assert (
        ExportCreate(
            format_key="evidence-blocks-v1", corpus_snapshot_id=1, file_name=file_name
        ).file_name
        == file_name
    )


def test_export_path_traversal_cannot_overwrite_another_project(
    client, export_source, object_storage
):
    project_id, payload = export_source
    victim = client.post("/api/projects", json={"name": "victim-project"}).json()
    victim_key = f"projects/{victim['id']}/protected.jsonl"
    object_storage.put_bytes(victim_key, b"original project object")

    response = client.post(
        f"/api/projects/{project_id}/exports",
        json={**payload, "file_name": f"../../../../{victim_key}"},
    )

    assert object_storage.get_bytes(victim_key) == b"original project object"
    assert response.status_code == 422, response.text


def test_export_storage_key_does_not_depend_on_display_name(client, export_source, db):
    project_id, payload = export_source
    response = client.post(
        f"/api/projects/{project_id}/exports",
        json={**payload, "file_name": "review report.jsonl"},
    )
    assert response.status_code == 200, response.text
    export = db.get(ExportArtifact, response.json()["id"])
    assert export.file_name == "review report.jsonl"
    assert export.artifact.storage_key.startswith(f"projects/{project_id}/exports/")
    assert "review report.jsonl" not in export.artifact.storage_key


@pytest.mark.parametrize("file_name", ["报告.jsonl", "résumé.jsonl", 'a "quote".jsonl'])
def test_download_preserves_unicode_and_quotes_in_safe_header(
    client, export_source, file_name, monkeypatch
):
    project_id, payload = export_source
    response = client.post(
        f"/api/projects/{project_id}/exports", json={**payload, "file_name": file_name}
    )
    assert response.status_code == 200, response.text
    monkeypatch.setattr(client._client._transport, "raise_server_exceptions", False)
    downloaded = client.get(f"/api/exports/{response.json()['id']}/download")
    assert downloaded.status_code == 200, downloaded.text
    header = downloaded.headers["content-disposition"]
    header.encode("ascii")
    assert header.startswith('attachment; filename="')
    assert header.count('"') == 2
    assert unquote(header.split("filename*=UTF-8''", 1)[1]) == file_name
    assert downloaded.json() == {"project_id": project_id}


def test_download_safely_handles_legacy_path_and_control_characters(
    client, export_source, db, object_storage, monkeypatch
):
    project_id, payload = export_source
    stored = object_storage.put_stream("legacy/export.jsonl", io.BytesIO(b"{}\n"))
    export = register_export_artifact(
        db,
        project_id=project_id,
        stored=stored,
        format_key=payload["format_key"],
        file_name='../folder\\report"\r\nX-Injected: yes.jsonl',
        row_count=1,
        actor_user_id=None,
        corpus_snapshot_id=payload["corpus_snapshot_id"],
    )
    monkeypatch.setattr(client._client._transport, "raise_server_exceptions", False)
    downloaded = client.get(f"/api/exports/{export.id}/download")
    assert downloaded.status_code == 200, downloaded.text
    header = downloaded.headers["content-disposition"]
    header.encode("ascii")
    assert "\r" not in header and "\n" not in header
    assert "../" not in header and "\\" not in header
    assert 'filename="report_' in header
    assert (
        unquote(header.split("filename*=UTF-8''", 1)[1])
        == 'report"__X-Injected: yes.jsonl'
    )


def test_create_export_does_not_lock_workspace_or_hold_for_update_during_storage_io(
    client, export_source, db, object_storage, monkeypatch
):
    from sqlalchemy.orm import Query

    from al_medlit.workspace.models import Workspace

    project_id, payload = export_source
    locks_during_io: list[list] = []
    all_locked_entities: list = []
    in_put_stream = False

    original_with_for_update = Query.with_for_update
    original_put_stream = object_storage.put_stream

    def tracking_with_for_update(query, *args, **kwargs):
        entities = [desc.get("entity") for desc in query.column_descriptions]
        all_locked_entities.extend(entities)
        if not in_put_stream:
            locks_during_io.append(entities)
        return original_with_for_update(query, *args, **kwargs)

    def checking_put_stream(*args, **kwargs):
        nonlocal in_put_stream
        assert locks_during_io == [], (
            f"FOR UPDATE locks acquired before/during put_stream: {locks_during_io}"
        )
        in_put_stream = True
        try:
            return original_put_stream(*args, **kwargs)
        finally:
            in_put_stream = False

    monkeypatch.setattr(Query, "with_for_update", tracking_with_for_update)
    monkeypatch.setattr(object_storage, "put_stream", checking_put_stream)

    response = client.post(
        f"/api/projects/{project_id}/exports",
        json=payload,
    )
    assert response.status_code == 200, response.text
    assert Workspace not in all_locked_entities


def test_create_export_revalidates_capability_after_storage_io_and_records_orphan(
    client, export_source, testing_session_factory, object_storage, monkeypatch
):
    from al_medlit.storage_reclaim.models import OrphanedStorageObject
    from al_medlit.workspace.models import Workspace

    project_id, payload = export_source
    original_put_stream = object_storage.put_stream
    uploaded_keys: list[str] = []

    def revoke_during_put_stream(key, *args, **kwargs):
        stored = original_put_stream(key, *args, **kwargs)
        uploaded_keys.append(stored.key)
        with testing_session_factory() as other_db:
            ws = other_db.query(Workspace).order_by(Workspace.id.asc()).first()
            ws.capability_preset = "custom"
            ws.capability_overrides = ["annotation"]
            other_db.commit()
        return stored

    monkeypatch.setattr(object_storage, "put_stream", revoke_during_put_stream)
    response = client.post(f"/api/projects/{project_id}/exports", json=payload)
    assert response.status_code == 403, response.text
    assert len(uploaded_keys) == 1
    with testing_session_factory() as check_db:
        assert (
            check_db.query(OrphanedStorageObject)
            .filter_by(storage_key=uploaded_keys[0])
            .first()
            is not None
        )


def test_create_export_rejects_mismatched_annotation_set_and_corpus_snapshot(
    client, db, object_storage
):
    from test_lineage_coverage import frozen_scope as _  # noqa: F401

    from al_medlit.corpus import service as corpus_service
    from al_medlit.corpus.schemas import DocumentCreate
    from al_medlit.evidence.models import (
        EvidenceReviewCoverage,
        EvidenceTarget,
        EvidenceTargetVersion,
    )
    from al_medlit.lineage.schemas import (
        AnnotationSetCreate,
        CorpusSnapshotCreate,
        CorpusSnapshotDocumentCreate,
    )
    from al_medlit.lineage.service import freeze_annotation_set, freeze_corpus_snapshot
    from al_medlit.project.models import Project, ProjectTask, TaskAssignment
    from al_medlit.workspace import service as workspace_service

    ws = workspace_service.ensure_default_workspace(db)
    project = Project(name="mismatch-export", workspace_id=ws.id)
    db.add(project)
    db.flush()
    task = ProjectTask(
        project_id=project.id, annotation_type="evidence_block", display_name="Evidence"
    )
    db.add(task)
    db.flush()
    target = EvidenceTarget(
        project_id=project.id, task_id=task.id, key="benefit", name="Benefit", is_active=True
    )
    tv = EvidenceTargetVersion(version_number=1, text="Benefit?")
    target.versions.append(tv)
    db.add(target)
    db.flush()
    doc1 = corpus_service.create_document(
        db, DocumentCreate(project_id=project.id, text="Doc one."), commit=False
    )
    doc2 = corpus_service.create_document(
        db, DocumentCreate(project_id=project.id, text="Doc two."), commit=False
    )
    db.flush()
    from al_medlit.auth.models import User

    user = db.query(User).filter_by(username="tester").first()
    if user is None:
        user = User(username="mismatch-user", password_hash="pw", is_active=True)
        db.add(user)
        db.flush()
    s1 = doc1.active_structure_version.sentences[0]
    db.add(
        TaskAssignment(
            project_id=project.id,
            task_id=task.id,
            document_id=doc1.id,
            assignee_user_id=user.id,
            target_version_id=tv.id,
            structure_version_id=doc1.active_structure_version_id,
            assignment_scope_key="s1",
            annotator_id=user.username,
            status="submitted",
        )
    )
    db.add(
        EvidenceReviewCoverage(
            project_id=project.id,
            document_id=doc1.id,
            structure_version_id=doc1.active_structure_version_id,
            target_version_id=tv.id,
            reviewer_user_id=user.id,
            start_sentence_id=s1.id,
            end_sentence_id=s1.id,
            start_sentence_ordinal=0,
            end_sentence_ordinal=0,
        )
    )
    db.commit()

    snap1 = freeze_corpus_snapshot(
        db,
        object_storage,
        project_id=project.id,
        actor_user_id=user.id,
        data=CorpusSnapshotCreate(
            name="snap-1",
            documents=[
                CorpusSnapshotDocumentCreate(
                    document_id=doc1.id,
                    structure_version_id=doc1.active_structure_version_id,
                    source_hash=doc1.active_structure_version.source_hash,
                    group_key="d1",
                )
            ],
        ),
    )
    snap2 = freeze_corpus_snapshot(
        db,
        object_storage,
        project_id=project.id,
        actor_user_id=user.id,
        data=CorpusSnapshotCreate(
            name="snap-2",
            documents=[
                CorpusSnapshotDocumentCreate(
                    document_id=doc2.id,
                    structure_version_id=doc2.active_structure_version_id,
                    source_hash=doc2.active_structure_version.source_hash,
                    group_key="d2",
                )
            ],
        ),
    )
    aset = freeze_annotation_set(
        db,
        object_storage,
        project_id=project.id,
        actor_user_id=user.id,
        data=AnnotationSetCreate(
            name="aset-1",
            corpus_snapshot_id=snap1.id,
            target_version_ids=[tv.id],
        ),
    )

    resp = client.post(
        f"/api/projects/{project.id}/exports",
        json={
            "format_key": "evidence-blocks-v1",
            "annotation_set_id": aset.id,
            "corpus_snapshot_id": snap2.id,
        },
    )
    assert resp.status_code == 422, resp.text
    assert "match" in resp.json()["detail"].lower()


def test_training_windows_export_guards_missing_target_version_and_overlap_options(
    client, db, object_storage
):
    from al_medlit.auth.models import User
    from al_medlit.corpus import service as corpus_service
    from al_medlit.corpus.schemas import DocumentCreate
    from al_medlit.evidence.models import (
        EvidenceTarget,
        EvidenceTargetVersion,
    )
    from al_medlit.export.formats.evidence_block import TrainingWindowsJSONLFormat
    from al_medlit.export.registry import ExportContext
    from al_medlit.lineage.models import (
        AnnotationSet,
        AnnotationSetReviewRegion,
        LineageArtifact,
    )
    from al_medlit.lineage.schemas import (
        CorpusSnapshotCreate,
        CorpusSnapshotDocumentCreate,
    )
    from al_medlit.lineage.service import freeze_corpus_snapshot
    from al_medlit.project.models import Project, ProjectTask
    from al_medlit.workspace import service as workspace_service

    ws = workspace_service.ensure_default_workspace(db)
    project = Project(name="guard-target-export", workspace_id=ws.id)
    db.add(project)
    db.flush()
    task = ProjectTask(
        project_id=project.id, annotation_type="evidence_block", display_name="Evidence"
    )
    db.add(task)
    db.flush()
    target = EvidenceTarget(
        project_id=project.id, task_id=task.id, key="benefit", name="Benefit", is_active=True
    )
    tv = EvidenceTargetVersion(version_number=1, text="Does it help?")
    target.versions.append(tv)
    db.add(target)
    db.flush()
    doc = corpus_service.create_document(
        db, DocumentCreate(project_id=project.id, text="Sentence one. Sentence two."), commit=False
    )
    db.flush()
    user = User(username="guard-user", password_hash="pw", is_active=True)
    db.add(user)
    db.flush()
    snap = freeze_corpus_snapshot(
        db,
        object_storage,
        project_id=project.id,
        actor_user_id=user.id,
        data=CorpusSnapshotCreate(
            name="snap-guard",
            documents=[
                CorpusSnapshotDocumentCreate(
                    document_id=doc.id,
                    structure_version_id=doc.active_structure_version_id,
                    source_hash=doc.active_structure_version.source_hash,
                    group_key="d1",
                )
            ],
        ),
    )
    artifact = LineageArtifact(
        project_id=project.id,
        artifact_type="annotation_set",
        content_hash="b" * 64,
        storage_key="test/guard-aset",
        content_type="application/json",
        size_bytes=1,
    )
    db.add(artifact)
    db.flush()
    aset = AnnotationSet(
        project_id=project.id,
        artifact_id=artifact.id,
        corpus_snapshot_id=snap.id,
        name="missing-target-aset",
        target_version_ids=[999_999, tv.id],
        guideline_version_ids=[],
        block_count=0,
        reviewed_region_count=1,
    )
    db.add(aset)
    db.flush()
    # Add review region referencing tv.id (and also test if 999999 had one in JSON)
    db.add(
        AnnotationSetReviewRegion(
            annotation_set_id=aset.id,
            document_id=doc.id,
            structure_version_id=doc.active_structure_version_id,
            target_version_id=tv.id,
            start_sentence_ordinal=0,
            end_sentence_ordinal=1,
        )
    )
    db.commit()

    # Force a second missing target_version_id through a reviewed-region stub to exercise line 125!
    class _FakeRegion:
        def __init__(self, doc_id, target_id, start, end):
            self.document_id = doc_id
            self.target_version_id = target_id
            self.start_sentence_ordinal = start
            self.end_sentence_ordinal = end

    class _FakeAset:
        id = aset.id
        corpus_snapshot_id = snap.id
        corpus_snapshot = snap
        target_version_ids = [999_999, tv.id]
        guideline_version_ids = []
        items = []
        reviewed_regions = [
            _FakeRegion(doc.id, 999_999, 0, 1),
            _FakeRegion(doc.id, tv.id, 0, 1),
        ]

    rows = list(
        TrainingWindowsJSONLFormat().iter_rows(
            ExportContext(
                db=db,
                project_id=project.id,
                corpus_snapshot=snap,
                annotation_set=_FakeAset(),
            )
        )
    )
    assert len(rows) == 1
    assert rows[0]["target"]["id"] == tv.id

    # Overlap >= max_tokens must return 422 cleanly.
    bad_overlap = client.post(
        f"/api/projects/{project.id}/exports",
        json={
            "format_key": "training-windows-v1",
            "annotation_set_id": aset.id,
            "options": {"max_tokens": 128, "overlap_tokens": 128},
        },
    )
    assert bad_overlap.status_code == 422, bad_overlap.text

    default_overlap_exceeds_max = client.post(
        f"/api/projects/{project.id}/exports",
        json={
            "format_key": "training-windows-v1",
            "annotation_set_id": aset.id,
            "options": {"max_tokens": 128},
        },
    )
    assert default_overlap_exceeds_max.status_code == 422, default_overlap_exceeds_max.text


def test_list_exports_supports_bounded_pagination(client, export_source):
    project_id, payload = export_source
    for index in range(3):
        resp = client.post(
            f"/api/projects/{project_id}/exports",
            json={**payload, "file_name": f"export-{index}.jsonl"},
        )
        assert resp.status_code == 200, resp.text

    page1 = client.get(f"/api/projects/{project_id}/exports", params={"limit": 2, "offset": 0})
    page2 = client.get(f"/api/projects/{project_id}/exports", params={"limit": 2, "offset": 2})
    assert page1.status_code == 200
    assert page2.status_code == 200
    assert len(page1.json()) == 2
    assert len(page2.json()) == 1
    assert {x["id"] for x in page1.json()}.isdisjoint({x["id"] for x in page2.json()})
    assert (
        client.get(f"/api/projects/{project_id}/exports", params={"limit": 501}).status_code
        == 422
    )
    assert (
        client.get(f"/api/projects/{project_id}/exports", params={"limit": 0}).status_code
        == 422
    )
    assert (
        client.get(f"/api/projects/{project_id}/exports", params={"offset": -1}).status_code
        == 422
    )
