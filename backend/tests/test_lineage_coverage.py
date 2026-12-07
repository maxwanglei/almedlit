from types import SimpleNamespace

import pytest
from sqlalchemy.orm import Session

from al_medlit.annotation.models import Annotation
from al_medlit.auth.models import User
from al_medlit.core.exceptions import ValidationError
from al_medlit.core.storage import LocalObjectStorage
from al_medlit.corpus import service as corpus_service
from al_medlit.corpus.models import DocumentSentence
from al_medlit.corpus.schemas import DocumentCreate
from al_medlit.evidence.models import (
    EvidenceBlockAnnotation,
    EvidenceReviewCoverage,
    EvidenceTarget,
    EvidenceTargetVersion,
)
from al_medlit.export.formats.evidence_block import TrainingWindowsJSONLFormat
from al_medlit.export.registry import ExportContext
from al_medlit.guideline.models import GuidelineVersion
from al_medlit.lineage.schemas import (
    AnnotationSetCreate,
    CorpusSnapshotCreate,
    CorpusSnapshotDocumentCreate,
)
from al_medlit.lineage.service import freeze_annotation_set, freeze_corpus_snapshot
from al_medlit.project.models import Project, ProjectTask, TaskAssignment
from al_medlit.workspace import service as workspace_service


@pytest.fixture
def frozen_scope(test_engine, tmp_path):
    with Session(test_engine) as db:
        workspace = workspace_service.ensure_default_workspace(db)
        project = Project(name="coverage-freeze", workspace_id=workspace.id)
        task = ProjectTask(
            project=project, annotation_type="evidence_block", display_name="Evidence"
        )
        users = [
            User(username=name, password_hash="test", display_name=name)
            for name in ("alice", "bob")
        ]
        guidelines = [
            GuidelineVersion(project=project, version_label=label) for label in ("v1", "v2")
        ]
        target = EvidenceTarget(project=project, task=task, key="benefit", name="Benefit")
        target_version = EvidenceTargetVersion(version_number=1, text="Does it help?")
        target.versions.append(target_version)
        db.add_all([project, task, *users, *guidelines, target])
        db.commit()
        document = corpus_service.create_document(
            db, DocumentCreate(project_id=project.id, text="Alpha. Beta. Gamma.")
        )
        structure = document.active_structure_version
        sentences = (
            db.query(DocumentSentence)
            .filter(DocumentSentence.structure_version_id == structure.id)
            .order_by(DocumentSentence.ordinal)
            .all()
        )
        assert len(sentences) == 3
        storage = LocalObjectStorage(tmp_path)
        snapshot = freeze_corpus_snapshot(
            db,
            storage,
            project_id=project.id,
            data=CorpusSnapshotCreate(
                name="coverage-corpus",
                documents=[
                    CorpusSnapshotDocumentCreate(
                        document_id=document.id,
                        structure_version_id=structure.id,
                        group_key=str(document.id),
                        source_hash=structure.source_hash,
                    )
                ],
            ),
            actor_user_id=None,
        )
        yield SimpleNamespace(
            db=db,
            project=project,
            task=task,
            users=users,
            guidelines=guidelines,
            target=target_version,
            document=document,
            structure=structure,
            sentences=sentences,
            storage=storage,
            snapshot=snapshot,
        )


def _assignment(scope, guideline_id, *, reviewer=0, status="submitted"):
    assignment = TaskAssignment(
        project_id=scope.project.id,
        task_id=scope.task.id,
        document_id=scope.document.id,
        assignee_user_id=scope.users[reviewer].id,
        annotator_id=scope.users[reviewer].username,
        target_version_id=scope.target.id,
        structure_version_id=scope.structure.id,
        guideline_version_id=guideline_id,
        assignment_scope_key=f"target:{scope.target.id}:guideline:{guideline_id}",
        status=status,
    )
    scope.db.add(assignment)
    return assignment


def _coverage(scope, guideline_id, start, end, *, reviewer=0):
    coverage = EvidenceReviewCoverage(
        project_id=scope.project.id,
        document_id=scope.document.id,
        structure_version_id=scope.structure.id,
        target_version_id=scope.target.id,
        guideline_version_id=guideline_id,
        reviewer_user_id=scope.users[reviewer].id,
        start_sentence_id=scope.sentences[start].id,
        end_sentence_id=scope.sentences[end].id,
        start_sentence_ordinal=start,
        end_sentence_ordinal=end,
    )
    scope.db.add(coverage)
    return coverage


def _gold(scope, guideline_id, ordinal, *, source_annotation_ids=()):
    return _block(
        scope,
        guideline_id,
        ordinal,
        status="gold",
        attributes={
            "adjudication": {
                "strategy": "a",
                "source_annotation_ids": list(source_annotation_ids),
            }
        },
    )


def _block(scope, guideline_id, ordinal, *, status, attributes=None):
    sentence = scope.sentences[ordinal]
    annotation = Annotation(
        project_id=scope.project.id,
        document_id=scope.document.id,
        annotation_type="evidence_block",
        label="evidence_block",
        guideline_version_id=guideline_id,
        start_offset=sentence.start_offset,
        end_offset=sentence.end_offset,
        text_span=scope.document.text[sentence.start_offset : sentence.end_offset],
        status=status,
        source="human",
        annotator_user_id=scope.users[0].id,
        annotator_id=scope.users[0].username,
        attributes=attributes or {},
    )
    annotation.evidence_block = EvidenceBlockAnnotation(
        structure_version_id=scope.structure.id,
        target_version_id=scope.target.id,
        start_sentence_id=sentence.id,
        end_sentence_id=sentence.id,
        start_sentence_ordinal=ordinal,
        end_sentence_ordinal=ordinal,
        labels=["supporting"],
        locked=status == "gold",
    )
    scope.db.add(annotation)
    scope.db.flush()
    return annotation


def _freeze(scope, guideline_ids=()):
    scope.db.commit()
    return freeze_annotation_set(
        scope.db,
        scope.storage,
        project_id=scope.project.id,
        data=AnnotationSetCreate(
            name="frozen-coverage",
            corpus_snapshot_id=scope.snapshot.id,
            target_version_ids=[scope.target.id],
            guideline_version_ids=list(guideline_ids),
        ),
        actor_user_id=None,
    )


@pytest.mark.parametrize("null_guideline", [False, True])
@pytest.mark.parametrize("open_status", ["assigned", "in_progress"])
def test_freeze_does_not_export_open_round_coverage_as_negatives(
    frozen_scope, null_guideline, open_status
):
    scope = frozen_scope
    frozen_guideline = None if null_guideline else scope.guidelines[0].id
    _assignment(scope, frozen_guideline)
    _coverage(scope, frozen_guideline, 0, 0)
    _assignment(scope, scope.guidelines[1].id, status=open_status)
    _coverage(scope, scope.guidelines[1].id, 1, 2)

    annotation_set = _freeze(scope)
    rows = list(
        TrainingWindowsJSONLFormat().iter_rows(
            ExportContext(
                db=scope.db,
                project_id=scope.project.id,
                corpus_snapshot=scope.snapshot,
                annotation_set=annotation_set,
            )
        )
    )
    assert rows
    assert {
        sentence["ordinal"]: sentence["label"] for row in rows for sentence in row["sentences"]
    } == {0: "O", 1: "IGNORE", 2: "IGNORE"}


def test_freeze_filters_assignments_before_intersecting_reviewers(frozen_scope):
    scope = frozen_scope
    v1, v2 = (guideline.id for guideline in scope.guidelines)
    _assignment(scope, v1)
    _coverage(scope, v1, 0, 0)
    _assignment(scope, v2, reviewer=1)
    _coverage(scope, v2, 1, 2, reviewer=1)

    annotation_set = _freeze(scope, [v1])
    assert [
        (region.start_sentence_ordinal, region.end_sentence_ordinal)
        for region in annotation_set.reviewed_regions
    ] == [(0, 0)]
    assert annotation_set.reviewed_regions[0].metadata_["reviewer_user_ids"] == [scope.users[0].id]


def test_freeze_filters_gold_annotations_by_requested_guideline(frozen_scope):
    scope = frozen_scope
    v1, v2 = (guideline.id for guideline in scope.guidelines)
    _assignment(scope, v1)
    _coverage(scope, v1, 0, 2)
    selected = _gold(scope, v1, 0)
    _gold(scope, v2, 1)
    _gold(scope, None, 2)

    annotation_set = _freeze(scope, [v1])
    assert [item.source_annotation_id for item in annotation_set.items] == [selected.id]
    assert annotation_set.guideline_version_ids == [v1]


@pytest.mark.parametrize("assignment_status", ["submitted", "adjudication_ready"])
@pytest.mark.parametrize("block_status", ["draft", "accepted"])
def test_freeze_rejects_reviewed_blocks_awaiting_adjudication(
    frozen_scope, assignment_status, block_status
):
    scope = frozen_scope
    v1 = scope.guidelines[0].id
    _assignment(scope, v1, status=assignment_status)
    _coverage(scope, v1, 0, 2)
    _gold(scope, v1, 0, source_annotation_ids=[_block(scope, v1, 0, status=block_status).id])
    pending = _block(scope, v1, 2, status=block_status)

    with pytest.raises(ValidationError, match=rf"awaiting adjudication.*\[{pending.id}\]"):
        _freeze(scope, [v1])


@pytest.mark.parametrize("assignment_status", ["adjudicated", "completed"])
def test_freeze_treats_unpromoted_blocks_as_negative_once_adjudicated(
    frozen_scope, assignment_status
):
    scope = frozen_scope
    v1 = scope.guidelines[0].id
    _assignment(scope, v1, status=assignment_status)
    _coverage(scope, v1, 0, 2)
    _block(scope, v1, 1, status="accepted")

    annotation_set = _freeze(scope, [v1])
    assert annotation_set.block_count == 0
    assert annotation_set.reviewed_region_count == 1


def test_freeze_rejects_guideline_without_finalized_assignments(frozen_scope):
    scope = frozen_scope
    v1, v2 = (guideline.id for guideline in scope.guidelines)
    _assignment(scope, v1)
    _coverage(scope, v1, 0, 0)
    _assignment(scope, v2, status="in_progress")
    _coverage(scope, v2, 1, 2)

    with pytest.raises(ValidationError, match="No reviewed evidence coverage"):
        _freeze(scope, [v2])


def test_freeze_requires_scoped_coverage_from_every_finalized_reviewer(frozen_scope):
    scope = frozen_scope
    v1, v2 = (guideline.id for guideline in scope.guidelines)
    _assignment(scope, v1)
    _coverage(scope, v1, 0, 2)
    _assignment(scope, v1, reviewer=1)
    _assignment(scope, v2, reviewer=1, status="in_progress")
    _coverage(scope, v2, 0, 2, reviewer=1)

    with pytest.raises(ValidationError, match="No reviewed evidence coverage"):
        _freeze(scope)


def test_freeze_unions_finalized_rounds_per_reviewer_then_intersects(frozen_scope):
    scope = frozen_scope
    v1, v2 = (guideline.id for guideline in scope.guidelines)
    _assignment(scope, v1)
    _coverage(scope, v1, 0, 0)
    _assignment(scope, v2)
    _coverage(scope, v2, 1, 2)
    _assignment(scope, v1, reviewer=1)
    _coverage(scope, v1, 1, 1, reviewer=1)

    annotation_set = _freeze(scope)
    assert [
        (region.start_sentence_ordinal, region.end_sentence_ordinal)
        for region in annotation_set.reviewed_regions
    ] == [(1, 1)]


def test_equivalent_coverage_has_identical_manifest_and_hash(frozen_scope):
    scope = frozen_scope
    guideline_id = scope.guidelines[0].id
    _assignment(scope, guideline_id)
    _coverage(scope, guideline_id, 0, 2)
    first = _freeze(scope)
    first_hash = first.artifact.content_hash

    scope.db.query(EvidenceReviewCoverage).delete()
    _coverage(scope, guideline_id, 1, 2)
    _coverage(scope, guideline_id, 0, 0)
    _coverage(scope, guideline_id, 0, 1)
    second = _freeze(scope)

    assert second.artifact.content_hash == first_hash
    assert second.id == first.id
    assert [
        (region.start_sentence_ordinal, region.end_sentence_ordinal)
        for region in second.reviewed_regions
    ] == [(0, 2)]


def test_add_lineage_edge_locks_project_and_handles_duplicate_integrity_error(
    frozen_scope, test_engine, monkeypatch,
):
    from sqlalchemy.orm import Query

    from al_medlit.lineage.models import LineageArtifact, LineageEdge
    from al_medlit.lineage.service import add_lineage_edge

    scope = frozen_scope
    upstream = LineageArtifact(
        project_id=scope.project.id,
        artifact_type="corpus_snapshot",
        schema_version="1.0",
        content_hash="a" * 64,
        storage_key="projects/lineage/upstream.json",
        content_type="application/json",
        size_bytes=12,
        manifest={},
    )
    downstream = LineageArtifact(
        project_id=scope.project.id,
        artifact_type="annotation_set",
        schema_version="1.0",
        content_hash="b" * 64,
        storage_key="projects/lineage/downstream.json",
        content_type="application/json",
        size_bytes=12,
        manifest={},
    )
    second_downstream = LineageArtifact(
        project_id=scope.project.id,
        artifact_type="export",
        schema_version="1.0",
        content_hash="c" * 64,
        storage_key="projects/lineage/downstream2.json",
        content_type="application/json",
        size_bytes=12,
        manifest={},
    )
    scope.db.add_all([upstream, downstream, second_downstream])
    scope.db.commit()

    locked_entities: list[object] = []
    real_with_for_update = Query.with_for_update

    def track_with_for_update(query, *args, **kwargs):
        locked_entities.append(query.column_descriptions[0].get("entity"))
        return real_with_for_update(query, *args, **kwargs)

    monkeypatch.setattr(Query, "with_for_update", track_with_for_update)
    edge = add_lineage_edge(
        scope.db,
        upstream_artifact_id=upstream.id,
        downstream_artifact_id=downstream.id,
        relationship_type="derived_from",
    )
    scope.db.commit()
    assert Project in locked_entities
    assert edge.id is not None

    # Idempotent repeat returns the existing edge.
    repeated = add_lineage_edge(
        scope.db,
        upstream_artifact_id=upstream.id,
        downstream_artifact_id=downstream.id,
        relationship_type="derived_from",
    )
    assert repeated.id == edge.id

    # Simulate a concurrent writer inserting the exact same edge right after the
    # pre-insert existence check so flush hits IntegrityError.
    real_add = scope.db.add
    injected = False

    def inject_duplicate_before_add(instance):
        nonlocal injected
        if isinstance(instance, LineageEdge) and not injected:
            injected = True
            with Session(test_engine) as concurrent_db:
                concurrent_db.add(
                    LineageEdge(
                        upstream_artifact_id=upstream.id,
                        downstream_artifact_id=second_downstream.id,
                        relationship_type="exported_as",
                        metadata_={},
                    )
                )
                concurrent_db.commit()
        return real_add(instance)

    monkeypatch.setattr(scope.db, "add", inject_duplicate_before_add)
    recovered = add_lineage_edge(
        scope.db,
        upstream_artifact_id=upstream.id,
        downstream_artifact_id=second_downstream.id,
        relationship_type="exported_as",
    )
    assert injected is True
    assert recovered.upstream_artifact_id == upstream.id
    assert recovered.downstream_artifact_id == second_downstream.id
    assert recovered.relationship_type == "exported_as"
    scope.db.commit()


def test_lineage_graph_bounds_depth_and_nodes(frozen_scope):
    from al_medlit.lineage.models import LineageArtifact
    from al_medlit.lineage.service import add_lineage_edge, lineage_graph

    scope = frozen_scope
    chain = [
        LineageArtifact(
            project_id=scope.project.id,
            artifact_type="corpus_snapshot",
            schema_version="1.0",
            content_hash=f"{index:064x}",
            storage_key=f"projects/lineage/chain-{index}.json",
            content_type="application/json",
            size_bytes=10,
            manifest={},
        )
        for index in range(25)
    ]
    scope.db.add_all(chain)
    scope.db.flush()
    for upstream, downstream in zip(chain, chain[1:], strict=False):
        add_lineage_edge(
            scope.db,
            upstream_artifact_id=upstream.id,
            downstream_artifact_id=downstream.id,
            relationship_type="derived_from",
        )
    scope.db.commit()

    depth_bounded_artifacts, depth_bounded_edges = lineage_graph(
        scope.db, chain[0].id, max_depth=3, max_nodes=100
    )
    assert [a.id for a in depth_bounded_artifacts] == [a.id for a in chain[:4]]
    assert len(depth_bounded_edges) == 3

    node_bounded_artifacts, node_bounded_edges = lineage_graph(
        scope.db, chain[0].id, max_depth=20, max_nodes=5
    )
    assert len(node_bounded_artifacts) == 5
    bounded_ids = {a.id for a in node_bounded_artifacts}
    assert all(
        edge.upstream_artifact_id in bounded_ids and edge.downstream_artifact_id in bounded_ids
        for edge in node_bounded_edges
    )

    default_artifacts, default_edges = lineage_graph(scope.db, chain[0].id)
    assert len(default_artifacts) <= 17
    assert len(default_edges) <= 16

    with pytest.raises(ValidationError):
        lineage_graph(scope.db, chain[0].id, max_depth=-1)
    with pytest.raises(ValidationError):
        lineage_graph(scope.db, chain[0].id, max_nodes=0)


def test_register_export_artifact_rejects_mismatched_snapshot_and_missing_annotation_set(
    frozen_scope,
):
    from al_medlit.lineage.service import register_export_artifact

    scope = frozen_scope
    _assignment(scope, scope.guidelines[0].id)
    _coverage(scope, scope.guidelines[0].id, 0, 2)
    aset = _freeze(scope, [scope.guidelines[0].id])

    other_doc = corpus_service.create_document(
        scope.db, DocumentCreate(project_id=scope.project.id, text="Other doc.")
    )
    other_struct = other_doc.active_structure_version
    scope.db.commit()
    other_snap = freeze_corpus_snapshot(
        scope.db,
        scope.storage,
        project_id=scope.project.id,
        data=CorpusSnapshotCreate(
            name="other-snapshot",
            documents=[
                CorpusSnapshotDocumentCreate(
                    document_id=other_doc.id,
                    structure_version_id=other_struct.id,
                    group_key=str(other_doc.id),
                    source_hash=other_struct.source_hash,
                )
            ],
        ),
        actor_user_id=None,
    )
    import io

    stored = scope.storage.put_stream("projects/export/mismatch.jsonl", io.BytesIO(b"{}\n"))
    with pytest.raises(ValidationError, match="snapshot"):
        register_export_artifact(
            scope.db,
            project_id=scope.project.id,
            stored=stored,
            format_key="evidence-blocks-v1",
            file_name="mismatch.jsonl",
            row_count=1,
            actor_user_id=None,
            corpus_snapshot_id=other_snap.id,
            annotation_set_id=aset.id,
        )
    with pytest.raises(ValidationError, match="Annotation set"):
        register_export_artifact(
            scope.db,
            project_id=scope.project.id,
            stored=stored,
            format_key="evidence-blocks-v1",
            file_name="missing-aset.jsonl",
            row_count=1,
            actor_user_id=None,
            corpus_snapshot_id=scope.snapshot.id,
            annotation_set_id=999_999,
        )


def test_freeze_annotation_set_and_lineage_graph_handle_over_1000_ids_on_sqlite(
    frozen_scope,
):
    import sqlite3

    from al_medlit.corpus.models import Document, DocumentStructureVersion
    from al_medlit.lineage.models import CorpusSnapshot, CorpusSnapshotDocument, LineageArtifact
    from al_medlit.lineage.service import add_lineage_edge, lineage_graph

    scope = frozen_scope
    docs = [
        Document(project_id=scope.project.id, text=f"Doc {idx}.", source="test", metadata_={})
        for idx in range(1050)
    ]
    scope.db.add_all(docs)
    scope.db.flush()
    structs = [
        DocumentStructureVersion(
            document_id=doc.id,
            version=1,
            segmenter_name="test",
            segmenter_version="1",
            source_hash=f"{idx:064x}",
            text_length=len(doc.text),
            status="ready",
        )
        for idx, doc in enumerate(docs, start=100)
    ]
    scope.db.add_all(structs)
    scope.db.flush()

    snap_artifact = LineageArtifact(
        project_id=scope.project.id,
        artifact_type="corpus_snapshot",
        schema_version="1.0",
        content_hash="f" * 64,
        storage_key="projects/lineage/big-snapshot.json",
        content_type="application/json",
        size_bytes=10,
        manifest={},
    )
    scope.db.add(snap_artifact)
    scope.db.flush()
    big_snap = CorpusSnapshot(
        project_id=scope.project.id,
        artifact_id=snap_artifact.id,
        name="big-snapshot",
        split_strategy="document_grouped_80_10_10",
        split_seed=42,
        document_count=len(docs),
        metadata_={},
    )
    scope.db.add(big_snap)
    scope.db.flush()
    scope.db.add_all(
        [
            CorpusSnapshotDocument(
                snapshot_id=big_snap.id,
                document_id=doc.id,
                structure_version_id=struct.id,
                split="train",
                group_key=str(doc.id),
                source_hash=struct.source_hash,
            )
            for doc, struct in zip(docs, structs, strict=True)
        ]
    )
    scope.db.flush()

    # Connect coverage + assignment to docs[0] so freeze_annotation_set reaches gold_query.
    _assignment(scope, scope.guidelines[0].id)
    _coverage(scope, scope.guidelines[0].id, 0, 0)
    # Also attach docs[0] to big_snap with a sentence/coverage, or reuse scope.document in big_snap!
    scope.db.add(
        CorpusSnapshotDocument(
            snapshot_id=big_snap.id,
            document_id=scope.document.id,
            structure_version_id=scope.structure.id,
            split="train",
            group_key=str(scope.document.id),
            source_hash=scope.structure.source_hash,
        )
    )

    # Also build a 1,050-node star graph for lineage_graph chunked artifact fetch.
    hub = LineageArtifact(
        project_id=scope.project.id,
        artifact_type="corpus_snapshot",
        schema_version="1.0",
        content_hash="e" * 64,
        storage_key="projects/lineage/hub.json",
        content_type="application/json",
        size_bytes=10,
        manifest={},
    )
    leaves = [
        LineageArtifact(
            project_id=scope.project.id,
            artifact_type="export",
            schema_version="1.0",
            content_hash=f"{idx:064x}",
            storage_key=f"projects/lineage/leaf-{idx}.json",
            content_type="application/json",
            size_bytes=10,
            manifest={},
        )
        for idx in range(5000, 6050)
    ]
    scope.db.add_all([hub, *leaves])
    scope.db.flush()
    for leaf in leaves:
        add_lineage_edge(
            scope.db,
            upstream_artifact_id=hub.id,
            downstream_artifact_id=leaf.id,
            relationship_type="exported_as",
        )
    scope.db.commit()

    raw_conn = scope.db.connection().connection.driver_connection
    previous_limit = raw_conn.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER)
    raw_conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
    try:
        aset = freeze_annotation_set(
            scope.db,
            scope.storage,
            project_id=scope.project.id,
            data=AnnotationSetCreate(
                name="big-frozen",
                corpus_snapshot_id=big_snap.id,
                target_version_ids=[scope.target.id],
                guideline_version_ids=[scope.guidelines[0].id],
            ),
            actor_user_id=None,
        )
        assert aset.reviewed_region_count == 1

        graph_artifacts, graph_edges = lineage_graph(
            scope.db, hub.id, max_depth=2, max_nodes=1051
        )
        assert len(graph_artifacts) == 1051
        assert len(graph_edges) == 1050
    finally:
        raw_conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, previous_limit)
