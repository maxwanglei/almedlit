"""Phase 7A Slice 6 tests: annotation, corpus, PubMed, batching, routes, and DB sessions."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import event
from sqlalchemy.orm import Session

from al_medlit.annotation import service as annotation_service
from al_medlit.annotation.models import Annotation, AnnotationCorrection
from al_medlit.annotation.schemas import AnnotationCorrectionCreate
from al_medlit.auth.models import User
from al_medlit.auth.security import create_access_token, hash_password
from al_medlit.co_learning.error_guideline_learning import events as egl_events
from al_medlit.co_learning.error_guideline_learning import service as egl_service
from al_medlit.co_learning.error_guideline_learning.models import ErrorPattern
from al_medlit.co_learning.error_guideline_learning.phenotyper import (
    infer_error_type_from_correction,
)
from al_medlit.core.exceptions import ValidationError
from al_medlit.core.storage import LocalObjectStorage
from al_medlit.corpus import service as corpus_service
from al_medlit.corpus.models import DocumentSentence
from al_medlit.corpus.schemas import DocumentCreate
from al_medlit.corpus.segmentation import segment_document, text_sha256
from al_medlit.evidence import service as evidence_service
from al_medlit.evidence.models import (
    EvidenceBlockAnnotation,
    EvidenceReviewCoverage,
    EvidenceTarget,
    EvidenceTargetVersion,
)
from al_medlit.guideline.models import GuidelineVersion
from al_medlit.iaa import alignment as iaa_alignment
from al_medlit.importers import pubmed
from al_medlit.importers import service as importer_service
from al_medlit.lineage.schemas import (
    AnnotationSetCreate,
    CorpusSnapshotCreate,
    CorpusSnapshotDocumentCreate,
)
from al_medlit.lineage.service import freeze_annotation_set, freeze_corpus_snapshot
from al_medlit.project.models import Project, ProjectTask, TaskAssignment
from al_medlit.workspace import capability_service
from al_medlit.workspace import service as workspace_service


def _auth_headers(user: User) -> dict[str, str]:
    return {"Authorization": f"Bearer {create_access_token(str(user.id))}"}


def _make_user(db: Session, username: str) -> User:
    user = User(
        username=username,
        password_hash=hash_password("strong-password"),
        display_name=username,
        is_active=True,
    )
    db.add(user)
    db.flush()
    return user


# --- Item 1: NUL & lone surrogates + section_kind limit ---------------------


def test_document_rejects_nul_and_lone_surrogates_in_text_fields_and_metadata(client):
    project = client.post("/api/projects", json={"name": "phase7a-nul-doc"}).json()
    pid = project["id"]

    cases = [
        (
            "text surrogate",
            f'{{"project_id":{pid},"external_id":"a1","title":"t",'
            f'"text":"abc \\ud83d def","metadata_":{{}}}}',
        ),
        (
            "text nul",
            f'{{"project_id":{pid},"external_id":"a2","title":"t",'
            f'"text":"abc \\u0000 def","metadata_":{{}}}}',
        ),
        (
            "title surrogate",
            f'{{"project_id":{pid},"external_id":"a3","title":"t \\ud83d",'
            f'"text":"clean","metadata_":{{}}}}',
        ),
        (
            "title nul",
            f'{{"project_id":{pid},"external_id":"a4","title":"t \\u0000",'
            f'"text":"clean","metadata_":{{}}}}',
        ),
        (
            "ext nul",
            f'{{"project_id":{pid},"external_id":"e\\u00001","title":"t",'
            f'"text":"clean","metadata_":{{}}}}',
        ),
        (
            "source surrogate",
            f'{{"project_id":{pid},"external_id":"a5","title":"t",'
            f'"text":"clean","source":"s\\ud800","metadata_":{{}}}}',
        ),
        (
            "meta val surrogate",
            f'{{"project_id":{pid},"external_id":"a6","title":"t",'
            f'"text":"clean","metadata_":{{"nested":["\\ud83d"]}}}}',
        ),
        (
            "meta val nul",
            f'{{"project_id":{pid},"external_id":"a7","title":"t",'
            f'"text":"clean","metadata_":{{"k":"v\\u0000"}}}}',
        ),
        (
            "meta key nul",
            f'{{"project_id":{pid},"external_id":"a8","title":"t",'
            f'"text":"clean","metadata_":{{"k\\u0000":"v"}}}}',
        ),
    ]
    for label, raw_body in cases:
        resp = client.post(
            "/api/documents",
            content=raw_body,
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 422, f"{label}: got {resp.status_code} {resp.text}"


def test_annotation_and_correction_reject_nul_and_lone_surrogates(client):
    project = client.post("/api/projects", json={"name": "phase7a-nul-ann"}).json()
    doc = client.post(
        "/api/documents",
        json={
            "project_id": project["id"],
            "external_id": "clean-doc",
            "title": "Clean",
            "text": "aspirin reduces pain",
            "metadata_": {},
        },
    ).json()

    bad_creates = [
        ("attr surrogate", '"attributes":{"k":"\\ud83d"}'),
        ("attr nul", '"attributes":{"k":"\\u0000"}'),
        ("attr nested key", '"attributes":{"nested":{"bad\\udfff":"ok"}}'),
        ("evidence surrogate", '"evidence":{"note":"\\ud83d"}'),
        ("evidence nul", '"evidence":{"note":"\\u0000"}'),
        ("label nul", '"label":"Drug\\u0000"'),
    ]
    for name, extra in bad_creates:
        label_part = "" if '"label":' in extra else '"label":"Drug",'
        body = (
            f'{{"project_id":{project["id"]},"document_id":{doc["id"]},'
            f'"annotation_type":"entity",{label_part}"start_offset":0,"end_offset":7,{extra}}}'
        )
        resp = client.post(
            "/api/annotations",
            content=body,
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 422, f"{name}: got {resp.status_code} {resp.text}"

    valid = client.post(
        "/api/annotations",
        json={
            "project_id": project["id"],
            "document_id": doc["id"],
            "annotation_type": "entity",
            "label": "Drug",
            "start_offset": 0,
            "end_offset": 7,
        },
    )
    assert valid.status_code == 200, valid.text
    ann_id = valid.json()["id"]

    for name, patch_body in (
        ("patch attr surrogate", '{"attributes":{"k":"\\ud83d"}}'),
        ("patch evidence nul", '{"evidence":{"k":"\\u0000"}}'),
        ("patch label surrogate", '{"label":"Drug\\ud83d"}'),
    ):
        resp = client.patch(
            f"/api/annotations/{ann_id}",
            content=patch_body,
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 422, f"{name}: got {resp.status_code} {resp.text}"

    for name, corr_body in (
        (
            "correction note nul",
            f'{{"project_id":{project["id"]},"document_id":{doc["id"]},'
            f'"original_annotation_id":{ann_id},"correction_note":"bad\\u0000note"}}',
        ),
        (
            "correction meta surrogate",
            f'{{"project_id":{project["id"]},"document_id":{doc["id"]},'
            f'"original_annotation_id":{ann_id},"metadata_":{{"k":"\\ud83d"}}}}',
        ),
    ):
        resp = client.post(
            "/api/annotations/corrections",
            content=corr_body,
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 422, f"{name}: got {resp.status_code} {resp.text}"


def test_segmentation_rejects_nul_surrogates_and_oversized_section_kind(client):
    with pytest.raises(ValidationError):
        text_sha256("abc \ud83d def")
    with pytest.raises(ValidationError):
        text_sha256("abc \x00 def")
    with pytest.raises(ValidationError):
        segment_document("abc \ud83d def")
    with pytest.raises(ValidationError):
        segment_document("abc \x00 def")

    text = "First sentence."
    for bad_kind in ("k" * 41, "bad\x00kind", "bad\ud83dkind"):
        source_meta = {
            "format": "jats-v1",
            "blocks": [
                {
                    "start_offset": 0,
                    "end_offset": len(text),
                    "section_path": ["Intro"],
                    "section_title": "Intro",
                    "section_kind": bad_kind,
                    "locator": {"jats_path": "/body/p[1]"},
                }
            ],
        }
        with pytest.raises(ValidationError):
            segment_document(text, source_metadata=source_meta)

    project = client.post("/api/projects", json={"name": "phase7a-section-kind"}).json()
    too_long = client.post(
        "/api/documents",
        json={
            "project_id": project["id"],
            "external_id": "too-long-kind",
            "title": "Long Kind",
            "text": text,
            "metadata_": {
                "structure_source": {
                    "format": "jats-v1",
                    "blocks": [
                        {
                            "start_offset": 0,
                            "end_offset": len(text),
                            "section_path": ["Intro"],
                            "section_title": "Intro",
                            "section_kind": "x" * 41,
                            "locator": {"jats_path": "/body/p[1]"},
                        }
                    ],
                }
            },
        },
    )
    assert too_long.status_code == 422, too_long.text

    at_limit = client.post(
        "/api/documents",
        json={
            "project_id": project["id"],
            "external_id": "exact-limit-kind",
            "title": "Exact Limit Kind",
            "text": text,
            "metadata_": {
                "structure_source": {
                    "format": "jats-v1",
                    "blocks": [
                        {
                            "start_offset": 0,
                            "end_offset": len(text),
                            "section_path": ["Intro"],
                            "section_title": "Intro",
                            "section_kind": "x" * 40,
                            "locator": {"jats_path": "/body/p[1]"},
                        }
                    ],
                }
            },
        },
    )
    assert at_limit.status_code == 200, at_limit.text


# --- Item 2: table_cell locator validation, IAA alignment, phenotyper -------


def test_table_cell_locator_validated_against_document_tables_on_create_and_update(client):
    project = client.post("/api/projects", json={"name": "phase7a-table-cell"}).json()

    plain_doc = client.post(
        "/api/documents",
        json={
            "project_id": project["id"],
            "external_id": "plain",
            "title": "Plain",
            "text": "aspirin cell",
            "metadata_": {},
        },
    ).json()

    # Ghost cell with offsets on plain-text doc without tables -> 422
    ghost_with_offsets = client.post(
        "/api/annotations",
        json={
            "project_id": project["id"],
            "document_id": plain_doc["id"],
            "annotation_type": "table_cell",
            "label": "C",
            "start_offset": 0,
            "end_offset": 7,
            "attributes": {
                "cell_locator": {
                    "table_id": "no-such-table",
                    "row_index": 999,
                    "col_index": 999,
                }
            },
        },
    )
    assert ghost_with_offsets.status_code == 422, ghost_with_offsets.text

    # Offset-less ghost cell on plain-text doc without tables -> 422
    ghost_offsetless = client.post(
        "/api/annotations",
        json={
            "project_id": project["id"],
            "document_id": plain_doc["id"],
            "annotation_type": "table_cell",
            "label": "C",
            "attributes": {
                "cell_locator": {
                    "table_id": "table_1",
                    "row_index": 0,
                    "col_index": 0,
                }
            },
        },
    )
    assert ghost_offsetless.status_code == 422, ghost_offsetless.text

    # Offsets-only table_cell (no cell_locator) remains valid on plain-text doc
    offsets_only = client.post(
        "/api/annotations",
        json={
            "project_id": project["id"],
            "document_id": plain_doc["id"],
            "annotation_type": "table_cell",
            "label": "C",
            "start_offset": 0,
            "end_offset": 7,
        },
    )
    assert offsets_only.status_code == 200, offsets_only.text

    table_doc = client.post(
        "/api/documents",
        json={
            "project_id": project["id"],
            "external_id": "with-table",
            "title": "Table Doc",
            "text": "aspirin 10 uM",
            "metadata_": {
                "structure_source": {
                    "tables": [
                        {
                            "table_id": "table_1",
                            "title": "Table 1",
                            "headers": ["Drug", "IC50"],
                            "rows": [
                                ["Aspirin", "10 uM"],
                                ["Ibuprofen", "20 uM"],
                            ],
                        }
                    ]
                }
            },
        },
    ).json()

    valid_header = client.post(
        "/api/annotations",
        json={
            "project_id": project["id"],
            "document_id": table_doc["id"],
            "annotation_type": "table_cell",
            "label": "Header",
            "attributes": {
                "cell_locator": {
                    "table_id": "table_1",
                    "row_index": 0,
                    "col_index": 1,
                    "cell_role": "col_header",
                }
            },
        },
    )
    assert valid_header.status_code == 200, valid_header.text

    valid_data = client.post(
        "/api/annotations",
        json={
            "project_id": project["id"],
            "document_id": table_doc["id"],
            "annotation_type": "table_cell",
            "label": "Measurement",
            "attributes": {
                "cell_locator": {
                    "table_id": "table_1",
                    "row_index": 2,
                    "col_index": 1,
                    "cell_role": "data",
                }
            },
        },
    )
    assert valid_data.status_code == 200, valid_data.text
    valid_id = valid_data.json()["id"]

    for bad_locator in (
        {"table_id": "table_2", "row_index": 0, "col_index": 0},
        {"table_id": "table_1", "row_index": 3, "col_index": 0},
        {"table_id": "table_1", "row_index": 1, "col_index": 2},
    ):
        bad_create = client.post(
            "/api/annotations",
            json={
                "project_id": project["id"],
                "document_id": table_doc["id"],
                "annotation_type": "table_cell",
                "label": "Measurement",
                "attributes": {"cell_locator": bad_locator},
            },
        )
        assert bad_create.status_code == 422, f"{bad_locator}: {bad_create.text}"

        bad_patch = client.patch(
            f"/api/annotations/{valid_id}",
            json={"attributes": {"cell_locator": bad_locator}},
        )
        assert bad_patch.status_code == 422, f"patch {bad_locator}: {bad_patch.text}"


def test_iaa_table_cell_alignment_uses_offsets_consistently_with_or_without_locator():
    ann_with_locator = SimpleNamespace(
        annotation_type="table_cell",
        document_id=1,
        start_offset=0,
        end_offset=7,
        label="C",
        annotator_id="a",
        attributes={"cell_locator": {"table_id": "T1", "row_index": 1, "col_index": 1}},
    )
    ann_without_locator = SimpleNamespace(
        annotation_type="table_cell",
        document_id=1,
        start_offset=0,
        end_offset=7,
        label="C",
        annotator_id="b",
        attributes={},
    )
    annotators, items, _ = iaa_alignment.build_rating_matrix(
        [ann_with_locator, ann_without_locator]
    )
    assert annotators == ["a", "b"]
    assert items == [{"a": "C", "b": "C"}]


def test_phenotyper_compares_offsets_types_relations_attributes_and_evidence(db):
    # Shifted offsets with identical text_span -> boundary_error
    assert (
        infer_error_type_from_correction(
            original_span="aspirin",
            corrected_span="aspirin",
            original_label="Drug",
            corrected_label="Drug",
            original_offsets=(0, 7),
            corrected_offsets=(30, 37),
            original_present=True,
            corrected_present=True,
        )
        == "boundary_error"
    )
    # Offset-less false positive / omission
    assert (
        infer_error_type_from_correction(
            original_span=None,
            corrected_span=None,
            original_label="treats",
            corrected_label=None,
            original_type="relation",
            corrected_type=None,
            original_present=True,
            corrected_present=False,
        )
        == "false_positive"
    )
    assert (
        infer_error_type_from_correction(
            original_span=None,
            corrected_span=None,
            original_label=None,
            corrected_label="treats",
            original_type=None,
            corrected_type="relation",
            original_present=False,
            corrected_present=True,
        )
        == "missing_entity"
    )
    # Relation head/tail swap with identical label -> role_confusion
    assert (
        infer_error_type_from_correction(
            original_span=None,
            corrected_span=None,
            original_label="treats",
            corrected_label="treats",
            original_type="relation",
            corrected_type="relation",
            original_relation_endpoints=(10, 20),
            corrected_relation_endpoints=(20, 10),
            original_present=True,
            corrected_present=True,
        )
        == "role_confusion"
    )
    # Annotation type change -> role_confusion
    assert (
        infer_error_type_from_correction(
            original_span="aspirin",
            corrected_span="aspirin",
            original_label="Drug",
            corrected_label="Drug",
            original_type="entity",
            corrected_type="table_cell",
            original_present=True,
            corrected_present=True,
        )
        == "role_confusion"
    )
    # cell_locator coordinate shift -> boundary_error; cell_role change -> role_confusion
    assert (
        infer_error_type_from_correction(
            original_span=None,
            corrected_span=None,
            original_label="Measurement",
            corrected_label="Measurement",
            original_type="table_cell",
            corrected_type="table_cell",
            original_attributes={
                "cell_locator": {"table_id": "t1", "row_index": 1, "col_index": 1}
            },
            corrected_attributes={
                "cell_locator": {"table_id": "t1", "row_index": 2, "col_index": 1}
            },
            original_present=True,
            corrected_present=True,
        )
        == "boundary_error"
    )
    assert (
        infer_error_type_from_correction(
            original_span=None,
            corrected_span=None,
            original_label="Measurement",
            corrected_label="Measurement",
            original_type="table_cell",
            corrected_type="table_cell",
            original_attributes={
                "cell_locator": {
                    "table_id": "t1",
                    "row_index": 1,
                    "col_index": 1,
                    "cell_role": "data",
                }
            },
            corrected_attributes={
                "cell_locator": {
                    "table_id": "t1",
                    "row_index": 1,
                    "col_index": 1,
                    "cell_role": "row_header",
                }
            },
            original_present=True,
            corrected_present=True,
        )
        == "role_confusion"
    )
    # Ontology attribute change -> ontology_error
    assert (
        infer_error_type_from_correction(
            original_span="aspirin",
            corrected_span="aspirin",
            original_label="Drug",
            corrected_label="Drug",
            original_attributes={"concept_id": "MESH:D001241"},
            corrected_attributes={"concept_id": "MESH:D007052"},
            original_present=True,
            corrected_present=True,
        )
        == "ontology_error"
    )

    # End-to-end upsert_pattern_from_correction wiring
    workspace = workspace_service.ensure_default_workspace(db)
    project = Project(name="phenotyper-e2e", workspace_id=workspace.id)
    db.add(project)
    db.flush()
    doc = corpus_service.create_document(
        db,
        DocumentCreate(
            project_id=project.id,
            text="aspirin treats headache and aspirin prevents stroke.",
        ),
        commit=False,
    )
    e1 = Annotation(
        project_id=project.id,
        document_id=doc.id,
        annotation_type="entity",
        label="Drug",
        start_offset=0,
        end_offset=7,
        text_span="aspirin",
    )
    e2 = Annotation(
        project_id=project.id,
        document_id=doc.id,
        annotation_type="entity",
        label="Drug",
        start_offset=28,
        end_offset=35,
        text_span="aspirin",
    )
    r1 = Annotation(
        project_id=project.id,
        document_id=doc.id,
        annotation_type="relation",
        label="relates",
    )
    r2 = Annotation(
        project_id=project.id,
        document_id=doc.id,
        annotation_type="relation",
        label="relates",
    )
    db.add_all([e1, e2])
    db.flush()
    r1.head_annotation_id, r1.tail_annotation_id = e1.id, e2.id
    r2.head_annotation_id, r2.tail_annotation_id = e2.id, e1.id
    db.add_all([r1, r2])
    db.flush()

    shift_corr = AnnotationCorrection(
        project_id=project.id,
        document_id=doc.id,
        original_annotation_id=e1.id,
        corrected_annotation_id=e2.id,
        correction_source="human",
    )
    swap_corr = AnnotationCorrection(
        project_id=project.id,
        document_id=doc.id,
        original_annotation_id=r1.id,
        corrected_annotation_id=r2.id,
        correction_source="human",
    )
    db.add_all([shift_corr, swap_corr])
    db.commit()

    shift_pattern = egl_service.upsert_pattern_from_correction(db, shift_corr)
    swap_pattern = egl_service.upsert_pattern_from_correction(db, swap_corr)
    assert shift_pattern.error_type == "boundary_error"
    assert swap_pattern.error_type == "role_confusion"


# --- Item 3: SQL pagination, bulk structure inserts, batched freeze queries --


def test_evidence_list_commands_paginates_in_sql_and_filters_by_guideline(client, db):
    from test_evidence_blocks import _block_payload, _setup_evidence_project

    ctx = _setup_evidence_project(client, "phase7a-cmd-sql-page")
    project_id = ctx["project"]["id"]
    document_id = ctx["document"]["id"]
    target_version_id = ctx["version"]["id"]
    structure_version_id = ctx["structure"]["structure_version"]["id"]

    # Use the 3 sentences across two isolated guideline scopes.
    g1 = ctx["guideline"]
    g2 = client.post(
        "/api/guidelines",
        json={"project_id": project_id, "version_label": "v2", "status": "draft"},
    ).json()

    created_g1 = []
    for sent_ord in (0, 1):
        payload = _block_payload(ctx, sent_ord, sent_ord)
        payload["guideline_version_id"] = g1["id"]
        resp = client.post("/api/annotations", json=payload)
        assert resp.status_code == 200, resp.text
        created_g1.append(resp.json())

    # Merge the two g1 blocks (multi-row command!)
    merge_resp = client.post(
        "/api/annotations/evidence-blocks/merge",
        json={
            "annotation_ids": [created_g1[0]["id"], created_g1[1]["id"]],
            "expected_revisions": {
                str(created_g1[0]["id"]): 1,
                str(created_g1[1]["id"]): 1,
            },
        },
    )
    assert merge_resp.status_code == 200, merge_resp.text

    # Add 2 commands under g2 (sentences 0 and 2 — g2 is an isolated guideline scope)
    for sent_ord in (0, 2):
        payload = _block_payload(ctx, sent_ord, sent_ord)
        payload["guideline_version_id"] = g2["id"]
        resp = client.post("/api/annotations", json=payload)
        assert resp.status_code == 200, resp.text

    all_commands = evidence_service.list_commands(
        db,
        project_id=project_id,
        document_id=document_id,
        target_version_id=target_version_id,
        structure_version_id=structure_version_id,
        limit=100,
        offset=0,
    )
    assert len(all_commands) == 5

    executed_sql: list[str] = []

    def capture(_conn, _cursor, statement, _params, _ctx, _many):
        if "evidence_block_revisions" in statement:
            executed_sql.append(statement)

    engine = db.get_bind()
    event.listen(engine, "before_cursor_execute", capture)
    try:
        page = evidence_service.list_commands(
            db,
            project_id=project_id,
            document_id=document_id,
            target_version_id=target_version_id,
            structure_version_id=structure_version_id,
            limit=2,
            offset=1,
        )
        g1_page = evidence_service.list_commands(
            db,
            project_id=project_id,
            document_id=document_id,
            target_version_id=target_version_id,
            structure_version_id=structure_version_id,
            guideline_version_id=g1["id"],
            limit=1,
            offset=1,
        )
    finally:
        event.remove(engine, "before_cursor_execute", capture)

    assert [c["command_group_key"] for c in page] == [
        c["command_group_key"] for c in all_commands[1:3]
    ]
    g1_all = [c for c in all_commands if c["guideline_version_id"] == g1["id"]]
    assert len(g1_all) == 3
    assert [c["command_group_key"] for c in g1_page] == [g1_all[1]["command_group_key"]]
    assert any(
        "GROUP BY" in sql.upper() and "LIMIT" in sql.upper() and "OFFSET" in sql.upper()
        for sql in executed_sql
    ), f"Expected SQL GROUP BY + LIMIT + OFFSET pagination, got: {executed_sql}"


def test_corpus_bulk_structure_insert_avoids_per_paragraph_flushes(db):
    paragraphs = "".join(
        f"<p>Paragraph {i} reports aspirin. Second sentence {i}.</p>"
        for i in range(200)
    )
    xml = (
        '<pmc-articleset><article><front><article-meta>'
        '<article-id pub-id-type="pmc">7777</article-id>'
        f"</article-meta></front><body><sec><title>Results</title>{paragraphs}</sec>"
        "</body></article></pmc-articleset>"
    )
    body = pubmed.parse_pmc_xml_documents(xml)["PMC7777"]
    workspace = workspace_service.ensure_default_workspace(db)
    project = Project(name="phase7a-bulk-structure", workspace_id=workspace.id)
    db.add(project)
    db.commit()

    structure_inserts: list[str] = []

    def capture(_conn, _cursor, statement, _params, _ctx, _many):
        upper = statement.lstrip().upper()
        if upper.startswith("INSERT INTO DOCUMENT_SECTIONS") or upper.startswith(
            "INSERT INTO DOCUMENT_PARAGRAPHS"
        ) or upper.startswith("INSERT INTO DOCUMENT_SENTENCES"):
            structure_inserts.append(statement)

    engine = db.get_bind()
    event.listen(engine, "before_cursor_execute", capture)
    try:
        doc = corpus_service.create_document(
            db,
            DocumentCreate(project_id=project.id, text=body.text, metadata_={}),
            structure_source_metadata=body.structure_source,
            commit=True,
        )
    finally:
        event.remove(engine, "before_cursor_execute", capture)

    assert len(structure_inserts) <= 10, (
        f"Expected batched structure inserts (<=10), got {len(structure_inserts)}"
    )
    structure = corpus_service.get_document_structure(db, doc.id, sentence_limit=500)
    assert structure.range.total_sentences == 401
    assert len(structure.paragraphs) == 201


def test_lineage_freeze_batches_assignment_coverage_and_pending_queries(db, tmp_path):
    workspace = workspace_service.ensure_default_workspace(db)
    project = Project(name="phase7a-lineage-batch", workspace_id=workspace.id)
    task = ProjectTask(
        project=project, annotation_type="evidence_block", display_name="Evidence"
    )
    reviewers = [_make_user(db, f"lin-rev-{i}") for i in range(2)]
    guideline = GuidelineVersion(project=project, version_label="v1")
    targets = []
    for idx in range(2):
        t = EvidenceTarget(project=project, task=task, key=f"t{idx}", name=f"Target {idx}")
        tv = EvidenceTargetVersion(version_number=1, text=f"Target text {idx}?")
        t.versions.append(tv)
        targets.append((t, tv))
    db.add_all([project, task, guideline, *(t for t, _ in targets)])
    db.commit()

    snapshot_docs = []
    docs_and_sents = []
    for idx in range(6):
        doc = corpus_service.create_document(
            db,
            DocumentCreate(project_id=project.id, text=f"Doc {idx} one. Doc {idx} two."),
        )
        sv = doc.active_structure_version
        sents = (
            db.query(DocumentSentence)
            .filter(DocumentSentence.structure_version_id == sv.id)
            .order_by(DocumentSentence.ordinal)
            .all()
        )
        docs_and_sents.append((doc, sv, sents))
        snapshot_docs.append(
            CorpusSnapshotDocumentCreate(
                document_id=doc.id,
                structure_version_id=sv.id,
                group_key=str(doc.id),
                source_hash=sv.source_hash,
            )
        )

    storage = LocalObjectStorage(tmp_path)
    snapshot = freeze_corpus_snapshot(
        db,
        storage,
        project_id=project.id,
        data=CorpusSnapshotCreate(name="batch-snap", documents=snapshot_docs),
        actor_user_id=None,
    )

    for doc, sv, sents in docs_and_sents:
        for _, tv in targets:
            for reviewer in reviewers:
                db.add(
                    TaskAssignment(
                        project_id=project.id,
                        task_id=task.id,
                        document_id=doc.id,
                        assignee_user_id=reviewer.id,
                        annotator_id=reviewer.username,
                        target_version_id=tv.id,
                        structure_version_id=sv.id,
                        guideline_version_id=guideline.id,
                        assignment_scope_key=f"target:{tv.id}:guideline:{guideline.id}",
                        status="submitted",
                    )
                )
                db.add(
                    EvidenceReviewCoverage(
                        project_id=project.id,
                        document_id=doc.id,
                        structure_version_id=sv.id,
                        target_version_id=tv.id,
                        guideline_version_id=guideline.id,
                        reviewer_user_id=reviewer.id,
                        start_sentence_id=sents[0].id,
                        end_sentence_id=sents[1].id,
                        start_sentence_ordinal=0,
                        end_sentence_ordinal=1,
                    )
                )
            gold = Annotation(
                project_id=project.id,
                document_id=doc.id,
                annotation_type="evidence_block",
                label="evidence_block",
                guideline_version_id=guideline.id,
                start_offset=sents[0].start_offset,
                end_offset=sents[0].end_offset,
                text_span=doc.text[sents[0].start_offset : sents[0].end_offset],
                status="gold",
                source="human",
                annotator_user_id=reviewers[0].id,
                annotator_id=reviewers[0].username,
                attributes={"adjudication": {"strategy": "a", "source_annotation_ids": []}},
            )
            gold.evidence_block = EvidenceBlockAnnotation(
                structure_version_id=sv.id,
                target_version_id=tv.id,
                start_sentence_id=sents[0].id,
                end_sentence_id=sents[0].id,
                start_sentence_ordinal=0,
                end_sentence_ordinal=0,
                labels=["supporting"],
                locked=True,
            )
            db.add(gold)
    db.commit()

    table_selects: dict[str, int] = {
        "task_assignments": 0,
        "evidence_review_coverage": 0,
        "annotations": 0,
    }

    def capture(_conn, _cursor, statement, _params, _ctx, _many):
        upper = statement.upper()
        if not upper.lstrip().startswith("SELECT"):
            return
        for tbl in table_selects:
            if f"FROM {tbl.upper()}" in upper:
                table_selects[tbl] += 1

    engine = db.get_bind()
    event.listen(engine, "before_cursor_execute", capture)
    try:
        annotation_set = freeze_annotation_set(
            db,
            storage,
            project_id=project.id,
            data=AnnotationSetCreate(
                name="batched-set",
                corpus_snapshot_id=snapshot.id,
                target_version_ids=[tv.id for _, tv in targets],
                guideline_version_ids=[guideline.id],
            ),
            actor_user_id=None,
        )
    finally:
        event.remove(engine, "before_cursor_execute", capture)

    assert annotation_set.block_count == 12
    assert annotation_set.reviewed_region_count == 12
    # 6 docs * 2 targets * 2 reviewers = 24 assignments; batched queries stay O(1)!
    assert table_selects["task_assignments"] <= 3, table_selects
    assert table_selects["evidence_review_coverage"] <= 3, table_selects
    assert table_selects["annotations"] <= 4, table_selects


# --- Item 4: PubMed MedlineDate, books, table cells/captions, batch cap -----


def test_parse_pubmed_xml_supports_medlinedate_and_pubmed_book_articles():
    xml = """<?xml version="1.0"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>41001</PMID>
      <Article>
        <Journal>
          <Title>Seasonal Journal</Title>
          <JournalIssue><PubDate><MedlineDate>2021 Jan-Feb</MedlineDate></PubDate></JournalIssue>
        </Journal>
        <ArticleTitle>MedlineDate article</ArticleTitle>
        <Abstract><AbstractText>Abstract text.</AbstractText></Abstract>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>41002</PMID>
      <Article>
        <Journal>
          <Title>Cross Year Journal</Title>
          <JournalIssue>
            <PubDate><MedlineDate>1999 Dec-2000 Jan</MedlineDate></PubDate>
          </JournalIssue>
        </Journal>
        <ArticleTitle>Cross-year MedlineDate</ArticleTitle>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
  <PubmedBookArticle>
    <BookDocument>
      <PMID>20301425</PMID>
      <ArticleTitle>BRCA1- and BRCA2-Associated Hereditary Breast Cancer</ArticleTitle>
      <Book>
        <BookTitle>GeneReviews</BookTitle>
        <Publisher><PublisherName>University of Washington, Seattle</PublisherName></Publisher>
        <PubDate><MedlineDate>1998-2023</MedlineDate></PubDate>
      </Book>
      <Abstract><AbstractText>Book chapter summary.</AbstractText></Abstract>
    </BookDocument>
  </PubmedBookArticle>
  <PubmedBookArticle>
    <BookDocument>
      <PMID>20301999</PMID>
      <Book>
        <BookTitle>Whole Book Monograph</BookTitle>
        <PubDate><Year>2017</Year></PubDate>
      </Book>
      <Abstract><AbstractText>Monograph summary.</AbstractText></Abstract>
    </BookDocument>
  </PubmedBookArticle>
</PubmedArticleSet>"""

    parsed = pubmed.parse_pubmed_xml(xml)
    assert parsed["41001"].year == "2021"
    assert parsed["41002"].year == "1999"
    assert "20301425" in parsed
    assert parsed["20301425"].title == "BRCA1- and BRCA2-Associated Hereditary Breast Cancer"
    assert parsed["20301425"].journal == "GeneReviews"
    assert parsed["20301425"].year == "1998"
    assert parsed["20301425"].abstract == "Book chapter summary."
    assert "20301999" in parsed
    assert parsed["20301999"].title == "Whole Book Monograph"
    assert parsed["20301999"].year == "2017"


def test_extract_jats_body_includes_bare_table_cells_and_captions_without_duplication():
    xml = """<pmc-articleset><article><front><article-meta>
      <article-id pub-id-type="pmc">5555</article-id>
    </article-meta></front><body>
      <sec>
        <title>Results</title>
        <table-wrap>
          <caption>Bare table caption text.</caption>
          <table>
            <thead><tr><th>Drug</th><th>IC50</th></tr></thead>
            <tbody>
              <tr><td>Aspirin</td><td>10 uM</td></tr>
              <tr><td><p>Ibuprofen nested</p></td><td>20 uM</td></tr>
            </tbody>
          </table>
        </table-wrap>
      </sec>
    </body></article></pmc-articleset>"""

    body = pubmed.parse_pmc_xml_documents(xml)["PMC5555"]
    texts = [
        body.text[b["start_offset"] : b["end_offset"]]
        for b in body.structure_source["blocks"]
    ]
    assert texts == [
        "Results",
        "Bare table caption text.",
        "Drug",
        "IC50",
        "Aspirin",
        "10 uM",
        "Ibuprofen nested",
        "20 uM",
    ]
    kinds = [b["locator"]["block_kind"] for b in body.structure_source["blocks"]]
    assert kinds == [
        "section_title",
        "caption",
        "table_cell",
        "table_cell",
        "table_cell",
        "table_cell",
        "paragraph",
        "table_cell",
    ]


def test_pubmed_batch_cap_enforced_in_service_and_fetcher():
    too_many = [str(10_000_000 + i) for i in range(1001)]
    too_many_pmc = [f"PMC{i}" for i in range(1, 1002)]
    called = []

    def handler(request: httpx.Request) -> httpx.Response:
        called.append(request.url)
        return httpx.Response(200, text="<PubmedArticleSet/>")

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with pytest.raises(ValidationError):
            importer_service.preview_import(http_client, too_many)
        with pytest.raises(ValidationError):
            importer_service.fetch_import(http_client, too_many, existing={})
        with pytest.raises(ValidationError):
            pubmed.fetch_pubmed_metadata(http_client, too_many)
        with pytest.raises(ValidationError):
            pubmed.resolve_pmcids(http_client, too_many)
        with pytest.raises(ValidationError):
            pubmed.fetch_pmc_documents(http_client, too_many_pmc)
    assert called == []


# --- Item 5: Routes to activate draft guidelines and reject guideline atoms --


def test_activate_draft_guideline_route_auth_supersession_and_not_found(client, db):
    owner = _make_user(db, "g-act-owner")
    annotator = _make_user(db, "g-act-ann")
    ws = workspace_service.create_team_workspace(db, owner, "Guideline Activate WS")
    workspace_service.add_member(db, ws.id, annotator.id, role="annotator")
    capability_service.set_capability(db, ws.id, preset="full", actor_user_id=owner.id)
    db.commit()

    owner_headers = _auth_headers(owner)
    ann_headers = _auth_headers(annotator)

    project = client.post(
        "/api/projects",
        json={"name": "guideline-activate", "workspace_id": ws.id},
        headers=owner_headers,
    ).json()
    v1 = client.post(
        "/api/guidelines",
        json={
            "project_id": project["id"],
            "version_label": "v1",
            "markdown": "Rule 1",
            "status": "active",
        },
        headers=owner_headers,
    ).json()
    v2 = client.post(
        "/api/guidelines",
        json={
            "project_id": project["id"],
            "version_label": "v2",
            "markdown": "Rule 2",
            "status": "draft",
        },
        headers=owner_headers,
    ).json()
    assert v1["status"] == "active"
    assert v2["status"] == "draft"

    assert (
        client.post(f"/api/guidelines/{v2['id']}/activate", headers=ann_headers).status_code
        == 403
    )
    assert (
        client.post("/api/guidelines/999999/activate", headers=owner_headers).status_code
        == 404
    )

    activated = client.post(
        f"/api/guidelines/{v2['id']}/activate",
        headers=owner_headers,
    )
    assert activated.status_code == 200, activated.text
    assert activated.json()["id"] == v2["id"]
    assert activated.json()["status"] == "active"

    listed = client.get(
        f"/api/guidelines?project_id={project['id']}",
        headers=owner_headers,
    ).json()
    statuses = {g["id"]: g["status"] for g in listed}
    assert statuses[v2["id"]] == "active"
    assert statuses[v1["id"]] == "superseded"

    # Also verify personal workspace activation creates personal self-assignments
    personal_user = _make_user(db, "g-act-personal")
    personal_ws = workspace_service.create_personal_workspace(db, personal_user)
    capability_service.set_capability(
        db, personal_ws.id, preset="full", actor_user_id=personal_user.id
    )
    db.commit()
    p_headers = _auth_headers(personal_user)
    p_project = client.post(
        "/api/projects",
        json={
            "name": "personal-guideline-activate",
            "workspace_id": personal_ws.id,
            "tasks": [
                {
                    "annotation_type": "entity",
                    "display_name": "Entity",
                    "labels": [{"name": "Drug", "color": "#2563eb"}],
                }
            ],
        },
        headers=p_headers,
    ).json()
    p_doc = client.post(
        "/api/documents",
        json={"project_id": p_project["id"], "text": "Aspirin works."},
        headers=p_headers,
    ).json()
    # Complete the initial unversioned personal assignment so activating a new
    # guideline opens a fresh personal self-assignment pinned to p_draft.
    db.query(TaskAssignment).filter_by(
        project_id=p_project["id"],
        document_id=p_doc["id"],
        assignee_user_id=personal_user.id,
    ).update({"status": "completed"})
    db.commit()
    p_draft = client.post(
        "/api/guidelines",
        json={
            "project_id": p_project["id"],
            "version_label": "v-personal-2",
            "markdown": "Updated rule",
            "status": "draft",
        },
        headers=p_headers,
    ).json()
    p_act = client.post(
        f"/api/guidelines/{p_draft['id']}/activate",
        headers=p_headers,
    )
    assert p_act.status_code == 200, p_act.text
    db.expire_all()
    assignments = (
        db.query(TaskAssignment)
        .filter_by(
            project_id=p_project["id"],
            document_id=p_doc["id"],
            assignee_user_id=personal_user.id,
            guideline_version_id=p_draft["id"],
        )
        .all()
    )
    assert len(assignments) == 1


def test_reject_guideline_atom_route_auth_conflict_and_not_found(client, db):
    owner = _make_user(db, "atom-rej-owner")
    annotator = _make_user(db, "atom-rej-ann")
    ws = workspace_service.create_team_workspace(db, owner, "Atom Reject WS")
    workspace_service.add_member(db, ws.id, annotator.id, role="annotator")
    capability_service.set_capability(db, ws.id, preset="full", actor_user_id=owner.id)
    db.commit()

    owner_headers = _auth_headers(owner)
    ann_headers = _auth_headers(annotator)

    project = client.post(
        "/api/projects",
        json={"name": "atom-reject", "workspace_id": ws.id},
        headers=owner_headers,
    ).json()
    pattern = client.post(
        "/api/co-learning/error-guideline/patterns",
        json={
            "project_id": project["id"],
            "task_type": "entity",
            "error_type": "boundary_error",
            "description": "Boundary issue",
        },
        headers=owner_headers,
    ).json()
    atom1 = client.post(
        f"/api/co-learning/error-guideline/patterns/{pattern['id']}/draft-guideline-atom",
        json={"rule_text_override": "Candidate rule 1"},
        headers=owner_headers,
    ).json()
    atom2 = client.post(
        f"/api/co-learning/error-guideline/patterns/{pattern['id']}/draft-guideline-atom",
        json={"rule_text_override": "Candidate rule 2"},
        headers=owner_headers,
    ).json()

    base = "/api/co-learning/error-guideline/guideline-atoms"
    assert client.post(f"{base}/{atom1['id']}/reject", headers=ann_headers).status_code == 403
    assert client.post(f"{base}/999999/reject", headers=owner_headers).status_code == 404

    rejected = client.post(f"{base}/{atom1['id']}/reject", headers=owner_headers)
    assert rejected.status_code == 200, rejected.text
    assert rejected.json()["status"] == "rejected"

    # Rejected atom cannot subsequently be approved -> 409
    assert client.post(f"{base}/{atom1['id']}/approve", headers=owner_headers).status_code == 409

    # Accepted atom cannot be rejected -> 409
    approved = client.post(f"{base}/{atom2['id']}/approve", headers=owner_headers)
    assert approved.status_code == 200, approved.text
    assert client.post(f"{base}/{atom2['id']}/reject", headers=owner_headers).status_code == 409


# --- Item 6: Caller DB session in correction handler + savepoint isolation ---


def test_create_correction_uses_caller_session_with_savepoint_isolation(db, monkeypatch):
    egl_events.register_event_handlers()
    owner = _make_user(db, "phase7a-corr-sess-owner")
    workspace = workspace_service.create_team_workspace(db, owner, "Corr Session WS")
    capability_service.set_capability(
        db, workspace.id, preset="full", actor_user_id=owner.id
    )
    project = Project(name="phase7a-corr-session", workspace_id=workspace.id)
    db.add(project)
    db.flush()
    doc = corpus_service.create_document(
        db,
        DocumentCreate(project_id=project.id, text="aspirin reduces fever"),
        commit=False,
    )
    ann = Annotation(
        project_id=project.id,
        document_id=doc.id,
        annotation_type="entity",
        label="Drug",
        start_offset=0,
        end_offset=7,
        text_span="aspirin",
    )
    db.add(ann)
    db.commit()

    def forbid_new_session():
        raise AssertionError("Correction event handler must reuse caller db session")

    monkeypatch.setitem(egl_events._state, "session_factory", forbid_new_session)

    correction = annotation_service.create_correction(
        db,
        AnnotationCorrectionCreate(
            project_id=project.id,
            document_id=doc.id,
            original_annotation_id=ann.id,
            correction_source="human",
            error_type="false_positive",
        ),
        created_by_user_id=None,
    )
    assert correction.id is not None
    patterns = db.query(ErrorPattern).filter_by(project_id=project.id).all()
    assert len(patterns) == 1
    assert patterns[0].error_type == "false_positive"

    # Now verify savepoint isolation when pattern upsert raises
    def fail_upsert(*_args, **_kwargs):
        raise RuntimeError("simulated pattern upsert failure")

    monkeypatch.setattr(egl_events, "upsert_pattern_from_correction", fail_upsert)
    correction2 = annotation_service.create_correction(
        db,
        AnnotationCorrectionCreate(
            project_id=project.id,
            document_id=doc.id,
            original_annotation_id=ann.id,
            correction_source="human",
            error_type="boundary_error",
        ),
        created_by_user_id=None,
    )
    assert db.get(AnnotationCorrection, correction2.id) is not None
    # Session remains clean and usable after savepoint rollback
    assert db.query(ErrorPattern).filter_by(project_id=project.id).count() == 1
