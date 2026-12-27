"""TDD coverage for generic structured_record & concept_linking tasks and table corpus sections."""

from __future__ import annotations

import pytest
from pydantic import ValidationError as PydanticValidationError

from al_medlit.core.exceptions import ValidationError
from al_medlit.corpus import service as corpus_service
from al_medlit.corpus.schemas import DocumentCreate
from al_medlit.workflow import models, schemas
from al_medlit.workflow.services.common import _task_output_hash, _validate_task_output


def _make_task_version(
    task_kind: str,
    *,
    output_schema: dict | None = None,
) -> models.TaskVersion:
    return models.TaskVersion(
        id=1,
        project_id=1,
        task_definition_id=1,
        version_number=1,
        task_kind=task_kind,
        input_schema={"type": "object"},
        output_schema=output_schema if output_schema is not None else {},
        label_rules={},
        annotation_ui={},
        metrics=[],
        trainer_compatibility=[],
        content_hash="0" * 64,
    )


def _create_project(client, name: str) -> dict:
    response = client.post("/api/projects", json={"name": name})
    assert response.status_code == 200, response.text
    project = response.json()
    capabilities = client.patch(
        f"/api/workspaces/{project['workspace_id']}/capability",
        json={"preset": "full", "overrides": []},
    )
    assert capabilities.status_code == 200, capabilities.text
    return project


def test_task_version_schema_accepts_structured_record_and_concept_linking():
    structured = schemas.TaskVersionCreate(
        project_id=1,
        task_definition_id=1,
        task_kind="structured_record",
    )
    concept = schemas.TaskVersionCreate(
        project_id=1,
        task_definition_id=1,
        task_kind="concept_linking",
    )
    assert structured.task_kind == "structured_record"
    assert concept.task_kind == "concept_linking"

    with pytest.raises(PydanticValidationError):
        schemas.TaskVersionCreate(
            project_id=1,
            task_definition_id=1,
            task_kind="unsupported_custom_task",
        )


def test_structured_record_validation_supports_single_multi_fields_roles_and_anchors():
    schema_with_field_list = {
        "fields": [
            {"name": "compound_id", "role": "identifier", "required": True},
            {"name": "ic50_nm", "role": "value", "required": True},
            {"name": "ph", "role": "condition", "required": False},
        ]
    }
    task = _make_task_version("structured_record", output_schema=schema_with_field_list)

    # Single record with {"fields": {...}} envelope and anchors
    _validate_task_output(
        task,
        {
            "fields": {"compound_id": "CMPD-7", "ic50_nm": 14.2, "ph": 7.4},
            "anchors": [
                {
                    "kind": "table_cell",
                    "locator": {"table_id": "tbl-1", "row_index": 1, "col_index": 2},
                }
            ],
        },
        label="Single structured record",
    )

    # Single direct field dict without optional condition field
    _validate_task_output(
        task,
        {"compound_id": "CMPD-7", "ic50_nm": 14.2},
        label="Direct structured record",
    )

    # Multi-record {"records": [dict, ...]} envelope
    _validate_task_output(
        task,
        {
            "records": [
                {"compound_id": "CMPD-7", "ic50_nm": 14.2},
                {"fields": {"compound_id": "CMPD-8", "ic50_nm": 89.0}},
            ]
        },
        label="Multi-record envelope",
    )

    # Array output_schema accepts list[dict] and rejects non-list
    array_task = _make_task_version(
        "structured_record",
        output_schema={
            "type": "array",
            "fields": {
                "analyte": {"role": "identifier", "required": True},
                "measurement": {"role": "value", "required": True},
            },
        },
    )
    _validate_task_output(
        array_task,
        [{"analyte": "ATP", "measurement": "5.1 uM"}],
        label="Array structured records",
    )

    # JSON Schema top-level `required` works for direct dict and fields/records envelopes
    json_req_task = _make_task_version(
        "structured_record",
        output_schema={
            "type": "object",
            "required": ["entity_id", "reading"],
            "properties": {
                "entity_id": {"type": "string"},
                "reading": {"type": "number"},
            },
        },
    )
    _validate_task_output(
        json_req_task,
        {"entity_id": "E1", "reading": 3.5},
        label="JSON schema direct record",
    )
    _validate_task_output(
        json_req_task,
        {"fields": {"entity_id": "E1", "reading": 3.5}},
        label="JSON schema fields envelope",
    )
    _validate_task_output(
        json_req_task,
        {"records": [{"entity_id": "E1", "reading": 3.5}]},
        label="JSON schema records envelope",
    )


@pytest.mark.parametrize(
    "bad_output,schema",
    [
        ("not-a-dict", {}),
        (42, {}),
        (["not-a-dict"], {"type": "array"}),
        ({"records": "not-a-list"}, {}),
        ({"records": ["not-a-dict"]}, {}),
        ({"fields": "not-a-dict"}, {}),
        # Missing required field from `fields` spec
        (
            {"compound_id": "CMPD-7"},
            {
                "fields": [
                    {"name": "compound_id", "role": "identifier", "required": True},
                    {"name": "ic50_nm", "role": "value", "required": True},
                ]
            },
        ),
        # Null for non-nullable required field in `fields` spec
        (
            {"compound_id": "CMPD-7", "ic50_nm": None},
            {
                "fields": {
                    "compound_id": {"role": "identifier", "required": True},
                    "ic50_nm": {"role": "value", "required": True},
                }
            },
        ),
        # Invalid field role in `fields` spec
        (
            {"compound_id": "CMPD-7"},
            {"fields": [{"name": "compound_id", "role": "unknown_role", "required": True}]},
        ),
        # Invalid anchors shapes
        ({"a": 1, "anchors": "not-a-list"}, {}),
        ({"a": 1, "anchors": ["not-a-dict"]}, {}),
        ({"a": 1, "anchors": [{"kind": "", "locator": {}}]}, {}),
        ({"a": 1, "anchors": [{"kind": "table_cell", "locator": "not-a-dict"}]}, {}),
        ({"a": 1, "anchors": [{"kind": "table_cell"}]}, {}),
    ],
)
def test_structured_record_validation_rejects_malformed_records_fields_and_anchors(
    bad_output,
    schema,
):
    task = _make_task_version("structured_record", output_schema=schema)
    with pytest.raises(ValidationError):
        _validate_task_output(task, bad_output, label="Malformed structured record")


def test_concept_linking_validation_enforces_relations_and_concept_id_invariants():
    task = _make_task_version("concept_linking", output_schema={})

    # Defaults mapping_relation to "exact" when omitted
    _validate_task_output(
        task,
        {
            "concept_ids": ["MESH:D001241"],
            "selected_candidates": [{"concept_id": "MESH:D001241", "score": 0.94}],
            "rationale": "Exact lexical and semantic match to aspirin.",
        },
        label="Default exact concept link",
    )

    for rel in ("exact", "broader", "narrower"):
        _validate_task_output(
            task,
            {"concept_ids": ["CHEBI:15365"], "mapping_relation": rel},
            label=f"Valid {rel} link",
        )

    # unmapped_new_concept allows (and requires) empty concept_ids
    _validate_task_output(
        task,
        {"concept_ids": [], "mapping_relation": "unmapped_new_concept"},
        label="Valid unmapped concept",
    )

    # ambiguous allows both empty and multi-candidate concept_ids
    _validate_task_output(
        task,
        {"concept_ids": [], "mapping_relation": "ambiguous"},
        label="Valid empty ambiguous concept",
    )
    _validate_task_output(
        task,
        {"concept_ids": ["C0001", "C0002"], "mapping_relation": "ambiguous"},
        label="Valid multi-ID ambiguous concept",
    )

    # _task_output_hash treats default mapping_relation=="exact" and reordered concept_ids equally
    h1 = _task_output_hash(task, {"concept_ids": ["C2", "C1"]})
    h2 = _task_output_hash(task, {"concept_ids": ["C1", "C2"], "mapping_relation": "exact"})
    assert h1 == h2


@pytest.mark.parametrize(
    "bad_output,schema",
    [
        ("MESH:D001241", {}),
        ({}, {}),
        ({"concept_ids": "MESH:D001241"}, {}),
        ({"concept_ids": [""]}, {}),
        ({"concept_ids": ["   "]}, {}),
        ({"concept_ids": [123]}, {}),
        # Empty concept_ids when mapping_relation is omitted ("exact") or exact/broader/narrower
        ({"concept_ids": []}, {}),
        ({"concept_ids": [], "mapping_relation": "exact"}, {}),
        ({"concept_ids": [], "mapping_relation": "broader"}, {}),
        ({"concept_ids": [], "mapping_relation": "narrower"}, {}),
        # Non-empty concept_ids when mapping_relation == "unmapped_new_concept"
        ({"concept_ids": ["MESH:D001241"], "mapping_relation": "unmapped_new_concept"}, {}),
        # Unknown mapping_relation
        ({"concept_ids": ["MESH:D001241"], "mapping_relation": "related_to"}, {}),
        # Omitted mapping_relation when explicitly required by output_schema
        (
            {"concept_ids": ["MESH:D001241"]},
            {"type": "object", "required": ["concept_ids", "mapping_relation"]},
        ),
        # Invalid optional fields
        ({"concept_ids": ["MESH:D001241"], "selected_candidates": "not-a-list"}, {}),
        ({"concept_ids": ["MESH:D001241"], "selected_candidates": ["not-a-dict"]}, {}),
        ({"concept_ids": ["MESH:D001241"], "rationale": 999}, {}),
    ],
)
def test_concept_linking_validation_rejects_invalid_payloads(bad_output, schema):
    task = _make_task_version("concept_linking", output_schema=schema)
    with pytest.raises(ValidationError):
        _validate_task_output(task, bad_output, label="Malformed concept link")


def test_workflow_api_round_trip_for_structured_record_and_concept_linking(client):
    project = _create_project(client, "generic-tasks-e2e")
    pid = project["id"]

    # Create structured_record and concept_linking task versions via REST
    sr_def = client.post(
        "/api/tasks",
        json={"project_id": pid, "key": "assay-table-extraction", "name": "Assay extraction"},
    )
    assert sr_def.status_code == 201, sr_def.text
    sr_tv = client.post(
        "/api/tasks/versions",
        json={
            "project_id": pid,
            "task_definition_id": sr_def.json()["id"],
            "task_kind": "structured_record",
            "output_schema": {
                "fields": [
                    {"name": "analyte", "role": "identifier", "required": True},
                    {"name": "value", "role": "value", "required": True},
                    {"name": "buffer_ph", "role": "condition", "required": False},
                ]
            },
        },
    )
    assert sr_tv.status_code == 201, sr_tv.text

    cl_def = client.post(
        "/api/tasks",
        json={"project_id": pid, "key": "ontology-linking", "name": "Ontology concept linking"},
    )
    assert cl_def.status_code == 201, cl_def.text
    cl_tv = client.post(
        "/api/tasks/versions",
        json={
            "project_id": pid,
            "task_definition_id": cl_def.json()["id"],
            "task_kind": "concept_linking",
            "output_schema": {},
        },
    )
    assert cl_tv.status_code == 201, cl_tv.text

    # Upload dataset
    ds = client.post(
        "/api/datasets",
        json={"project_id": pid, "name": "Mentions", "source_type": "upload"},
    )
    assert ds.status_code == 201
    dv = client.post(
        f"/api/projects/{pid}/datasets/{ds.json()['id']}/versions/upload",
        data={"source_format": "csv", "stable_key_field": "id"},
        files={"file": ("items.csv", b"id,text\nm1,acetylsalicylic acid 10 nM\n", "text/csv")},
    )
    assert dv.status_code == 201
    items = client.get(
        "/api/datasets/items",
        params={"project_id": pid, "dataset_version_id": dv.json()["id"]},
    ).json()
    item_id = items[0]["id"]

    # FeedbackSet rejects invalid concept_linking output and accepts valid output
    fb_run = client.post(
        "/api/feedback-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv.json()["id"],
            "task_version_id": cl_tv.json()["id"],
            "producer_type": "dictionary",
        },
    )
    assert fb_run.status_code == 201
    bad_fb_set = client.post(
        "/api/feedback-runs/sets",
        json={
            "project_id": pid,
            "feedback_run_id": fb_run.json()["id"],
            "candidates": [
                {
                    "dataset_item_id": item_id,
                    "output": {"concept_ids": [], "mapping_relation": "exact"},
                }
            ],
        },
    )
    assert bad_fb_set.status_code == 422

    good_fb_set = client.post(
        "/api/feedback-runs/sets",
        json={
            "project_id": pid,
            "feedback_run_id": fb_run.json()["id"],
            "candidates": [
                {
                    "dataset_item_id": item_id,
                    "output": {
                        "concept_ids": ["CHEBI:15365"],
                        "mapping_relation": "exact",
                    },
                }
            ],
        },
    )
    assert good_fb_set.status_code == 201, good_fb_set.text

    # AnnotationRound + AnnotationDecision validates structured_record outputs end-to-end
    sr_round = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "structured-round",
            "dataset_version_id": dv.json()["id"],
            "task_version_id": sr_tv.json()["id"],
            "assistance_policy": "blind",
            "reannotation_mode": "full_dataset",
            "open_to_all_annotators": True,
        },
    )
    assert sr_round.status_code == 201, sr_round.text
    round_id = sr_round.json()["id"]
    opened = client.post(
        f"/api/rounds/{round_id}/transition",
        params={"project_id": pid},
        json={"status": "open"},
    )
    assert opened.status_code == 200, opened.text
    round_items = client.get(
        f"/api/rounds/{round_id}/items",
        params={"project_id": pid},
    )
    assert round_items.status_code == 200, round_items.text
    round_item_id = round_items.json()[0]["id"]

    bad_dec = client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": round_item_id,
            "output": {"analyte": "aspirin"},  # missing required `value`
        },
    )
    assert bad_dec.status_code == 422

    good_dec = client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": round_item_id,
            "output": {
                "fields": {"analyte": "aspirin", "value": "10 nM", "buffer_ph": "7.4"},
                "anchors": [
                    {
                        "kind": "table_cell",
                        "locator": {"table_id": "t1", "row_index": 0, "col_index": 1},
                    }
                ],
            },
        },
    )
    assert good_dec.status_code == 201, good_dec.text


def test_document_section_supports_table_kind_and_structured_grid_locator(client, db):
    project = _create_project(client, "corpus-table-sections")
    table_meta = {
        "tables": [
            {
                "table_id": "table_1",
                "title": "Table 1. Binding affinities",
                "headers": ["Compound", "Ki (nM)", "Condition"],
                "rows": [
                    ["Ligand-A", "4.2", "pH 7.4"],
                    ["Ligand-B", "31.0", "pH 6.8"],
                ],
            }
        ]
    }
    doc = corpus_service.create_document(
        db,
        DocumentCreate(
            project_id=project["id"],
            title="Structured table paper",
            text="Binding affinities were measured across two ligands.",
            source="manual",
            metadata_={"structure_source": table_meta},
        ),
    )

    structure = corpus_service.get_document_structure(db, doc.id)
    table_sections = [sec for sec in structure.sections if sec.kind == "table"]
    assert len(table_sections) == 1
    tsec = table_sections[0]
    assert tsec.title == "Table 1. Binding affinities"
    assert tsec.locator["table_id"] == "table_1"
    assert tsec.locator["headers"] == ["Compound", "Ki (nM)", "Condition"]
    assert tsec.locator["rows"] == [
        ["Ligand-A", "4.2", "pH 7.4"],
        ["Ligand-B", "31.0", "pH 6.8"],
    ]

    api_resp = client.get(f"/api/documents/{doc.id}/structure")
    assert api_resp.status_code == 200, api_resp.text
    api_tables = [sec for sec in api_resp.json()["sections"] if sec["kind"] == "table"]
    assert len(api_tables) == 1
    assert api_tables[0]["locator"]["table_id"] == "table_1"


def test_jats_block_with_incomplete_table_kind_falls_back_cleanly_on_get_structure(client, db):
    project = _create_project(client, "jats-incomplete-table-fallback")
    text = "Table caption without structured grid."
    jats_meta = {
        "format": "jats-v1",
        "blocks": [
            {
                "start_offset": 0,
                "end_offset": len(text),
                "section_path": ["Results"],
                "section_title": "Results",
                "section_kind": "table",
                "locator": {"jats_path": "/body/sec[1]/table-wrap[1]/caption[1]/p[1]"},
            }
        ],
    }
    doc = corpus_service.create_document(
        db,
        DocumentCreate(
            project_id=project["id"],
            title="JATS incomplete table section",
            text=text,
            source="pmc",
            metadata_={"structure_source": jats_meta},
        ),
    )

    structure = corpus_service.get_document_structure(db, doc.id)
    assert len(structure.sections) == 1
    assert structure.sections[0].kind == "jats"

    api_resp = client.get(f"/api/documents/{doc.id}/structure")
    assert api_resp.status_code == 200, api_resp.text
    assert api_resp.json()["sections"][0]["kind"] == "jats"


def test_structured_record_direct_fields_with_anchors_pass_strict_additional_properties_false():
    strict_object_task = _make_task_version(
        "structured_record",
        output_schema={
            "type": "object",
            "required": ["compound_id", "ic50_nm"],
            "properties": {
                "compound_id": {"type": "string"},
                "ic50_nm": {"type": "number"},
            },
            "additionalProperties": False,
        },
    )
    anchor_list = [
        {
            "kind": "table_cell",
            "locator": {"table_id": "tbl_1", "row_index": 1, "col_index": 2},
        }
    ]

    # Direct-field record with optional `anchors` passes strict additionalProperties: false
    _validate_task_output(
        strict_object_task,
        {"compound_id": "C1", "ic50_nm": 14.2, "anchors": anchor_list},
        label="Direct strict structured record with anchors",
    )

    # Multi-record envelope with direct-field record + anchors also passes
    _validate_task_output(
        strict_object_task,
        {"records": [{"compound_id": "C1", "ic50_nm": 14.2, "anchors": anchor_list}]},
        label="Multi-record strict structured record with anchors",
    )

    # Array schema with strict item additionalProperties: false also accepts item anchors
    strict_array_task = _make_task_version(
        "structured_record",
        output_schema={
            "type": "array",
            "items": {
                "type": "object",
                "required": ["compound_id", "ic50_nm"],
                "properties": {
                    "compound_id": {"type": "string"},
                    "ic50_nm": {"type": "number"},
                },
                "additionalProperties": False,
            },
        },
    )
    _validate_task_output(
        strict_array_task,
        [{"compound_id": "C1", "ic50_nm": 14.2, "anchors": anchor_list}],
        label="Array strict structured record with anchors",
    )

    # Truly undeclared extra properties are still rejected by additionalProperties: false
    with pytest.raises(ValidationError):
        _validate_task_output(
            strict_object_task,
            {
                "compound_id": "C1",
                "ic50_nm": 14.2,
                "undeclared_extra": "nope",
                "anchors": anchor_list,
            },
            label="Strict structured record with unknown extra key",
        )
