"""Phase 4 regression tests for EGL error_schema diffing/capping and DocumentSummaryRead."""

from __future__ import annotations

import json

from test_api_authorization import _headers_for, _make_user
from test_egl_acquisition_and_bandit import _manual_feedback_set

from al_medlit.co_learning.error_guideline_learning.error_schema import (
    diff_prediction_and_decision,
)
from al_medlit.co_learning.error_guideline_learning.models import ErrorPattern
from al_medlit.corpus import service as corpus_service
from al_medlit.corpus.schemas import DocumentCreate, DocumentRead, DocumentSummaryRead
from tests.test_workflow_ingestion_selection import _create_dataset, _create_project


def test_diff_default_single_span_extraction_shapes():
    # Default UI / HuggingFaceSpanTrainer single-span object shape: {start, end, label?}
    boundary_diffs = diff_prediction_and_decision(
        "span_extraction",
        {"start": 0, "end": 7, "label": "Drug"},
        {"start": 2, "end": 7, "label": "Drug"},
    )
    assert [(d["error_type"], d["label_type"]) for d in boundary_diffs] == [
        ("boundary_error", "Drug")
    ]

    label_diffs = diff_prediction_and_decision(
        "span_extraction",
        {"start": 0, "end": 7, "label": "Drug"},
        {"start": 0, "end": 7, "label": "Disease"},
    )
    assert [(d["error_type"], d["label_type"]) for d in label_diffs] == [
        ("label_confusion", "Disease")
    ]

    disjoint_diffs = diff_prediction_and_decision(
        "span_extraction",
        {"start": 0, "end": 5, "label": "Drug"},
        {"start": 10, "end": 15, "label": "Drug"},
    )
    assert {d["error_type"] for d in disjoint_diffs} == {"missing_entity", "false_positive"}

    # start_char/end_char and start_offset/end_offset single-span objects
    char_diffs = diff_prediction_and_decision(
        "span_extraction",
        {"start_char": 0, "end_char": 7, "label": "Drug"},
        {"start_char": 0, "end_char": 10, "label": "Drug"},
    )
    assert [(d["error_type"], d["label_type"]) for d in char_diffs] == [
        ("boundary_error", "Drug")
    ]

    offset_diffs = diff_prediction_and_decision(
        "span_extraction",
        {"start_offset": 0, "end_offset": 7},
        {"start_offset": 2, "end_offset": 7},
    )
    assert [(d["error_type"], d["label_type"]) for d in offset_diffs] == [
        ("boundary_error", "span")
    ]

    # span_labeling alias with wrapped spans vs bare list
    alias_diffs = diff_prediction_and_decision(
        "span_labeling",
        {"spans": [{"start_offset": 0, "end_offset": 5, "label": "Drug"}]},
        [{"start_offset": 0, "end_offset": 8, "label": "Drug"}],
    )
    assert [(d["error_type"], d["label_type"]) for d in alias_diffs] == [
        ("boundary_error", "Drug")
    ]

    # Identical single-span objects produce no diffs
    assert (
        diff_prediction_and_decision(
            "span_extraction",
            {"start": 0, "end": 7, "label": "Drug"},
            {"start": 0, "end": 7, "label": "Drug"},
        )
        == []
    )


def test_diff_default_token_labeling_and_classification_shapes():
    # Default UI / HuggingFaceTokenTrainer shape: bare list of tag strings
    bio_boundary = diff_prediction_and_decision(
        "token_labeling",
        ["O", "B-Drug", "I-Drug", "O"],
        ["O", "B-Drug", "O", "O"],
    )
    assert [(d["error_type"], d["label_type"]) for d in bio_boundary] == [
        ("boundary_error", "Drug")
    ]

    bio_confusion = diff_prediction_and_decision(
        "token_labeling",
        ["O", "B-Drug", "O"],
        ["O", "B-Disease", "O"],
    )
    assert [(d["error_type"], d["label_type"]) for d in bio_confusion] == [
        ("label_confusion", "Disease")
    ]

    bio_missing = diff_prediction_and_decision(
        "token_labeling",
        ["O", "O", "O"],
        ["O", "B-Drug", "I-Drug"],
    )
    assert [(d["error_type"], d["label_type"], d["is_omission"]) for d in bio_missing] == [
        ("missing_entity", "Drug", True)
    ]

    bio_fp = diff_prediction_and_decision(
        "token_labeling",
        ["O", "B-Gene", "O"],
        ["O", "O", "O"],
    )
    assert [(d["error_type"], d["label_type"]) for d in bio_fp] == [
        ("false_positive", "Gene")
    ]

    plain_tags = diff_prediction_and_decision(
        "token_labeling",
        ["NOUN", "VERB", "NOUN"],
        ["NOUN", "NOUN", "NOUN"],
    )
    assert [(d["error_type"], d["label_type"]) for d in plain_tags] == [
        ("label_confusion", "NOUN")
    ]

    # Parallel arrays object: {"tokens": [...], "labels"/"tags": [...]}
    parallel_labels = diff_prediction_and_decision(
        "token_labeling",
        {"tokens": ["Aspirin", "treats", "pain"], "labels": ["B-Drug", "O", "O"]},
        {"tokens": ["Aspirin", "treats", "pain"], "labels": ["B-Drug", "O", "B-Disease"]},
    )
    assert [(d["error_type"], d["label_type"], d["is_omission"]) for d in parallel_labels] == [
        ("missing_entity", "Disease", True)
    ]

    parallel_tags = diff_prediction_and_decision(
        "token_classification",
        {"tokens": ["Aspirin", "mg"], "tags": ["B-Drug", "I-Drug"]},
        {"tokens": ["Aspirin", "mg"], "tags": ["B-Drug", "O"]},
    )
    assert [(d["error_type"], d["label_type"]) for d in parallel_tags] == [
        ("boundary_error", "Drug")
    ]

    # List of token objects: [{"token": ..., "label"/"tag": ...}] and {"tokens": [{...}]}
    token_obj_list = diff_prediction_and_decision(
        "token_labeling",
        [{"token": "Aspirin", "label": "B-Drug"}, {"token": "pain", "label": "O"}],
        [{"token": "Aspirin", "label": "O"}, {"token": "pain", "label": "O"}],
    )
    assert [(d["error_type"], d["label_type"]) for d in token_obj_list] == [
        ("false_positive", "Drug")
    ]

    wrapped_token_objs = diff_prediction_and_decision(
        "token_classification",
        {"tokens": [{"token": "Aspirin", "tag": "B-Drug"}]},
        {"tokens": [{"token": "Aspirin", "tag": "B-Gene"}]},
    )
    assert [(d["error_type"], d["label_type"]) for d in wrapped_token_objs] == [
        ("label_confusion", "Gene")
    ]

    # BIO prefix-only repair (orphan I- -> B-) still produces an attribution
    prefix_fix = diff_prediction_and_decision(
        "token_labeling",
        ["O", "I-Drug"],
        ["O", "B-Drug"],
    )
    assert [(d["error_type"], d["label_type"]) for d in prefix_fix] == [
        ("boundary_error", "Drug")
    ]

    # Identical tag sequences produce no diffs
    assert (
        diff_prediction_and_decision(
            "token_labeling",
            ["O", "B-Drug", "I-Drug"],
            ["O", "B-Drug", "I-Drug"],
        )
        == []
    )


def test_round_decision_records_egl_patterns_for_default_span_and_token_tasks(client, db):
    from al_medlit.workspace import service as ws

    project = _create_project(client, "phase4-default-span-token-egl")
    pid = project["id"]
    ws_id = project["workspace_id"]
    annotator = _make_user(db, "phase4-span-tok-ann")
    manager = _make_user(db, "phase4-span-tok-mgr")
    ws.add_member(db, ws_id, annotator.id, role="annotator")
    ws.add_member(db, ws_id, manager.id, role="manager")
    db.commit()
    ann_headers, mgr_headers = _headers_for(annotator), _headers_for(manager)

    # 1. Default UI span_extraction task version
    span_td = client.post(
        "/api/tasks",
        json={"project_id": pid, "key": "span-default", "name": "Default Span"},
        headers=mgr_headers,
    ).json()
    span_tv = client.post(
        "/api/tasks/versions",
        json={
            "project_id": pid,
            "task_definition_id": span_td["id"],
            "task_kind": "span_extraction",
            "input_schema": {
                "type": "object",
                "required": ["text"],
                "properties": {"text": {"type": "string"}},
            },
            "output_schema": {
                "type": "object",
                "required": ["start", "end"],
                "properties": {
                    "start": {"type": "integer", "minimum": 0},
                    "end": {"type": "integer", "minimum": 1},
                    "label": {"type": "string"},
                },
            },
        },
        headers=mgr_headers,
    ).json()
    span_ds = _create_dataset(client, pid, "SpanDS", "upload")
    span_dv = client.post(
        "/api/datasets/versions",
        json={
            "project_id": pid,
            "dataset_id": span_ds["id"],
            "source_revision": "v1",
            "source_format": "jsonl",
            "items": [{"stable_key": "s1", "payload": {"text": "Aspirin 81mg daily"}}],
        },
        headers=mgr_headers,
    ).json()
    span_item = client.get(
        "/api/datasets/items",
        params={"project_id": pid, "dataset_version_id": span_dv["id"]},
        headers=mgr_headers,
    ).json()[0]
    span_fb = _manual_feedback_set(
        client,
        project_id=pid,
        dataset_version_id=span_dv["id"],
        task_version_id=span_tv["id"],
        candidates=[
            {
                "dataset_item_id": span_item["id"],
                "output": {"start": 0, "end": 7, "label": "Drug"},
                "score": 0.6,
            }
        ],
    )
    span_round = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "SpanRound",
            "reannotation_mode": "full_dataset",
            "dataset_version_id": span_dv["id"],
            "task_version_id": span_tv["id"],
            "feedback_set_version_id": span_fb["id"],
            "assistance_policy": "immediate_suggestions",
            "annotator_user_ids": [annotator.id],
        },
        headers=mgr_headers,
    ).json()
    assert (
        client.post(
            f"/api/rounds/{span_round['id']}/transition",
            params={"project_id": pid},
            json={"status": "open"},
            headers=mgr_headers,
        ).status_code
        == 200
    )
    span_ri = client.get(
        f"/api/rounds/{span_round['id']}/items",
        params={"project_id": pid},
        headers=mgr_headers,
    ).json()[0]
    span_dec = client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": span_ri["id"],
            "output": {"start": 0, "end": 12, "label": "Drug"},
            "decision_kind": "correction",
        },
        headers=ann_headers,
    )
    assert span_dec.status_code == 201, span_dec.text

    span_patterns = (
        db.query(ErrorPattern)
        .filter(ErrorPattern.project_id == pid, ErrorPattern.task_type == "span_extraction")
        .all()
    )
    assert [(p.error_type, p.label_type) for p in span_patterns] == [("boundary_error", "Drug")]

    # 2. Default UI token_labeling task version
    tok_td = client.post(
        "/api/tasks",
        json={"project_id": pid, "key": "tok-default", "name": "Default Token"},
        headers=mgr_headers,
    ).json()
    tok_tv = client.post(
        "/api/tasks/versions",
        json={
            "project_id": pid,
            "task_definition_id": tok_td["id"],
            "task_kind": "token_labeling",
            "input_schema": {
                "type": "object",
                "required": ["tokens"],
                "properties": {"tokens": {"type": "array", "items": {"type": "string"}}},
            },
            "output_schema": {"type": "array", "items": {"type": "string"}},
        },
        headers=mgr_headers,
    ).json()
    tok_ds = _create_dataset(client, pid, "TokDS", "upload")
    tok_dv = client.post(
        "/api/datasets/versions",
        json={
            "project_id": pid,
            "dataset_id": tok_ds["id"],
            "source_revision": "v1",
            "source_format": "jsonl",
            "items": [{"stable_key": "t1", "payload": {"tokens": ["Take", "aspirin", "81mg"]}}],
        },
        headers=mgr_headers,
    ).json()
    tok_item = client.get(
        "/api/datasets/items",
        params={"project_id": pid, "dataset_version_id": tok_dv["id"]},
        headers=mgr_headers,
    ).json()[0]
    tok_fb = _manual_feedback_set(
        client,
        project_id=pid,
        dataset_version_id=tok_dv["id"],
        task_version_id=tok_tv["id"],
        candidates=[
            {
                "dataset_item_id": tok_item["id"],
                "output": ["O", "B-Drug", "O"],
                "score": 0.6,
            }
        ],
    )
    tok_round = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "TokRound",
            "reannotation_mode": "full_dataset",
            "dataset_version_id": tok_dv["id"],
            "task_version_id": tok_tv["id"],
            "feedback_set_version_id": tok_fb["id"],
            "assistance_policy": "immediate_suggestions",
            "annotator_user_ids": [annotator.id],
        },
        headers=mgr_headers,
    ).json()
    assert (
        client.post(
            f"/api/rounds/{tok_round['id']}/transition",
            params={"project_id": pid},
            json={"status": "open"},
            headers=mgr_headers,
        ).status_code
        == 200
    )
    tok_ri = client.get(
        f"/api/rounds/{tok_round['id']}/items",
        params={"project_id": pid},
        headers=mgr_headers,
    ).json()[0]
    tok_dec = client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": tok_ri["id"],
            "output": ["O", "B-Drug", "I-Drug"],
            "decision_kind": "correction",
        },
        headers=ann_headers,
    )
    assert tok_dec.status_code == 201, tok_dec.text

    tok_patterns = (
        db.query(ErrorPattern)
        .filter(ErrorPattern.project_id == pid, ErrorPattern.task_type == "token_labeling")
        .all()
    )
    assert [(p.error_type, p.label_type) for p in tok_patterns] == [("boundary_error", "Drug")]


def test_label_type_capped_at_120_chars_across_diff_and_generation_decision(client, db):
    from al_medlit.workspace import service as ws

    long_text = (
        "In this randomized trial, aspirin reduced cardiovascular events by 12 percent "
        "compared with placebo, with no significant increase in major bleeding at 24 months."
    )
    assert len(long_text) > 120
    long_label = "L" * 160

    # Unit checks across task kinds
    for diffs in (
        diff_prediction_and_decision("generation", "Model summary.", long_text),
        diff_prediction_and_decision("classification", {"label": "a"}, {"label": long_label}),
        diff_prediction_and_decision(
            "span_extraction",
            {"start": 0, "end": 5, "label": "short"},
            {"start": 0, "end": 5, "label": long_label},
        ),
        diff_prediction_and_decision(
            "token_labeling",
            ["O", f"B-{long_label}"],
            ["O", "O"],
        ),
        diff_prediction_and_decision("multilabel_classification", [], [long_label]),
        diff_prediction_and_decision(
            "concept_linking",
            {"concept_ids": ["MESH:1"]},
            {"concept_ids": [long_label]},
        ),
        diff_prediction_and_decision(
            "structured_record",
            [{long_label: "1"}],
            [{long_label: "2"}],
        ),
    ):
        assert diffs
        for entry in diffs:
            if isinstance(entry["label_type"], str):
                assert len(entry["label_type"]) <= 120

    # End-to-end generation decision check (matches test_r6_egl.py)
    project = _create_project(client, "phase4-gen-label-cap")
    pid = project["id"]
    ws_id = project["workspace_id"]
    annotator = _make_user(db, "phase4-gen-ann")
    manager = _make_user(db, "phase4-gen-mgr")
    ws.add_member(db, ws_id, annotator.id, role="annotator")
    ws.add_member(db, ws_id, manager.id, role="manager")
    db.commit()
    ann_headers, mgr_headers = _headers_for(annotator), _headers_for(manager)

    td = client.post(
        "/api/tasks",
        json={"project_id": pid, "key": "summ-cap", "name": "Summary"},
        headers=mgr_headers,
    ).json()
    tv = client.post(
        "/api/tasks/versions",
        json={
            "project_id": pid,
            "task_definition_id": td["id"],
            "task_kind": "generation",
            "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}},
            "output_schema": {"type": "string"},
        },
        headers=mgr_headers,
    ).json()
    ds = _create_dataset(client, pid, "GenDS", "upload")
    dv = client.post(
        "/api/datasets/versions",
        json={
            "project_id": pid,
            "dataset_id": ds["id"],
            "source_revision": "v1",
            "source_format": "jsonl",
            "items": [{"stable_key": "g1", "payload": {"text": "Aspirin trial"}}],
        },
        headers=mgr_headers,
    ).json()
    item = client.get(
        "/api/datasets/items",
        params={"project_id": pid, "dataset_version_id": dv["id"]},
        headers=mgr_headers,
    ).json()[0]
    fb = _manual_feedback_set(
        client,
        project_id=pid,
        dataset_version_id=dv["id"],
        task_version_id=tv["id"],
        candidates=[{"dataset_item_id": item["id"], "output": "Model summary.", "score": 0.5}],
    )
    rd = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "GenRound",
            "reannotation_mode": "full_dataset",
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "feedback_set_version_id": fb["id"],
            "assistance_policy": "immediate_suggestions",
            "annotator_user_ids": [annotator.id],
        },
        headers=mgr_headers,
    ).json()
    assert (
        client.post(
            f"/api/rounds/{rd['id']}/transition",
            params={"project_id": pid},
            json={"status": "open"},
            headers=mgr_headers,
        ).status_code
        == 200
    )
    ri = client.get(
        f"/api/rounds/{rd['id']}/items",
        params={"project_id": pid},
        headers=mgr_headers,
    ).json()[0]
    resp = client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": ri["id"],
            "output": long_text,
            "decision_kind": "correction",
        },
        headers=ann_headers,
    )
    assert resp.status_code == 201, resp.text

    patterns = (
        db.query(ErrorPattern)
        .filter(ErrorPattern.project_id == pid, ErrorPattern.task_type == "generation")
        .all()
    )
    assert len(patterns) == 1
    assert patterns[0].label_type == long_text[:120]
    assert len(patterns[0].label_type) == 120


def test_document_summary_strips_structure_source_without_mutating_orm(client, db):
    project = _create_project(client, "phase4-doc-summary-strip")
    pid = project["id"]

    paragraphs = [
        f"Sentence {i} describes trial outcome alpha and beta." for i in range(80)
    ]
    text = "\n\n".join(paragraphs)
    structure_source = {
        "kind": "jats",
        "sections": [
            {
                "ordinal": 0,
                "title": "Results",
                "path": ["Results"],
                "kind": "jats",
                "paragraphs": [
                    {"text": p, "locator": {"paragraph_index": idx}}
                    for idx, p in enumerate(paragraphs)
                ],
            }
        ],
    }
    raw_structure_bytes = len(json.dumps(structure_source).encode("utf-8"))
    assert raw_structure_bytes > 5_000

    doc = corpus_service.create_document(
        db,
        DocumentCreate(
            project_id=pid,
            external_id="PMC-SUMMARY-1",
            title="Large structured article",
            text=text,
            source="pmc",
            metadata_={"has_full_text": True, "pmid": "998877"},
        ),
        structure_source_metadata=structure_source,
    )

    # Direct schema validation strips structure_source without mutating doc.metadata_
    summary_model = DocumentSummaryRead.model_validate(doc)
    assert "structure_source" not in summary_model.metadata_
    assert summary_model.metadata_ == {"has_full_text": True, "pmid": "998877"}
    assert "structure_source" in doc.metadata_
    assert corpus_service._structure_source_metadata(doc) == structure_source
    full_model = DocumentRead.model_validate(doc)
    assert full_model.metadata_["structure_source"] == structure_source

    # GET /api/documents?summary=true omits structure_source and stays compact
    summary_resp = client.get(
        "/api/documents",
        params={"project_id": pid, "summary": True, "limit": 50},
    )
    assert summary_resp.status_code == 200, summary_resp.text
    summary_items = summary_resp.json()
    assert len(summary_items) == 1
    assert "structure_source" not in summary_items[0]["metadata_"]
    assert summary_items[0]["metadata_"] == {"has_full_text": True, "pmid": "998877"}
    assert len(summary_resp.content) < raw_structure_bytes

    # GET /api/documents/{id} still retains structure_source and rebuild still works
    detail_resp = client.get(f"/api/documents/{doc.id}")
    assert detail_resp.status_code == 200, detail_resp.text
    assert detail_resp.json()["metadata_"]["structure_source"] == structure_source

    rebuilt = corpus_service.rebuild_document_structure(db, doc.id)
    assert rebuilt.status == "ready"
