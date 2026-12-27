"""TDD tests for Phase 4 Error-Guided Learning schema, Repair-Delta, Bandit, Timers & Blinding."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError
from test_api_authorization import _headers_for, _make_user

from al_medlit.co_learning.error_guideline_learning.error_schema import (
    diff_prediction_and_decision,
    error_taxonomy_presets,
    resolve_project_learning_schema,
)
from al_medlit.core.database import Base, register_models
from al_medlit.workflow.acquisition import (
    acquisition_utilities,
    operating_modes,
    sampling_laws,
    signal_producers,
)
from al_medlit.workflow.services.feedback_scoring import (
    execute_feedback_scoring_run,
    request_feedback_run_materialization,
)
from tests.test_workflow_ingestion_selection import (
    _create_dataset,
    _create_project,
)

PREVIOUS_REVISION = "d4e7f1a2b3c8"
CURRENT_REVISION = "e8f2a4b6c1d9"
NOW = "2026-12-27 00:00:00"


def _run_alembic(
    direction: str,
    revision: str,
    *,
    database_url: str,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["AL_MEDLIT_DATABASE_URL"] = database_url
    return subprocess.run(
        [sys.executable, "-m", "alembic", direction, revision],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _manual_feedback_set(
    client,
    *,
    project_id: int,
    dataset_version_id: int,
    task_version_id: int,
    candidates: list[dict],
    cycle_id: int | None = None,
) -> dict:
    run_resp = client.post(
        "/api/feedback-runs",
        json={
            "project_id": project_id,
            "cycle_id": cycle_id,
            "dataset_version_id": dataset_version_id,
            "task_version_id": task_version_id,
            "producer_type": "rule",
        },
    )
    assert run_resp.status_code == 201, run_resp.text
    set_resp = client.post(
        "/api/feedback-runs/sets",
        json={
            "project_id": project_id,
            "feedback_run_id": run_resp.json()["id"],
            "candidates": candidates,
        },
    )
    assert set_resp.status_code == 201, set_resp.text
    return set_resp.json()


def test_error_taxonomy_presets_and_project_learning_schema_overrides():
    assert {
        "structured_extraction_10",
        "concept_linking_ontology",
        "classic_nlp_spans",
    } <= set(error_taxonomy_presets.keys())

    se10 = error_taxonomy_presets.get("structured_extraction_10")
    omissions = {et.key for et in se10.error_types if et.is_omission}
    non_omissions = {et.key for et in se10.error_types if not et.is_omission}
    assert omissions == {
        "missing_record",
        "detached_field",
        "dropped_shared_context",
        "collapsed_record",
        "truncation",
    }
    assert non_omissions == {
        "wrong_value_or_unit",
        "wrong_entity_attachment",
        "invented_record",
        "wrong_concept",
        "concept_too_general",
    }

    cl_preset = error_taxonomy_presets.get("concept_linking_ontology")
    assert {et.key for et in cl_preset.error_types} == {
        "wrong_concept",
        "concept_too_general",
        "concept_too_narrow",
        "missing_synonym",
        "out_of_ontology_new_concept",
    }

    classic_preset = error_taxonomy_presets.get("classic_nlp_spans")
    assert {
        "boundary_error",
        "label_confusion",
        "ontology_error",
        "role_confusion",
        "evidence_error",
        "missing_entity",
        "false_positive",
        "guideline_ambiguity",
    } <= {et.key for et in classic_preset.error_types}

    # Default black-box 0-stage resolution includes built-in non-pipeline attributions
    default_schema = resolve_project_learning_schema({}, task_kind="structured_record")
    assert default_schema["preset"] == "structured_extraction_10"
    assert default_schema["stages"] == []
    non_pipeline_keys = {entry["key"] for entry in default_schema["non_pipeline_attributions"]}
    assert non_pipeline_keys == {"unclear_guideline", "unclear_source"}

    # Custom N-stage pipeline override via project.settings["learning_schema"]
    custom_settings = {
        "learning_schema": {
            "preset": "structured_extraction_10",
            "stages": [
                {"key": "table_parser", "label": "Table Parser"},
                {"key": "record_extractor", "label": "Record Extractor"},
                {"key": "unit_normalizer", "label": "Unit Normalizer"},
            ],
        }
    }
    resolved = resolve_project_learning_schema(custom_settings, task_kind="structured_record")
    assert [s["key"] for s in resolved["stages"]] == [
        "table_parser",
        "record_extractor",
        "unit_normalizer",
    ]
    assert {entry["key"] for entry in resolved["non_pipeline_attributions"]} == {
        "unclear_guideline",
        "unclear_source",
    }


def test_diff_prediction_and_decision_across_structured_concept_and_classic_tasks():
    sr_schema = {
        "fields": [
            {"name": "compound", "role": "identifier", "required": True},
            {"name": "ic50", "role": "value", "required": True},
            {"name": "ph", "role": "condition", "required": False},
            {"name": "cell_line", "role": "condition", "required": False},
        ]
    }
    predicted_sr = {
        "records": [
            {"compound": "CMPD-1", "ic50": "10 uM", "ph": None, "cell_line": "HeLa"},
            {"compound": "GHOST-9", "ic50": "999 nM"},
        ]
    }
    corrected_sr = {
        "records": [
            {"compound": "CMPD-1", "ic50": "10 nM", "ph": "7.4", "cell_line": "MCF7"},
            {"compound": "CMPD-2", "ic50": "25 nM", "ph": "7.4", "cell_line": "A549"},
        ]
    }
    sr_diffs = diff_prediction_and_decision(
        "structured_record",
        predicted_sr,
        corrected_sr,
        output_schema=sr_schema,
    )
    by_type = {(d["error_type"], d.get("field_role")) for d in sr_diffs}
    assert ("missing_record", None) in by_type
    assert ("invented_record", None) in by_type
    assert ("wrong_value_or_unit", "value") in by_type
    assert ("dropped_shared_context", "condition") in by_type
    assert ("detached_field", "condition") in by_type

    # Concept linking diffs
    assert (
        diff_prediction_and_decision(
            "concept_linking",
            {"concept_ids": ["MESH:D001"], "mapping_relation": "exact"},
            {"concept_ids": ["MESH:D001"], "mapping_relation": "exact"},
        )
        == []
    )
    cl_wrong = diff_prediction_and_decision(
        "concept_linking",
        {"concept_ids": ["MESH:D001"], "mapping_relation": "exact"},
        {"concept_ids": ["MESH:D002"], "mapping_relation": "exact"},
    )
    assert [d["error_type"] for d in cl_wrong] == ["wrong_concept"]

    cl_broader = diff_prediction_and_decision(
        "concept_linking",
        {"concept_ids": ["MESH:D000"], "mapping_relation": "broader"},
        {"concept_ids": ["MESH:D002"], "mapping_relation": "exact"},
    )
    assert [d["error_type"] for d in cl_broader] == ["concept_too_general"]

    cl_new = diff_prediction_and_decision(
        "concept_linking",
        {"concept_ids": ["MESH:D001"], "mapping_relation": "exact"},
        {"concept_ids": [], "mapping_relation": "unmapped_new_concept"},
    )
    assert [d["error_type"] for d in cl_new] == ["out_of_ontology_new_concept"]

    # Span & classification diffs
    span_diffs = diff_prediction_and_decision(
        "span_extraction",
        {
            "entities": [
                {"start": 0, "end": 12, "label": "Drug"},
                {"start": 20, "end": 25, "label": "Gene"},
            ]
        },
        {
            "entities": [
                {"start": 4, "end": 12, "label": "Drug"},
                {"start": 30, "end": 35, "label": "Disease"},
            ]
        },
    )
    assert {d["error_type"] for d in span_diffs} == {
        "boundary_error",
        "false_positive",
        "missing_entity",
    }

    cls_diffs = diff_prediction_and_decision("classification", "negative", "positive")
    assert [d["error_type"] for d in cls_diffs] == ["label_confusion"]


def test_round_decision_telemetry_egl_upsert_holdout_shield_and_blind_redaction(client, db):
    from al_medlit.workspace import service as workspace_service

    project = _create_project(client, "egl-decision-telemetry-and-blinding")
    pid = project["id"]
    ws_id = project["workspace_id"]

    annotator = _make_user(db, "blind-annotator-user")
    manager = _make_user(db, "egl-manager-user")
    workspace_service.add_member(db, ws_id, annotator.id, role="annotator")
    workspace_service.add_member(db, ws_id, manager.id, role="manager")
    db.commit()

    annotator_headers = _headers_for(annotator)
    manager_headers = _headers_for(manager)

    td = client.post(
        "/api/tasks",
        json={"project_id": pid, "key": "assay-sr", "name": "Assay SR"},
        headers=manager_headers,
    ).json()
    tv = client.post(
        "/api/tasks/versions",
        json={
            "project_id": pid,
            "task_definition_id": td["id"],
            "task_kind": "structured_record",
            "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}},
            "output_schema": {
                "fields": [
                    {"name": "drug", "role": "identifier", "required": True},
                    {"name": "dose", "role": "value", "required": True},
                    {"name": "route", "role": "condition", "required": False},
                ]
            },
        },
        headers=manager_headers,
    ).json()

    ds = _create_dataset(client, pid, "Assay Passages", "upload")
    dv = client.post(
        "/api/datasets/versions",
        json={
            "project_id": pid,
            "dataset_id": ds["id"],
            "source_revision": "v1",
            "source_format": "jsonl",
            "items": [
                {"stable_key": "w1", "payload": {"text": "Aspirin 10 mg oral"}},
                {"stable_key": "w2", "payload": {"text": "Ibuprofen 200 mg iv"}},
                {"stable_key": "r_hold", "payload": {"text": "Holdout reserve item 5 mg"}},
            ],
        },
        headers=manager_headers,
    ).json()
    items = {
        row["stable_key"]: row
        for row in client.get(
            "/api/datasets/items",
            params={"project_id": pid, "dataset_version_id": dv["id"]},
            headers=manager_headers,
        ).json()
    }

    split_map = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "name": "governed-3pool",
            "strategy": "explicit",
            "assignments": {"w1": "working", "w2": "working", "r_hold": "reserve"},
            "protected_splits": [],
            "pool_policy": {
                "working_splits": ["working"],
                "check_splits": [],
                "reserve_splits": ["reserve"],
            },
        },
        headers=manager_headers,
    ).json()

    fb_set = _manual_feedback_set(
        client,
        project_id=pid,
        dataset_version_id=dv["id"],
        task_version_id=tv["id"],
        candidates=[
            {
                "dataset_item_id": items["w1"]["id"],
                "output": {"drug": "Aspirin", "dose": "100 mg", "route": None},
                "score": 0.72,
            },
            {
                "dataset_item_id": items["w2"]["id"],
                "output": {"drug": "Ibuprofen", "dose": "20 mg", "route": "iv"},
                "score": 0.65,
            },
            {
                "dataset_item_id": items["r_hold"]["id"],
                "output": {"drug": "Secret", "dose": "5 mg", "route": "oral"},
                "score": 0.90,
            },
        ],
    )

    sel_run = client.post(
        "/api/selection-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "feedback_set_version_id": fb_set["id"],
            "split_map_id": split_map["id"],
            "operating_mode": "guided_co_learning",
            "strategy": "uncertainty",
            "parameters": {"limit": 2},
            "seed": 42,
        },
        headers=manager_headers,
    ).json()
    sel_set = client.post(
        f"/api/projects/{pid}/selection-runs/{sel_run['id']}/materialize",
        headers=manager_headers,
    ).json()

    # 1. Blind round redacts selection_score and selection_reason for non-manager annotators!
    blind_round = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "Blind Redaction Check",
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "selection_set_version_id": sel_set["id"],
            "assistance_policy": "blind",
            "annotator_user_ids": [annotator.id],
        },
        headers=manager_headers,
    ).json()
    client.post(
        f"/api/rounds/{blind_round['id']}/transition",
        params={"project_id": pid},
        json={"status": "open"},
        headers=manager_headers,
    )

    ann_work = client.get(
        f"/api/rounds/{blind_round['id']}/work-items",
        params={"project_id": pid},
        headers=annotator_headers,
    )
    assert ann_work.status_code == 200, ann_work.text
    for entry in ann_work.json():
        assert entry["round_item"]["selection_score"] is None
        assert entry["round_item"]["selection_reason"] == {"redacted": "blind_round"}

    mgr_work = client.get(
        f"/api/rounds/{blind_round['id']}/work-items",
        params={"project_id": pid},
        headers=manager_headers,
    )
    assert mgr_work.status_code == 200, mgr_work.text
    assert any(entry["round_item"]["selection_score"] is not None for entry in mgr_work.json())
    assert all(
        entry["round_item"]["selection_reason"] != {"redacted": "blind_round"}
        for entry in mgr_work.json()
    )

    # Cancel blind round so items become available for guided round
    client.post(
        f"/api/rounds/{blind_round['id']}/transition",
        params={"project_id": pid},
        json={"status": "cancelled"},
        headers=manager_headers,
    )

    # 2. Guided co-learning round: timers validation + automatic ErrorPattern upsert
    guided_sel_run = client.post(
        "/api/selection-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "feedback_set_version_id": fb_set["id"],
            "split_map_id": split_map["id"],
            "operating_mode": "guided_co_learning",
            "strategy": "uncertainty",
            "parameters": {"limit": 2},
            "seed": 42,
        },
        headers=manager_headers,
    ).json()
    guided_sel_set = client.post(
        f"/api/projects/{pid}/selection-runs/{guided_sel_run['id']}/materialize",
        headers=manager_headers,
    ).json()

    guided_round = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "Guided Co-Learning Round",
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "selection_set_version_id": guided_sel_set["id"],
            "feedback_set_version_id": fb_set["id"],
            "assistance_policy": "immediate_suggestions",
            "annotator_user_ids": [annotator.id],
        },
        headers=manager_headers,
    ).json()
    client.post(
        f"/api/rounds/{guided_round['id']}/transition",
        params={"project_id": pid},
        json={"status": "open"},
        headers=manager_headers,
    )
    round_items = {
        ri["dataset_item_id"]: ri
        for ri in client.get(
            f"/api/rounds/{guided_round['id']}/items",
            params={"project_id": pid},
            headers=manager_headers,
        ).json()
    }

    # Negative review timer rejected with 422
    bad_timer = client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": round_items[items["w1"]["id"]]["id"],
            "output": {"drug": "Aspirin", "dose": "10 mg", "route": "oral"},
            "active_review_seconds": -5.0,
        },
        headers=annotator_headers,
    )
    assert bad_timer.status_code == 422

    # Valid correction decision on w1 with causal_stage='extractor' -> creates ErrorPatterns
    dec1 = client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": round_items[items["w1"]["id"]]["id"],
            "output": {"drug": "Aspirin", "dose": "10 mg", "route": "oral"},
            "decision_kind": "correction",
            "review_origin": "protocol_sampled",
            "active_review_seconds": 38.5,
            "evidence_marking_seconds": 12.0,
            "error_tags": {"causal_stage": "extractor"},
        },
        headers=annotator_headers,
    )
    assert dec1.status_code == 201, dec1.text
    assert dec1.json()["review_origin"] == "protocol_sampled"
    assert dec1.json()["active_review_seconds"] == pytest.approx(38.5)
    assert dec1.json()["evidence_marking_seconds"] == pytest.approx(12.0)

    patterns = client.get(
        "/api/co-learning/error-guideline/patterns",
        params={"project_id": pid},
        headers=manager_headers,
    ).json()
    pattern_keys = {(p["error_type"], p["causal_stage"], p["field_role"]) for p in patterns}
    assert ("wrong_value_or_unit", "extractor", "value") in pattern_keys
    assert ("detached_field", "extractor", "condition") in pattern_keys

    # Draft & approve GuidelineAtom: forged approved_by is ignored -> manager.username!
    value_pat = next(
        p
        for p in patterns
        if p["error_type"] == "wrong_value_or_unit" and p["field_role"] == "value"
    )
    atom = client.post(
        f"/api/co-learning/error-guideline/patterns/{value_pat['id']}/draft-guideline-atom",
        json={"rule_text_override": "Normalize mg vs mcg carefully."},
        headers=manager_headers,
    ).json()

    # Annotator cannot approve
    assert (
        client.post(
            f"/api/co-learning/error-guideline/guideline-atoms/{atom['id']}/approve",
            json={"approved_by": "forged_root"},
            headers=annotator_headers,
        ).status_code
        == 403
    )

    approved = client.post(
        f"/api/co-learning/error-guideline/guideline-atoms/{atom['id']}/approve",
        json={"approved_by": "forged_root"},
        headers=manager_headers,
    )
    assert approved.status_code == 200, approved.text
    assert approved.json()["approved_by"] == manager.username

    # Second correction on w2 hitting same (wrong_value_or_unit, extractor, value) pattern
    # AFTER GuidelineAtom acceptance increments repeat_count_after_repair!
    dec2 = client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": round_items[items["w2"]["id"]]["id"],
            "output": {"drug": "Ibuprofen", "dose": "200 mg", "route": "iv"},
            "decision_kind": "correction",
            "active_review_seconds": 25.0,
            "error_tags": {"causal_stage": "extractor"},
        },
        headers=annotator_headers,
    )
    assert dec2.status_code == 201, dec2.text

    updated_patterns = client.get(
        "/api/co-learning/error-guideline/patterns",
        params={"project_id": pid},
        headers=manager_headers,
    ).json()
    updated_val_pat = next(p for p in updated_patterns if p["id"] == value_pat["id"])
    assert updated_val_pat["example_count"] == 2
    assert updated_val_pat["repeat_count_after_repair"] == 1

    # 3. Holdout/reserve blind round decision NEVER creates or increments ErrorPatterns!
    pattern_snapshot = {
        p["id"]: (p["example_count"], p["repeat_count_after_repair"])
        for p in updated_patterns
    }
    full_blind_round = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "Full Blind Including Reserve",
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "assistance_policy": "blind",
            "reannotation_mode": "full_dataset",
            "annotator_user_ids": [annotator.id],
        },
        headers=manager_headers,
    ).json()
    client.post(
        f"/api/rounds/{full_blind_round['id']}/transition",
        params={"project_id": pid},
        json={"status": "open"},
        headers=manager_headers,
    )
    fb_items = {
        ri["dataset_item_id"]: ri
        for ri in client.get(
            f"/api/rounds/{full_blind_round['id']}/items",
            params={"project_id": pid},
            headers=manager_headers,
        ).json()
    }
    holdout_dec = client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": fb_items[items["r_hold"]["id"]]["id"],
            "output": {"drug": "Secret", "dose": "99 mg", "route": "oral"},
            "decision_kind": "correction",
            "error_tags": {
                "error_type": "wrong_value_or_unit",
                "causal_stage": "extractor",
                "field_role": "value",
            },
        },
        headers=annotator_headers,
    )
    assert holdout_dec.status_code == 201, holdout_dec.text

    after_holdout_patterns = client.get(
        "/api/co-learning/error-guideline/patterns",
        params={"project_id": pid},
        headers=manager_headers,
    ).json()
    assert {
        p["id"]: (p["example_count"], p["repeat_count_after_repair"])
        for p in after_holdout_patterns
    } == pattern_snapshot


def test_error_memory_and_delta_and_error_guided_acquisition_utility(client, db):
    project = _create_project(client, "error-guided-repair-delta-leverage")
    pid = project["id"]

    assert "error_memory_and_delta" in signal_producers
    assert "error_guided" in acquisition_utilities

    td = client.post(
        "/api/tasks",
        json={"project_id": pid, "key": "pk-table", "name": "PK Table"},
    ).json()
    tv = client.post(
        "/api/tasks/versions",
        json={
            "project_id": pid,
            "task_definition_id": td["id"],
            "task_kind": "structured_record",
            "input_schema": {"type": "object"},
            "output_schema": {"type": "object"},
        },
    ).json()

    ds = _create_dataset(client, pid, "PK Pool", "upload")
    dv = client.post(
        "/api/datasets/versions",
        json={
            "project_id": pid,
            "dataset_id": ds["id"],
            "source_revision": "v1",
            "source_format": "jsonl",
            "items": [
                # Reference error seed items (already reviewed or referenced by patterns)
                {
                    "stable_key": "val_cluster_1",
                    "payload": {"text": "nanomolar ki binding affinity table 14.2 nm"},
                },
                {
                    "stable_key": "val_cluster_2",
                    "payload": {"text": "nanomolar ki binding affinity table 28.5 nm"},
                },
                {
                    "stable_key": "val_cluster_3",
                    "payload": {"text": "nanomolar ki binding affinity table 91.0 nm"},
                },
                {
                    "stable_key": "cond_single",
                    "payload": {"text": "hepatic microsomal incubation buffer ph 7.4"},
                },
                {
                    "stable_key": "unclear_src",
                    "payload": {"text": "illegible scanned OCR smudge artifact row"},
                },
                {
                    "stable_key": "unrelated_clean",
                    "payload": {"text": "clinical trial enrollment demographics baseline"},
                },
                {
                    "stable_key": "holdout_test",
                    "payload": {"text": "nanomolar ki binding affinity table holdout"},
                },
            ],
        },
    ).json()
    items = {
        row["stable_key"]: row
        for row in client.get(
            "/api/datasets/items",
            params={"project_id": pid, "dataset_version_id": dv["id"]},
        ).json()
    }
    split_map = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "name": "egl-split",
            "strategy": "explicit",
            "assignments": {
                "val_cluster_1": "pool",
                "val_cluster_2": "pool",
                "val_cluster_3": "pool",
                "cond_single": "pool",
                "unclear_src": "pool",
                "unrelated_clean": "pool",
                "holdout_test": "test",
            },
            "protected_splits": ["test"],
        },
    ).json()

    # Create 3 active ErrorPatterns:
    # 1) value-role pattern matching the 3-item nanomolar ki cluster
    pat_val = client.post(
        "/api/co-learning/error-guideline/patterns",
        json={
            "project_id": pid,
            "task_type": "structured_record",
            "error_type": "wrong_value_or_unit",
            "causal_stage": "extractor",
            "field_role": "value",
            "description": "nanomolar ki binding affinity table nm unit conversion failure",
        },
    )
    assert pat_val.status_code == 200, pat_val.text

    # 2) condition-role pattern matching singleton cond_single
    pat_cond = client.post(
        "/api/co-learning/error-guideline/patterns",
        json={
            "project_id": pid,
            "task_type": "structured_record",
            "error_type": "detached_field",
            "causal_stage": "parser",
            "field_role": "condition",
            "description": "hepatic microsomal incubation buffer ph 7.4 dropped condition",
        },
    )
    assert pat_cond.status_code == 200, pat_cond.text

    # 3) unclear_source pattern (discounted * 0.25)
    pat_unclear = client.post(
        "/api/co-learning/error-guideline/patterns",
        json={
            "project_id": pid,
            "task_type": "structured_record",
            "error_type": "truncation",
            "causal_stage": "unclear_source",
            "field_role": "value",
            "description": "illegible scanned OCR smudge artifact row",
        },
    )
    assert pat_unclear.status_code == 200, pat_unclear.text

    # Prior (v_t) vs Current (v_{t+1}) feedback sets:
    # val_cluster_1 flipped output; val_cluster_2 & val_cluster_3 FAILED to flip (stubborn!)
    prior_fb = _manual_feedback_set(
        client,
        project_id=pid,
        dataset_version_id=dv["id"],
        task_version_id=tv["id"],
        candidates=[
            {"dataset_item_id": items[k]["id"], "output": {"val": "old"}, "score": 0.6}
            for k in items
        ],
    )
    current_fb = _manual_feedback_set(
        client,
        project_id=pid,
        dataset_version_id=dv["id"],
        task_version_id=tv["id"],
        candidates=[
            {
                "dataset_item_id": items[k]["id"],
                "output": {"val": "new_repaired"} if k == "val_cluster_1" else {"val": "old"},
                "score": 0.6,
            }
            for k in items
        ],
    )

    # Test FeedbackRun materialization of error_memory_and_delta (Celery worker safe)
    emd_run = client.post(
        "/api/feedback-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "producer_type": "rule",
            "configuration": {
                "producer_plugin": "error_memory_and_delta",
                "prior_feedback_set_version_id": prior_fb["id"],
                "current_feedback_set_version_id": current_fb["id"],
            },
        },
    )
    assert emd_run.status_code == 201, emd_run.text
    from al_medlit.auth.models import User

    actor = db.query(User).filter(User.username == "tester").one()
    request_feedback_run_materialization(
        db,
        project_id=pid,
        feedback_run_id=emd_run.json()["id"],
        actor=actor,
    )
    completed_emd = execute_feedback_scoring_run(db, None, feedback_run_id=emd_run.json()["id"])
    assert completed_emd.status == "completed"
    emd_cands = {
        c["dataset_item_id"]: c["explanation"]
        for c in client.get(
            "/api/feedback-runs/candidates",
            params={
                "project_id": pid,
                "feedback_set_version_id": completed_emd.output_feedback_set_version_id,
            },
        ).json()
    }
    assert emd_cands[items["val_cluster_1"]["id"]]["output_flipped"] == pytest.approx(1.0)
    assert emd_cands[items["val_cluster_2"]["id"]]["output_flipped"] == pytest.approx(0.0)
    assert emd_cands[items["val_cluster_2"]["id"]]["stubborn_error_score"] > 0.2
    assert emd_cands[items["unclear_src"]["id"]]["repair_discount"] == pytest.approx(0.25)
    assert (
        emd_cands[items["val_cluster_2"]["id"]]["cluster_repair_leverage"]
        > emd_cands[items["cond_single"]["id"]]["cluster_repair_leverage"]
    )

    # SelectionRun using strategy="error_guided" ranks the large unaddressed value cluster above
    # unclear_source and unrelated_clean!
    eg_run = client.post(
        "/api/selection-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "feedback_set_version_id": current_fb["id"],
            "split_map_id": split_map["id"],
            "operating_mode": "rapid_exploration",
            "strategy": "error_guided",
            "parameters": {
                "prior_feedback_set_version_id": prior_fb["id"],
                "current_feedback_set_version_id": current_fb["id"],
                "value_role_weight": 1.0,
                "condition_role_weight": 1.0,
            },
            "seed": 19,
        },
    )
    assert eg_run.status_code == 201, eg_run.text
    eg_set = client.post(
        f"/api/projects/{pid}/selection-runs/{eg_run.json()['id']}/materialize"
    )
    assert eg_set.status_code == 201, eg_set.text
    scores_by_id = {entry["dataset_item_id"]: entry["score"] for entry in eg_set.json()["items"]}
    assert scores_by_id[items["val_cluster_2"]["id"]] > scores_by_id[items["unclear_src"]["id"]]
    assert scores_by_id[items["val_cluster_2"]["id"]] > scores_by_id[items["unrelated_clean"]["id"]]

    # Accept a GuidelineAtom for pat_val and upweight condition_role_weight=4.0, value=0.5:
    # pat_val gets * 0.25 discount and condition_role outranks it!
    atom_val = client.post(
        f"/api/co-learning/error-guideline/patterns/{pat_val.json()['id']}/draft-guideline-atom",
        json={"rule_text_override": "Convert nM and uM consistently."},
    ).json()
    client.post(
        f"/api/co-learning/error-guideline/guideline-atoms/{atom_val['id']}/approve",
        json={},
    )

    eg_run_after = client.post(
        "/api/selection-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "feedback_set_version_id": current_fb["id"],
            "split_map_id": split_map["id"],
            "operating_mode": "rapid_exploration",
            "strategy": "error_guided",
            "parameters": {
                "value_role_weight": 0.5,
                "condition_role_weight": 4.0,
            },
            "seed": 19,
        },
    ).json()
    eg_set_after = client.post(
        f"/api/projects/{pid}/selection-runs/{eg_run_after['id']}/materialize"
    ).json()
    assert eg_set_after["items"][0]["dataset_item_id"] == items["cond_single"]["id"]
    val_entry_after = next(
        e for e in eg_set_after["items"] if e["dataset_item_id"] == items["val_cluster_2"]["id"]
    )
    assert val_entry_after["reason"]["repair_discount"] == pytest.approx(0.25)


def test_contextual_bandit_linucb_and_thompson_sampling_cold_and_warm_start(client):
    assert "contextual_bandit" in acquisition_utilities

    project = _create_project(client, "contextual-bandit-egl")
    pid = project["id"]
    td = client.post(
        "/api/tasks",
        json={"project_id": pid, "key": "cls-bandit", "name": "Cls Bandit"},
    ).json()
    tv = client.post(
        "/api/tasks/versions",
        json={
            "project_id": pid,
            "task_definition_id": td["id"],
            "task_kind": "classification",
            "input_schema": {"type": "object"},
            "output_schema": {"type": "string", "enum": ["yes", "no"]},
        },
    ).json()

    ds = _create_dataset(client, pid, "Bandit Pool", "upload")
    dv = client.post(
        "/api/datasets/versions",
        json={
            "project_id": pid,
            "dataset_id": ds["id"],
            "source_revision": "v1",
            "source_format": "jsonl",
            "items": [
                {"stable_key": "hist_sig_a_1", "payload": {"text": "History A1"}},
                {"stable_key": "hist_sig_a_2", "payload": {"text": "History A2"}},
                {"stable_key": "hist_sig_b_1", "payload": {"text": "History B1"}},
                {"stable_key": "hist_sig_b_2", "payload": {"text": "History B2"}},
                {"stable_key": "cand_high_a", "payload": {"text": "Candidate high signal A"}},
                {"stable_key": "cand_high_b", "payload": {"text": "Candidate high signal B"}},
                {"stable_key": "holdout", "payload": {"text": "Holdout"}},
            ],
        },
    ).json()
    items = {
        row["stable_key"]: row
        for row in client.get(
            "/api/datasets/items",
            params={"project_id": pid, "dataset_version_id": dv["id"]},
        ).json()
    }
    split_map = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "name": "bandit-split",
            "strategy": "explicit",
            "assignments": {
                "hist_sig_a_1": "working",
                "hist_sig_a_2": "working",
                "hist_sig_b_1": "working",
                "hist_sig_b_2": "working",
                "cand_high_a": "working",
                "cand_high_b": "working",
                "holdout": "reserve",
            },
            "protected_splits": [],
            "pool_policy": {
                "working_splits": ["working"],
                "check_splits": [],
                "reserve_splits": ["reserve"],
            },
        },
    ).json()

    feature_map = {
        "hist_sig_a_1": {"sig_a": 1.0, "sig_b": 0.0},
        "hist_sig_a_2": {"sig_a": 0.9, "sig_b": 0.1},
        "hist_sig_b_1": {"sig_a": 0.0, "sig_b": 1.0},
        "hist_sig_b_2": {"sig_a": 0.1, "sig_b": 0.9},
        "cand_high_a": {"sig_a": 1.0, "sig_b": 0.05},
        "cand_high_b": {"sig_a": 0.05, "sig_b": 1.0},
        "holdout": {"sig_a": 0.5, "sig_b": 0.5},
    }
    fb_set = _manual_feedback_set(
        client,
        project_id=pid,
        dataset_version_id=dv["id"],
        task_version_id=tv["id"],
        candidates=[
            {
                "dataset_item_id": items[k]["id"],
                "output": "no",
                "score": 0.7,
                "explanation": feature_map[k],
            }
            for k in items
        ],
    )

    # 1. Cold start under guided_co_learning (poisson_pps) works for both linucb & thompson_sampling
    for method in ("linucb", "thompson_sampling"):
        cold_run = client.post(
            "/api/selection-runs",
            json={
                "project_id": pid,
                "dataset_version_id": dv["id"],
                "task_version_id": tv["id"],
                "feedback_set_version_id": fb_set["id"],
                "split_map_id": split_map["id"],
                "operating_mode": "guided_co_learning",
                "strategy": "contextual_bandit",
                "parameters": {
                    "method": method,
                    "alpha": 1.0,
                    "feature_signals": ["sig_a", "sig_b"],
                    "limit": 4,
                },
                "seed": 101,
            },
        )
        assert cold_run.status_code == 201, cold_run.text
        cold_set = client.post(
            f"/api/projects/{pid}/selection-runs/{cold_run.json()['id']}/materialize"
        )
        assert cold_set.status_code == 201, cold_set.text
        assert len(cold_set.json()["items"]) == 4
        for entry in cold_set.json()["items"]:
            assert 0.05 - 1e-12 <= entry["probability"] <= 1.0
            assert entry["reason"]["ipw_weight"] == pytest.approx(1.0 / entry["probability"])

    # 2. Record Round 1 historical protocol_sampled decisions:
    # sig_a items yield high-severity errors quickly (30s = 0.5 min);
    # sig_b items have zero protocol_sampled errors (plus one opportunistic error ignored!)
    r1_sel_run = client.post(
        "/api/selection-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "feedback_set_version_id": fb_set["id"],
            "split_map_id": split_map["id"],
            "operating_mode": "guided_co_learning",
            "strategy": "all",
            "eligibility_filter": {
                "include_stable_keys": [
                    "hist_sig_a_1",
                    "hist_sig_a_2",
                    "hist_sig_b_1",
                ]
            },
            "seed": 5,
        },
    ).json()
    r1_sel_set = client.post(
        f"/api/projects/{pid}/selection-runs/{r1_sel_run['id']}/materialize"
    ).json()
    r1 = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "Bandit History Round 1",
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "selection_set_version_id": r1_sel_set["id"],
            "feedback_set_version_id": fb_set["id"],
            "assistance_policy": "immediate_suggestions",
            "open_to_all_annotators": True,
        },
    ).json()
    client.post(
        f"/api/rounds/{r1['id']}/transition",
        params={"project_id": pid},
        json={"status": "open"},
    )
    r1_items = {
        ri["dataset_item_id"]: ri
        for ri in client.get(
            f"/api/rounds/{r1['id']}/items",
            params={"project_id": pid},
        ).json()
    }

    dec_ids = []
    for key in ("hist_sig_a_1", "hist_sig_a_2"):
        d = client.post(
            "/api/rounds/decisions",
            json={
                "project_id": pid,
                "round_item_id": r1_items[items[key]["id"]]["id"],
                "output": "yes",  # differs from predicted "no" -> error_found=True!
                "decision_kind": "correction",
                "review_origin": "protocol_sampled",
                "active_review_seconds": 30.0,
                "error_tags": {"error_type": "label_confusion", "severity": "high"},
            },
        )
        assert d.status_code == 201, d.text
        dec_ids.append(d.json()["id"])

    # hist_sig_b_1: protocol_sampled clean ("no" == predicted "no", slow 180s)
    d_b1 = client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": r1_items[items["hist_sig_b_1"]["id"]]["id"],
            "output": "no",
            "review_origin": "protocol_sampled",
            "active_review_seconds": 180.0,
        },
    )
    assert d_b1.status_code == 201
    dec_ids.append(d_b1.json()["id"])

    sub = client.post(
        "/api/rounds/submissions",
        json={
            "project_id": pid,
            "annotation_round_id": r1["id"],
            "decision_ids": dec_ids,
        },
    )
    assert sub.status_code == 201, sub.text
    client.post(
        f"/api/rounds/{r1['id']}/transition",
        params={"project_id": pid},
        json={"status": "closed"},
    )

    # hist_sig_b_2: opportunistic critical error (MUST be excluded from bandit ridge update!).
    # Protocol-sampled items cannot be relabelled opportunistic, so review hist_sig_b_2 in a
    # manual selection set with no selection probability.
    r2_sel_run = client.post(
        "/api/selection-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "feedback_set_version_id": fb_set["id"],
            "split_map_id": split_map["id"],
            "operating_mode": "rapid_exploration",
            "strategy": "all",
            "eligibility_filter": {"include_stable_keys": ["hist_sig_b_2"]},
            "seed": 6,
        },
    ).json()
    r2_sel_set = client.post(
        "/api/selection-runs/sets",
        json={
            "project_id": pid,
            "selection_run_id": r2_sel_run["id"],
            "items": [{"dataset_item_id": items["hist_sig_b_2"]["id"], "rank": 1}],
        },
    )
    assert r2_sel_set.status_code == 201, r2_sel_set.text
    r2 = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "Bandit Opportunistic Round",
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "selection_set_version_id": r2_sel_set.json()["id"],
            "feedback_set_version_id": fb_set["id"],
            "assistance_policy": "immediate_suggestions",
            "open_to_all_annotators": True,
        },
    )
    assert r2.status_code == 201, r2.text
    r2 = r2.json()
    client.post(
        f"/api/rounds/{r2['id']}/transition",
        params={"project_id": pid},
        json={"status": "open"},
    )
    r2_items = {
        ri["dataset_item_id"]: ri
        for ri in client.get(
            f"/api/rounds/{r2['id']}/items",
            params={"project_id": pid},
        ).json()
    }
    d_b2 = client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": r2_items[items["hist_sig_b_2"]["id"]]["id"],
            "output": "yes",
            "decision_kind": "correction",
            "review_origin": "opportunistic",
            "active_review_seconds": 15.0,
            "error_tags": {"error_type": "label_confusion", "severity": "critical"},
        },
    )
    assert d_b2.status_code == 201, d_b2.text
    sub2 = client.post(
        "/api/rounds/submissions",
        json={
            "project_id": pid,
            "annotation_round_id": r2["id"],
            "decision_ids": [d_b2.json()["id"]],
        },
    )
    assert sub2.status_code == 201, sub2.text
    client.post(
        f"/api/rounds/{r2['id']}/transition",
        params={"project_id": pid},
        json={"status": "closed"},
    )

    # 3. Warm-start LinUCB & Thompson Sampling now score cand_high_a strictly above cand_high_b!
    for method, alpha in (("linucb", 0.25), ("thompson_sampling", 0.05)):
        warm_run = client.post(
            "/api/selection-runs",
            json={
                "project_id": pid,
                "dataset_version_id": dv["id"],
                "task_version_id": tv["id"],
                "feedback_set_version_id": fb_set["id"],
                "split_map_id": split_map["id"],
                "operating_mode": "rapid_exploration",
                "strategy": "contextual_bandit",
                "parameters": {
                    "method": method,
                    "alpha": alpha,
                    "feature_signals": ["sig_a", "sig_b"],
                },
                "seed": 77,
            },
        ).json()
        warm_set = client.post(
            f"/api/projects/{pid}/selection-runs/{warm_run['id']}/materialize"
        )
        assert warm_set.status_code == 201, warm_set.text
        ranked = warm_set.json()["items"]
        assert [e["dataset_item_id"] for e in ranked] == [
            items["cand_high_a"]["id"],
            items["cand_high_b"]["id"],
        ]
        assert ranked[0]["score"] > ranked[1]["score"]
        assert ranked[0]["reason"]["historical_observations"] == 3


def test_acquisition_descriptors_endpoint_exposes_all_seams_and_presets(client):
    unauth = client.get("/api/acquisition/descriptors", headers={"Authorization": ""})
    assert unauth.status_code == 401

    resp = client.get("/api/acquisition/descriptors")
    assert resp.status_code == 200, resp.text
    body = resp.json()

    assert {m["key"] for m in body["operating_modes"]} >= set(operating_modes.keys())
    assert {p["key"] for p in body["signal_producers"]} >= {
        "sklearn_proba_scorer",
        "inference_checkpoint_bridge",
        "multi_source_comparator",
        "candidate_topology_and_ambiguity_scorer",
        "error_memory_and_delta",
    }
    assert {u["key"] for u in body["acquisition_utilities"]} >= {
        "uncertainty",
        "hybrid_multi_signal",
        "error_guided",
        "contextual_bandit",
    }
    assert {s["key"] for s in body["sampling_laws"]} >= set(sampling_laws.keys())
    assert {c["key"] for c in body["certificate_evaluators"]} >= {
        "ipw_error_certificate",
        "blast_radius_certificate",
        "stopping_criteria",
    }
    assert {t["key"] for t in body["error_taxonomy_presets"]} >= {
        "structured_extraction_10",
        "concept_linking_ontology",
        "classic_nlp_spans",
    }


def test_migration_e8f2a4b6c1d9_upgrades_downgrades_and_matches_metadata(tmp_path: Path):
    database_url = f"sqlite:///{tmp_path / 'phase4-egl-migration.db'}"
    initial = _run_alembic("upgrade", PREVIOUS_REVISION, database_url=database_url)
    assert initial.returncode == 0, initial.stderr

    engine = create_engine(database_url)
    try:
        with engine.begin() as conn:
            ws_id = conn.execute(
                text("SELECT id FROM workspaces WHERE name = 'Default' AND kind = 'team'")
            ).scalar_one()
            conn.execute(
                text(
                    "INSERT INTO users (id, username, password_hash, display_name, is_active, "
                    "is_superuser, session_version, created_at, updated_at) "
                    "VALUES (1, 'mig-user', 'pw', 'Mig User', 1, 0, 0, :now, :now)"
                ),
                {"now": NOW},
            )
            conn.execute(
                text(
                    "INSERT INTO projects (id, name, annotation_schema, settings, workspace_id, "
                    "created_at, updated_at) VALUES (1, 'MigProj', '{}', '{}', :ws, :now, :now)"
                ),
                {"ws": ws_id, "now": NOW},
            )
            conn.execute(
                text(
                    "INSERT INTO error_patterns (id, project_id, task_type, error_type, "
                    "label_type, description, example_count, severity, detected_from, status, "
                    "example_ids, metadata, created_at, updated_at) "
                    "VALUES (1, 1, 'structured_record', 'wrong_value_or_unit', NULL, "
                    "'Legacy pattern', 2, 'medium', 'manual', 'active', '[]', '{}', :now, :now)"
                ),
                {"now": NOW},
            )
            conn.execute(
                text(
                    "INSERT INTO task_definitions (id, project_id, key, name, created_at, "
                    "updated_at) VALUES (1, 1, 'cls', 'Cls', :now, :now)"
                ),
                {"now": NOW},
            )
            conn.execute(
                text(
                    "INSERT INTO task_versions (id, project_id, task_definition_id, "
                    "version_number, task_kind, input_schema, output_schema, label_rules, "
                    "annotation_ui, metrics, trainer_compatibility, content_hash, created_at, "
                    "updated_at) VALUES (1, 1, 1, 1, 'classification', '{}', '{}', '{}', '{}', "
                    "'[]', '[]', 'h1', :now, :now)"
                ),
                {"now": NOW},
            )
            conn.execute(
                text(
                    "INSERT INTO datasets (id, project_id, name, source_type, purposes, "
                    "created_at, updated_at) VALUES (1, 1, 'DS', 'upload', '[]', :now, :now)"
                ),
                {"now": NOW},
            )
            conn.execute(
                text(
                    "INSERT INTO dataset_versions (id, project_id, dataset_id, version_number, "
                    "source_revision, source_format, data_schema, provenance, license_info, "
                    "content_hash, item_count, created_at, updated_at) VALUES "
                    "(1, 1, 1, 1, 'r1', 'csv', '{}', '{}', '{}', 'h2', 1, :now, :now)"
                ),
                {"now": NOW},
            )
            conn.execute(
                text(
                    "INSERT INTO dataset_items (id, project_id, dataset_version_id, stable_key, "
                    "payload, content_hash, created_at, updated_at) VALUES "
                    "(1, 1, 1, 'k1', '{}', 'h3', :now, :now)"
                ),
                {"now": NOW},
            )
            conn.execute(
                text(
                    "INSERT INTO annotation_rounds (id, project_id, name, sequence, "
                    "dataset_version_id, task_version_id, assistance_policy, reannotation_mode, "
                    "annotator_user_ids, open_to_all_annotators, status, created_at, updated_at) "
                    "VALUES (1, 1, 'R1', 1, 1, 1, 'blind', 'full_dataset', '[1]', 0, 'open', "
                    ":now, :now)"
                ),
                {"now": NOW},
            )
            conn.execute(
                text(
                    "INSERT INTO round_items (id, project_id, annotation_round_id, "
                    "dataset_item_id, selection_reason, metadata, created_at, updated_at) "
                    "VALUES (1, 1, 1, 1, '{}', '{}', :now, :now)"
                ),
                {"now": NOW},
            )
            conn.execute(
                text(
                    "INSERT INTO round_annotation_decisions (id, project_id, round_item_id, "
                    "annotator_user_id, output, decision_kind, is_initial_checkpoint, "
                    "content_hash, created_at) VALUES "
                    "(1, 1, 1, 1, '\"yes\"', 'annotation', 0, 'h4', :now)"
                ),
                {"now": NOW},
            )

        upgraded = _run_alembic("upgrade", CURRENT_REVISION, database_url=database_url)
        assert upgraded.returncode == 0, upgraded.stderr

        inspector = inspect(engine)
        ep_cols = {col["name"] for col in inspector.get_columns("error_patterns")}
        assert {
            "causal_stage",
            "field_role",
            "attribution_method",
            "repeat_count_after_repair",
        } <= ep_cols
        rad_cols = {col["name"] for col in inspector.get_columns("round_annotation_decisions")}
        assert {
            "review_origin",
            "active_review_seconds",
            "evidence_marking_seconds",
            "error_tags",
        } <= rad_cols
        assert "ix_round_annotation_decisions_review_origin" in {
            idx["name"] for idx in inspector.get_indexes("round_annotation_decisions")
        }

        with engine.connect() as conn:
            ep_row = conn.execute(
                text(
                    "SELECT causal_stage, field_role, attribution_method, "
                    "repeat_count_after_repair FROM error_patterns WHERE id = 1"
                )
            ).mappings().one()
            assert ep_row["causal_stage"] is None
            assert ep_row["field_role"] is None
            assert ep_row["attribution_method"] == "rule_diff"
            assert ep_row["repeat_count_after_repair"] == 0

            rad_row = conn.execute(
                text(
                    "SELECT review_origin, active_review_seconds, evidence_marking_seconds, "
                    "error_tags FROM round_annotation_decisions WHERE id = 1"
                )
            ).mappings().one()
            assert rad_row["review_origin"] == "protocol_sampled"
            assert rad_row["active_review_seconds"] is None
            assert rad_row["evidence_marking_seconds"] is None
            assert rad_row["error_tags"] in ("{}", {})

        # Distinct (causal_stage, field_role) patterns do NOT collide, while duplicate
        # (NULL, NULL) DOES raise IntegrityError!
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO error_patterns (id, project_id, task_type, error_type, "
                    "label_type, causal_stage, field_role, attribution_method, "
                    "repeat_count_after_repair, description, example_count, severity, "
                    "detected_from, status, example_ids, metadata, created_at, updated_at) "
                    "VALUES (2, 1, 'structured_record', 'wrong_value_or_unit', NULL, "
                    "'extractor', 'value', 'rule_diff', 0, 'Stage A', 1, 'medium', 'manual', "
                    "'active', '[]', '{}', :now, :now)"
                ),
                {"now": NOW},
            )
            conn.execute(
                text(
                    "INSERT INTO error_patterns (id, project_id, task_type, error_type, "
                    "label_type, causal_stage, field_role, attribution_method, "
                    "repeat_count_after_repair, description, example_count, severity, "
                    "detected_from, status, example_ids, metadata, created_at, updated_at) "
                    "VALUES (3, 1, 'structured_record', 'wrong_value_or_unit', NULL, "
                    "'parser', 'condition', 'rule_diff', 0, 'Stage B', 1, 'medium', 'manual', "
                    "'active', '[]', '{}', :now, :now)"
                ),
                {"now": NOW},
            )

        with pytest.raises(IntegrityError), engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO error_patterns (id, project_id, task_type, error_type, "
                    "label_type, causal_stage, field_role, attribution_method, "
                    "repeat_count_after_repair, description, example_count, severity, "
                    "detected_from, status, example_ids, metadata, created_at, updated_at) "
                    "VALUES (4, 1, 'structured_record', 'wrong_value_or_unit', NULL, "
                    "NULL, NULL, 'rule_diff', 0, 'Dup null', 1, 'medium', 'manual', "
                    "'active', '[]', '{}', :now, :now)"
                ),
                {"now": NOW},
            )

        downgraded = _run_alembic("downgrade", PREVIOUS_REVISION, database_url=database_url)
        assert downgraded.returncode == 0, downgraded.stderr

        reupgraded = _run_alembic("upgrade", "head", database_url=database_url)
        assert reupgraded.returncode == 0, reupgraded.stderr

        register_models()
        with engine.connect() as conn:
            diffs = compare_metadata(MigrationContext.configure(conn), Base.metadata)
            assert diffs == []
    finally:
        engine.dispose()


def test_error_memory_and_delta_materializes_in_isolated_worker_subprocess(tmp_path: Path):
    db_file = tmp_path / "worker-subprocess-egl.db"
    database_url = f"sqlite:///{db_file}"
    script = """
import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from al_medlit.core.database import Base, register_models
from al_medlit.auth.models import User
from al_medlit.workspace.models import Workspace, WorkspaceMember
from al_medlit.project.models import Project
from al_medlit.co_learning.error_guideline_learning.models import ErrorPattern
from al_medlit.workflow import models
from al_medlit.workflow.services.feedback_scoring import (
    execute_feedback_scoring_run,
    request_feedback_run_materialization,
)

register_models()
engine = create_engine(os.environ["SUBPROC_DB_URL"])
Base.metadata.create_all(bind=engine)
Session = sessionmaker(bind=engine, autoflush=False, autocommit=False)
db = Session()
user = User(username="w", password_hash="pw", is_active=True)
db.add(user)
db.flush()
ws = Workspace(name="WS", kind="team", capability_preset="full", created_by=user.id)
db.add(ws)
db.flush()
db.add(WorkspaceMember(workspace_id=ws.id, user_id=user.id, role="admin"))
proj = Project(name="P", workspace_id=ws.id)
db.add(proj)
db.flush()
td = models.TaskDefinition(project_id=proj.id, key="sr", name="SR", created_by_user_id=user.id)
db.add(td)
db.flush()
tv = models.TaskVersion(
    project_id=proj.id,
    task_definition_id=td.id,
    version_number=1,
    task_kind="structured_record",
    input_schema={"type": "object"},
    output_schema={"type": "object"},
    content_hash="a" * 64,
)
db.add(tv)
ds = models.Dataset(project_id=proj.id, name="D", source_type="upload")
db.add(ds)
db.flush()
dv = models.DatasetVersion(
    project_id=proj.id,
    dataset_id=ds.id,
    version_number=1,
    source_revision="v1",
    source_format="jsonl",
    content_hash="b" * 64,
    item_count=1,
)
db.add(dv)
db.flush()
db.add(
    models.DatasetItem(
        project_id=proj.id,
        dataset_version_id=dv.id,
        stable_key="i1",
        payload={"text": "aspirin 10 mg dosage unit"},
        content_hash="c" * 64,
    )
)
db.add(
    ErrorPattern(
        project_id=proj.id,
        task_type="structured_record",
        error_type="wrong_value_or_unit",
        causal_stage="extractor",
        field_role="value",
        description="aspirin mg dosage unit conversion error",
        status="active",
    )
)
run = models.FeedbackRun(
    project_id=proj.id,
    dataset_version_id=dv.id,
    task_version_id=tv.id,
    producer_type="rule",
    configuration={"producer_plugin": "error_memory_and_delta"},
    status="planned",
    created_by_user_id=user.id,
)
db.add(run)
db.commit()
run_id, pid = run.id, proj.id
request_feedback_run_materialization(db, project_id=pid, feedback_run_id=run_id, actor=user)
db.close()

# Fresh worker session invoking only execute_feedback_scoring_run
worker_db = Session()
done = execute_feedback_scoring_run(worker_db, None, feedback_run_id=run_id)
assert done.status == "completed"
assert done.output_feedback_set_version_id is not None
worker_db.close()
"""
    env = os.environ.copy()
    env["SUBPROC_DB_URL"] = database_url
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_emd_excludes_protected_and_submitted_from_clusters_and_preserves_signals(client, db):
    from al_medlit.auth.models import User

    project = _create_project(client, "emd-cluster-hygiene-and-signal-preservation")
    pid = project["id"]
    td = client.post(
        "/api/tasks",
        json={"project_id": pid, "key": "sr-hygiene", "name": "SR Hygiene"},
    ).json()
    tv = client.post(
        "/api/tasks/versions",
        json={
            "project_id": pid,
            "task_definition_id": td["id"],
            "task_kind": "structured_record",
            "input_schema": {"type": "object"},
            "output_schema": {"type": "object"},
        },
    ).json()
    ds = _create_dataset(client, pid, "Hygiene DS", "upload")
    dv = client.post(
        "/api/datasets/versions",
        json={
            "project_id": pid,
            "dataset_id": ds["id"],
            "source_revision": "v1",
            "source_format": "jsonl",
            "items": [
                {
                    "stable_key": "work_unrev",
                    "payload": {"text": "picomolar kd enzymatic assay table 12 pm"},
                },
                {
                    "stable_key": "work_submitted",
                    "payload": {"text": "picomolar kd enzymatic assay table 15 pm"},
                },
                {
                    "stable_key": "work_threshold_probe",
                    "payload": {"text": "hepatic incubation buffer ph 7.4 tinypm"},
                },
                {
                    "stable_key": "prot_test_1",
                    "payload": {"text": "picomolar kd enzymatic assay table 20 pm"},
                },
                {
                    "stable_key": "prot_test_2",
                    "payload": {"text": "picomolar kd enzymatic assay table 25 pm"},
                },
                {
                    "stable_key": "prot_reserve_1",
                    "payload": {"text": "picomolar kd enzymatic assay table 30 pm"},
                },
            ],
        },
    ).json()
    items = {
        row["stable_key"]: row
        for row in client.get(
            "/api/datasets/items",
            params={"project_id": pid, "dataset_version_id": dv["id"]},
        ).json()
    }
    split_map = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "name": "hygiene-split",
            "strategy": "explicit",
            "assignments": {
                "work_unrev": "working",
                "work_submitted": "working",
                "work_threshold_probe": "working",
                "prot_test_1": "test",
                "prot_test_2": "test",
                "prot_reserve_1": "reserve",
            },
            "protected_splits": ["test"],
            "pool_policy": {
                "working_splits": ["working"],
                "check_splits": [],
                "reserve_splits": ["reserve"],
            },
        },
    ).json()

    # Submit a round decision on work_submitted so it is already reviewed/unavailable
    sub_run = client.post(
        "/api/selection-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "split_map_id": split_map["id"],
            "strategy": "all",
            "eligibility_filter": {"include_stable_keys": ["work_submitted"]},
        },
    ).json()
    sub_set = client.post(
        f"/api/projects/{pid}/selection-runs/{sub_run['id']}/materialize"
    ).json()
    sub_rnd = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "Submitted Round",
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "selection_set_version_id": sub_set["id"],
            "assistance_policy": "blind",
            "open_to_all_annotators": True,
        },
    ).json()
    client.post(
        f"/api/rounds/{sub_rnd['id']}/transition",
        params={"project_id": pid},
        json={"status": "open"},
    )
    sub_ri = client.get(
        f"/api/rounds/{sub_rnd['id']}/items",
        params={"project_id": pid},
    ).json()[0]
    sub_dec = client.post(
        "/api/rounds/decisions",
        json={"project_id": pid, "round_item_id": sub_ri["id"], "output": {"kd": "15 pM"}},
    ).json()
    client.post(
        "/api/rounds/submissions",
        json={
            "project_id": pid,
            "annotation_round_id": sub_rnd["id"],
            "decision_ids": [sub_dec["id"]],
        },
    )
    client.post(
        f"/api/rounds/{sub_rnd['id']}/transition",
        params={"project_id": pid},
        json={"status": "closed"},
    )

    # Active value pattern matches picomolar kd items (and has tiny overlap 'tinypm' on probe)
    client.post(
        "/api/co-learning/error-guideline/patterns",
        json={
            "project_id": pid,
            "task_type": "structured_record",
            "error_type": "wrong_value_or_unit",
            "causal_stage": "extractor",
            "field_role": "value",
            "description": (
                "picomolar kd enzymatic assay table pm concentration conversion tinypm "
                "affinity equilibrium dissociation constant molarity"
            ),
        },
    )
    # Active condition pattern strongly matches work_threshold_probe
    client.post(
        "/api/co-learning/error-guideline/patterns",
        json={
            "project_id": pid,
            "task_type": "structured_record",
            "error_type": "detached_field",
            "causal_stage": "parser",
            "field_role": "condition",
            "description": "hepatic incubation buffer ph 7.4",
        },
    )

    prior_fb = _manual_feedback_set(
        client,
        project_id=pid,
        dataset_version_id=dv["id"],
        task_version_id=tv["id"],
        candidates=[
            {"dataset_item_id": items[k]["id"], "output": {"kd": "old"}, "score": 0.5}
            for k in items
        ],
    )
    curr_fb = _manual_feedback_set(
        client,
        project_id=pid,
        dataset_version_id=dv["id"],
        task_version_id=tv["id"],
        candidates=[
            {
                "dataset_item_id": items[k]["id"],
                "output": {"kd": "flipped"} if k == "work_unrev" else {"kd": "old"},
                "score": 0.5,
            }
            for k in items
        ],
    )

    # 1) Materialize error_memory_and_delta via FeedbackRun:
    # Protected (prot_test_1, prot_test_2, prot_reserve_1) & submitted (work_submitted) MUST NOT
    # inflate work_unrev's unreviewed_cluster_size (must be 1, NOT 5)!
    emd_run = client.post(
        "/api/feedback-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "producer_type": "rule",
            "configuration": {
                "producer_plugin": "error_memory_and_delta",
                "prior_feedback_set_version_id": prior_fb["id"],
                "current_feedback_set_version_id": curr_fb["id"],
            },
        },
    ).json()
    actor = db.query(User).filter(User.username == "tester").one()
    request_feedback_run_materialization(
        db,
        project_id=pid,
        feedback_run_id=emd_run["id"],
        actor=actor,
    )
    done_emd = execute_feedback_scoring_run(db, None, feedback_run_id=emd_run["id"])
    emd_fsv_id = done_emd.output_feedback_set_version_id
    assert emd_fsv_id is not None

    emd_cands = {
        c["dataset_item_id"]: c["explanation"]
        for c in client.get(
            "/api/feedback-runs/candidates",
            params={"project_id": pid, "feedback_set_version_id": emd_fsv_id},
        ).json()
    }
    assert emd_cands[items["work_unrev"]["id"]]["unreviewed_cluster_size"] == 1
    assert emd_cands[items["work_unrev"]["id"]]["output_flipped"] == pytest.approx(1.0)
    assert emd_cands[items["work_unrev"]["id"]]["output_flip_score"] == pytest.approx(1.0)

    # 2) Passing pre-materialized emd_fsv_id into error_guided & contextual_bandit WITHOUT
    # prior_feedback_set_version_id preserves output_flipped=1.0 / output_flip_score=1.0!
    eg_from_emd = client.post(
        "/api/selection-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "feedback_set_version_id": emd_fsv_id,
            "split_map_id": split_map["id"],
            "strategy": "error_guided",
        },
    ).json()
    eg_mat = client.post(
        f"/api/projects/{pid}/selection-runs/{eg_from_emd['id']}/materialize"
    ).json()
    unrev_eg = next(
        e for e in eg_mat["items"] if e["dataset_item_id"] == items["work_unrev"]["id"]
    )
    assert unrev_eg["reason"]["output_flipped"] == pytest.approx(1.0)
    assert unrev_eg["reason"]["output_flip_score"] == pytest.approx(1.0)

    # Manual feedback set with custom pre-computed EGL signals preserved by contextual_bandit
    precomputed_fb = _manual_feedback_set(
        client,
        project_id=pid,
        dataset_version_id=dv["id"],
        task_version_id=tv["id"],
        candidates=[
            {
                "dataset_item_id": items[k]["id"],
                "output": {"kd": "v"},
                "score": 0.5,
                "explanation": {
                    "error_similarity": 0.91 if k == "work_unrev" else 0.12,
                    "output_flip_score": 1.0 if k == "work_unrev" else 0.0,
                },
            }
            for k in items
        ],
    )
    cb_run = client.post(
        "/api/selection-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "feedback_set_version_id": precomputed_fb["id"],
            "split_map_id": split_map["id"],
            "strategy": "contextual_bandit",
            "parameters": {
                "method": "linucb",
                "feature_signals": ["error_similarity", "output_flip_score"],
            },
        },
    ).json()
    cb_mat = client.post(
        f"/api/projects/{pid}/selection-runs/{cb_run['id']}/materialize"
    ).json()
    unrev_cb = next(
        e for e in cb_mat["items"] if e["dataset_item_id"] == items["work_unrev"]["id"]
    )
    assert unrev_cb["reason"]["feature_values"]["error_similarity"] == pytest.approx(0.91)
    assert unrev_cb["reason"]["feature_values"]["output_flip_score"] == pytest.approx(1.0)

    # 3) Important 2: Winning best_mem gated on its OWN raw_sim >= similarity_threshold,
    # NOT on a non-winning pattern's high raw_sim!
    thresh_run = client.post(
        "/api/selection-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "feedback_set_version_id": curr_fb["id"],
            "split_map_id": split_map["id"],
            "strategy": "error_guided",
            "parameters": {
                "value_role_weight": 500.0,
                "condition_role_weight": 0.0001,
                "similarity_threshold": 0.35,
            },
        },
    ).json()
    thresh_mat = client.post(
        f"/api/projects/{pid}/selection-runs/{thresh_run['id']}/materialize"
    ).json()
    probe_entry = next(
        e
        for e in thresh_mat["items"]
        if e["dataset_item_id"] == items["work_threshold_probe"]["id"]
    )
    # Non-winning condition pattern had raw_sim > 0.35, while winning value pattern
    # had raw_sim < 0.35: probe MUST NOT form a cluster for the below-threshold value pattern!
    assert probe_entry["reason"]["condition_error_similarity"] >= 0.35
    assert probe_entry["reason"]["value_error_similarity"] < 0.35
    assert probe_entry["reason"]["matched_error_pattern_id"] is None
    assert probe_entry["reason"]["unreviewed_cluster_size"] == 0
    assert probe_entry["reason"]["cluster_repair_leverage"] == pytest.approx(0.0)

