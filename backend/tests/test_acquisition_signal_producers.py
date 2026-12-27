"""TDD tests for Phase 3 multi-source signal producers and generalized hybrid utilities."""

from __future__ import annotations

import math
import subprocess
import sys
from dataclasses import dataclass
from typing import Any

import pytest
from test_inference_candidate_queries import _inference_scope
from test_training_run_execution import MemoryObjectStorage, _completed_tfidf_model

from al_medlit.core.exceptions import NotFoundError, ValidationError
from al_medlit.corpus import service as corpus_service
from al_medlit.corpus.models import DocumentSentence
from al_medlit.corpus.schemas import DocumentCreate
from al_medlit.inference.models import EvidenceCandidatePrediction
from al_medlit.lineage.models import CorpusSnapshotDocument
from al_medlit.workflow import models, schemas, service
from al_medlit.workflow.acquisition import (
    PluginDescriptor,
    SignalProducerPlugin,
    UtilityContext,
    acquisition_utilities,
    signal_producers,
)
from al_medlit.workflow.services.feedback_scoring import (
    SCORER_KEY,
    execute_feedback_scoring_run,
    request_feedback_run_materialization,
)
from tests.test_workflow_ingestion_selection import (
    _create_dataset,
    _create_project,
    _selection_context,
)


class FourClassProbabilityModel:
    """Deterministic 4-class probability model where each metric picks a distinct top-1."""

    classes_ = ["class_a", "class_b", "class_c", "class_d"]

    def predict_proba(self, texts):
        rows = []
        for text in texts:
            if "pool forbidden" in text:
                # least_confidence = 0.60 (rank 1), margin = 0.95, entropy ~ 0.779
                rows.append([0.40, 0.35, 0.25, 0.00])
            elif "train corrected" in text:
                # least_confidence = 0.51, margin = 1.00 (rank 1 for margin), entropy ~ 0.571
                rows.append([0.49, 0.49, 0.01, 0.01])
            elif "train excluded" in text:
                # least_confidence = 0.58, margin = 0.78, entropy ~ 0.9503 (rank 1 for entropy)
                rows.append([0.42, 0.20, 0.19, 0.19])
            elif "test forbidden" in text:
                # protected test item with uniform distribution; must never leak into selection
                rows.append([0.25, 0.25, 0.25, 0.25])
            else:
                # confident item ("validation visible")
                rows.append([0.85, 0.05, 0.05, 0.05])
        return rows


def test_builtin_signal_producers_and_hybrid_multi_signal_are_registered():
    expected_producers = {
        "sklearn_proba_scorer",
        "inference_checkpoint_bridge",
        "multi_source_comparator",
        "candidate_topology_and_ambiguity_scorer",
    }
    assert expected_producers <= set(signal_producers.keys())
    for key in expected_producers:
        plugin = signal_producers.get(key)
        assert isinstance(plugin, SignalProducerPlugin)
        assert plugin.descriptor.key == key
        assert plugin.descriptor.kind == "signal_producer"

    assert "hybrid_multi_signal" in acquisition_utilities
    hybrid_desc = acquisition_utilities.get_descriptor("hybrid_multi_signal")
    assert hybrid_desc.kind == "utility"


def test_sklearn_proba_scorer_emits_all_three_metrics_and_uncertainty_metric_selection(
    db, monkeypatch
):
    monkeypatch.setenv("AL_MEDLIT_WORKER_IMAGE_DIGEST", "a" * 64)
    storage = MemoryObjectStorage()
    scope = _completed_tfidf_model(db, storage, suffix="sklearn-proba-three-metrics")

    # 1. Default registered_model run preserves SCORER_KEY + least_confidence while recording all 3
    default_run = service.create_feedback_run(
        db,
        schemas.FeedbackRunCreate(
            project_id=scope.project.id,
            dataset_version_id=scope.dataset.id,
            task_version_id=scope.task.id,
            producer_type="registered_model",
            model_version_id=scope.model_version.id,
        ),
        scope.actor,
    )
    dispatch = request_feedback_run_materialization(
        db,
        project_id=scope.project.id,
        feedback_run_id=default_run.id,
        actor=scope.actor,
    )
    assert dispatch.should_enqueue is True
    completed = execute_feedback_scoring_run(
        db,
        storage,
        feedback_run_id=default_run.id,
        model_loader=lambda _path: FourClassProbabilityModel(),
    )
    assert completed.status == "completed"
    feedback_set_id = completed.output_feedback_set_version_id
    assert feedback_set_id is not None

    items_by_key = {
        item.stable_key: item
        for item in db.query(models.DatasetItem)
        .filter(models.DatasetItem.dataset_version_id == scope.dataset.id)
        .all()
    }
    candidates_by_item = {
        cand.dataset_item_id: cand
        for cand in db.query(models.FeedbackCandidate)
        .filter(models.FeedbackCandidate.feedback_set_version_id == feedback_set_id)
        .all()
    }

    pool_cand = candidates_by_item[items_by_key["pool-1"].id]
    assert pool_cand.explanation["scorer"]["key"] == SCORER_KEY
    assert pool_cand.explanation["signal_basis"] == "least_confidence"
    assert pool_cand.explanation["least_confidence"] == pytest.approx(0.60)
    assert pool_cand.explanation["margin_uncertainty"] == pytest.approx(0.95)
    expected_pool_entropy = -(
        0.40 * math.log(0.40) + 0.35 * math.log(0.35) + 0.25 * math.log(0.25)
    ) / math.log(4)
    assert pool_cand.explanation["normalized_entropy"] == pytest.approx(expected_pool_entropy)
    assert pool_cand.explanation["uncertainty"] == pytest.approx(0.60)

    # 2. Explicit uncertainty_method="margin_uncertainty" pins primary uncertainty to margin
    margin_run = service.create_feedback_run(
        db,
        schemas.FeedbackRunCreate(
            project_id=scope.project.id,
            dataset_version_id=scope.dataset.id,
            task_version_id=scope.task.id,
            producer_type="registered_model",
            model_version_id=scope.model_version.id,
            configuration={
                "producer_plugin": "sklearn_proba_scorer",
                "uncertainty_method": "margin_uncertainty",
            },
        ),
        scope.actor,
    )
    request_feedback_run_materialization(
        db,
        project_id=scope.project.id,
        feedback_run_id=margin_run.id,
        actor=scope.actor,
    )
    margin_completed = execute_feedback_scoring_run(
        db,
        storage,
        feedback_run_id=margin_run.id,
        model_loader=lambda _path: FourClassProbabilityModel(),
    )
    margin_pool_cand = (
        db.query(models.FeedbackCandidate)
        .filter(
            models.FeedbackCandidate.feedback_set_version_id
            == margin_completed.output_feedback_set_version_id,
            models.FeedbackCandidate.dataset_item_id == items_by_key["pool-1"].id,
        )
        .one()
    )
    assert margin_pool_cand.explanation["signal_basis"] == "margin_uncertainty"
    assert margin_pool_cand.explanation["uncertainty"] == pytest.approx(0.95)

    # 3. Uncertainty utility strategy metric parameter selects distinct rank-1 item per metric
    expected_winner_by_metric = {
        "least_confidence": items_by_key["pool-1"].id,
        "margin_uncertainty": items_by_key["train-1"].id,
        "margin": items_by_key["train-1"].id,
        "normalized_entropy": items_by_key["train-2"].id,
        "entropy": items_by_key["train-2"].id,
    }
    for metric_name, expected_item_id in expected_winner_by_metric.items():
        sel_run = service.create_selection_run(
            db,
            schemas.SelectionRunCreate(
                project_id=scope.project.id,
                dataset_version_id=scope.dataset.id,
                task_version_id=scope.task.id,
                feedback_set_version_id=feedback_set_id,
                split_map_id=scope.split_map.id,
                strategy="uncertainty",
                parameters={"limit": 1, "metric": metric_name},
            ),
            scope.actor,
        )
        sel_set = service.materialize_selection_run(
            db,
            project_id=scope.project.id,
            selection_run_id=sel_run.id,
            actor=scope.actor,
        )
        assert len(sel_set.items) == 1
        assert sel_set.items[0]["dataset_item_id"] == expected_item_id

    # Invalid metric raises ValidationError
    bad_sel = service.create_selection_run(
        db,
        schemas.SelectionRunCreate(
            project_id=scope.project.id,
            dataset_version_id=scope.dataset.id,
            task_version_id=scope.task.id,
            feedback_set_version_id=feedback_set_id,
            split_map_id=scope.split_map.id,
            strategy="uncertainty",
            parameters={"limit": 1, "metric": "invalid_metric"},
        ),
        scope.actor,
    )
    with pytest.raises(ValidationError, match="metric"):
        service.materialize_selection_run(
            db,
            project_id=scope.project.id,
            selection_run_id=bad_sel.id,
            actor=scope.actor,
        )


def test_inference_checkpoint_bridge_maps_predictions_to_dataset_items_and_validates_scope(
    db, client
):
    inf_scope = _inference_scope(db, run_status="completed")
    # Ensure user is a manager/admin on the workspace so workflow routes & services allow actions
    from al_medlit.workspace.models import WorkspaceMember

    member = (
        db.query(WorkspaceMember)
        .filter_by(
            workspace_id=inf_scope.project.workspace_id,
            user_id=inf_scope.user.id,
        )
        .one()
    )
    member.role = "admin"
    db.flush()

    doc1_id = inf_scope.sentences[0].structure_version.document_id
    doc2 = corpus_service.create_document(
        db,
        DocumentCreate(
            project_id=inf_scope.project.id,
            text="Second document sentence one. Second document sentence two.",
        ),
    )
    doc2_sentences = (
        db.query(DocumentSentence)
        .filter(DocumentSentence.structure_version_id == doc2.active_structure_version_id)
        .order_by(DocumentSentence.ordinal)
        .all()
    )
    doc3 = corpus_service.create_document(
        db,
        DocumentCreate(
            project_id=inf_scope.project.id,
            text="Third document without predicted spans.",
        ),
    )
    db.add_all(
        [
            CorpusSnapshotDocument(
                snapshot_id=inf_scope.run.corpus_snapshot_id,
                document_id=doc2.id,
                structure_version_id=doc2.active_structure_version_id,
                split="inference",
                group_key=str(doc2.id),
                source_hash="2" * 64,
            ),
            CorpusSnapshotDocument(
                snapshot_id=inf_scope.run.corpus_snapshot_id,
                document_id=doc3.id,
                structure_version_id=doc3.active_structure_version_id,
                split="inference",
                group_key=str(doc3.id),
                source_hash="3" * 64,
            ),
        ]
    )

    # Doc 1 gets 2 candidate span predictions; Doc 2 gets 1; Doc 3 gets 0
    s0, s1 = inf_scope.sentences[0], inf_scope.sentences[1]
    db.add_all(
        [
            EvidenceCandidatePrediction(
                project_id=inf_scope.project.id,
                run_id=inf_scope.run.id,
                checkpoint_id=inf_scope.run.checkpoint_id,
                document_id=doc1_id,
                structure_version_id=s0.structure_version_id,
                target_version_id=inf_scope.target_version.id,
                start_sentence_id=s0.id,
                end_sentence_id=s0.id,
                start_sentence_ordinal=s0.ordinal,
                end_sentence_ordinal=s0.ordinal,
                start_char=s0.start_offset,
                end_char=s0.end_offset,
                block_confidence=0.80,
                boundary_confidence={"start": 0.90, "end": 0.70},
                uncertainty=0.25,
                decoder_version="v1",
            ),
            EvidenceCandidatePrediction(
                project_id=inf_scope.project.id,
                run_id=inf_scope.run.id,
                checkpoint_id=inf_scope.run.checkpoint_id,
                document_id=doc1_id,
                structure_version_id=s1.structure_version_id,
                target_version_id=inf_scope.target_version.id,
                start_sentence_id=s1.id,
                end_sentence_id=s1.id,
                start_sentence_ordinal=s1.ordinal,
                end_sentence_ordinal=s1.ordinal,
                start_char=s1.start_offset,
                end_char=s1.end_offset,
                block_confidence=0.45,
                boundary_confidence={"start": 0.40, "end": 0.60},
                uncertainty=0.85,
                decoder_version="v1",
            ),
            EvidenceCandidatePrediction(
                project_id=inf_scope.project.id,
                run_id=inf_scope.run.id,
                checkpoint_id=inf_scope.run.checkpoint_id,
                document_id=doc2.id,
                structure_version_id=doc2_sentences[0].structure_version_id,
                target_version_id=inf_scope.target_version.id,
                start_sentence_id=doc2_sentences[0].id,
                end_sentence_id=doc2_sentences[0].id,
                start_sentence_ordinal=doc2_sentences[0].ordinal,
                end_sentence_ordinal=doc2_sentences[0].ordinal,
                start_char=doc2_sentences[0].start_offset,
                end_char=doc2_sentences[0].end_offset,
                block_confidence=0.75,
                boundary_confidence={"start": 0.85, "end": 0.80},
                uncertainty=0.30,
                decoder_version="v1",
            ),
        ]
    )
    db.commit()

    task_def = service.create_task_definition(
        db,
        schemas.TaskDefinitionCreate(
            project_id=inf_scope.project.id,
            key="evidence-span-bridge",
            name="Evidence Span Bridge",
        ),
        inf_scope.user,
    )
    task_ver = service.create_task_version(
        db,
        schemas.TaskVersionCreate(
            project_id=inf_scope.project.id,
            task_definition_id=task_def.id,
            task_kind="span_extraction",
            input_schema={"type": "object"},
            output_schema={"type": "object"},
        ),
        inf_scope.user,
    )
    dataset = service.create_dataset(
        db,
        schemas.DatasetCreate(
            project_id=inf_scope.project.id,
            name="Corpus Bridge Dataset",
            source_type="upload",
        ),
        inf_scope.user,
    )
    # Mix payload["document_id"] and stable_key="project-document:<id>" mappings
    dataset_ver = service.create_dataset_version(
        db,
        schemas.DatasetVersionCreate(
            project_id=inf_scope.project.id,
            dataset_id=dataset.id,
            source_revision="bridge-v1",
            source_format="jsonl",
            items=[
                schemas.DatasetItemCreate(
                    stable_key="custom-key-doc1",
                    payload={"document_id": doc1_id, "text": "Doc 1 text"},
                ),
                schemas.DatasetItemCreate(
                    stable_key=f"project-document:{doc2.id}",
                    payload={"text": "Doc 2 text mapped via stable_key"},
                ),
                schemas.DatasetItemCreate(
                    stable_key=f"project-document:{doc3.id}",
                    payload={"document_id": doc3.id, "text": "Doc 3 zero spans"},
                ),
            ],
        ),
        inf_scope.user,
    )

    fb_run = service.create_feedback_run(
        db,
        schemas.FeedbackRunCreate(
            project_id=inf_scope.project.id,
            dataset_version_id=dataset_ver.id,
            task_version_id=task_ver.id,
            producer_type="rule",
            configuration={
                "producer_plugin": "inference_checkpoint_bridge",
                "inference_run_id": inf_scope.run.id,
            },
        ),
        inf_scope.user,
    )
    request_feedback_run_materialization(
        db,
        project_id=inf_scope.project.id,
        feedback_run_id=fb_run.id,
        actor=inf_scope.user,
    )
    completed = execute_feedback_scoring_run(
        db,
        None,
        feedback_run_id=fb_run.id,
    )
    assert completed.status == "completed"
    assert completed.output_feedback_set_version_id is not None

    items_by_key = {
        item.stable_key: item
        for item in db.query(models.DatasetItem)
        .filter(models.DatasetItem.dataset_version_id == dataset_ver.id)
        .all()
    }
    cands_by_item = {
        cand.dataset_item_id: cand
        for cand in db.query(models.FeedbackCandidate)
        .filter(
            models.FeedbackCandidate.feedback_set_version_id
            == completed.output_feedback_set_version_id
        )
        .all()
    }

    c1 = cands_by_item[items_by_key["custom-key-doc1"].id]
    assert c1.explanation["uncertainty"] == pytest.approx(0.85)
    assert c1.explanation["mean_uncertainty"] == pytest.approx(0.55)
    assert c1.explanation["min_block_confidence"] == pytest.approx(0.45)
    assert c1.explanation["min_boundary_confidence"] == pytest.approx(0.40)
    assert c1.explanation["candidate_span_count"] == 2

    c2 = cands_by_item[items_by_key[f"project-document:{doc2.id}"].id]
    assert c2.explanation["uncertainty"] == pytest.approx(0.30)
    assert c2.explanation["mean_uncertainty"] == pytest.approx(0.30)
    assert c2.explanation["min_block_confidence"] == pytest.approx(0.75)
    assert c2.explanation["min_boundary_confidence"] == pytest.approx(0.80)
    assert c2.explanation["candidate_span_count"] == 1

    c3 = cands_by_item[items_by_key[f"project-document:{doc3.id}"].id]
    assert c3.explanation["candidate_span_count"] == 0
    assert c3.explanation["uncertainty"] == pytest.approx(0.0)

    # Reject non-completed InferenceRun
    inf_scope.run.status = "running"
    db.commit()
    unready_fb_run = service.create_feedback_run(
        db,
        schemas.FeedbackRunCreate(
            project_id=inf_scope.project.id,
            dataset_version_id=dataset_ver.id,
            task_version_id=task_ver.id,
            producer_type="rule",
            configuration={
                "producer_plugin": "inference_checkpoint_bridge",
                "inference_run_id": inf_scope.run.id,
            },
        ),
        inf_scope.user,
    )
    with pytest.raises(ValidationError, match="completed"):
        request_feedback_run_materialization(
            db,
            project_id=inf_scope.project.id,
            feedback_run_id=unready_fb_run.id,
            actor=inf_scope.user,
        )

    # Reject cross-project InferenceRun
    other_project = _create_project(client, "other-bridge-project")
    other_task_def = client.post(
        "/api/tasks",
        json={"project_id": other_project["id"], "key": "t", "name": "T"},
    ).json()
    other_task_ver = client.post(
        "/api/tasks/versions",
        json={
            "project_id": other_project["id"],
            "task_definition_id": other_task_def["id"],
            "task_kind": "span_extraction",
        },
    ).json()
    other_ds = _create_dataset(client, other_project["id"], "Other DS", "upload")
    other_dv = client.post(
        f"/api/projects/{other_project['id']}/datasets/{other_ds['id']}/versions/upload",
        data={"source_format": "csv", "stable_key_field": "id"},
        files={"file": ("items.csv", f"id,document_id\na,{doc1_id}\n".encode(), "text/csv")},
    ).json()
    cross_fb = client.post(
        "/api/feedback-runs",
        json={
            "project_id": other_project["id"],
            "dataset_version_id": other_dv["id"],
            "task_version_id": other_task_ver["id"],
            "producer_type": "rule",
            "configuration": {
                "producer_plugin": "inference_checkpoint_bridge",
                "inference_run_id": inf_scope.run.id,
            },
        },
    ).json()
    inf_scope.run.status = "completed"
    db.commit()
    with pytest.raises(NotFoundError):
        request_feedback_run_materialization(
            db,
            project_id=other_project["id"],
            feedback_run_id=cross_fb["id"],
            actor=inf_scope.user,
        )


def _manual_feedback_set(
    client,
    *,
    project_id: int,
    dataset_version_id: int,
    task_version_id: int,
    candidates: list[dict],
) -> dict:
    run_resp = client.post(
        "/api/feedback-runs",
        json={
            "project_id": project_id,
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


def test_multi_source_comparator_across_classification_concept_linking_and_structured_record(
    client,
):
    # 1. Classification 3-source vote disagreement via HTTP materialize route
    cls_ctx = _selection_context(client, "multi-source-cls")
    pid = cls_ctx["project"]["id"]
    dvid = cls_ctx["dataset_version"]["id"]
    tvid = cls_ctx["task_version"]["id"]
    items = cls_ctx["item_by_key"]

    # items: a (3-way agree), b (2-1 split), c (3-way split), d (holdout)
    source_outputs = [
        {"a": "pos", "b": "pos", "c": "pos", "d": "pos"},
        {"a": "pos", "b": "pos", "c": "neg", "d": "pos"},
        {"a": "pos", "b": "neg", "c": "abstain", "d": "neg"},
    ]
    cls_sets = [
        _manual_feedback_set(
            client,
            project_id=pid,
            dataset_version_id=dvid,
            task_version_id=tvid,
            candidates=[
                {"dataset_item_id": items[k]["id"], "output": out[k]}
                for k in ("a", "b", "c", "d")
            ],
        )
        for out in source_outputs
    ]

    ens_run_resp = client.post(
        "/api/feedback-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dvid,
            "task_version_id": tvid,
            "producer_type": "ensemble",
            "configuration": {
                "producer_plugin": "multi_source_comparator",
                "feedback_set_version_ids": [s["id"] for s in cls_sets],
            },
        },
    )
    assert ens_run_resp.status_code == 201, ens_run_resp.text
    mat_resp = client.post(
        f"/api/projects/{pid}/feedback-runs/{ens_run_resp.json()['id']}/materialize"
    )
    assert mat_resp.status_code == 202, mat_resp.text
    assert mat_resp.json()["status"] == "completed"
    ens_set_id = mat_resp.json()["output_feedback_set_version_id"]
    assert ens_set_id is not None

    cls_cands = {
        c["dataset_item_id"]: c
        for c in client.get(
            "/api/feedback-runs/candidates",
            params={"project_id": pid, "feedback_set_version_id": ens_set_id},
        ).json()
    }
    assert cls_cands[items["a"]["id"]]["explanation"]["disagreement_score"] == pytest.approx(0.0)
    assert cls_cands[items["b"]["id"]]["explanation"]["disagreement_score"] == pytest.approx(
        1.0 - 2.0 / 3.0
    )
    assert cls_cands[items["b"]["id"]]["output"] == "pos"
    assert cls_cands[items["c"]["id"]]["explanation"]["disagreement_score"] == pytest.approx(
        1.0 - 1.0 / 3.0
    )
    assert cls_cands[items["c"]["id"]]["explanation"]["source_count"] == 3

    # 2. Concept linking tier_conflict on concept_ids or mapping_relation disagreement
    cl_project = _create_project(client, "multi-source-concept-linking")
    cl_pid = cl_project["id"]
    cl_td = client.post(
        "/api/tasks",
        json={"project_id": cl_pid, "key": "mesh-link", "name": "MeSH Linking"},
    ).json()
    cl_tv = client.post(
        "/api/tasks/versions",
        json={
            "project_id": cl_pid,
            "task_definition_id": cl_td["id"],
            "task_kind": "concept_linking",
            "input_schema": {"type": "object"},
            "output_schema": {"type": "object"},
        },
    ).json()
    cl_ds = _create_dataset(client, cl_pid, "Mentions", "upload")
    cl_dv = client.post(
        f"/api/projects/{cl_pid}/datasets/{cl_ds['id']}/versions/upload",
        data={"source_format": "csv", "stable_key_field": "id"},
        files={"file": ("m.csv", b"id,mention\nm1,htn\nm2,mi\nm3,chf\n", "text/csv")},
    ).json()
    cl_items = {
        row["stable_key"]: row
        for row in client.get(
            "/api/datasets/items",
            params={"project_id": cl_pid, "dataset_version_id": cl_dv["id"]},
        ).json()
    }

    tier1_set = _manual_feedback_set(
        client,
        project_id=cl_pid,
        dataset_version_id=cl_dv["id"],
        task_version_id=cl_tv["id"],
        candidates=[
            {
                "dataset_item_id": cl_items["m1"]["id"],
                "output": {"concept_ids": ["MESH:D006973"], "mapping_relation": "exact"},
            },
            {
                "dataset_item_id": cl_items["m2"]["id"],
                "output": {"concept_ids": ["MESH:D009203"], "mapping_relation": "exact"},
            },
            {
                "dataset_item_id": cl_items["m3"]["id"],
                "output": {"concept_ids": ["MESH:D006333"], "mapping_relation": "exact"},
            },
        ],
    )
    tier2_set = _manual_feedback_set(
        client,
        project_id=cl_pid,
        dataset_version_id=cl_dv["id"],
        task_version_id=cl_tv["id"],
        candidates=[
            {
                # Exact match even with different rationale text -> 0 disagreement, 0 tier_conflict
                "dataset_item_id": cl_items["m1"]["id"],
                "output": {
                    "concept_ids": ["MESH:D006973"],
                    "mapping_relation": "exact",
                    "rationale": "Exact lexical & semantic match",
                },
            },
            {
                # Disagrees on concept_ids -> tier_conflict = 1.0
                "dataset_item_id": cl_items["m2"]["id"],
                "output": {"concept_ids": ["MESH:D054058"], "mapping_relation": "exact"},
            },
            {
                # Same concept_ids but disagrees on mapping_relation -> tier_conflict = 1.0
                "dataset_item_id": cl_items["m3"]["id"],
                "output": {"concept_ids": ["MESH:D006333"], "mapping_relation": "broader"},
            },
        ],
    )
    cl_ens_run = client.post(
        "/api/feedback-runs",
        json={
            "project_id": cl_pid,
            "dataset_version_id": cl_dv["id"],
            "task_version_id": cl_tv["id"],
            "producer_type": "ensemble",
            "configuration": {
                "producer_plugin": "multi_source_comparator",
                "feedback_set_version_ids": [tier1_set["id"], tier2_set["id"]],
            },
        },
    ).json()
    cl_mat = client.post(
        f"/api/projects/{cl_pid}/feedback-runs/{cl_ens_run['id']}/materialize"
    )
    assert cl_mat.status_code == 202, cl_mat.text
    cl_cands = {
        c["dataset_item_id"]: c
        for c in client.get(
            "/api/feedback-runs/candidates",
            params={
                "project_id": cl_pid,
                "feedback_set_version_id": cl_mat.json()["output_feedback_set_version_id"],
            },
        ).json()
    }
    assert cl_cands[cl_items["m1"]["id"]]["explanation"]["disagreement_score"] == pytest.approx(0.0)
    assert cl_cands[cl_items["m1"]["id"]]["explanation"]["tier_conflict"] == pytest.approx(0.0)
    assert cl_cands[cl_items["m2"]["id"]]["explanation"]["disagreement_score"] == pytest.approx(0.5)
    assert cl_cands[cl_items["m2"]["id"]]["explanation"]["tier_conflict"] == pytest.approx(1.0)
    assert cl_cands[cl_items["m3"]["id"]]["explanation"]["disagreement_score"] == pytest.approx(0.5)
    assert cl_cands[cl_items["m3"]["id"]]["explanation"]["tier_conflict"] == pytest.approx(1.0)

    # 3. structured_record field disagreement + record_count_gap omission proxy
    sr_project = _create_project(client, "multi-source-structured-record")
    sr_pid = sr_project["id"]
    sr_td = client.post(
        "/api/tasks",
        json={"project_id": sr_pid, "key": "trial-arms", "name": "Trial Arms"},
    ).json()
    sr_tv = client.post(
        "/api/tasks/versions",
        json={
            "project_id": sr_pid,
            "task_definition_id": sr_td["id"],
            "task_kind": "structured_record",
            "input_schema": {"type": "object"},
            "output_schema": {"type": "array", "items": {"type": "object"}},
        },
    ).json()
    sr_ds = _create_dataset(client, sr_pid, "Papers", "upload")
    sr_dv = client.post(
        f"/api/projects/{sr_pid}/datasets/{sr_ds['id']}/versions/upload",
        data={"source_format": "csv", "stable_key_field": "id"},
        files={"file": ("p.csv", b"id,text\np1,agree\np2,field_diff\np3,omission\n", "text/csv")},
    ).json()
    sr_items = {
        row["stable_key"]: row
        for row in client.get(
            "/api/datasets/items",
            params={"project_id": sr_pid, "dataset_version_id": sr_dv["id"]},
        ).json()
    }

    sr_set_1 = _manual_feedback_set(
        client,
        project_id=sr_pid,
        dataset_version_id=sr_dv["id"],
        task_version_id=sr_tv["id"],
        candidates=[
            {
                "dataset_item_id": sr_items["p1"]["id"],
                "output": [{"arm": "A", "n": 50}, {"arm": "B", "n": 60}],
            },
            {
                "dataset_item_id": sr_items["p2"]["id"],
                "output": [{"arm": "A", "n": 50, "outcome": "CR"}],
            },
            {
                "dataset_item_id": sr_items["p3"]["id"],
                "output": [
                    {"arm": "A", "n": 50},
                    {"arm": "B", "n": 60},
                    {"arm": "C", "n": 55},
                    {"arm": "D", "n": 45},
                ],
            },
        ],
    )
    sr_set_2 = _manual_feedback_set(
        client,
        project_id=sr_pid,
        dataset_version_id=sr_dv["id"],
        task_version_id=sr_tv["id"],
        candidates=[
            {
                # Reordered identical records -> 0 disagreement
                "dataset_item_id": sr_items["p1"]["id"],
                "output": [{"arm": "B", "n": 60}, {"arm": "A", "n": 50}],
            },
            {
                # Same record count (1 vs 1), partial field disagreement ("CR" vs "PR")
                "dataset_item_id": sr_items["p2"]["id"],
                "output": [{"arm": "A", "n": 50, "outcome": "PR"}],
            },
            {
                # Omission gap: 1 of 4 records extracted -> record_count_gap = (4 - 1) / 4 = 0.75
                "dataset_item_id": sr_items["p3"]["id"],
                "output": [{"arm": "A", "n": 50}],
            },
        ],
    )

    sr_ens_run = client.post(
        "/api/feedback-runs",
        json={
            "project_id": sr_pid,
            "dataset_version_id": sr_dv["id"],
            "task_version_id": sr_tv["id"],
            "producer_type": "ensemble",
            "configuration": {
                "producer_plugin": "multi_source_comparator",
                "feedback_set_version_ids": [sr_set_1["id"], sr_set_2["id"]],
            },
        },
    ).json()
    sr_mat = client.post(
        f"/api/projects/{sr_pid}/feedback-runs/{sr_ens_run['id']}/materialize"
    )
    assert sr_mat.status_code == 202, sr_mat.text
    sr_cands = {
        c["dataset_item_id"]: c
        for c in client.get(
            "/api/feedback-runs/candidates",
            params={
                "project_id": sr_pid,
                "feedback_set_version_id": sr_mat.json()["output_feedback_set_version_id"],
            },
        ).json()
    }
    p1_exp = sr_cands[sr_items["p1"]["id"]]["explanation"]
    p2_exp = sr_cands[sr_items["p2"]["id"]]["explanation"]
    p3_exp = sr_cands[sr_items["p3"]["id"]]["explanation"]

    assert p1_exp["disagreement_score"] == pytest.approx(0.0)
    assert p1_exp["record_count_gap"] == pytest.approx(0.0)
    assert 0.0 < p2_exp["disagreement_score"] < 1.0
    assert p2_exp["record_count_gap"] == pytest.approx(0.0)
    assert p3_exp["record_count_gap"] == pytest.approx(0.75)
    assert p3_exp["disagreement_score"] >= 0.75
    assert len(p3_exp["per_source_summary"]) == 2


def test_candidate_topology_and_ambiguity_scorer_concept_linking_and_structured_record(client):
    # 1. Concept linking candidate topology (margin, hierarchy dispersion, new-concept risk)
    cl_proj = _create_project(client, "topology-concept-linking")
    cl_pid = cl_proj["id"]
    cl_td = client.post(
        "/api/tasks",
        json={"project_id": cl_pid, "key": "ontology-link", "name": "Ontology Link"},
    ).json()
    cl_tv = client.post(
        "/api/tasks/versions",
        json={
            "project_id": cl_pid,
            "task_definition_id": cl_td["id"],
            "task_kind": "concept_linking",
            "input_schema": {"type": "object"},
            "output_schema": {"type": "object"},
        },
    ).json()
    cl_ds = _create_dataset(client, cl_pid, "Ontology Mentions", "upload")
    cl_dv = client.post(
        "/api/datasets/versions",
        json={
            "project_id": cl_pid,
            "dataset_id": cl_ds["id"],
            "source_revision": "cl-topo-v1",
            "source_format": "jsonl",
            "items": [
                {
                    "stable_key": "easy_exact",
                    "payload": {
                        "mention": "Type 2 diabetes mellitus",
                        "candidates": [
                            {
                                "concept_id": "MESH:D003924",
                                "score": 0.96,
                                "source_tier": "lexical",
                                "ancestors": ["Root", "Disease", "Endocrine", "Diabetes"],
                            },
                            {
                                "concept_id": "MESH:D003922",
                                "score": 0.10,
                                "source_tier": "lexical",
                                "ancestors": ["Root", "Disease", "Endocrine", "Diabetes"],
                            },
                        ],
                    },
                },
                {
                    "stable_key": "sibling_tie",
                    "payload": {
                        "mention": "Diabetes",
                        "candidates": [
                            {
                                "concept_id": "MESH:D003924",
                                "score": 0.75,
                                "ancestors": ["Root", "Disease", "Endocrine", "Diabetes"],
                            },
                            {
                                "concept_id": "MESH:D003922",
                                "score": 0.73,
                                "ancestors": ["Root", "Disease", "Endocrine", "Diabetes"],
                            },
                            {
                                "concept_id": "MESH:D016640",
                                "score": 0.70,
                                "ancestors": ["Root", "Disease", "Endocrine", "Diabetes"],
                            },
                        ],
                    },
                },
                {
                    "stable_key": "cross_branch_polysemy",
                    "payload": {
                        "mention": "Cold",
                        "candidates": [
                            {
                                "concept_id": "MESH:D003139",
                                "score": 0.75,
                                "ancestors": ["Disease", "Respiratory", "Viral"],
                            },
                            {
                                "concept_id": "MESH:D003080",
                                "score": 0.73,
                                "ancestors": ["Phenomena", "Physical", "Temperature"],
                            },
                            {
                                "concept_id": "MESH:D029424",
                                "score": 0.70,
                                "ancestors": ["Pathology", "Chronic_Airway", "COPD"],
                            },
                        ],
                    },
                },
                {
                    "stable_key": "new_concept_low_coverage",
                    "payload": {
                        "mention": "Novel emerging syndrome XYZ-26",
                        "candidates": [
                            {
                                "concept_id": "MESH:D013581",
                                "score": 0.12,
                                "ancestors": ["Disease", "Syndrome"],
                            },
                            {
                                "concept_id": "MESH:D004194",
                                "score": 0.10,
                                "ancestors": ["Observation", "Misc"],
                            },
                        ],
                    },
                },
            ],
        },
    ).json()

    cl_fb_run = client.post(
        "/api/feedback-runs",
        json={
            "project_id": cl_pid,
            "dataset_version_id": cl_dv["id"],
            "task_version_id": cl_tv["id"],
            "producer_type": "rule",
            "configuration": {
                "producer_plugin": "candidate_topology_and_ambiguity_scorer",
            },
        },
    ).json()
    cl_mat = client.post(
        f"/api/projects/{cl_pid}/feedback-runs/{cl_fb_run['id']}/materialize"
    )
    assert cl_mat.status_code == 202, cl_mat.text
    assert cl_mat.json()["status"] == "completed"
    cl_items = {
        row["stable_key"]: row
        for row in client.get(
            "/api/datasets/items",
            params={"project_id": cl_pid, "dataset_version_id": cl_dv["id"]},
        ).json()
    }
    cl_cands = {
        c["dataset_item_id"]: c
        for c in client.get(
            "/api/feedback-runs/candidates",
            params={
                "project_id": cl_pid,
                "feedback_set_version_id": cl_mat.json()["output_feedback_set_version_id"],
            },
        ).json()
    }

    easy_exp = cl_cands[cl_items["easy_exact"]["id"]]["explanation"]
    sib_exp = cl_cands[cl_items["sibling_tie"]["id"]]["explanation"]
    poly_exp = cl_cands[cl_items["cross_branch_polysemy"]["id"]]["explanation"]
    new_exp = cl_cands[cl_items["new_concept_low_coverage"]["id"]]["explanation"]

    assert easy_exp["top1_top2_margin_uncertainty"] == pytest.approx(0.14)
    assert easy_exp["hierarchy_dispersion"] == pytest.approx(0.0)
    assert easy_exp["low_coverage_new_concept_risk"] == pytest.approx(0.04)

    assert sib_exp["top1_top2_margin_uncertainty"] == pytest.approx(0.98)
    assert sib_exp["hierarchy_dispersion"] == pytest.approx(0.0)

    assert poly_exp["top1_top2_margin_uncertainty"] == pytest.approx(0.98)
    assert poly_exp["hierarchy_dispersion"] == pytest.approx(1.0)
    assert poly_exp["ambiguity_score"] > sib_exp["ambiguity_score"] > easy_exp["ambiguity_score"]

    assert new_exp["low_coverage_new_concept_risk"] == pytest.approx(0.88)
    assert new_exp["ambiguity_score"] > sib_exp["ambiguity_score"]

    # 2. structured_record numeric collision + structural complexity + zero-label selection
    sr_proj = _create_project(client, "topology-structured-record")
    sr_pid = sr_proj["id"]
    sr_td = client.post(
        "/api/tasks",
        json={"project_id": sr_pid, "key": "table-extract", "name": "Table Extract"},
    ).json()
    sr_tv = client.post(
        "/api/tasks/versions",
        json={
            "project_id": sr_pid,
            "task_definition_id": sr_td["id"],
            "task_kind": "structured_record",
            "input_schema": {"type": "object"},
            "output_schema": {"type": "array", "items": {"type": "object"}},
        },
    ).json()
    sr_ds = _create_dataset(client, sr_pid, "Clinical Tables", "upload")
    sr_dv = client.post(
        "/api/datasets/versions",
        json={
            "project_id": sr_pid,
            "dataset_id": sr_ds["id"],
            "source_revision": "sr-topo-v1",
            "source_format": "jsonl",
            "items": [
                {
                    "stable_key": "clean_prose",
                    "payload": {
                        "text": (
                            "Single-cohort trial enrolled 45 patients with 62% "
                            "response at 18 months."
                        )
                    },
                },
                {
                    "stable_key": "colliding_table",
                    "payload": {
                        "text": "Table 2: Efficacy across subgroups*†",
                        "table": {
                            "headers": [
                                "Arm",
                                "Subgroup",
                                "N",
                                "Median PFS (mo)",
                                "HR",
                                "p-value",
                            ],
                            "rows": [
                                ["Arm A", "ITT", "120", "12.4", "0.82", "0.04"],
                                ["Arm B", "ITT", "120", "12.5", "0.83", "0.04"],
                                ["Arm A", "PD-L1+", "60", "12.4", "0.82", "0.03"],
                                ["Arm B", "PD-L1+", "60", "12.5", "0.83", "0.03"],
                            ],
                            "footnotes": [
                                "* Stratified Cox model",
                                "† Censored at data cutoff",
                                "‡ Per blinded independent central review",
                            ],
                        },
                    },
                },
                {
                    "stable_key": "holdout_table",
                    "payload": {"text": "Holdout 10 10"},
                },
            ],
        },
    ).json()
    sr_items = {
        row["stable_key"]: row
        for row in client.get(
            "/api/datasets/items",
            params={"project_id": sr_pid, "dataset_version_id": sr_dv["id"]},
        ).json()
    }
    sr_split = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": sr_pid,
            "dataset_version_id": sr_dv["id"],
            "name": "sr-split",
            "strategy": "explicit",
            "assignments": {
                "clean_prose": "pool",
                "colliding_table": "pool",
                "holdout_table": "test",
            },
            "protected_splits": ["test"],
        },
    ).json()

    sr_fb_run = client.post(
        "/api/feedback-runs",
        json={
            "project_id": sr_pid,
            "dataset_version_id": sr_dv["id"],
            "task_version_id": sr_tv["id"],
            "producer_type": "rule",
            "configuration": {
                "producer_plugin": "candidate_topology_and_ambiguity_scorer",
            },
        },
    ).json()
    sr_mat = client.post(
        f"/api/projects/{sr_pid}/feedback-runs/{sr_fb_run['id']}/materialize"
    )
    assert sr_mat.status_code == 202, sr_mat.text
    sr_cands = {
        c["dataset_item_id"]: c
        for c in client.get(
            "/api/feedback-runs/candidates",
            params={
                "project_id": sr_pid,
                "feedback_set_version_id": sr_mat.json()["output_feedback_set_version_id"],
            },
        ).json()
    }
    clean_exp = sr_cands[sr_items["clean_prose"]["id"]]["explanation"]
    table_exp = sr_cands[sr_items["colliding_table"]["id"]]["explanation"]

    assert clean_exp["numeric_collision_score"] == pytest.approx(0.0)
    assert table_exp["numeric_collision_score"] > 0.8
    assert table_exp["structural_complexity_score"] > clean_exp["structural_complexity_score"]
    assert table_exp["weak_alignment_ambiguity"] > clean_exp["weak_alignment_ambiguity"]

    # Zero-label on-the-fly producer invocation via SelectionRun without feedback_set_version_id
    zero_label_sel = client.post(
        "/api/selection-runs",
        json={
            "project_id": sr_pid,
            "dataset_version_id": sr_dv["id"],
            "task_version_id": sr_tv["id"],
            "split_map_id": sr_split["id"],
            "strategy": "hybrid_multi_signal",
            "parameters": {
                "signal_producers": ["candidate_topology_and_ambiguity_scorer"],
                "components": [
                    {"signal": "numeric_collision_score", "weight": 0.6},
                    {"signal": "structural_complexity_score", "weight": 0.4},
                ],
                "limit": 2,
            },
        },
    )
    assert zero_label_sel.status_code == 201, zero_label_sel.text
    zero_mat = client.post(
        f"/api/projects/{sr_pid}/selection-runs/{zero_label_sel.json()['id']}/materialize"
    )
    assert zero_mat.status_code == 201, zero_mat.text
    ranked_ids = [entry["dataset_item_id"] for entry in zero_mat.json()["items"]]
    assert ranked_ids == [
        sr_items["colliding_table"]["id"],
        sr_items["clean_prose"]["id"],
    ]


def test_hybrid_multi_signal_n_component_ranking_audit_breakdown_and_validation(client):
    context = _selection_context(client, "hybrid-multi-signal-3comp")
    pid = context["project"]["id"]
    dvid = context["dataset_version"]["id"]
    tvid = context["task_version"]["id"]
    split_id = context["split_map"]["id"]
    items = context["item_by_key"]

    # Eligible items in _selection_context are "a", "b", "c" ("d" is protected "test").
    # Centroid of embeddings ([0, 0], [0, 0], [6, 0]) is (2, 0):
    # distances: a -> 2.0, b -> 2.0, c -> 4.0 => normalized embedding_diversity: a=0, b=0, c=1.
    # confidence_complement from score:
    # a: 0.9 -> 0.1 (norm 0.0), b: 0.1 -> 0.9 (norm 1.0), c: 0.5 -> 0.5 (norm 0.5).
    # record_count_gap:
    # a: 0.8 (norm 1.0), b: 0.0 (norm 0.0), c: 0.4 (norm 0.5).
    # Weights: confidence_complement=2.0 (0.5), record_count_gap=1.0 (0.25), diversity=1.0 (0.25)
    # Combined scores:
    # a: 0.50*0.0 + 0.25*1.0 + 0.25*0.0 = 0.25
    # b: 0.50*1.0 + 0.25*0.0 + 0.25*0.0 = 0.50
    # c: 0.50*0.5 + 0.25*0.5 + 0.25*1.0 = 0.625  => Rank order: c (0.625), b (0.50), a (0.25)
    fb_set = _manual_feedback_set(
        client,
        project_id=pid,
        dataset_version_id=dvid,
        task_version_id=tvid,
        candidates=[
            {
                "dataset_item_id": items["a"]["id"],
                "output": "pos",
                "score": 0.9,
                "explanation": {"record_count_gap": 0.8, "embedding": [0.0, 0.0]},
            },
            {
                "dataset_item_id": items["b"]["id"],
                "output": "pos",
                "score": 0.1,
                "explanation": {"record_count_gap": 0.0, "embedding": [0.0, 0.0]},
            },
            {
                "dataset_item_id": items["c"]["id"],
                "output": "neg",
                "score": 0.5,
                "explanation": {"record_count_gap": 0.4, "embedding": [6.0, 0.0]},
            },
        ],
    )

    sel_run = client.post(
        "/api/selection-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dvid,
            "task_version_id": tvid,
            "feedback_set_version_id": fb_set["id"],
            "split_map_id": split_id,
            "strategy": "hybrid_multi_signal",
            "parameters": {
                "components": [
                    {"signal": "confidence_complement", "weight": 2.0},
                    {"signal": "record_count_gap", "weight": 1.0},
                    {"signal": "embedding_diversity", "weight": 1.0},
                ],
                "limit": 3,
            },
        },
    )
    assert sel_run.status_code == 201, sel_run.text
    mat = client.post(f"/api/projects/{pid}/selection-runs/{sel_run.json()['id']}/materialize")
    assert mat.status_code == 201, mat.text
    selected = mat.json()["items"]

    assert [row["dataset_item_id"] for row in selected] == [
        items["c"]["id"],
        items["b"]["id"],
        items["a"]["id"],
    ]
    assert [row["score"] for row in selected] == pytest.approx([0.625, 0.50, 0.25])

    top_reason = selected[0]["reason"]
    assert top_reason["strategy"] == "hybrid_multi_signal"
    assert top_reason["score_formula"] == "weighted_min_max_normalized_sum"
    comps = top_reason["components"]
    assert set(comps) == {"confidence_complement", "record_count_gap", "embedding_diversity"}
    assert comps["confidence_complement"]["normalized_weight"] == pytest.approx(0.50)
    assert comps["confidence_complement"]["normalized_score"] == pytest.approx(0.50)
    assert comps["record_count_gap"]["normalized_weight"] == pytest.approx(0.25)
    assert comps["record_count_gap"]["normalized_score"] == pytest.approx(0.50)
    assert comps["embedding_diversity"]["normalized_weight"] == pytest.approx(0.25)
    assert comps["embedding_diversity"]["normalized_score"] == pytest.approx(1.00)

    # Reject non-positive weights or empty components
    for bad_components in (
        [],
        [{"signal": "record_count_gap", "weight": 0.0}],
        [{"signal": "record_count_gap", "weight": -1.0}],
        [{"signal": "missing_signal", "weight": 1.0}],
    ):
        bad_run = client.post(
            "/api/selection-runs",
            json={
                "project_id": pid,
                "dataset_version_id": dvid,
                "task_version_id": tvid,
                "feedback_set_version_id": fb_set["id"],
                "split_map_id": split_id,
                "strategy": "hybrid_multi_signal",
                "parameters": {"components": bad_components, "limit": 2},
            },
        )
        assert bad_run.status_code == 201, bad_run.text
        bad_mat = client.post(
            f"/api/projects/{pid}/selection-runs/{bad_run.json()['id']}/materialize"
        )
        assert bad_mat.status_code == 422, bad_mat.text


def test_producer_cycle_integration_and_edge_case_validations(client):
    # 1. Cycle-linked rule + ensemble server-materialized runs & manual overwrite guard
    proj = _create_project(client, "cycle-linked-producers")
    pid = proj["id"]
    td = client.post(
        "/api/tasks",
        json={"project_id": pid, "key": "cl-cycle", "name": "CL Cycle"},
    ).json()
    tv = client.post(
        "/api/tasks/versions",
        json={
            "project_id": pid,
            "task_definition_id": td["id"],
            "task_kind": "concept_linking",
            "input_schema": {"type": "object"},
            "output_schema": {"type": "object"},
        },
    ).json()
    ds = _create_dataset(client, pid, "Cycle Mentions", "upload")
    dv = client.post(
        "/api/datasets/versions",
        json={
            "project_id": pid,
            "dataset_id": ds["id"],
            "source_revision": "cycle-cl-v1",
            "source_format": "jsonl",
            "items": [
                {
                    "stable_key": "empty_cands",
                    "payload": {"mention": "Brand new entity", "candidates": []},
                },
                {
                    "stable_key": "single_cand",
                    "payload": {
                        "mention": "Aspirin",
                        "candidates": [{"concept_id": "MESH:D001241", "score": 0.90}],
                    },
                },
            ],
        },
    ).json()

    cycle = client.post(
        "/api/cycles",
        json={
            "project_id": pid,
            "name": "Zero-label & ensemble cycle",
            "task_version_id": tv["id"],
            "source_dataset_version_id": dv["id"],
            "feedback_sources": [
                {"producer_type": "rule", "name": "Topology Scorer"},
                {"producer_type": "ensemble", "name": "Comparator"},
            ],
        },
    )
    assert cycle.status_code == 201, cycle.text
    cycle_id = cycle.json()["id"]

    # Reject unknown producer_plugin immediately at FeedbackRun creation
    unknown_plugin_resp = client.post(
        "/api/feedback-runs",
        json={
            "project_id": pid,
            "cycle_id": cycle_id,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "producer_type": "rule",
            "configuration": {"producer_plugin": "nonexistent_producer"},
        },
    )
    assert unknown_plugin_resp.status_code == 422

    topo_run = client.post(
        "/api/feedback-runs",
        json={
            "project_id": pid,
            "cycle_id": cycle_id,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "producer_type": "rule",
            "configuration": {"producer_plugin": "candidate_topology_and_ambiguity_scorer"},
        },
    )
    assert topo_run.status_code == 201, topo_run.text

    # Reject manual feedback-set upload against a producer_plugin server-materialized run
    manual_attempt = client.post(
        "/api/feedback-runs/sets",
        json={
            "project_id": pid,
            "feedback_run_id": topo_run.json()["id"],
            "candidates": [],
        },
    )
    assert manual_attempt.status_code == 409

    topo_mat = client.post(
        f"/api/projects/{pid}/feedback-runs/{topo_run.json()['id']}/materialize"
    )
    assert topo_mat.status_code == 202, topo_mat.text
    assert topo_mat.json()["status"] == "completed"
    topo_set_id = topo_mat.json()["output_feedback_set_version_id"]

    cands = client.get(
        "/api/feedback-runs/candidates",
        params={"project_id": pid, "feedback_set_version_id": topo_set_id},
    ).json()
    items_by_key = {
        row["stable_key"]: row
        for row in client.get(
            "/api/datasets/items",
            params={"project_id": pid, "dataset_version_id": dv["id"]},
        ).json()
    }
    cands_by_item = {c["dataset_item_id"]: c for c in cands}

    empty_cand = cands_by_item[items_by_key["empty_cands"]["id"]]
    assert empty_cand["output"] == {
        "concept_ids": [],
        "mapping_relation": "unmapped_new_concept",
    }
    assert empty_cand["explanation"]["low_coverage_new_concept_risk"] == pytest.approx(1.0)
    assert empty_cand["explanation"]["ambiguity_score"] == pytest.approx(1.0)

    # Reject multi_source_comparator with < 2 feedback_set_version_ids
    bad_ens = client.post(
        "/api/feedback-runs",
        json={
            "project_id": pid,
            "cycle_id": cycle_id,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "producer_type": "ensemble",
            "configuration": {
                "producer_plugin": "multi_source_comparator",
                "feedback_set_version_ids": [topo_set_id],
            },
        },
    )
    assert bad_ens.status_code == 201, bad_ens.text
    bad_ens_mat = client.post(
        f"/api/projects/{pid}/feedback-runs/{bad_ens.json()['id']}/materialize"
    )
    assert bad_ens_mat.status_code == 422


def test_celery_worker_fresh_process_registers_models_without_importing_main(tmp_path):
    db_file = tmp_path / "worker-mapper-check.db"
    script = f"""
import sys
import al_medlit.celery_app  # noqa: F401
assert "al_medlit.main" not in sys.modules

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from al_medlit.core.database import Base, register_models
from al_medlit.workflow.services.feedback_scoring import (
    execute_feedback_scoring_run,
    request_feedback_run_materialization,
)

# First create schema in a setup helper subprocess or inspect mapper failure directly:
# Without register_models() in execute_feedback_scoring_run, querying InferenceRun fails
# when only celery_app + workflow.services.feedback_scoring were imported!
engine = create_engine("sqlite:///{db_file}")
with engine.connect() as conn:
    pass
from sqlalchemy.orm import Session
with Session(engine) as session:
    try:
        execute_feedback_scoring_run(session, None, feedback_run_id=99999)
    except Exception as exc:
        # Must fail with NotFoundError (or clean SQL table check after mapper config),
        # NEVER sqlalchemy.exc.InvalidRequestError mapper failure!
        if "InvalidRequestError" in type(exc).__name__ or "failed to locate a name" in str(exc):
            raise
"""
    # Even stronger: populate a real SQLite file first, then run execute_feedback_scoring_run
    # in a brand-new Python process that ONLY imports al_medlit.celery_app and feedback_scoring!
    setup_script = f"""
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from al_medlit.core.database import Base, register_models
from al_medlit.workflow import models, schemas, service
from al_medlit.workflow.services.feedback_scoring import request_feedback_run_materialization
from tests.test_inference_candidate_queries import _inference_scope

register_models()
engine = create_engine("sqlite:///{db_file}")
Base.metadata.create_all(bind=engine)
with Session(engine) as db:
    scope = _inference_scope(db, run_status="succeeded")
    doc_id = scope.sentences[0].structure_version.document_id
    td = service.create_task_definition(
        db,
        schemas.TaskDefinitionCreate(project_id=scope.project.id, key="t", name="T"),
        scope.user,
    )
    tv = service.create_task_version(
        db,
        schemas.TaskVersionCreate(
            project_id=scope.project.id,
            task_definition_id=td.id,
            task_kind="span_extraction",
        ),
        scope.user,
    )
    ds = service.create_dataset(
        db,
        schemas.DatasetCreate(project_id=scope.project.id, name="DS", source_type="upload"),
        scope.user,
    )
    dv = service.create_dataset_version(
        db,
        schemas.DatasetVersionCreate(
            project_id=scope.project.id,
            dataset_id=ds.id,
            source_revision="v1",
            source_format="jsonl",
            items=[
                schemas.DatasetItemCreate(
                    stable_key=f"project-document:{{doc_id}}",
                    payload={{"document_id": doc_id, "text": "alpha"}},
                )
            ],
        ),
        scope.user,
    )
    fb_run = service.create_feedback_run(
        db,
        schemas.FeedbackRunCreate(
            project_id=scope.project.id,
            dataset_version_id=dv.id,
            task_version_id=tv.id,
            producer_type="rule",
            configuration={{
                "producer_plugin": "inference_checkpoint_bridge",
                "inference_run_id": scope.run.id,
            }},
        ),
        scope.user,
    )
    request_feedback_run_materialization(
        db,
        project_id=scope.project.id,
        feedback_run_id=fb_run.id,
        actor=scope.user,
    )
    print(fb_run.id)
"""
    setup_proc = subprocess.run(
        [sys.executable, "-c", setup_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert setup_proc.returncode == 0, setup_proc.stderr or setup_proc.stdout
    fb_run_id = int(setup_proc.stdout.strip().splitlines()[-1])

    worker_script = f"""
import sys
import al_medlit.celery_app  # noqa: F401
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from al_medlit.workflow.services.feedback_scoring import execute_feedback_scoring_run

assert "al_medlit.main" not in sys.modules
engine = create_engine("sqlite:///{db_file}")
with Session(engine) as db:
    completed = execute_feedback_scoring_run(db, None, feedback_run_id={fb_run_id})
    assert completed.status == "completed", completed.failure_reason
    assert completed.output_feedback_set_version_id is not None
assert "al_medlit.main" not in sys.modules
"""
    del script
    worker_proc = subprocess.run(
        [sys.executable, "-c", worker_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert worker_proc.returncode == 0, worker_proc.stderr or worker_proc.stdout


def test_producers_reject_non_finite_and_malformed_inputs():
    from types import SimpleNamespace

    from al_medlit.workflow.acquisition.producers import (
        SklearnProbaScorerPlugin,
        _aggregate_inference_predictions,
        _compare_source_candidates,
        _score_concept_linking_topology,
        compute_probability_uncertainties,
    )

    # 1. _aggregate_inference_predictions rejects NaN/inf/bool/out-of-range fields
    for bad_pred in (
        SimpleNamespace(
            id=1,
            target_version_id=1,
            start_char=0,
            end_char=5,
            start_sentence_ordinal=0,
            end_sentence_ordinal=0,
            block_confidence=0.8,
            boundary_confidence={"start": 0.9, "end": 0.8},
            uncertainty=float("nan"),
        ),
        SimpleNamespace(
            id=1,
            target_version_id=1,
            start_char=0,
            end_char=5,
            start_sentence_ordinal=0,
            end_sentence_ordinal=0,
            block_confidence=1.2,
            boundary_confidence={"start": 0.9, "end": 0.8},
            uncertainty=0.2,
        ),
        SimpleNamespace(
            id=1,
            target_version_id=1,
            start_char=0,
            end_char=5,
            start_sentence_ordinal=0,
            end_sentence_ordinal=0,
            block_confidence=0.8,
            boundary_confidence={"start": float("inf"), "end": 0.8},
            uncertainty=0.2,
        ),
        SimpleNamespace(
            id=1,
            target_version_id=1,
            start_char=0,
            end_char=5,
            start_sentence_ordinal=0,
            end_sentence_ordinal=0,
            block_confidence=0.8,
            boundary_confidence={"start": True, "end": 0.8},
            uncertainty=0.2,
        ),
    ):
        with pytest.raises(ValidationError):
            _aggregate_inference_predictions(
                [bad_pred],
                inference_run_id=1,
                checkpoint_id=1,
                document_id=1,
            )

    # 2. _score_concept_linking_topology rejects malformed candidates & non-finite scores
    for bad_payload in (
        {"candidates": "not-a-list"},
        {"candidates": ["not-a-dict"]},
        {"candidates": [{"concept_id": "", "score": 0.5}]},
        {"candidates": [{"concept_id": "MESH:D1", "score": float("nan")}]},
        {"candidates": [{"concept_id": "MESH:D1", "score": True}]},
        {"candidates": [{"concept_id": "MESH:D1", "score": 1.5}]},
    ):
        with pytest.raises(ValidationError):
            _score_concept_linking_topology(bad_payload)

    # 3. compute_probability_uncertainties & SklearnProbaScorerPlugin.produce
    for bad_probs in (
        [0.5, float("nan")],
        [0.3, 0.3],
        [-0.1, 1.1],
        [True, False],
    ):
        with pytest.raises(ValidationError):
            compute_probability_uncertainties(bad_probs)

    scorer = SklearnProbaScorerPlugin()
    bad_cand = models.FeedbackCandidate(
        id=1,
        project_id=1,
        feedback_set_version_id=1,
        dataset_item_id=10,
        candidate_key="primary",
        output="pos",
        score=0.5,
        explanation={"class_probabilities": [{"label": "a", "probability": "bad"}]},
        content_hash="a" * 64,
    )
    bad_ctx = UtilityContext(
        db=None,  # type: ignore[arg-type]
        run=SimpleNamespace(project_id=1),  # type: ignore[arg-type]
        eligible_items=[],
        candidates=[bad_cand],
        parameters={},
    )
    with pytest.raises(ValidationError):
        scorer.produce(bad_ctx)

    # Multi-candidate determinism: order of candidates does not change produced uncertainty
    low_u = models.FeedbackCandidate(
        id=1,
        project_id=1,
        feedback_set_version_id=1,
        dataset_item_id=10,
        candidate_key="alt",
        output="a",
        score=0.9,
        explanation={
            "class_probabilities": [
                {"label": "a", "probability": 0.9},
                {"label": "b", "probability": 0.1},
            ]
        },
        content_hash="1" * 64,
    )
    high_u = models.FeedbackCandidate(
        id=2,
        project_id=1,
        feedback_set_version_id=1,
        dataset_item_id=10,
        candidate_key="primary",
        output="a",
        score=0.5,
        explanation={
            "class_probabilities": [
                {"label": "a", "probability": 0.5},
                {"label": "b", "probability": 0.5},
            ]
        },
        content_hash="2" * 64,
    )
    res_ab = scorer.produce(
        UtilityContext(
            db=None,  # type: ignore[arg-type]
            run=SimpleNamespace(project_id=1),  # type: ignore[arg-type]
            eligible_items=[],
            candidates=[low_u, high_u],
            parameters={},
        )
    )
    res_ba = scorer.produce(
        UtilityContext(
            db=None,  # type: ignore[arg-type]
            run=SimpleNamespace(project_id=1),  # type: ignore[arg-type]
            eligible_items=[],
            candidates=[high_u, low_u],
            parameters={},
        )
    )
    assert res_ab[10]["uncertainty"] == res_ba[10]["uncertainty"] == pytest.approx(0.5)

    # 4. _compare_source_candidates rejects NaN/inf in score or nested output
    sr_task = SimpleNamespace(task_kind="structured_record", annotation_ui={})
    fsv1 = SimpleNamespace(id=1)
    fsv2 = SimpleNamespace(id=2)
    with pytest.raises(ValidationError):
        _compare_source_candidates(
            sr_task,  # type: ignore[arg-type]
            [
                (
                    fsv1,  # type: ignore[arg-type]
                    SimpleNamespace(
                        id=1,
                        candidate_key="primary",
                        score=float("nan"),
                        output=[{"v": 1}],
                    ),  # type: ignore[arg-type]
                ),
                (
                    fsv2,  # type: ignore[arg-type]
                    SimpleNamespace(
                        id=2,
                        candidate_key="primary",
                        score=0.8,
                        output=[{"v": 1}],
                    ),  # type: ignore[arg-type]
                ),
            ],
        )
    with pytest.raises(ValidationError):
        _compare_source_candidates(
            sr_task,  # type: ignore[arg-type]
            [
                (
                    fsv1,  # type: ignore[arg-type]
                    SimpleNamespace(
                        id=1,
                        candidate_key="primary",
                        score=0.8,
                        output=[{"v": float("inf")}],
                    ),  # type: ignore[arg-type]
                ),
                (
                    fsv2,  # type: ignore[arg-type]
                    SimpleNamespace(
                        id=2,
                        candidate_key="primary",
                        score=0.8,
                        output=[{"v": 1.0}],
                    ),  # type: ignore[arg-type]
                ),
            ],
        )


def test_inference_checkpoint_bridge_rejects_nonexistent_or_unindexed_documents(db):
    from al_medlit.project.models import Project

    inf_scope = _inference_scope(db, run_status="succeeded")
    other_project = Project(
        workspace_id=inf_scope.project.workspace_id,
        name="Cross-project doc owner",
        annotation_schema={},
        settings={},
    )
    db.add(other_project)
    db.flush()
    cross_project_doc = corpus_service.create_document(
        db,
        DocumentCreate(
            project_id=other_project.id,
            text="Document owned by another project.",
        ),
    )
    unindexed_doc = corpus_service.create_document(
        db,
        DocumentCreate(
            project_id=inf_scope.project.id,
            text="Same-project document NOT included in corpus snapshot.",
        ),
    )
    td = service.create_task_definition(
        db,
        schemas.TaskDefinitionCreate(
            project_id=inf_scope.project.id,
            key="bridge-tenancy-guard",
            name="Bridge Tenancy Guard",
        ),
        inf_scope.user,
    )
    tv = service.create_task_version(
        db,
        schemas.TaskVersionCreate(
            project_id=inf_scope.project.id,
            task_definition_id=td.id,
            task_kind="span_extraction",
        ),
        inf_scope.user,
    )
    ds = service.create_dataset(
        db,
        schemas.DatasetCreate(
            project_id=inf_scope.project.id,
            name="Bridge Guard DS",
            source_type="upload",
        ),
        inf_scope.user,
    )
    bridge_plugin = signal_producers.get("inference_checkpoint_bridge")

    for idx, bad_doc_id in enumerate(
        (999999, cross_project_doc.id, unindexed_doc.id),
        start=1,
    ):
        dv = service.create_dataset_version(
            db,
            schemas.DatasetVersionCreate(
                project_id=inf_scope.project.id,
                dataset_id=ds.id,
                source_revision=f"bad-doc-{idx}",
                source_format="jsonl",
                items=[
                    schemas.DatasetItemCreate(
                        stable_key=f"project-document:{bad_doc_id}",
                        payload={"document_id": bad_doc_id, "text": "x"},
                    )
                ],
            ),
            inf_scope.user,
        )
        item = (
            db.query(models.DatasetItem)
            .filter(models.DatasetItem.dataset_version_id == dv.id)
            .one()
        )
        fake_sel_run = models.SelectionRun(
            project_id=inf_scope.project.id,
            dataset_version_id=dv.id,
            task_version_id=tv.id,
            strategy="uncertainty",
            parameters={"inference_run_id": inf_scope.run.id},
            seed=1,
        )
        with pytest.raises(ValidationError, match="document"):
            bridge_plugin.produce(
                UtilityContext(
                    db=db,
                    run=fake_sel_run,
                    eligible_items=[item],
                    candidates=[],
                    parameters={"inference_run_id": inf_scope.run.id},
                )
            )

        fb_run = service.create_feedback_run(
            db,
            schemas.FeedbackRunCreate(
                project_id=inf_scope.project.id,
                dataset_version_id=dv.id,
                task_version_id=tv.id,
                producer_type="rule",
                configuration={
                    "producer_plugin": "inference_checkpoint_bridge",
                    "inference_run_id": inf_scope.run.id,
                },
            ),
            inf_scope.user,
        )
        request_feedback_run_materialization(
            db,
            project_id=inf_scope.project.id,
            feedback_run_id=fb_run.id,
            actor=inf_scope.user,
        )
        with pytest.raises(ValidationError, match="document"):
            execute_feedback_scoring_run(db, None, feedback_run_id=fb_run.id)


def test_eager_materialize_returns_202_failed_run_and_skips_storage_for_db_producers(
    client, monkeypatch
):
    import al_medlit.core.storage as core_storage
    import al_medlit.workflow.routes.learning as learning_routes

    def _forbid_storage():
        raise AssertionError("Object storage must not be dialed for DB-only producers")

    monkeypatch.setattr(core_storage, "get_object_storage", _forbid_storage)
    monkeypatch.setattr(learning_routes, "get_object_storage", _forbid_storage)
    client._client.app.dependency_overrides[core_storage.get_object_storage] = _forbid_storage

    proj = _create_project(client, "eager-failed-202-parity")
    pid = proj["id"]
    td = client.post(
        "/api/tasks",
        json={"project_id": pid, "key": "cl-eager-err", "name": "CL Eager Err"},
    ).json()
    tv = client.post(
        "/api/tasks/versions",
        json={
            "project_id": pid,
            "task_definition_id": td["id"],
            "task_kind": "concept_linking",
            "input_schema": {"type": "object"},
            "output_schema": {"type": "object"},
        },
    ).json()
    ds = _create_dataset(client, pid, "Malformed Candidates DS", "upload")
    dv = client.post(
        "/api/datasets/versions",
        json={
            "project_id": pid,
            "dataset_id": ds["id"],
            "source_revision": "malformed-v1",
            "source_format": "jsonl",
            "items": [
                {
                    "stable_key": "bad_item",
                    "payload": {"mention": "Bad", "candidates": "not-a-list"},
                }
            ],
        },
    ).json()

    fb_run = client.post(
        "/api/feedback-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "producer_type": "rule",
            "configuration": {"producer_plugin": "candidate_topology_and_ambiguity_scorer"},
        },
    )
    assert fb_run.status_code == 201, fb_run.text
    mat_resp = client.post(
        f"/api/projects/{pid}/feedback-runs/{fb_run.json()['id']}/materialize"
    )
    assert mat_resp.status_code == 202, mat_resp.text
    body = mat_resp.json()
    assert body["status"] == "failed"
    assert body["failure_code"] == "ValidationError"
    assert "candidates" in (body["failure_reason"] or "")
    assert body["completed_at"] is not None


def test_on_the_fly_only_signal_producer_is_rejected_for_feedback_run_materialization(
    client, db
):
    @dataclass(frozen=True)
    class OnTheFlyOnlyProducer:
        key: str = "test_on_the_fly_only_producer"
        descriptor: PluginDescriptor = PluginDescriptor(
            key="test_on_the_fly_only_producer",
            kind="signal_producer",
            label="On-The-Fly Only Producer",
            description="Implements produce() only without FeedbackRun server hooks.",
        )

        def produce(self, context: UtilityContext) -> dict[int, dict[str, Any]]:
            return {item.id: {"custom_signal": 0.5} for item in context.eligible_items}

    signal_producers.register(OnTheFlyOnlyProducer(), replace=True)
    try:
        ctx = _selection_context(client, "on-the-fly-only-guard")
        pid = ctx["project"]["id"]
        dvid = ctx["dataset_version"]["id"]
        tvid = ctx["task_version"]["id"]

        # Works cleanly as an on-the-fly SelectionRun signal producer
        sel_resp = client.post(
            "/api/selection-runs",
            json={
                "project_id": pid,
                "dataset_version_id": dvid,
                "task_version_id": tvid,
                "split_map_id": ctx["split_map"]["id"],
                "strategy": "hybrid_multi_signal",
                "parameters": {
                    "signal_producers": ["test_on_the_fly_only_producer"],
                    "components": [{"signal": "custom_signal", "weight": 1.0}],
                    "limit": 2,
                },
            },
        )
        assert sel_resp.status_code == 201, sel_resp.text
        sel_mat = client.post(
            f"/api/projects/{pid}/selection-runs/{sel_resp.json()['id']}/materialize"
        )
        assert sel_mat.status_code == 201, sel_mat.text

        # Rejected cleanly with 422 ValidationError (not 500 AttributeError) on FeedbackRun
        fb_resp = client.post(
            "/api/feedback-runs",
            json={
                "project_id": pid,
                "dataset_version_id": dvid,
                "task_version_id": tvid,
                "producer_type": "rule",
                "configuration": {"producer_plugin": "test_on_the_fly_only_producer"},
            },
        )
        assert fb_resp.status_code == 422, fb_resp.text

        # Also guard direct DB-persisted FeedbackRun in request_feedback_run_materialization
        raw_run = models.FeedbackRun(
            project_id=pid,
            dataset_version_id=dvid,
            task_version_id=tvid,
            producer_type="rule",
            configuration={"producer_plugin": "test_on_the_fly_only_producer"},
            data_egress_policy={},
            status="planned",
        )
        db.add(raw_run)
        db.commit()
        db.refresh(raw_run)
        with pytest.raises(ValidationError, match="on-the-fly"):
            request_feedback_run_materialization(
                db,
                project_id=pid,
                feedback_run_id=raw_run.id,
                actor=None,
            )
    finally:
        signal_producers.unregister("test_on_the_fly_only_producer")


def test_candidate_topology_and_ambiguity_scorer_handles_generic_candidates_on_structured_record(
    client,
):
    proj = _create_project(client, "sr-generic-candidates-guard")
    pid = proj["id"]
    td = client.post(
        "/api/tasks",
        json={"project_id": pid, "key": "sr-gen-cands", "name": "SR Generic Candidates"},
    ).json()
    tv = client.post(
        "/api/tasks/versions",
        json={
            "project_id": pid,
            "task_definition_id": td["id"],
            "task_kind": "structured_record",
            "input_schema": {"type": "object"},
            "output_schema": {"type": "array", "items": {"type": "object"}},
        },
    ).json()
    ds = _create_dataset(client, pid, "SR Generic Candidates DS", "upload")
    dv = client.post(
        "/api/datasets/versions",
        json={
            "project_id": pid,
            "dataset_id": ds["id"],
            "source_revision": "sr-gen-v1",
            "source_format": "jsonl",
            "items": [
                {
                    "stable_key": "generic_spans",
                    "payload": {
                        "text": "Dose 10 mg twice daily (10 mg)",
                        "candidates": [{"span": "10 mg"}, {"span": "twice daily"}],
                    },
                },
                {
                    "stable_key": "empty_candidates",
                    "payload": {
                        "text": "Single regimen 25 mg daily",
                        "candidates": [],
                    },
                },
                {
                    "stable_key": "concept_candidates",
                    "payload": {
                        "text": "Single regimen 50 mg daily",
                        "candidates": [
                            {"concept_id": "MESH:D001241", "score": 0.85},
                            {"concept_id": "MESH:D000806", "score": 0.80},
                        ],
                    },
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
            "name": "sr-gen-split",
            "strategy": "explicit",
            "assignments": {
                "generic_spans": "pool",
                "empty_candidates": "pool",
                "concept_candidates": "pool",
            },
            "protected_splits": ["test"],
        },
    ).json()

    # 1. Server-side FeedbackRun materialization succeeds without ValidationError
    fb_run = client.post(
        "/api/feedback-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "producer_type": "rule",
            "configuration": {"producer_plugin": "candidate_topology_and_ambiguity_scorer"},
        },
    )
    assert fb_run.status_code == 201, fb_run.text
    mat_resp = client.post(
        f"/api/projects/{pid}/feedback-runs/{fb_run.json()['id']}/materialize"
    )
    assert mat_resp.status_code == 202, mat_resp.text
    assert mat_resp.json()["status"] == "completed", mat_resp.json()
    fsv_id = mat_resp.json()["output_feedback_set_version_id"]
    cands_by_item = {
        c["dataset_item_id"]: c
        for c in client.get(
            "/api/feedback-runs/candidates",
            params={"project_id": pid, "feedback_set_version_id": fsv_id},
        ).json()
    }

    generic_exp = cands_by_item[items["generic_spans"]["id"]]["explanation"]
    assert generic_exp["numeric_collision_score"] > 0.0
    assert "top1_top2_margin_uncertainty" not in generic_exp

    empty_exp = cands_by_item[items["empty_candidates"]["id"]]["explanation"]
    assert "top1_top2_margin_uncertainty" not in empty_exp

    concept_exp = cands_by_item[items["concept_candidates"]["id"]]["explanation"]
    assert concept_exp["top1_top2_margin_uncertainty"] == pytest.approx(0.95)

    # 2. On-the-fly SelectionRun produce() also succeeds cleanly
    sel_run = client.post(
        "/api/selection-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "split_map_id": split_map["id"],
            "strategy": "hybrid_multi_signal",
            "parameters": {
                "signal_producers": ["candidate_topology_and_ambiguity_scorer"],
                "components": [{"signal": "weak_alignment_ambiguity", "weight": 1.0}],
                "limit": 3,
            },
        },
    )
    assert sel_run.status_code == 201, sel_run.text
    sel_mat = client.post(
        f"/api/projects/{pid}/selection-runs/{sel_run.json()['id']}/materialize"
    )
    assert sel_mat.status_code == 201, sel_mat.text
    assert sel_mat.json()["items"][0]["dataset_item_id"] == items["generic_spans"]["id"]




# ---------------------------------------------------------------------------
# Placeholder outputs are never real predictions (codebase review, Task 1.2)
# ---------------------------------------------------------------------------


def _concept_linking_topology_set(client, name: str) -> dict:
    """Score two mentions with the topology scorer: one with candidates, one without."""
    project = _create_project(client, name)
    pid = project["id"]
    td = client.post(
        "/api/tasks", json={"project_id": pid, "key": "link", "name": "Link"}
    ).json()
    tv = client.post(
        "/api/tasks/versions",
        json={
            "project_id": pid,
            "task_definition_id": td["id"],
            "task_kind": "concept_linking",
            "input_schema": {"type": "object"},
            "output_schema": {"type": "object"},
        },
    ).json()
    ds = _create_dataset(client, pid, "Mentions", "upload")
    dv = client.post(
        "/api/datasets/versions",
        json={
            "project_id": pid,
            "dataset_id": ds["id"],
            "source_revision": "v1",
            "source_format": "jsonl",
            "items": [
                {
                    "stable_key": "linked",
                    "payload": {
                        "mention": "Type 2 diabetes mellitus",
                        "candidates": [
                            {"concept_id": "MESH:D003924", "score": 0.96},
                            {"concept_id": "MESH:D003922", "score": 0.10},
                        ],
                    },
                },
                {
                    "stable_key": "unlinked",
                    "payload": {"mention": "Novel syndrome", "candidates": []},
                },
            ],
        },
    ).json()
    items = {
        row["stable_key"]: row
        for row in client.get(
            "/api/datasets/items", params={"project_id": pid, "dataset_version_id": dv["id"]}
        ).json()
    }
    split_map = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "name": "pool",
            "strategy": "explicit",
            "assignments": {"linked": "pool", "unlinked": "pool"},
            "protected_splits": ["test"],
        },
    )
    assert split_map.status_code == 201, split_map.text
    run = client.post(
        "/api/feedback-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "producer_type": "rule",
            "configuration": {"producer_plugin": "candidate_topology_and_ambiguity_scorer"},
        },
    ).json()
    materialized = client.post(f"/api/projects/{pid}/feedback-runs/{run['id']}/materialize")
    assert materialized.status_code == 202, materialized.text
    assert materialized.json()["status"] == "completed", materialized.json()
    fsv_id = materialized.json()["output_feedback_set_version_id"]
    candidates = {
        c["dataset_item_id"]: c
        for c in client.get(
            "/api/feedback-runs/candidates",
            params={"project_id": pid, "feedback_set_version_id": fsv_id},
        ).json()
    }
    return {
        "pid": pid,
        "tv": tv,
        "dv": dv,
        "items": items,
        "fsv_id": fsv_id,
        "candidates": candidates,
        "split_map_id": split_map.json()["id"],
    }


def test_topology_scorer_marks_fallback_output_as_placeholder(client, db):
    ctx = _concept_linking_topology_set(client, "topology-placeholder")
    linked = ctx["candidates"][ctx["items"]["linked"]["id"]]
    unlinked = ctx["candidates"][ctx["items"]["unlinked"]["id"]]
    assert linked["output"] == {"concept_ids": ["MESH:D003924"], "mapping_relation": "exact"}
    assert linked["output_is_placeholder"] is False
    assert unlinked["output_is_placeholder"] is True
    stored = db.get(models.FeedbackCandidate, unlinked["id"])
    assert stored.output_is_placeholder is True


def test_placeholder_is_never_shown_as_a_suggestion(client):
    ctx = _concept_linking_topology_set(client, "placeholder-suggestion")
    pid = ctx["pid"]

    def assisted_round(stable_keys: list[str], name: str) -> dict:
        sel_run = client.post(
            "/api/selection-runs",
            json={
                "project_id": pid,
                "dataset_version_id": ctx["dv"]["id"],
                "task_version_id": ctx["tv"]["id"],
                "split_map_id": ctx["split_map_id"],
                "strategy": "all",
                "eligibility_filter": {"include_stable_keys": stable_keys},
            },
        )
        assert sel_run.status_code == 201, sel_run.text
        sel_set = client.post(
            f"/api/projects/{pid}/selection-runs/{sel_run.json()['id']}/materialize"
        )
        assert sel_set.status_code == 201, sel_set.text
        created = client.post(
            "/api/rounds",
            json={
                "project_id": pid,
                "name": name,
                "dataset_version_id": ctx["dv"]["id"],
                "task_version_id": ctx["tv"]["id"],
                "selection_set_version_id": sel_set.json()["id"],
                "feedback_set_version_id": ctx["fsv_id"],
                "assistance_policy": "immediate_suggestions",
                "open_to_all_annotators": True,
            },
        )
        assert created.status_code == 201, created.text
        return created.json()

    only_placeholders = assisted_round(["unlinked"], "placeholders only")
    refused = client.post(
        f"/api/rounds/{only_placeholders['id']}/transition",
        params={"project_id": pid},
        json={"status": "open"},
    )
    assert refused.status_code == 422, refused.text

    client.post(
        f"/api/rounds/{only_placeholders['id']}/transition",
        params={"project_id": pid},
        json={"status": "cancelled"},
    )
    mixed = assisted_round(["linked", "unlinked"], "mixed")
    opened = client.post(
        f"/api/rounds/{mixed['id']}/transition",
        params={"project_id": pid},
        json={"status": "open"},
    )
    assert opened.status_code == 200, opened.text
    round_items = {
        ri["dataset_item_id"]: ri
        for ri in client.get(f"/api/rounds/{mixed['id']}/items", params={"project_id": pid}).json()
    }
    placeholder_id = ctx["candidates"][ctx["items"]["unlinked"]["id"]]["id"]

    hidden = client.post(
        f"/api/rounds/{mixed['id']}/items/"
        f"{round_items[ctx['items']['unlinked']['id']]['id']}/feedback-reveal",
        json={"project_id": pid},
    )
    assert hidden.status_code == 404, hidden.text
    assert str(placeholder_id) not in hidden.text

    shown = client.post(
        f"/api/rounds/{mixed['id']}/items/"
        f"{round_items[ctx['items']['linked']['id']]['id']}/feedback-reveal",
        json={"project_id": pid},
    )
    assert shown.status_code in {200, 201}, shown.text


def test_comparator_ignores_placeholder_outputs(client):
    ctx = _concept_linking_topology_set(client, "placeholder-comparator")
    pid = ctx["pid"]
    manual_run = client.post(
        "/api/feedback-runs",
        json={
            "project_id": pid,
            "dataset_version_id": ctx["dv"]["id"],
            "task_version_id": ctx["tv"]["id"],
            "producer_type": "rule",
        },
    ).json()
    manual_set = client.post(
        "/api/feedback-runs/sets",
        json={
            "project_id": pid,
            "feedback_run_id": manual_run["id"],
            "candidates": [
                {
                    "dataset_item_id": row["id"],
                    "output": {"concept_ids": ["MESH:D003924"], "mapping_relation": "exact"},
                }
                for row in ctx["items"].values()
            ],
        },
    )
    assert manual_set.status_code == 201, manual_set.text
    comparator_run = client.post(
        "/api/feedback-runs",
        json={
            "project_id": pid,
            "dataset_version_id": ctx["dv"]["id"],
            "task_version_id": ctx["tv"]["id"],
            "producer_type": "ensemble",
            "configuration": {
                "producer_plugin": "multi_source_comparator",
                "feedback_set_version_ids": [ctx["fsv_id"], manual_set.json()["id"]],
            },
        },
    )
    assert comparator_run.status_code == 201, comparator_run.text
    materialized = client.post(
        f"/api/projects/{pid}/feedback-runs/{comparator_run.json()['id']}/materialize"
    )
    assert materialized.status_code == 202, materialized.text
    body = materialized.json()
    # The topology set has no real prediction for "unlinked": it must not be compared
    # as if "unmapped_new_concept" had been predicted.
    assert body["status"] == "failed", body
    assert "unlinked" in (body["failure_reason"] or "")
