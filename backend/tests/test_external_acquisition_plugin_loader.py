"""TDD coverage for external acquisition plugin discovery and reference_concept_linker."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from al_medlit.core.exceptions import ValidationError
from al_medlit.workflow import models
from al_medlit.workflow.acquisition import (
    AcquisitionUtilityPlugin,
    UtilityContext,
    acquisition_utilities,
    load_external_acquisition_plugins,
)

REFERENCE_PLUGIN_PATH = (
    Path(__file__).resolve().parents[2] / "plugins" / "examples" / "reference_concept_linker.py"
)


def _load_reference_plugin_module():
    assert REFERENCE_PLUGIN_PATH.is_file(), f"Missing {REFERENCE_PLUGIN_PATH}"
    spec = importlib.util.spec_from_file_location(
        "reference_concept_linker",
        REFERENCE_PLUGIN_PATH,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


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


def test_reference_concept_linker_loads_via_entry_points_and_scores_margin(monkeypatch):
    module = _load_reference_plugin_module()

    class FakeEntryPoint:
        name = "reference_concept_linker"

        def load(self):
            return module.register_plugin

    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda *, group: [FakeEntryPoint()] if group == "al_medlit.acquisition_plugins" else [],
    )

    try:
        loaded_once = load_external_acquisition_plugins()
        loaded_twice = load_external_acquisition_plugins()
        assert loaded_once == ("reference_concept_linker",)
        assert loaded_twice == ("reference_concept_linker",)

        plugin = acquisition_utilities.get("reference_concept_margin")
        assert isinstance(plugin, AcquisitionUtilityPlugin)
        assert plugin.descriptor.key == "reference_concept_margin"
        assert plugin.descriptor.kind == "utility"
        assert plugin.descriptor.compatible_task_kinds == ("concept_linking",)

        items = [
            models.DatasetItem(
                id=101,
                project_id=1,
                dataset_version_id=1,
                stable_key="close-margin",
                payload={"mention": "ACE"},
                content_hash="a" * 64,
            ),
            models.DatasetItem(
                id=102,
                project_id=1,
                dataset_version_id=1,
                stable_key="wide-margin",
                payload={"mention": "ibuprofen"},
                content_hash="b" * 64,
            ),
            models.DatasetItem(
                id=103,
                project_id=1,
                dataset_version_id=1,
                stable_key="unmapped",
                payload={"mention": "novel-factor-x"},
                content_hash="c" * 64,
            ),
        ]
        candidates = [
            models.FeedbackCandidate(
                id=1,
                project_id=1,
                feedback_set_version_id=1,
                dataset_item_id=101,
                candidate_key="primary",
                output={"concept_ids": ["HGNC:2707"], "mapping_relation": "ambiguous"},
                explanation={
                    "candidates": [
                        {"concept_id": "HGNC:2707", "score": 0.52, "source_tier": "exact_synonym"},
                        {"concept_id": "MESH:D000806", "score": 0.49, "source_tier": "lexical"},
                    ]
                },
                content_hash="1" * 64,
            ),
            models.FeedbackCandidate(
                id=2,
                project_id=1,
                feedback_set_version_id=1,
                dataset_item_id=102,
                candidate_key="primary",
                output={"concept_ids": ["CHEBI:5855"], "mapping_relation": "exact"},
                explanation={
                    "candidates": [
                        {"concept_id": "CHEBI:5855", "score": 0.96, "source_tier": "preferred"},
                        {"concept_id": "CHEBI:132955", "score": 0.11, "source_tier": "fuzzy"},
                    ]
                },
                content_hash="2" * 64,
            ),
            models.FeedbackCandidate(
                id=3,
                project_id=1,
                feedback_set_version_id=1,
                dataset_item_id=103,
                candidate_key="primary",
                output={"concept_ids": [], "mapping_relation": "unmapped_new_concept"},
                explanation={"candidates": []},
                content_hash="3" * 64,
            ),
        ]
        ctx = UtilityContext(
            db=SimpleNamespace(),  # type: ignore[arg-type]
            run=SimpleNamespace(project_id=1),  # type: ignore[arg-type]
            eligible_items=items,
            candidates=candidates,
            parameters={},
        )
        scored = {item.stable_key: (score, reason) for item, score, reason in plugin.score(ctx)}
        assert scored["close-margin"][0] == pytest.approx(1.0 - (0.52 - 0.49))
        assert scored["wide-margin"][0] == pytest.approx(1.0 - (0.96 - 0.11))
        assert scored["unmapped"][0] == pytest.approx(1.0)
        assert scored["close-margin"][1]["top1_concept_id"] == "HGNC:2707"
        assert scored["close-margin"][1]["top1_source_tier"] == "exact_synonym"

        # Missing candidate list for an eligible item raises ValidationError
        missing_ctx = UtilityContext(
            db=SimpleNamespace(),  # type: ignore[arg-type]
            run=SimpleNamespace(project_id=1),  # type: ignore[arg-type]
            eligible_items=items[:1],
            candidates=[],
            parameters={},
        )
        with pytest.raises(ValidationError):
            plugin.score(missing_ctx)
    finally:
        acquisition_utilities.unregister("reference_concept_margin")


def test_reference_concept_linker_materializes_selection_run_end_to_end(client, monkeypatch):
    module = _load_reference_plugin_module()

    class FakeEntryPoint:
        name = "reference_concept_linker"

        def load(self):
            return module.register_plugin

    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda *, group: [FakeEntryPoint()] if group == "al_medlit.acquisition_plugins" else [],
    )

    try:
        load_external_acquisition_plugins()

        project = _create_project(client, "concept-margin-selection-e2e")
        pid = project["id"]
        tdef = client.post(
            "/api/tasks",
            json={"project_id": pid, "key": "concept-norm", "name": "Concept Normalization"},
        )
        assert tdef.status_code == 201
        tv = client.post(
            "/api/tasks/versions",
            json={
                "project_id": pid,
                "task_definition_id": tdef.json()["id"],
                "task_kind": "concept_linking",
                "output_schema": {},
            },
        )
        assert tv.status_code == 201

        ds = client.post(
            "/api/datasets",
            json={"project_id": pid, "name": "Mentions", "source_type": "upload"},
        )
        assert ds.status_code == 201
        dv = client.post(
            f"/api/projects/{pid}/datasets/{ds.json()['id']}/versions/upload",
            data={"source_format": "csv", "stable_key_field": "id"},
            files={
                "file": (
                    "mentions.csv",
                    b"id,mention\neasy,aspirin\nhard,TNF receptor\nunmapped,Compound ZX-99\n",
                    "text/csv",
                )
            },
        )
        assert dv.status_code == 201
        items_by_key = {
            row["stable_key"]: row
            for row in client.get(
                "/api/datasets/items",
                params={"project_id": pid, "dataset_version_id": dv.json()["id"]},
            ).json()
        }

        fb_run = client.post(
            "/api/feedback-runs",
            json={
                "project_id": pid,
                "dataset_version_id": dv.json()["id"],
                "task_version_id": tv.json()["id"],
                "producer_type": "dictionary",
            },
        )
        assert fb_run.status_code == 201
        fb_set = client.post(
            "/api/feedback-runs/sets",
            json={
                "project_id": pid,
                "feedback_run_id": fb_run.json()["id"],
                "candidates": [
                    {
                        "dataset_item_id": items_by_key["easy"]["id"],
                        "output": {"concept_ids": ["CHEBI:15365"], "mapping_relation": "exact"},
                        "explanation": {
                            "candidates": [
                                {
                                    "concept_id": "CHEBI:15365",
                                    "score": 0.95,
                                    "source_tier": "tier1",
                                },
                                {
                                    "concept_id": "CHEBI:99999",
                                    "score": 0.10,
                                    "source_tier": "tier3",
                                },
                            ]
                        },
                    },
                    {
                        "dataset_item_id": items_by_key["hard"]["id"],
                        "output": {
                            "concept_ids": ["HGNC:11916", "HGNC:11917"],
                            "mapping_relation": "ambiguous",
                        },
                        "explanation": {
                            "candidates": [
                                {"concept_id": "HGNC:11916", "score": 0.55, "source_tier": "tier2"},
                                {"concept_id": "HGNC:11917", "score": 0.52, "source_tier": "tier2"},
                            ]
                        },
                    },
                    {
                        "dataset_item_id": items_by_key["unmapped"]["id"],
                        "output": {
                            "concept_ids": [],
                            "mapping_relation": "unmapped_new_concept",
                        },
                        "explanation": {"candidates": []},
                    },
                ],
            },
        )
        assert fb_set.status_code == 201, fb_set.text

        split_map = client.post(
            "/api/datasets/split-maps",
            json={
                "project_id": pid,
                "dataset_version_id": dv.json()["id"],
                "name": "concept-pool",
                "strategy": "explicit",
                "assignments": {"easy": "pool", "hard": "pool", "unmapped": "pool"},
                "protected_splits": ["test"],
            },
        )
        assert split_map.status_code == 201, split_map.text

        sel_run = client.post(
            "/api/selection-runs",
            json={
                "project_id": pid,
                "dataset_version_id": dv.json()["id"],
                "task_version_id": tv.json()["id"],
                "split_map_id": split_map.json()["id"],
                "feedback_set_version_id": fb_set.json()["id"],
                "strategy": "reference_concept_margin",
                "parameters": {"limit": 3},
            },
        )
        assert sel_run.status_code == 201, sel_run.text
        mat = client.post(
            f"/api/projects/{pid}/selection-runs/{sel_run.json()['id']}/materialize"
        )
        assert mat.status_code == 201, mat.text
        ranked = mat.json()["items"]
        assert [row["dataset_item_id"] for row in ranked] == [
            items_by_key["unmapped"]["id"],
            items_by_key["hard"]["id"],
            items_by_key["easy"]["id"],
        ]
        assert ranked[0]["score"] == pytest.approx(1.0)
        assert ranked[1]["score"] == pytest.approx(1.0 - (0.55 - 0.52))
        assert ranked[2]["score"] == pytest.approx(1.0 - (0.95 - 0.10))
    finally:
        acquisition_utilities.unregister("reference_concept_margin")


def test_acquisition_package_loads_external_plugins_in_app_lifespan_not_on_import(monkeypatch):
    import importlib

    from fastapi.testclient import TestClient

    import al_medlit.workflow.acquisition as acquisition_pkg
    from al_medlit.main import create_app

    module = _load_reference_plugin_module()

    class FakeEntryPoint:
        name = "reference_concept_linker"

        def load(self):
            return module.register_plugin

    acquisition_utilities.unregister("reference_concept_margin")
    assert "reference_concept_margin" not in acquisition_utilities

    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda *, group: [FakeEntryPoint()] if group == "al_medlit.acquisition_plugins" else [],
    )
    try:
        importlib.reload(acquisition_pkg)
        assert "reference_concept_margin" not in acquisition_utilities

        with TestClient(create_app(), base_url="https://testserver"):
            assert "reference_concept_margin" in acquisition_utilities
            plugin = acquisition_utilities.get("reference_concept_margin")
            assert isinstance(plugin, AcquisitionUtilityPlugin)
    finally:
        acquisition_utilities.unregister("reference_concept_margin")

