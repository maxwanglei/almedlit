"""TDD tests for operating modes, 4-seam registries, unit aggregation, and propensity laws."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from al_medlit.core.exceptions import ValidationError
from al_medlit.workflow import schemas
from al_medlit.workflow.acquisition import (
    AcquisitionUtilityPlugin,
    CertificateEvaluatorPlugin,
    OperatingModeDescriptor,
    PluginDescriptor,
    SampledUnit,
    SamplingBudget,
    ScoredUnit,
    SignalProducerPlugin,
    UtilityContext,
    acquisition_utilities,
    certificate_evaluators,
    load_external_acquisition_plugins,
    operating_modes,
    sampling_laws,
    signal_producers,
)
from al_medlit.workflow.acquisition.unit_aggregation import aggregate_scored_units
from tests.test_selection_eligibility import _round_for_items, _transition
from tests.test_workflow_ingestion_selection import (
    _create_dataset,
    _create_feedback_set,
    _create_project,
    _create_task_version,
    _selection_context,
)


def test_operating_modes_registry_exposes_all_four_canonical_modes():
    keys = {mode.key for mode in operating_modes.list()}
    expected_modes = {
        "rapid_exploration",
        "guided_co_learning",
        "certified_audit",
        "blind_gold_sampling",
    }
    assert expected_modes <= keys

    rapid = operating_modes.get("rapid_exploration")
    assert isinstance(rapid, OperatingModeDescriptor)
    assert rapid.default_sampling_law == "deterministic_top_k"
    assert rapid.default_epsilon_floor is None
    assert rapid.default_assistance_policy == "immediate_suggestions"
    assert rapid.lock_assistance_policy is False
    assert rapid.require_positive_propensity is False
    assert rapid.require_pool_governance is False
    assert rapid.enable_review_timers is False
    assert rapid.enable_error_tagging is False

    guided = operating_modes.get("guided_co_learning")
    assert guided.default_sampling_law == "poisson_pps"
    assert guided.default_epsilon_floor == pytest.approx(0.05)
    assert guided.default_assistance_policy == "reveal_after_first_pass"
    assert guided.lock_assistance_policy is False
    assert guided.require_positive_propensity is True
    assert guided.require_pool_governance is False
    assert guided.enable_error_tagging is True

    audit = operating_modes.get("certified_audit")
    assert audit.default_sampling_law == "poisson_pps"
    assert audit.default_epsilon_floor == pytest.approx(0.02)
    assert audit.default_assistance_policy == "reveal_after_first_pass"
    assert audit.require_positive_propensity is True
    assert audit.require_pool_governance is True
    assert audit.enable_review_timers is True
    assert audit.enable_error_tagging is True

    blind = operating_modes.get("blind_gold_sampling")
    assert blind.default_sampling_law == "stratified_propensity"
    assert blind.default_epsilon_floor == pytest.approx(0.02)
    assert blind.default_assistance_policy == "blind"
    assert blind.lock_assistance_policy is True
    assert blind.require_positive_propensity is True

    with pytest.raises(ValidationError, match="Unknown operating mode"):
        operating_modes.get("nonexistent_mode")


def test_certified_audit_enforces_positive_propensity_and_pool_governance(client):
    context = _selection_context(client, "certified-audit-enforcement")
    project_id = context["project"]["id"]
    dataset_version_id = context["dataset_version"]["id"]
    task_version_id = context["task_version"]["id"]

    # Reject deterministic_top_k under certified_audit
    det_resp = client.post(
        "/api/selection-runs",
        json={
            "project_id": project_id,
            "dataset_version_id": dataset_version_id,
            "task_version_id": task_version_id,
            "split_map_id": context["split_map"]["id"],
            "operating_mode": "certified_audit",
            "strategy": "random",
            "parameters": {"limit": 2, "sampling_law": "deterministic_top_k"},
        },
    )
    assert det_resp.status_code == 422, det_resp.text
    assert "propensity" in det_resp.json()["detail"].lower()

    # Reject epsilon_floor <= 0 under certified_audit
    for bad_eps in (0.0, -0.05):
        eps_resp = client.post(
            "/api/selection-runs",
            json={
                "project_id": project_id,
                "dataset_version_id": dataset_version_id,
                "task_version_id": task_version_id,
                "split_map_id": context["split_map"]["id"],
                "operating_mode": "certified_audit",
                "strategy": "random",
                "parameters": {"limit": 2, "epsilon_floor": bad_eps},
            },
        )
        assert eps_resp.status_code == 422, eps_resp.text
        assert "epsilon_floor" in eps_resp.json()["detail"].lower()

    # Reject certified_audit when SplitMap lacks governed holdout splits
    ungoverned_project = _create_project(client, "certified-audit-ungoverned")
    ungov_task = _create_task_version(client, ungoverned_project["id"])
    ungov_ds = _create_dataset(client, ungoverned_project["id"], "Ungoverned pool", "upload")
    upload = client.post(
        f"/api/projects/{ungoverned_project['id']}/datasets/{ungov_ds['id']}/versions/upload",
        data={"source_format": "csv", "stable_key_field": "id"},
        files={"file": ("items.csv", b"id,text\na,one\nb,two\nc,three\n", "text/csv")},
    )
    assert upload.status_code == 201, upload.text
    ungov_dv = upload.json()
    ungov_split = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": ungoverned_project["id"],
            "dataset_version_id": ungov_dv["id"],
            "name": "no-holdouts",
            "strategy": "explicit",
            "assignments": {"a": "pool", "b": "pool", "c": "pool"},
            "protected_splits": [],
            "pool_policy": {},
        },
    )
    assert ungov_split.status_code == 201, ungov_split.text
    no_gov_run = client.post(
        "/api/selection-runs",
        json={
            "project_id": ungoverned_project["id"],
            "dataset_version_id": ungov_dv["id"],
            "task_version_id": ungov_task["id"],
            "split_map_id": ungov_split.json()["id"],
            "operating_mode": "certified_audit",
            "strategy": "random",
            "parameters": {"limit": 2},
        },
    )
    assert no_gov_run.status_code == 422, no_gov_run.text
    assert "pool governance" in no_gov_run.json()["detail"].lower()

    # Succeed with 3-pool governed SplitMap and materialize positive propensities
    gov_split = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": ungoverned_project["id"],
            "dataset_version_id": ungov_dv["id"],
            "name": "three-pool",
            "strategy": "explicit",
            "assignments": {"a": "pool", "b": "pool", "c": "test"},
            "protected_splits": [],
            "pool_policy": {
                "working_splits": ["pool"],
                "check_splits": [],
                "reserve_splits": ["test"],
            },
        },
    )
    assert gov_split.status_code == 201, gov_split.text
    ok_run = client.post(
        "/api/selection-runs",
        json={
            "project_id": ungoverned_project["id"],
            "dataset_version_id": ungov_dv["id"],
            "task_version_id": ungov_task["id"],
            "split_map_id": gov_split.json()["id"],
            "operating_mode": "certified_audit",
            "strategy": "random",
            "parameters": {"limit": 1},
            "seed": 99,
        },
    )
    assert ok_run.status_code == 201, ok_run.text
    assert ok_run.json()["operating_mode"] == "certified_audit"
    mat = client.post(
        f"/api/projects/{ungoverned_project['id']}/selection-runs/{ok_run.json()['id']}/materialize"
    )
    assert mat.status_code == 201, mat.text
    items = mat.json()["items"]
    assert len(items) == 1
    assert 0.02 <= items[0]["probability"] <= 1.0
    assert items[0]["reason"]["ipw_weight"] == pytest.approx(1.0 / items[0]["probability"])


def test_blind_gold_sampling_locks_annotation_round_to_blind_policy(client):
    context = _selection_context(client, "blind-gold-lock")
    project_id = context["project"]["id"]
    feedback_set = _create_feedback_set(
        client,
        context,
        [
            {
                "dataset_item_id": context["item_by_key"][key]["id"],
                "candidate_key": "primary",
                "output": "positive",
                "score": 0.5,
            }
            for key in ("a", "b", "c")
        ],
    )

    cycle_resp = client.post(
        "/api/cycles",
        json={
            "project_id": project_id,
            "name": "Gold benchmark cycle",
            "task_version_id": context["task_version"]["id"],
            "source_dataset_version_id": context["dataset_version"]["id"],
            "operating_mode": "blind_gold_sampling",
            "feedback_sources": [{"producer_type": "rule", "name": "heuristic"}],
        },
    )
    assert cycle_resp.status_code == 201, cycle_resp.text
    cycle = cycle_resp.json()
    assert cycle["operating_mode"] == "blind_gold_sampling"

    run_resp = client.post(
        "/api/selection-runs",
        json={
            "project_id": project_id,
            "cycle_id": cycle["id"],
            "dataset_version_id": context["dataset_version"]["id"],
            "task_version_id": context["task_version"]["id"],
            "split_map_id": context["split_map"]["id"],
            "strategy": "random",
            "parameters": {"limit": 2},
            "seed": 7,
        },
    )
    assert run_resp.status_code == 201, run_resp.text
    assert run_resp.json()["operating_mode"] == "blind_gold_sampling"
    mat_resp = client.post(
        f"/api/projects/{project_id}/selection-runs/{run_resp.json()['id']}/materialize"
    )
    assert mat_resp.status_code == 201, mat_resp.text
    selection_set_id = mat_resp.json()["id"]

    # Attempt to weaken blinding on a blind_gold_sampling selection set / cycle
    fb_run = client.post(
        "/api/feedback-runs",
        json={
            "project_id": project_id,
            "cycle_id": cycle["id"],
            "dataset_version_id": context["dataset_version"]["id"],
            "task_version_id": context["task_version"]["id"],
            "producer_type": "rule",
        },
    )
    assert fb_run.status_code == 201, fb_run.text
    cycle_fb_set = client.post(
        "/api/feedback-runs/sets",
        json={
            "project_id": project_id,
            "feedback_run_id": fb_run.json()["id"],
            "candidates": [
                {
                    "dataset_item_id": context["item_by_key"][key]["id"],
                    "candidate_key": "primary",
                    "output": "positive",
                    "score": 0.5,
                }
                for key in ("a", "b", "c")
            ],
        },
    )
    assert cycle_fb_set.status_code == 201, cycle_fb_set.text

    weakened = client.post(
        "/api/rounds",
        json={
            "project_id": project_id,
            "cycle_id": cycle["id"],
            "name": "Unblinded attempt",
            "dataset_version_id": context["dataset_version"]["id"],
            "task_version_id": context["task_version"]["id"],
            "selection_set_version_id": selection_set_id,
            "feedback_set_version_id": cycle_fb_set.json()["id"],
            "assistance_policy": "immediate_suggestions",
            "open_to_all_annotators": True,
        },
    )
    assert weakened.status_code == 422, weakened.text
    assert "blind" in weakened.json()["detail"].lower()

    # Also test standalone blind_gold_sampling SelectionRun without a cycle
    standalone_run = client.post(
        "/api/selection-runs",
        json={
            "project_id": project_id,
            "dataset_version_id": context["dataset_version"]["id"],
            "task_version_id": context["task_version"]["id"],
            "split_map_id": context["split_map"]["id"],
            "operating_mode": "blind_gold_sampling",
            "strategy": "random",
            "parameters": {"limit": 2},
            "seed": 11,
        },
    )
    assert standalone_run.status_code == 201, standalone_run.text
    standalone_mat = client.post(
        f"/api/projects/{project_id}/selection-runs/{standalone_run.json()['id']}/materialize"
    )
    assert standalone_mat.status_code == 201, standalone_mat.text

    standalone_weakened = client.post(
        "/api/rounds",
        json={
            "project_id": project_id,
            "name": "Standalone unblinded attempt",
            "dataset_version_id": context["dataset_version"]["id"],
            "task_version_id": context["task_version"]["id"],
            "selection_set_version_id": standalone_mat.json()["id"],
            "feedback_set_version_id": feedback_set["id"],
            "assistance_policy": "reveal_after_first_pass",
            "open_to_all_annotators": True,
        },
    )
    assert standalone_weakened.status_code == 422, standalone_weakened.text
    assert "blind" in standalone_weakened.json()["detail"].lower()

    # Blind policy succeeds cleanly
    blind_round = client.post(
        "/api/rounds",
        json={
            "project_id": project_id,
            "cycle_id": cycle["id"],
            "name": "Proper blind gold round",
            "dataset_version_id": context["dataset_version"]["id"],
            "task_version_id": context["task_version"]["id"],
            "selection_set_version_id": selection_set_id,
            "assistance_policy": "blind",
            "open_to_all_annotators": True,
        },
    )
    assert blind_round.status_code == 201, blind_round.text


@pytest.mark.parametrize(
    "utilities",
    [
        pytest.param([0.001, 0.002, 0.004, 0.01, 25.0, 100.0], id="heavily-skewed"),
        pytest.param([-100.0, -40.0, -12.5, -3.0, -1.0, -0.1], id="all-negative"),
        pytest.param([0.75, 0.75, 0.75, 0.75, 0.75, 0.75], id="constant-tied"),
        pytest.param([0.0, 0.0, 0.0, 0.0, 0.0, 50.0], id="tied-minimum-sparse"),
    ],
)
def test_poisson_pps_guarantees_positive_propensity_and_exact_ipw(utilities):
    law = sampling_laws.get("poisson_pps")
    assert law.descriptor.certified_propensity is True

    units = [
        ScoredUnit(
            unit_key=f"u-{idx}",
            dataset_item_ids=(idx + 1,),
            utility=val,
            predicted_minutes=1.0,
            stratum=None,
            reason={"strategy": "uncertainty"},
        )
        for idx, val in enumerate(utilities)
    ]
    eps = 0.05
    sampled = law.sample(
        units,
        budget=SamplingBudget(budget_mode="count", max_units=4),
        seed=12345,
        epsilon_floor=eps,
    )
    assert len(sampled) == 4
    assert [s.rank for s in sampled] == [1, 2, 3, 4]
    assert len({s.unit.unit_key for s in sampled}) == 4
    for s in sampled:
        assert isinstance(s, SampledUnit)
        assert 0.0 < eps - 1e-12 <= s.inclusion_probability <= 1.0
        assert s.ipw_weight == pytest.approx(1.0 / s.inclusion_probability)

    # Reproducibility check
    sampled_again = law.sample(
        units,
        budget=SamplingBudget(budget_mode="count", max_units=4),
        seed=12345,
        epsilon_floor=eps,
    )
    assert [s.unit.unit_key for s in sampled_again] == [s.unit.unit_key for s in sampled]

    # Reject infeasible epsilon_floor * N > max_units when max_units < N
    with pytest.raises(ValidationError):
        law.sample(
            units,
            budget=SamplingBudget(budget_mode="count", max_units=2),
            seed=12345,
            epsilon_floor=0.5,  # 0.5 * 6 = 3.0 > 2
        )

    # Clean cap when max_units >= N
    all_sampled = law.sample(
        units,
        budget=SamplingBudget(budget_mode="count", max_units=10),
        seed=12345,
        epsilon_floor=0.5,
    )
    assert len(all_sampled) == len(units)
    for s in all_sampled:
        assert s.inclusion_probability == pytest.approx(1.0)
        assert s.ipw_weight == pytest.approx(1.0)


def test_stratified_propensity_allocates_and_redistributes_excess_stratum_quota():
    law = sampling_laws.get("stratified_propensity")
    assert law.descriptor.certified_propensity is True

    # "rare" has only 2 items, "common" has 8 items; explicit quota requests 5 rare + 2 common = 7
    rare_units = [
        ScoredUnit(
            unit_key=f"rare-{i}",
            dataset_item_ids=(i + 1,),
            utility=-5.0 + i,
            predicted_minutes=1.0,
            stratum="rare",
            reason={},
        )
        for i in range(2)
    ]
    common_units = [
        ScoredUnit(
            unit_key=f"common-{i}",
            dataset_item_ids=(100 + i,),
            utility=float(i) ** 3,  # skewed with 0.0 minimum
            predicted_minutes=1.0,
            stratum="common",
            reason={},
        )
        for i in range(8)
    ]
    units = rare_units + common_units
    eps = 0.04
    sampled = law.sample(
        units,
        budget=SamplingBudget(budget_mode="count", max_units=7),
        seed=2026,
        epsilon_floor=eps,
        parameters={"stratum_quotas": {"rare": 5, "common": 2}},
    )
    assert len(sampled) == 7
    by_stratum: dict[str | None, list[SampledUnit]] = {}
    for s in sampled:
        by_stratum.setdefault(s.unit.stratum, []).append(s)
        assert eps - 1e-12 <= s.inclusion_probability <= 1.0
        assert s.ipw_weight == pytest.approx(1.0 / s.inclusion_probability)

    # All 2 rare items selected with probability 1.0; excess 3 redistributed to common (2 + 3 = 5)
    assert len(by_stratum["rare"]) == 2
    assert all(s.inclusion_probability == pytest.approx(1.0) for s in by_stratum["rare"])
    assert len(by_stratum["common"]) == 5

    # Equal allocation with small stratum redistribution: 1 in tiny, 6 in mid, 6 in big, budget=6
    tiny = [
        ScoredUnit(
            unit_key="tiny-0",
            dataset_item_ids=(999,),
            utility=0.5,
            predicted_minutes=1.0,
            stratum="tiny",
            reason={},
        )
    ]
    mid = [
        ScoredUnit(
            unit_key=f"mid-{i}",
            dataset_item_ids=(200 + i,),
            utility=0.5,
            predicted_minutes=1.0,
            stratum="mid",
            reason={},
        )
        for i in range(6)
    ]
    big = [
        ScoredUnit(
            unit_key=f"big-{i}",
            dataset_item_ids=(300 + i,),
            utility=0.5,
            predicted_minutes=1.0,
            stratum="big",
            reason={},
        )
        for i in range(6)
    ]
    eq_sampled = law.sample(
        tiny + mid + big,
        budget=SamplingBudget(budget_mode="count", max_units=6),
        seed=42,
        epsilon_floor=0.05,
        parameters={"allocation": "equal"},
    )
    assert len(eq_sampled) == 6
    counts = {}
    for s in eq_sampled:
        counts[s.unit.stratum] = counts.get(s.unit.stratum, 0) + 1
        assert 0.05 <= s.inclusion_probability <= 1.0
        assert s.ipw_weight == pytest.approx(1.0 / s.inclusion_probability)
    assert counts["tiny"] == 1
    assert counts["mid"] + counts["big"] == 5


def test_group_unit_mode_atomically_excludes_contaminated_groups_across_all_boundaries(client, db):
    from al_medlit.workflow import models

    project = _create_project(client, "group-atomic-leakage-guard")
    project_id = project["id"]
    task_version = _create_task_version(client, project_id)
    dataset = _create_dataset(client, project_id, "Multi-passage papers", "upload")

    csv_rows = (
        b"id,paper,venue,text\n"
        b"c1_p1,paper_clean_1,NEJM,Clean one A\n"
        b"c1_p2,paper_clean_1,NEJM,Clean one B\n"
        b"c2_p1,paper_clean_2,JAMA,Clean two A\n"
        b"c2_p2,paper_clean_2,JAMA,Clean two B\n"
        b"t1_p1,paper_test_leak,NEJM,Test peer A\n"
        b"t1_p2,paper_test_leak,NEJM,Test peer B\n"
        b"k1_p1,paper_check_leak,JAMA,Check peer A\n"
        b"k1_p2,paper_check_leak,JAMA,Check peer B\n"
        b"r1_p1,paper_reserve_leak,JAMA,Reserve peer A\n"
        b"r1_p2,paper_reserve_leak,JAMA,Reserve peer B\n"
        b"o1_p1,paper_open_round,NEJM,Open round peer A\n"
        b"o1_p2,paper_open_round,NEJM,Open round peer B\n"
    )
    upload = client.post(
        f"/api/projects/{project_id}/datasets/{dataset['id']}/versions/upload",
        data={"source_format": "csv", "stable_key_field": "id", "group_key_field": "paper"},
        files={"file": ("passages.csv", csv_rows, "text/csv")},
    )
    assert upload.status_code == 201, upload.text
    dv = upload.json()
    items = client.get(
        "/api/datasets/items",
        params={"project_id": project_id, "dataset_version_id": dv["id"]},
    ).json()
    item_by_key = {item["stable_key"]: item for item in items}

    # Persist a SplitMap where one passage of paper_test_leak is in protected 'test',
    # one passage of paper_check_leak is in 'check', and one passage of paper_reserve_leak
    # is in 'reserve', while their sibling passages sit in 'pool'!
    split_map = models.SplitMap(
        project_id=project_id,
        dataset_version_id=dv["id"],
        name="adversarial-partial-group-splits",
        strategy="manual_fixture",
        seed=42,
        group_key_field="paper",
        assignments={
            "c1_p1": "pool",
            "c1_p2": "pool",
            "c2_p1": "pool",
            "c2_p2": "pool",
            "t1_p1": "pool",
            "t1_p2": "test",
            "k1_p1": "pool",
            "k1_p2": "check",
            "r1_p1": "pool",
            "r1_p2": "reserve",
            "o1_p1": "pool",
            "o1_p2": "pool",
        },
        protected_splits=["test"],
        pool_policy={
            "working_splits": ["pool"],
            "check_splits": ["check"],
            "reserve_splits": ["reserve"],
        },
        content_hash="a" * 64,
    )
    db.add(split_map)
    db.commit()
    db.refresh(split_map)

    context = {
        "project": project,
        "task_version": task_version,
        "dataset_version": dv,
        "item_by_key": item_by_key,
        "split_map": {"id": split_map.id},
    }

    # Put ONLY o1_p1 (NOT o1_p2!) into an open annotation round
    open_round = _round_for_items(client, context, ["o1_p1"])
    _transition(client, context, open_round, "open")

    # Provide high uncertainty to the tainted groups so any leakage would rank them first
    feedback_set = _create_feedback_set(
        client,
        context,
        [
            {
                "dataset_item_id": item["id"],
                "candidate_key": "primary",
                "output": "pos",
                "explanation": {
                    "uncertainty": (
                        0.99
                        if key.startswith(("t1_", "k1_", "r1_", "o1_"))
                        else (0.80 if key == "c2_p2" else 0.40)
                    )
                },
            }
            for key, item in item_by_key.items()
        ],
    )

    run_resp = client.post(
        "/api/selection-runs",
        json={
            "project_id": project_id,
            "dataset_version_id": dv["id"],
            "task_version_id": task_version["id"],
            "feedback_set_version_id": feedback_set["id"],
            "split_map_id": split_map.id,
            "strategy": "uncertainty",
            "parameters": {
                "unit_mode": "group",
                "group_reducer": "max",
                "stratum_field": "venue",
                "limit": 5,
            },
        },
    )
    assert run_resp.status_code == 201, run_resp.text
    mat_resp = client.post(
        f"/api/projects/{project_id}/selection-runs/{run_resp.json()['id']}/materialize"
    )
    assert mat_resp.status_code == 201, mat_resp.text
    selected_ids = [entry["dataset_item_id"] for entry in mat_resp.json()["items"]]

    # ONLY paper_clean_2 (max uncertainty 0.80) and paper_clean_1 (max uncertainty 0.40) may appear!
    assert selected_ids == [
        item_by_key["c2_p1"]["id"],
        item_by_key["c2_p2"]["id"],
        item_by_key["c1_p1"]["id"],
        item_by_key["c1_p2"]["id"],
    ]
    assert mat_resp.json()["items"][0]["reason"]["unit_key"] == "paper_clean_2"
    assert mat_resp.json()["items"][0]["reason"]["stratum"] == "JAMA"


def test_unit_aggregation_reducers_and_expert_minutes_utility_density_budgeting(client):
    project = _create_project(client, "expert-minutes-density")
    project_id = project["id"]
    task_version = _create_task_version(client, project_id)
    dataset = _create_dataset(client, project_id, "Timed pool", "upload")

    jsonl_bytes = (
        b'{"id":"slow","text":"Long review","predicted_review_minutes":10.0}\n'
        b'{"id":"fast_a","text":"Quick A","predicted_review_minutes":2.0}\n'
        b'{"id":"fast_b","text":"Quick B","predicted_review_minutes":2.0}\n'
        b'{"id":"holdout","text":"Holdout","predicted_review_minutes":1.0}\n'
    )
    upload = client.post(
        f"/api/projects/{project_id}/datasets/{dataset['id']}/versions/upload",
        data={"source_format": "jsonl", "stable_key_field": "id"},
        files={"file": ("timed.jsonl", jsonl_bytes, "application/x-ndjson")},
    )
    assert upload.status_code == 201, upload.text
    dv = upload.json()
    items = client.get(
        "/api/datasets/items",
        params={"project_id": project_id, "dataset_version_id": dv["id"]},
    ).json()
    item_by_key = {item["stable_key"]: item for item in items}

    split_resp = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": project_id,
            "dataset_version_id": dv["id"],
            "name": "timed-split",
            "strategy": "explicit",
            "assignments": {
                "slow": "pool",
                "fast_a": "pool",
                "fast_b": "pool",
                "holdout": "test",
            },
            "protected_splits": ["test"],
        },
    )
    assert split_resp.status_code == 201, split_resp.text
    context = {
        "project": project,
        "task_version": task_version,
        "dataset_version": dv,
        "item_by_key": item_by_key,
        "split_map": split_resp.json(),
    }

    # slow has highest raw uncertainty (0.90) but poor density (0.09/min);
    # fast_a (0.70 / 2m = 0.35/min) and fast_b (0.60 / 2m = 0.30/min) fit inside 4.5 minutes!
    feedback_set = _create_feedback_set(
        client,
        context,
        [
            {
                "dataset_item_id": item_by_key["slow"]["id"],
                "candidate_key": "primary",
                "output": "pos",
                "explanation": {"uncertainty": 0.90},
            },
            {
                "dataset_item_id": item_by_key["fast_a"]["id"],
                "candidate_key": "primary",
                "output": "pos",
                "explanation": {"uncertainty": 0.70},
            },
            {
                "dataset_item_id": item_by_key["fast_b"]["id"],
                "candidate_key": "primary",
                "output": "pos",
                "explanation": {"uncertainty": 0.60},
            },
        ],
    )

    run_resp = client.post(
        "/api/selection-runs",
        json={
            "project_id": project_id,
            "dataset_version_id": dv["id"],
            "task_version_id": task_version["id"],
            "feedback_set_version_id": feedback_set["id"],
            "split_map_id": split_resp.json()["id"],
            "strategy": "uncertainty",
            "parameters": {
                "budget_mode": "expert_minutes",
                "max_expert_minutes": 4.5,
            },
        },
    )
    assert run_resp.status_code == 201, run_resp.text
    mat_resp = client.post(
        f"/api/projects/{project_id}/selection-runs/{run_resp.json()['id']}/materialize"
    )
    assert mat_resp.status_code == 201, mat_resp.text
    assert [entry["dataset_item_id"] for entry in mat_resp.json()["items"]] == [
        item_by_key["fast_a"]["id"],
        item_by_key["fast_b"]["id"],
    ]

    # Too small minute budget (< min unit 2.0m) raises 422 ValidationError
    tiny_budget_run = client.post(
        "/api/selection-runs",
        json={
            "project_id": project_id,
            "dataset_version_id": dv["id"],
            "task_version_id": task_version["id"],
            "feedback_set_version_id": feedback_set["id"],
            "split_map_id": split_resp.json()["id"],
            "strategy": "uncertainty",
            "parameters": {
                "budget_mode": "expert_minutes",
                "max_expert_minutes": 1.0,
            },
        },
    )
    assert tiny_budget_run.status_code == 201, tiny_budget_run.text
    tiny_mat = client.post(
        f"/api/projects/{project_id}/selection-runs/{tiny_budget_run.json()['id']}/materialize"
    )
    assert tiny_mat.status_code == 422, tiny_mat.text

    # Unit check on all 4 group reducers
    from al_medlit.workflow import models

    mock_items = [
        models.DatasetItem(
            id=1,
            stable_key="g1_1",
            group_key="g1",
            payload={"predicted_review_minutes": 1.5},
        ),
        models.DatasetItem(
            id=2,
            stable_key="g1_2",
            group_key="g1",
            payload={"predicted_review_minutes": 2.5},
        ),
        models.DatasetItem(
            id=3,
            stable_key="g1_3",
            group_key="g1",
            payload={"predicted_review_minutes": 1.0},
        ),
    ]
    scored_pairs = [(mock_items[0], 0.2, {}), (mock_items[1], 0.8, {}), (mock_items[2], 0.5, {})]
    for reducer, expected in [
        ("max", 0.8),
        ("mean", 0.5),
        ("top_k_mean", 0.65),
        ("sum_with_group_bonus", 1.5 + 0.2 * 2),
    ]:
        agg = aggregate_scored_units(
            scored_pairs,
            unit_mode="group",
            parameters={"group_reducer": reducer, "group_top_k": 2, "group_bonus": 0.2},
        )
        assert len(agg) == 1
        assert agg[0].utility == pytest.approx(expected)
        assert agg[0].predicted_minutes == pytest.approx(5.0)


def test_external_plugin_entrypoint_discovery_enables_custom_strategy_end_to_end(
    client, monkeypatch
):
    @dataclass(frozen=True)
    class MockLengthProducer:
        key: str = "mock_text_length_producer"
        descriptor: PluginDescriptor = PluginDescriptor(
            key="mock_text_length_producer",
            kind="signal_producer",
            label="Mock Text Length Producer",
            description="Computes text character length signal.",
        )

        def produce(self, context: UtilityContext) -> dict[int, dict[str, Any]]:
            return {
                item.id: {"char_len": float(len(str((item.payload or {}).get("text", ""))))}
                for item in context.eligible_items
            }

    @dataclass(frozen=True)
    class MockClinicalNoveltyUtility:
        key: str = "third_party_clinical_novelty"
        descriptor: PluginDescriptor = PluginDescriptor(
            key="third_party_clinical_novelty",
            kind="utility",
            label="Third-Party Clinical Novelty",
            description="Scores items using custom novelty signal.",
            parameter_schema={"properties": {"scale_factor": {"type": "number"}}},
            required_signals=("char_len",),
        )

        def score(self, context: UtilityContext):
            scale = float(context.parameters.get("scale_factor", 1.0))
            by_item = {cand.dataset_item_id: cand for cand in context.candidates}
            results = []
            for item in context.eligible_items:
                cand = by_item.get(item.id)
                explanation = cand.explanation if cand else {}
                raw = float(explanation.get("char_len", len(item.stable_key)))
                results.append(
                    (
                        item,
                        raw * scale,
                        {"strategy": self.key, "char_len": raw, "scale_factor": scale},
                    )
                )
            return results

    @dataclass(frozen=True)
    class MockIpwMeanCertificate:
        key: str = "third_party_ipw_mean"
        descriptor: PluginDescriptor = PluginDescriptor(
            key="third_party_ipw_mean",
            kind="certificate",
            label="Third-Party IPW Mean",
            description="Horvitz-Thompson mean estimator.",
        )

        def evaluate(
            self,
            sampled_units,
            *,
            outcomes,
            total_eligible_units,
            parameters=None,
        ) -> dict[str, Any]:
            ht_sum = sum(
                (s.ipw_weight or 1.0) * outcomes[s.unit.unit_key] for s in sampled_units
            )
            return {"ht_mean": ht_sum / max(total_eligible_units, 1)}

    class FakeEntryPoint:
        name = "mock_third_party_pack"

        def load(self):
            return register_pack

    def register_pack(bundle):
        bundle.signal_producers.register(MockLengthProducer())
        bundle.acquisition_utilities.register(MockClinicalNoveltyUtility())
        bundle.certificate_evaluators.register(MockIpwMeanCertificate())

    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda *, group: [FakeEntryPoint()] if group == "al_medlit.acquisition_plugins" else [],
    )

    try:
        loaded_first = load_external_acquisition_plugins()
        loaded_second = load_external_acquisition_plugins()
        assert loaded_first == ("mock_third_party_pack",)
        assert loaded_second == ("mock_third_party_pack",)

        assert isinstance(signal_producers.get("mock_text_length_producer"), SignalProducerPlugin)
        assert isinstance(
            acquisition_utilities.get("third_party_clinical_novelty"), AcquisitionUtilityPlugin
        )
        assert isinstance(
            certificate_evaluators.get("third_party_ipw_mean"), CertificateEvaluatorPlugin
        )

        # Schema accepts the newly registered plugin strategy without altering core literals!
        parsed = schemas.SelectionRunCreate(
            project_id=1,
            dataset_version_id=1,
            task_version_id=1,
            split_map_id=1,
            strategy="third_party_clinical_novelty",
        )
        assert parsed.strategy == "third_party_clinical_novelty"

        # Materialize end-to-end via API using both the external signal producer and utility
        context = _selection_context(client, "external-plugin-e2e")
        run_resp = client.post(
            "/api/selection-runs",
            json={
                "project_id": context["project"]["id"],
                "dataset_version_id": context["dataset_version"]["id"],
                "task_version_id": context["task_version"]["id"],
                "split_map_id": context["split_map"]["id"],
                "operating_mode": "guided_co_learning",
                "strategy": "third_party_clinical_novelty",
                "parameters": {
                    "limit": 2,
                    "scale_factor": 2.0,
                    "signal_producers": ["mock_text_length_producer"],
                },
                "seed": 314,
            },
        )
        assert run_resp.status_code == 201, run_resp.text
        mat_resp = client.post(
            f"/api/projects/{context['project']['id']}/selection-runs/"
            f"{run_resp.json()['id']}/materialize"
        )
        assert mat_resp.status_code == 201, mat_resp.text
        selected = mat_resp.json()["items"]
        assert len(selected) == 2
        for entry in selected:
            assert entry["score"] > 0
            assert 0.05 <= entry["probability"] <= 1.0
            assert entry["reason"]["strategy"] == "third_party_clinical_novelty"
            assert entry["reason"]["ipw_weight"] == pytest.approx(1.0 / entry["probability"])
    finally:
        signal_producers.unregister("mock_text_length_producer")
        acquisition_utilities.unregister("third_party_clinical_novelty")
        certificate_evaluators.unregister("third_party_ipw_mean")


def test_manual_selection_set_enforces_mode_propensity_pool_governance_and_whole_groups(
    client, db
):
    from al_medlit.workflow import models

    context = _selection_context(client, "manual-selection-set-mode-and-group-guards")
    project_id = context["project"]["id"]
    dv_id = context["dataset_version"]["id"]
    tv_id = context["task_version"]["id"]
    item_a = context["item_by_key"]["a"]["id"]

    # 1) guided_co_learning requires 0 < 0.05 <= probability <= 1.0 on manual SelectionSetCreate
    guided_run = client.post(
        "/api/selection-runs",
        json={
            "project_id": project_id,
            "dataset_version_id": dv_id,
            "task_version_id": tv_id,
            "split_map_id": context["split_map"]["id"],
            "operating_mode": "guided_co_learning",
            "strategy": "random",
        },
    )
    assert guided_run.status_code == 201, guided_run.text
    guided_run_id = guided_run.json()["id"]

    for bad_prob in (None, 0.0, 0.02):
        bad_set = client.post(
            "/api/selection-runs/sets",
            json={
                "project_id": project_id,
                "selection_run_id": guided_run_id,
                "items": [
                    {
                        "dataset_item_id": item_a,
                        "rank": 1,
                        "probability": bad_prob,
                    }
                ],
            },
        )
        assert bad_set.status_code == 422, f"Expected 422 for probability={bad_prob}"

    good_set = client.post(
        "/api/selection-runs/sets",
        json={
            "project_id": project_id,
            "selection_run_id": guided_run_id,
            "items": [{"dataset_item_id": item_a, "rank": 1, "probability": 0.25}],
        },
    )
    assert good_set.status_code == 201, good_set.text

    # 2) certified_audit rejects manual SelectionSetCreate if run's SplitMap lacks pool governance
    ungov_proj = _create_project(client, "manual-set-ungov-audit")
    ungov_tv = _create_task_version(client, ungov_proj["id"])
    ungov_ds = _create_dataset(client, ungov_proj["id"], "Ungov", "upload")
    up = client.post(
        f"/api/projects/{ungov_proj['id']}/datasets/{ungov_ds['id']}/versions/upload",
        data={"source_format": "csv", "stable_key_field": "id", "group_key_field": "grp"},
        files={
            "file": (
                "g.csv",
                b"id,grp,text\ng1_a,g1,Alpha\ng1_b,g1,Beta\ng2_a,g2,Gamma\n",
                "text/csv",
            )
        },
    )
    assert up.status_code == 201, up.text
    ungov_dv = up.json()
    ungov_items = {
        i["stable_key"]: i
        for i in client.get(
            "/api/datasets/items",
            params={"project_id": ungov_proj["id"], "dataset_version_id": ungov_dv["id"]},
        ).json()
    }
    ungov_split = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": ungov_proj["id"],
            "dataset_version_id": ungov_dv["id"],
            "name": "ungov-map",
            "strategy": "explicit",
            "assignments": {"g1_a": "pool", "g1_b": "pool", "g2_a": "pool"},
            "protected_splits": [],
            "pool_policy": {},
        },
    )
    assert ungov_split.status_code == 201, ungov_split.text
    raw_audit_run = models.SelectionRun(
        project_id=ungov_proj["id"],
        dataset_version_id=ungov_dv["id"],
        task_version_id=ungov_tv["id"],
        split_map_id=ungov_split.json()["id"],
        operating_mode="certified_audit",
        strategy="random",
        parameters={},
        eligibility_filter={},
        seed=1,
    )
    db.add(raw_audit_run)
    db.commit()
    db.refresh(raw_audit_run)

    audit_set = client.post(
        "/api/selection-runs/sets",
        json={
            "project_id": ungov_proj["id"],
            "selection_run_id": raw_audit_run.id,
            "items": [
                {
                    "dataset_item_id": ungov_items["g1_a"]["id"],
                    "rank": 1,
                    "probability": 0.5,
                }
            ],
        },
    )
    assert audit_set.status_code == 422, audit_set.text
    assert "pool governance" in audit_set.json()["detail"].lower()

    # 3) unit_mode='group' rejects partial group publication and accepts whole group publication
    group_run = client.post(
        "/api/selection-runs",
        json={
            "project_id": ungov_proj["id"],
            "dataset_version_id": ungov_dv["id"],
            "task_version_id": ungov_tv["id"],
            "split_map_id": ungov_split.json()["id"],
            "strategy": "all",
            "parameters": {"unit_mode": "group"},
        },
    )
    assert group_run.status_code == 201, group_run.text
    partial_group = client.post(
        "/api/selection-runs/sets",
        json={
            "project_id": ungov_proj["id"],
            "selection_run_id": group_run.json()["id"],
            "items": [{"dataset_item_id": ungov_items["g1_a"]["id"], "rank": 1}],
        },
    )
    assert partial_group.status_code == 422, partial_group.text
    assert "g1_b" in partial_group.json()["detail"]

    whole_group = client.post(
        "/api/selection-runs/sets",
        json={
            "project_id": ungov_proj["id"],
            "selection_run_id": group_run.json()["id"],
            "items": [
                {"dataset_item_id": ungov_items["g1_a"]["id"], "rank": 1},
                {"dataset_item_id": ungov_items["g1_b"]["id"], "rank": 2},
            ],
        },
    )
    assert whole_group.status_code == 201, whole_group.text


@pytest.mark.parametrize("law_key", ["poisson_pps", "stratified_propensity"])
def test_certified_propensity_expert_minutes_never_drops_units_or_exceeds_minute_budget(law_key):
    law = sampling_laws.get(law_key)

    # 1) Reject when ANY eligible unit exceeds max_expert_minutes (never silently drop to p=0)
    oversized_pool = [
        ScoredUnit(
            unit_key="fast-1",
            dataset_item_ids=(1,),
            utility=0.9,
            predicted_minutes=2.0,
            stratum="s1",
            reason={},
        ),
        ScoredUnit(
            unit_key="fast-2",
            dataset_item_ids=(2,),
            utility=0.8,
            predicted_minutes=2.0,
            stratum="s1",
            reason={},
        ),
        ScoredUnit(
            unit_key="oversized",
            dataset_item_ids=(3,),
            utility=0.1,
            predicted_minutes=10.0,
            stratum="s2",
            reason={},
        ),
    ]
    with pytest.raises(ValidationError):
        law.sample(
            oversized_pool,
            budget=SamplingBudget(budget_mode="expert_minutes", max_expert_minutes=5.0),
            seed=42,
            epsilon_floor=0.05,
        )

    # 2) Conservative worst-case sizing guarantees sum(predicted_minutes) <= max_expert_minutes
    # across EVERY seed while keeping every unit at p_u >= epsilon_floor > 0!
    heterogeneous_pool = [
        ScoredUnit(
            unit_key="u1",
            dataset_item_ids=(1,),
            utility=0.9,
            predicted_minutes=1.0,
            stratum="s1",
            reason={},
        ),
        ScoredUnit(
            unit_key="u2",
            dataset_item_ids=(2,),
            utility=0.8,
            predicted_minutes=1.0,
            stratum="s1",
            reason={},
        ),
        ScoredUnit(
            unit_key="u3",
            dataset_item_ids=(3,),
            utility=0.2,
            predicted_minutes=3.5,
            stratum="s1",
            reason={},
        ),
        ScoredUnit(
            unit_key="u4",
            dataset_item_ids=(4,),
            utility=0.1,
            predicted_minutes=3.5,
            stratum="s1",
            reason={},
        ),
    ]
    # 2 largest minutes are 3.5 + 3.5 = 7.0 > 5.0, whereas 1 largest is 3.5 <= 5.0 -> k must be 1!
    for seed in range(1, 25):
        sampled = law.sample(
            heterogeneous_pool,
            budget=SamplingBudget(budget_mode="expert_minutes", max_expert_minutes=5.0),
            seed=seed,
            epsilon_floor=0.05,
        )
        assert len(sampled) == 1
        assert sum(s.unit.predicted_minutes for s in sampled) <= 5.0
        for s in sampled:
            assert 0.05 <= s.inclusion_probability <= 1.0
            assert s.ipw_weight == pytest.approx(1.0 / s.inclusion_probability)

