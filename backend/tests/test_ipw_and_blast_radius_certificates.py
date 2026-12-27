"""TDD tests for IPW Error Certificate, Blast-Radius Reuse Certificate & Stopping Criteria."""

from __future__ import annotations

import pytest
from test_api_authorization import _headers_for, _make_user

from al_medlit.core.exceptions import ValidationError
from al_medlit.workflow.acquisition import (
    CertificateEvaluatorPlugin,
    SampledUnit,
    SamplingBudget,
    ScoredUnit,
    certificate_evaluators,
    sampling_laws,
)
from tests.test_workflow_ingestion_selection import (
    _create_dataset,
    _create_project,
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


def test_certificate_evaluators_are_registered_and_conform_to_protocol():
    expected = {"ipw_error_certificate", "blast_radius_certificate", "stopping_criteria"}
    assert expected <= set(certificate_evaluators.keys())
    for key in expected:
        plugin = certificate_evaluators.get(key)
        assert isinstance(plugin, CertificateEvaluatorPlugin)
        assert plugin.descriptor.key == key
        assert plugin.descriptor.kind == "certificate"


def test_ipw_error_certificate_rejects_deterministic_zero_prob_and_excludes_opportunistic():
    ipw_cert = certificate_evaluators.get("ipw_error_certificate")

    # 1. Reject deterministic_top_k SampledUnit
    det_unit = SampledUnit(
        unit=ScoredUnit(
            unit_key="u-1",
            dataset_item_ids=(1,),
            utility=0.9,
            predicted_minutes=1.0,
            stratum=None,
            reason={"sampling_law": "deterministic_top_k"},
        ),
        rank=1,
        inclusion_probability=1.0,
        ipw_weight=None,
        sampling_metadata={"sampling_law": "deterministic_top_k"},
    )
    with pytest.raises(ValidationError, match="deterministic_top_k|propensity"):
        ipw_cert.evaluate([det_unit], outcomes={"u-1": 1.0}, total_eligible_units=10)

    # 2. Reject zero / negative inclusion probability
    zero_prob_unit = SampledUnit(
        unit=ScoredUnit(
            unit_key="u-1",
            dataset_item_ids=(1,),
            utility=0.9,
            predicted_minutes=1.0,
            stratum=None,
            reason={},
        ),
        rank=1,
        inclusion_probability=0.0,
        ipw_weight=None,
        sampling_metadata={"sampling_law": "poisson_pps"},
    )
    with pytest.raises(ValidationError, match="probability|propensity"):
        ipw_cert.evaluate([zero_prob_unit], outcomes={"u-1": 0.0}, total_eligible_units=10)

    # 3. Opportunistic reviews strictly excluded from IPW estimation, counted separately
    valid_sampled = [
        SampledUnit(
            unit=ScoredUnit(
                unit_key=f"p-{i}",
                dataset_item_ids=(i,),
                utility=0.5,
                predicted_minutes=1.0,
                stratum=None,
                reason={},
            ),
            rank=i,
            inclusion_probability=0.25,
            ipw_weight=4.0,
            sampling_metadata={"sampling_law": "poisson_pps", "epsilon_floor": 0.25},
        )
        for i in range(1, 5)
    ]
    opp_sampled = [
        SampledUnit(
            unit=ScoredUnit(
                unit_key=f"opp-{i}",
                dataset_item_ids=(100 + i,),
                utility=0.9,
                predicted_minutes=1.0,
                stratum=None,
                reason={},
            ),
            rank=4 + i,
            inclusion_probability=0.0,
            ipw_weight=None,
            sampling_metadata={
                "sampling_law": "deterministic_top_k",
                "review_origin": "opportunistic",
            },
        )
        for i in range(1, 4)
    ]
    outcomes = {
        "p-1": 0.0,
        "p-2": 0.0,
        "p-3": 0.0,
        "p-4": 0.0,
        # All 3 opportunistic reviews had errors -> must NOT contaminate point_estimate!
        "opp-1": 1.0,
        "opp-2": 1.0,
        "opp-3": 1.0,
    }
    res = ipw_cert.evaluate(
        valid_sampled + opp_sampled,
        outcomes=outcomes,
        total_eligible_units=16,
        parameters={"confidence_level": 0.95, "target_ceiling": 0.5},
    )
    assert res["opportunistic_excluded_count"] == 3
    assert res["reviewed_unit_count"] == 4
    assert res["point_estimate"] == pytest.approx(0.0)
    assert 0.0 < res["upper_bound"] <= 1.0


def test_ipw_error_certificate_census_collapse_and_monte_carlo_coverage():
    ipw_cert = certificate_evaluators.get("ipw_error_certificate")
    pps = sampling_laws.get("poisson_pps")

    # 1. Full census (n = N, p_u = 1.0): uncertainty is zero -> upper_bound == point_estimate
    census_units = [
        SampledUnit(
            unit=ScoredUnit(
                unit_key=f"c-{i}",
                dataset_item_ids=(i,),
                utility=0.5,
                predicted_minutes=1.0,
                stratum=None,
                reason={},
            ),
            rank=i,
            inclusion_probability=1.0,
            ipw_weight=1.0,
            sampling_metadata={"sampling_law": "poisson_pps", "epsilon_floor": 1.0},
        )
        for i in range(1, 11)
    ]
    census_outcomes = {f"c-{i}": (1.0 if i <= 2 else 0.0) for i in range(1, 11)}
    census_res = ipw_cert.evaluate(
        census_units,
        outcomes=census_outcomes,
        total_eligible_units=10,
        parameters={
            "confidence_level": 0.95,
            "target_ceiling": 0.25,
            "repeat_error_units": ["c-1"],
            "review_seconds_by_unit": {f"c-{i}": 180.0 for i in range(1, 11)},  # 0.5 hr total
        },
    )
    assert census_res["point_estimate"] == pytest.approx(0.20)
    assert census_res["upper_bound"] == pytest.approx(0.20)
    assert census_res["certified"] is True
    assert census_res["repeat_error_rate"] == pytest.approx(0.10)
    assert census_res["errors_per_100_reviews"] == pytest.approx(20.0)
    assert census_res["total_expert_hours"] == pytest.approx(0.5)
    assert census_res["errors_per_expert_hour"] == pytest.approx(4.0)

    # 2. Seeded Monte Carlo empirical coverage check across 160 skewed PPS draws (N=120, n=36)
    population = [
        ScoredUnit(
            unit_key=f"item-{idx}",
            dataset_item_ids=(idx + 1,),
            utility=(0.95 if idx < 24 else 0.05 + (idx % 5) * 0.02),
            predicted_minutes=1.0,
            stratum=None,
            reason={},
        )
        for idx in range(120)
    ]
    # True error rate: 10 high-utility errors + 2 low-utility tail errors = 12 / 120 = 0.10
    true_outcomes = {
        f"item-{idx}": (1.0 if (idx < 10 or idx in {70, 105}) else 0.0)
        for idx in range(120)
    }
    true_rate = sum(true_outcomes.values()) / len(population)
    assert true_rate == pytest.approx(0.10)

    covered = 0
    hajek_estimates = []
    trials = 160
    for trial_seed in range(1, trials + 1):
        draw = pps.sample(
            population,
            budget=SamplingBudget(budget_mode="count", max_units=36),
            seed=10_000 + trial_seed,
            epsilon_floor=0.10,
        )
        cert = ipw_cert.evaluate(
            draw,
            outcomes={s.unit.unit_key: true_outcomes[s.unit.unit_key] for s in draw},
            total_eligible_units=len(population),
            parameters={"confidence_level": 0.95, "epsilon_floor": 0.10},
        )
        hajek_estimates.append(cert["hajek_estimate"])
        if cert["upper_bound"] + 1e-12 >= true_rate:
            covered += 1

    empirical_coverage = covered / trials
    mean_hajek = sum(hajek_estimates) / trials
    assert empirical_coverage >= 0.95
    assert abs(mean_hajek - true_rate) < 0.025


def test_blast_radius_certificate_and_stopping_criteria_end_to_end_via_api(client, db):
    from al_medlit.workspace import service as workspace_service

    project = _create_project(client, "blast-radius-and-stopping-e2e")
    pid = project["id"]
    ws_id = project["workspace_id"]

    annotator = _make_user(db, "cert-annotator")
    trainer = _make_user(db, "cert-trainer")
    manager = _make_user(db, "cert-manager")
    workspace_service.add_member(db, ws_id, annotator.id, role="annotator")
    workspace_service.add_member(db, ws_id, trainer.id, role="trainer")
    workspace_service.add_member(db, ws_id, manager.id, role="manager")
    db.commit()

    annotator_headers = _headers_for(annotator)
    trainer_headers = _headers_for(trainer)
    manager_headers = _headers_for(manager)

    td = client.post(
        "/api/tasks",
        json={"project_id": pid, "key": "audit-cls", "name": "Audit Cls"},
        headers=manager_headers,
    ).json()
    tv = client.post(
        "/api/tasks/versions",
        json={
            "project_id": pid,
            "task_definition_id": td["id"],
            "task_kind": "classification",
            "input_schema": {"type": "object"},
            "output_schema": {"type": "string", "enum": ["pos", "neg"]},
        },
        headers=manager_headers,
    ).json()

    # 20 working items across 10 groups of 2 + 2 reserve items (N_items = 20, N_groups = 10)
    raw_items = [
        {
            "stable_key": f"w_{i:02d}",
            "group_key": f"grp_{i // 2:02d}",
            "payload": {"text": f"Passage {i}"},
        }
        for i in range(20)
    ] + [
        {
            "stable_key": "res_01",
            "group_key": "grp_res",
            "payload": {"text": "Reserve 1"},
        },
        {
            "stable_key": "res_02",
            "group_key": "grp_res",
            "payload": {"text": "Reserve 2"},
        },
    ]
    ds = _create_dataset(client, pid, "Audit Corpus", "upload")
    dv = client.post(
        "/api/datasets/versions",
        json={
            "project_id": pid,
            "dataset_id": ds["id"],
            "source_revision": "v1",
            "source_format": "jsonl",
            "items": raw_items,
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
    assignments = {f"w_{i:02d}": "working" for i in range(20)}
    assignments["res_01"] = "reserve"
    assignments["res_02"] = "reserve"
    split_map = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "name": "audit-3pool",
            "strategy": "explicit",
            "assignments": assignments,
            "protected_splits": [],
            "pool_policy": {
                "working_splits": ["working"],
                "check_splits": [],
                "reserve_splits": ["reserve"],
            },
        },
        headers=manager_headers,
    ).json()

    # Prior FeedbackSet v_t: all predicted "neg"
    prior_fb = _manual_feedback_set(
        client,
        project_id=pid,
        dataset_version_id=dv["id"],
        task_version_id=tv["id"],
        candidates=[
            {"dataset_item_id": items[k]["id"], "output": "neg", "score": 0.8}
            for k in items
        ],
    )

    # The repair later changes only w_16..w_19; Round 1 audits the other 16 working items.
    changed_keys = {"w_16", "w_17", "w_18", "w_19"}

    # Round 1: Certified audit of the 16 working items outside the later blast radius
    r1_sel_run = client.post(
        "/api/selection-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "feedback_set_version_id": prior_fb["id"],
            "split_map_id": split_map["id"],
            "operating_mode": "certified_audit",
            "strategy": "uncertainty",
            "eligibility_filter": {"exclude_stable_keys": sorted(changed_keys)},
            # Leave two items unreviewed for the deterministic round at the end.
            "parameters": {"limit": 14, "epsilon_floor": 0.5},
            "seed": 11,
        },
        headers=manager_headers,
    ).json()
    r1_sel_set = client.post(
        f"/api/projects/{pid}/selection-runs/{r1_sel_run['id']}/materialize",
        headers=manager_headers,
    ).json()
    r1 = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "Certified Audit Round 1",
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "selection_set_version_id": r1_sel_set["id"],
            "feedback_set_version_id": prior_fb["id"],
            "assistance_policy": "immediate_suggestions",
            "annotator_user_ids": [annotator.id],
        },
        headers=manager_headers,
    ).json()
    client.post(
        f"/api/rounds/{r1['id']}/transition",
        params={"project_id": pid},
        json={"status": "open"},
        headers=manager_headers,
    )
    r1_round_items = client.get(
        f"/api/rounds/{r1['id']}/items",
        params={"project_id": pid},
        headers=manager_headers,
    ).json()

    # Suppose ONLY w_00 and w_01 had errors under v_t; the rest of Round 1 is clean ("neg").
    error_item_ids = {items["w_00"]["id"], items["w_01"]["id"]}
    for ri in r1_round_items:
        is_err = ri["dataset_item_id"] in error_item_ids
        dec = client.post(
            "/api/rounds/decisions",
            json={
                "project_id": pid,
                "round_item_id": ri["id"],
                "output": "pos" if is_err else "neg",
                "decision_kind": "correction" if is_err else "annotation",
                "review_origin": "protocol_sampled",
                "active_review_seconds": 60.0,
            },
            headers=annotator_headers,
        )
        assert dec.status_code == 201, dec.text

    # Pipeline repair produces Current FeedbackSet v_{t+1}:
    # ONLY 4 of 20 working items (w_16..w_19, 20% blast radius!) changed output from "neg" -> "pos";
    # 16 of 20 working items (w_00..w_15, 80% unchanged!) have v_{t+1}(x) == v_t(x) == "neg"!
    current_fb = _manual_feedback_set(
        client,
        project_id=pid,
        dataset_version_id=dv["id"],
        task_version_id=tv["id"],
        candidates=[
            {
                "dataset_item_id": items[k]["id"],
                "output": "pos" if k in changed_keys else "neg",
                "score": 0.85,
            }
            for k in items
        ],
    )

    # Submit & close Round 1, then sample all 4 changed Delta items in Round 2
    r2_sel_run = client.post(
        "/api/selection-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "feedback_set_version_id": current_fb["id"],
            "split_map_id": split_map["id"],
            "operating_mode": "certified_audit",
            "strategy": "all",
            "eligibility_filter": {"include_stable_keys": sorted(changed_keys)},
            "parameters": {"epsilon_floor": 0.5},
            "seed": 22,
        },
        headers=manager_headers,
    ).json()
    # Create manual certified SelectionSet on all 4 Delta items (census of Delta: p_u = 1.0!)
    # First close Round 1 so none of changed_keys are reserved in an open round
    r1_decisions = client.get(
        f"/api/rounds/{r1['id']}/decisions",
        params={"project_id": pid},
        headers=annotator_headers,
    ).json()
    client.post(
        "/api/rounds/submissions",
        json={
            "project_id": pid,
            "annotation_round_id": r1["id"],
            "decision_ids": [d["id"] for d in r1_decisions],
        },
        headers=annotator_headers,
    )
    client.post(
        f"/api/rounds/{r1['id']}/transition",
        params={"project_id": pid},
        json={"status": "closed"},
        headers=manager_headers,
    )

    r2_sel_set = client.post(
        "/api/selection-runs/sets",
        json={
            "project_id": pid,
            "selection_run_id": r2_sel_run["id"],
            "items": [
                {
                    "dataset_item_id": items[k]["id"],
                    "rank": idx,
                    "score": 1.0,
                    "probability": 1.0,
                    "reason": {"sampling_law": "poisson_pps", "ipw_weight": 1.0},
                }
                for idx, k in enumerate(sorted(changed_keys), start=1)
            ],
        },
        headers=manager_headers,
    )
    assert r2_sel_set.status_code == 201, r2_sel_set.text

    r2 = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "Post-Repair Blast-Radius Round 2",
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "selection_set_version_id": r2_sel_set.json()["id"],
            "feedback_set_version_id": current_fb["id"],
            "assistance_policy": "immediate_suggestions",
            "annotator_user_ids": [annotator.id],
        },
        headers=manager_headers,
    ).json()
    client.post(
        f"/api/rounds/{r2['id']}/transition",
        params={"project_id": pid},
        json={"status": "open"},
        headers=manager_headers,
    )
    for ri in client.get(
        f"/api/rounds/{r2['id']}/items",
        params={"project_id": pid},
        headers=manager_headers,
    ).json():
        # Post-repair predictions ("pos") on all 4 changed items are now 100% correct!
        dec = client.post(
            "/api/rounds/decisions",
            json={
                "project_id": pid,
                "round_item_id": ri["id"],
                "output": "pos",
                "review_origin": "protocol_sampled",
                "active_review_seconds": 45.0,
            },
            headers=annotator_headers,
        )
        assert dec.status_code == 201, dec.text

    # Certificates need a closed round: finalize and close Round 2 first.
    r2_decs = client.get(
        f"/api/rounds/{r2['id']}/decisions",
        params={"project_id": pid},
        headers=annotator_headers,
    ).json()
    client.post(
        "/api/rounds/submissions",
        json={
            "project_id": pid,
            "annotation_round_id": r2["id"],
            "decision_ids": [d["id"] for d in r2_decs],
        },
        headers=annotator_headers,
    )
    client.post(
        f"/api/rounds/{r2['id']}/transition",
        params={"project_id": pid},
        json={"status": "closed"},
        headers=manager_headers,
    )

    # Authorization guard: annotator receives 403 on POST /projects/{pid}/certificates/evaluate
    eval_url = f"/api/projects/{pid}/certificates/evaluate"
    assert (
        client.post(
            eval_url,
            json={"round_ids": [r1["id"]]},
            headers=annotator_headers,
        ).status_code
        == 403
    )

    # Trainer succeeds! Evaluate IPW + Blast-Radius + Stopping Criteria
    eval_resp = client.post(
        eval_url,
        json={
            "round_ids": [r2["id"]],
            "prior_round_ids": [r1["id"]],
            "split_map_id": split_map["id"],
            "prior_feedback_set_version_id": prior_fb["id"],
            "current_feedback_set_version_id": current_fb["id"],
            "confidence_level": 0.95,
            "target_error_ceiling": 0.45,
            "max_repeat_error_rate": 0.05,
            "flip_rate_plateau_threshold": 0.25,
            "max_expert_hours": 10.0,
        },
        headers=trainer_headers,
    )
    assert eval_resp.status_code == 200, eval_resp.text
    body = eval_resp.json()

    blast = body["blast_radius_certificate"]
    assert blast is not None
    assert blast["unchanged_count"] == 16
    assert blast["changed_count"] == 4
    assert blast["total_eligible_units"] == 20
    assert blast["unchanged_fraction"] == pytest.approx(0.80)
    assert blast["changed_fraction"] == pytest.approx(0.20)
    assert blast["estimated_labels_saved"] > 0
    assert blast["upper_bound"] == pytest.approx(
        0.80 * blast["unchanged_upper_bound"] + 0.20 * blast["changed_upper_bound"]
    )
    # Census on Delta (4 of 4 reviewed, 0 errors) -> changed_upper_bound == 0.0!
    assert blast["changed_upper_bound"] == pytest.approx(0.0)

    stop = body["stopping_criteria"]
    assert stop["should_stop"] is True
    assert stop["criteria"]["target_error_ceiling"]["status"] == "met"
    assert stop["criteria"]["max_repeat_error_rate"]["status"] == "met"
    assert stop["criteria"]["flip_rate_plateau_threshold"]["status"] == "met"
    assert stop["criteria"]["max_expert_hours"]["status"] == "within_budget"

    # Round 1 sampled items, so a group-level certificate would misstate its probabilities.
    grp_resp = client.post(
        eval_url,
        json={"round_ids": [r1["id"]], "split_map_id": split_map["id"], "unit_mode": "group"},
        headers=trainer_headers,
    )
    assert grp_resp.status_code == 422, grp_resp.text
    assert "unit_mode" in grp_resp.text

    # Budget-exhausted stopping on Round 1's item-level certificate
    grp_resp = client.post(
        eval_url,
        json={
            "round_ids": [r1["id"]],
            "split_map_id": split_map["id"],
            "target_error_ceiling": 0.001,  # impossible ceiling
            "max_expert_hours": 0.01,  # 14 * 60s = 0.233h >= 0.01h -> budget exhausted!
        },
        headers=trainer_headers,
    )
    assert grp_resp.status_code == 200, grp_resp.text
    grp_body = grp_resp.json()
    # Round 1's recorded pool holds the 16 items outside the blast radius.
    assert grp_body["ipw_error_certificate"]["total_eligible_units"] == 16
    assert grp_body["stopping_criteria"]["should_stop"] is True
    assert grp_body["stopping_criteria"]["criteria"]["target_error_ceiling"]["status"] == "unmet"
    assert grp_body["stopping_criteria"]["criteria"]["max_expert_hours"]["status"] == "exhausted"

    # Also verify deterministic_top_k round is rejected with 422 by /certificates/evaluate!
    det_run = client.post(
        "/api/selection-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "feedback_set_version_id": current_fb["id"],
            "split_map_id": split_map["id"],
            "operating_mode": "rapid_exploration",
            "strategy": "uncertainty",
            "parameters": {"limit": 2, "sampling_law": "deterministic_top_k"},
        },
        headers=manager_headers,
    ).json()
    det_set = client.post(
        f"/api/projects/{pid}/selection-runs/{det_run['id']}/materialize",
        headers=manager_headers,
    ).json()
    det_round = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "Deterministic Uncertifiable Round",
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "selection_set_version_id": det_set["id"],
            "feedback_set_version_id": current_fb["id"],
            "assistance_policy": "immediate_suggestions",
            "annotator_user_ids": [annotator.id],
        },
        headers=manager_headers,
    ).json()
    client.post(
        f"/api/rounds/{det_round['id']}/transition",
        params={"project_id": pid},
        json={"status": "open"},
        headers=manager_headers,
    )
    det_ri = client.get(
        f"/api/rounds/{det_round['id']}/items",
        params={"project_id": pid},
        headers=manager_headers,
    ).json()[0]
    client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": det_ri["id"],
            "output": "neg",
        },
        headers=annotator_headers,
    )
    det_eval = client.post(
        eval_url,
        json={"round_ids": [det_round["id"]], "split_map_id": split_map["id"]},
        headers=trainer_headers,
    )
    assert det_eval.status_code == 422, det_eval.text

    # Cross-project round_ids and feedback_set_version_ids return uniform 404
    other_project = _create_project(client, "foreign-cert-project")
    foreign_round_resp = client.post(
        eval_url,
        json={"round_ids": [999999]},
        headers=trainer_headers,
    )
    assert foreign_round_resp.status_code == 404
    other_eval_url = f"/api/projects/{other_project['id']}/certificates/evaluate"
    cross_resp = client.post(
        other_eval_url,
        json={"round_ids": [r1["id"]]},
    )
    missing_resp = client.post(
        other_eval_url,
        json={"round_ids": [999999]},
    )
    assert cross_resp.status_code == 404
    assert missing_resp.status_code == 404
    assert cross_resp.json() == missing_resp.json()


def test_ipw_certificate_rejects_missing_unknown_or_item_forged_sampling_law(client):
    ipw_cert = certificate_evaluators.get("ipw_error_certificate")

    # 1. Missing sampling_law in both sampling_metadata and unit.reason -> ValidationError
    missing_law_unit = SampledUnit(
        unit=ScoredUnit(
            unit_key="u-missing-law",
            dataset_item_ids=(1,),
            utility=0.8,
            predicted_minutes=1.0,
            stratum=None,
            reason={},
        ),
        rank=1,
        inclusion_probability=0.5,
        ipw_weight=2.0,
        sampling_metadata={},
    )
    with pytest.raises(ValidationError, match="sampling_law|certified"):
        ipw_cert.evaluate(
            [missing_law_unit],
            outcomes={"u-missing-law": 0.0},
            total_eligible_units=4,
        )

    # 2. Unknown / unregistered sampling_law -> ValidationError
    unknown_law_unit = SampledUnit(
        unit=ScoredUnit(
            unit_key="u-unknown-law",
            dataset_item_ids=(1,),
            utility=0.8,
            predicted_minutes=1.0,
            stratum=None,
            reason={"sampling_law": "unregistered_custom_pps"},
        ),
        rank=1,
        inclusion_probability=0.5,
        ipw_weight=2.0,
        sampling_metadata={"sampling_law": "unregistered_custom_pps"},
    )
    with pytest.raises(ValidationError, match="unregistered_custom_pps|unknown|certified"):
        ipw_cert.evaluate(
            [unknown_law_unit],
            outcomes={"u-unknown-law": 0.0},
            total_eligible_units=4,
        )

    # 3. Manual SelectionSet item forging reason={"sampling_law": "poisson_pps"} on a
    # rapid_exploration / deterministic_top_k SelectionRun MUST still be rejected with 422!
    project = _create_project(client, "forged-item-sampling-law-guard")
    pid = project["id"]
    td = client.post(
        "/api/tasks",
        json={"project_id": pid, "key": "cls-forge", "name": "Cls Forge"},
    ).json()
    tv = client.post(
        "/api/tasks/versions",
        json={
            "project_id": pid,
            "task_definition_id": td["id"],
            "task_kind": "classification",
            "input_schema": {"type": "object"},
            "output_schema": {"type": "string", "enum": ["pos", "neg"]},
        },
    ).json()
    ds = _create_dataset(client, pid, "Forge DS", "upload")
    dv = client.post(
        "/api/datasets/versions",
        json={
            "project_id": pid,
            "dataset_id": ds["id"],
            "source_revision": "v1",
            "source_format": "jsonl",
            "items": [
                {"stable_key": "w1", "payload": {"text": "Alpha"}},
                {"stable_key": "w2", "payload": {"text": "Beta"}},
                {"stable_key": "r1", "payload": {"text": "Reserve"}},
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
            "name": "forge-split",
            "strategy": "explicit",
            "assignments": {"w1": "working", "w2": "working", "r1": "reserve"},
            "protected_splits": [],
            "pool_policy": {
                "working_splits": ["working"],
                "check_splits": [],
                "reserve_splits": ["reserve"],
            },
        },
    ).json()

    uncertified_run = client.post(
        "/api/selection-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "split_map_id": split_map["id"],
            "operating_mode": "rapid_exploration",
            "strategy": "random",
            "parameters": {"sampling_law": "deterministic_top_k"},
        },
    ).json()
    forged_set = client.post(
        "/api/selection-runs/sets",
        json={
            "project_id": pid,
            "selection_run_id": uncertified_run["id"],
            "items": [
                {
                    "dataset_item_id": items["w1"]["id"],
                    "rank": 1,
                    "score": 1.0,
                    "probability": 0.5,
                    "reason": {"sampling_law": "poisson_pps", "ipw_weight": 2.0},
                }
            ],
        },
    )
    assert forged_set.status_code == 201, forged_set.text
    forged_round = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "Forged Item Law Round",
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "selection_set_version_id": forged_set.json()["id"],
            "assistance_policy": "blind",
            "open_to_all_annotators": True,
        },
    ).json()
    client.post(
        f"/api/rounds/{forged_round['id']}/transition",
        params={"project_id": pid},
        json={"status": "open"},
    )
    ri = client.get(
        f"/api/rounds/{forged_round['id']}/items",
        params={"project_id": pid},
    ).json()[0]
    client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": ri["id"],
            "output": "pos",
        },
    )
    forged_eval = client.post(
        f"/api/projects/{pid}/certificates/evaluate",
        json={"round_ids": [forged_round["id"]], "split_map_id": split_map["id"]},
    )
    assert forged_eval.status_code == 422, forged_eval.text


def test_certificate_repeat_errors_support_errors_list_training_actions_and_domain_filtering(
    client,
):
    project = _create_project(client, "repeat-errors-training-action-and-domain")
    pid = project["id"]
    td = client.post(
        "/api/tasks",
        json={"project_id": pid, "key": "cls-rep", "name": "Cls Repeat"},
    ).json()
    tv = client.post(
        "/api/tasks/versions",
        json={
            "project_id": pid,
            "task_definition_id": td["id"],
            "task_kind": "classification",
            "input_schema": {"type": "object"},
            "output_schema": {"type": "string", "enum": ["pos", "neg"]},
        },
    ).json()
    ds = _create_dataset(client, pid, "Repeat DS", "upload")
    dv = client.post(
        "/api/datasets/versions",
        json={
            "project_id": pid,
            "dataset_id": ds["id"],
            "source_revision": "v1",
            "source_format": "jsonl",
            "items": [
                {"stable_key": "w1", "payload": {"text": "Working item 1"}},
                {"stable_key": "w2", "payload": {"text": "Working item 2"}},
                {"stable_key": "tr_out", "payload": {"text": "Out-of-working train item"}},
                {"stable_key": "res1", "payload": {"text": "Reserve item"}},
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

    # Broad split map includes tr_out in pool so a round can sample w1 + tr_out legitimately
    broad_split = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "name": "broad-split",
            "strategy": "explicit",
            "assignments": {
                "w1": "pool",
                "w2": "pool",
                "tr_out": "pool",
                "res1": "reserve",
            },
            "protected_splits": [],
            "pool_policy": {
                "working_splits": ["pool"],
                "check_splits": [],
                "reserve_splits": ["reserve"],
            },
        },
    ).json()

    # Narrow evaluation split map restricts working_splits to ["working"] (only w1, w2; N=2)
    narrow_split = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "name": "narrow-working-split",
            "strategy": "explicit",
            "assignments": {
                "w1": "working",
                "w2": "working",
                "tr_out": "train",
                "res1": "reserve",
            },
            "protected_splits": [],
            "pool_policy": {
                "working_splits": ["working"],
                "check_splits": [],
                "reserve_splits": ["reserve"],
            },
        },
    ).json()

    # ErrorPattern repaired ONLY via completed TrainingAction (no GuidelineAtom!)
    pat = client.post(
        "/api/co-learning/error-guideline/patterns",
        json={
            "project_id": pid,
            "task_type": "classification",
            "error_type": "label_confusion",
            "description": "Recurring label confusion",
        },
    ).json()
    action = client.post(
        "/api/co-learning/error-guideline/training-actions",
        json={
            "project_id": pid,
            "error_pattern_id": pat["id"],
            "action_type": "add_hard_examples",
            "target_model": "cls_model",
            "status": "completed",
        },
    )
    assert action.status_code == 200, action.text

    sel_run = client.post(
        "/api/selection-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "split_map_id": broad_split["id"],
            "operating_mode": "certified_audit",
            "strategy": "all",
            "parameters": {"epsilon_floor": 0.5},
        },
    ).json()
    sel_set = client.post(
        f"/api/projects/{pid}/selection-runs/{sel_run['id']}/materialize"
    ).json()
    rnd = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "Domain & Repeat Check Round",
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "selection_set_version_id": sel_set["id"],
            "assistance_policy": "blind",
            "open_to_all_annotators": True,
        },
    ).json()
    client.post(
        f"/api/rounds/{rnd['id']}/transition",
        params={"project_id": pid},
        json={"status": "open"},
    )
    r_items = {
        ri["dataset_item_id"]: ri
        for ri in client.get(
            f"/api/rounds/{rnd['id']}/items",
            params={"project_id": pid},
        ).json()
    }

    # w1: repeat error supplied via structured error_tags["errors"] list!
    client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": r_items[items["w1"]["id"]]["id"],
            "output": "pos",
            "decision_kind": "correction",
            "error_tags": {
                "errors": [{"error_type": "label_confusion", "causal_stage": "classifier"}]
            },
        },
    )
    # w2: clean. A blind round has no prediction to compare with, so the reviewer
    # records the outcome explicitly; a bare decision is not evidence of correctness.
    client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": r_items[items["w2"]["id"]]["id"],
            "output": "neg",
            "error_tags": {"error_found": False},
        },
    )
    # tr_out: outside narrow_split's working_splits -> must be filtered out of IPW review count!
    client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": r_items[items["tr_out"]["id"]]["id"],
            "output": "pos",
            "decision_kind": "correction",
            "error_tags": {"error_found": True},
        },
    )
    decisions = client.get(f"/api/rounds/{rnd['id']}/decisions", params={"project_id": pid}).json()
    assert client.post(
        "/api/rounds/submissions",
        json={
            "project_id": pid,
            "annotation_round_id": rnd["id"],
            "decision_ids": [d["id"] for d in decisions],
        },
    ).status_code == 201
    assert client.post(
        f"/api/rounds/{rnd['id']}/transition",
        params={"project_id": pid},
        json={"status": "closed"},
    ).status_code == 200

    eval_resp = client.post(
        f"/api/projects/{pid}/certificates/evaluate",
        json={"round_ids": [rnd["id"]], "split_map_id": narrow_split["id"]},
    )
    assert eval_resp.status_code == 200, eval_resp.text
    cert = eval_resp.json()["ipw_error_certificate"]
    assert cert["total_eligible_units"] == 2
    assert cert["reviewed_unit_count"] == 2
    assert cert["point_estimate"] == pytest.approx(0.5)
    assert cert["repeat_error_count"] == pytest.approx(1.0)
    assert cert["repeat_error_rate"] == pytest.approx(0.5)


def test_certificates_reject_rapid_exploration_forged_pps_and_invalid_epsilon_floors(
    client, db
):
    ipw_cert = certificate_evaluators.get("ipw_error_certificate")
    blast_cert = certificate_evaluators.get("blast_radius_certificate")

    def _make_unit(
        key: str = "u-1",
        *,
        sampling_metadata: dict | None = None,
    ) -> SampledUnit:
        meta = {"sampling_law": "poisson_pps"}
        if sampling_metadata is not None:
            meta.update(sampling_metadata)
        return SampledUnit(
            unit=ScoredUnit(
                unit_key=key,
                dataset_item_ids=(1,),
                utility=0.7,
                predicted_minutes=1.0,
                stratum=None,
                reason={"sampling_law": "poisson_pps"},
            ),
            rank=1,
            inclusion_probability=0.5,
            ipw_weight=2.0,
            sampling_metadata=meta,
        )

    valid_unit = _make_unit("u-valid", sampling_metadata={"min_inclusion_probability": 0.25})
    valid_delta = _make_unit("u-delta", sampling_metadata={"min_inclusion_probability": 0.25})

    # (b1) Reject invalid parameters["epsilon_floor"] in ipw_error_certificate
    for bad_eps in (0.0, -0.1, 1.05, True, False, None, "0.1", float("nan"), float("inf")):
        with pytest.raises(ValidationError, match="epsilon_floor"):
            ipw_cert.evaluate(
                [valid_unit],
                outcomes={"u-valid": 0.0},
                total_eligible_units=4,
                parameters={"epsilon_floor": bad_eps},
            )

    # (b2) Reject invalid sampling_metadata["epsilon_floor"] & ["min_inclusion_probability"]
    for meta_key in ("epsilon_floor", "min_inclusion_probability"):
        for bad_val in (0.0, -0.05, 1.2, True, "0.2", None, float("nan")):
            bad_unit = _make_unit("u-bad-meta", sampling_metadata={meta_key: bad_val})
            with pytest.raises(ValidationError, match=meta_key):
                ipw_cert.evaluate(
                    [bad_unit],
                    outcomes={"u-bad-meta": 0.0},
                    total_eligible_units=4,
                )

    # (b3) Reject invalid parameters["epsilon_floor"] and metadata floors in blast_radius_cert
    for bad_eps in (0.0, -0.1, 1.1, True, None, "0.05", float("nan")):
        with pytest.raises(ValidationError, match="epsilon_floor"):
            blast_cert.evaluate(
                [valid_delta],
                outcomes={"u-delta": 0.0},
                total_eligible_units=4,
                parameters={
                    "unchanged_unit_keys": {"u-valid"},
                    "changed_unit_keys": {"u-delta", "u-d2", "u-d3"},
                    "unchanged_count": 1,
                    "changed_count": 3,
                    "prior_sampled_units": [valid_unit],
                    "prior_outcomes": {"u-valid": 0.0},
                    "epsilon_floor": bad_eps,
                },
            )

    bad_meta_delta = _make_unit("u-delta", sampling_metadata={"epsilon_floor": 0.0})
    with pytest.raises(ValidationError, match="epsilon_floor"):
        blast_cert.evaluate(
            [bad_meta_delta],
            outcomes={"u-delta": 0.0},
            total_eligible_units=2,
            parameters={
                "unchanged_unit_keys": {"u-valid"},
                "changed_unit_keys": {"u-delta"},
                "unchanged_count": 1,
                "changed_count": 1,
                "prior_sampled_units": [valid_unit],
                "prior_outcomes": {"u-valid": 0.0},
            },
        )

    # (a) rapid_exploration round with poisson_pps in BOTH SelectionRun.parameters and manual
    # SelectionSet item reason MUST still be rejected with 422!
    project = _create_project(client, "rapid-exploration-forged-pps-mode-guard")
    pid = project["id"]
    td = client.post(
        "/api/tasks",
        json={"project_id": pid, "key": "cls-mode-guard", "name": "Cls Mode Guard"},
    ).json()
    tv = client.post(
        "/api/tasks/versions",
        json={
            "project_id": pid,
            "task_definition_id": td["id"],
            "task_kind": "classification",
            "input_schema": {"type": "object"},
            "output_schema": {"type": "string", "enum": ["pos", "neg"]},
        },
    ).json()
    ds = _create_dataset(client, pid, "Mode Guard DS", "upload")
    dv = client.post(
        "/api/datasets/versions",
        json={
            "project_id": pid,
            "dataset_id": ds["id"],
            "source_revision": "v1",
            "source_format": "jsonl",
            "items": [
                {"stable_key": "w1", "payload": {"text": "One"}},
                {"stable_key": "w2", "payload": {"text": "Two"}},
                {"stable_key": "r1", "payload": {"text": "Reserve"}},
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
            "name": "mode-guard-split",
            "strategy": "explicit",
            "assignments": {"w1": "working", "w2": "working", "r1": "reserve"},
            "protected_splits": [],
            "pool_policy": {
                "working_splits": ["working"],
                "check_splits": [],
                "reserve_splits": ["reserve"],
            },
        },
    ).json()

    rapid_pps_run = client.post(
        "/api/selection-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "split_map_id": split_map["id"],
            "operating_mode": "rapid_exploration",
            "strategy": "random",
            "parameters": {"sampling_law": "poisson_pps", "epsilon_floor": 0.5},
        },
    ).json()
    rapid_pps_set = client.post(
        "/api/selection-runs/sets",
        json={
            "project_id": pid,
            "selection_run_id": rapid_pps_run["id"],
            "items": [
                {
                    "dataset_item_id": items["w1"]["id"],
                    "rank": 1,
                    "score": 1.0,
                    "probability": 0.5,
                    "reason": {"sampling_law": "poisson_pps", "ipw_weight": 2.0},
                }
            ],
        },
    )
    assert rapid_pps_set.status_code == 201, rapid_pps_set.text
    rapid_round = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "Rapid Exploration Forged PPS Round",
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "selection_set_version_id": rapid_pps_set.json()["id"],
            "assistance_policy": "blind",
            "open_to_all_annotators": True,
        },
    ).json()
    client.post(
        f"/api/rounds/{rapid_round['id']}/transition",
        params={"project_id": pid},
        json={"status": "open"},
    )
    ri = client.get(
        f"/api/rounds/{rapid_round['id']}/items",
        params={"project_id": pid},
    ).json()[0]
    client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": ri["id"],
            "output": "pos",
        },
    )
    rapid_eval = client.post(
        f"/api/projects/{pid}/certificates/evaluate",
        json={"round_ids": [rapid_round["id"]], "split_map_id": split_map["id"]},
    )
    assert rapid_eval.status_code == 422, rapid_eval.text

    # Also verify certified_audit SelectionRun with epsilon_floor <= 0 in manual SelectionSet is 422
    from al_medlit.workflow import models

    zero_eps_create = client.post(
        "/api/selection-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "split_map_id": split_map["id"],
            "operating_mode": "certified_audit",
            "strategy": "random",
            "parameters": {"sampling_law": "poisson_pps", "epsilon_floor": 0.0},
        },
    )
    assert zero_eps_create.status_code == 422

    # Even if a SelectionRun row in DB carries epsilon_floor <= 0, _extract_reviews_from_rounds
    # rejects it with 422!
    audit_run = client.post(
        "/api/selection-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "split_map_id": split_map["id"],
            "operating_mode": "certified_audit",
            "strategy": "random",
            "parameters": {"sampling_law": "poisson_pps", "epsilon_floor": 0.5},
        },
    ).json()
    zero_eps_set = client.post(
        "/api/selection-runs/sets",
        json={
            "project_id": pid,
            "selection_run_id": audit_run["id"],
            "items": [
                {
                    "dataset_item_id": items["w2"]["id"],
                    "rank": 1,
                    "score": 1.0,
                    "probability": 0.5,
                    "reason": {"sampling_law": "poisson_pps", "ipw_weight": 2.0},
                }
            ],
        },
    )
    assert zero_eps_set.status_code == 201, zero_eps_set.text
    orm_audit_run = db.get(models.SelectionRun, audit_run["id"])
    orm_audit_run.parameters = {"sampling_law": "poisson_pps", "epsilon_floor": 0.0}
    db.commit()
    zero_eps_round = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "Zero Epsilon Certified Audit Round",
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "selection_set_version_id": zero_eps_set.json()["id"],
            "assistance_policy": "blind",
            "open_to_all_annotators": True,
        },
    ).json()
    client.post(
        f"/api/rounds/{zero_eps_round['id']}/transition",
        params={"project_id": pid},
        json={"status": "open"},
    )
    ri2 = client.get(
        f"/api/rounds/{zero_eps_round['id']}/items",
        params={"project_id": pid},
    ).json()[0]
    client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": ri2["id"],
            "output": "neg",
        },
    )
    zero_eps_eval = client.post(
        f"/api/projects/{pid}/certificates/evaluate",
        json={"round_ids": [zero_eps_round["id"]], "split_map_id": split_map["id"]},
    )
    assert zero_eps_eval.status_code == 422, zero_eps_eval.text



# ---------------------------------------------------------------------------
# Certificate integrity helpers (codebase review, Phase 1)
# ---------------------------------------------------------------------------


def _cert_setup(client, name, n, *, groups=None, splits=None, output_schema=None):
    project = _create_project(client, name)
    pid = project["id"]
    td = client.post("/api/tasks", json={"project_id": pid, "key": "k", "name": "K"}).json()
    tv = client.post(
        "/api/tasks/versions",
        json={
            "project_id": pid,
            "task_definition_id": td["id"],
            "task_kind": "classification",
            "input_schema": {"type": "object"},
            "output_schema": output_schema or {"type": "string", "enum": ["pos", "neg"]},
        },
    )
    assert tv.status_code == 201, tv.text
    ds = _create_dataset(client, pid, "DS", "upload")
    raw = [
        {
            "stable_key": f"w{i:04d}",
            "payload": {"text": f"Passage number {i}"},
            **({"group_key": groups(i)} if groups else {}),
        }
        for i in range(n)
    ]
    raw.append({"stable_key": "res", "payload": {"text": "Reserve"}})
    dv = client.post(
        "/api/datasets/versions",
        json={
            "project_id": pid,
            "dataset_id": ds["id"],
            "source_revision": "v1",
            "source_format": "jsonl",
            "items": raw,
        },
    )
    assert dv.status_code == 201, dv.text
    rows = {
        row["stable_key"]: row
        for row in client.get(
            "/api/datasets/items",
            params={"project_id": pid, "dataset_version_id": dv.json()["id"], "limit": 2000},
        ).json()
    }
    assignments = {f"w{i:04d}": (splits(i) if splits else "working") for i in range(n)}
    assignments["res"] = "reserve"
    working = sorted({value for value in assignments.values() if value != "reserve"})
    split_map = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": pid,
            "dataset_version_id": dv.json()["id"],
            "name": "s",
            "strategy": "explicit",
            "assignments": assignments,
            "protected_splits": [],
            "pool_policy": {
                "working_splits": working,
                "check_splits": [],
                "reserve_splits": ["reserve"],
            },
        },
    )
    assert split_map.status_code == 201, split_map.text
    return {
        "pid": pid,
        "tv": tv.json(),
        "dv": dv.json(),
        "rows": rows,
        "sm": split_map.json(),
        "key_by_id": {row["id"]: key for key, row in rows.items()},
    }


def _cert_feedback(client, ctx, output_for_key, explanation_for_key=None):
    return _manual_feedback_set(
        client,
        project_id=ctx["pid"],
        dataset_version_id=ctx["dv"]["id"],
        task_version_id=ctx["tv"]["id"],
        candidates=[
            {
                "dataset_item_id": row["id"],
                "output": output_for_key(key),
                "score": 0.8,
                "explanation": explanation_for_key(key) if explanation_for_key else {},
            }
            for key, row in ctx["rows"].items()
        ],
    )


def _cert_select(
    client,
    ctx,
    *,
    strategy="all",
    params=None,
    eligibility_filter=None,
    feedback_set_id=None,
    mode="certified_audit",
    seed=7,
    cycle_id=None,
):
    run = client.post(
        "/api/selection-runs",
        json={
            "project_id": ctx["pid"],
            "cycle_id": cycle_id,
            "dataset_version_id": ctx["dv"]["id"],
            "task_version_id": ctx["tv"]["id"],
            "split_map_id": ctx["sm"]["id"],
            "operating_mode": mode,
            "strategy": strategy,
            "parameters": params or {"epsilon_floor": 0.05},
            "eligibility_filter": eligibility_filter or {},
            "feedback_set_version_id": feedback_set_id,
            "seed": seed,
        },
    )
    assert run.status_code == 201, run.text
    materialized = client.post(
        f"/api/projects/{ctx['pid']}/selection-runs/{run.json()['id']}/materialize"
    )
    assert materialized.status_code == 201, materialized.text
    return materialized.json()


def _cert_open_round(
    client,
    ctx,
    selection_set,
    *,
    feedback_set_id=None,
    name="r",
    cycle_id=None,
    assistance_policy=None,
):
    created = client.post(
        "/api/rounds",
        json={
            "project_id": ctx["pid"],
            "cycle_id": cycle_id,
            "name": name,
            "dataset_version_id": ctx["dv"]["id"],
            "task_version_id": ctx["tv"]["id"],
            "selection_set_version_id": selection_set["id"],
            "feedback_set_version_id": feedback_set_id,
            "assistance_policy": assistance_policy
            or ("immediate_suggestions" if feedback_set_id else "blind"),
            "open_to_all_annotators": True,
        },
    )
    assert created.status_code == 201, created.text
    round_ = created.json()
    opened = client.post(
        f"/api/rounds/{round_['id']}/transition",
        params={"project_id": ctx["pid"]},
        json={"status": "open"},
    )
    assert opened.status_code == 200, opened.text
    round_items: list[dict] = []
    while True:
        page = client.get(
            f"/api/rounds/{round_['id']}/items",
            params={"project_id": ctx["pid"], "limit": 500, "offset": len(round_items)},
        ).json()
        if not page:
            break
        round_items += page
    return round_, round_items


def _cert_decide(client, ctx, round_item, output, **extra):
    response = client.post(
        "/api/rounds/decisions",
        json={
            "project_id": ctx["pid"],
            "round_item_id": round_item["id"],
            "output": output,
            **extra,
        },
    )
    assert response.status_code == 201, response.text
    return response.json()


def _cert_close(client, ctx, round_, decisions):
    submitted = client.post(
        "/api/rounds/submissions",
        json={
            "project_id": ctx["pid"],
            "annotation_round_id": round_["id"],
            "decision_ids": [decision["id"] for decision in decisions],
        },
    )
    assert submitted.status_code == 201, submitted.text
    closed = client.post(
        f"/api/rounds/{round_['id']}/transition",
        params={"project_id": ctx["pid"]},
        json={"status": "closed"},
    )
    assert closed.status_code == 200, closed.text


def _cert_evaluate(client, ctx, **body):
    return client.post(f"/api/projects/{ctx['pid']}/certificates/evaluate", json=body)


def test_materialized_set_records_exact_eligible_pool(client, db):
    from al_medlit.workflow import models

    ctx = _cert_setup(
        client,
        "recorded-pool",
        12,
        groups=lambda i: f"g{i // 2:02d}",
        splits=lambda i: "pool" if i < 8 else "train",
    )
    # w0000 is submitted in an earlier closed round, so it must leave the pool.
    first = _cert_select(
        client,
        ctx,
        eligibility_filter={"include_stable_keys": ["w0000"]},
    )
    round_, round_items = _cert_open_round(client, ctx, first)
    _cert_close(client, ctx, round_, [_cert_decide(client, ctx, round_items[0], "neg")])

    selection_set = _cert_select(
        client,
        ctx,
        eligibility_filter={"splits": ["pool"], "exclude_group_keys": ["g03"]},
    )
    assert "eligible_item_ids" not in selection_set

    stored = db.get(models.SelectionSetVersion, selection_set["id"])
    expected_keys = {"w0001", "w0002", "w0003", "w0004", "w0005"}
    assert stored.eligible_item_ids is not None
    assert {ctx["key_by_id"][item_id] for item_id in stored.eligible_item_ids} == expected_keys


def test_certificate_refuses_set_without_recorded_pool(client, db):
    from sqlalchemy import text

    ctx = _cert_setup(client, "legacy-pool", 4)
    selection_set = _cert_select(client, ctx)
    round_, round_items = _cert_open_round(client, ctx, selection_set)
    decisions = [
        _cert_decide(client, ctx, item, "neg", error_tags={"error_found": False})
        for item in round_items
    ]
    _cert_close(client, ctx, round_, decisions)
    # Simulate a set created before the pool was recorded (rows are immutable via the ORM).
    db.execute(
        text("UPDATE selection_set_versions SET eligible_item_ids = NULL WHERE id = :id"),
        {"id": selection_set["id"]},
    )
    db.commit()

    response = _cert_evaluate(client, ctx, round_ids=[round_["id"]])
    assert response.status_code == 422, response.text
    assert "run a new selection" in response.text.lower()


def test_blind_round_without_predictions_is_not_certifiable(client):
    ctx = _cert_setup(client, "blind-no-predictions", 4)
    selection_set = _cert_select(client, ctx)
    round_, round_items = _cert_open_round(client, ctx, selection_set)
    decisions = [_cert_decide(client, ctx, item, "neg") for item in round_items]
    _cert_close(client, ctx, round_, decisions)

    response = _cert_evaluate(client, ctx, round_ids=[round_["id"]])
    assert response.status_code == 422, response.text
    assert "4 of 4" in response.text


def test_partially_predicted_round_reports_missing_count(client):
    ctx = _cert_setup(client, "partial-predictions", 4)
    predicted = {"w0000", "w0001", "w0002"}
    feedback = _manual_feedback_set(
        client,
        project_id=ctx["pid"],
        dataset_version_id=ctx["dv"]["id"],
        task_version_id=ctx["tv"]["id"],
        candidates=[
            {"dataset_item_id": ctx["rows"][key]["id"], "output": "neg", "score": 0.8}
            for key in sorted(predicted)
        ],
    )
    selection_set = _cert_select(client, ctx)
    created = client.post(
        "/api/rounds",
        json={
            "project_id": ctx["pid"],
            "name": "blind with partial predictions",
            "dataset_version_id": ctx["dv"]["id"],
            "task_version_id": ctx["tv"]["id"],
            "selection_set_version_id": selection_set["id"],
            "feedback_set_version_id": feedback["id"],
            "assistance_policy": "blind",
            "open_to_all_annotators": True,
        },
    )
    assert created.status_code == 201, created.text
    round_ = created.json()
    assert client.post(
        f"/api/rounds/{round_['id']}/transition",
        params={"project_id": ctx["pid"]},
        json={"status": "open"},
    ).status_code == 200
    round_items = client.get(
        f"/api/rounds/{round_['id']}/items", params={"project_id": ctx["pid"]}
    ).json()
    decisions = [_cert_decide(client, ctx, item, "neg") for item in round_items]
    _cert_close(client, ctx, round_, decisions)

    response = _cert_evaluate(client, ctx, round_ids=[round_["id"]])
    assert response.status_code == 422, response.text
    assert "1 of 4" in response.text



def _cert_reviewed_round(client, ctx, *, error_keys=(), **select_kwargs):
    """Select, review every item with an explicit outcome tag, and close the round."""
    selection_set = _cert_select(client, ctx, **select_kwargs)
    round_, round_items = _cert_open_round(client, ctx, selection_set)
    decisions = []
    for item in round_items:
        wrong = ctx["key_by_id"][item["dataset_item_id"]] in error_keys
        decisions.append(
            _cert_decide(
                client, ctx, item, "pos" if wrong else "neg", error_tags={"error_found": wrong}
            )
        )
    _cert_close(client, ctx, round_, decisions)
    return round_


def test_single_review_cannot_certify_pool(client):
    ctx = _cert_setup(client, "single-review", 20)
    selection_set = _cert_select(client, ctx)
    round_, round_items = _cert_open_round(client, ctx, selection_set)
    _cert_decide(client, ctx, round_items[0], "neg", error_tags={"error_found": False})

    response = _cert_evaluate(client, ctx, round_ids=[round_["id"]], target_error_ceiling=0.0)
    assert response.status_code == 422, response.text


def test_open_round_is_refused(client):
    ctx = _cert_setup(client, "open-round", 3)
    selection_set = _cert_select(client, ctx)
    round_, round_items = _cert_open_round(client, ctx, selection_set)
    for item in round_items:
        _cert_decide(client, ctx, item, "neg", error_tags={"error_found": False})

    response = _cert_evaluate(client, ctx, round_ids=[round_["id"]])
    assert response.status_code == 422, response.text
    assert "closed" in response.text


def test_multiple_rounds_are_refused(client):
    ctx = _cert_setup(client, "multiple-rounds", 6)
    first = _cert_reviewed_round(
        client, ctx, eligibility_filter={"include_stable_keys": ["w0000", "w0001", "w0002"]}
    )
    second = _cert_reviewed_round(client, ctx)

    response = _cert_evaluate(client, ctx, round_ids=[first["id"], second["id"]])
    assert response.status_code == 422, response.text
    assert "one" in response.text.lower()


def test_cycle_with_two_rounds_is_refused(client):
    ctx = _cert_setup(client, "cycle-two-rounds", 6)
    cycle = client.post(
        "/api/cycles",
        json={
            "project_id": ctx["pid"],
            "name": "audit cycle",
            "task_version_id": ctx["tv"]["id"],
            "source_dataset_version_id": ctx["dv"]["id"],
            "operating_mode": "certified_audit",
            "feedback_sources": [{"producer_type": "rule", "name": "heuristic"}],
        },
    )
    assert cycle.status_code == 201, cycle.text
    cycle_id = cycle.json()["id"]
    for keys in (["w0000", "w0001", "w0002"], ["w0003", "w0004", "w0005"]):
        selection_set = _cert_select(
            client, ctx, eligibility_filter={"include_stable_keys": keys}, cycle_id=cycle_id
        )
        round_, round_items = _cert_open_round(client, ctx, selection_set, cycle_id=cycle_id)
        decisions = [
            _cert_decide(client, ctx, item, "neg", error_tags={"error_found": False})
            for item in round_items
        ]
        _cert_close(client, ctx, round_, decisions)

    response = _cert_evaluate(client, ctx, cycle_id=cycle_id)
    assert response.status_code == 422, response.text


def test_probability_one_with_unsampled_units_is_refused():
    ipw_cert = certificate_evaluators.get("ipw_error_certificate")
    units = [
        SampledUnit(
            unit=ScoredUnit(
                unit_key=f"u-{i}",
                dataset_item_ids=(i,),
                utility=0.5,
                predicted_minutes=1.0,
                stratum=None,
                reason={},
            ),
            rank=i,
            inclusion_probability=1.0,
            ipw_weight=1.0,
            sampling_metadata={"sampling_law": "poisson_pps", "epsilon_floor": 1.0},
        )
        for i in range(1, 6)
    ]
    outcomes = {f"u-{i}": 0.0 for i in range(1, 6)}
    with pytest.raises(ValidationError, match="probability 1"):
        ipw_cert.evaluate(units, outcomes=outcomes, total_eligible_units=10)
    with pytest.raises(ValidationError, match="more sampled units"):
        ipw_cert.evaluate(units, outcomes=outcomes, total_eligible_units=4)
    census = ipw_cert.evaluate(units, outcomes=outcomes, total_eligible_units=5)
    assert census["upper_bound"] == pytest.approx(0.0)


def test_checkpoint_only_finalization_is_counted(client):
    ctx = _cert_setup(client, "checkpoint-only", 3)
    feedback = _cert_feedback(client, ctx, lambda key: "neg")
    selection_set = _cert_select(client, ctx)
    round_, round_items = _cert_open_round(
        client,
        ctx,
        selection_set,
        feedback_set_id=feedback["id"],
        assistance_policy="reveal_after_first_pass",
    )
    decisions = [
        _cert_decide(client, ctx, item, "neg", is_initial_checkpoint=True) for item in round_items
    ]
    _cert_close(client, ctx, round_, decisions)

    response = _cert_evaluate(client, ctx, round_ids=[round_["id"]])
    assert response.status_code == 200, response.text
    assert response.json()["ipw_error_certificate"]["reviewed_unit_count"] == 3


def test_certificate_unit_mode_must_match_selection_run(client):
    ctx = _cert_setup(client, "unit-mode-match", 6, groups=lambda i: f"g{i // 3}")
    round_ = _cert_reviewed_round(client, ctx)

    response = _cert_evaluate(client, ctx, round_ids=[round_["id"]], unit_mode="group")
    assert response.status_code == 422, response.text
    assert "unit_mode" in response.text


def test_server_decides_review_origin_for_sampled_items(client):
    ctx = _cert_setup(client, "server-review-origin", 3)
    selection_set = _cert_select(client, ctx)
    _round, round_items = _cert_open_round(client, ctx, selection_set)
    response = client.post(
        "/api/rounds/decisions",
        json={
            "project_id": ctx["pid"],
            "round_item_id": round_items[0]["id"],
            "output": "pos",
            "review_origin": "opportunistic",
        },
    )
    assert response.status_code == 422, response.text


def test_ipw_interval_covers_known_error_rate_in_simulation():
    ipw_cert = certificate_evaluators.get("ipw_error_certificate")
    pps = sampling_laws.get("poisson_pps")
    population = [
        ScoredUnit(
            unit_key=f"item-{idx}",
            dataset_item_ids=(idx + 1,),
            utility=0.9 if idx % 7 == 0 else 0.1 + (idx % 5) * 0.05,
            predicted_minutes=1.0,
            stratum=None,
            reason={},
        )
        for idx in range(200)
    ]
    truth = {f"item-{idx}": 1.0 if idx % 10 == 3 else 0.0 for idx in range(200)}
    true_rate = sum(truth.values()) / len(population)
    assert true_rate == pytest.approx(0.10)

    covered = 0
    draws = 500
    for seed in range(draws):
        sample = pps.sample(
            population,
            budget=SamplingBudget(budget_mode="count", max_units=40),
            seed=50_000 + seed,
            epsilon_floor=0.05,
        )
        result = ipw_cert.evaluate(
            sample,
            outcomes={unit.unit.unit_key: truth[unit.unit.unit_key] for unit in sample},
            total_eligible_units=len(population),
            parameters={"confidence_level": 0.95, "epsilon_floor": 0.05},
        )
        if result["lower_bound"] - 1e-12 <= true_rate <= result["upper_bound"] + 1e-12:
            covered += 1
    assert covered / draws >= 0.95


def _blast_setup(client, name, n=10, changed=("w0008", "w0009")):
    """Two feedback sets differing only on `changed`; v1 is the prior set, v2 the current."""
    ctx = _cert_setup(client, name, n)
    v1 = _cert_feedback(client, ctx, lambda key: "neg")
    v2 = _cert_feedback(client, ctx, lambda key: "pos" if key in changed else "neg")
    return ctx, v1, v2


def _closed_pinned_round(client, ctx, keys, feedback_set, *, name, pin=True):
    """Review `keys` in a closed round, pinned to `feedback_set` unless pin is False."""
    selection_set = _cert_select(
        client,
        ctx,
        eligibility_filter={"include_stable_keys": list(keys)},
        feedback_set_id=feedback_set["id"] if pin else None,
    )
    round_, round_items = _cert_open_round(
        client,
        ctx,
        selection_set,
        feedback_set_id=feedback_set["id"] if pin else None,
        name=name,
        assistance_policy="immediate_suggestions" if pin else "blind",
    )
    decisions = [
        _cert_decide(client, ctx, item, "neg", error_tags={"error_found": False})
        for item in round_items
    ]
    _cert_close(client, ctx, round_, decisions)
    return round_


def test_blast_radius_refuses_round_pinned_to_other_feedback_set(client):
    ctx, v1, v2 = _blast_setup(client, "blast-pins")
    r1 = _closed_pinned_round(
        client, ctx, ["w0000", "w0001", "w0002", "w0003", "w0004"], v1, name="prior"
    )
    r2 = _closed_pinned_round(client, ctx, ["w0008", "w0009"], v2, name="current")
    r3 = _closed_pinned_round(
        client, ctx, ["w0005", "w0006"], v1, name="blind", pin=False
    )
    sets = {
        "prior_feedback_set_version_id": v1["id"],
        "current_feedback_set_version_id": v2["id"],
    }

    # The "current" round is pinned to the prior set, not the current one.
    wrong_current = _cert_evaluate(
        client, ctx, round_ids=[r1["id"]], prior_round_ids=[r1["id"]], **sets
    )
    assert wrong_current.status_code == 422, wrong_current.text
    assert "current_feedback_set_version_id" in wrong_current.text

    # The "prior" round is pinned to the current set, not the prior one.
    wrong_prior = _cert_evaluate(
        client, ctx, round_ids=[r2["id"]], prior_round_ids=[r2["id"]], **sets
    )
    assert wrong_prior.status_code == 422, wrong_prior.text
    assert "prior_feedback_set_version_id" in wrong_prior.text

    # A blind round pins no feedback set at all.
    blind_current = _cert_evaluate(
        client, ctx, round_ids=[r3["id"]], prior_round_ids=[r1["id"]], **sets
    )
    assert blind_current.status_code == 422, blind_current.text
    assert "current_feedback_set_version_id" in blind_current.text


def test_blast_radius_reports_uncovered_units(client):
    ctx, v1, v2 = _blast_setup(client, "blast-uncovered")
    r1 = _closed_pinned_round(
        client, ctx, ["w0000", "w0001", "w0002", "w0003", "w0004"], v1, name="prior"
    )
    r2 = _closed_pinned_round(client, ctx, ["w0008", "w0009"], v2, name="current")

    response = _cert_evaluate(
        client,
        ctx,
        round_ids=[r2["id"]],
        prior_round_ids=[r1["id"]],
        prior_feedback_set_version_id=v1["id"],
        current_feedback_set_version_id=v2["id"],
        target_error_ceiling=0.99,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    blast = body["blast_radius_certificate"]
    # 8 unchanged units, but the prior round only covered 5 of them.
    assert blast["unchanged_count"] == 5
    assert blast["changed_count"] == 2
    assert blast["uncovered_unit_count"] == 3
    assert blast["total_eligible_units"] == 10
    assert blast["certified"] is False
    assert body["stopping_criteria"]["quality_certified"] is False
