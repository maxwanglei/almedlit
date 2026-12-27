from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import pytest

from al_medlit.co_learning.error_guideline_learning.models import ErrorPattern
from al_medlit.core.exceptions import ValidationError
from al_medlit.workflow import models
from al_medlit.workflow.acquisition import utilities_egl
from al_medlit.workflow.acquisition.unit_aggregation import aggregate_scored_units
from al_medlit.workflow.services import selection
from tests.test_workflow_ingestion_selection import _create_dataset, _create_project


def _setup_pool(
    client,
    name: str,
    count: int,
    *,
    groups=None,
    payload=None,
):
    project = _create_project(client, name)
    pid = project["id"]
    task_def = client.post(
        "/api/tasks",
        json={"project_id": pid, "key": "k", "name": "K"},
    ).json()
    task_ver = client.post(
        "/api/tasks/versions",
        json={
            "project_id": pid,
            "task_definition_id": task_def["id"],
            "task_kind": "classification",
            "input_schema": {"type": "object"},
            "output_schema": {"type": "string", "enum": ["pos", "neg"]},
        },
    )
    assert task_ver.status_code == 201, task_ver.text
    tv = task_ver.json()

    dataset = _create_dataset(client, pid, "DS", "upload")
    items = [
        {
            "stable_key": f"w{i:04d}",
            "payload": payload(i) if payload else {"text": f"Passage number {i}"},
            **({"group_key": groups(i)} if groups else {}),
        }
        for i in range(count)
    ]
    items.append({"stable_key": "res", "payload": {"text": "Reserve"}})
    dv_resp = client.post(
        "/api/datasets/versions",
        json={
            "project_id": pid,
            "dataset_id": dataset["id"],
            "source_revision": "v1",
            "source_format": "jsonl",
            "items": items,
        },
    )
    assert dv_resp.status_code == 201, dv_resp.text
    dv = dv_resp.json()

    rows_resp = client.get(
        "/api/datasets/items",
        params={"project_id": pid, "dataset_version_id": dv["id"], "limit": 2000},
    )
    assert rows_resp.status_code == 200, rows_resp.text
    rows = {row["stable_key"]: row for row in rows_resp.json()}

    assignments = {f"w{i:04d}": "working" for i in range(count)}
    assignments["res"] = "reserve"
    sm_resp = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "name": "pool-map",
            "strategy": "explicit",
            "assignments": assignments,
            "protected_splits": [],
            "pool_policy": {
                "working_splits": ["working"],
                "check_splits": [],
                "reserve_splits": ["reserve"],
            },
        },
    )
    assert sm_resp.status_code == 201, sm_resp.text
    return {"pid": pid, "tv": tv, "dv": dv, "rows": rows, "sm": sm_resp.json()}


def _create_feedback(client, ctx: dict, explanation_fn):
    run_resp = client.post(
        "/api/feedback-runs",
        json={
            "project_id": ctx["pid"],
            "dataset_version_id": ctx["dv"]["id"],
            "task_version_id": ctx["tv"]["id"],
            "producer_type": "rule",
        },
    )
    assert run_resp.status_code == 201, run_resp.text
    set_resp = client.post(
        "/api/feedback-runs/sets",
        json={
            "project_id": ctx["pid"],
            "feedback_run_id": run_resp.json()["id"],
            "candidates": [
                {
                    "dataset_item_id": row["id"],
                    "output": "neg",
                    "score": 0.8,
                    "explanation": explanation_fn(key),
                }
                for key, row in ctx["rows"].items()
            ],
        },
    )
    assert set_resp.status_code == 201, set_resp.text
    return set_resp.json()


def _run_and_materialize(
    client,
    ctx: dict,
    *,
    mode: str,
    strategy: str,
    params: dict,
    seed: int = 7,
    feedback_set_version_id: int | None = None,
):
    run_resp = client.post(
        "/api/selection-runs",
        json={
            "project_id": ctx["pid"],
            "dataset_version_id": ctx["dv"]["id"],
            "task_version_id": ctx["tv"]["id"],
            "split_map_id": ctx["sm"]["id"],
            "operating_mode": mode,
            "strategy": strategy,
            "parameters": params,
            "feedback_set_version_id": feedback_set_version_id,
            "seed": seed,
        },
    )
    assert run_resp.status_code == 201, run_resp.text
    return client.post(
        f"/api/projects/{ctx['pid']}/selection-runs/{run_resp.json()['id']}/materialize"
    )


def _selected_keys(ctx: dict, selection_set: dict) -> list[str]:
    id_to_key = {row["id"]: key for key, row in ctx["rows"].items()}
    return [id_to_key[entry["dataset_item_id"]] for entry in selection_set["items"]]


def test_random_group_selection_respects_seed_and_is_reproducible(client):
    ctx = _setup_pool(client, "p4-random-group", 40, groups=lambda i: f"g{i // 2:02d}")
    params = {
        "limit": 5,
        "unit_mode": "group",
        "sampling_law": "deterministic_top_k",
        "budget_mode": "count",
    }

    draws: dict[int, list[str]] = {}
    for seed in (1, 2, 3, 999):
        resp = _run_and_materialize(
            client,
            ctx,
            mode="rapid_exploration",
            strategy="random",
            params=params,
            seed=seed,
        )
        assert resp.status_code == 201, resp.text
        body = resp.json()
        keys = _selected_keys(ctx, body)
        assert len(keys) == 10
        assert all(entry["probability"] == pytest.approx(5 / 20) for entry in body["items"])
        draws[seed] = keys

    repeat = _run_and_materialize(
        client,
        ctx,
        mode="rapid_exploration",
        strategy="random",
        params=params,
        seed=2,
    )
    assert repeat.status_code == 201, repeat.text
    assert _selected_keys(ctx, repeat.json()) == draws[2]

    unique_group_sets = {frozenset(keys) for keys in draws.values()}
    assert len(unique_group_sets) >= 3, f"Distinct seeds drew identical groups: {draws}"


@pytest.mark.parametrize("varying_minutes", [False, True])
def test_random_expert_minutes_selection_respects_seed_and_is_reproducible(
    client, varying_minutes
):
    ctx = _setup_pool(
        client,
        f"p4-random-minutes-{varying_minutes}",
        40,
        payload=(
            (lambda i: {"text": f"Item {i}", "predicted_review_minutes": 1.0 + (i % 4) * 0.5})
            if varying_minutes
            else (lambda i: {"text": "word " * (5 + 400 * (i % 2))})
        ),
    )
    params = {
        "limit": 5,
        "unit_mode": "item",
        "sampling_law": "deterministic_top_k",
        "budget_mode": "expert_minutes",
        "max_expert_minutes": 6,
    }

    draws: dict[int, list[str]] = {}
    for seed in (1, 2, 3, 999):
        resp = _run_and_materialize(
            client,
            ctx,
            mode="rapid_exploration",
            strategy="random",
            params=params,
            seed=seed,
        )
        assert resp.status_code == 201, resp.text
        body = resp.json()
        keys = _selected_keys(ctx, body)
        assert 1 <= len(keys) <= 5
        total_minutes = sum(
            float(entry["reason"]["predicted_minutes"]) for entry in body["items"]
        )
        assert total_minutes <= 6.0 + 1e-9
        draws[seed] = keys

    repeat = _run_and_materialize(
        client,
        ctx,
        mode="rapid_exploration",
        strategy="random",
        params=params,
        seed=3,
    )
    assert repeat.status_code == 201, repeat.text
    assert _selected_keys(ctx, repeat.json()) == draws[3]

    unique_sets = {frozenset(keys) for keys in draws.values()}
    assert len(unique_sets) >= 3, f"Distinct seeds drew identical minute subsets: {draws}"


def test_random_group_expert_minutes_selection_respects_seed(client):
    ctx = _setup_pool(
        client,
        "p4-random-group-minutes",
        40,
        groups=lambda i: f"g{i // 2:02d}",
    )
    params = {
        "limit": 4,
        "unit_mode": "group",
        "sampling_law": "deterministic_top_k",
        "budget_mode": "expert_minutes",
        "max_expert_minutes": 8,
    }

    draws = {}
    for seed in (1, 2, 3, 999):
        resp = _run_and_materialize(
            client,
            ctx,
            mode="rapid_exploration",
            strategy="random",
            params=params,
            seed=seed,
        )
        assert resp.status_code == 201, resp.text
        draws[seed] = _selected_keys(ctx, resp.json())
        assert len(draws[seed]) == 8

    assert len({frozenset(keys) for keys in draws.values()}) >= 3


def test_group_materialization_preserves_each_members_own_reason_and_group_metadata(client):
    ctx = _setup_pool(client, "p4-group-reason", 12, groups=lambda i: f"g{i // 3:02d}")
    fsv = _create_feedback(
        client,
        ctx,
        lambda key: (
            {
                "uncertainty": (int(key[1:]) % 12) / 12,
                "myfeat": int(key[1:]),
            }
            if key != "res"
            else {"uncertainty": 0.0, "myfeat": 0}
        ),
    )

    resp = _run_and_materialize(
        client,
        ctx,
        mode="guided_co_learning",
        strategy="uncertainty",
        params={
            "limit": 2,
            "unit_mode": "group",
            "sampling_law": "poisson_pps",
            "budget_mode": "count",
        },
        feedback_set_version_id=fsv["id"],
        seed=7,
    )
    assert resp.status_code == 201, resp.text
    items = resp.json()["items"]
    assert len(items) == 6

    id_to_key = {row["id"]: key for key, row in ctx["rows"].items()}
    by_group: dict[str, list[tuple[str, dict]]] = {}
    for entry in items:
        key = id_to_key[entry["dataset_item_id"]]
        group_key = f"g{int(key[1:]) // 3:02d}"
        by_group.setdefault(group_key, []).append((key, entry))

    assert len(by_group) == 2
    for group_key, members in by_group.items():
        assert len(members) == 3
        expected_rep_key = max(members, key=lambda pair: int(pair[0][1:]))[0]
        expected_rep_id = ctx["rows"][expected_rep_key]["id"]
        candidate_ids = set()
        signal_values = set()
        for key, entry in members:
            reason = entry["reason"]
            expected_signal = (int(key[1:]) % 12) / 12
            assert reason["signal_value"] == pytest.approx(expected_signal)
            assert reason["unit_mode"] == "group"
            assert reason["unit_key"] == group_key
            assert reason["group_reducer"] == "max"
            assert reason["group_size"] == 3
            assert reason["representative_item_id"] == expected_rep_id
            candidate_ids.add(reason["feedback_candidate_id"])
            signal_values.add(round(reason["signal_value"], 6))
        assert len(candidate_ids) == 3
        assert len(signal_values) == 3

    # Direct unit-aggregation check: group ScoredUnit.reason must not copy a member's
    # item-specific fields (signal_value, feedback_candidate_id, feature_values).
    mock_items = [
        models.DatasetItem(id=101, stable_key="a1", group_key="grp", payload={}),
        models.DatasetItem(id=102, stable_key="a2", group_key="grp", payload={}),
    ]
    agg = aggregate_scored_units(
        [
            (
                mock_items[0],
                0.2,
                {
                    "strategy": "uncertainty",
                    "signal_value": 0.2,
                    "feedback_candidate_id": 1001,
                    "feature_values": {"f": 1.0},
                },
            ),
            (
                mock_items[1],
                0.9,
                {
                    "strategy": "uncertainty",
                    "signal_value": 0.9,
                    "feedback_candidate_id": 1002,
                    "feature_values": {"f": 9.0},
                },
            ),
        ],
        unit_mode="group",
        parameters={"group_reducer": "max"},
    )
    assert len(agg) == 1
    assert agg[0].reason["unit_key"] == "grp"
    assert agg[0].reason["representative_item_id"] == 102
    assert "signal_value" not in agg[0].reason
    assert "feedback_candidate_id" not in agg[0].reason
    assert "feature_values" not in agg[0].reason


@pytest.mark.parametrize(
    ("mode", "params"),
    [
        (
            "rapid_exploration",
            {
                "limit": 4,
                "unit_mode": "item",
                "sampling_law": "deterministic_top_k",
                "budget_mode": "count",
            },
        ),
        (
            "guided_co_learning",
            {
                "limit": 4,
                "sampling_law": "poisson_pps",
                "epsilon_floor": 0.05,
            },
        ),
    ],
)
def test_embedding_diversity_stops_greedy_ranking_at_selection_limit_across_modes(
    client, monkeypatch, mode, params
):
    pool_size = 30
    ctx = _setup_pool(client, f"p4-div-limit-{mode}", pool_size)
    fsv = _create_feedback(
        client,
        ctx,
        lambda key: {
            "embedding": (
                [float(int(key[1:])), float((int(key[1:]) * 7) % 13), 0.5, -0.25]
                if key != "res"
                else [0.0, 0.0, 0.0, 0.0]
            )
        },
    )

    distance_calls = 0
    original_distance = selection._embedding_distance

    def counted_distance(left, right):
        nonlocal distance_calls
        distance_calls += 1
        return original_distance(left, right)

    monkeypatch.setattr(selection, "_embedding_distance", counted_distance)

    resp = _run_and_materialize(
        client,
        ctx,
        mode=mode,
        strategy="diversity",
        params=params,
        feedback_set_version_id=fsv["id"],
        seed=7,
    )
    assert resp.status_code == 201, resp.text
    items = resp.json()["items"]
    assert len(items) == 4
    # Linear in pool_size * (limit + 1) rather than quadratic pool_size * (pool_size + 1) / 2.
    assert distance_calls <= pool_size * (params["limit"] + 1)
    if mode == "guided_co_learning":
        assert all(item["reason"]["eligible_pool_size"] == pool_size for item in items)
        assert all(item["probability"] >= 0.05 - 1e-12 for item in items)


def test_embedding_diversity_rejects_above_20m_distance_calculations_with_422(
    client, monkeypatch
):
    # 6,400 items with limit=6,400 requires 6,400 + 6,399 * 6,400 / 2 = 20,483,200 > 20,000,000.
    count = 6_400
    embeddings = {
        idx: (
            (float(idx), float(idx % 17)),
            SimpleNamespace(id=idx, candidate_key="primary", score=0.5),
            "explanation.embedding",
        )
        for idx in range(count)
    }
    items_by_id = {
        idx: SimpleNamespace(id=idx, stable_key=f"k{idx:05d}") for idx in range(count)
    }

    distance_calls = 0
    original_distance = selection._embedding_distance

    def guarded_distance(left, right):
        nonlocal distance_calls
        distance_calls += 1
        if distance_calls > 5_000:
            raise AssertionError("Exceeded 5,000 distance calls without enforcing 20M cap")
        return original_distance(left, right)

    monkeypatch.setattr(selection, "_embedding_distance", guarded_distance)

    with pytest.raises(ValidationError, match="20,000,000|distance"):
        selection._rank_embedding_diversity(embeddings, items_by_id, count)
    assert distance_calls == 0

    # Also verify HTTP 422 end-to-end when the cap is exceeded during materialization.
    ctx = _setup_pool(client, "p4-div-cap-http", 10)
    fsv = _create_feedback(
        client,
        ctx,
        lambda key: {
            "embedding": (
                [float(int(key[1:])), 1.0] if key != "res" else [0.0, 0.0]
            )
        },
    )
    monkeypatch.setattr(selection, "MAX_EMBEDDING_DISTANCE_CALCULATIONS", 20)
    resp = _run_and_materialize(
        client,
        ctx,
        mode="rapid_exploration",
        strategy="diversity",
        params={"limit": 5},
        feedback_set_version_id=fsv["id"],
        seed=7,
    )
    assert resp.status_code == 422, resp.text


def test_egl_similarity_rejects_above_20m_profile_calculations_with_422(
    db, client, monkeypatch
):
    # Direct test against the real 20,000,000 cap: 20,001 items x 1,000 profiles = 20,001,000.
    item_count = 20_001
    profile_count = 1_000
    items = [
        SimpleNamespace(id=idx, payload={"text": "aspirin dosage"})
        for idx in range(item_count)
    ]
    sample_profile = (Counter({"aspirin": 1, "dosage": 1}), 2.0**0.5)
    memory = utilities_egl._PreparedPatternMemory(
        pattern=SimpleNamespace(
            id=1,
            field_role="value",
            error_type="wrong_value_or_unit",
            causal_stage="extractor",
        ),
        discount=1.0,
        text_profiles=tuple(sample_profile for _ in range(profile_count)),
        embeddings=(),
    )
    monkeypatch.setattr(
        utilities_egl,
        "_load_pattern_memories",
        lambda *_args, **_kwargs: [memory],
    )

    cosine_calls = 0
    original_cosine = utilities_egl._counter_cosine

    def guarded_cosine(left, right):
        nonlocal cosine_calls
        cosine_calls += 1
        if cosine_calls > 5_000:
            raise AssertionError("Exceeded 5,000 cosine calls without enforcing 20M cap")
        return original_cosine(left, right)

    monkeypatch.setattr(utilities_egl, "_counter_cosine", guarded_cosine)

    with pytest.raises(ValidationError, match="20,000,000|similarity|budget"):
        utilities_egl._compute_egl_signals_for_items(
            db,
            project_id=1,
            dataset_version_id=1,
            task=SimpleNamespace(id=1),
            items=items,
            candidates=[],
            parameters={},
        )
    assert cosine_calls == 0

    # End-to-end HTTP 422 when EGL similarity cap is exceeded during materialization.
    ctx = _setup_pool(client, "p4-egl-cap-http", 6)
    db.add(
        ErrorPattern(
            project_id=ctx["pid"],
            task_type="classification",
            error_type="wrong_value_or_unit",
            causal_stage="extractor",
            field_role="value",
            description="passage number error pattern",
            status="active",
        )
    )
    db.commit()
    monkeypatch.setattr(utilities_egl, "MAX_EGL_SIMILARITY_CALCULATIONS", 3)
    resp = _run_and_materialize(
        client,
        ctx,
        mode="rapid_exploration",
        strategy="error_guided",
        params={"limit": 2},
        seed=7,
    )
    assert resp.status_code == 422, resp.text
