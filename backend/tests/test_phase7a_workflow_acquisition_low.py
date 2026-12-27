from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import pytest
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy import event

from al_medlit.co_learning.error_guideline_learning.models import ErrorPattern
from al_medlit.workflow import models, schemas
from al_medlit.workflow.acquisition import (
    PluginDescriptor,
    UtilityContext,
    acquisition_utilities,
    signal_producers,
)
from al_medlit.workflow.acquisition.utilities_egl import _compute_egl_signals_for_items
from al_medlit.workflow.routes import predictions as prediction_routes
from al_medlit.workflow.services import predictions as prediction_service
from al_medlit.workflow.services import selection as selection_service
from al_medlit.workspace import capability_service
from al_medlit.workspace import service as workspace_service
from tests.test_api_authorization import _headers_for, _make_user
from tests.test_workflow_ingestion_selection import _create_dataset, _create_project


def _count_queries(engine, fn):
    executed: list[str] = []

    def _before_cursor_execute(_conn, _cursor, statement, _parameters, _context, _executemany):
        executed.append(statement)

    event.listen(engine, "before_cursor_execute", _before_cursor_execute)
    try:
        result = fn()
    finally:
        event.remove(engine, "before_cursor_execute", _before_cursor_execute)
    return executed, result


def _setup_workspace_users(db, tag: str):
    from al_medlit.project import service as project_service
    from al_medlit.project.schemas import ProjectCreate

    manager = _make_user(db, f"{tag}-mgr")
    trainer = _make_user(db, f"{tag}-trn")
    ann_a = _make_user(db, f"{tag}-anna")
    ann_b = _make_user(db, f"{tag}-annb")
    workspace = workspace_service.create_team_workspace(db, manager, name=f"ws-{tag}")
    capability_service.set_capability(db, workspace.id, preset="full", actor_user_id=manager.id)
    workspace_service.add_member(db, workspace.id, trainer.id, role="trainer")
    workspace_service.add_member(db, workspace.id, ann_a.id, role="annotator")
    workspace_service.add_member(db, workspace.id, ann_b.id, role="annotator")
    project = project_service.create_project(
        db, ProjectCreate(name=f"proj-{tag}", workspace_id=workspace.id)
    )
    db.commit()
    return project, manager, trainer, ann_a, ann_b


def _create_task(client, headers, project_id: int, *, key: str, kind: str = "classification"):
    td = client.post(
        "/api/tasks",
        json={"project_id": project_id, "key": key, "name": f"Task {key}"},
        headers=headers,
    )
    assert td.status_code == 201, td.text
    output_schema = (
        {"type": "string", "enum": ["yes", "no"]}
        if kind == "classification"
        else {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
        }
    )
    tv = client.post(
        "/api/tasks/versions",
        json={
            "project_id": project_id,
            "task_definition_id": td.json()["id"],
            "task_kind": kind,
            "input_schema": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
            },
            "output_schema": output_schema,
        },
        headers=headers,
    )
    assert tv.status_code == 201, tv.text
    return tv.json()


def _create_pool(
    client,
    name: str,
    count: int = 12,
    *,
    payload_fn=None,
    task_kind: str = "classification",
):
    project = _create_project(client, name)
    pid = project["id"]
    td = client.post("/api/tasks", json={"project_id": pid, "key": "k", "name": "K"}).json()
    output_schema = (
        {"type": "string", "enum": ["pos", "neg"]}
        if task_kind == "classification"
        else {"type": "object", "properties": {"a": {"type": "string"}}}
    )
    tv = client.post(
        "/api/tasks/versions",
        json={
            "project_id": pid,
            "task_definition_id": td["id"],
            "task_kind": task_kind,
            "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}},
            "output_schema": output_schema,
        },
    ).json()
    ds = _create_dataset(client, pid, "DS", "upload")
    items = [
        {
            "stable_key": f"w{i:03d}",
            "payload": payload_fn(i) if payload_fn else {"text": f"Passage {i}"},
        }
        for i in range(count)
    ]
    items.append({"stable_key": "res", "payload": {"text": "Reserve"}})
    dv = client.post(
        "/api/datasets/versions",
        json={
            "project_id": pid,
            "dataset_id": ds["id"],
            "source_revision": "v1",
            "source_format": "jsonl",
            "items": items,
        },
    )
    assert dv.status_code == 201, dv.text
    dv_body = dv.json()
    rows = {
        row["stable_key"]: row
        for row in client.get(
            "/api/datasets/items",
            params={"project_id": pid, "dataset_version_id": dv_body["id"], "limit": 2000},
        ).json()
    }
    assignments = {f"w{i:03d}": "working" for i in range(count)}
    assignments["res"] = "reserve"
    sm = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": pid,
            "dataset_version_id": dv_body["id"],
            "name": "sm",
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
    assert sm.status_code == 201, sm.text
    return {"pid": pid, "tv": tv, "ds": ds, "dv": dv_body, "rows": rows, "sm": sm.json()}


def test_workflow_seed_bounds_and_project_id_overflow_return_422(client):
    ctx = _create_pool(client, "p7a-seed-bounds", count=4)
    pid = ctx["pid"]

    for bad_seed in (2**40, 2**70, -(2**31) - 1, 2**31):
        split_resp = client.post(
            "/api/datasets/split-maps",
            json={
                "project_id": pid,
                "dataset_version_id": ctx["dv"]["id"],
                "name": f"bad-seed-{bad_seed}",
                "strategy": "manual",
                "assignments": {"w000": "test", "w001": "pool"},
                "seed": bad_seed,
            },
        )
        assert split_resp.status_code == 422, (bad_seed, split_resp.text)

        sel_resp = client.post(
            "/api/selection-runs",
            json={
                "project_id": pid,
                "dataset_version_id": ctx["dv"]["id"],
                "task_version_id": ctx["tv"]["id"],
                "split_map_id": ctx["sm"]["id"],
                "strategy": "random",
                "parameters": {"limit": 2},
                "seed": bad_seed,
            },
        )
        assert sel_resp.status_code == 422, (bad_seed, sel_resp.text)

        with pytest.raises(PydanticValidationError):
            schemas.TrainingRunCreate(
                project_id=pid,
                training_dataset_version_id=1,
                task_version_id=ctx["tv"]["id"],
                recipe_key="tfidf_logistic_regression",
                compute_profile_id=1,
                seed=bad_seed,
            )

        with pytest.raises(PydanticValidationError):
            schemas.TrainingDatasetComposeCreate(
                project_id=pid,
                name="comp",
                dataset_version_id=ctx["dv"]["id"],
                task_version_id=ctx["tv"]["id"],
                input_field="text",
                train_percent=80,
                validation_percent=10,
                seed=bad_seed,
            )

        with pytest.raises(PydanticValidationError):
            schemas.ModelVersionCreate(
                project_id=pid,
                training_dataset_version_id=1,
                task_version_id=ctx["tv"]["id"],
                recipe_key="tfidf_logistic_regression",
                model_family="classical_ml",
                artifact_path="models/m.skops",
                runtime_digest="a" * 64,
                code_digest="b" * 64,
                seed=bad_seed,
            )

    # Boundary int32 values are accepted.
    assert (
        schemas.SplitMapCreate(
            project_id=pid,
            dataset_version_id=ctx["dv"]["id"],
            name="min-seed",
            strategy="manual",
            assignments={"w000": "pool"},
            seed=-(2**31),
        ).seed
        == -(2**31)
    )
    assert (
        schemas.SplitMapCreate(
            project_id=pid,
            dataset_version_id=ctx["dv"]["id"],
            name="max-seed",
            strategy="manual",
            assignments={"w000": "pool"},
            seed=2**31 - 1,
        ).seed
        == 2**31 - 1
    )

    # Overflowing project_id returns 422 cleanly instead of 500 OverflowError.
    big_id = 2**70
    assert client.get("/api/datasets", params={"project_id": big_id}).status_code == 422
    assert client.get(f"/api/projects/{big_id}/training-datasets").status_code == 422
    assert (
        client.post(
            "/api/datasets",
            json={"project_id": big_id, "name": "TooBig", "source_type": "upload"},
        ).status_code
        == 422
    )


def test_jsonl_unicode_separators_validation_and_csv_long_cells(client):
    project = _create_project(client, "p7a-upload-parsing")
    pid = project["id"]
    ds = _create_dataset(client, pid, "Uploads", "upload")
    url = f"/api/projects/{pid}/datasets/{ds['id']}/versions/upload"

    # U+2028, U+2029, U+0085 inside JSON strings stay on one JSONL line.
    for label, sep in (("u2028", "\u2028"), ("u2029", "\u2029"), ("u0085", "\u0085")):
        line = json.dumps({"id": label, "text": f"alpha{sep}beta"}, ensure_ascii=False) + "\n"
        resp = client.post(
            url,
            data={"source_format": "jsonl", "stable_key_field": "id"},
            files={"file": (f"{label}.jsonl", line.encode("utf-8"), "text/plain")},
        )
        assert resp.status_code == 201, (label, resp.text)
        items = client.get(
            "/api/datasets/items",
            params={"project_id": pid, "dataset_version_id": resp.json()["id"]},
        ).json()
        assert len(items) == 1
        assert items[0]["payload"]["text"] == f"alpha{sep}beta"

    # Escaped NUL, lone surrogates, and deeply nested payloads all return 422.
    bad_jsonl_cases = [
        ("escaped-nul", b'{"id":"1","text":"a\\u0000b"}\n'),
        ("lone-surrogate", b'{"id":"1","text":"a\\ud800b"}\n'),
        ("very-deep", b'{"id":"1","text":' + b"[" * 100000 + b"]" * 100000 + b"}\n"),
        ("depth-70", b'{"id":"1","text":' + b"[" * 70 + b"]" * 70 + b"}\n"),
    ]
    for case_name, content in bad_jsonl_cases:
        resp = client.post(
            url,
            data={"source_format": "jsonl"},
            files={"file": (f"{case_name}.jsonl", content, "text/plain")},
        )
        assert resp.status_code == 422, (case_name, resp.status_code, resp.text)

    # JSON DatasetVersionCreate also rejects NUL, lone surrogates, and >64 nesting depth.
    deep_obj: Any = "leaf"
    for _ in range(70):
        deep_obj = [deep_obj]
    for case_name, payload in (
        ("json-nul", {"text": "a\x00b"}),
        ("json-surrogate", {"text": "a\ud800b"}),
        ("json-deep", {"nested": deep_obj}),
    ):
        raw_body = json.dumps(
            {
                "project_id": pid,
                "dataset_id": ds["id"],
                "source_revision": case_name,
                "source_format": "jsonl",
                "items": [{"stable_key": case_name, "payload": payload}],
            },
            ensure_ascii=True,
        ).encode("ascii")
        resp = client.post(
            "/api/datasets/versions",
            content=raw_body,
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 422, (case_name, resp.status_code, resp.text)

    # CSV cell > 128 KiB (140 KB <= 1 MiB) succeeds; cell > 1 MiB returns 422.
    cell_140k = "x" * 140_000
    csv_ok = client.post(
        url,
        data={"source_format": "csv", "stable_key_field": "id"},
        files={"file": ("ok.csv", f"id,text\n1,{cell_140k}\n".encode(), "text/csv")},
    )
    assert csv_ok.status_code == 201, csv_ok.text

    cell_over_1m = "y" * (1024 * 1024 + 32)
    csv_too_big = client.post(
        url,
        data={"source_format": "csv", "stable_key_field": "id"},
        files={"file": ("big.csv", f"id,text\n1,{cell_over_1m}\n".encode(), "text/csv")},
    )
    assert csv_too_big.status_code == 422, csv_too_big.text


def test_prediction_csv_cell_keeps_negative_numbers_numeric_and_blocks_formulas():
    assert prediction_routes._csv_cell(-0.5) == "-0.5"
    assert prediction_routes._csv_cell(-3) == "-3"
    assert prediction_routes._csv_cell(1.0) == "1.0"
    assert prediction_routes._csv_cell("-0.5") == "-0.5"
    assert prediction_routes._csv_cell("-3") == "-3"
    assert prediction_routes._csv_cell("-1.2e-3") == "-1.2e-3"

    for formula in (
        "=1+1",
        "+1+1",
        "+5",
        "@SUM(1,2)",
        "\t-1",
        "\r-1",
        "-1+1",
        "-SUM(A1)",
        "-cmd|' /C calc'!A0",
        "-1e1000",
        " =1+1",
    ):
        assert prediction_routes._csv_cell(formula).startswith("'"), formula


def test_cancelled_round_submissions_are_ignored_for_predictions_and_selection(client, db):
    project, manager, _trainer, ann_a, _ann_b = _setup_workspace_users(db, "p7a-cancel")
    mh, ah = _headers_for(manager), _headers_for(ann_a)
    pid = project.id
    tv = _create_task(client, mh, pid, key="cx-task")
    ds = client.post(
        "/api/datasets",
        json={"project_id": pid, "name": "CX", "source_type": "upload"},
        headers=mh,
    ).json()
    dv = client.post(
        "/api/datasets/versions",
        json={
            "project_id": pid,
            "dataset_id": ds["id"],
            "source_revision": "v1",
            "source_format": "jsonl",
            "items": [
                {"stable_key": f"s{i}", "payload": {"text": f"Doc {i}"}}
                for i in range(3)
            ],
        },
        headers=mh,
    ).json()

    rnd = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "cancelled-round",
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "assistance_policy": "blind",
            "reannotation_mode": "full_dataset",
            "annotator_user_ids": [ann_a.id],
        },
        headers=mh,
    ).json()
    assert (
        client.post(
            f"/api/rounds/{rnd['id']}/transition",
            params={"project_id": pid},
            json={"status": "open"},
            headers=mh,
        ).status_code
        == 200
    )
    round_items = client.get(
        f"/api/rounds/{rnd['id']}/items",
        params={"project_id": pid},
        headers=mh,
    ).json()
    dec_ids = []
    for ri in round_items:
        dec = client.post(
            "/api/rounds/decisions",
            json={"project_id": pid, "round_item_id": ri["id"], "output": "yes"},
            headers=ah,
        )
        assert dec.status_code == 201, dec.text
        dec_ids.append(dec.json()["id"])
    assert (
        client.post(
            "/api/rounds/submissions",
            json={
                "project_id": pid,
                "annotation_round_id": rnd["id"],
                "decision_ids": dec_ids,
            },
            headers=ah,
        ).status_code
        == 201
    )
    assert (
        client.post(
            f"/api/rounds/{rnd['id']}/transition",
            params={"project_id": pid},
            json={"status": "cancelled"},
            headers=mh,
        ).status_code
        == 200
    )

    probe_run = models.FeedbackRun(
        project_id=pid,
        dataset_version_id=dv["id"],
        task_version_id=tv["id"],
    )
    assert prediction_service._submitted_keys(db, probe_run) == set()
    assert selection_service._unavailable_selection_item_ids(db, probe_run) == set()


def test_batched_holdouts_training_dataset_list_and_sql_dataset_items_pagination(
    client, db, test_engine
):
    project, manager, trainer, ann_a, _ann_b = _setup_workspace_users(db, "p7a-perf")
    mh, th = _headers_for(manager), _headers_for(trainer)
    pid = project.id
    tv = _create_task(client, mh, pid, key="pf-task")
    ds = client.post(
        "/api/datasets",
        json={"project_id": pid, "name": "PerfDS", "source_type": "upload"},
        headers=mh,
    ).json()
    rows_csv = "id,text,label\n" + "".join(
        f"c{i:02d},Passage {i},{'yes' if i % 2 else 'no'}\n" for i in range(12)
    )
    dv = client.post(
        f"/api/projects/{pid}/datasets/{ds['id']}/versions/upload",
        data={"source_format": "csv", "stable_key_field": "id"},
        files={"file": ("perf.csv", rows_csv.encode(), "text/csv")},
        headers=mh,
    )
    assert dv.status_code == 201, dv.text
    dv_id = dv.json()["id"]

    # Protect 2 items and import labels from the "label" column.
    sm_resp = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": pid,
            "dataset_version_id": dv_id,
            "name": "holdout-map",
            "strategy": "manual",
            "assignments": {f"c{i:02d}": ("test" if i < 2 else "pool") for i in range(12)},
            "protected_splits": ["test"],
        },
        headers=mh,
    )
    assert sm_resp.status_code == 201, sm_resp.text
    sm_id = sm_resp.json()["id"]
    lsv_resp = client.post(
        "/api/datasets/label-sets/imported-field",
        json={
            "project_id": pid,
            "dataset_version_id": dv_id,
            "task_version_id": tv["id"],
            "name": "imported-lbls",
            "label_field": "label",
        },
        headers=mh,
    )
    assert lsv_resp.status_code == 201, lsv_resp.text
    lsv_id = lsv_resp.json()["id"]

    # 1) feedback.py:_dataset_item_is_in_protected_group stays O(1) across TaskVersions.
    rnd = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "pf-round",
            "dataset_version_id": dv_id,
            "task_version_id": tv["id"],
            "assistance_policy": "blind",
            "reannotation_mode": "full_dataset",
            "annotator_user_ids": [ann_a.id],
        },
        headers=mh,
    ).json()
    assert (
        client.post(
            f"/api/rounds/{rnd['id']}/transition",
            params={"project_id": pid},
            json={"status": "open"},
            headers=mh,
        ).status_code
        == 200
    )
    ritems = client.get(
        f"/api/rounds/{rnd['id']}/items", params={"project_id": pid}, headers=mh
    ).json()
    protected_fb_event = client.post(
        "/api/feedback-runs/events",
        json={
            "project_id": pid,
            "event_type": "correction",
            "annotation_round_id": rnd["id"],
            "round_item_id": ritems[0]["id"],
        },
        headers=mh,
    ).json()
    assert (
        client.post(
            "/api/feedback-runs/review-cases",
            json={
                "project_id": pid,
                "feedback_event_id": protected_fb_event["id"],
                "case_type": "x",
            },
            headers=mh,
        ).status_code
        == 422
    )

    fb_event = client.post(
        "/api/feedback-runs/events",
        json={
            "project_id": pid,
            "event_type": "correction",
            "annotation_round_id": rnd["id"],
            "round_item_id": ritems[-1]["id"],
        },
        headers=mh,
    ).json()

    def _create_case():
        return client.post(
            "/api/feedback-runs/review-cases",
            json={"project_id": pid, "feedback_event_id": fb_event["id"], "case_type": "x"},
            headers=mh,
        )

    baseline_sql, baseline_resp = _count_queries(test_engine, _create_case)
    assert baseline_resp.status_code == 201, baseline_resp.text
    for idx in range(20):
        _create_task(client, mh, pid, key=f"extra-t-{idx}")
    after_sql, after_resp = _count_queries(test_engine, _create_case)
    assert after_resp.status_code == 201, after_resp.text
    assert len(after_sql) <= len(baseline_sql) + 3, (len(baseline_sql), len(after_sql))

    # 2) preparation.py:list_training_datasets batches versions (no N+1) and paginates.
    for idx in range(6):
        series = models.TrainingDataset(
            project_id=pid,
            task_version_id=tv["id"],
            name=f"series-{idx:02d}",
        )
        db.add(series)
        db.flush()
        for ver_num in (1, 2):
            db.add(
                models.TrainingDatasetVersion(
                    project_id=pid,
                    training_dataset_id=series.id,
                    version_number=ver_num,
                    name=f"series-{idx:02d}-v{ver_num}",
                    dataset_version_id=dv_id,
                    task_version_id=tv["id"],
                    split_map_id=sm_id,
                    label_set_version_ids=[lsv_id],
                    content_hash=f"{idx:02x}{ver_num:02x}" + "0" * 60,
                )
            )
    db.commit()

    td_sql, td_resp = _count_queries(
        test_engine,
        lambda: client.get(f"/api/projects/{pid}/training-datasets", headers=mh),
    )
    assert td_resp.status_code == 200, td_resp.text
    assert len(td_resp.json()) == 6
    td_version_queries = [s for s in td_sql if "training_dataset_versions" in s.lower()]
    assert len(td_version_queries) == 1, td_version_queries

    td_page = client.get(
        f"/api/projects/{pid}/training-datasets",
        params={"limit": 2, "offset": 1},
        headers=mh,
    )
    assert td_page.status_code == 200, td_page.text
    assert [row["name"] for row in td_page.json()] == ["series-01", "series-02"]

    # 3) datasets.py:list_dataset_items pushes holdout filter & pagination into SQL
    # while still redacting imported label fields for non-bypass trainers.
    item_sql, item_resp = _count_queries(
        test_engine,
        lambda: client.get(
            "/api/datasets/items",
            params={"project_id": pid, "dataset_version_id": dv_id, "limit": 3, "offset": 2},
            headers=th,
        ),
    )
    assert item_resp.status_code == 200, item_resp.text
    page_items = item_resp.json()
    assert len(page_items) == 3
    assert [it["stable_key"] for it in page_items] == ["c04", "c05", "c06"]
    assert all("label" not in it["payload"] for it in page_items)
    dataset_item_selects = [
        s
        for s in item_sql
        if "from dataset_items" in s.lower() and "limit" in s.lower() and "offset" in s.lower()
    ]
    assert dataset_item_selects, item_sql

    # Optional pagination on routes/data.py list endpoints stays backwards-compatible.
    all_tasks = client.get("/api/tasks", params={"project_id": pid}, headers=mh).json()
    assert len(all_tasks) == 21
    paged_tasks = client.get(
        "/api/tasks", params={"project_id": pid, "limit": 5, "offset": 2}, headers=mh
    ).json()
    assert len(paged_tasks) == 5


def test_selection_parameters_quotas_bandit_typos_and_plugin_compatibility(
    client, monkeypatch
):
    ctx = _create_pool(
        client,
        "p7a-acq-validation",
        count=12,
        payload_fn=lambda i: {"text": f"Passage {i}", "site": "A" if i % 2 else "B"},
    )
    pid = ctx["pid"]
    fb_run = client.post(
        "/api/feedback-runs",
        json={
            "project_id": pid,
            "dataset_version_id": ctx["dv"]["id"],
            "task_version_id": ctx["tv"]["id"],
            "producer_type": "rule",
        },
    ).json()
    fb_set = client.post(
        "/api/feedback-runs/sets",
        json={
            "project_id": pid,
            "feedback_run_id": fb_run["id"],
            "candidates": [
                {
                    "dataset_item_id": row["id"],
                    "output": "neg",
                    "score": 0.8,
                    "explanation": {"uncertainty": 0.4},
                }
                for row in ctx["rows"].values()
            ],
        },
    ).json()

    def _materialize(strategy: str, params: dict, *, mode: str = "guided_co_learning"):
        run = client.post(
            "/api/selection-runs",
            json={
                "project_id": pid,
                "dataset_version_id": ctx["dv"]["id"],
                "task_version_id": ctx["tv"]["id"],
                "split_map_id": ctx["sm"]["id"],
                "operating_mode": mode,
                "strategy": strategy,
                "parameters": params,
                "feedback_set_version_id": fb_set["id"],
                "seed": 7,
            },
        )
        if run.status_code != 201:
            return run
        return client.post(
            f"/api/projects/{pid}/selection-runs/{run.json()['id']}/materialize"
        )

    # 1) Unknown sampling / unit / budget parameters are refused with 422.
    assert _materialize("random", {"limit": 3, "allocation": "equal"}).status_code == 422
    assert (
        _materialize(
            "random",
            {"limit": 3, "group_reducer": "max", "unit_mode": "item"},
            mode="rapid_exploration",
        ).status_code
        == 422
    )
    assert (
        _materialize(
            "random",
            {"limit": 3, "max_expert_minutes": 5.0, "budget_mode": "count"},
            mode="rapid_exploration",
        ).status_code
        == 422
    )

    # 2) stratum_quotas keys not present in eligible pool fail with 422.
    typo_quota = _materialize(
        "random",
        {
            "sampling_law": "stratified_propensity",
            "stratum_field": "site",
            "stratum_quotas": {"A": 2, "b": 4},
        },
    )
    assert typo_quota.status_code == 422, typo_quota.text

    missing_field_quota = _materialize(
        "random",
        {
            "sampling_law": "stratified_propensity",
            "stratum_quotas": {"nonexistent": 4},
        },
    )
    assert missing_field_quota.status_code == 422, missing_field_quota.text

    valid_quota = _materialize(
        "random",
        {
            "sampling_law": "stratified_propensity",
            "stratum_field": "site",
            "stratum_quotas": {"A": 2, "B": 4},
        },
    )
    assert valid_quota.status_code == 201, valid_quota.text

    # 3) Contextual bandit typo in feature_signals fails with 422 for linucb and thompson_sampling.
    for method in ("linucb", "thompson_sampling"):
        typo_bandit = _materialize(
            "contextual_bandit",
            {
                "limit": 3,
                "epsilon_floor": 0.05,
                "method": method,
                "feature_signals": ["uncertianty"],
            },
        )
        assert typo_bandit.status_code == 422, (method, typo_bandit.text)

        valid_bandit = _materialize(
            "contextual_bandit",
            {
                "limit": 3,
                "epsilon_floor": 0.05,
                "method": method,
                "feature_signals": ["uncertainty"],
            },
        )
        assert valid_bandit.status_code == 201, (method, valid_bandit.text)

    # 4) Plugin compatibility (compatible_task_kinds and supports_group_units) is enforced.
    @dataclass(frozen=True)
    class _StructuredOnlyUtility:
        key: str = "test_structured_only_utility"
        descriptor: PluginDescriptor = PluginDescriptor(
            key="test_structured_only_utility",
            kind="utility",
            label="Structured Only",
            description="Only structured_record, no groups.",
            compatible_task_kinds=("structured_record",),
            supports_group_units=False,
        )

        def score(self, context: UtilityContext):
            return [(item, 1.0, {"strategy": self.key}) for item in context.eligible_items]

    @dataclass(frozen=True)
    class _NoGroupClassificationUtility:
        key: str = "test_no_group_classification_utility"
        descriptor: PluginDescriptor = PluginDescriptor(
            key="test_no_group_classification_utility",
            kind="utility",
            label="No Group Classification",
            description="Classification only, no groups.",
            compatible_task_kinds=("classification",),
            supports_group_units=False,
        )

        def score(self, context: UtilityContext):
            return [(item, 1.0, {"strategy": self.key}) for item in context.eligible_items]

    @dataclass(frozen=True)
    class _StructuredOnlyProducer:
        key: str = "test_structured_only_producer"
        descriptor: PluginDescriptor = PluginDescriptor(
            key="test_structured_only_producer",
            kind="signal_producer",
            label="Structured Only Producer",
            description="Only structured_record.",
            compatible_task_kinds=("structured_record",),
        )

        def produce(self, context: UtilityContext):
            return {item.id: {"custom_sig": 1.0} for item in context.eligible_items}

    monkeypatch.setattr(
        acquisition_utilities, "_plugins", dict(acquisition_utilities._plugins)
    )
    monkeypatch.setattr(
        acquisition_utilities, "_descriptors", dict(acquisition_utilities._descriptors)
    )
    monkeypatch.setattr(signal_producers, "_plugins", dict(signal_producers._plugins))
    monkeypatch.setattr(
        signal_producers, "_descriptors", dict(signal_producers._descriptors)
    )
    acquisition_utilities.register(_StructuredOnlyUtility())
    acquisition_utilities.register(_NoGroupClassificationUtility())
    signal_producers.register(_StructuredOnlyProducer())

    wrong_task_util = _materialize(
        "test_structured_only_utility", {"limit": 2}, mode="rapid_exploration"
    )
    assert wrong_task_util.status_code == 422, wrong_task_util.text

    no_group_util = _materialize(
        "test_no_group_classification_utility",
        {"limit": 2, "unit_mode": "group"},
        mode="rapid_exploration",
    )
    assert no_group_util.status_code == 422, no_group_util.text

    wrong_task_prod = _materialize(
        "random",
        {"limit": 2, "signal_producers": ["test_structured_only_producer"]},
        mode="rapid_exploration",
    )
    assert wrong_task_prod.status_code == 422, wrong_task_prod.text


def test_egl_error_memory_filters_patterns_by_task_type(client, db):
    project, manager, _trainer, _ann_a, _ann_b = _setup_workspace_users(db, "p7a-egl-task")
    mh = _headers_for(manager)
    pid = project.id
    cls_tv = _create_task(client, mh, pid, key="cls-t", kind="classification")
    sr_tv = _create_task(client, mh, pid, key="sr-t", kind="structured_record")
    ds = client.post(
        "/api/datasets",
        json={"project_id": pid, "name": "EglDS", "source_type": "upload"},
        headers=mh,
    ).json()
    dv = client.post(
        "/api/datasets/versions",
        json={
            "project_id": pid,
            "dataset_id": ds["id"],
            "source_revision": "v1",
            "source_format": "jsonl",
            "items": [
                {
                    "stable_key": "i1",
                    "payload": {"text": "nanomolar ki binding affinity dosage unit error"},
                }
            ],
        },
        headers=mh,
    ).json()

    db.add(
        ErrorPattern(
            project_id=pid,
            task_type="structured_record",
            error_type="wrong_value_or_unit",
            causal_stage="extractor",
            field_role="value",
            description="nanomolar ki binding affinity dosage unit error",
            status="active",
        )
    )
    db.commit()

    items = (
        db.query(models.DatasetItem)
        .filter(models.DatasetItem.dataset_version_id == dv["id"])
        .all()
    )
    cls_task = db.get(models.TaskVersion, cls_tv["id"])
    sr_task = db.get(models.TaskVersion, sr_tv["id"])

    cls_signals = _compute_egl_signals_for_items(
        db,
        project_id=pid,
        dataset_version_id=dv["id"],
        task=cls_task,
        items=items,
        candidates=[],
        parameters={},
    )
    sr_signals = _compute_egl_signals_for_items(
        db,
        project_id=pid,
        dataset_version_id=dv["id"],
        task=sr_task,
        items=items,
        candidates=[],
        parameters={},
    )

    assert cls_signals[items[0].id]["error_similarity"] == pytest.approx(0.0)
    assert sr_signals[items[0].id]["error_similarity"] > 0.5


def test_certificates_count_all_submitted_review_time_including_checkpoints_and_raters(
    client, db
):
    project, manager, _trainer, ann_a, ann_b = _setup_workspace_users(db, "p7a-cert-hours")
    mh = _headers_for(manager)
    ah = _headers_for(ann_a)
    bh = _headers_for(ann_b)
    pid = project.id
    tv = _create_task(client, mh, pid, key="cert-hrs")
    ds = client.post(
        "/api/datasets",
        json={"project_id": pid, "name": "CertDS", "source_type": "upload"},
        headers=mh,
    ).json()
    dv = client.post(
        "/api/datasets/versions",
        json={
            "project_id": pid,
            "dataset_id": ds["id"],
            "source_revision": "v1",
            "source_format": "jsonl",
            "items": [
                {"stable_key": f"w{i}", "payload": {"text": f"Passage {i}"}} for i in range(4)
            ]
            + [{"stable_key": "res", "payload": {"text": "Reserve"}}],
        },
        headers=mh,
    ).json()
    rows = {
        r["stable_key"]: r
        for r in client.get(
            "/api/datasets/items",
            params={"project_id": pid, "dataset_version_id": dv["id"]},
            headers=mh,
        ).json()
    }
    sm = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "name": "cert-sm",
            "strategy": "explicit",
            "assignments": {**{f"w{i}": "working" for i in range(4)}, "res": "reserve"},
            "protected_splits": [],
            "pool_policy": {
                "working_splits": ["working"],
                "check_splits": [],
                "reserve_splits": ["reserve"],
            },
        },
        headers=mh,
    ).json()
    fb_run = client.post(
        "/api/feedback-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "producer_type": "rule",
        },
        headers=mh,
    ).json()
    fb_set = client.post(
        "/api/feedback-runs/sets",
        json={
            "project_id": pid,
            "feedback_run_id": fb_run["id"],
            "candidates": [
                {"dataset_item_id": r["id"], "output": "yes", "score": 0.7}
                for r in rows.values()
            ],
        },
        headers=mh,
    ).json()
    sel_run = client.post(
        "/api/selection-runs",
        json={
            "project_id": pid,
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "split_map_id": sm["id"],
            "operating_mode": "certified_audit",
            "strategy": "random",
            "parameters": {"limit": 2, "epsilon_floor": 0.1},
            "feedback_set_version_id": fb_set["id"],
            "seed": 7,
        },
        headers=mh,
    ).json()
    sel_set = client.post(
        f"/api/projects/{pid}/selection-runs/{sel_run['id']}/materialize",
        headers=mh,
    ).json()

    rnd = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "cert-hours-round",
            "dataset_version_id": dv["id"],
            "task_version_id": tv["id"],
            "selection_set_version_id": sel_set["id"],
            "feedback_set_version_id": fb_set["id"],
            "assistance_policy": "reveal_after_first_pass",
            "annotator_user_ids": [ann_a.id, ann_b.id],
        },
        headers=mh,
    ).json()
    assert (
        client.post(
            f"/api/rounds/{rnd['id']}/transition",
            params={"project_id": pid},
            json={"status": "open"},
            headers=mh,
        ).status_code
        == 200
    )
    round_items = client.get(
        f"/api/rounds/{rnd['id']}/items", params={"project_id": pid}, headers=mh
    ).json()
    assert len(round_items) == 2

    a_final_ids: list[int] = []
    b_final_ids: list[int] = []
    # Annotator A: checkpoint (120 + 30 = 150s) + reveal + final (60 + 10 = 70s) per item -> 440s
    # Annotator B: checkpoint (90 + 0 = 90s) + reveal + final (50 + 10 = 60s) per item -> 300s
    for ri in round_items:
        cp_a = client.post(
            "/api/rounds/decisions",
            json={
                "project_id": pid,
                "round_item_id": ri["id"],
                "output": "yes",
                "is_initial_checkpoint": True,
                "active_review_seconds": 120.0,
                "evidence_marking_seconds": 30.0,
            },
            headers=ah,
        )
        assert cp_a.status_code == 201, cp_a.text
        assert (
            client.post(
                f"/api/rounds/{rnd['id']}/items/{ri['id']}/feedback-reveal",
                json={"project_id": pid},
                headers=ah,
            ).status_code
            == 201
        )
        fin_a = client.post(
            "/api/rounds/decisions",
            json={
                "project_id": pid,
                "round_item_id": ri["id"],
                "output": "yes",
                "supersedes_decision_id": cp_a.json()["id"],
                "active_review_seconds": 60.0,
                "evidence_marking_seconds": 10.0,
            },
            headers=ah,
        )
        assert fin_a.status_code == 201, fin_a.text
        a_final_ids.append(fin_a.json()["id"])

        cp_b = client.post(
            "/api/rounds/decisions",
            json={
                "project_id": pid,
                "round_item_id": ri["id"],
                "output": "no",
                "is_initial_checkpoint": True,
                "active_review_seconds": 90.0,
                "evidence_marking_seconds": 0.0,
            },
            headers=bh,
        )
        assert cp_b.status_code == 201, cp_b.text
        assert (
            client.post(
                f"/api/rounds/{rnd['id']}/items/{ri['id']}/feedback-reveal",
                json={"project_id": pid},
                headers=bh,
            ).status_code
            == 201
        )
        fin_b = client.post(
            "/api/rounds/decisions",
            json={
                "project_id": pid,
                "round_item_id": ri["id"],
                "output": "no",
                "supersedes_decision_id": cp_b.json()["id"],
                "active_review_seconds": 50.0,
                "evidence_marking_seconds": 10.0,
            },
            headers=bh,
        )
        assert fin_b.status_code == 201, fin_b.text
        b_final_ids.append(fin_b.json()["id"])

    assert (
        client.post(
            "/api/rounds/submissions",
            json={
                "project_id": pid,
                "annotation_round_id": rnd["id"],
                "decision_ids": a_final_ids,
            },
            headers=ah,
        ).status_code
        == 201
    )
    assert (
        client.post(
            "/api/rounds/submissions",
            json={
                "project_id": pid,
                "annotation_round_id": rnd["id"],
                "decision_ids": b_final_ids,
            },
            headers=bh,
        ).status_code
        == 201
    )
    # Manager adjudicates item 0 (45 + 15 = 60s) and submits.
    adj = client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": round_items[0]["id"],
            "output": "yes",
            "decision_kind": "adjudication",
            "active_review_seconds": 45.0,
            "evidence_marking_seconds": 15.0,
        },
        headers=mh,
    )
    assert adj.status_code == 201, adj.text
    assert (
        client.post(
            "/api/rounds/submissions",
            json={
                "project_id": pid,
                "annotation_round_id": rnd["id"],
                "decision_ids": [adj.json()["id"]],
            },
            headers=mh,
        ).status_code
        == 201
    )
    assert (
        client.post(
            f"/api/rounds/{rnd['id']}/transition",
            params={"project_id": pid},
            json={"status": "closed"},
            headers=mh,
        ).status_code
        == 200
    )

    cert = client.post(
        f"/api/projects/{pid}/certificates/evaluate",
        json={"round_ids": [rnd["id"]], "split_map_id": sm["id"]},
        headers=mh,
    )
    assert cert.status_code == 200, cert.text
    body = cert.json()
    expected_seconds = 440.0 + 300.0 + 60.0  # 800.0s across checkpoints + A + B + adjudicator
    assert body["ipw_error_certificate"]["total_expert_hours"] == pytest.approx(
        expected_seconds / 3600.0
    )
