"""Phase 7A Slice 5 regression tests: workflow rounds & guidelines low fixes."""

from __future__ import annotations

from sqlalchemy.orm import Query
from test_workflow import (
    _headers,
    _user,
)
from test_workflow import workflow_data as workflow_data
from test_workflow import workflow_scope as workflow_scope

from al_medlit.auth.models import User
from al_medlit.core.exceptions import ConflictError
from al_medlit.project.models import Project
from al_medlit.workflow import models, schemas
from al_medlit.workflow.services import rounds as round_service
from al_medlit.workspace import service as workspace_service
from al_medlit.workspace.models import Workspace, WorkspaceMember


def _create_cycle(client, project_id: int, tv_id: int, dv_id: int, headers: dict[str, str]) -> dict:
    resp = client.post(
        "/api/cycles",
        json={
            "project_id": project_id,
            "name": "Cycle 1",
            "task_version_id": tv_id,
            "source_dataset_version_id": dv_id,
            "feedback_sources": [{"producer_type": "rule", "name": "rule-v1"}],
            "operating_mode": "rapid_exploration",
        },
        headers=headers,
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


def _create_guideline_and_revision(
    client,
    project_id: int,
    task_def_id: int,
    task_version_id: int,
    headers: dict[str, str],
    *,
    name: str,
    markdown: str,
) -> tuple[dict, dict]:
    g = client.post(
        "/api/workflow-guidelines",
        json={
            "project_id": project_id,
            "task_definition_id": task_def_id,
            "name": name,
        },
        headers=headers,
    )
    assert g.status_code == 201, g.text
    guideline = g.json()
    rev = client.post(
        "/api/workflow-guidelines/revisions",
        json={
            "project_id": project_id,
            "guideline_id": guideline["id"],
            "task_version_id": task_version_id,
            "markdown": markdown,
        },
        headers=headers,
    )
    assert rev.status_code == 201, rev.text
    return guideline, rev.json()


def _create_feedback_set(client, project_id: int, dv_id: int, tv_id: int, headers: dict[str, str]):
    items_resp = client.get(
        "/api/datasets/items",
        params={"project_id": project_id, "dataset_version_id": dv_id},
        headers=headers,
    )
    assert items_resp.status_code == 200, items_resp.text
    items = items_resp.json()
    fr = client.post(
        "/api/feedback-runs",
        json={
            "project_id": project_id,
            "dataset_version_id": dv_id,
            "task_version_id": tv_id,
            "producer_type": "rule",
        },
        headers=headers,
    )
    assert fr.status_code == 201, fr.text
    fs = client.post(
        "/api/feedback-runs/sets",
        json={
            "project_id": project_id,
            "feedback_run_id": fr.json()["id"],
            "candidates": [
                {"dataset_item_id": item["id"], "output": {"label": "positive"}}
                for item in items
            ],
        },
        headers=headers,
    )
    assert fs.status_code == 201, fs.text
    return fs.json()


def test_refuse_round_creation_and_opening_on_cancelled_cycle(
    client, db, workflow_scope, workflow_data
):
    pid = workflow_scope.project.id
    tv_id = workflow_data.task_version.id
    dv_id = workflow_data.dataset_version.id
    mh = _headers(workflow_scope.manager)

    # 1) Already-cancelled cycle -> refused at round creation (409)
    cancelled_cycle = _create_cycle(client, pid, tv_id, dv_id, mh)
    cancel_resp = client.post(
        f"/api/cycles/{cancelled_cycle['id']}/transition",
        params={"project_id": pid},
        json={"status": "cancelled", "current_stage": "pool"},
        headers=mh,
    )
    assert cancel_resp.status_code == 200, cancel_resp.text

    create_on_cancelled = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "Round on cancelled cycle",
            "cycle_id": cancelled_cycle["id"],
            "dataset_version_id": dv_id,
            "task_version_id": tv_id,
            "assistance_policy": "blind",
            "reannotation_mode": "full_dataset",
            "open_to_all_annotators": True,
        },
        headers=mh,
    )
    assert create_on_cancelled.status_code == 409, create_on_cancelled.text
    assert "cancelled" in create_on_cancelled.json()["detail"].lower()

    # 2) Draft round created while cycle is active, then cycle cancelled -> refused on open (409)
    active_cycle = _create_cycle(client, pid, tv_id, dv_id, mh)
    draft_round = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "Draft round before cancel",
            "cycle_id": active_cycle["id"],
            "dataset_version_id": dv_id,
            "task_version_id": tv_id,
            "assistance_policy": "blind",
            "reannotation_mode": "full_dataset",
            "open_to_all_annotators": True,
        },
        headers=mh,
    )
    assert draft_round.status_code == 201, draft_round.text
    round_id = draft_round.json()["id"]

    cancel_active = client.post(
        f"/api/cycles/{active_cycle['id']}/transition",
        params={"project_id": pid},
        json={"status": "cancelled", "current_stage": "pool"},
        headers=mh,
    )
    assert cancel_active.status_code == 200, cancel_active.text

    open_after_cancel = client.post(
        f"/api/rounds/{round_id}/transition",
        params={"project_id": pid},
        json={"status": "open"},
        headers=mh,
    )
    assert open_after_cancel.status_code == 409, open_after_cancel.text
    assert "cancelled" in open_after_cancel.json()["detail"].lower()
    assert db.get(models.AnnotationRound, round_id).status == "draft"


def test_refuse_round_creation_and_opening_on_retired_guideline(
    client, db, workflow_scope, workflow_data
):
    pid = workflow_scope.project.id
    td_id = workflow_data.task.id
    tv_id = workflow_data.task_version.id
    dv_id = workflow_data.dataset_version.id
    mh = _headers(workflow_scope.manager)

    # 1) Already-retired guideline revision -> refused at round creation (409)
    _g1, rev1 = _create_guideline_and_revision(
        client, pid, td_id, tv_id, mh, name="Retired G1", markdown="# Retired v1"
    )
    retire1 = client.post(
        f"/api/workflow-guidelines/revisions/{rev1['id']}/transition",
        params={"project_id": pid},
        json={"status": "retired"},
        headers=mh,
    )
    assert retire1.status_code == 200, retire1.text

    create_on_retired = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "Round on retired guideline",
            "guideline_revision_id": rev1["id"],
            "dataset_version_id": dv_id,
            "task_version_id": tv_id,
            "assistance_policy": "blind",
            "reannotation_mode": "full_dataset",
            "annotator_user_ids": [workflow_scope.annotator.id],
        },
        headers=mh,
    )
    assert create_on_retired.status_code == 409, create_on_retired.text
    assert "retired" in create_on_retired.json()["detail"].lower()

    # 2) Draft round created while guideline is draft, then retired -> refused on open (409)
    _g2, rev2 = _create_guideline_and_revision(
        client, pid, td_id, tv_id, mh, name="Later Retired G2", markdown="# Will retire"
    )
    draft_round = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "Draft round before retire",
            "guideline_revision_id": rev2["id"],
            "dataset_version_id": dv_id,
            "task_version_id": tv_id,
            "assistance_policy": "blind",
            "reannotation_mode": "full_dataset",
            "annotator_user_ids": [workflow_scope.annotator.id],
        },
        headers=mh,
    )
    assert draft_round.status_code == 201, draft_round.text
    round_id = draft_round.json()["id"]

    retire2 = client.post(
        f"/api/workflow-guidelines/revisions/{rev2['id']}/transition",
        params={"project_id": pid},
        json={"status": "retired"},
        headers=mh,
    )
    assert retire2.status_code == 200, retire2.text

    open_after_retire = client.post(
        f"/api/rounds/{round_id}/transition",
        params={"project_id": pid},
        json={"status": "open"},
        headers=mh,
    )
    assert open_after_retire.status_code == 409, open_after_retire.text
    assert "retired" in open_after_retire.json()["detail"].lower()
    assert db.get(models.AnnotationRound, round_id).status == "draft"


def test_annotator_reads_pinned_guideline_markdown_and_scoped_guideline_endpoints(
    client, db, workflow_scope, workflow_data
):
    pid = workflow_scope.project.id
    td_id = workflow_data.task.id
    tv_id = workflow_data.task_version.id
    dv_id = workflow_data.dataset_version.id
    mh = _headers(workflow_scope.manager)
    ah = _headers(workflow_scope.annotator)

    unassigned_ann = _user(db, "phase7a-unassigned-ann")
    workspace_service.add_member(
        db, workflow_scope.workspace.id, unassigned_ann.id, role="annotator"
    )
    db.commit()
    uh = _headers(unassigned_ann)

    g1, rev1 = _create_guideline_and_revision(
        client, pid, td_id, tv_id, mh, name="Pinned Guideline", markdown="# Pinned instructions"
    )
    rev2_resp = client.post(
        "/api/workflow-guidelines/revisions",
        json={
            "project_id": pid,
            "guideline_id": g1["id"],
            "task_version_id": tv_id,
            "markdown": "# Unpinned draft v2",
        },
        headers=mh,
    )
    assert rev2_resp.status_code == 201, rev2_resp.text
    rev2 = rev2_resp.json()

    g2, rev_other = _create_guideline_and_revision(
        client, pid, td_id, tv_id, mh, name="Unpinned Guideline", markdown="# Secret other"
    )

    # Create a draft round pinning G1/rev1 assigned to annotator
    round_resp = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "Guided round",
            "guideline_revision_id": rev1["id"],
            "dataset_version_id": dv_id,
            "task_version_id": tv_id,
            "assistance_policy": "blind",
            "reannotation_mode": "full_dataset",
            "annotator_user_ids": [workflow_scope.annotator.id],
        },
        headers=mh,
    )
    assert round_resp.status_code == 201, round_resp.text
    round_id = round_resp.json()["id"]

    # While still draft, annotator cannot enumerate guidelines/revisions
    assert (
        client.get("/api/workflow-guidelines", params={"project_id": pid}, headers=ah).status_code
        == 403
    )
    assert (
        client.get(
            "/api/workflow-guidelines/revisions",
            params={"project_id": pid, "guideline_id": g1["id"]},
            headers=ah,
        ).status_code
        == 403
    )

    # Open the round
    opened = client.post(
        f"/api/rounds/{round_id}/transition",
        params={"project_id": pid},
        json={"status": "open"},
        headers=mh,
    )
    assert opened.status_code == 200, opened.text

    # 1) work-context returns pinned guideline markdown
    wc = client.get(f"/api/rounds/{round_id}/work-context", headers=ah)
    assert wc.status_code == 200, wc.text
    assert wc.json()["guideline"]["guideline_revision_id"] == rev1["id"]
    assert wc.json()["guideline"]["markdown"] == "# Pinned instructions"

    # 2) workspace my-work/rounds also includes markdown
    my_rounds = client.get(
        f"/api/workspaces/{workflow_scope.workspace.id}/my-work/rounds", headers=ah
    )
    assert my_rounds.status_code == 200, my_rounds.text
    matching = [entry for entry in my_rounds.json() if entry["round"]["id"] == round_id]
    assert len(matching) == 1
    assert matching[0]["guideline"]["markdown"] == "# Pinned instructions"

    # 3) Assigned annotator can list ONLY pinned guidelines and ONLY pinned revisions
    g_list = client.get("/api/workflow-guidelines", params={"project_id": pid}, headers=ah)
    assert g_list.status_code == 200, g_list.text
    assert [entry["id"] for entry in g_list.json()] == [g1["id"]]

    r_list = client.get(
        "/api/workflow-guidelines/revisions",
        params={"project_id": pid, "guideline_id": g1["id"]},
        headers=ah,
    )
    assert r_list.status_code == 200, r_list.text
    assert [entry["id"] for entry in r_list.json()] == [rev1["id"]]
    assert r_list.json()[0]["markdown"] == "# Pinned instructions"

    # Unpinned guideline or bogus ID stays 403 for annotator
    assert (
        client.get(
            "/api/workflow-guidelines/revisions",
            params={"project_id": pid, "guideline_id": g2["id"]},
            headers=ah,
        ).status_code
        == 403
    )
    assert (
        client.get(
            "/api/workflow-guidelines/revisions",
            params={"project_id": pid, "guideline_id": 999999},
            headers=ah,
        ).status_code
        == 403
    )

    # Unassigned annotator stays 403 on both endpoints
    assert (
        client.get("/api/workflow-guidelines", params={"project_id": pid}, headers=uh).status_code
        == 403
    )
    assert (
        client.get(
            "/api/workflow-guidelines/revisions",
            params={"project_id": pid, "guideline_id": g1["id"]},
            headers=uh,
        ).status_code
        == 403
    )

    # Manager continues to see all guidelines and all revisions
    mg_list = client.get("/api/workflow-guidelines", params={"project_id": pid}, headers=mh)
    assert mg_list.status_code == 200, mg_list.text
    assert {entry["id"] for entry in mg_list.json()} == {g1["id"], g2["id"]}
    mr_list = client.get(
        "/api/workflow-guidelines/revisions",
        params={"project_id": pid, "guideline_id": g1["id"]},
        headers=mh,
    )
    assert mr_list.status_code == 200, mr_list.text
    assert [entry["id"] for entry in mr_list.json()] == [rev1["id"], rev2["id"]]

    # Cancelled round pinning G2 for unassigned_ann does NOT grant read access
    cancelled_round = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "Cancelled guided round",
            "guideline_revision_id": rev_other["id"],
            "dataset_version_id": dv_id,
            "task_version_id": tv_id,
            "assistance_policy": "blind",
            "reannotation_mode": "full_dataset",
            "annotator_user_ids": [unassigned_ann.id],
        },
        headers=mh,
    )
    assert cancelled_round.status_code == 201, cancelled_round.text
    cancel_r = client.post(
        f"/api/rounds/{cancelled_round.json()['id']}/transition",
        params={"project_id": pid},
        json={"status": "cancelled"},
        headers=mh,
    )
    assert cancel_r.status_code == 200, cancel_r.text
    assert (
        client.get("/api/workflow-guidelines", params={"project_id": pid}, headers=uh).status_code
        == 403
    )

    # Closed round remains readable by assigned annotator (even if rev1 is later retired)
    round_items = client.get(
        f"/api/rounds/{round_id}/work-items",
        params={"project_id": pid},
        headers=ah,
    ).json()
    decision_ids = []
    for entry in round_items:
        d = client.post(
            "/api/rounds/decisions",
            json={
                "project_id": pid,
                "round_item_id": entry["round_item"]["id"],
                "output": {"label": "positive"},
            },
            headers=ah,
        )
        assert d.status_code == 201, d.text
        decision_ids.append(d.json()["id"])
    sub = client.post(
        "/api/rounds/submissions",
        json={
            "project_id": pid,
            "annotation_round_id": round_id,
            "decision_ids": decision_ids,
        },
        headers=ah,
    )
    assert sub.status_code == 201, sub.text
    closed = client.post(
        f"/api/rounds/{round_id}/transition",
        params={"project_id": pid},
        json={"status": "closed"},
        headers=mh,
    )
    assert closed.status_code == 200, closed.text
    retire_after_close = client.post(
        f"/api/workflow-guidelines/revisions/{rev1['id']}/transition",
        params={"project_id": pid},
        json={"status": "retired"},
        headers=mh,
    )
    assert retire_after_close.status_code == 200, retire_after_close.text

    closed_g = client.get("/api/workflow-guidelines", params={"project_id": pid}, headers=ah)
    assert closed_g.status_code == 200, closed_g.text
    assert [entry["id"] for entry in closed_g.json()] == [g1["id"]]
    closed_wc = client.get(f"/api/rounds/{round_id}/work-context", headers=ah)
    assert closed_wc.status_code == 200, closed_wc.text
    assert closed_wc.json()["guideline"]["markdown"] == "# Pinned instructions"


def test_server_decides_is_initial_checkpoint_across_policies_and_after_reveal(
    client, db, workflow_scope, workflow_data
):
    pid = workflow_scope.project.id
    tv_id = workflow_data.task_version.id
    mh = _headers(workflow_scope.manager)
    ah = _headers(workflow_scope.annotator)

    ds = client.post(
        "/api/datasets",
        json={"project_id": pid, "name": "Checkpoint pool", "source_type": "upload"},
        headers=mh,
    )
    assert ds.status_code == 201, ds.text
    dv = client.post(
        "/api/datasets/versions",
        json={
            "project_id": pid,
            "dataset_id": ds.json()["id"],
            "source_revision": "1",
            "source_format": "jsonl",
            "items": [
                {"stable_key": f"cp-{i}", "payload": {"text": f"Paper {i}"}}
                for i in range(3)
            ],
        },
        headers=mh,
    )
    assert dv.status_code == 201, dv.text
    dv_id = dv.json()["id"]

    second_ann = _user(db, "phase7a-cp-ann2")
    workspace_service.add_member(db, workflow_scope.workspace.id, second_ann.id, role="annotator")
    db.commit()
    bh = _headers(second_ann)

    fs = _create_feedback_set(client, pid, dv_id, tv_id, mh)

    # 1) reveal_after_first_pass
    r_reveal = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "Reveal first pass",
            "dataset_version_id": dv_id,
            "task_version_id": tv_id,
            "assistance_policy": "reveal_after_first_pass",
            "feedback_set_version_id": fs["id"],
            "reannotation_mode": "full_dataset",
            "annotator_user_ids": [
                workflow_scope.annotator.id,
                second_ann.id,
                workflow_scope.manager.id,
            ],
        },
        headers=mh,
    )
    assert r_reveal.status_code == 201, r_reveal.text
    rid_reveal = r_reveal.json()["id"]
    assert (
        client.post(
            f"/api/rounds/{rid_reveal}/transition",
            params={"project_id": pid},
            json={"status": "open"},
            headers=mh,
        ).status_code
        == 200
    )
    reveal_items = client.get(
        f"/api/rounds/{rid_reveal}/items", params={"project_id": pid}, headers=mh
    ).json()
    item0 = reveal_items[0]["id"]
    item1 = reveal_items[1]["id"]

    # First annotation on item0 with client sending is_initial_checkpoint=False -> server sets True
    first_dec = client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": item0,
            "output": {"label": "negative"},
            "is_initial_checkpoint": False,
        },
        headers=ah,
    )
    assert first_dec.status_code == 201, first_dec.text
    assert first_dec.json()["is_initial_checkpoint"] is True

    # Reveal succeeds because server marked first_dec as initial checkpoint
    reveal_resp = client.post(
        f"/api/rounds/{rid_reveal}/items/{item0}/feedback-reveal",
        json={"project_id": pid},
        headers=ah,
    )
    assert reveal_resp.status_code == 201, reveal_resp.text

    # Forging is_initial_checkpoint=True AFTER reveal -> server forces False
    forged_after_reveal = client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": item0,
            "output": {"label": "positive"},
            "is_initial_checkpoint": True,
        },
        headers=ah,
    )
    assert forged_after_reveal.status_code == 201, forged_after_reveal.text
    assert forged_after_reveal.json()["is_initial_checkpoint"] is False
    checkpoint_count = (
        db.query(models.RoundAnnotationDecision)
        .filter_by(
            round_item_id=item0,
            annotator_user_id=workflow_scope.annotator.id,
            is_initial_checkpoint=True,
        )
        .count()
    )
    assert checkpoint_count == 1

    # Second decision BEFORE reveal forging is_initial_checkpoint=True -> server forces False
    item1_first = client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": item1,
            "output": {"label": "negative"},
            "is_initial_checkpoint": True,
        },
        headers=ah,
    )
    assert item1_first.status_code == 201, item1_first.text
    assert item1_first.json()["is_initial_checkpoint"] is True
    item1_dup = client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": item1,
            "output": {"label": "positive"},
            "is_initial_checkpoint": True,
        },
        headers=ah,
    )
    assert item1_dup.status_code == 201, item1_dup.text
    assert item1_dup.json()["is_initial_checkpoint"] is False

    # Another annotator's first decision on the same item STILL gets is_initial_checkpoint=True
    other_first = client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": item1,
            "output": {"label": "negative"},
        },
        headers=bh,
    )
    assert other_first.status_code == 201, other_first.text
    assert other_first.json()["is_initial_checkpoint"] is True

    # Adjudication forging is_initial_checkpoint=True before reveal -> server forces False
    adj_forged = client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": item1,
            "output": {"label": "positive"},
            "decision_kind": "adjudication",
            "is_initial_checkpoint": True,
        },
        headers=mh,
    )
    assert adj_forged.status_code == 201, adj_forged.text
    assert adj_forged.json()["is_initial_checkpoint"] is False

    # 2) immediate_suggestions: forging is_initial_checkpoint=True before or after reveal -> False
    r_imm = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "Immediate suggestions",
            "dataset_version_id": dv_id,
            "task_version_id": tv_id,
            "assistance_policy": "immediate_suggestions",
            "feedback_set_version_id": fs["id"],
            "reannotation_mode": "full_dataset",
            "annotator_user_ids": [workflow_scope.annotator.id],
        },
        headers=mh,
    )
    assert r_imm.status_code == 201, r_imm.text
    rid_imm = r_imm.json()["id"]
    assert (
        client.post(
            f"/api/rounds/{rid_imm}/transition",
            params={"project_id": pid},
            json={"status": "open"},
            headers=mh,
        ).status_code
        == 200
    )
    imm_items = client.get(
        f"/api/rounds/{rid_imm}/items", params={"project_id": pid}, headers=mh
    ).json()
    imm_before = client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": imm_items[0]["id"],
            "output": {"label": "positive"},
            "is_initial_checkpoint": True,
        },
        headers=ah,
    )
    assert imm_before.status_code == 201, imm_before.text
    assert imm_before.json()["is_initial_checkpoint"] is False

    assert (
        client.post(
            f"/api/rounds/{rid_imm}/items/{imm_items[1]['id']}/feedback-reveal",
            json={"project_id": pid},
            headers=ah,
        ).status_code
        == 201
    )
    imm_after = client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": imm_items[1]["id"],
            "output": {"label": "positive"},
            "is_initial_checkpoint": True,
        },
        headers=ah,
    )
    assert imm_after.status_code == 201, imm_after.text
    assert imm_after.json()["is_initial_checkpoint"] is False

    # 3) blind: forging is_initial_checkpoint=True -> False
    r_blind = client.post(
        "/api/rounds",
        json={
            "project_id": pid,
            "name": "Blind round",
            "dataset_version_id": dv_id,
            "task_version_id": tv_id,
            "assistance_policy": "blind",
            "reannotation_mode": "full_dataset",
            "annotator_user_ids": [workflow_scope.annotator.id],
        },
        headers=mh,
    )
    assert r_blind.status_code == 201, r_blind.text
    rid_blind = r_blind.json()["id"]
    assert (
        client.post(
            f"/api/rounds/{rid_blind}/transition",
            params={"project_id": pid},
            json={"status": "open"},
            headers=mh,
        ).status_code
        == 200
    )
    blind_items = client.get(
        f"/api/rounds/{rid_blind}/items", params={"project_id": pid}, headers=mh
    ).json()
    blind_forged = client.post(
        "/api/rounds/decisions",
        json={
            "project_id": pid,
            "round_item_id": blind_items[0]["id"],
            "output": {"label": "positive"},
            "is_initial_checkpoint": True,
        },
        headers=ah,
    )
    assert blind_forged.status_code == 201, blind_forged.text
    assert blind_forged.json()["is_initial_checkpoint"] is False


def test_open_transition_lock_order_rollback_and_superuser_assignee_expansion(
    client, db, testing_session_factory, monkeypatch, workflow_scope, workflow_data
):
    pid = workflow_scope.project.id
    tv_id = workflow_data.task_version.id
    dv_id = workflow_data.dataset_version.id

    superuser = User(
        username="phase7a-superuser",
        password_hash="test-only",
        display_name="Superuser",
        is_active=True,
        is_superuser=True,
    )
    db.add(superuser)
    db.flush()
    workspace_service.add_member(db, workflow_scope.workspace.id, superuser.id, role="annotator")
    extra_ann = _user(db, "phase7a-lock-extra")
    workspace_service.add_member(db, workflow_scope.workspace.id, extra_ann.id, role="annotator")
    db.commit()

    # 1) Direct _lock_round_for_open_transition rolls back cleanly when locked_user_ids misses
    #    actual assignees so Project/AnnotationRound locks are never left held on retry/error.
    direct_round = round_service.create_annotation_round(
        db,
        schemas.AnnotationRoundCreate(
            project_id=pid,
            name="Direct lock rollback check",
            dataset_version_id=dv_id,
            task_version_id=tv_id,
            assistance_policy="blind",
            reannotation_mode="full_dataset",
            annotator_user_ids=[workflow_scope.annotator.id, extra_ann.id],
        ),
        workflow_scope.manager,
    )
    rollback_calls = 0
    real_rollback = db.rollback

    def spy_rollback():
        nonlocal rollback_calls
        rollback_calls += 1
        return real_rollback()

    monkeypatch.setattr(db, "rollback", spy_rollback)
    try:
        round_service._lock_round_for_open_transition(
            db,
            pid,
            direct_round.id,
            locked_user_ids={workflow_scope.annotator.id},
        )
        raise AssertionError("Expected RoundAssigneesChangedError")
    except round_service.RoundAssigneesChangedError:
        pass
    assert rollback_calls >= 1

    # 2) Superuser opening a round whose assignees expand to include the superuser itself:
    #    tenancy does NOT lock WorkspaceMember for a superuser actor unless the superuser is in
    #    related_user_ids, so the route must NOT treat superuser.id as already member-locked.
    su_round = round_service.create_annotation_round(
        db,
        schemas.AnnotationRoundCreate(
            project_id=pid,
            name="Superuser lock check",
            dataset_version_id=dv_id,
            task_version_id=tv_id,
            assistance_policy="blind",
            reannotation_mode="full_dataset",
            annotator_user_ids=[workflow_scope.annotator.id],
        ),
        workflow_scope.manager,
    )

    recorded: list[tuple[object, bool, str]] = []
    real_with_for_update = Query.with_for_update
    original_first = Query.first
    expanded_to_superuser = False

    def track_with_for_update(query, *args, **kwargs):
        locked = real_with_for_update(query, *args, **kwargs)
        if not query.session.info.get("ignore_lock_trace"):
            recorded.append((
                query.column_descriptions[0].get("entity"),
                bool(kwargs.get("read", False)),
                str(locked.statement),
            ))
        return locked

    def inject_superuser_assignee(query):
        nonlocal expanded_to_superuser
        if (
            not query.session.info.get("ignore_lock_trace")
            and query.column_descriptions[0].get("entity") is models.AnnotationRound
            and getattr(query, "_for_update_arg", None) is not None
            and not expanded_to_superuser
        ):
            expanded_to_superuser = True
            with testing_session_factory() as other_db:
                other_db.info["ignore_lock_trace"] = True
                round_service.update_annotation_round_assignees(
                    other_db,
                    pid,
                    su_round.id,
                    schemas.AnnotationRoundAssigneesUpdate(
                        annotator_user_ids=[workflow_scope.annotator.id, superuser.id]
                    ),
                )
        return original_first(query)

    monkeypatch.setattr(Query, "with_for_update", track_with_for_update)
    monkeypatch.setattr(Query, "first", inject_superuser_assignee)

    resp = client.post(
        f"/api/rounds/{su_round.id}/transition",
        params={"project_id": pid},
        json={"status": "open"},
        headers=_headers(superuser),
    )
    assert resp.status_code == 200, resp.text
    assert expanded_to_superuser is True
    # Must have retried (2 full lock sequences: 10 lock acquisitions total)
    assert len(recorded) == 10, f"Expected retry after superuser added to assignees, got {recorded}"
    tail_entities = [(entity, read_only) for entity, read_only, _ in recorded[-5:]]
    assert tail_entities == [
        (User, False),
        (Workspace, True),
        (WorkspaceMember, False),
        (Project, False),
        (models.AnnotationRound, False),
    ]
    user_sql = next(sql for entity, _, sql in recorded[-5:] if entity is User)
    assert "ORDER BY users.id" in user_sql

    # 3) Direct service transition with unsorted assignees follows canonical lock order
    #    and raises ConflictError only if all 3 retries see concurrent expansion.
    monkeypatch.setattr(Query, "first", original_first)
    recorded.clear()
    unsorted_round = round_service.create_annotation_round(
        db,
        schemas.AnnotationRoundCreate(
            project_id=pid,
            name="Unsorted direct open",
            dataset_version_id=dv_id,
            task_version_id=tv_id,
            assistance_policy="blind",
            reannotation_mode="full_dataset",
            annotator_user_ids=[extra_ann.id, workflow_scope.annotator.id],
        ),
        workflow_scope.manager,
    )
    recorded.clear()
    opened_direct = round_service.transition_annotation_round(
        db, pid, unsorted_round.id, "open"
    )
    assert opened_direct.status == "open"
    assert [(entity, read_only) for entity, read_only, _ in recorded] == [
        (User, False),
        (Workspace, True),
        (WorkspaceMember, False),
        (Project, False),
        (models.AnnotationRound, False),
    ]
    assert "ORDER BY users.id" in recorded[0][2]
    assert "workspace_members.workspace_id" in recorded[2][2]
    assert "workspace_members.user_id" in recorded[2][2]
    assert ConflictError is not None
