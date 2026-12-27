"""Backend verification for manager adjudication in open assisted rounds (Phase 6 Slice 4)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from test_workflow import _headers, _user
from test_workflow import workflow_data as workflow_data
from test_workflow import workflow_scope as workflow_scope

from al_medlit.co_learning.error_guideline_learning.models import ErrorPattern
from al_medlit.workflow import models, schemas, service
from al_medlit.workspace import service as workspace_service
from al_medlit.workspace.models import WorkspaceMember

ASSISTED_POLICIES = ["immediate_suggestions", "reveal_after_first_pass"]


def _setup_open_assisted_round(
    client,
    db,
    workflow_scope,
    workflow_data,
    *,
    policy: str,
    assign_manager: bool,
):
    project = workflow_scope.project
    project.settings = {
        "modules": ["data", "annotate", "models", "train", "learning", "guidelines"],
    }
    manager_member = (
        db.query(WorkspaceMember)
        .filter_by(workspace_id=workflow_scope.workspace.id, user_id=workflow_scope.manager.id)
        .one()
    )
    manager_member.role = "manager"

    second_annotator = _user(db, f"assisted-adj-annotator-2-{policy}-{assign_manager}")
    workspace_service.add_member(
        db, workflow_scope.workspace.id, second_annotator.id, role="annotator"
    )
    db.commit()

    dataset = service.create_dataset(
        db,
        schemas.DatasetCreate(
            project_id=project.id,
            name=f"Assisted adjudication dataset ({policy}-{assign_manager})",
            source_type="public_registry",
        ),
        workflow_scope.manager,
    )
    dataset_version = service.create_dataset_version(
        db,
        schemas.DatasetVersionCreate(
            project_id=project.id,
            dataset_id=dataset.id,
            source_uri="hf://example/assisted-adjudication",
            source_revision="abcdef0123456789",
            source_format="jsonl",
            data_schema={"text": "string"},
            provenance={"registry": "huggingface"},
            license_info={"name": "apache-2.0"},
            items=[
                schemas.DatasetItemCreate(
                    stable_key="item-1",
                    group_key="group-1",
                    payload={"text": "Borderline positive study abstract."},
                ),
                schemas.DatasetItemCreate(
                    stable_key="item-2",
                    group_key="group-2",
                    payload={"text": "Clear positive study abstract."},
                ),
            ],
        ),
        workflow_scope.manager,
    )
    dataset_items = service.list_dataset_items(db, project.id, dataset_version.id)

    cycle = service.create_learning_cycle(
        db,
        schemas.LearningCycleCreate(
            project_id=project.id,
            name=f"Assisted adjudication cycle ({policy})",
            task_version_id=workflow_data.task_version.id,
            source_dataset_version_id=dataset_version.id,
            goal="error_remediation",
            operating_mode="rapid_exploration",
            feedback_sources=[
                schemas.LearningFeedbackSource(
                    producer_type="external_llm",
                    name="local-llm",
                    provider="approved-local",
                    external_model_id="reviewer-llm",
                    exact_revision="rev-1",
                    data_egress_policy={"mode": "local_only"},
                )
            ],
        ),
        workflow_scope.manager,
    )

    feedback_run = service.create_feedback_run(
        db,
        schemas.FeedbackRunCreate(
            project_id=project.id,
            cycle_id=cycle.id,
            dataset_version_id=dataset_version.id,
            task_version_id=workflow_data.task_version.id,
            producer_type="external_llm",
            provider="approved-local",
            external_model_id="reviewer-llm",
            exact_revision="rev-1",
            prompt_template_hash="a" * 64,
            configuration={"temperature": 0},
            data_egress_policy={"mode": "local_only"},
        ),
        workflow_scope.manager,
    )
    feedback_set = service.create_feedback_set(
        db,
        schemas.FeedbackSetCreate(
            project_id=project.id,
            feedback_run_id=feedback_run.id,
            candidates=[
                schemas.FeedbackCandidateCreate(
                    dataset_item_id=item.id,
                    output={"label": "positive"},
                    score=0.92,
                )
                for item in dataset_items
            ],
        ),
        workflow_scope.manager,
    )
    candidates = {
        candidate.dataset_item_id: candidate
        for candidate in service.list_feedback_candidates(db, project.id, feedback_set.id)
    }

    annotators = [workflow_scope.annotator, second_annotator]
    assigned_ids = [actor.id for actor in annotators]
    if assign_manager:
        assigned_ids.append(workflow_scope.manager.id)

    create_round = client.post(
        "/api/rounds",
        json={
            "project_id": project.id,
            "cycle_id": cycle.id,
            "name": f"Open assisted round ({policy})",
            "dataset_version_id": dataset_version.id,
            "task_version_id": workflow_data.task_version.id,
            "feedback_set_version_id": feedback_set.id,
            "assistance_policy": policy,
            "reannotation_mode": "full_dataset",
            "open_to_all_annotators": False,
            "annotator_user_ids": assigned_ids,
        },
        headers=_headers(workflow_scope.manager),
    )
    assert create_round.status_code == 201, create_round.text
    annotation_round = create_round.json()

    opened = client.post(
        f"/api/rounds/{annotation_round['id']}/transition",
        params={"project_id": project.id},
        json={"status": "open"},
        headers=_headers(workflow_scope.manager),
    )
    assert opened.status_code == 200, opened.text

    items_resp = client.get(
        f"/api/rounds/{annotation_round['id']}/items",
        params={"project_id": project.id},
        headers=_headers(workflow_scope.manager),
    )
    assert items_resp.status_code == 200, items_resp.text
    return SimpleNamespace(
        project=project,
        manager=workflow_scope.manager,
        annotators=annotators,
        annotation_round=annotation_round,
        items=items_resp.json(),
        candidates=candidates,
        policy=policy,
    )


def _reveal(client, ctx, actor, round_item):
    candidate = ctx.candidates[round_item["dataset_item_id"]]
    return client.post(
        f"/api/rounds/{ctx.annotation_round['id']}/items/{round_item['id']}/feedback-reveal",
        json={
            "project_id": ctx.project.id,
            "candidate_key": candidate.candidate_key,
            "context": {"surface": "workbench"},
        },
        headers=_headers(actor),
    )


def _post_decision(
    client,
    ctx,
    actor,
    round_item,
    *,
    output: dict,
    decision_kind: str = "annotation",
    is_initial_checkpoint: bool = False,
    feedback_decision: dict | None = None,
):
    payload: dict = {
        "project_id": ctx.project.id,
        "round_item_id": round_item["id"],
        "output": output,
        "decision_kind": decision_kind,
        "is_initial_checkpoint": is_initial_checkpoint,
    }
    if feedback_decision is not None:
        payload["feedback_decision"] = feedback_decision
    return client.post("/api/rounds/decisions", json=payload, headers=_headers(actor))


def _submit_round(client, ctx, actor, decision_ids: list[int]):
    return client.post(
        "/api/rounds/submissions",
        json={
            "project_id": ctx.project.id,
            "annotation_round_id": ctx.annotation_round["id"],
            "decision_ids": decision_ids,
        },
        headers=_headers(actor),
    )


@pytest.mark.parametrize("policy", ASSISTED_POLICIES)
def test_unassigned_manager_adjudicates_submits_and_publishes_in_open_assisted_round(
    client, db, workflow_scope, workflow_data, policy
):
    """Unassigned manager adjudicates without reveal in open assisted rounds (with EGL active)."""
    ctx = _setup_open_assisted_round(
        client, db, workflow_scope, workflow_data, policy=policy, assign_manager=False
    )
    assert ctx.manager.id not in ctx.annotation_round["annotator_user_ids"]

    annotator_submissions: list[int] = []
    for actor, first_label in zip(ctx.annotators, ("positive", "negative"), strict=True):
        decision_ids: list[int] = []
        for idx, item in enumerate(ctx.items):
            target_output = {"label": first_label if idx == 0 else "positive"}
            if policy == "reveal_after_first_pass":
                checkpoint = _post_decision(
                    client,
                    ctx,
                    actor,
                    item,
                    output=target_output,
                    is_initial_checkpoint=True,
                )
                assert checkpoint.status_code == 201, checkpoint.text
            reveal = _reveal(client, ctx, actor, item)
            assert reveal.status_code == 201, reveal.text
            exposure_id = reveal.json()["exposure"]["id"]
            saved = _post_decision(
                client,
                ctx,
                actor,
                item,
                output=target_output,
                feedback_decision={
                    "exposure_id": exposure_id,
                    "decision": "accepted" if target_output["label"] == "positive" else "rejected",
                },
            )
            assert saved.status_code == 201, saved.text
            decision_ids.append(saved.json()["id"])
        submitted = _submit_round(client, ctx, actor, decision_ids)
        assert submitted.status_code == 201, submitted.text
        annotator_submissions.append(submitted.json()["id"])

    # Unassigned manager cannot reveal feedback (409) in an assigned round.
    manager_reveal = _reveal(client, ctx, ctx.manager, ctx.items[0])
    assert manager_reveal.status_code == 409, manager_reveal.text

    # Unassigned manager posts adjudication directly without reveal or feedback_decision.
    # Choosing "negative" disagrees with model suggestion "positive" so EGL upsert exercises diff.
    adjudication = _post_decision(
        client,
        ctx,
        ctx.manager,
        ctx.items[0],
        output={"label": "negative"},
        decision_kind="adjudication",
        is_initial_checkpoint=False,
        feedback_decision=None,
    )
    assert adjudication.status_code == 201, adjudication.text
    adjudication_id = adjudication.json()["id"]
    assert adjudication.json()["decision_kind"] == "adjudication"
    assert db.query(ErrorPattern).filter_by(project_id=ctx.project.id).count() >= 1

    manager_submission = _submit_round(client, ctx, ctx.manager, [adjudication_id])
    assert manager_submission.status_code == 201, manager_submission.text

    published = client.post(
        f"/api/rounds/{ctx.annotation_round['id']}/label-sets",
        json={
            "project_id": ctx.project.id,
            "name": f"Adjudicated assisted snapshot ({policy})",
            "source_kind": "adjudicated",
            "submission_ids": [*annotator_submissions, manager_submission.json()["id"]],
            "publication_mode": "submitted_snapshot",
        },
        headers=_headers(ctx.manager),
    )
    assert published.status_code == 201, published.text
    assert published.json()["label_count"] == 2
    assert published.json()["labels"]["item-1"] == {"label": "negative"}
    assert published.json()["labels"]["item-2"] == {"label": "positive"}


@pytest.mark.parametrize("policy", ASSISTED_POLICIES)
def test_assigned_manager_adjudicates_before_and_after_reveal_in_open_assisted_round(
    client, db, workflow_scope, workflow_data, policy
):
    """Assigned manager can adjudicate both before reveal/checkpoint and after reveal."""
    ctx = _setup_open_assisted_round(
        client, db, workflow_scope, workflow_data, policy=policy, assign_manager=True
    )
    assert ctx.manager.id in ctx.annotation_round["annotator_user_ids"]

    # Before any reveal or initial checkpoint: adjudication succeeds without feedback_decision.
    before_reveal = _post_decision(
        client,
        ctx,
        ctx.manager,
        ctx.items[0],
        output={"label": "negative"},
        decision_kind="adjudication",
        is_initial_checkpoint=False,
        feedback_decision=None,
    )
    assert before_reveal.status_code == 201, before_reveal.text
    assert before_reveal.json()["decision_kind"] == "adjudication"

    # Now reveal feedback on the second item (recording an initial checkpoint first if required),
    # then adjudicate that item with feedback_decision=None.
    if policy == "reveal_after_first_pass":
        checkpoint = _post_decision(
            client,
            ctx,
            ctx.manager,
            ctx.items[1],
            output={"label": "positive"},
            decision_kind="annotation",
            is_initial_checkpoint=True,
        )
        assert checkpoint.status_code == 201, checkpoint.text
    reveal = _reveal(client, ctx, ctx.manager, ctx.items[1])
    assert reveal.status_code == 201, reveal.text

    after_reveal = _post_decision(
        client,
        ctx,
        ctx.manager,
        ctx.items[1],
        output={"label": "negative"},
        decision_kind="adjudication",
        is_initial_checkpoint=False,
        feedback_decision=None,
    )
    assert after_reveal.status_code == 201, after_reveal.text
    assert after_reveal.json()["decision_kind"] == "adjudication"
    assert db.query(models.FeedbackDecision).count() == 0


@pytest.mark.parametrize("policy", ASSISTED_POLICIES)
def test_adjudication_cannot_be_linked_to_feedback_decision(
    client, db, workflow_scope, workflow_data, policy
):
    """Linking FeedbackDecision to adjudication (inline or standalone) is refused with 422."""
    ctx = _setup_open_assisted_round(
        client, db, workflow_scope, workflow_data, policy=policy, assign_manager=True
    )
    if policy == "reveal_after_first_pass":
        checkpoint = _post_decision(
            client,
            ctx,
            ctx.manager,
            ctx.items[0],
            output={"label": "positive"},
            decision_kind="annotation",
            is_initial_checkpoint=True,
        )
        assert checkpoint.status_code == 201, checkpoint.text
    reveal = _reveal(client, ctx, ctx.manager, ctx.items[0])
    assert reveal.status_code == 201, reveal.text
    exposure_id = reveal.json()["exposure"]["id"]

    # 1. Inline feedback_decision attached to decision_kind="adjudication" -> 422
    inline_refused = _post_decision(
        client,
        ctx,
        ctx.manager,
        ctx.items[0],
        output={"label": "negative"},
        decision_kind="adjudication",
        feedback_decision={"exposure_id": exposure_id, "decision": "rejected"},
    )
    assert inline_refused.status_code == 422, inline_refused.text
    assert (
        "Adjudication decisions cannot be linked to model feedback decisions"
        in inline_refused.json()["detail"]
    )
    assert (
        db.query(models.RoundAnnotationDecision)
        .filter_by(decision_kind="adjudication")
        .count()
        == 0
    )

    # 2. Standalone POST /api/feedback-runs/decisions pointing at an adjudication -> 422
    adjudication = _post_decision(
        client,
        ctx,
        ctx.manager,
        ctx.items[0],
        output={"label": "negative"},
        decision_kind="adjudication",
    )
    assert adjudication.status_code == 201, adjudication.text

    standalone_refused = client.post(
        "/api/feedback-runs/decisions",
        json={
            "project_id": ctx.project.id,
            "feedback_exposure_id": exposure_id,
            "round_annotation_decision_id": adjudication.json()["id"],
            "decision": "rejected",
        },
        headers=_headers(ctx.manager),
    )
    assert standalone_refused.status_code == 422, standalone_refused.text
    assert (
        "Adjudication decisions cannot be linked to model feedback decisions"
        in standalone_refused.json()["detail"]
    )
    assert db.query(models.FeedbackDecision).count() == 0
