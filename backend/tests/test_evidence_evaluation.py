import pytest
from pydantic import ValidationError

from al_medlit.training.evaluation import task_evaluators
from al_medlit.training.evaluation.evidence import (
    EvidenceBlockEvaluator,
    EvidenceEvaluationContext,
    EvidenceEvaluationExample,
    blocks_from_bio,
    blocks_from_scores,
    checkpoint_selection_key,
    comparison_tier,
    configuration_fingerprint,
    select_best_checkpoint,
)


def _context(**overrides):
    values = {
        "evaluation_dataset_hash": "test-dataset-sha256",
        "target_version_ids": ["benefit"],
        "training_dataset_hash": "train-sha256",
        "validation_dataset_hash": "validation-sha256",
        "preprocessing_version": "evidence-windows-v2",
        "decoder_config": {"threshold": 0.5},
    }
    values.update(overrides)
    return EvidenceEvaluationContext.model_validate(values)


def _example(
    *,
    reference,
    predicted,
    target="benefit",
    sentence_count=5,
    sentence_texts=None,
):
    texts = sentence_texts or [f"Sentence {index}" for index in range(sentence_count)]
    return {
        "document_id": "doc-1",
        "target_version_id": target,
        "sentence_count": sentence_count,
        "sentence_ordinals": list(range(sentence_count)),
        "sentence_texts": texts,
        "target_text": f"Target {target}",
        "reference_blocks": [
            {"start": start, "end": end} for start, end in reference
        ],
        "predicted_blocks": [
            {"start": start, "end": end} for start, end in predicted
        ],
    }


def test_evaluator_registry_exposes_versioned_evidence_contract():
    evaluator = task_evaluators.get("evidence_blocks")

    assert evaluator.descriptor.prediction_schema_version == "evidence-block-prediction-v1"
    assert evaluator.descriptor.contract_version == "1"
    assert evaluator.descriptor.selection_metric == "macro.block_iou_f1.0.50"


def test_perfect_evaluation_reports_supports_confusion_and_all_block_thresholds():
    report = EvidenceBlockEvaluator().evaluate(
        [_example(reference=[(1, 2)], predicted=[(1, 2)])],
        context=_context(),
        split="validation",
        bootstrap_samples=0,
    )

    assert report.overall.sentence.confusion_matrix.model_dump() == {
        "true_positive": 2,
        "false_positive": 0,
        "false_negative": 0,
        "true_negative": 3,
    }
    assert report.overall.sentence.f1.value == 1
    assert report.overall.document_count == 1
    assert report.overall.evaluation_unit_count == 1
    assert report.overall.sentence.f1.support == 2
    assert report.overall.blocks.exact.f1.value == 1
    assert {
        threshold: metric.f1.value
        for threshold, metric in report.overall.blocks.iou.items()
    } == {"0.25": 1, "0.50": 1, "0.75": 1}
    assert report.overall.document_presence.confusion_matrix.true_positive == 1
    assert report.overall.document_presence_accuracy.value == 1
    assert report.macro.block_iou_f1["0.50"].value == 1
    payload = report.to_record_payload()
    assert payload["metrics"]["macro_block_iou_f1_0_50"] == 1
    assert payload["supports"]["sentence_f1"] == 2
    assert payload["selection_metric_key"] == "macro_block_iou_f1_0_50"
    assert payload["task_contract_key"] == "evidence_blocks"


def test_partial_boundaries_report_iou_levels_and_boundary_deviation():
    report = EvidenceBlockEvaluator().evaluate(
        [_example(reference=[(1, 2)], predicted=[(1, 3)])],
        context=_context(),
        split="validation",
        bootstrap_samples=0,
    )

    assert report.overall.blocks.exact.f1.value == 0
    assert report.overall.blocks.iou["0.50"].f1.value == 1
    assert report.overall.blocks.iou["0.75"].f1.value == 0
    assert report.overall.blocks.boundary.mean_start_deviation.value == 0
    assert report.overall.blocks.boundary.mean_end_deviation.value == 1


def test_bio_and_sentence_score_predictions_share_canonical_block_evaluation():
    assert [(span.start, span.end) for span in blocks_from_bio(["I", "I", "O", "B"])] == [
        (0, 1),
        (3, 3),
    ]
    assert [
        (span.start, span.end)
        for span in blocks_from_scores([0.8, 0.7, 0.2, 0.9], threshold=0.5)
    ] == [(0, 1), (3, 3)]

    evaluator = EvidenceBlockEvaluator()
    shared = {
        "document_id": "doc-1",
        "target_version_id": "benefit",
        "sentence_count": 4,
        "reference_blocks": [{"start": 0, "end": 1}, {"start": 3, "end": 3}],
    }
    bio = evaluator.evaluate(
        [{**shared, "predicted_labels": ["I", "I", "O", "B"]}],
        context=_context(),
        split="validation",
        bootstrap_samples=0,
    )
    scores = evaluator.evaluate(
        [{**shared, "predicted_scores": [0.8, 0.7, 0.2, 0.9]}],
        context=_context(),
        split="validation",
        bootstrap_samples=0,
    )
    assert bio.overall == scores.overall


def test_empty_positive_target_is_na_not_zero_and_macro_skips_it():
    examples = [
        _example(reference=[(0, 0)], predicted=[(0, 0)], target="benefit"),
        {
            **_example(reference=[], predicted=[], target="harm"),
            "document_id": "doc-2",
        },
    ]
    report = EvidenceBlockEvaluator().evaluate(
        examples,
        context=_context(target_version_ids=["benefit", "harm"]),
        split="validation",
        bootstrap_samples=0,
    )

    empty = report.per_target["harm"]
    assert empty.sentence.f1.value is None
    assert empty.sentence.f1.reason == "No positive references or predictions"
    assert empty.document_presence_accuracy.value == 1
    assert report.macro.sentence_f1.value == 1
    assert report.macro.sentence_f1.support == 1


def test_example_contract_rejects_ambiguous_or_invalid_predictions():
    with pytest.raises(ValidationError, match="Exactly one"):
        EvidenceEvaluationExample.model_validate(
            {
                **_example(reference=[], predicted=[]),
                "predicted_labels": ["O"] * 5,
            }
        )
    with pytest.raises(ValidationError, match="outside the document"):
        EvidenceEvaluationExample.model_validate(
            _example(reference=[(0, 5)], predicted=[])
        )
    with pytest.raises(ValidationError, match="non-overlapping"):
        EvidenceEvaluationExample.model_validate(
            _example(reference=[(0, 2), (2, 3)], predicted=[])
        )


def test_fingerprints_define_evaluation_and_controlled_comparison_cohorts():
    first = _context(target_version_ids=[2, 1], decoder_config={"threshold": 0.4})
    reordered = _context(target_version_ids=["1", "2"], decoder_config={"threshold": 0.9})

    assert first.target_scope_hash == reordered.target_scope_hash
    assert first.evaluation_fingerprint == reordered.evaluation_fingerprint
    assert first.controlled_cohort_fingerprint != reordered.controlled_cohort_fingerprint
    assert configuration_fingerprint({"seed": 1, "model": {"width": 8}}) == (
        configuration_fingerprint({"seed": 999, "model": {"width": 8}})
    )
    assert configuration_fingerprint({"seed": 1, "model": {"width": 8}}) != (
        configuration_fingerprint({"seed": 1, "model": {"width": 16}})
    )


def test_comparison_tier_is_server_derived_from_evaluation_and_cohort_fingerprints():
    evaluator = EvidenceBlockEvaluator()
    example = [_example(reference=[(0, 0)], predicted=[(0, 0)])]
    controlled = evaluator.evaluate(
        example,
        context=_context(),
        split="validation",
        bootstrap_samples=0,
    )
    same_evaluation = evaluator.evaluate(
        example,
        context=_context(decoder_config={"threshold": 0.8}),
        split="validation",
        bootstrap_samples=0,
    )
    different_evaluation = evaluator.evaluate(
        example,
        context=_context(evaluation_dataset_hash="other-test-set"),
        split="validation",
        bootstrap_samples=0,
    )

    assert comparison_tier([controlled, controlled]) == "controlled_cohort"
    assert comparison_tier([controlled, same_evaluation]) == "evaluation_compatible"
    assert comparison_tier([controlled, different_evaluation]) == "non_compatible"
    assert comparison_tier(
        [controlled, controlled.model_copy(update={"split": "test"})]
    ) == "non_compatible"


def test_evaluation_fingerprint_binds_exact_held_out_sentence_content():
    evaluator = EvidenceBlockEvaluator()
    first = evaluator.evaluate(
        [_example(reference=[(0, 0)], predicted=[(0, 0)])],
        context=_context(),
        split="test",
        bootstrap_samples=0,
    )
    changed_text = evaluator.evaluate(
        [
            _example(
                reference=[(0, 0)],
                predicted=[(0, 0)],
                sentence_texts=["Changed source sentence", *[f"Sentence {i}" for i in range(1, 5)]],
            )
        ],
        context=_context(),
        split="test",
        bootstrap_samples=0,
    )

    assert first.evaluation_dataset_hash != changed_text.evaluation_dataset_hash
    assert first.evaluation_fingerprint != changed_text.evaluation_fingerprint
    assert comparison_tier([first, changed_text]) == "non_compatible"


def test_same_held_out_data_with_different_train_validation_is_not_controlled():
    evaluator = EvidenceBlockEvaluator()
    example = [_example(reference=[(0, 0)], predicted=[(0, 0)])]
    first = evaluator.evaluate(
        example,
        context=_context(
            training_dataset_hash="train-cohort-a",
            validation_dataset_hash="validation-cohort-a",
        ),
        split="test",
        bootstrap_samples=0,
    )
    second = evaluator.evaluate(
        example,
        context=_context(
            training_dataset_hash="train-cohort-b",
            validation_dataset_hash="validation-cohort-b",
        ),
        split="test",
        bootstrap_samples=0,
    )

    assert first.evaluation_fingerprint == second.evaluation_fingerprint
    assert first.controlled_cohort_fingerprint != second.controlled_cohort_fingerprint
    assert comparison_tier([first, second]) == "evaluation_compatible"


def test_bootstrap_is_document_deterministic_and_checkpoint_selection_never_uses_test():
    evaluator = EvidenceBlockEvaluator()
    examples = [
        _example(reference=[(0, 1)], predicted=[(0, 1)]),
        {
            **_example(reference=[(2, 2)], predicted=[]),
            "document_id": "doc-2",
        },
    ]
    first = evaluator.evaluate(
        examples,
        context=_context(),
        split="validation",
        bootstrap_samples=50,
        bootstrap_seed=7,
    )
    second = evaluator.evaluate(
        examples,
        context=_context(),
        split="validation",
        bootstrap_samples=50,
        bootstrap_seed=7,
    )
    assert first.bootstrap == second.bootstrap
    interval = first.bootstrap["blocks.iou.0.50.f1"]
    assert interval.lower is not None
    assert interval.upper is not None
    assert interval.lower <= interval.upper
    assert "macro_block_iou_f1_0_50" in first.to_record_payload()[
        "confidence_intervals"
    ]

    exact = evaluator.evaluate(
        [_example(reference=[(1, 2)], predicted=[(1, 2)])],
        context=_context(),
        split="validation",
        bootstrap_samples=0,
    )
    partial = evaluator.evaluate(
        [_example(reference=[(1, 2)], predicted=[(1, 3)])],
        context=_context(),
        split="validation",
        bootstrap_samples=0,
    )
    ordinal, selected = select_best_checkpoint([(2, partial), (3, exact)])
    assert (ordinal, selected) == (3, exact)
    assert checkpoint_selection_key(exact, checkpoint_ordinal=3) > (
        checkpoint_selection_key(partial, checkpoint_ordinal=2)
    )

    test_report = exact.model_copy(update={"split": "test"})
    with pytest.raises(ValueError, match="validation results only"):
        checkpoint_selection_key(test_report, checkpoint_ordinal=1)


def test_union_adjudication_rejects_unreviewed_gap_sentences(client, db):
    from test_evidence_blocks import _block_payload, _setup_evidence_project

    from al_medlit.project.models import TaskAssignment

    ctx = _setup_evidence_project(client, "union-adjudication-gap")
    project_id = ctx["project"]["id"]
    document_id = ctx["document"]["id"]
    structure_id = ctx["structure"]["structure_version"]["id"]
    target_id = ctx["version"]["id"]
    guideline_id = ctx["guideline"]["id"]
    sentences = ctx["structure"]["sentences"]
    assert len(sentences) == 3

    for username in ("alice-union", "bob-union"):
        resp = client.post(
            f"/api/projects/{project_id}/assignments",
            json={
                "task_id": ctx["task"]["id"],
                "document_id": document_id,
                "annotator_id": username,
                "target_version_id": target_id,
                "guideline_version_id": guideline_id,
            },
        )
        assert resp.status_code == 200, resp.text

    alice_block = client.post(
        "/api/annotations",
        json=_block_payload(ctx, 0, 0, annotator_id="alice-union"),
    ).json()
    bob_block = client.post(
        "/api/annotations",
        json=_block_payload(ctx, 2, 2, annotator_id="bob-union"),
    ).json()

    coverage_url = (
        f"/api/projects/{project_id}/documents/{document_id}"
        "/evidence-review-coverage/mark-reviewed"
    )
    for username, idx in (("alice-union", 0), ("bob-union", 2)):
        token = client._token_for(username)
        assert (
            client.post(
                coverage_url,
                json={
                    "target_version_id": target_id,
                    "structure_version_id": structure_id,
                    "guideline_version_id": guideline_id,
                    "start_sentence_id": sentences[idx]["id"],
                    "end_sentence_id": sentences[idx]["id"],
                },
                headers={"Authorization": f"Bearer {token}"},
            ).status_code
            == 200
        )

    for assignment in db.query(TaskAssignment).filter_by(
        project_id=project_id, target_version_id=target_id
    ):
        assignment.status = "submitted"
    db.commit()

    adjudication_url = (
        f"/api/projects/{project_id}/documents/{document_id}/evidence-adjudication"
    )
    # Sentence 1 was NOT reviewed by either annotator -> union [0, 2] must be rejected.
    rejected_union = client.post(
        adjudication_url,
        json={
            "target_version_id": target_id,
            "structure_version_id": structure_id,
            "guideline_version_id": guideline_id,
            "strategy": "union",
            "source_annotation_ids": [alice_block["id"], bob_block["id"]],
        },
    )
    assert rejected_union.status_code == 422
    assert "reviewed coverage" in rejected_union.json()["detail"].lower()

    # Once Bob also marks sentence 1 reviewed, union of coverages covers [0, 2].
    bob_token = client._token_for("bob-union")
    bob_assign = (
        db.query(TaskAssignment)
        .filter_by(project_id=project_id, annotator_id="bob-union")
        .one()
    )
    bob_assign.status = "in_progress"
    db.commit()
    assert (
        client.post(
            coverage_url,
            json={
                "target_version_id": target_id,
                "structure_version_id": structure_id,
                "guideline_version_id": guideline_id,
                "start_sentence_id": sentences[1]["id"],
                "end_sentence_id": sentences[1]["id"],
            },
            headers={"Authorization": f"Bearer {bob_token}"},
        ).status_code
        == 200
    )
    bob_assign.status = "submitted"
    db.commit()

    accepted_union = client.post(
        adjudication_url,
        json={
            "target_version_id": target_id,
            "structure_version_id": structure_id,
            "guideline_version_id": guideline_id,
            "strategy": "union",
            "source_annotation_ids": [alice_block["id"], bob_block["id"]],
        },
    )
    assert accepted_union.status_code == 201, accepted_union.text


def test_zero_sentence_or_unpinned_evidence_does_not_vacuously_complete_review(
    client, db
):
    from test_evidence_blocks import _setup_evidence_project

    from al_medlit.evidence import service as evidence_service
    from al_medlit.project.models import TaskAssignment

    ctx = _setup_evidence_project(client, "zero-sentence-vacuous-review")
    project_id = ctx["project"]["id"]

    empty_doc = client.post(
        "/api/documents",
        json={
            "project_id": project_id,
            "title": "Empty",
            "text": "   ",
        },
    ).json()
    empty_struct = client.get(f"/api/documents/{empty_doc['id']}/structure").json()
    assert empty_struct["sentences"] == []

    assign_resp = client.post(
        f"/api/projects/{project_id}/assignments",
        json={
            "task_id": ctx["task"]["id"],
            "document_id": empty_doc["id"],
            "annotator_id": "alice-zero",
            "target_version_id": ctx["version"]["id"],
        },
    )
    assert assign_resp.status_code == 200, assign_resp.text
    assign = db.get(TaskAssignment, assign_resp.json()["id"])

    coverage = client.get(
        f"/api/projects/{project_id}/documents/{empty_doc['id']}/evidence-review-coverage",
        params={
            "target_version_id": ctx["version"]["id"],
            "structure_version_id": empty_struct["structure_version"]["id"],
        },
        headers={"Authorization": f"Bearer {client._token_for('alice-zero')}"},
    )
    assert coverage.status_code == 200, coverage.text
    assert coverage.json()["fully_reviewed"] is False

    mark_empty = client.post(
        f"/api/projects/{project_id}/documents/{empty_doc['id']}/evidence-review-coverage/mark-reviewed",
        json={
            "target_version_id": ctx["version"]["id"],
            "structure_version_id": empty_struct["structure_version"]["id"],
        },
        headers={"Authorization": f"Bearer {client._token_for('alice-zero')}"},
    )
    assert mark_empty.status_code == 422
    reopen_empty = client.post(
        f"/api/projects/{project_id}/documents/{empty_doc['id']}/evidence-review-coverage/reopen",
        json={
            "target_version_id": ctx["version"]["id"],
            "structure_version_id": empty_struct["structure_version"]["id"],
        },
        headers={"Authorization": f"Bearer {client._token_for('alice-zero')}"},
    )
    assert reopen_empty.status_code == 422

    submit_empty = client.post(
        f"/api/projects/{project_id}/documents/{empty_doc['id']}/submissions",
        json={"assignment_id": assign.id, "annotator_id": "alice-zero"},
    )
    assert submit_empty.status_code == 422
    assert "full reviewed coverage" in submit_empty.json()["detail"]

    # Missing target_version_id or structure_version_id must NOT vacuously pass.
    unpinned_struct = TaskAssignment(
        project_id=project_id,
        task_id=ctx["task"]["id"],
        document_id=empty_doc["id"],
        assignee_user_id=assign.assignee_user_id,
        annotator_id=assign.annotator_id,
        target_version_id=ctx["version"]["id"],
        structure_version_id=None,
        guideline_version_id=ctx["guideline"]["id"],
        assignment_scope_key="unpinned-struct",
    )
    unpinned_target = TaskAssignment(
        project_id=project_id,
        task_id=ctx["task"]["id"],
        document_id=empty_doc["id"],
        assignee_user_id=assign.assignee_user_id,
        annotator_id=assign.annotator_id,
        target_version_id=None,
        structure_version_id=empty_struct["structure_version"]["id"],
        guideline_version_id=ctx["guideline"]["id"],
        assignment_scope_key="unpinned-target",
    )
    assert evidence_service.assignment_has_full_review_coverage(db, unpinned_struct) is False
    assert evidence_service.assignment_has_full_review_coverage(db, unpinned_target) is False


def test_list_evidence_commands_enforces_document_and_assignment_scope(client, db):
    from test_evidence_blocks import _block_payload, _setup_evidence_project

    from al_medlit.auth.models import User
    from al_medlit.project.models import TaskAssignment
    from al_medlit.workspace.models import WorkspaceMember

    ctx = _setup_evidence_project(client, "evidence-commands-scoping")
    project_id = ctx["project"]["id"]
    doc1_id = ctx["document"]["id"]
    doc2 = client.post(
        "/api/documents",
        json={
            "project_id": project_id,
            "title": "Second doc",
            "text": "Delta. Epsilon.",
        },
    ).json()
    second_target = client.post(
        f"/api/projects/{project_id}/evidence-targets",
        json={
            "task_id": ctx["task"]["id"],
            "key": "harm",
            "name": "Harm",
            "initial_version": {"text": "Does treatment harm?"},
        },
    ).json()
    tv2 = second_target["versions"][0]["id"]
    client.post(
        f"/api/projects/{project_id}/evidence-targets/{second_target['id']}/activate",
        json={"version_id": tv2},
    )

    alice_token = client._token_for("alice-cmd")
    alice = db.query(User).filter_by(username="alice-cmd").one()
    db.query(WorkspaceMember).filter_by(
        workspace_id=ctx["project"]["workspace_id"], user_id=alice.id
    ).update({"role": "annotator"})
    db.commit()
    alice_headers = {"Authorization": f"Bearer {alice_token}"}

    a1 = client.post(
        f"/api/projects/{project_id}/assignments",
        json={
            "task_id": ctx["task"]["id"],
            "document_id": doc1_id,
            "assignee_user_id": alice.id,
            "target_version_id": ctx["version"]["id"],
        },
    ).json()
    a2 = client.post(
        f"/api/projects/{project_id}/assignments",
        json={
            "task_id": ctx["task"]["id"],
            "document_id": doc1_id,
            "assignee_user_id": alice.id,
            "target_version_id": tv2,
        },
    ).json()

    # Create one block on target1 and one on target2 (both on doc1).
    b1 = client.post(
        "/api/annotations", json=_block_payload(ctx, 0, 0), headers=alice_headers
    )
    assert b1.status_code == 200, b1.text
    p2 = _block_payload(ctx, 1, 1)
    p2["evidence_block"]["target_version_id"] = tv2
    b2 = client.post("/api/annotations", json=p2, headers=alice_headers)
    assert b2.status_code == 200, b2.text
    cmd1 = b1.json()["evidence_block"]["last_command_group_key"]
    cmd2 = b2.json()["evidence_block"]["last_command_group_key"]

    # Withdraw target2 assignment; target1 remains active.
    db.get(TaskAssignment, a2["id"]).status = "withdrawn"
    db.commit()

    # Unassigned document_id must be rejected with 403.
    unassigned = client.get(
        "/api/annotations/evidence-blocks/commands",
        params={"project_id": project_id, "document_id": doc2["id"]},
        headers=alice_headers,
    )
    assert unassigned.status_code == 403

    # Listing commands for project or doc1 must exclude withdrawn target2 commands.
    for extra in ({}, {"document_id": doc1_id}):
        listed = client.get(
            "/api/annotations/evidence-blocks/commands",
            params={"project_id": project_id, **extra},
            headers=alice_headers,
        )
        assert listed.status_code == 200, listed.text
        assert [row["command_group_key"] for row in listed.json()] == [cmd1]
        assert cmd2 not in [row["command_group_key"] for row in listed.json()]

    # Withdraw target1 assignment too -> doc1 now returns 403 and project returns [].
    db.get(TaskAssignment, a1["id"]).status = "withdrawn"
    db.commit()
    assert (
        client.get(
            "/api/annotations/evidence-blocks/commands",
            params={"project_id": project_id, "document_id": doc1_id},
            headers=alice_headers,
        ).status_code
        == 403
    )
    project_wide = client.get(
        "/api/annotations/evidence-blocks/commands",
        params={"project_id": project_id},
        headers=alice_headers,
    )
    assert project_wide.status_code == 200
    assert project_wide.json() == []


def test_evidence_list_targets_and_comparison_avoid_n_plus_one_queries(client, db):
    from sqlalchemy import event
    from test_evidence_blocks import _block_payload, _setup_evidence_project

    from al_medlit.evidence import service as evidence_service
    from al_medlit.project.models import TaskAssignment

    ctx = _setup_evidence_project(client, "evidence-eager-load")
    project_id = ctx["project"]["id"]
    doc_id = ctx["document"]["id"]
    structure_id = ctx["structure"]["structure_version"]["id"]
    target_id = ctx["version"]["id"]
    guideline_id = ctx["guideline"]["id"]
    sentences = ctx["structure"]["sentences"]

    for idx in range(4):
        client.post(
            f"/api/projects/{project_id}/evidence-targets",
            json={
                "task_id": ctx["task"]["id"],
                "key": f"extra-{idx}",
                "name": f"Extra {idx}",
                "initial_version": {"text": f"Question {idx}?"},
            },
        )

    for username in ("alice-eager", "bob-eager"):
        client.post(
            f"/api/projects/{project_id}/assignments",
            json={
                "task_id": ctx["task"]["id"],
                "document_id": doc_id,
                "annotator_id": username,
                "target_version_id": target_id,
                "guideline_version_id": guideline_id,
            },
        )
    for idx, username in ((0, "alice-eager"), (1, "bob-eager"), (2, "alice-eager")):
        client.post(
            "/api/annotations",
            json=_block_payload(ctx, idx, idx, annotator_id=username),
        )
    for username in ("alice-eager", "bob-eager"):
        token = client._token_for(username)
        client.post(
            f"/api/projects/{project_id}/documents/{doc_id}/evidence-review-coverage/mark-reviewed",
            json={
                "target_version_id": target_id,
                "structure_version_id": structure_id,
                "guideline_version_id": guideline_id,
                "start_sentence_id": sentences[0]["id"],
                "end_sentence_id": sentences[-1]["id"],
            },
            headers={"Authorization": f"Bearer {token}"},
        )
    db.query(TaskAssignment).filter_by(project_id=project_id).update({"status": "submitted"})
    db.commit()
    db.expire_all()

    statements: list[str] = []

    def observe(_conn, _cursor, statement, _params, _ctx, _many):
        statements.append(statement)

    event.listen(db.get_bind(), "before_cursor_execute", observe)
    try:
        targets = evidence_service.list_targets(db, project_id)
        for target in targets:
            _ = list(target.versions)
        target_stmts = list(statements)
        statements.clear()
        result = evidence_service.comparison(
            db,
            project_id=project_id,
            document_id=doc_id,
            target_version_id=target_id,
            structure_version_id=structure_id,
            guideline_version_id=guideline_id,
        )
    finally:
        event.remove(db.get_bind(), "before_cursor_execute", observe)

    assert len(targets) == 5
    version_queries = [s for s in target_stmts if "FROM evidence_target_versions" in s]
    assert len(version_queries) == 1
    assert len(result["blocks"]) == 3
    lazy_eb_queries = [s for s in statements if "FROM evidence_block_annotations" in s]
    assert lazy_eb_queries == [], f"Unexpected lazy loads: {lazy_eb_queries}"


def test_list_evidence_commands_supports_bounded_pagination(client):
    from test_evidence_blocks import _block_payload, _setup_evidence_project

    ctx = _setup_evidence_project(client, "evidence-commands-pagination")
    project_id = ctx["project"]["id"]
    for idx in range(3):
        resp = client.post(
            "/api/annotations",
            json=_block_payload(ctx, idx, idx, annotator_id="tester"),
        )
        assert resp.status_code == 200, resp.text

    page1 = client.get(
        "/api/annotations/evidence-blocks/commands",
        params={"project_id": project_id, "limit": 2, "offset": 0},
    )
    page2 = client.get(
        "/api/annotations/evidence-blocks/commands",
        params={"project_id": project_id, "limit": 2, "offset": 2},
    )
    assert page1.status_code == 200
    assert page2.status_code == 200
    assert len(page1.json()) == 2
    assert len(page2.json()) == 1
    assert {r["command_group_key"] for r in page1.json()}.isdisjoint(
        {r["command_group_key"] for r in page2.json()}
    )
    assert (
        client.get(
            "/api/annotations/evidence-blocks/commands",
            params={"project_id": project_id, "limit": 501},
        ).status_code
        == 422
    )
    assert (
        client.get(
            "/api/annotations/evidence-blocks/commands",
            params={"project_id": project_id, "limit": 0},
        ).status_code
        == 422
    )
