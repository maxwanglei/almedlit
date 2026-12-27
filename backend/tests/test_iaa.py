from types import SimpleNamespace

import pytest

from al_medlit.annotation.models import Annotation
from al_medlit.auth.models import User
from al_medlit.core.exceptions import ValidationError
from al_medlit.corpus.models import Document
from al_medlit.guideline.models import GuidelineVersion
from al_medlit.iaa import alignment, metrics, service
from al_medlit.project.models import Project, ProjectTask, TaskAssignment
from al_medlit.submission.models import AnnotationSubmission
from al_medlit.workspace import service as workspace_service


def test_percent_agreement_counts_matching_pairs():
    items = [
        {"a": "Drug", "b": "Drug"},
        {"a": "Drug", "b": "Gene"},
    ]
    assert metrics.percent_agreement(items, ["a", "b"]) == 0.5


def test_percent_agreement_three_raters_averages_over_all_pairs():
    items = [{"a": "X", "b": "X", "c": "Y"}]
    assert metrics.percent_agreement(items, ["a", "b", "c"]) == pytest.approx(1 / 3)


def test_cohens_kappa_perfect_agreement_is_one():
    items = [
        {"a": "X", "b": "X"},
        {"a": "Y", "b": "Y"},
    ]
    assert metrics.cohens_kappa(items, "a", "b") == pytest.approx(1.0)


def test_cohens_kappa_systematic_disagreement_is_minus_one():
    items = [
        {"a": "X", "b": "Y"},
        {"a": "Y", "b": "X"},
    ]
    assert metrics.cohens_kappa(items, "a", "b") == pytest.approx(-1.0)


def test_cohens_kappa_all_same_single_category_returns_one():
    items = [{"a": "X", "b": "X"}]
    assert metrics.cohens_kappa(items, "a", "b") == pytest.approx(1.0)


def test_fleiss_kappa_perfect_agreement_is_one():
    items = [
        {"a": "X", "b": "X", "c": "X"},
        {"a": "Y", "b": "Y", "c": "Y"},
    ]
    assert metrics.fleiss_kappa(items, ["a", "b", "c"]) == pytest.approx(1.0)


def test_fleiss_kappa_two_raters_full_disagreement_is_minus_one():
    items = [{"a": "X", "b": "Y"}]
    assert metrics.fleiss_kappa(items, ["a", "b"]) == pytest.approx(-1.0)


def test_fleiss_kappa_requires_two_raters():
    items = [{"a": "X"}]
    assert metrics.fleiss_kappa(items, ["a"]) is None


def test_pairwise_span_f1_partial_overlap():
    spans_by_annotator = {
        "a": {(1, 0, 5), (1, 6, 9)},
        "b": {(1, 0, 5)},
    }
    assert metrics.pairwise_span_f1(spans_by_annotator, ["a", "b"]) == pytest.approx(2 / 3)


def test_pairwise_span_f1_both_empty_is_one():
    spans_by_annotator = {"a": set(), "b": set()}
    assert metrics.pairwise_span_f1(spans_by_annotator, ["a", "b"]) == pytest.approx(1.0)


def _fake_annotation(annotator_id, document_id, start, end, label):
    return SimpleNamespace(
        annotator_id=annotator_id,
        document_id=document_id,
        start_offset=start,
        end_offset=end,
        label=label,
    )


def test_build_rating_matrix_fills_absent_annotators_with_sentinel():
    annotations = [
        _fake_annotation("alice", 1, 0, 5, "Drug"),
        _fake_annotation("bob", 1, 0, 5, "Drug"),
        _fake_annotation("alice", 1, 6, 9, "Gene"),
    ]
    annotators, items, spans_by_annotator = alignment.build_rating_matrix(annotations)

    assert annotators == ["alice", "bob"]
    assert len(items) == 2
    shared = next(row for row in items if row["alice"] == "Drug" and row["bob"] == "Drug")
    assert shared == {"alice": "Drug", "bob": "Drug"}
    gene_only = next(row for row in items if row["alice"] == "Gene")
    assert gene_only == {"alice": "Gene", "bob": alignment.NONE_LABEL}
    assert spans_by_annotator["alice"] == {(1, 0, 5), (1, 6, 9)}
    assert spans_by_annotator["bob"] == {(1, 0, 5)}


def test_build_rating_matrix_doc_label_uses_none_offsets_as_one_item():
    annotations = [
        _fake_annotation("alice", 7, None, None, "ClinicalTrial"),
        _fake_annotation("bob", 7, None, None, "CaseReport"),
    ]
    annotators, items, _spans = alignment.build_rating_matrix(annotations)
    assert annotators == ["alice", "bob"]
    assert items == [{"alice": "ClinicalTrial", "bob": "CaseReport"}]


def test_build_rating_matrix_duplicate_span_preserves_multi_label_conflict():
    annotations = [
        _fake_annotation("alice", 1, 0, 5, "Gene"),
        _fake_annotation("alice", 1, 0, 5, "Drug"),
        _fake_annotation("bob", 1, 0, 5, "Drug"),
    ]
    _annotators, items, _spans = alignment.build_rating_matrix(annotations)
    assert items == [{"alice": f"{alignment.MULTI_LABEL_PREFIX}Drug|Gene", "bob": "Drug"}]
    assert metrics.percent_agreement(items, ["alice", "bob"]) == 0.0


def test_build_rating_matrix_ignores_annotations_without_annotator():
    annotations = [
        _fake_annotation(None, 1, 0, 5, "Drug"),
        _fake_annotation("alice", 1, 0, 5, "Drug"),
    ]
    annotators, _items, _spans = alignment.build_rating_matrix(annotations)
    assert annotators == ["alice"]


def _make_project_and_document(db, name, workspace_id=None):
    if workspace_id is None:
        workspace_id = workspace_service.ensure_default_workspace(db).id
    project = Project(
        name=name,
        annotation_schema={"labels": {}},
        settings={},
        workspace_id=workspace_id,
    )
    db.add(project)
    db.commit()
    db.refresh(project)

    document = Document(project_id=project.id, text="Patients receiving aspirin improved.")
    db.add(document)
    db.commit()
    db.refresh(document)
    return project, document


def _add_entity_annotation(
    db,
    project_id,
    document_id,
    annotator_id,
    start,
    end,
    label,
    *,
    structure_version_id=None,
    guideline_version_id=None,
):
    annotation = Annotation(
        project_id=project_id,
        document_id=document_id,
        annotation_type="entity",
        label=label,
        start_offset=start,
        end_offset=end,
        annotator_id=annotator_id,
        structure_version_id=structure_version_id,
        guideline_version_id=guideline_version_id,
    )
    db.add(annotation)
    db.commit()


def _add_zero_span_submission(db, project_id, document_id, annotator_id, **version_pins):
    user = User(username=annotator_id, password_hash="test-only", display_name=annotator_id)
    task = db.query(ProjectTask).filter_by(
        project_id=project_id, annotation_type="entity"
    ).first()
    if task is None:
        task = ProjectTask(
            project_id=project_id, display_name="Entities", annotation_type="entity"
        )
        db.add(task)
    db.add(user)
    db.flush()
    assignment = TaskAssignment(
        project_id=project_id,
        task_id=task.id,
        document_id=document_id,
        assignee_user_id=user.id,
        annotator_id=annotator_id,
        status="submitted",
        **version_pins,
    )
    db.add(assignment)
    db.flush()
    db.add(AnnotationSubmission(
        project_id=project_id,
        document_id=document_id,
        assignment_id=assignment.id,
        annotator_id=annotator_id,
        kind="submission",
        storage_key=f"zero-spans-{annotator_id}",
        file_name="zero-spans.json",
        size_bytes=1,
        checksum_sha256="a" * 64,
        annotation_count=0,
    ))
    db.commit()


def _iaa_version_pins(db, project, document, version_kind):
    if version_kind == "structure":
        from al_medlit.corpus import service as corpus_service

        return {
            "structure_version_id": corpus_service.rebuild_document_structure(
                db, document.id
            ).id
        }
    guideline = GuidelineVersion(project_id=project.id, version_label="round")
    db.add(guideline)
    db.commit()
    return {"guideline_version_id": guideline.id}


@pytest.mark.parametrize("version_kind", ["guideline", "structure"])
@pytest.mark.parametrize("first_has_spans", [True, False])
def test_zero_span_submissions_require_pins_when_rounds_differ(
    db, version_kind, first_has_spans
):
    project, document = _make_project_and_document(db, "iaa-zero-span-rounds")
    current_pins = _iaa_version_pins(db, project, document, version_kind)
    historical_pins = _iaa_version_pins(db, project, document, version_kind)
    if first_has_spans:
        _add_entity_annotation(
            db, project.id, document.id, "alice", 0, 5, "Drug", **current_pins
        )
        _add_task_submission(
            db, project.id, document.id, "alice", annotation_count=1, **current_pins
        )
    else:
        _add_zero_span_submission(db, project.id, document.id, "alice", **current_pins)
    _add_zero_span_submission(db, project.id, document.id, "bob", **historical_pins)

    with pytest.raises(ValidationError, match=f"specify .*{version_kind}_version_id"):
        service.compute_iaa(db, project_id=project.id, annotation_type="entity")

    report = service.compute_iaa(
        db, project_id=project.id, annotation_type="entity", **current_pins
    )
    assert report.status == "insufficient_annotators"
    assert report.annotator_ids == ["alice"]
    assert report.item_count == 0
    assert report.percent_agreement is None


@pytest.mark.parametrize("version_kind", ["guideline", "structure"])
@pytest.mark.parametrize("explicit_filter", [True, False])
def test_zero_span_submission_in_same_round_counts_as_review(
    db, version_kind, explicit_filter
):
    project, document = _make_project_and_document(db, "iaa-zero-span-same-round")
    pins = _iaa_version_pins(db, project, document, version_kind)
    _add_entity_annotation(db, project.id, document.id, "alice", 0, 5, "Drug", **pins)
    _add_task_submission(db, project.id, document.id, "alice", annotation_count=1, **pins)
    _add_zero_span_submission(db, project.id, document.id, "bob", **pins)

    report = service.compute_iaa(
        db,
        project_id=project.id,
        annotation_type="entity",
        **(pins if explicit_filter else {}),
    )

    assert report.status == "ok"
    assert report.annotator_ids == ["alice", "bob"]
    assert report.item_count == 1
    assert report.percent_agreement == pytest.approx(0.0)
    assert report.span_detection_f1 == pytest.approx(0.0)


def test_compute_iaa_reports_insufficient_annotators(db):
    project, document = _make_project_and_document(db, "iaa-insufficient")
    _add_entity_annotation(db, project.id, document.id, "alice", 0, 5, "Drug")

    report = service.compute_iaa(db, project_id=project.id, annotation_type="entity")
    assert report.status == "insufficient_annotators"
    assert report.annotator_ids == ["alice"]
    assert report.cohens_kappa is None


def test_compute_iaa_reports_insufficient_when_no_annotations(db):
    project, _document = _make_project_and_document(db, "iaa-empty")

    report = service.compute_iaa(db, project_id=project.id, annotation_type="entity")
    assert report.status == "insufficient_annotators"
    assert report.annotator_ids == []
    assert report.item_count == 0


def test_compute_iaa_two_annotators_perfect_agreement(db):
    project, document = _make_project_and_document(db, "iaa-perfect")
    _add_entity_annotation(db, project.id, document.id, "alice", 0, 5, "Drug")
    _add_entity_annotation(db, project.id, document.id, "bob", 0, 5, "Drug")

    report = service.compute_iaa(db, project_id=project.id, annotation_type="entity")
    assert report.status == "ok"
    assert report.annotator_ids == ["alice", "bob"]
    assert report.item_count == 1
    assert report.cohens_kappa == pytest.approx(1.0)
    assert report.fleiss_kappa == pytest.approx(1.0)
    assert report.span_detection_f1 == pytest.approx(1.0)
    assert report.percent_agreement == pytest.approx(1.0)


def test_compute_iaa_filters_ordinary_annotations_to_one_version_round(db):
    from al_medlit.corpus import service as corpus_service
    from al_medlit.guideline import service as guideline_service
    from al_medlit.guideline.schemas import GuidelineVersionCreate

    project, document = _make_project_and_document(db, "iaa-version-round")
    structure = corpus_service.rebuild_document_structure(db, document.id)
    guideline = guideline_service.create_guideline_version(
        db,
        GuidelineVersionCreate(
            project_id=project.id,
            version_label="v2",
        ),
    )
    for annotator in ("alice", "bob"):
        _add_entity_annotation(
            db,
            project.id,
            document.id,
            annotator,
            0,
            5,
            "Drug",
            structure_version_id=structure.id,
            guideline_version_id=guideline.id,
        )
        _add_entity_annotation(
            db,
            project.id,
            document.id,
            annotator,
            0,
            5,
            "Legacy",
        )

    report = service.compute_iaa(
        db,
        project_id=project.id,
        annotation_type="entity",
        structure_version_id=structure.id,
        guideline_version_id=guideline.id,
    )
    assert report.status == "ok"
    assert report.item_count == 1
    assert report.percent_agreement == pytest.approx(1.0)


def test_compute_iaa_rejects_unscoped_multiple_ordinary_rounds(db):
    from al_medlit.corpus import service as corpus_service
    from al_medlit.guideline import service as guideline_service
    from al_medlit.guideline.schemas import GuidelineVersionCreate

    project, document = _make_project_and_document(db, "iaa-ambiguous-rounds")
    structure = corpus_service.rebuild_document_structure(db, document.id)
    guideline = guideline_service.create_guideline_version(
        db,
        GuidelineVersionCreate(project_id=project.id, version_label="v2"),
    )
    for annotator in ("alice", "bob"):
        _add_entity_annotation(
            db,
            project.id,
            document.id,
            annotator,
            0,
            5,
            "Drug",
            structure_version_id=structure.id,
            guideline_version_id=guideline.id,
        )
        _add_entity_annotation(
            db,
            project.id,
            document.id,
            annotator,
            0,
            5,
            "Legacy",
        )

    with pytest.raises(ValidationError, match="cannot combine annotation rounds"):
        service.compute_iaa(
            db,
            project_id=project.id,
            annotation_type="entity",
        )

    legacy_report = service.compute_iaa(
        db,
        project_id=project.id,
        annotation_type="entity",
        filter_structure_version=True,
        guideline_version_id=None,
        filter_guideline_version=True,
    )
    assert legacy_report.status == "ok"
    assert legacy_report.item_count == 1
    assert legacy_report.percent_agreement == pytest.approx(1.0)


def test_compute_iaa_multi_label_span_counts_as_disagreement(db):
    project, document = _make_project_and_document(db, "iaa-multi-label-conflict")
    _add_entity_annotation(db, project.id, document.id, "alice", 0, 5, "Gene")
    _add_entity_annotation(db, project.id, document.id, "alice", 0, 5, "Drug")
    _add_entity_annotation(db, project.id, document.id, "bob", 0, 5, "Drug")

    report = service.compute_iaa(db, project_id=project.id, annotation_type="entity")

    assert report.status == "ok"
    assert report.item_count == 1
    assert report.percent_agreement == pytest.approx(0.0)
    assert report.cohens_kappa == pytest.approx(0.0)
    assert report.fleiss_kappa == pytest.approx(-1.0)
    assert report.span_detection_f1 == pytest.approx(1.0)


def test_compute_iaa_span_f1_reflects_partial_overlap(db):
    project, document = _make_project_and_document(db, "iaa-partial")
    _add_entity_annotation(db, project.id, document.id, "alice", 0, 5, "Drug")
    _add_entity_annotation(db, project.id, document.id, "alice", 6, 9, "Gene")
    _add_entity_annotation(db, project.id, document.id, "bob", 0, 5, "Drug")

    report = service.compute_iaa(db, project_id=project.id, annotation_type="entity")
    assert report.status == "ok"
    assert report.item_count == 2
    assert report.span_detection_f1 == pytest.approx(2 / 3)


def test_compute_iaa_doc_label_has_no_span_f1(db):
    project, document = _make_project_and_document(db, "iaa-doc-label")
    for annotator, label in (("alice", "ClinicalTrial"), ("bob", "ClinicalTrial")):
        db.add(
            Annotation(
                project_id=project.id,
                document_id=document.id,
                annotation_type="doc_label",
                label=label,
                annotator_id=annotator,
            )
        )
    db.commit()

    report = service.compute_iaa(db, project_id=project.id, annotation_type="doc_label")
    assert report.status == "ok"
    assert report.span_detection_f1 is None
    assert report.cohens_kappa == pytest.approx(1.0)


def test_iaa_endpoint_requires_authentication(client):
    response = client.get(
        "/api/projects/1/iaa",
        params={"annotation_type": "entity"},
        headers={"Authorization": ""},
    )
    assert response.status_code == 401


def test_iaa_endpoint_returns_report(auth_client, auth_user, db):
    from al_medlit.auth.models import User
    from al_medlit.workspace import capability_service
    from al_medlit.workspace import service as workspace_service

    user = db.get(User, auth_user["id"])
    workspace = workspace_service.create_team_workspace(
        db,
        user,
        name="IAA endpoint team",
    )
    capability_service.set_capability(
        db,
        workspace.id,
        preset="full",
        actor_user_id=user.id,
    )
    project, document = _make_project_and_document(
        db,
        "iaa-endpoint",
        workspace_id=workspace.id,
    )
    _add_entity_annotation(db, project.id, document.id, "alice", 0, 5, "Drug")
    _add_entity_annotation(db, project.id, document.id, "bob", 0, 5, "Drug")

    response = auth_client.get(
        f"/api/projects/{project.id}/iaa",
        params={"annotation_type": "entity"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["annotator_ids"] == ["alice", "bob"]
    assert body["cohens_kappa"] == pytest.approx(1.0)
    assert body["span_detection_f1"] == pytest.approx(1.0)


def test_iaa_endpoint_requires_multi_annotator_capability(auth_client, auth_user, db):
    project, _document = _make_project_and_document(
        db,
        "iaa-capability-off",
        workspace_id=auth_user["workspace_id"],
    )
    response = auth_client.get(
        f"/api/projects/{project.id}/iaa",
        params={"annotation_type": "entity"},
    )
    assert response.status_code == 403


def test_iaa_endpoint_rejects_unknown_annotation_type(auth_client, auth_user, db):
    project, _document = _make_project_and_document(
        db,
        "iaa-bad-type",
        workspace_id=auth_user["workspace_id"],
    )
    response = auth_client.get(
        f"/api/projects/{project.id}/iaa",
        params={"annotation_type": "bogus"},
    )
    assert response.status_code == 422


def _add_relation_annotation(db, project_id, document_id, annotator_id, head, tail, **values):
    endpoints = []
    for start, end in (head, tail):
        endpoint = Annotation(
            project_id=project_id,
            document_id=document_id,
            annotation_type="entity",
            label="Entity",
            start_offset=start,
            end_offset=end,
            annotator_id=annotator_id,
        )
        db.add(endpoint)
        endpoints.append(endpoint)
    db.flush()
    relation = Annotation(
        project_id=project_id,
        document_id=document_id,
        annotation_type="relation",
        label="causes",
        annotator_id=annotator_id,
        head_annotation_id=endpoints[0].id,
        tail_annotation_id=endpoints[1].id,
        **values,
    )
    db.add(relation)
    db.commit()
    return relation


@pytest.mark.parametrize("label, expected_agreement", [("causes", 1.0), ("treats", 0.0)])
def test_compute_relation_iaa_aligns_endpoint_spans_across_annotation_ids(
    db, label, expected_agreement
):
    project, document = _make_project_and_document(db, "iaa-relation-equivalent-endpoints")
    alice = _add_relation_annotation(db, project.id, document.id, "alice", (0, 5), (6, 9))
    bob = _add_relation_annotation(db, project.id, document.id, "bob", (0, 5), (6, 9))
    bob.label = label
    bob.head.label = "Different endpoint label"
    db.commit()
    assert alice.head_annotation_id != bob.head_annotation_id
    assert alice.tail_annotation_id != bob.tail_annotation_id

    report = service.compute_iaa(db, project_id=project.id, annotation_type="relation")

    assert report.status == "ok"
    assert report.item_count == 1
    assert report.percent_agreement == pytest.approx(expected_agreement)
    assert report.span_detection_f1 is None


@pytest.mark.parametrize("head, tail", [((6, 9), (0, 5)), ((0, 5), (6, 10))])
def test_compute_relation_iaa_distinguishes_direction_and_endpoint_spans(db, head, tail):
    project, document = _make_project_and_document(db, "iaa-relation-disagreement")
    _add_relation_annotation(db, project.id, document.id, "alice", (0, 5), (6, 9))
    _add_relation_annotation(db, project.id, document.id, "bob", head, tail)

    report = service.compute_iaa(db, project_id=project.id, annotation_type="relation")

    assert report.status == "ok"
    assert report.item_count == 2
    assert report.percent_agreement == pytest.approx(0.0)


def test_compute_relation_iaa_keeps_multiple_relations_in_one_document(db):
    project, document = _make_project_and_document(db, "iaa-relation-multiple-items")
    for annotator in ("alice", "bob"):
        _add_relation_annotation(db, project.id, document.id, annotator, (0, 5), (6, 9))
    _add_relation_annotation(db, project.id, document.id, "alice", (0, 5), (10, 15))
    _add_relation_annotation(db, project.id, document.id, "bob", (10, 15), (0, 5))

    report = service.compute_iaa(db, project_id=project.id, annotation_type="relation")

    assert report.item_count == 3
    assert report.percent_agreement == pytest.approx(1 / 3)


def test_compute_relation_iaa_keeps_documents_separate(db):
    project, first = _make_project_and_document(db, "iaa-relation-document-identity")
    second = Document(project_id=project.id, external_id="second", text="Another document")
    db.add(second)
    db.commit()
    for document in (first, second):
        for annotator in ("alice", "bob"):
            _add_relation_annotation(db, project.id, document.id, annotator, (0, 5), (6, 9))

    report = service.compute_iaa(db, project_id=project.id, annotation_type="relation")

    assert report.item_count == 2
    assert report.percent_agreement == pytest.approx(1.0)


@pytest.mark.parametrize(
    "annotation_type", ["entity", "relation", "doc_label", "sentence_label", "passage_label"]
)
def test_compute_iaa_counts_only_human_draft_and_accepted_annotations(db, annotation_type):
    project, document = _make_project_and_document(db, "iaa-human-reviews-only")
    for annotator, status in (("alice", "draft"), ("bob", "accepted")):
        if annotation_type == "relation":
            _add_relation_annotation(
                db, project.id, document.id, annotator, (0, 5), (6, 9), status=status
            )
        else:
            db.add(
                Annotation(
                    project_id=project.id,
                    document_id=document.id,
                    annotation_type=annotation_type,
                    label="Drug",
                    start_offset=0 if annotation_type != "doc_label" else None,
                    end_offset=5 if annotation_type != "doc_label" else None,
                    annotator_id=annotator,
                    source="human",
                    status=status,
                )
            )
    for source in ("human", "model", "llm"):
        for status in ("draft", "accepted", "rejected", "gold"):
            if source == "human" and status in {"draft", "accepted"}:
                continue
            for annotator in ("alice", f"{source}-{status}"):
                if annotation_type == "relation":
                    relation = _add_relation_annotation(
                        db,
                        project.id,
                        document.id,
                        annotator,
                        (0, 5),
                        (6, 9),
                        source=source,
                        status=status,
                    )
                    relation.label = "Other"
                else:
                    db.add(
                        Annotation(
                            project_id=project.id,
                            document_id=document.id,
                            annotation_type=annotation_type,
                            label="Other",
                            start_offset=0 if annotation_type != "doc_label" else None,
                            end_offset=5 if annotation_type != "doc_label" else None,
                            annotator_id=annotator,
                            source=source,
                            status=status,
                        )
                    )
    db.commit()

    report = service.compute_iaa(db, project_id=project.id, annotation_type=annotation_type)

    assert report.status == "ok"
    assert report.annotator_ids == ["alice", "bob"]
    assert report.item_count == 1
    assert report.percent_agreement == pytest.approx(1.0)


@pytest.mark.parametrize(
    "source, status",
    [("human", "rejected"), ("human", "gold"), ("model", "draft"), ("llm", "accepted")],
)
@pytest.mark.parametrize("version_kind", ["guideline", "structure"])
def test_compute_iaa_excluded_rows_do_not_make_selected_round_ambiguous(
    db, source, status, version_kind
):
    from al_medlit.corpus import service as corpus_service
    from al_medlit.guideline import service as guideline_service
    from al_medlit.guideline.schemas import GuidelineVersionCreate

    project, document = _make_project_and_document(db, "iaa-excluded-rounds")
    version_values = {}
    if version_kind == "structure":
        version_values["structure_version_id"] = corpus_service.rebuild_document_structure(
            db, document.id
        ).id
    else:
        version_values["guideline_version_id"] = guideline_service.create_guideline_version(
            db, GuidelineVersionCreate(project_id=project.id, version_label="current")
        ).id
    for annotator in ("alice", "bob"):
        _add_entity_annotation(
            db, project.id, document.id, annotator, 0, 5, "Drug", **version_values
        )
    db.add(
        Annotation(
            project_id=project.id,
            document_id=document.id,
            annotation_type="entity",
            label="Legacy",
            start_offset=0,
            end_offset=5,
            annotator_id="other-round",
            source=source,
            status=status,
        )
    )
    db.commit()

    report = service.compute_iaa(db, project_id=project.id, annotation_type="entity")

    assert report.status == "ok"
    assert report.annotator_ids == ["alice", "bob"]
    assert report.item_count == 1
    assert report.percent_agreement == pytest.approx(1.0)


@pytest.mark.parametrize(
    "source, status",
    [("human", "rejected"), ("human", "gold"), ("model", "draft"), ("llm", "accepted")],
)
def test_compute_iaa_excluded_rows_cannot_supply_missing_second_annotator(db, source, status):
    project, document = _make_project_and_document(db, "iaa-excluded-annotator")
    _add_entity_annotation(db, project.id, document.id, "alice", 0, 5, "Drug")
    db.add(
        Annotation(
            project_id=project.id,
            document_id=document.id,
            annotation_type="entity",
            label="Drug",
            start_offset=0,
            end_offset=5,
            annotator_id="excluded",
            source=source,
            status=status,
        )
    )
    db.commit()

    report = service.compute_iaa(db, project_id=project.id, annotation_type="entity")

    assert report.status == "insufficient_annotators"
    assert report.annotator_ids == ["alice"]
    assert report.item_count == 0
    assert report.percent_agreement is None


@pytest.mark.parametrize(
    "malformation",
    ["missing", "incomplete", "reversed", "negative", "empty", "wrong_document"],
)
def test_compute_relation_iaa_rejects_uncomparable_endpoints(db, malformation):
    project, document = _make_project_and_document(db, "iaa-relation-invalid-endpoint")
    alice = _add_relation_annotation(db, project.id, document.id, "alice", (0, 5), (6, 9))
    _add_relation_annotation(db, project.id, document.id, "bob", (0, 5), (6, 9))
    if malformation == "missing":
        alice.head_annotation_id = None
    elif malformation == "incomplete":
        alice.head.start_offset = None
    elif malformation == "reversed":
        alice.head.start_offset = 6
    elif malformation == "negative":
        alice.head.start_offset = -1
    elif malformation == "empty":
        alice.head.end_offset = alice.head.start_offset
    else:
        other = Document(project_id=project.id, external_id="other", text="Another document")
        db.add(other)
        db.flush()
        alice.head.document_id = other.id
    db.commit()

    with pytest.raises(ValidationError, match="relation endpoint"):
        service.compute_iaa(db, project_id=project.id, annotation_type="relation")


def test_evidence_pair_metrics_are_symmetric_and_order_invariant():
    from al_medlit.iaa import evidence_metrics

    cases = [
        ([(0, 1)], [(1, 3)]),
        ([(2, 3), (0, 0)], [(0, 1), (2, 2)]),
        ([], [(0, 1)]),
        ([], []),
    ]
    for spans_a, spans_b in cases:
        forward = evidence_metrics.pair_metrics(
            spans_a, spans_b, reviewed_sentence_count=5
        )
        reverse = evidence_metrics.pair_metrics(
            list(reversed(spans_b)), list(reversed(spans_a)), reviewed_sentence_count=5
        )
        for key in (
            "reviewed_sentence_count",
            "sentence_precision",
            "sentence_recall",
            "sentence_f1",
            "exact_f1",
            "iou_f1",
            "coverage",
            "overreach",
            "mean_start_boundary_deviation",
            "mean_end_boundary_deviation",
            "document_presence_agreement",
        ):
            assert forward[key] == pytest.approx(reverse[key]) if isinstance(
                forward[key], float
            ) else forward[key] == reverse[key]
        assert forward["sentence_precision"] == pytest.approx(forward["sentence_recall"])

    # Asymmetric counts check exact symmetric formulas:
    # A={0,1} (2 sentences), B={1,2,3} (3 sentences) -> tp=1, union=4, sym_diff=3
    asym = evidence_metrics.pair_metrics([(0, 1)], [(1, 3)], reviewed_sentence_count=5)
    assert asym["sentence_precision"] == pytest.approx(0.5 * (1 / 3 + 1 / 2))
    assert asym["sentence_recall"] == pytest.approx(0.5 * (1 / 3 + 1 / 2))
    assert asym["overreach"] == pytest.approx(3 / 4)

    empty_vs_nonempty = evidence_metrics.pair_metrics(
        [], [(0, 1)], reviewed_sentence_count=5
    )
    assert empty_vs_nonempty["sentence_precision"] == pytest.approx(0.0)
    assert empty_vs_nonempty["sentence_recall"] == pytest.approx(0.0)
    assert empty_vs_nonempty["overreach"] == pytest.approx(1.0)


def test_compute_evidence_iaa_is_invariant_to_user_id_creation_order(db):
    from al_medlit.corpus import service as corpus_service
    from al_medlit.corpus.schemas import DocumentCreate
    from al_medlit.evidence.models import (
        EvidenceBlockAnnotation,
        EvidenceReviewCoverage,
        EvidenceTarget,
        EvidenceTargetVersion,
    )

    def run_for_order(first_username: str, second_username: str):
        first_user = User(
            username=f"{first_username}-{first_username}-order-{second_username}",
            password_hash="test",
            display_name=first_username,
        )
        second_user = User(
            username=f"{second_username}-{first_username}-order-{second_username}",
            password_hash="test",
            display_name=second_username,
        )
        db.add_all([first_user, second_user])
        db.flush()
        # Normalize usernames to alice/bob after controlling User.id order.
        alice = first_user if first_username == "alice" else second_user
        bob = second_user if first_username == "alice" else first_user
        ws = workspace_service.ensure_default_workspace(db)
        project = Project(
            name=f"iaa-order-{first_username}-{second_username}",
            annotation_schema={"labels": {}},
            settings={},
            workspace_id=ws.id,
        )
        db.add(project)
        db.flush()
        task = ProjectTask(
            project_id=project.id,
            annotation_type="evidence_block",
            display_name="Evidence",
        )
        db.add(task)
        db.flush()
        target = EvidenceTarget(
            project_id=project.id,
            task_id=task.id,
            key="benefit",
            name="Benefit",
            is_active=True,
        )
        db.add(target)
        db.flush()
        tv = EvidenceTargetVersion(target_id=target.id, version_number=1, text="T")
        db.add(tv)
        db.flush()
        target.active_version_id = tv.id
        guideline = GuidelineVersion(project_id=project.id, version_label="v1")
        db.add(guideline)
        db.flush()
        doc = corpus_service.create_document(
            db,
            DocumentCreate(
                project_id=project.id,
                text="One. Two. Three. Four.",
            ),
            commit=False,
        )
        db.flush()
        sentences = doc.active_structure_version.sentences
        for reviewer, start_idx, end_idx in ((alice, 0, 1), (bob, 1, 3)):
            db.add(
                TaskAssignment(
                    project_id=project.id,
                    task_id=task.id,
                    document_id=doc.id,
                    assignee_user_id=reviewer.id,
                    annotator_id=reviewer.username,
                    target_version_id=tv.id,
                    structure_version_id=doc.active_structure_version_id,
                    guideline_version_id=guideline.id,
                    assignment_scope_key=f"scope-{reviewer.id}",
                    status="submitted",
                )
            )
            db.add(
                EvidenceReviewCoverage(
                    project_id=project.id,
                    document_id=doc.id,
                    structure_version_id=doc.active_structure_version_id,
                    target_version_id=tv.id,
                    guideline_version_id=guideline.id,
                    reviewer_user_id=reviewer.id,
                    start_sentence_id=sentences[0].id,
                    end_sentence_id=sentences[3].id,
                    start_sentence_ordinal=0,
                    end_sentence_ordinal=3,
                )
            )
            ann = Annotation(
                project_id=project.id,
                document_id=doc.id,
                annotation_type="evidence_block",
                label="evidence_block",
                start_offset=sentences[start_idx].start_offset,
                end_offset=sentences[end_idx].end_offset,
                source="human",
                status="draft",
                annotator_user_id=reviewer.id,
                annotator_id=reviewer.username,
                guideline_version_id=guideline.id,
                structure_version_id=doc.active_structure_version_id,
            )
            ann.evidence_block = EvidenceBlockAnnotation(
                structure_version_id=doc.active_structure_version_id,
                target_version_id=tv.id,
                start_sentence_id=sentences[start_idx].id,
                end_sentence_id=sentences[end_idx].id,
                start_sentence_ordinal=start_idx,
                end_sentence_ordinal=end_idx,
                labels=[],
            )
            db.add(ann)
        # Ensure lexical sort matches alice < bob while DB IDs flip!
        alice.username = f"a-alice-{first_username}"
        bob.username = f"b-bob-{first_username}"
        db.commit()
        return service.compute_iaa(
            db,
            project_id=project.id,
            annotation_type="evidence_block",
            document_id=doc.id,
            target_version_id=tv.id,
        )

    report_ab = run_for_order("alice", "bob")
    # Rename usernames identically across both runs for comparison
    report_ba = run_for_order("bob", "alice")

    assert report_ab.annotator_ids[0].startswith("a-alice-")
    assert report_ba.annotator_ids[0].startswith("a-alice-")
    assert report_ab.evidence_metrics.pairs[0].left_annotator_id.startswith("a-alice-")
    assert report_ba.evidence_metrics.pairs[0].left_annotator_id.startswith("a-alice-")
    assert report_ab.evidence_metrics.pairs[0].left_block_count == (
        report_ba.evidence_metrics.pairs[0].left_block_count
    )
    assert report_ab.evidence_metrics.aggregate == report_ba.evidence_metrics.aggregate
    for field in (
        "sentence_precision",
        "sentence_recall",
        "sentence_f1",
        "exact_f1",
        "iou_f1",
        "coverage",
        "overreach",
        "mean_start_boundary_deviation",
        "mean_end_boundary_deviation",
    ):
        assert getattr(report_ab.evidence_metrics.pairs[0], field) == getattr(
            report_ba.evidence_metrics.pairs[0], field
        )


def test_compute_evidence_iaa_eager_loads_evidence_blocks_without_n_plus_one(db):
    from sqlalchemy import event

    from al_medlit.corpus import service as corpus_service
    from al_medlit.corpus.schemas import DocumentCreate
    from al_medlit.evidence.models import (
        EvidenceBlockAnnotation,
        EvidenceReviewCoverage,
        EvidenceTarget,
        EvidenceTargetVersion,
    )

    ws = workspace_service.ensure_default_workspace(db)
    project = Project(
        name="iaa-eager", annotation_schema={"labels": {}}, settings={}, workspace_id=ws.id
    )
    db.add(project)
    db.flush()
    task = ProjectTask(
        project_id=project.id, annotation_type="evidence_block", display_name="Evidence"
    )
    db.add(task)
    db.flush()
    target = EvidenceTarget(
        project_id=project.id, task_id=task.id, key="b", name="B", is_active=True
    )
    db.add(target)
    db.flush()
    tv = EvidenceTargetVersion(target_id=target.id, version_number=1, text="T")
    db.add(tv)
    db.flush()
    guideline = GuidelineVersion(project_id=project.id, version_label="v1")
    db.add(guideline)
    db.flush()

    doc = corpus_service.create_document(
        db,
        DocumentCreate(
            project_id=project.id,
            text=" ".join(f"Sentence {i}." for i in range(12)),
        ),
        commit=False,
    )
    db.flush()
    sentences = doc.active_structure_version.sentences
    users = [
        User(username=f"eager-iaa-{i}", password_hash="pw", display_name=f"u{i}")
        for i in range(3)
    ]
    db.add_all(users)
    db.flush()
    for user in users:
        db.add(
            TaskAssignment(
                project_id=project.id,
                task_id=task.id,
                document_id=doc.id,
                assignee_user_id=user.id,
                annotator_id=user.username,
                target_version_id=tv.id,
                structure_version_id=doc.active_structure_version_id,
                guideline_version_id=guideline.id,
                assignment_scope_key=f"s-{user.id}",
                status="submitted",
            )
        )
        db.add(
            EvidenceReviewCoverage(
                project_id=project.id,
                document_id=doc.id,
                structure_version_id=doc.active_structure_version_id,
                target_version_id=tv.id,
                guideline_version_id=guideline.id,
                reviewer_user_id=user.id,
                start_sentence_id=sentences[0].id,
                end_sentence_id=sentences[-1].id,
                start_sentence_ordinal=0,
                end_sentence_ordinal=len(sentences) - 1,
            )
        )
        for idx in range(0, 10, 2):
            ann = Annotation(
                project_id=project.id,
                document_id=doc.id,
                annotation_type="evidence_block",
                label="evidence_block",
                start_offset=sentences[idx].start_offset,
                end_offset=sentences[idx].end_offset,
                source="human",
                status="draft",
                annotator_user_id=user.id,
                annotator_id=user.username,
                guideline_version_id=guideline.id,
                structure_version_id=doc.active_structure_version_id,
            )
            ann.evidence_block = EvidenceBlockAnnotation(
                structure_version_id=doc.active_structure_version_id,
                target_version_id=tv.id,
                start_sentence_id=sentences[idx].id,
                end_sentence_id=sentences[idx].id,
                start_sentence_ordinal=idx,
                end_sentence_ordinal=idx,
                labels=[],
            )
            db.add(ann)
    db.commit()
    db.expire_all()

    statements: list[str] = []

    def observe(_conn, _cursor, statement, _params, _ctx, _many):
        statements.append(statement)

    event.listen(db.get_bind(), "before_cursor_execute", observe)
    try:
        report = service.compute_iaa(
            db,
            project_id=project.id,
            annotation_type="evidence_block",
            document_id=doc.id,
            target_version_id=tv.id,
        )
    finally:
        event.remove(db.get_bind(), "before_cursor_execute", observe)

    assert report.status == "ok"
    eb_queries = [s for s in statements if "FROM evidence_block_annotations" in s]
    assert eb_queries == [], f"Unexpected lazy loads on evidence_block_annotations: {eb_queries}"


def test_compute_table_cell_iaa_aligns_offsetless_cells_by_locator_without_collapsing(db):
    project, document = _make_project_and_document(db, "iaa-offsetless-table-cells")
    # Cell (1, 1): alice and bob agree ("Measurement")
    # Cell (1, 2): only alice marks ("Condition")
    # Cell (2, 1): alice marks "Measurement", bob marks "Footnote"
    cell_specs = [
        ("alice", "tbl_1", 1, 1, "Measurement"),
        ("bob", "tbl_1", 1, 1, "Measurement"),
        ("alice", "tbl_1", 1, 2, "Condition"),
        ("alice", "tbl_1", 2, 1, "Measurement"),
        ("bob", "tbl_1", 2, 1, "Footnote"),
    ]
    for annotator_id, table_id, row_idx, col_idx, label in cell_specs:
        db.add(
            Annotation(
                project_id=project.id,
                document_id=document.id,
                annotation_type="table_cell",
                label=label,
                start_offset=None,
                end_offset=None,
                annotator_id=annotator_id,
                source="human",
                status="draft",
                attributes={
                    "cell_locator": {
                        "table_id": table_id,
                        "row_index": row_idx,
                        "col_index": col_idx,
                    }
                },
            )
        )
    db.commit()

    report = service.compute_iaa(db, project_id=project.id, annotation_type="table_cell")

    assert report.status == "ok"
    assert report.annotator_ids == ["alice", "bob"]
    assert report.item_count == 3
    assert report.percent_agreement == pytest.approx(1 / 3)
    assert report.cohens_kappa is not None
    assert report.fleiss_kappa is not None


def test_compute_relation_iaa_supports_offsetless_table_cell_endpoints(db, client):
    from al_medlit.auth.security import create_access_token
    from al_medlit.workspace import capability_service

    owner = User(username="iaa-tbl-rel-mgr", password_hash="x", display_name="Mgr")
    db.add(owner)
    db.flush()
    ws = workspace_service.create_team_workspace(db, owner, "IAA Table Cell WS")
    capability_service.set_capability(db, ws.id, preset="full", actor_user_id=owner.id)
    project, document = _make_project_and_document(
        db, "iaa-relation-table-cells", workspace_id=ws.id
    )

    for annotator_id, header_rel_label in (("alice", "has_header"), ("bob", "has_unit")):
        entity = Annotation(
            project_id=project.id,
            document_id=document.id,
            annotation_type="entity",
            label="Drug",
            start_offset=19,
            end_offset=26,
            annotator_id=annotator_id,
            source="human",
            status="draft",
        )
        data_cell = Annotation(
            project_id=project.id,
            document_id=document.id,
            annotation_type="table_cell",
            label="Measurement",
            start_offset=None,
            end_offset=None,
            annotator_id=annotator_id,
            source="human",
            status="draft",
            attributes={
                "cell_locator": {"table_id": "tbl_1", "row_index": 1, "col_index": 1}
            },
        )
        header_cell = Annotation(
            project_id=project.id,
            document_id=document.id,
            annotation_type="table_cell",
            label="ColHeader",
            start_offset=None,
            end_offset=None,
            annotator_id=annotator_id,
            source="human",
            status="draft",
            attributes={
                "cell_locator": {"table_id": "tbl_1", "row_index": 0, "col_index": 1}
            },
        )
        db.add_all([entity, data_cell, header_cell])
        db.flush()

        db.add_all(
            [
                Annotation(
                    project_id=project.id,
                    document_id=document.id,
                    annotation_type="relation",
                    label="measured_in",
                    head_annotation_id=entity.id,
                    tail_annotation_id=data_cell.id,
                    annotator_id=annotator_id,
                    source="human",
                    status="draft",
                ),
                Annotation(
                    project_id=project.id,
                    document_id=document.id,
                    annotation_type="relation",
                    label=header_rel_label,
                    head_annotation_id=data_cell.id,
                    tail_annotation_id=header_cell.id,
                    annotator_id=annotator_id,
                    source="human",
                    status="draft",
                ),
            ]
        )
    db.commit()

    report = service.compute_iaa(db, project_id=project.id, annotation_type="relation")
    assert report.status == "ok"
    assert report.annotator_ids == ["alice", "bob"]
    assert report.item_count == 2
    assert report.percent_agreement == pytest.approx(0.5)

    headers = {"Authorization": f"Bearer {create_access_token(str(owner.id))}"}
    resp = client.get(
        f"/api/projects/{project.id}/iaa",
        params={"annotation_type": "relation"},
        headers=headers,
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["item_count"] == 2
    assert resp.json()["percent_agreement"] == pytest.approx(0.5)

    cell_resp = client.get(
        f"/api/projects/{project.id}/iaa",
        params={"annotation_type": "table_cell"},
        headers=headers,
    )
    assert cell_resp.status_code == 200, cell_resp.text
    assert cell_resp.json()["item_count"] == 2
    assert cell_resp.json()["percent_agreement"] == pytest.approx(1.0)


def _add_task_submission(
    db,
    project_id,
    document_id,
    annotator_id,
    *,
    annotation_type="entity",
    annotation_count=0,
    assignment_status="submitted",
    create_submission=True,
    **version_pins,
):
    user = db.query(User).filter_by(username=annotator_id).first()
    if user is None:
        user = User(
            username=annotator_id,
            password_hash="test-only",
            display_name=annotator_id,
        )
        db.add(user)
    task = (
        db.query(ProjectTask)
        .filter_by(project_id=project_id, annotation_type=annotation_type)
        .first()
    )
    if task is None:
        task = ProjectTask(
            project_id=project_id,
            display_name=annotation_type.title(),
            annotation_type=annotation_type,
        )
        db.add(task)
    db.flush()
    assignment = TaskAssignment(
        project_id=project_id,
        task_id=task.id,
        document_id=document_id,
        assignee_user_id=user.id,
        annotator_id=annotator_id,
        status=assignment_status,
        **version_pins,
    )
    db.add(assignment)
    db.flush()
    if create_submission:
        db.add(
            AnnotationSubmission(
                project_id=project_id,
                document_id=document_id,
                assignment_id=assignment.id,
                annotator_user_id=user.id,
                annotator_id=annotator_id,
                kind="submission",
                storage_key=f"sub-{project_id}-{document_id}-{annotator_id}-{assignment.id}",
                file_name=f"{annotator_id}-{document_id}.json",
                size_bytes=1,
                checksum_sha256="a" * 64,
                annotation_count=annotation_count,
            )
        )
    db.commit()
    return assignment


@pytest.mark.parametrize("with_submissions", [False, True])
def test_compute_iaa_disjoint_documents_returns_insufficient_annotators(
    db, with_submissions
):
    project, doc1 = _make_project_and_document(db, f"iaa-disjoint-{with_submissions}")
    doc2 = Document(
        project_id=project.id,
        external_id="doc-2",
        text="Patients receiving ibuprofen improved.",
    )
    db.add(doc2)
    db.commit()

    _add_entity_annotation(db, project.id, doc1.id, "alice", 0, 5, "Drug")
    _add_entity_annotation(db, project.id, doc2.id, "bob", 0, 5, "Drug")
    if with_submissions:
        _add_task_submission(db, project.id, doc1.id, "alice", annotation_count=1)
        _add_task_submission(db, project.id, doc2.id, "bob", annotation_count=1)

    report = service.compute_iaa(db, project_id=project.id, annotation_type="entity")

    assert report.status == "insufficient_annotators"
    assert report.item_count == 0
    assert report.percent_agreement is None
    assert report.cohens_kappa is None
    assert report.fleiss_kappa is None
    assert report.span_detection_f1 is None


@pytest.mark.parametrize("with_submissions", [False, True])
def test_compute_iaa_scores_only_shared_documents(db, with_submissions):
    project, shared_doc = _make_project_and_document(
        db, f"iaa-partial-overlap-{with_submissions}"
    )
    alice_doc = Document(
        project_id=project.id,
        external_id="alice-only",
        text="Patients receiving aspirin improved.",
    )
    bob_doc = Document(
        project_id=project.id,
        external_id="bob-only",
        text="Patients receiving aspirin improved.",
    )
    db.add_all([alice_doc, bob_doc])
    db.commit()

    for annotator in ("alice", "bob"):
        _add_entity_annotation(db, project.id, shared_doc.id, annotator, 0, 5, "Drug")
        _add_entity_annotation(db, project.id, shared_doc.id, annotator, 6, 9, "Dose")
    _add_entity_annotation(db, project.id, alice_doc.id, "alice", 0, 5, "Drug")
    _add_entity_annotation(db, project.id, bob_doc.id, "bob", 0, 5, "Drug")

    if with_submissions:
        _add_task_submission(db, project.id, shared_doc.id, "alice", annotation_count=2)
        _add_task_submission(db, project.id, alice_doc.id, "alice", annotation_count=1)
        _add_task_submission(db, project.id, shared_doc.id, "bob", annotation_count=2)
        _add_task_submission(db, project.id, bob_doc.id, "bob", annotation_count=1)

    project_report = service.compute_iaa(
        db, project_id=project.id, annotation_type="entity"
    )
    shared_doc_report = service.compute_iaa(
        db,
        project_id=project.id,
        annotation_type="entity",
        document_id=shared_doc.id,
    )

    assert project_report.status == "ok"
    assert project_report.annotator_ids == ["alice", "bob"]
    assert project_report.item_count == 2
    assert project_report.percent_agreement == pytest.approx(1.0)
    assert project_report.cohens_kappa == pytest.approx(1.0)
    assert project_report.fleiss_kappa == pytest.approx(1.0)
    assert project_report.span_detection_f1 == pytest.approx(1.0)
    assert project_report.item_count == shared_doc_report.item_count
    assert project_report.percent_agreement == pytest.approx(
        shared_doc_report.percent_agreement
    )
    assert project_report.cohens_kappa == pytest.approx(shared_doc_report.cohens_kappa)
    assert project_report.span_detection_f1 == pytest.approx(
        shared_doc_report.span_detection_f1
    )


def test_compute_iaa_excludes_draft_only_rater_when_others_submitted(db):
    project, document = _make_project_and_document(db, "iaa-exclude-draft-submitted")
    guideline_round1 = GuidelineVersion(project_id=project.id, version_label="r1")
    guideline_round2 = GuidelineVersion(project_id=project.id, version_label="r2")
    db.add_all([guideline_round1, guideline_round2])
    db.commit()

    for annotator in ("alice", "bob"):
        _add_entity_annotation(
            db,
            project.id,
            document.id,
            annotator,
            0,
            5,
            "Drug",
            guideline_version_id=guideline_round1.id,
        )
        _add_task_submission(
            db,
            project.id,
            document.id,
            annotator,
            annotation_count=1,
            guideline_version_id=guideline_round1.id,
        )

    # Carol has unsubmitted draft annotations (even in another round) and must be excluded.
    _add_entity_annotation(
        db,
        project.id,
        document.id,
        "carol",
        0,
        5,
        "Gene",
        guideline_version_id=guideline_round2.id,
    )
    _add_entity_annotation(
        db,
        project.id,
        document.id,
        "carol",
        6,
        9,
        "Dose",
        guideline_version_id=guideline_round2.id,
    )

    report = service.compute_iaa(db, project_id=project.id, annotation_type="entity")

    assert report.status == "ok"
    assert report.annotator_ids == ["alice", "bob"]
    assert report.item_count == 1
    assert report.percent_agreement == pytest.approx(1.0)
    assert report.cohens_kappa == pytest.approx(1.0)
    assert report.fleiss_kappa == pytest.approx(1.0)
    assert report.span_detection_f1 == pytest.approx(1.0)


@pytest.mark.parametrize("open_status", ["assigned", "in_progress", "blocked"])
def test_compute_iaa_excludes_rater_with_open_assignment_in_submissionless_mode(
    db, open_status
):
    project, document = _make_project_and_document(db, f"iaa-open-assign-{open_status}")
    for annotator in ("alice", "bob"):
        _add_entity_annotation(db, project.id, document.id, annotator, 0, 5, "Drug")

    _add_entity_annotation(db, project.id, document.id, "carol", 0, 5, "Gene")
    _add_task_submission(
        db,
        project.id,
        document.id,
        "carol",
        assignment_status=open_status,
        create_submission=False,
    )

    report = service.compute_iaa(db, project_id=project.id, annotation_type="entity")

    assert report.status == "ok"
    assert report.annotator_ids == ["alice", "bob"]
    assert report.item_count == 1
    assert report.percent_agreement == pytest.approx(1.0)
    assert report.cohens_kappa == pytest.approx(1.0)
    assert report.span_detection_f1 == pytest.approx(1.0)


def test_compute_iaa_one_submitted_and_one_draft_rater_is_insufficient(db):
    project, document = _make_project_and_document(db, "iaa-one-submitted-one-draft")
    _add_entity_annotation(db, project.id, document.id, "alice", 0, 5, "Drug")
    _add_task_submission(db, project.id, document.id, "alice", annotation_count=1)
    _add_entity_annotation(db, project.id, document.id, "bob", 0, 5, "Drug")

    report = service.compute_iaa(db, project_id=project.id, annotation_type="entity")

    assert report.status == "insufficient_annotators"
    assert report.annotator_ids == ["alice"]
    assert report.item_count == 0
    assert report.percent_agreement is None
    assert report.cohens_kappa is None
    assert report.fleiss_kappa is None
    assert report.span_detection_f1 is None


def test_fleiss_kappa_variable_raters_and_fixed_rater_equivalence():
    variable_items = [
        {"a": "X", "b": "X", "c": "Y"},  # n=3, P_1 = 1/3
        {"a": "X", "b": "X"},            # n=2, P_2 = 1.0
        {"b": "Y", "c": "Y"},            # n=2, P_3 = 1.0
        {"a": "X"},                      # n=1, ignored
    ]
    # P_bar = (1/3 + 1 + 1) / 3 = 7/9; totals X=4, Y=3, N=7 -> P_e = 25/49
    # kappa = (7/9 - 25/49) / (1 - 25/49) = 59/108
    assert metrics.fleiss_kappa(variable_items, ["a", "b", "c"]) == pytest.approx(
        59 / 108
    )

    fixed_items = [
        {"a": "X", "b": "X", "c": "X"},  # P_1 = 1.0
        {"a": "X", "b": "X", "c": "Y"},  # P_2 = 1/3
        {"a": "Y", "b": "Y", "c": "Y"},  # P_3 = 1.0
        {"a": "Y", "b": "X", "c": "Y"},  # P_4 = 1/3
    ]
    # Fixed-rater reference: P_bar = 2/3; totals X=6, Y=6, N=12 -> P_e = 0.5
    # kappa = (2/3 - 1/2) / (1 - 1/2) = 1/3
    assert metrics.fleiss_kappa(fixed_items, ["a", "b", "c"]) == pytest.approx(1 / 3)


def test_compute_iaa_three_raters_partial_document_overlap(db):
    project, d1 = _make_project_and_document(db, "iaa-three-raters-partial")
    d2 = Document(project_id=project.id, external_id="d2", text=d1.text)
    d3 = Document(project_id=project.id, external_id="d3", text=d1.text)
    d4 = Document(project_id=project.id, external_id="d4", text=d1.text)
    db.add_all([d2, d3, d4])
    db.commit()

    # d1: rated by alice, bob, carol (alice=Drug, bob=Drug, carol=Gene -> n=3, P_1=1/3)
    _add_entity_annotation(db, project.id, d1.id, "alice", 0, 5, "Drug")
    _add_entity_annotation(db, project.id, d1.id, "bob", 0, 5, "Drug")
    _add_entity_annotation(db, project.id, d1.id, "carol", 0, 5, "Gene")
    # d2: rated by alice, bob (both Drug -> n=2, P_2=1.0)
    _add_entity_annotation(db, project.id, d2.id, "alice", 0, 5, "Drug")
    _add_entity_annotation(db, project.id, d2.id, "bob", 0, 5, "Drug")
    # d3: rated by bob, carol (both Gene -> n=2, P_3=1.0)
    _add_entity_annotation(db, project.id, d3.id, "bob", 0, 5, "Gene")
    _add_entity_annotation(db, project.id, d3.id, "carol", 0, 5, "Gene")
    # d4: rated only by alice (excluded from items and span F1)
    _add_entity_annotation(db, project.id, d4.id, "alice", 0, 5, "Dose")

    for doc_id, annotators_on_doc in (
        (d1.id, ("alice", "bob", "carol")),
        (d2.id, ("alice", "bob")),
        (d3.id, ("bob", "carol")),
        (d4.id, ("alice",)),
    ):
        for annotator in annotators_on_doc:
            _add_task_submission(db, project.id, doc_id, annotator, annotation_count=1)

    report = service.compute_iaa(db, project_id=project.id, annotation_type="entity")

    assert report.status == "ok"
    assert report.annotator_ids == ["alice", "bob", "carol"]
    assert report.item_count == 3
    assert report.percent_agreement == pytest.approx(3 / 5)
    assert report.fleiss_kappa == pytest.approx(59 / 108)
    assert report.cohens_kappa is None
    assert report.span_detection_f1 == pytest.approx(1.0)


def test_alignment_item_document_id_and_pairwise_span_f1_shared_docs():
    assert alignment.item_document_id((7, 0, 5)) == 7
    assert alignment.item_document_id((8, "table_cell", "tbl_1", 0, 1)) == 8
    assert alignment.item_document_id(("relation", (9, 0, 5), (9, 6, 9))) == 9

    spans_by_annotator = {
        "alice": {(1, 0, 5), (2, 0, 5)},
        "bob": {(1, 0, 5), (3, 0, 5)},
        "carol": {(4, 0, 5)},
    }
    rated_documents = {"alice": {1, 2}, "bob": {1, 3}, "carol": {4}}
    assert metrics.pairwise_span_f1(
        spans_by_annotator,
        ["alice", "bob", "carol"],
        rated_documents=rated_documents,
    ) == pytest.approx(1.0)
    assert (
        metrics.pairwise_span_f1(
            spans_by_annotator,
            ["alice", "carol"],
            rated_documents=rated_documents,
        )
        is None
    )


def test_build_rating_matrix_with_rated_documents_drops_unrated_and_single_rater_items():
    annotations = [
        _fake_annotation("alice", 1, 0, 5, "Drug"),
        _fake_annotation("bob", 1, 0, 5, "Drug"),
        _fake_annotation("alice", 1, 6, 9, "Dose"),
        _fake_annotation("alice", 2, 0, 5, "Gene"),  # single-rater doc 2
        _fake_annotation("carol", 1, 0, 5, "Other"),  # not in rated_documents
    ]
    rated_documents = {"alice": {1, 2}, "bob": {1}, "carol": set()}

    annotators, items, spans_by_annotator = alignment.build_rating_matrix(
        annotations, rated_documents=rated_documents
    )

    assert annotators == ["alice", "bob"]
    assert len(items) == 2
    assert {"alice": "Drug", "bob": "Drug"} in items
    assert {"alice": "Dose", "bob": alignment.NONE_LABEL} in items
    assert spans_by_annotator == {
        "alice": {(1, 0, 5), (1, 6, 9), (2, 0, 5)},
        "bob": {(1, 0, 5)},
    }


def test_percent_agreement_and_cohens_kappa_compare_only_shared_rows():
    items = [
        {"a": "X", "b": "X"},
        {"a": "Y", "b": "Y"},
        {"a": "X", "c": "Y"},
        {"b": "Y", "c": "Y"},
    ]
    # Pairs present: (a,b) agrees 2/2, (a,c) agrees 0/1, (b,c) agrees 1/1 -> 3/4
    assert metrics.percent_agreement(items, ["a", "b", "c"]) == pytest.approx(3 / 4)
    assert metrics.cohens_kappa(items, "a", "b") == pytest.approx(1.0)
    assert metrics.cohens_kappa([{"a": "X"}, {"b": "X"}], "a", "b") is None
