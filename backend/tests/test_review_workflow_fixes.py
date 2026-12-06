import pytest
from test_workflow import workflow_scope as workflow_scope

from al_medlit.annotation.models import Annotation, AnnotationCorrection
from al_medlit.co_learning.error_guideline_learning import service as error_service
from al_medlit.co_learning.error_guideline_learning.models import ErrorPattern
from al_medlit.core.exceptions import ValidationError
from al_medlit.corpus import service as corpus_service
from al_medlit.corpus.schemas import DocumentCreate
from al_medlit.iaa import service as iaa_service
from al_medlit.submission import service as submission_service
from al_medlit.submission.schemas import SubmissionCreate
from al_medlit.workflow import schemas, service


@pytest.mark.parametrize(
    ("metadata", "expected_status"),
    [
        ({}, "ok"),
        ({"annotation_types": ["entity"]}, "ok"),
        ({"annotation_types": ["doc_label"]}, "insufficient_annotators"),
        ({"annotation_types": []}, "insufficient_annotators"),
    ],
)
def test_empty_assignmentless_review_preserves_unknown_and_explicit_type_scope(
    db, object_storage, workflow_scope, metadata, expected_status
):
    scope = workflow_scope
    document = corpus_service.create_document(
        db,
        DocumentCreate(project_id=scope.project.id, text="Aspirin helps."),
    )
    db.add(
        Annotation(
            project_id=scope.project.id,
            document_id=document.id,
            annotation_type="entity",
            label="Drug",
            source="human",
            status="draft",
            start_offset=0,
            end_offset=7,
            text_span="Aspirin",
            annotator_user_id=scope.manager.id,
            annotator_id=scope.manager.username,
            structure_version_id=document.active_structure_version_id,
        )
    )
    db.commit()
    submission_service.create_submission(
        db,
        object_storage,
        project_id=scope.project.id,
        document_id=document.id,
        data=SubmissionCreate(annotator_user_id=scope.manager.id),
        actor=scope.manager,
    )
    submission_service.create_submission(
        db,
        object_storage,
        project_id=scope.project.id,
        document_id=document.id,
        data=SubmissionCreate(annotator_user_id=scope.annotator.id, metadata_=metadata),
        actor=scope.annotator,
    )

    report = iaa_service.compute_iaa(
        db,
        project_id=scope.project.id,
        annotation_type="entity",
        document_id=document.id,
    )

    assert report.status == expected_status
    if expected_status == "ok":
        assert set(report.annotator_ids) == {scope.manager.username, scope.annotator.username}
        assert report.percent_agreement == 0.0
        assert report.span_detection_f1 == 0.0
    else:
        assert report.annotator_ids == [scope.manager.username]


@pytest.mark.parametrize(
    ("document_identity", "item_identity"),
    [
        ({"metadata_": {"doi": "https://doi.org/10.1000/ABC"}}, {"doi": "10.1000/abc"}),
        (
            {"metadata_": {"doi": " DOI:10.1000/ABC "}},
            {"metadata": {"doi": "https://dx.doi.org/10.1000/abc"}},
        ),
        ({"source": "doi", "external_id": "10.1000/ABC"}, {"doi": "10.1000/abc"}),
    ],
)
def test_doi_holdout_cannot_update_co_learning_patterns(
    db, workflow_scope, document_identity, item_identity
):
    scope = workflow_scope
    document = corpus_service.create_document(
        db,
        DocumentCreate(
            project_id=scope.project.id,
            text="A protected DOI article.",
            **document_identity,
        ),
    )
    dataset = service.create_dataset(
        db,
        schemas.DatasetCreate(project_id=scope.project.id, name="DOI source", source_type="upload"),
        scope.manager,
    )
    version = service.create_dataset_version(
        db,
        schemas.DatasetVersionCreate(
            project_id=scope.project.id,
            dataset_id=dataset.id,
            source_revision="v1",
            source_format="jsonl",
            items=[
                schemas.DatasetItemCreate(
                    stable_key="doi-paper",
                    payload={"text": document.text, **item_identity},
                )
            ],
        ),
        scope.manager,
    )
    service.create_split_map(
        db,
        schemas.SplitMapCreate(
            project_id=scope.project.id,
            dataset_version_id=version.id,
            name="Protected",
            strategy="manual",
            assignments={"doi-paper": "test"},
        ),
        scope.manager,
    )
    correction = AnnotationCorrection(
        project_id=scope.project.id,
        document_id=document.id,
        correction_source="human",
        error_type="missed",
        correction_note="A protected correction.",
    )
    db.add(correction)
    db.commit()

    with pytest.raises(ValidationError, match="protected holdout"):
        error_service.upsert_pattern_from_correction(db, correction)

    assert db.query(ErrorPattern).count() == 0


def test_unprotected_doi_document_can_update_co_learning_patterns(db, workflow_scope):
    scope = workflow_scope
    document = corpus_service.create_document(
        db,
        DocumentCreate(
            project_id=scope.project.id,
            text="A training article.",
            metadata_={"doi": "https://doi.org/10.1000/abc"},
        ),
    )
    correction = AnnotationCorrection(
        project_id=scope.project.id,
        document_id=document.id,
        correction_source="human",
        error_type="missed",
        correction_note="An ordinary correction.",
    )
    db.add(correction)
    db.commit()

    pattern = error_service.upsert_pattern_from_correction(db, correction)

    assert pattern.example_count == 1
    assert db.query(ErrorPattern).count() == 1
