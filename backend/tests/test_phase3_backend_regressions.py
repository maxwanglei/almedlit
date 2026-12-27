"""Regression tests for phase 3 backend fixes (Tasks 3.1, 3.2, and 3.4)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
from sqlalchemy import create_engine
from test_inference_candidate_queries import _decoder_result, _inference_scope
from test_pubmed_importer import _make_project, _run_import

from al_medlit.auth.models import User
from al_medlit.auth.security import create_access_token
from al_medlit.core.database import init_db
from al_medlit.core.exceptions import ValidationError
from al_medlit.corpus import service as corpus_service
from al_medlit.corpus.models import Document
from al_medlit.corpus.schemas import MAX_DOCUMENT_METADATA_BYTES, MAX_DOCUMENT_TEXT_LENGTH
from al_medlit.guideline.models import GuidelineVersion
from al_medlit.importers import pubmed
from al_medlit.inference import service as inference_service
from al_medlit.inference.models import EvidenceCandidatePrediction
from al_medlit.lineage.models import CorpusSnapshotDocument
from al_medlit.project.models import ProjectTask, TaskAssignment
from al_medlit.workspace.models import Workspace, WorkspaceMember

BACKEND_DIR = Path(__file__).resolve().parents[1]


def test_celery_worker_subprocess_gc_then_reconcile_and_query_training_run(tmp_path):
    """Importing training.tasks must register all ORM models before any task runs."""
    db_path = tmp_path / "celery_worker_phase3.sqlite"
    db_url = f"sqlite:///{db_path}"
    setup_engine = create_engine(db_url)
    try:
        init_db(bind=setup_engine)
    finally:
        setup_engine.dispose()

    script = """
import json
from unittest import mock

import al_medlit.training.tasks as tasks

storage = mock.MagicMock()
storage.list_objects.return_value = []

with (
    mock.patch.object(tasks, "get_object_storage", return_value=storage),
    mock.patch("al_medlit.core.storage.get_object_storage", return_value=storage),
):
    gc_result = tasks.garbage_collect_artifact_blobs_task()
    reconcile_result = tasks.reconcile_training_runs_task()

from al_medlit.core.database import SessionLocal
from al_medlit.workflow.models import TrainingRun

db = SessionLocal()
try:
    training_run_count = db.query(TrainingRun).count()
finally:
    db.close()

print(
    json.dumps(
        {
            "gc_result": gc_result,
            "reconcile_result": reconcile_result,
            "training_run_count": training_run_count,
        }
    )
)
"""
    env = os.environ.copy()
    env["AL_MEDLIT_DATABASE_URL"] = db_url
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{BACKEND_DIR}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(BACKEND_DIR)
    )

    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(BACKEND_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, (
        f"Worker subprocess failed (exit {proc.returncode}).\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["gc_result"]["deleted_blob_count"] == 0
    assert payload["reconcile_result"] == []
    assert payload["training_run_count"] == 0


def test_hidden_protected_prediction_does_not_block_annotator_but_blocks_manager(db, client):
    """Protected holdout predictions stay invisible to annotators and do not block mark-reviewed."""
    scope = _inference_scope(db, run_status="succeeded")
    workspace = db.get(Workspace, scope.project.workspace_id)
    workspace.capability_preset = "annotate_train"
    scope.project.settings = {"modules": ["annotate", "models"]}

    guideline = GuidelineVersion(
        project_id=scope.project.id,
        version_label="v1",
        status="active",
    )
    db.add(guideline)
    db.flush()

    db.query(CorpusSnapshotDocument).filter(
        CorpusSnapshotDocument.snapshot_id == scope.run.corpus_snapshot_id
    ).update({"split": "test"})

    structure = scope.sentences[0].structure_version
    document_id = structure.document_id
    task = db.query(ProjectTask).filter(ProjectTask.project_id == scope.project.id).one()

    db.add(
        TaskAssignment(
            project_id=scope.project.id,
            task_id=task.id,
            document_id=document_id,
            assignee_user_id=scope.user.id,
            annotator_id=scope.user.username,
            target_version_id=scope.target_version.id,
            structure_version_id=structure.id,
            guideline_version_id=guideline.id,
            assignment_scope_key=f"target:{scope.target_version.id}",
            status="assigned",
        )
    )

    manager = User(
        username="phase3-holdout-manager",
        password_hash="unused",
        display_name="Holdout Manager",
        is_active=True,
    )
    db.add(manager)
    db.flush()
    db.add(
        WorkspaceMember(
            workspace_id=workspace.id,
            user_id=manager.id,
            role="manager",
        )
    )
    db.commit()

    candidates = inference_service.persist_decoder_result(
        db,
        run_id=scope.run.id,
        document_id=document_id,
        structure_version_id=structure.id,
        target_version_id=scope.target_version.id,
        result=_decoder_result(scope.sentences[:1]),
        source_window_ids=[scope.window.id],
    )
    distinctive_prediction_id = 987654
    db.query(EvidenceCandidatePrediction).filter(
        EvidenceCandidatePrediction.id == candidates[0].id
    ).update({"id": distinctive_prediction_id})
    db.commit()

    assert document_id in inference_service.protected_holdout_document_ids(
        db, scope.project.id, [document_id]
    )

    annotator_headers = {"Authorization": f"Bearer {create_access_token(str(scope.user.id))}"}
    manager_headers = {"Authorization": f"Bearer {create_access_token(str(manager.id))}"}
    mark_reviewed_url = (
        f"/api/projects/{scope.project.id}/documents/{document_id}"
        "/evidence-review-coverage/mark-reviewed"
    )
    review_payload = {
        "structure_version_id": structure.id,
        "target_version_id": scope.target_version.id,
        "start_sentence_id": scope.sentences[0].id,
        "end_sentence_id": scope.sentences[-1].id,
    }

    list_preds = client.get(
        f"/api/inference/runs/{scope.run.id}/predictions",
        headers=annotator_headers,
    )
    assert list_preds.status_code == 200, list_preds.text
    assert list_preds.json() == []
    assert str(distinctive_prediction_id) not in list_preds.text

    review_pred = client.post(
        f"/api/inference/predictions/{distinctive_prediction_id}/review",
        headers=annotator_headers,
        json={"action": "reject"},
    )
    assert review_pred.status_code == 403, review_pred.text
    assert str(distinctive_prediction_id) not in review_pred.text

    annotator_mark = client.post(
        mark_reviewed_url,
        headers=annotator_headers,
        json=review_payload,
    )
    assert annotator_mark.status_code == 200, annotator_mark.text
    assert annotator_mark.json()["fully_reviewed"] is True
    assert str(distinctive_prediction_id) not in annotator_mark.text

    manager_mark = client.post(
        mark_reviewed_url,
        headers=manager_headers,
        json=review_payload,
    )
    assert manager_mark.status_code == 422, manager_mark.text
    assert str(distinctive_prediction_id) in manager_mark.text


def _three_paper_pubmed_xml() -> str:
    return """<?xml version="1.0"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>11111</PMID>
      <Article>
        <Journal>
          <Title>Journal One</Title>
          <JournalIssue><PubDate><Year>2022</Year></PubDate></JournalIssue>
        </Journal>
        <ArticleTitle>First Paper</ArticleTitle>
        <Abstract><AbstractText>First abstract.</AbstractText></Abstract>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>22222</PMID>
      <Article>
        <Journal>
          <Title>Journal Two</Title>
          <JournalIssue><PubDate><Year>2023</Year></PubDate></JournalIssue>
        </Journal>
        <ArticleTitle>Middle Paper</ArticleTitle>
        <Abstract><AbstractText>Middle abstract.</AbstractText></Abstract>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>33333</PMID>
      <Article>
        <Journal>
          <Title>Journal Three</Title>
          <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
        </Journal>
        <ArticleTitle>Third Paper</ArticleTitle>
        <Abstract><AbstractText>Third abstract.</AbstractText></Abstract>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>
"""


_THREE_PAPER_IDCONV_JSON = {
    "status": "ok",
    "records": [
        {"pmid": "11111", "pmcid": "PMC1001"},
        {"pmid": "22222", "pmcid": "PMC2002"},
        {"pmid": "33333", "pmcid": "PMC3003"},
    ],
}


def _three_paper_pmc_xml(middle_body_xml: str) -> str:
    return f"""<?xml version="1.0"?>
<pmc-articleset>
  <article>
    <front><article-meta><article-id pub-id-type="pmc">1001</article-id></article-meta></front>
    <body><sec><title>Intro</title><p>First paper body sentence.</p></sec></body>
  </article>
  <article>
    <front><article-meta><article-id pub-id-type="pmc">2002</article-id></article-meta></front>
    <body>{middle_body_xml}</body>
  </article>
  <article>
    <front><article-meta><article-id pub-id-type="pmc">3003</article-id></article-meta></front>
    <body><sec><title>Intro</title><p>Third paper body sentence.</p></sec></body>
  </article>
</pmc-articleset>
"""


def _mock_three_paper_client(pmc_xml: str) -> httpx.Client:
    pubmed_xml = _three_paper_pubmed_xml()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("efetch.fcgi"):
            if request.url.params.get("db") == "pmc":
                return httpx.Response(200, text=pmc_xml)
            return httpx.Response(200, text=pubmed_xml)
        return httpx.Response(200, json=_THREE_PAPER_IDCONV_JSON)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_pubmed_import_large_structure_source_imports_all_three_and_rebuilds(db):
    """A >1 MiB JATS structure_source still imports and stays intact for structure rebuild."""
    outer_title = "Supplementary Clinical Outcomes Listing " + ("A" * 240)
    mid_title = "Detailed Subcohort Breakdown " + ("B" * 240)
    inner_title = "Individual Patient Rows " + ("C" * 240)
    rows = "".join(f"<tr><td><p>Row {idx} value.</p></td></tr>" for idx in range(750))
    middle_body_xml = (
        f"<sec><title>{outer_title}</title>"
        f"<sec><title>{mid_title}</title>"
        f"<sec><title>{inner_title}</title>"
        f"<p>Overview sentence.</p>"
        f"<table-wrap><table><tbody>{rows}</tbody></table></table-wrap>"
        f"</sec></sec></sec>"
    )
    pmc_xml = _three_paper_pmc_xml(middle_body_xml)
    parsed_middle = pubmed.parse_pmc_xml_documents(pmc_xml)["PMC2002"]
    encoded_structure_source = json.dumps(
        parsed_middle.structure_source, separators=(",", ":")
    ).encode("utf-8")
    assert len(encoded_structure_source) > MAX_DOCUMENT_METADATA_BYTES
    assert len(parsed_middle.text) <= MAX_DOCUMENT_TEXT_LENGTH

    project = _make_project(db)
    with _mock_three_paper_client(pmc_xml) as client:
        result = _run_import(
            db,
            client,
            project.id,
            ["11111", "22222", "33333"],
            include_abstract_only=True,
        )

    assert len(result.created) == 3
    assert [item.pmid for item in result.created] == ["11111", "22222", "33333"]
    assert result.skipped == []

    middle_outcome = result.created[1]
    middle_doc = db.get(Document, middle_outcome.document_id)
    assert middle_doc is not None
    assert middle_doc.metadata_.get("structure_source") == parsed_middle.structure_source

    rebuilt = corpus_service.rebuild_document_structure(db, middle_doc.id)
    assert rebuilt.version == 2
    assert rebuilt.status == "ready"
    assert rebuilt.source_metadata == parsed_middle.structure_source
    db.refresh(middle_doc)
    assert middle_doc.active_structure_version_id == rebuilt.id


def test_pubmed_import_middle_paper_pydantic_validation_error_skips_only_middle(db):
    """A middle paper failing DocumentCreate is skipped as error while siblings import."""
    oversized_text = "x" * (MAX_DOCUMENT_TEXT_LENGTH + 1)
    pmc_xml = _three_paper_pmc_xml(f"<sec><title>Too Long</title><p>{oversized_text}</p></sec>")

    project = _make_project(db)
    with _mock_three_paper_client(pmc_xml) as client:
        result = _run_import(
            db,
            client,
            project.id,
            ["11111", "22222", "33333"],
            include_abstract_only=True,
        )

    assert [item.pmid for item in result.created] == ["11111", "33333"]
    assert len(result.skipped) == 1
    skipped = result.skipped[0]
    assert skipped.pmid == "22222"
    assert skipped.status == "error"
    assert skipped.reason and skipped.reason.strip()

    docs = (
        db.query(Document)
        .filter(Document.project_id == project.id)
        .order_by(Document.external_id)
        .all()
    )
    assert [doc.external_id for doc in docs] == ["11111", "33333"]


def test_pubmed_import_middle_paper_app_validation_error_skips_only_middle(db, monkeypatch):
    """A middle paper failing app ValidationError is skipped as error while siblings import."""
    pmc_xml = _three_paper_pmc_xml(
        "<sec><title>Middle</title><p>Middle paper body sentence.</p></sec>"
    )
    real_create_document = corpus_service.create_document

    def fail_middle_document(session, data, **kwargs):
        if data.external_id == "22222":
            raise ValidationError("Simulated corpus validation failure")
        return real_create_document(session, data, **kwargs)

    monkeypatch.setattr(corpus_service, "create_document", fail_middle_document)

    project = _make_project(db)
    with _mock_three_paper_client(pmc_xml) as client:
        result = _run_import(
            db,
            client,
            project.id,
            ["11111", "22222", "33333"],
            include_abstract_only=True,
        )

    assert [item.pmid for item in result.created] == ["11111", "33333"]
    assert len(result.skipped) == 1
    skipped = result.skipped[0]
    assert skipped.pmid == "22222"
    assert skipped.status == "error"
    assert skipped.reason and "Simulated corpus validation failure" in skipped.reason

    docs = (
        db.query(Document)
        .filter(Document.project_id == project.id)
        .order_by(Document.external_id)
        .all()
    )
    assert [doc.external_id for doc in docs] == ["11111", "33333"]
