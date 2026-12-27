"""Project-scoped routers honour the workspace capability and the project module."""

import pytest
from fastapi import APIRouter, Depends
from test_api_authorization import _headers_for
from test_inference_candidate_queries import _inference_scope

from al_medlit.core.capabilities import CAPABILITIES
from al_medlit.core.config import settings
from al_medlit.corpus import service as corpus_service
from al_medlit.corpus.schemas import DocumentCreate
from al_medlit.inference.models import EvidenceCandidatePrediction
from al_medlit.lineage.models import AnnotationSet
from al_medlit.project.models import Project
from al_medlit.workspace.capability_dependencies import CAPABILITY_MODULES, require_capability
from al_medlit.workspace.models import Workspace, WorkspaceMember

ANNOTATION_TAGS = {
    "annotation-workbench",
    "annotations",
    "evidence-blocks",
    "guidelines",
    "submissions",
}


@pytest.fixture
def scope(db):
    value = _inference_scope(db)
    db.query(WorkspaceMember).filter(WorkspaceMember.user_id == value.user.id).update(
        {"role": "admin"}
    )
    db.get(Workspace, value.project.workspace_id).capability_preset = "full"
    db.commit()
    return value


def _configure(db, scope, *, modules=None, capabilities=None):
    if modules is not None:
        scope.project.settings = {"modules": modules}
    if capabilities is not None:
        workspace = db.get(Workspace, scope.project.workspace_id)
        workspace.capability_preset = "custom"
        workspace.capability_overrides = capabilities
    db.commit()


def _entity(project_id, document_id, text="Alpha"):
    return {
        "project_id": project_id,
        "document_id": document_id,
        "annotation_type": "entity",
        "label": "Drug",
        "start_offset": 0,
        "end_offset": len(text),
        "text_span": text,
    }


def _annotation_requests(client, scope, headers) -> dict[tuple[str, str], dict]:
    """Create one of every annotation resource, then describe a request per route."""

    project_id = scope.project.id
    first = scope.sentences[0]
    document_id = scope.window.document_id
    versions = {
        "target_version_id": scope.target_version.id,
        "structure_version_id": first.structure_version_id,
    }

    def create(path, body):
        response = client.post(path, json=body, headers=headers)
        assert response.status_code == 200, response.text
        return response.json()

    guideline = create(
        "/api/guidelines", {"project_id": project_id, "markdown": "Rules", "status": "active"}
    )
    blocks = [
        create(
            "/api/annotations",
            {
                "project_id": project_id,
                "document_id": document_id,
                "annotation_type": "evidence_block",
                "label": "Benefit",
                "evidence_block": {
                    **versions,
                    "start_sentence_id": sentence.id,
                    "end_sentence_id": sentence.id,
                },
            },
        )
        for sentence in scope.sentences[:2]
    ]
    entity = create("/api/annotations", _entity(project_id, document_id))
    submission = create(
        f"/api/projects/{project_id}/documents/{document_id}/submissions", {"kind": "submission"}
    )
    commands = client.get(
        "/api/annotations/evidence-blocks/commands",
        params={"project_id": project_id},
        headers=headers,
    ).json()

    ids = {
        "project_id": project_id,
        "document_id": document_id,
        "annotation_id": entity["id"],
        "guideline_id": guideline["id"],
        "submission_id": submission["id"],
        "target_id": scope.target_version.target_id,
        "command_group_key": commands[0]["command_group_key"],
    }
    interval = {**versions, "start_sentence_id": first.id, "end_sentence_id": first.id}
    adjudication = {**versions, "guideline_version_id": guideline["id"]}
    query = {"params": {"project_id": project_id}}
    target = "/api/projects/{project_id}/evidence-targets"
    document = "/api/projects/{project_id}/documents/{document_id}"
    command = "/api/annotations/evidence-blocks/commands"
    requests = {
        ("GET", "/api/annotations"): query,
        ("POST", "/api/annotations"): {"json": _entity(project_id, document_id)},
        ("GET", "/api/annotations/corrections"): query,
        ("POST", "/api/annotations/corrections"): {
            "json": {
                "project_id": project_id,
                "document_id": document_id,
                "original_annotation_id": entity["id"],
            }
        },
        ("GET", command): query,
        ("POST", command + "/{command_group_key}/undo"): {},
        ("POST", command + "/{command_group_key}/redo"): {},
        ("POST", "/api/annotations/evidence-blocks/merge"): {
            "json": {
                "annotation_ids": [block["id"] for block in blocks],
                "expected_revisions": {str(block["id"]): 1 for block in blocks},
            }
        },
        ("POST", "/api/annotations/{annotation_id}/split"): {
            "json": {"expected_revision": 1, "split_before_sentence_id": first.id}
        },
        ("GET", "/api/annotations/{annotation_id}"): {},
        ("PATCH", "/api/annotations/{annotation_id}"): {"json": {"label": "Dose"}},
        ("GET", "/api/annotation-workbench/documents/{document_id}"): {},
        ("GET", target): {},
        ("POST", target): {
            "json": {
                "task_id": scope.target_version.target.task_id,
                "key": "harm",
                "name": "Harm",
                "initial_version": {"text": "Does it cause harm?"},
            }
        },
        ("POST", target + "/{target_id}/versions"): {"json": {"text": "Is there a benefit?"}},
        ("POST", target + "/{target_id}/activate"): {
            "json": {"version_id": scope.target_version.id}
        },
        ("POST", target + "/{target_id}/deactivate"): {},
        ("GET", document + "/evidence-review-coverage"): {"params": versions},
        ("POST", document + "/evidence-review-coverage/mark-reviewed"): {"json": interval},
        ("POST", document + "/evidence-review-coverage/reopen"): {"json": interval},
        ("GET", document + "/evidence-adjudication"): {"params": adjudication},
        ("POST", document + "/evidence-adjudication"): {
            "json": {**adjudication, "strategy": "union"}
        },
        ("GET", "/api/guidelines"): query,
        ("POST", "/api/guidelines"): {"json": {"project_id": project_id, "markdown": "More"}},
        ("POST", "/api/guidelines/{guideline_id}/activate"): {},
        ("GET", "/api/projects/{project_id}/submissions"): {},
        ("POST", document + "/submissions"): {"json": {"kind": "submission"}},
        ("GET", "/api/submissions/{submission_id}"): {},
        ("GET", "/api/submissions/{submission_id}/download"): {},
        ("DELETE", "/api/submissions/{submission_id}"): {},
        ("DELETE", "/api/annotations/{annotation_id}"): {},
    }
    for (_method, path), request in requests.items():
        request["url"] = path.format(**ids)
    return requests


def _responses(client, requests, headers):
    return {
        route: client.request(route[0], headers=headers, **request)
        for route, request in requests.items()
    }


def test_annotation_requests_cover_every_annotation_route(client, scope):
    routes = {
        (method.upper(), path)
        for path, operations in client.app.openapi()["paths"].items()
        for method, operation in operations.items()
        if ANNOTATION_TAGS.intersection(operation.get("tags", ()))
    }
    assert set(_annotation_requests(client, scope, _headers_for(scope.user))) == routes


def test_annotation_routes_are_reachable_while_annotation_is_on(client, scope):
    headers = _headers_for(scope.user)
    requests = _annotation_requests(client, scope, headers)

    responses = _responses(client, requests, headers)

    assert {route for route, response in responses.items() if response.status_code == 403} == set()


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"modules": ["data", "models", "activity"]}, "project modules"),
        (
            {"capabilities": ["training", "inference", "lineage"]},
            "Capability 'annotation' is not enabled",
        ),
    ],
)
@pytest.mark.parametrize("superuser", [False, True])
def test_annotation_routes_are_refused_while_annotation_is_off(
    client, db, scope, change, reason, superuser
):
    headers = _headers_for(scope.user)
    requests = _annotation_requests(client, scope, headers)
    _configure(db, scope, **change)
    scope.user.is_superuser = superuser
    db.commit()

    responses = _responses(client, requests, headers)

    allowed = {
        route: (response.status_code, response.text[:120])
        for route, response in responses.items()
        if response.status_code != 403 or reason not in response.json()["detail"]
    }
    assert allowed == {}


@pytest.mark.parametrize("superuser", [False, True])
def test_unscoped_annotation_lists_skip_projects_with_annotation_off(
    client, db, scope, superuser
):
    headers = _headers_for(scope.user)
    document_id = scope.window.document_id
    enabled = Project(workspace_id=scope.project.workspace_id, name="Still annotating")
    db.add(enabled)
    db.commit()
    enabled_document = corpus_service.create_document(
        db, DocumentCreate(project_id=enabled.id, text="Alpha again.")
    )
    for project_id, item_id in (
        (scope.project.id, document_id),
        (enabled.id, enabled_document.id),
    ):
        annotation = client.post(
            "/api/annotations", json=_entity(project_id, item_id), headers=headers
        )
        assert annotation.status_code == 200, annotation.text
        correction = client.post(
            "/api/annotations/corrections",
            json={
                "project_id": project_id,
                "document_id": item_id,
                "original_annotation_id": annotation.json()["id"],
            },
            headers=headers,
        )
        assert correction.status_code == 200, correction.text

    def listed(path):
        response = client.get(path, headers=headers)
        assert response.status_code == 200, response.text
        return {item["project_id"] for item in response.json()}

    paths = ("/api/annotations", "/api/annotations/corrections")
    assert [listed(path) for path in paths] == [{scope.project.id, enabled.id}] * 2

    scope.user.is_superuser = superuser
    _configure(db, scope, modules=["data", "models"])

    assert [listed(path) for path in paths] == [{enabled.id}] * 2
    by_document = client.get(
        "/api/annotations", params={"document_id": document_id}, headers=headers
    )
    assert by_document.status_code == 403


def _gated_reads(db, scope) -> dict[str, str]:
    project = f"/api/projects/{scope.project.id}"
    snapshot = scope.run.corpus_snapshot
    annotation_set = db.query(AnnotationSet).one()
    query = f"project_id={scope.project.id}"
    return {
        "iaa": f"{project}/iaa?annotation_type=entity",
        "snapshots": f"{project}/corpus-snapshots",
        "snapshot": f"/api/corpus-snapshots/{snapshot.id}",
        "annotation sets": f"{project}/annotation-sets",
        "annotation set": f"/api/annotation-sets/{annotation_set.id}",
        "lineage graph": f"/api/lineage/artifacts/{snapshot.artifact_id}/graph",
        "exports": f"{project}/exports",
        "error patterns": f"/api/co-learning/error-guideline/patterns?{query}",
        "guideline atoms": f"/api/co-learning/error-guideline/guideline-atoms?{query}",
        "micro questions": f"/api/co-learning/error-guideline/micro-question-templates?{query}",
        "compute profiles": f"{project}/inference/compute-profiles",
        "checkpoints": f"{project}/inference/checkpoints",
        "inference run": f"/api/inference/runs/{scope.run.id}",
        "inference runs": f"{project}/inference/runs",
        "predictions": f"/api/inference/runs/{scope.run.id}/predictions",
        "base models": f"{project}/base-models",
        "artifact packages": f"{project}/artifact-packages",
    }


ANNOTATION_ONLY_READS = {
    # Lineage and exports describe the project's data, and the evidence workbench
    # shows model candidates to annotators.
    "iaa",
    "snapshots",
    "snapshot",
    "annotation sets",
    "annotation set",
    "lineage graph",
    "exports",
    "inference runs",
    "predictions",
}


@pytest.mark.parametrize(
    ("modules", "expected"),
    [
        (None, None),
        ([], set()),
        (["annotate"], ANNOTATION_ONLY_READS),
    ],
)
def test_capability_routers_follow_the_project_modules(client, db, scope, modules, expected):
    _configure(db, scope, modules=modules)
    reads = _gated_reads(db, scope)

    statuses = {
        name: client.get(url, headers=_headers_for(scope.user)).status_code
        for name, url in reads.items()
    }

    allowed = set(reads) if expected is None else expected
    assert statuses == {name: 200 if name in allowed else 403 for name in reads}


@pytest.mark.parametrize(
    ("modules", "statuses"),
    [(["annotate"], (200, 200)), (["data", "models"], (200, 403)), (["data"], (403, 403))],
)
def test_reviewing_a_prediction_needs_the_annotate_module(client, db, scope, modules, statuses):
    sentence = scope.sentences[0]
    prediction = EvidenceCandidatePrediction(
        project_id=scope.project.id,
        run_id=scope.run.id,
        checkpoint_id=scope.run.checkpoint_id,
        document_id=scope.window.document_id,
        structure_version_id=sentence.structure_version_id,
        target_version_id=scope.target_version.id,
        start_sentence_id=sentence.id,
        end_sentence_id=sentence.id,
        start_sentence_ordinal=sentence.ordinal,
        end_sentence_ordinal=sentence.ordinal,
        start_char=sentence.start_offset,
        end_char=sentence.end_offset,
        block_confidence=0.9,
        uncertainty=0.1,
        decoder_version="test",
    )
    db.add(prediction)
    _configure(db, scope, modules=modules)
    url = f"/api/inference/predictions/{prediction.id}"
    headers = _headers_for(scope.user)

    read = client.get(url, headers=headers)
    review = client.post(f"{url}/review", json={"action": "accept"}, headers=headers)

    assert (read.status_code, review.status_code) == statuses, review.text


def test_every_capability_names_the_modules_that_expose_it():
    assert set(CAPABILITY_MODULES) == set(CAPABILITIES)


@pytest.mark.parametrize("url", ["/api/probe/{id}", "/api/probe?project_id={id}"])
def test_require_capability_finds_the_project_in_the_path_or_query(
    client, db, scope, monkeypatch, url
):
    router = APIRouter(dependencies=[Depends(require_capability("llm_serving"))])

    @router.get("/api/probe/{project_id}")
    def in_path(project_id: int):
        return project_id

    @router.get("/api/probe")
    def in_query(project_id: int):
        return project_id

    client.app.include_router(router)
    headers = _headers_for(scope.user)
    url = url.format(id=scope.project.id)

    refused = client.get(url, headers=headers)
    monkeypatch.setattr(settings, "deployment_profile", "lab")
    allowed = client.get(url, headers=headers)
    db.query(WorkspaceMember).filter(WorkspaceMember.user_id == scope.user.id).delete()
    db.commit()
    outsider = client.get(url, headers=headers)

    assert (refused.status_code, allowed.status_code) == (403, 200)
    assert "llm_serving" in refused.json()["detail"]
    assert outsider.json()["detail"] == "You are not a member of this workspace"


def test_require_capability_rejects_a_missing_or_malformed_project(client, scope):
    router = APIRouter()

    @router.get("/api/probe", dependencies=[Depends(require_capability("annotation"))])
    def probe():
        return None

    client.app.include_router(router)
    headers = _headers_for(scope.user)

    assert client.get("/api/probe", headers=headers).status_code == 422
    assert client.get("/api/probe?project_id=abc", headers=headers).status_code == 422
    assert client.get("/api/probe?project_id=999999", headers=headers).status_code == 404
