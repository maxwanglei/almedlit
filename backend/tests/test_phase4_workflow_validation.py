"""Phase 4 regression tests for workflow schema validation, duplicates, and output hashing."""

from __future__ import annotations

import hashlib
import urllib.request

import pytest

from al_medlit.core.exceptions import ValidationError
from al_medlit.model_artifacts.models import ArtifactPackage
from al_medlit.project import service as project_service
from al_medlit.project.schemas import ProjectCreate
from al_medlit.workflow import models
from al_medlit.workflow.services.common import (
    _task_output_hash,
    _validate_task_input,
    _validate_task_output,
)
from al_medlit.workspace import capability_service
from al_medlit.workspace import service as workspace_service
from tests.test_api_authorization import _headers_for, _make_user
from tests.test_generic_structured_and_concept_tasks import _make_task_version


def _setup_workspace(db, tag: str):
    manager = _make_user(db, f"{tag}-mgr")
    ann_a = _make_user(db, f"{tag}-ann-a")
    ann_b = _make_user(db, f"{tag}-ann-b")
    ws = workspace_service.create_team_workspace(db, manager, name=tag)
    capability_service.set_capability(db, ws.id, preset="full", actor_user_id=manager.id)
    workspace_service.add_member(db, ws.id, ann_a.id, role="annotator")
    workspace_service.add_member(db, ws.id, ann_b.id, role="annotator")
    project = project_service.create_project(
        db, ProjectCreate(name=f"{tag}-proj", workspace_id=ws.id)
    )
    db.commit()
    return project, manager, ann_a, ann_b


def _create_task(
    client,
    headers,
    project_id: int,
    *,
    key: str,
    task_kind: str = "classification",
    input_schema: dict | None = None,
    output_schema: dict | None = None,
):
    definition = client.post(
        "/api/tasks",
        json={"project_id": project_id, "key": key, "name": key},
        headers=headers,
    )
    assert definition.status_code == 201, definition.text
    return client.post(
        "/api/tasks/versions",
        json={
            "project_id": project_id,
            "task_definition_id": definition.json()["id"],
            "task_kind": task_kind,
            "input_schema": (
                input_schema
                if input_schema is not None
                else {
                    "type": "object",
                    "required": ["text"],
                    "properties": {"text": {"type": "string"}},
                }
            ),
            "output_schema": (
                output_schema
                if output_schema is not None
                else {"type": "string", "enum": ["yes", "no"]}
            ),
        },
        headers=headers,
    )


def _upload_file(
    client,
    headers,
    project_id: int,
    dataset_id: int,
    content: bytes,
    *,
    name: str = "f.jsonl",
):
    return client.post(
        f"/api/projects/{project_id}/datasets/{dataset_id}/versions/upload",
        data={"source_format": "jsonl"},
        files={"file": (name, content, "text/plain")},
        headers=headers,
    )


# ---------------------------------------------------------------------------
# 1. Local-only $ref, empty referencing.Registry(), broken/recursive $ref -> 422
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_schema",
    [
        {"$ref": "http://169.254.169.254/latest/meta-data"},
        {"$ref": "https://example.com/schema.json"},
        {"$ref": "file:///etc/passwd"},
        {"$ref": "other.json#/$defs/item"},
        {"type": "object", "properties": {"a": {"$ref": "http://169.254.169.254/meta"}}},
        {"$defs": {"x": {"$ref": "file:///etc/shadow"}}, "$ref": "#/$defs/x"},
        {"allOf": [{"$ref": "http://example.invalid/s.json"}]},
        {"$dynamicRef": "http://example.invalid/dyn"},
        {"$ref": "#/$defs/missing"},
        {"$ref": "#"},
        {"$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"$ref": "#/$defs/a"}}, "$ref": "#/$defs/a"},
        {"allOf": [{"$ref": "#"}]},
    ],
)
def test_task_creation_rejects_remote_broken_and_recursive_refs(
    client, db, monkeypatch, bad_schema
):
    calls: list[str] = []

    def fake_urlopen(req, *args, **kwargs):
        calls.append(req if isinstance(req, str) else req.full_url)
        raise AssertionError("urlopen must never be called during JSON Schema validation")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    project, manager, _, _ = _setup_workspace(db, f"ref-{abs(hash(str(bad_schema))) % 100000}")
    headers = _headers_for(manager)

    out_resp = _create_task(client, headers, project.id, key="bad-out", output_schema=bad_schema)
    assert out_resp.status_code == 422, out_resp.text

    in_resp = _create_task(client, headers, project.id, key="bad-in", input_schema=bad_schema)
    assert in_resp.status_code == 422, in_resp.text
    assert calls == []


@pytest.mark.parametrize(
    "bad_schema",
    [
        {"$ref": "http://169.254.169.254/latest/meta-data"},
        {"$ref": "file:///etc/passwd"},
        {"$ref": "#/$defs/missing"},
        {"$ref": "#"},
    ],
)
def test_instance_validation_converts_legacy_bad_refs_to_validation_error_without_fetching(
    monkeypatch, bad_schema
):
    calls: list[str] = []

    def fake_urlopen(req, *args, **kwargs):
        calls.append(req if isinstance(req, str) else req.full_url)
        raise AssertionError("urlopen must never be called")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    task = _make_task_version("classification", output_schema=bad_schema)
    task.input_schema = bad_schema

    with pytest.raises(ValidationError):
        _validate_task_output(task, "x", label="Legacy output")
    with pytest.raises(ValidationError):
        _validate_task_input(task, {"text": "x"}, label="Legacy input")
    assert calls == []


def test_valid_local_defs_and_guarded_recursive_schemas_still_succeed(client, db):
    project, manager, _, _ = _setup_workspace(db, "ref-valid")
    headers = _headers_for(manager)

    local_defs_schema = {
        "$defs": {"label": {"type": "string", "enum": ["yes", "no"]}},
        "$ref": "#/$defs/label",
    }
    r1 = _create_task(
        client, headers, project.id, key="local-defs", output_schema=local_defs_schema
    )
    assert r1.status_code == 201, r1.text

    tree_schema = {
        "type": "object",
        "required": ["name"],
        "properties": {
            "name": {"type": "string"},
            "child": {"$ref": "#"},
        },
        "additionalProperties": False,
    }
    r2 = _create_task(
        client,
        headers,
        project.id,
        key="guarded-tree",
        task_kind="structured_record",
        output_schema=tree_schema,
    )
    assert r2.status_code == 201, r2.text

    task = _make_task_version("structured_record", output_schema=tree_schema)
    _validate_task_output(task, {"name": "root", "child": {"name": "leaf"}}, label="Tree")
    with pytest.raises(ValidationError):
        _validate_task_output(task, {"name": "root", "child": {"name": 123}}, label="Bad tree")


# ---------------------------------------------------------------------------
# 2. Duplicate dataset versions & guideline revisions -> 409 (no orphan package)
# ---------------------------------------------------------------------------


def test_duplicate_json_dataset_version_returns_409(client, db):
    project, manager, _, _ = _setup_workspace(db, "dup-json")
    headers = _headers_for(manager)
    ds = client.post(
        "/api/datasets",
        json={"project_id": project.id, "name": "JSON DS", "source_type": "upload"},
        headers=headers,
    ).json()
    body = {
        "project_id": project.id,
        "dataset_id": ds["id"],
        "source_revision": "1",
        "source_format": "jsonl",
        "items": [{"stable_key": "s0", "payload": {"text": "t0"}}],
    }
    first = client.post("/api/datasets/versions", json=body, headers=headers)
    assert first.status_code == 201, first.text

    second = client.post("/api/datasets/versions", json=body, headers=headers)
    assert second.status_code == 409, second.text


def test_duplicate_file_upload_dataset_version_returns_409_without_extra_package(client, db):
    project, manager, _, _ = _setup_workspace(db, "dup-upload")
    headers = _headers_for(manager)
    ds = client.post(
        "/api/datasets",
        json={"project_id": project.id, "name": "Upload DS", "source_type": "upload"},
        headers=headers,
    ).json()
    content = b'{"id":"1","text":"same"}\n'

    first = _upload_file(client, headers, project.id, ds["id"], content)
    assert first.status_code == 201, first.text
    packages_after_first = db.query(ArtifactPackage).count()
    versions_after_first = db.query(models.DatasetVersion).filter_by(dataset_id=ds["id"]).count()

    second = _upload_file(client, headers, project.id, ds["id"], content)
    assert second.status_code == 409, second.text
    assert db.query(ArtifactPackage).count() == packages_after_first
    assert (
        db.query(models.DatasetVersion).filter_by(dataset_id=ds["id"]).count()
        == versions_after_first
    )


def test_duplicate_public_registry_snapshot_returns_409_without_extra_package(client, db):
    project, manager, _, _ = _setup_workspace(db, "dup-snapshot")
    headers = _headers_for(manager)
    ds = client.post(
        "/api/datasets",
        json={"project_id": project.id, "name": "Reg DS", "source_type": "public_registry"},
        headers=headers,
    ).json()
    snapshot = b'{"id":"1","text":"Alpha"}\n'
    revision = "a" * 40
    form_data = {
        "registry_dataset_id": "owner/corpus",
        "exact_revision": revision,
        "config_name": "default",
        "source_format": "jsonl",
        "stable_key_field": "id",
        "expected_content_sha256": hashlib.sha256(snapshot).hexdigest(),
        "license_identifier": "Apache-2.0",
    }
    url = f"/api/projects/{project.id}/datasets/{ds['id']}/versions/public-registry-snapshot"
    first = client.post(
        url,
        data=form_data,
        files={"file": ("corpus.jsonl", snapshot, "application/x-ndjson")},
        headers=headers,
    )
    assert first.status_code == 201, first.text
    packages_after_first = db.query(ArtifactPackage).count()

    second = client.post(
        url,
        data=form_data,
        files={"file": ("corpus.jsonl", snapshot, "application/x-ndjson")},
        headers=headers,
    )
    assert second.status_code == 409, second.text
    assert db.query(ArtifactPackage).count() == packages_after_first


def test_duplicate_guideline_revision_returns_409(client, db):
    project, manager, _, _ = _setup_workspace(db, "dup-guide")
    headers = _headers_for(manager)
    tv = _create_task(client, headers, project.id, key="g-task")
    assert tv.status_code == 201, tv.text
    guideline = client.post(
        "/api/workflow-guidelines",
        json={
            "project_id": project.id,
            "task_definition_id": tv.json()["task_definition_id"],
            "name": "G",
        },
        headers=headers,
    )
    assert guideline.status_code == 201, guideline.text
    body = {
        "project_id": project.id,
        "guideline_id": guideline.json()["id"],
        "task_version_id": tv.json()["id"],
        "markdown": "# Guidelines",
    }
    first = client.post("/api/workflow-guidelines/revisions", json=body, headers=headers)
    assert first.status_code == 201, first.text

    second = client.post("/api/workflow-guidelines/revisions", json=body, headers=headers)
    assert second.status_code == 409, second.text


# ---------------------------------------------------------------------------
# 3. Strict structured_record validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_output",
    [
        {"fields": {"a": "1"}, "junk": 99},
        {"records": [{"a": "1"}], "junk": 99},
        {"records": [{"fields": {"a": "1"}, "junk": 99}]},
        {"records": []},
        {"records": [], "a": 5},
        {"a": "1", "junk": 2},
        {"a": 5},
        {"fields": {"a": 5}},
        {"fields": {"a": "1", "junk": 2}},
        {"records": [{"a": 5}]},
        {"records": [{"a": "1", "junk": 2}]},
        {"a": "1", "kind": "invalid"},
    ],
)
def test_structured_record_object_schema_rejects_invalid_wrappers_empty_and_types(bad_output):
    task = _make_task_version(
        "structured_record",
        output_schema={
            "type": "object",
            "required": ["a"],
            "properties": {
                "a": {"type": "string"},
                "kind": {"type": "string", "enum": ["alpha", "beta"]},
            },
            "additionalProperties": False,
        },
    )
    with pytest.raises(ValidationError):
        _validate_task_output(task, bad_output, label="Invalid structured record")


def test_structured_record_array_schema_unwraps_fields_and_enforces_item_schema():
    task = _make_task_version(
        "structured_record",
        output_schema={
            "type": "array",
            "items": {
                "type": "object",
                "required": ["a"],
                "properties": {
                    "a": {"type": "string"},
                    "status": {"type": "string", "enum": ["ok", "err"]},
                },
                "additionalProperties": False,
            },
        },
    )
    _validate_task_output(task, [{"fields": {"a": "1"}}], label="Wrapped array item")
    _validate_task_output(
        task,
        [
            {
                "fields": {"a": "1", "status": "ok"},
                "anchors": [{"kind": "cell", "locator": {"r": 1}}],
            }
        ],
        label="Wrapped array item with anchors",
    )

    for bad in (
        [{"fields": {"a": "1"}, "junk": 99}],
        [{"fields": {"a": 123}}],
        [{"fields": {"a": "1", "status": "bad"}}],
        [{"fields": {"a": "1", "extra": True}}],
    ):
        with pytest.raises(ValidationError):
            _validate_task_output(task, bad, label=f"Bad array item {bad!r}")


def test_structured_record_fields_spec_enforces_types_enums_and_additional_properties():
    task = _make_task_version(
        "structured_record",
        output_schema={
            "fields": [
                {"name": "compound", "role": "identifier", "type": "string", "required": True},
                {"name": "ic50", "role": "value", "type": "number", "required": True},
                {"name": "unit", "role": "condition", "enum": ["nM", "uM"], "required": False},
                {"name": "note", "type": "string", "nullable": True, "required": False},
            ],
            "additionalProperties": False,
        },
    )
    _validate_task_output(
        task,
        {"compound": "C1", "ic50": 12.5, "unit": "nM", "note": None},
        label="Valid fields-spec record",
    )
    for bad in (
        {"compound": 123, "ic50": 12.5},
        {"compound": "C1", "ic50": "not-a-number"},
        {"compound": "C1", "ic50": 12.5, "unit": "mM"},
        {"compound": "C1", "ic50": 12.5, "undeclared": "x"},
        {"fields": {"compound": "C1", "ic50": 12.5}, "junk": 1},
        {"records": []},
    ):
        with pytest.raises(ValidationError):
            _validate_task_output(task, bad, label=f"Bad fields-spec record {bad!r}")


# ---------------------------------------------------------------------------
# 4. Normalized _task_output_hash & unanimous label-set agreement
# ---------------------------------------------------------------------------


def test_concept_linking_output_hash_normalizes_ids_defaults_and_metadata():
    task = _make_task_version("concept_linking", output_schema={})
    canonical = {"concept_ids": ["C1"], "mapping_relation": "exact"}
    base_hash = _task_output_hash(task, canonical)

    equivalent_outputs = [
        {"concept_ids": ["C1"]},
        {"concept_ids": ["C1"], "mapping_relation": "exact", "rationale": "lexical match"},
        {
            "concept_ids": ["C1"],
            "mapping_relation": "exact",
            "selected_candidates": [{"concept_id": "C1", "score": 0.9}],
        },
        {"concept_ids": ["C1", "C1"]},
        {"concept_ids": [" C1 "]},
        {"concept_ids": [" C1 ", "C1"], "rationale": "notes"},
    ]
    for candidate in equivalent_outputs:
        _validate_task_output(task, candidate, label="Valid concept_linking")
        assert _task_output_hash(task, candidate) == base_hash

    assert (
        _task_output_hash(task, {"concept_ids": ["C2"], "mapping_relation": "exact"}) != base_hash
    )
    assert (
        _task_output_hash(task, {"concept_ids": ["C1"], "mapping_relation": "broader"}) != base_hash
    )


def test_structured_record_output_hash_normalizes_wrappers_order_and_anchors():
    task = _make_task_version(
        "structured_record",
        output_schema={
            "type": "object",
            "required": ["a"],
            "properties": {"a": {"type": "string"}},
            "additionalProperties": False,
        },
    )
    single = {"a": "1"}
    single_hash = _task_output_hash(task, single)
    for variant in (
        {"fields": {"a": "1"}},
        {"records": [{"a": "1"}]},
        [{"a": "1"}],
        {"a": "1", "anchors": [{"kind": "cell", "locator": {"r": 1}}]},
        {"fields": {"a": "1"}, "anchors": [{"kind": "cell", "locator": {"r": 1}}]},
        {"records": [{"fields": {"a": "1"}, "anchors": [{"kind": "cell", "locator": {"r": 1}}]}]},
    ):
        assert _task_output_hash(task, variant) == single_hash

    multi_a = {"records": [{"a": "1"}, {"a": "2"}]}
    multi_b = {"records": [{"a": "2"}, {"a": "1"}]}
    multi_list = [{"a": "2"}, {"a": "1"}]
    assert _task_output_hash(task, multi_a) == _task_output_hash(task, multi_b)
    assert _task_output_hash(task, multi_a) == _task_output_hash(task, multi_list)

    # Distinct values or multiplicity must still differ
    assert _task_output_hash(task, {"a": "2"}) != single_hash
    assert _task_output_hash(task, {"records": [{"a": "1"}, {"a": "1"}]}) != single_hash


@pytest.mark.parametrize(
    "kind,out_a,out_b",
    [
        (
            "concept_linking",
            {"concept_ids": ["C1"], "mapping_relation": "exact", "rationale": "lexical match"},
            {"concept_ids": ["C1"], "mapping_relation": "exact"},
        ),
        (
            "structured_record",
            {"records": [{"a": "1"}, {"a": "2"}]},
            {"records": [{"a": "2"}, {"a": "1"}]},
        ),
        (
            "structured_record",
            {"a": "1", "anchors": [{"kind": "cell", "locator": {"r": 1}}]},
            {"a": "1"},
        ),
    ],
)
def test_agreeing_annotators_publish_label_set_across_equivalent_shapes(
    client, db, kind, out_a, out_b
):
    project, manager, ann_a, ann_b = _setup_workspace(
        db, f"agree-{kind}-{abs(hash(str(out_a))) % 10000}"
    )
    mgr_headers = _headers_for(manager)
    tv = _create_task(
        client, mgr_headers, project.id, key="k-agree", task_kind=kind, output_schema={}
    )
    assert tv.status_code == 201, tv.text
    ds = client.post(
        "/api/datasets",
        json={"project_id": project.id, "name": "Agree DS", "source_type": "upload"},
        headers=mgr_headers,
    ).json()
    dv = client.post(
        "/api/datasets/versions",
        json={
            "project_id": project.id,
            "dataset_id": ds["id"],
            "source_revision": "1",
            "source_format": "jsonl",
            "items": [{"stable_key": f"s{i}", "payload": {"text": f"t{i}"}} for i in range(2)],
        },
        headers=mgr_headers,
    ).json()
    round_resp = client.post(
        "/api/rounds",
        json={
            "project_id": project.id,
            "name": "agree-round",
            "dataset_version_id": dv["id"],
            "task_version_id": tv.json()["id"],
            "assistance_policy": "blind",
            "reannotation_mode": "full_dataset",
            "annotator_user_ids": [ann_a.id, ann_b.id],
        },
        headers=mgr_headers,
    )
    assert round_resp.status_code == 201, round_resp.text
    rid = round_resp.json()["id"]
    assert (
        client.post(
            f"/api/rounds/{rid}/transition",
            params={"project_id": project.id},
            json={"status": "open"},
            headers=mgr_headers,
        ).status_code
        == 200
    )
    items = client.get(
        f"/api/rounds/{rid}/items", params={"project_id": project.id}, headers=mgr_headers
    ).json()

    sub_ids = []
    for user, out in ((ann_a, out_a), (ann_b, out_b)):
        u_headers = _headers_for(user)
        dec_ids = []
        for item in items:
            dec = client.post(
                "/api/rounds/decisions",
                json={"project_id": project.id, "round_item_id": item["id"], "output": out},
                headers=u_headers,
            )
            assert dec.status_code == 201, dec.text
            dec_ids.append(dec.json()["id"])
        sub = client.post(
            "/api/rounds/submissions",
            json={"project_id": project.id, "annotation_round_id": rid, "decision_ids": dec_ids},
            headers=u_headers,
        )
        assert sub.status_code == 201, sub.text
        sub_ids.append(sub.json()["id"])

    assert (
        client.post(
            f"/api/rounds/{rid}/transition",
            params={"project_id": project.id},
            json={"status": "closed"},
            headers=mgr_headers,
        ).status_code
        == 200
    )
    label_set = client.post(
        f"/api/rounds/{rid}/label-sets",
        json={
            "project_id": project.id,
            "name": "Unanimous",
            "submission_ids": sub_ids,
            "source_kind": "human",
        },
        headers=mgr_headers,
    )
    assert label_set.status_code == 201, label_set.text
