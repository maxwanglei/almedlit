"""Holdout matching must survive incomplete or typeless task input schemas."""

from __future__ import annotations

import pytest

from al_medlit.workflow import models
from al_medlit.workflow.services.holdouts import protected_dataset_item_ids
from tests.test_training_preparation import _prepare, _request, _source

_TEXT = {"type": "string"}
_CLASS_OUT = {"type": "string", "enum": ["yes", "no"]}
_CASES = {
    "typed text only": (
        "classification",
        {"type": "object", "required": ["text"], "properties": {"text": _TEXT}},
        _CLASS_OUT,
        "yes",
    ),
    "properties without type": (
        "classification",
        {"required": ["text"], "properties": {"text": _TEXT}},
        _CLASS_OUT,
        "yes",
    ),
    "payload missing one schema property": (
        "classification",
        {"type": "object", "properties": {"text": _TEXT, "context": _TEXT}},
        _CLASS_OUT,
        "yes",
    ),
    "payload missing the first schema property": (
        "classification",
        {"type": "object", "properties": {"title": _TEXT, "text": _TEXT}},
        _CLASS_OUT,
        "yes",
    ),
    "UI default concept_linking": (
        "concept_linking",
        {
            "type": "object",
            "properties": {
                "text": _TEXT,
                "mention": _TEXT,
                "context": _TEXT,
                "candidates": {"type": "array", "items": {"type": "object"}},
            },
            "additionalProperties": True,
        },
        {
            "type": "object",
            "required": ["concept_ids"],
            "properties": {"concept_ids": {"type": "array", "items": _TEXT}},
        },
        {"concept_ids": ["C1"]},
    ),
    "UI default structured_record": (
        "structured_record",
        {
            "type": "object",
            "properties": {
                "text": _TEXT,
                "passage": _TEXT,
                "caption": _TEXT,
                "title": _TEXT,
                "table": {"type": "object"},
                "tables": {"type": "array", "items": {"type": "object"}},
                "headers": {"type": "array"},
                "rows": {"type": "array"},
                "footnotes": {"type": ["array", "string"]},
                "candidates": {"type": "array", "items": {"type": "object"}},
            },
            "additionalProperties": True,
        },
        {"type": "array", "items": {"type": "object"}},
        [{"a": "1"}],
    ),
}


@pytest.mark.parametrize("name", list(_CASES))
def test_protected_test_items_match_across_incomplete_schemas(client, db, name):
    kind, input_schema, output_schema, label = _CASES[name]
    project = client.post("/api/projects", json={"name": "P"}).json()
    project_id = project["id"]
    client.patch(
        f"/api/workspaces/{project['workspace_id']}/capability",
        json={"preset": "full", "overrides": []},
    )
    definition = client.post(
        "/api/tasks", json={"project_id": project_id, "key": "k", "name": "n"}
    ).json()
    response = client.post(
        "/api/tasks/versions",
        json={
            "project_id": project_id,
            "task_definition_id": definition["id"],
            "task_kind": kind,
            "input_schema": input_schema,
            "output_schema": output_schema,
        },
    )
    assert response.status_code == 201, response.text
    task = response.json()
    source_a = _source(
        client,
        project,
        "A",
        [{"key": f"a{i}", "text": f"paper {i}", "label": label} for i in range(10)],
    )
    prepared = _prepare(client, project, _request(task, source_a))
    version = prepared["training_dataset_version"]
    split = db.get(models.SplitMap, version["split_map_id"])
    generated = db.get(models.DatasetVersion, version["dataset_version_id"])
    test_texts = {
        item.payload["text"]
        for item in db.query(models.DatasetItem).filter_by(dataset_version_id=generated.id)
        if split.assignments[item.stable_key] == "test"
    }
    assert test_texts

    source_b = _source(
        client,
        project,
        "B",
        [{"key": f"b{i}", "text": f"paper {i}", "source_row": i} for i in range(10)],
    )
    items = db.query(models.DatasetItem).filter_by(dataset_version_id=source_b["id"]).all()
    expected = {item.id for item in items if item.payload["text"] in test_texts}
    assert expected
    assert protected_dataset_item_ids(db, items, task["id"]) == expected


def test_input_schema_fields_reads_properties_or_shorthand_keys():
    from al_medlit.workflow.services.holdouts import input_schema_fields

    assert input_schema_fields({"properties": {"text": {}, "title": {}}}) == ["text", "title"]
    assert input_schema_fields({"required": ["text"], "properties": {"text": {}}}) == ["text"]
    assert input_schema_fields({"text": "string", "title": "string"}) == ["text", "title"]
    assert input_schema_fields({"type": "object"}) == []
    assert input_schema_fields({"required": ["text"]}) == []
    assert input_schema_fields(None) == []


def test_mapped_input_token_hashes_only_present_fields():
    from al_medlit.workflow.services.holdouts import mapped_input_token

    both = mapped_input_token({"text": "x", "title": "t"}, {"text": "text", "title": "title"})
    only_text = mapped_input_token({"text": "x"}, {"text": "text", "title": "title"})
    none_title = mapped_input_token(
        {"text": "x", "title": None}, {"text": "text", "title": "title"}
    )
    assert both != only_text
    assert only_text == none_title
    assert only_text == mapped_input_token({"text": "x"}, {"text": "text"})
    assert mapped_input_token({"other": 1}, {"text": "text"}) is None
    assert mapped_input_token("not a dict", {"text": "text"}) is None
