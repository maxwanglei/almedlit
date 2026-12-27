"""Regression tests for project settings top-level merge and validation (Phase 5)."""

import pytest

from al_medlit.auth.models import User
from al_medlit.auth.security import create_access_token
from al_medlit.workspace import service as workspace_service


def _make_manager_headers(db, username: str) -> tuple[dict[str, str], int]:
    user = User(
        username=username,
        display_name=username,
        password_hash="not-used",
        is_active=True,
        is_superuser=False,
    )
    db.add(user)
    db.flush()
    workspace = workspace_service.create_team_workspace(db, user, f"Workspace {username}")
    db.commit()
    headers = {"Authorization": f"Bearer {create_access_token(str(user.id))}"}
    return headers, workspace.id


def test_patch_settings_merges_top_level_keys_without_wiping_modules(client, db):
    headers, workspace_id = _make_manager_headers(db, "settings_merge_mgr")
    cap_resp = client.patch(
        f"/api/workspaces/{workspace_id}/capability",
        json={"preset": "full"},
        headers=headers,
    )
    assert cap_resp.status_code == 200, cap_resp.text

    created = client.post(
        "/api/projects",
        json={
            "name": "Merge Study",
            "workspace_id": workspace_id,
            "settings": {"default_export_format": "parquet"},
        },
        headers=headers,
    )
    assert created.status_code == 200, created.text
    project_id = created.json()["id"]

    mod_resp = client.patch(
        f"/api/projects/{project_id}/modules",
        json={"selected": ["data"]},
        headers=headers,
    )
    assert mod_resp.status_code == 200, mod_resp.text
    assert mod_resp.json()["selected"] == ["data"]
    assert mod_resp.json()["effective"] == ["data"]

    patch_resp = client.patch(
        f"/api/projects/{project_id}",
        json={"settings": {"default_evaluation_split": "test"}},
        headers=headers,
    )
    assert patch_resp.status_code == 200, patch_resp.text
    assert patch_resp.json()["settings"] == {
        "default_export_format": "parquet",
        "modules": ["data"],
        "default_evaluation_split": "test",
    }

    modules_after = client.get(f"/api/projects/{project_id}/modules", headers=headers)
    assert modules_after.status_code == 200, modules_after.text
    assert modules_after.json()["selected"] == ["data"]
    assert modules_after.json()["effective"] == ["data"]

    # Explicit null updates the targeted key while preserving all sibling keys
    clear_resp = client.patch(
        f"/api/projects/{project_id}",
        json={"settings": {"default_environment_id": None}},
        headers=headers,
    )
    assert clear_resp.status_code == 200, clear_resp.text
    assert clear_resp.json()["settings"] == {
        "default_export_format": "parquet",
        "modules": ["data"],
        "default_evaluation_split": "test",
        "default_environment_id": None,
    }


@pytest.mark.parametrize(
    "bad_settings",
    [
        {"modules": "annotate"},
        {"modules": ["unknown_module"]},
        {"modules": ["data", "data"]},
        {"modules": [123]},
        {"modules": None},
        {"learning_schema": 7},
        {"learning_schema": {"preset": "nonexistent_preset"}},
        {"learning_schema": {"stages": "not-a-list"}},
        {"learning_schema": {"error_types": []}},
        {"modules": "annotate", "learning_schema": 7},
    ],
)
def test_patch_settings_rejects_invalid_modules_and_learning_schema(client, db, bad_settings):
    headers, workspace_id = _make_manager_headers(db, f"bad_patch_{abs(hash(str(bad_settings)))}")
    cap_resp = client.patch(
        f"/api/workspaces/{workspace_id}/capability",
        json={"preset": "full"},
        headers=headers,
    )
    assert cap_resp.status_code == 200, cap_resp.text

    project_id = client.post(
        "/api/projects",
        json={"name": "Guard Study", "workspace_id": workspace_id},
        headers=headers,
    ).json()["id"]
    client.patch(
        f"/api/projects/{project_id}/modules",
        json={"selected": ["data"]},
        headers=headers,
    )

    resp = client.patch(
        f"/api/projects/{project_id}",
        json={"settings": bad_settings},
        headers=headers,
    )
    assert resp.status_code == 422, (
        f"Expected 422 for {bad_settings!r}, got {resp.status_code}: {resp.text}"
    )

    modules_after = client.get(f"/api/projects/{project_id}/modules", headers=headers)
    assert modules_after.status_code == 200
    assert modules_after.json()["selected"] == ["data"]
    assert modules_after.json()["effective"] == ["data"]


@pytest.mark.parametrize(
    "bad_settings",
    [
        {"modules": "annotate"},
        {"modules": ["unknown_module"]},
        {"modules": ["data", "data"]},
        {"modules": None},
        {"learning_schema": 7},
        {"learning_schema": {"preset": "nonexistent_preset"}},
    ],
)
def test_post_project_rejects_invalid_modules_and_learning_schema(client, db, bad_settings):
    headers, workspace_id = _make_manager_headers(db, f"bad_post_{abs(hash(str(bad_settings)))}")
    resp = client.post(
        "/api/projects",
        json={"name": "Bad Init Study", "workspace_id": workspace_id, "settings": bad_settings},
        headers=headers,
    )
    assert resp.status_code == 422, (
        f"Expected 422 for {bad_settings!r}, got {resp.status_code}: {resp.text}"
    )


def test_valid_modules_and_learning_schema_succeed_and_close_dependencies(client, db):
    headers, workspace_id = _make_manager_headers(db, "valid_settings_mgr")
    client.patch(
        f"/api/workspaces/{workspace_id}/capability",
        json={"preset": "full"},
        headers=headers,
    )
    valid_schema = {
        "preset": "classic_nlp_spans",
        "stages": [{"key": "ner", "label": "NER"}],
    }
    created = client.post(
        "/api/projects",
        json={
            "name": "Valid Settings Study",
            "workspace_id": workspace_id,
            "settings": {"modules": ["annotate"], "learning_schema": valid_schema},
        },
        headers=headers,
    )
    assert created.status_code == 200, created.text
    project_id = created.json()["id"]
    assert created.json()["settings"]["modules"] == ["data", "annotate"]
    assert created.json()["settings"]["learning_schema"] == valid_schema

    patched = client.patch(
        f"/api/projects/{project_id}",
        json={"settings": {"modules": ["learning"]}},
        headers=headers,
    )
    assert patched.status_code == 200, patched.text
    assert patched.json()["settings"]["modules"] == ["data", "annotate", "learning"]
    assert patched.json()["settings"]["learning_schema"] == valid_schema
