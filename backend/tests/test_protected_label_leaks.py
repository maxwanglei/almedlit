"""Trainers must never read protected test labels through packages, label sets or lineage."""

from __future__ import annotations

import json

from sqlalchemy import text

from tests.test_api_authorization import _headers_for, _make_user


def _setup_workspace(db, tag: str):
    from al_medlit.project import service as project_service
    from al_medlit.project.schemas import ProjectCreate
    from al_medlit.workspace import capability_service
    from al_medlit.workspace import service as workspace_service

    manager = _make_user(db, f"{tag}-mgr")
    trainer = _make_user(db, f"{tag}-trn")
    workspace = workspace_service.create_team_workspace(db, manager, name=tag)
    capability_service.set_capability(db, workspace.id, preset="full", actor_user_id=manager.id)
    workspace_service.add_member(db, workspace.id, trainer.id, role="trainer")
    project = project_service.create_project(
        db, ProjectCreate(name=f"{tag}-p", workspace_id=workspace.id)
    )
    db.commit()
    return project, manager, trainer


def _make_task_version(client, headers, project_id: int) -> int:
    definition = client.post(
        "/api/tasks",
        json={"project_id": project_id, "key": "k1", "name": "k1"},
        headers=headers,
    )
    assert definition.status_code == 201, definition.text
    version = client.post(
        "/api/tasks/versions",
        json={
            "project_id": project_id,
            "task_definition_id": definition.json()["id"],
            "task_kind": "classification",
            "input_schema": {
                "type": "object",
                "required": ["text"],
                "properties": {"text": {"type": "string"}},
            },
            "output_schema": {"type": "string", "enum": ["yes", "no"]},
        },
        headers=headers,
    )
    assert version.status_code == 201, version.text
    return version.json()["id"]


def _upload_dataset(client, headers, project_id: int, name: str) -> int:
    dataset = client.post(
        "/api/datasets",
        json={"project_id": project_id, "name": name, "source_type": "upload"},
        headers=headers,
    ).json()
    rows = b"".join(
        f"c{i},Paper {name} {i},{'yes' if i % 2 else 'no'}\n".encode() for i in range(6)
    )
    response = client.post(
        f"/api/projects/{project_id}/datasets/{dataset['id']}/versions/upload",
        data={"source_format": "csv", "stable_key_field": "id"},
        files={"file": ("p.csv", b"id,text,label\n" + rows, "text/csv")},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _protect_two_items(client, headers, project_id: int, dataset_version_id: int) -> None:
    response = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": project_id,
            "dataset_version_id": dataset_version_id,
            "name": "s",
            "strategy": "manual",
            "assignments": {f"c{i}": ("test" if i < 2 else "train") for i in range(6)},
            "protected_splits": ["test"],
        },
        headers=headers,
    )
    assert response.status_code == 201, response.text


def _import_labels(client, headers, project_id, dataset_version_id, task_version_id, name):
    response = client.post(
        "/api/datasets/label-sets/imported-field",
        json={
            "project_id": project_id,
            "dataset_version_id": dataset_version_id,
            "task_version_id": task_version_id,
            "name": name,
            "label_field": "label",
        },
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return response


def _packages(client, headers, project_id):
    response = client.get(f"/api/projects/{project_id}/artifact-packages", headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


def _protected_kinds(packages):
    return [p for p in packages if p["package_kind"] in {"label_set", "dataset_source"}]


def test_trainer_cannot_open_label_or_source_packages_with_protected_items(client, db):
    project, manager, trainer = _setup_workspace(db, "leak-pkg")
    mh, th = _headers_for(manager), _headers_for(trainer)
    task_version_id = _make_task_version(client, mh, project.id)
    version_id = _upload_dataset(client, mh, project.id, "U")
    _import_labels(client, mh, project.id, version_id, task_version_id, "gold")
    _protect_two_items(client, mh, project.id, version_id)

    manager_packages = _protected_kinds(_packages(client, mh, project.id))
    assert {p["package_kind"] for p in manager_packages} == {"label_set", "dataset_source"}

    assert _protected_kinds(_packages(client, th, project.id)) == []
    for package in manager_packages:
        assert client.get(f"/api/artifact-packages/{package['id']}", headers=th).status_code == 404
        assert (
            client.get(f"/api/artifact-packages/{package['id']}", headers=mh).status_code == 200
        )
        for package_file in package["files"]:
            url = f"/api/artifact-packages/{package['id']}/files/{package_file['id']}/download"
            assert client.get(url, headers=th).status_code == 404
            assert client.get(url, headers=mh).status_code == 200


def test_trainer_still_sees_packages_without_protected_items(client, db):
    project, manager, trainer = _setup_workspace(db, "leak-clean")
    mh, th = _headers_for(manager), _headers_for(trainer)
    task_version_id = _make_task_version(client, mh, project.id)
    version_id = _upload_dataset(client, mh, project.id, "U")
    _import_labels(client, mh, project.id, version_id, task_version_id, "gold")

    visible = _protected_kinds(_packages(client, th, project.id))
    assert {p["package_kind"] for p in visible} == {"label_set", "dataset_source"}


def test_orphaned_label_and_source_packages_fail_closed_for_trainers(client, db):
    from al_medlit.model_artifacts import service as artifact_service
    from al_medlit.model_artifacts.models import ArtifactPackage
    from al_medlit.workflow import models

    project, manager, trainer = _setup_workspace(db, "leak-orphan")
    mh, th = _headers_for(manager), _headers_for(trainer)
    task_version_id = _make_task_version(client, mh, project.id)
    version_id = _upload_dataset(client, mh, project.id, "U")
    _import_labels(client, mh, project.id, version_id, task_version_id, "gold")

    db.query(models.LabelSetVersion).update({"artifact_package_id": None})
    db.query(models.DatasetVersion).update({"artifact_package_id": None})
    # Simulate a legacy package whose contract points at a source version that is gone.
    db.execute(
        text(
            "UPDATE artifact_packages SET task_contract = :contract "
            "WHERE package_kind = 'label_set'"
        ),
        {"contract": json.dumps({"dataset_version_id": 999999})},
    )
    db.commit()
    db.expire_all()

    packages = db.query(ArtifactPackage).filter(
        ArtifactPackage.package_kind.in_(["label_set", "dataset_source"])
    )
    assert packages.count() == 2
    visible = artifact_service.artifact_package_visible_to_role
    for package in packages:
        assert artifact_service.package_contains_protected_labels(db, package) is True
        assert visible(db, package, is_manager=False) is False
        assert visible(db, package, is_manager=True) is True
    assert _protected_kinds(_packages(client, th, project.id)) == []
    assert len(_protected_kinds(_packages(client, mh, project.id))) == 2


def test_trainer_label_set_response_omits_protected_keys(client, db):
    project, manager, trainer = _setup_workspace(db, "leak-resp")
    mh, th = _headers_for(manager), _headers_for(trainer)
    task_version_id = _make_task_version(client, mh, project.id)
    version_id = _upload_dataset(client, mh, project.id, "U")
    _import_labels(client, mh, project.id, version_id, task_version_id, "gold")
    _protect_two_items(client, mh, project.id, version_id)

    trainer_response = _import_labels(client, th, project.id, version_id, task_version_id, "mine")
    labels = trainer_response.json()["labels"]
    assert set(labels) == {"c2", "c3", "c4", "c5"}
    assert trainer_response.json()["label_count"] == 4

    manager_response = _import_labels(client, mh, project.id, version_id, task_version_id, "full")
    assert set(manager_response.json()["labels"]) == {f"c{i}" for i in range(6)}
    assert manager_response.json()["label_count"] == 6


def test_lineage_manifests_are_manager_only(client, db):
    project, manager, trainer = _setup_workspace(db, "leak-lineage")
    mh, th = _headers_for(manager), _headers_for(trainer)
    task_version_id = _make_task_version(client, mh, project.id)
    version_id = _upload_dataset(client, mh, project.id, "U")
    _import_labels(client, mh, project.id, version_id, task_version_id, "gold")
    package = next(
        p for p in _packages(client, mh, project.id) if p["package_kind"] == "label_set"
    )
    artifact_id = package["lineage_artifact_id"]

    as_trainer = client.get(f"/api/lineage/artifacts/{artifact_id}/graph", headers=th)
    assert as_trainer.status_code == 200, as_trainer.text
    assert as_trainer.json()["artifacts"]
    assert all(item["manifest"] is None for item in as_trainer.json()["artifacts"])

    as_manager = client.get(f"/api/lineage/artifacts/{artifact_id}/graph", headers=mh)
    assert as_manager.status_code == 200, as_manager.text
    assert all(isinstance(item["manifest"], dict) for item in as_manager.json()["artifacts"])
