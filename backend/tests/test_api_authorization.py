from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class AuthHeaders:
    member_a: dict[str, str]
    owner_a: dict[str, str]
    owner_b: dict[str, str]
    superuser: dict[str, str]


@dataclass(frozen=True)
class TenantResources:
    workspace_a_id: int
    workspace_b_id: int
    project_a_id: int
    project_b_id: int
    document_a_id: int
    document_b_id: int
    guideline_a_id: int
    annotation_a_id: int
    annotation_b_id: int
    task_a_id: int


def _make_user(db, username: str, *, is_superuser: bool = False):
    from al_medlit.auth import service as auth_service
    from al_medlit.auth.schemas import UserCreate

    user = auth_service.register_user(db, UserCreate(username=username, password="pw"))
    user.is_superuser = is_superuser
    db.flush()
    return user


def _headers_for(user) -> dict[str, str]:
    from al_medlit.auth.security import create_access_token

    return {"Authorization": f"Bearer {create_access_token(str(user.id))}"}


def _create_tenant_fixture(db) -> tuple[AuthHeaders, TenantResources]:
    from al_medlit.annotation import service as annotation_service
    from al_medlit.annotation.schemas import AnnotationCreate
    from al_medlit.corpus import service as corpus_service
    from al_medlit.corpus.schemas import DocumentCreate
    from al_medlit.guideline import service as guideline_service
    from al_medlit.guideline.schemas import GuidelineVersionCreate
    from al_medlit.project import service as project_service
    from al_medlit.project.schemas import (
        ProjectCreate,
        ProjectTaskCreate,
        TaskAssignmentCreate,
    )
    from al_medlit.workspace import capability_service
    from al_medlit.workspace import service as workspace_service

    owner_a = _make_user(db, "authz-owner-a")
    member_a = _make_user(db, "authz-member-a")
    owner_b = _make_user(db, "authz-owner-b")
    superuser = _make_user(db, "authz-root", is_superuser=True)

    workspace_a = workspace_service.create_team_workspace(db, owner_a, name="Authz A")
    workspace_service.add_member(db, workspace_a.id, member_a.id, role="annotator")
    workspace_b = workspace_service.create_team_workspace(db, owner_b, name="Authz B")
    capability_service.set_capability(
        db,
        workspace_b.id,
        preset="full",
        actor_user_id=owner_b.id,
    )

    project_a = project_service.create_project(
        db,
        ProjectCreate(name="authz-project-a", workspace_id=workspace_a.id),
    )
    project_b = project_service.create_project(
        db,
        ProjectCreate(name="authz-project-b", workspace_id=workspace_b.id),
    )
    document_a = corpus_service.create_document(
        db,
        DocumentCreate(project_id=project_a.id, title="A", text="Alpha beta."),
    )
    document_b = corpus_service.create_document(
        db,
        DocumentCreate(project_id=project_b.id, title="B", text="Gamma delta."),
    )
    guideline_a = guideline_service.create_guideline_version(
        db,
        GuidelineVersionCreate(project_id=project_a.id, markdown="Use labels."),
    )
    annotation_a = annotation_service.create_annotation(
        db,
        AnnotationCreate(
            project_id=project_a.id,
            document_id=document_a.id,
            annotation_type="entity",
            label="Condition",
            start_offset=0,
            end_offset=5,
            text_span="Alpha",
            annotator_user_id=member_a.id,
            annotator_id="authz-member-a",
            guideline_version_id=guideline_a.id,
        ),
    )
    annotation_b = annotation_service.create_annotation(
        db,
        AnnotationCreate(
            project_id=project_b.id,
            document_id=document_b.id,
            annotation_type="entity",
            label="Condition",
            start_offset=0,
            end_offset=5,
            text_span="Gamma",
            annotator_user_id=owner_b.id,
            annotator_id="authz-owner-b",
        ),
    )
    task_a = project_service.create_project_task(
        db,
        project_a.id,
        ProjectTaskCreate(annotation_type="entity", labels=[]),
    )
    project_service.create_task_assignment(
        db,
        project_a.id,
        TaskAssignmentCreate(
            task_id=task_a.id,
            document_id=document_a.id,
            assignee_user_id=member_a.id,
        ),
        assigned_by_user=owner_a,
    )
    db.commit()

    headers = AuthHeaders(
        member_a=_headers_for(member_a),
        owner_a=_headers_for(owner_a),
        owner_b=_headers_for(owner_b),
        superuser=_headers_for(superuser),
    )
    resources = TenantResources(
        workspace_a_id=workspace_a.id,
        workspace_b_id=workspace_b.id,
        project_a_id=project_a.id,
        project_b_id=project_b.id,
        document_a_id=document_a.id,
        document_b_id=document_b.id,
        guideline_a_id=guideline_a.id,
        annotation_a_id=annotation_a.id,
        annotation_b_id=annotation_b.id,
        task_a_id=task_a.id,
    )
    return headers, resources


def test_global_auth_guard_blocks_protected_routes(client, monkeypatch):
    from al_medlit.core.config import settings

    monkeypatch.setattr(settings, "allow_self_registration", True)
    missing = client.get("/api/projects", headers={"Authorization": ""})
    assert missing.status_code == 401

    invalid = client.get("/api/projects", headers={"Authorization": "Bearer bad-token"})
    assert invalid.status_code == 401

    health = client.get("/health")
    assert health.status_code == 200

    register = client.post(
        "/api/auth/register",
        json={"username": "authn-newbie", "password": "strong-password"},
    )
    assert register.status_code == 200

    login = client.post(
        "/api/auth/login",
        json={"username": "authn-newbie", "password": "strong-password"},
    )
    assert login.status_code == 200

    csrf_token = client._client.cookies.get("al_medlit_csrf")
    logout = client.post(
        "/api/auth/logout",
        headers={"Authorization": "", "X-CSRF-Token": csrf_token},
    )
    assert logout.status_code == 200

    assert client.get("/api/documents", headers={"Authorization": ""}).status_code == 401
    assert (
        client.get(
            "/api/guidelines",
            params={"project_id": 1},
            headers={"Authorization": ""},
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/api/annotations",
            json={},
            headers={"Authorization": ""},
        ).status_code
        == 401
    )


@pytest.mark.parametrize(
    ("role", "expected_status"),
    [("annotator", 403), ("trainer", 403), ("manager", 200), ("admin", 200)],
)
def test_create_document_requires_manager_role(client, db, role, expected_status):
    from al_medlit.corpus.models import Document, DocumentStructureVersion
    from al_medlit.project import service as project_service
    from al_medlit.project.schemas import ProjectCreate
    from al_medlit.workspace import service as workspace_service

    owner = _make_user(db, "document-owner")
    member = _make_user(db, "document-member")
    workspace = workspace_service.create_team_workspace(db, owner, name="Documents")
    workspace_service.add_member(db, workspace.id, member.id, role=role)
    project = project_service.create_project(
        db,
        ProjectCreate(name="documents", workspace_id=workspace.id),
    )
    db.commit()
    payload = {
        "project_id": project.id,
        "external_id": "11111",
        "title": "Unverified article",
        "text": "Unverified article text.",
        "source": "pubmed",
    }

    response = client.post("/api/documents", json=payload, headers=_headers_for(member))

    assert response.status_code == expected_status
    documents = db.query(Document).filter(Document.project_id == project.id).all()
    if expected_status == 403:
        assert response.json()["detail"] == "Insufficient workspace role"
        assert documents == []
        assert db.query(DocumentStructureVersion).count() == 0
    else:
        assert len(documents) == 1
        assert response.json()["id"] == documents[0].id
        assert response.json()["external_id"] == payload["external_id"]
        assert documents[0].text == payload["text"]
        assert documents[0].active_structure_version_id is not None


def test_cross_tenant_resource_access_is_forbidden_and_lists_are_scoped(client, db):
    headers, resources = _create_tenant_fixture(db)

    assert (
        client.get(
            f"/api/projects/{resources.project_a_id}",
            headers=headers.member_a,
        ).status_code
        == 403
    )
    assert (
        client.get(
            f"/api/projects/{resources.project_b_id}",
            headers=headers.member_a,
        ).status_code
        == 403
    )
    assert (
        client.get(
            f"/api/projects/{resources.project_b_id}",
            headers=headers.superuser,
        ).status_code
        == 200
    )

    assert (
        client.get(
            f"/api/documents/{resources.document_a_id}",
            headers=headers.member_a,
        ).status_code
        == 200
    )
    assert (
        client.get(
            f"/api/documents/{resources.document_b_id}",
            headers=headers.member_a,
        ).status_code
        == 403
    )
    assert (
        client.get(
            "/api/guidelines",
            params={"project_id": resources.project_b_id},
            headers=headers.member_a,
        ).status_code
        == 403
    )
    assert (
        client.get(
            f"/api/annotations/{resources.annotation_b_id}",
            headers=headers.member_a,
        ).status_code
        == 403
    )
    assert (
        client.get(
            f"/api/projects/{resources.project_b_id}/iaa",
            params={"annotation_type": "entity"},
            headers=headers.member_a,
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/api/projects/{resources.project_b_id}/import/pubmed/preview",
            json={"pmids": ["11111"]},
            headers=headers.member_a,
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/api/projects/{resources.project_b_id}/import/pubmed",
            json={"pmids": ["11111"], "include_abstract_only": True},
            headers=headers.member_a,
        ).status_code
        == 403
    )
    assert (
        client.get(
            "/api/co-learning/error-guideline/patterns",
            params={"project_id": resources.project_b_id},
            headers=headers.member_a,
        ).status_code
        == 403
    )

    projects = client.get("/api/projects", headers=headers.member_a)
    assert projects.status_code == 403
    my_work_projects = client.get(
        "/api/projects/my-work",
        params={"workspace_id": resources.workspace_a_id},
        headers=headers.member_a,
    )
    assert my_work_projects.status_code == 200
    assert [project["id"] for project in my_work_projects.json()] == [
        resources.project_a_id
    ]
    assert my_work_projects.json()[0]["settings"] == {}

    documents = client.get("/api/documents", headers=headers.member_a).json()
    assert [document["id"] for document in documents] == [resources.document_a_id]

    annotations = client.get("/api/annotations", headers=headers.member_a).json()
    assert [annotation["id"] for annotation in annotations] == [resources.annotation_a_id]


def test_project_management_mutations_require_manager_role(client, db):
    headers, resources = _create_tenant_fixture(db)

    create_project = client.post(
        "/api/projects",
        json={"name": "authz-member-created", "workspace_id": resources.workspace_a_id},
        headers=headers.member_a,
    )
    assert create_project.status_code == 403

    update_project = client.patch(
        f"/api/projects/{resources.project_a_id}",
        json={"description": "member cannot update"},
        headers=headers.member_a,
    )
    assert update_project.status_code == 403

    create_task = client.post(
        f"/api/projects/{resources.project_a_id}/tasks",
        json={"annotation_type": "sentence_label", "labels": []},
        headers=headers.member_a,
    )
    assert create_task.status_code == 403

    create_assignment = client.post(
        f"/api/projects/{resources.project_a_id}/assignments",
        json={
            "task_id": resources.task_a_id,
            "document_id": resources.document_a_id,
            "annotator_id": "authz-member-a",
        },
        headers=headers.member_a,
    )
    assert create_assignment.status_code == 403

    create_guideline = client.post(
        "/api/guidelines",
        json={
            "project_id": resources.project_a_id,
            "version_label": "unauthorized",
            "markdown": "An annotator must not activate project policy.",
        },
        headers=headers.member_a,
    )
    assert create_guideline.status_code == 403

    owner_guideline = client.post(
        "/api/guidelines",
        json={
            "project_id": resources.project_a_id,
            "version_label": "owner-authored",
            "markdown": "Manager-controlled policy.",
            "author_id": "forged-author",
        },
        headers=headers.owner_a,
    )
    assert owner_guideline.status_code == 200, owner_guideline.text
    assert owner_guideline.json()["author_id"] == "authz-owner-a"

    allowed_annotation = client.post(
        "/api/annotations",
        json={
            "project_id": resources.project_a_id,
            "document_id": resources.document_a_id,
            "annotation_type": "entity",
            "label": "Condition",
            "start_offset": 6,
            "end_offset": 10,
            "text_span": "beta",
        },
        headers=headers.member_a,
    )
    assert allowed_annotation.status_code == 200

    allowed_update = client.patch(
        f"/api/projects/{resources.project_a_id}",
        json={"description": "owner can update"},
        headers=headers.owner_a,
    )
    assert allowed_update.status_code == 200


def test_ssh_slurm_compute_profile_requires_superuser_and_validates_config(
    client, db, tmp_path, monkeypatch
):
    from al_medlit.core.config import settings
    from al_medlit.workspace import service as workspace_service

    headers, resources = _create_tenant_fixture(db)
    manager_b = _make_user(db, "authz-manager-b")
    workspace_service.add_member(db, resources.workspace_b_id, manager_b.id, role="manager")
    db.commit()
    manager_b_headers = _headers_for(manager_b)

    monkeypatch.setattr(settings, "deployment_profile", "lab")

    ssh_root = tmp_path / "ssh_config"
    ssh_root.mkdir()
    known_hosts = ssh_root / "known_hosts"
    known_hosts.write_text("cluster.example.org ssh-ed25519 AAAA\n", encoding="utf-8")
    identity_file = ssh_root / "id_ed25519"
    identity_file.write_text("private-key-placeholder\n", encoding="utf-8")
    symlink_known_hosts = ssh_root / "known_hosts_link"
    symlink_known_hosts.symlink_to(known_hosts)
    outside_identity = tmp_path / "outside_id_ed25519"
    outside_identity.write_text("outside-key\n", encoding="utf-8")

    monkeypatch.setattr(settings, "ssh_config_root", str(ssh_root))

    valid_slurm_config = {
        "host": "cluster.example.org",
        "username": "researcher",
        "known_hosts_file": str(known_hosts),
        "ssh_identity_file": str(identity_file),
        "remote_root": "/scratch/al-medlit",
        "resources": {"account": "project-1", "partition": "gpu"},
        "apptainer_image": "/images/al-medlit.sif",
        "apptainer_module": "apptainer/1.3",
    }

    url = f"/api/projects/{resources.project_b_id}/inference/compute-profiles"

    # Non-superuser manager and workspace admin are rejected for ssh_slurm profiles.
    manager_resp = client.post(
        url,
        json={"name": "slurm-mgr", "backend": "ssh_slurm", "config": valid_slurm_config},
        headers=manager_b_headers,
    )
    assert manager_resp.status_code == 403

    owner_resp = client.post(
        url,
        json={"name": "slurm-owner", "backend": "ssh_slurm", "config": valid_slurm_config},
        headers=headers.owner_b,
    )
    assert owner_resp.status_code == 403

    # Non-superuser manager can still register local inference compute profiles.
    local_resp = client.post(
        url,
        json={"name": "local-mgr", "backend": "local", "config": {}},
        headers=manager_b_headers,
    )
    assert local_resp.status_code == 200, local_resp.text

    # Active superuser succeeds when ssh_config_root and profile config are valid.
    superuser_resp = client.post(
        url,
        json={"name": "slurm-root", "backend": "ssh_slurm", "config": valid_slurm_config},
        headers=headers.superuser,
    )
    assert superuser_resp.status_code == 200, superuser_resp.text
    assert superuser_resp.json()["backend"] == "ssh_slurm"

    # Invalid Slurm / injection / path-containment payloads fail at API creation with 422.
    invalid_configs = [
        {**valid_slurm_config, "module_prelude": ["; id"]},
        {**valid_slurm_config, "resources": {"account": "test", "memory": "32G --prolog=/evil"}},
        {**valid_slurm_config, "resources": {"account": "test", "gres": "gpu:1 --epilog=/evil"}},
        {**valid_slurm_config, "apptainer_args": ["--bind", "/:/host"]},
        {**valid_slurm_config, "username": "-oProxyCommand=id"},
        {**valid_slurm_config, "remote_root": "/remote/../etc"},
        {**valid_slurm_config, "known_hosts_file": "/dev/null"},
        {**valid_slurm_config, "known_hosts_file": str(symlink_known_hosts)},
        {**valid_slurm_config, "known_hosts_file": str(ssh_root / "missing_known_hosts")},
        {**valid_slurm_config, "ssh_identity_file": str(outside_identity)},
    ]
    for idx, bad_config in enumerate(invalid_configs):
        resp = client.post(
            url,
            json={"name": f"slurm-bad-{idx}", "backend": "ssh_slurm", "config": bad_config},
            headers=headers.superuser,
        )
        assert resp.status_code == 422, f"Expected 422 for payload {idx}: {resp.text}"

    # Unset AL_MEDLIT_SSH_CONFIG_ROOT also rejects ssh_slurm API creation,
    # while non-superusers still receive 403 before config validation.
    monkeypatch.setattr(settings, "ssh_config_root", "")
    unset_root_resp = client.post(
        url,
        json={"name": "slurm-no-root", "backend": "ssh_slurm", "config": valid_slurm_config},
        headers=headers.superuser,
    )
    assert unset_root_resp.status_code == 422

    unset_root_mgr = client.post(
        url,
        json={"name": "slurm-mgr-no-root", "backend": "ssh_slurm", "config": valid_slurm_config},
        headers=manager_b_headers,
    )
    assert unset_root_mgr.status_code == 403


def test_create_project_without_workspace_id_requires_system_default_membership(client, db):
    from al_medlit.project.models import Project
    from al_medlit.workspace import service as workspace_service
    from al_medlit.workspace.models import Workspace

    user_a = _make_user(db, "default-hijack-user-a")
    user_b = _make_user(db, "default-hijack-user-b")
    superuser = _make_user(db, "default-hijack-root", is_superuser=True)

    user_a_default = workspace_service.create_team_workspace(db, user_a, "Default")
    db.commit()

    user_a_headers = _headers_for(user_a)
    user_b_headers = _headers_for(user_b)
    superuser_headers = _headers_for(superuser)

    # Non-superuser admin of a user-created "Default" workspace must get 403,
    # must not create a system Default workspace, and must not write into user A's "Default".
    hijack_resp = client.post(
        "/api/projects",
        json={"name": "hijack-null-ws", "workspace_id": None},
        headers=user_a_headers,
    )
    assert hijack_resp.status_code == 403, hijack_resp.text

    omitted_resp = client.post(
        "/api/projects",
        json={"name": "hijack-omitted-ws"},
        headers=user_b_headers,
    )
    assert omitted_resp.status_code == 403, omitted_resp.text

    db.expire_all()
    assert (
        db.query(Workspace)
        .filter(
            Workspace.name == "Default",
            Workspace.kind == "team",
            Workspace.created_by.is_(None),
        )
        .first()
        is None
    )
    assert (
        db.query(Project)
        .filter(Project.name.in_(["hijack-null-ws", "hijack-omitted-ws"]))
        .all()
        == []
    )
    assert db.query(Project).filter(Project.workspace_id == user_a_default.id).all() == []

    # Superuser creating a project without workspace_id provisions the system Default workspace.
    root_resp = client.post(
        "/api/projects",
        json={"name": "root-system-default-project", "workspace_id": None},
        headers=superuser_headers,
    )
    assert root_resp.status_code == 200, root_resp.text
    system_default_id = root_resp.json()["workspace_id"]
    assert system_default_id != user_a_default.id

    # Once system Default exists, non-members and non-manager members still get 403.
    non_member_resp = client.post(
        "/api/projects",
        json={"name": "non-member-after-system-default", "workspace_id": None},
        headers=user_a_headers,
    )
    assert non_member_resp.status_code == 403, non_member_resp.text

    workspace_service.add_member(db, system_default_id, user_b.id, role="trainer")
    db.commit()
    trainer_resp = client.post(
        "/api/projects",
        json={"name": "trainer-after-system-default", "workspace_id": None},
        headers=user_b_headers,
    )
    assert trainer_resp.status_code == 403, trainer_resp.text

    db.expire_all()
    assert (
        db.query(Project)
        .filter(
            Project.name.in_(
                ["non-member-after-system-default", "trainer-after-system-default"]
            )
        )
        .all()
        == []
    )


def test_trainer_dataset_items_and_versions_hide_holdouts_and_imported_labels(client, db):
    import hashlib

    from al_medlit.project import service as project_service
    from al_medlit.project.schemas import ProjectCreate
    from al_medlit.workflow import models
    from al_medlit.workflow.services.common import _canonical_hash
    from al_medlit.workspace import capability_service
    from al_medlit.workspace import service as workspace_service

    manager = _make_user(db, "dataset-leak-manager")
    trainer = _make_user(db, "dataset-leak-trainer")
    annotator = _make_user(db, "dataset-leak-annotator")
    workspace = workspace_service.create_team_workspace(db, manager, name="Dataset Leak WS")
    capability_service.set_capability(
        db,
        workspace.id,
        preset="full",
        actor_user_id=manager.id,
    )
    workspace_service.add_member(db, workspace.id, trainer.id, role="trainer")
    workspace_service.add_member(db, workspace.id, annotator.id, role="annotator")
    project = project_service.create_project(
        db,
        ProjectCreate(name="dataset-leak-project", workspace_id=workspace.id),
    )
    db.commit()

    manager_headers = _headers_for(manager)
    trainer_headers = _headers_for(trainer)
    annotator_headers = _headers_for(annotator)

    task_def = client.post(
        "/api/tasks",
        json={"project_id": project.id, "key": "cls-leak", "name": "Classify"},
        headers=manager_headers,
    )
    assert task_def.status_code == 201, task_def.text
    task_ver = client.post(
        "/api/tasks/versions",
        json={
            "project_id": project.id,
            "task_definition_id": task_def.json()["id"],
            "task_kind": "classification",
            "input_schema": {
                "type": "object",
                "required": ["text"],
                "properties": {"text": {"type": "string", "minLength": 1}},
                "additionalProperties": False,
            },
            "output_schema": {"type": "string", "enum": ["yes", "no"]},
        },
        headers=manager_headers,
    )
    assert task_ver.status_code == 201, task_ver.text
    task_id = task_ver.json()["id"]

    # 1. Uploaded CSV with label column used to prepare a training dataset.
    csv_ds = client.post(
        "/api/datasets",
        json={"project_id": project.id, "name": "Uploaded CSV", "source_type": "upload"},
        headers=manager_headers,
    ).json()
    csv_bytes = (
        b"id,text,label\n"
        b"c0,Paper zero,yes\n"
        b"c1,Paper one,no\n"
        b"c2,Paper two,yes\n"
        b"c3,Paper three,no\n"
        b"c4,Paper four,yes\n"
    )
    csv_ver = client.post(
        f"/api/projects/{project.id}/datasets/{csv_ds['id']}/versions/upload",
        data={"source_format": "csv", "stable_key_field": "id"},
        files={"file": ("papers.csv", csv_bytes, "text/csv")},
        headers=manager_headers,
    )
    assert csv_ver.status_code == 201, csv_ver.text
    csv_ver_id = csv_ver.json()["id"]

    prep = client.post(
        f"/api/projects/{project.id}/training-datasets/prepare",
        json={
            "name": "Prepared leakage check",
            "task_version_id": task_id,
            "sources": [{"dataset_version_id": csv_ver_id, "label_field": "label"}],
            "seed": 7,
            "idempotency_key": "prep-leak-check",
        },
        headers=manager_headers,
    )
    assert prep.status_code == 201, prep.text
    prepared_ver_id = prep.json()["training_dataset_version"]["dataset_version_id"]
    prepared_ds_id = db.get(models.DatasetVersion, prepared_ver_id).dataset_id
    split_id = prep.json()["training_dataset_version"]["split_map_id"]
    split_assignments = db.get(models.SplitMap, split_id).assignments
    prepared_test_keys = {k for k, v in split_assignments.items() if v == "test"}
    assert prepared_test_keys

    # Annotator cannot read dataset items at all.
    assert (
        client.get(
            "/api/datasets/items",
            params={"project_id": project.id, "dataset_version_id": prepared_ver_id},
            headers=annotator_headers,
        ).status_code
        == 403
    )

    # Prepared dataset: manager gets all items including test; trainer gets only non-test items.
    mgr_prepared_items = client.get(
        "/api/datasets/items",
        params={"project_id": project.id, "dataset_version_id": prepared_ver_id},
        headers=manager_headers,
    )
    assert mgr_prepared_items.status_code == 200
    assert {item["stable_key"] for item in mgr_prepared_items.json()} == set(split_assignments)

    trn_prepared_items = client.get(
        "/api/datasets/items",
        params={"project_id": project.id, "dataset_version_id": prepared_ver_id},
        headers=trainer_headers,
    )
    assert trn_prepared_items.status_code == 200
    trn_prepared_keys = {item["stable_key"] for item in trn_prepared_items.json()}
    assert trn_prepared_keys == set(split_assignments) - prepared_test_keys
    assert not (trn_prepared_keys & prepared_test_keys)

    # Prepared dataset versions: trainer provenance["items"] omits protected entries; ORM intact.
    mgr_versions = client.get(
        "/api/datasets/versions",
        params={"project_id": project.id, "dataset_id": prepared_ds_id},
        headers=manager_headers,
    )
    assert mgr_versions.status_code == 200
    assert set(mgr_versions.json()[0]["provenance"]["items"]) == set(split_assignments)

    trn_versions = client.get(
        "/api/datasets/versions",
        params={"project_id": project.id, "dataset_id": prepared_ds_id},
        headers=trainer_headers,
    )
    assert trn_versions.status_code == 200
    redacted_prov_items = trn_versions.json()[0]["provenance"]["items"]
    assert set(redacted_prov_items) == set(split_assignments) - prepared_test_keys
    assert not (set(redacted_prov_items) & prepared_test_keys)
    # Verify attached ORM provenance was not mutated.
    orm_prepared_ver = db.get(models.DatasetVersion, prepared_ver_id)
    assert set(orm_prepared_ver.provenance["items"]) == set(split_assignments)
    db.commit()

    # Uploaded CSV source: manager sees all rows and "label"; trainer has both hidden.
    prepared_orm = db.get(models.DatasetVersion, prepared_ver_id)
    source_test_keys = {
        origin["stable_key"]
        for key in prepared_test_keys
        for origin in prepared_orm.provenance["items"][key]["origins"]
        if origin["dataset_version_id"] == csv_ver_id
    }
    assert source_test_keys

    mgr_csv_items = client.get(
        "/api/datasets/items",
        params={"project_id": project.id, "dataset_version_id": csv_ver_id},
        headers=manager_headers,
    )
    assert mgr_csv_items.status_code == 200
    assert {item["stable_key"] for item in mgr_csv_items.json()} == {"c0", "c1", "c2", "c3", "c4"}
    assert all("label" in item["payload"] for item in mgr_csv_items.json())

    trn_csv_items = client.get(
        "/api/datasets/items",
        params={"project_id": project.id, "dataset_version_id": csv_ver_id},
        headers=trainer_headers,
    )
    assert trn_csv_items.status_code == 200
    assert {item["stable_key"] for item in trn_csv_items.json()} == (
        {"c0", "c1", "c2", "c3", "c4"} - source_test_keys
    )
    assert all("label" not in item["payload"] for item in trn_csv_items.json())
    assert all("text" in item["payload"] for item in trn_csv_items.json())
    # Verify ORM DatasetItem.payload was not mutated.
    for row in db.query(models.DatasetItem).filter_by(dataset_version_id=csv_ver_id).all():
        assert "label" in row.payload

    # 2. DatasetVersion with provenance["label_field"] and explicit SplitMap.
    prov_ds = client.post(
        "/api/datasets",
        json={"project_id": project.id, "name": "Labeled provenance", "source_type": "upload"},
        headers=manager_headers,
    ).json()
    prov_ver = client.post(
        "/api/datasets/versions",
        json={
            "project_id": project.id,
            "dataset_id": prov_ds["id"],
            "source_revision": "prov-1",
            "source_format": "jsonl",
            "provenance": {"ingestion": "direct_upload", "label_field": "gold_label"},
            "items": [
                {"stable_key": "p1", "payload": {"text": "Alpha", "gold_label": "yes"}},
                {"stable_key": "p2", "payload": {"text": "Beta", "gold_label": "no"}},
            ],
        },
        headers=manager_headers,
    ).json()
    assert (
        client.post(
            "/api/datasets/split-maps",
            json={
                "project_id": project.id,
                "dataset_version_id": prov_ver["id"],
                "name": "prov-split",
                "strategy": "manual",
                "assignments": {"p1": "train", "p2": "test"},
                "protected_splits": ["test"],
            },
            headers=manager_headers,
        ).status_code
        == 201
    )
    trn_prov_items = client.get(
        "/api/datasets/items",
        params={"project_id": project.id, "dataset_version_id": prov_ver["id"]},
        headers=trainer_headers,
    )
    assert trn_prov_items.status_code == 200
    mgr_p1 = next(
        item
        for item in client.get(
            "/api/datasets/items",
            params={"project_id": project.id, "dataset_version_id": prov_ver["id"]},
            headers=manager_headers,
        ).json()
        if item["stable_key"] == "p1"
    )
    assert trn_prov_items.json() == [
        {
            **mgr_p1,
            "payload": {"text": "Alpha"},
            "content_hash": _canonical_hash({"text": "Alpha"}),
        }
    ]
    assert trn_prov_items.json()[0]["content_hash"] != mgr_p1["content_hash"]
    assert "gold_label" not in trn_prov_items.json()[0]["payload"]

    # 3. Public registry snapshot with imported-field LabelSetVersion (without preparation).
    reg_ds = client.post(
        "/api/datasets",
        json={"project_id": project.id, "name": "Registry", "source_type": "public_registry"},
        headers=manager_headers,
    ).json()
    snapshot_bytes = (
        b'{"id":"r1","text":"First","verdict":"yes"}\n'
        b'{"id":"r2","text":"Second","verdict":"no"}\n'
    )
    reg_ver = client.post(
        f"/api/projects/{project.id}/datasets/{reg_ds['id']}/versions/public-registry-snapshot",
        data={
            "registry_dataset_id": "owner/corpus",
            "exact_revision": "a" * 40,
            "source_format": "jsonl",
            "stable_key_field": "id",
            "expected_content_sha256": hashlib.sha256(snapshot_bytes).hexdigest(),
        },
        files={"file": ("reg.jsonl", snapshot_bytes, "application/x-ndjson")},
        headers=manager_headers,
    )
    assert reg_ver.status_code == 201, reg_ver.text
    reg_ver_id = reg_ver.json()["id"]
    assert (
        client.post(
            "/api/datasets/label-sets/imported-field",
            json={
                "project_id": project.id,
                "dataset_version_id": reg_ver_id,
                "task_version_id": task_id,
                "name": "Imported verdicts",
                "label_field": "verdict",
            },
            headers=manager_headers,
        ).status_code
        == 201
    )
    assert (
        client.post(
            "/api/datasets/split-maps",
            json={
                "project_id": project.id,
                "dataset_version_id": reg_ver_id,
                "name": "reg-split",
                "strategy": "manual",
                "assignments": {"r1": "pool", "r2": "test"},
                "protected_splits": ["test"],
            },
            headers=manager_headers,
        ).status_code
        == 201
    )
    trn_reg_items = client.get(
        "/api/datasets/items",
        params={"project_id": project.id, "dataset_version_id": reg_ver_id},
        headers=trainer_headers,
    )
    assert trn_reg_items.status_code == 200
    assert [item["stable_key"] for item in trn_reg_items.json()] == ["r1"]
    assert trn_reg_items.json()[0]["payload"] == {"id": "r1", "text": "First"}


def test_dataset_items_pagination_and_bounds(client, db):
    from al_medlit.project import service as project_service
    from al_medlit.project.schemas import ProjectCreate
    from al_medlit.workspace import capability_service
    from al_medlit.workspace import service as workspace_service

    manager = _make_user(db, "page-manager")
    trainer = _make_user(db, "page-trainer")
    workspace = workspace_service.create_team_workspace(db, manager, name="Pagination WS")
    capability_service.set_capability(
        db,
        workspace.id,
        preset="full",
        actor_user_id=manager.id,
    )
    workspace_service.add_member(db, workspace.id, trainer.id, role="trainer")
    project = project_service.create_project(
        db,
        ProjectCreate(name="pagination-project", workspace_id=workspace.id),
    )
    db.commit()

    manager_headers = _headers_for(manager)
    trainer_headers = _headers_for(trainer)

    ds = client.post(
        "/api/datasets",
        json={"project_id": project.id, "name": "Paged", "source_type": "upload"},
        headers=manager_headers,
    ).json()
    ver = client.post(
        "/api/datasets/versions",
        json={
            "project_id": project.id,
            "dataset_id": ds["id"],
            "source_revision": "page-1",
            "source_format": "jsonl",
            "items": [
                {"stable_key": f"k{i}", "payload": {"text": f"doc {i}"}} for i in range(5)
            ],
        },
        headers=manager_headers,
    ).json()
    assert (
        client.post(
            "/api/datasets/split-maps",
            json={
                "project_id": project.id,
                "dataset_version_id": ver["id"],
                "name": "page-split",
                "strategy": "manual",
                "assignments": {
                    "k0": "test",
                    "k1": "pool",
                    "k2": "test",
                    "k3": "pool",
                    "k4": "pool",
                },
                "protected_splits": ["test"],
            },
            headers=manager_headers,
        ).status_code
        == 201
    )

    mgr_page = client.get(
        "/api/datasets/items",
        params={"project_id": project.id, "dataset_version_id": ver["id"], "limit": 2, "offset": 1},
        headers=manager_headers,
    )
    assert mgr_page.status_code == 200
    assert [item["stable_key"] for item in mgr_page.json()] == ["k1", "k2"]

    trn_page_1 = client.get(
        "/api/datasets/items",
        params={"project_id": project.id, "dataset_version_id": ver["id"], "limit": 2, "offset": 0},
        headers=trainer_headers,
    )
    assert trn_page_1.status_code == 200
    assert [item["stable_key"] for item in trn_page_1.json()] == ["k1", "k3"]

    trn_page_2 = client.get(
        "/api/datasets/items",
        params={"project_id": project.id, "dataset_version_id": ver["id"], "limit": 2, "offset": 2},
        headers=trainer_headers,
    )
    assert trn_page_2.status_code == 200
    assert [item["stable_key"] for item in trn_page_2.json()] == ["k4"]

    for bad_params in ({"limit": 0}, {"limit": 2001}, {"offset": -1}):
        bad = client.get(
            "/api/datasets/items",
            params={"project_id": project.id, "dataset_version_id": ver["id"], **bad_params},
            headers=trainer_headers,
        )
        assert bad.status_code == 422


def test_feedback_set_enforces_role_and_run_state_guards(client, db):
    from al_medlit.project import service as project_service
    from al_medlit.project.schemas import ProjectCreate
    from al_medlit.workflow import models, schemas, service
    from al_medlit.workspace import capability_service
    from al_medlit.workspace import service as workspace_service

    manager = _make_user(db, "fb-guard-manager")
    trainer = _make_user(db, "fb-guard-trainer")
    workspace = workspace_service.create_team_workspace(db, manager, name="FB Guard WS")
    capability_service.set_capability(
        db,
        workspace.id,
        preset="full",
        actor_user_id=manager.id,
    )
    workspace_service.add_member(db, workspace.id, trainer.id, role="trainer")
    project = project_service.create_project(
        db,
        ProjectCreate(name="fb-guard-project", workspace_id=workspace.id),
    )
    db.commit()

    manager_headers = _headers_for(manager)
    trainer_headers = _headers_for(trainer)

    task_def = client.post(
        "/api/tasks",
        json={"project_id": project.id, "key": "fb-guard", "name": "Classify"},
        headers=manager_headers,
    ).json()
    task_ver = client.post(
        "/api/tasks/versions",
        json={
            "project_id": project.id,
            "task_definition_id": task_def["id"],
            "task_kind": "classification",
            "input_schema": {
                "type": "object",
                "required": ["text"],
                "properties": {"text": {"type": "string", "minLength": 1}},
                "additionalProperties": False,
            },
            "output_schema": {"type": "string", "enum": ["yes", "no"]},
        },
        headers=manager_headers,
    ).json()
    dataset = client.post(
        "/api/datasets",
        json={"project_id": project.id, "name": "FB Guard DS", "source_type": "upload"},
        headers=manager_headers,
    ).json()
    dataset_ver = client.post(
        "/api/datasets/versions",
        json={
            "project_id": project.id,
            "dataset_id": dataset["id"],
            "source_revision": "fb-guard-1",
            "source_format": "jsonl",
            "items": [{"stable_key": "k1", "payload": {"text": "Alpha"}}],
        },
        headers=manager_headers,
    ).json()
    item_id = client.get(
        "/api/datasets/items",
        params={"project_id": project.id, "dataset_version_id": dataset_ver["id"]},
        headers=manager_headers,
    ).json()[0]["id"]

    candidate_payload = [{"dataset_item_id": item_id, "output": "yes", "score": 0.9}]

    # (a) Trainer receives 403 calling POST /api/feedback-runs/sets for an external_llm run.
    llm_run_resp = client.post(
        "/api/feedback-runs",
        json={
            "project_id": project.id,
            "dataset_version_id": dataset_ver["id"],
            "task_version_id": task_ver["id"],
            "producer_type": "external_llm",
            "provider": "approved-local",
            "external_model_id": "reviewer",
            "exact_revision": "r1",
            "prompt_template_hash": "a" * 64,
            "configuration": {"temperature": 0},
            "data_egress_policy": {"mode": "local_only"},
        },
        headers=manager_headers,
    )
    assert llm_run_resp.status_code == 201, llm_run_resp.text
    llm_run_id = llm_run_resp.json()["id"]

    trainer_llm_set = client.post(
        "/api/feedback-runs/sets",
        json={
            "project_id": project.id,
            "feedback_run_id": llm_run_id,
            "candidates": candidate_payload,
        },
        headers=trainer_headers,
    )
    assert trainer_llm_set.status_code == 403, trainer_llm_set.text
    db.expire_all()
    assert db.get(models.FeedbackRun, llm_run_id).status == "planned"
    assert db.get(models.FeedbackRun, llm_run_id).output_feedback_set_version_id is None

    # Manager succeeds on the planned external_llm run.
    manager_llm_set = client.post(
        "/api/feedback-runs/sets",
        json={
            "project_id": project.id,
            "feedback_run_id": llm_run_id,
            "candidates": candidate_payload,
        },
        headers=manager_headers,
    )
    assert manager_llm_set.status_code == 201, manager_llm_set.text
    original_set_id = manager_llm_set.json()["id"]

    # (c-1) Posting a second feedback set for an already "completed" run is rejected with 409
    # without mutating output_feedback_set_version_id.
    second_set = client.post(
        "/api/feedback-runs/sets",
        json={
            "project_id": project.id,
            "feedback_run_id": llm_run_id,
            "candidates": [{"dataset_item_id": item_id, "output": "no", "score": 0.2}],
        },
        headers=manager_headers,
    )
    assert second_set.status_code == 409, second_set.text
    db.expire_all()
    assert db.get(models.FeedbackRun, llm_run_id).output_feedback_set_version_id == original_set_id
    assert (
        db.query(models.FeedbackSetVersion)
        .filter(models.FeedbackSetVersion.feedback_run_id == llm_run_id)
        .count()
        == 1
    )

    # (b) Posting a feedback set for a registered_model run is rejected with 409.
    registered_model = service.create_registered_model(
        db,
        schemas.RegisteredModelCreate(project_id=project.id, name="fb-guard-model"),
        manager,
    )
    model_version = service.create_model_version(
        db,
        schemas.ModelVersionCreate(
            project_id=project.id,
            registered_model_id=registered_model.id,
            task_version_id=task_ver["id"],
            family="linear",
            framework="scikit-learn",
            base_model={"name": "tfidf"},
            training_method="tfidf",
            recipe_key="tfidf_logistic_regression",
            recipe_version="1",
            runtime_digest="b" * 64,
            code_digest="c" * 64,
        ),
        manager,
    )
    reg_run_resp = client.post(
        "/api/feedback-runs",
        json={
            "project_id": project.id,
            "dataset_version_id": dataset_ver["id"],
            "task_version_id": task_ver["id"],
            "producer_type": "registered_model",
            "model_version_id": model_version.id,
        },
        headers=manager_headers,
    )
    assert reg_run_resp.status_code == 201, reg_run_resp.text
    reg_run_id = reg_run_resp.json()["id"]

    reg_set_resp = client.post(
        "/api/feedback-runs/sets",
        json={
            "project_id": project.id,
            "feedback_run_id": reg_run_id,
            "candidates": candidate_payload,
        },
        headers=manager_headers,
    )
    assert reg_set_resp.status_code == 409, reg_set_resp.text
    db.expire_all()
    assert db.get(models.FeedbackRun, reg_run_id).status == "planned"
    assert db.get(models.FeedbackRun, reg_run_id).output_feedback_set_version_id is None

    # (c-2) Non-planned terminal/active statuses ("failed", "cancelled", "queued", "running")
    # are rejected with 409 without mutating output_feedback_set_version_id.
    for blocked_status in ("failed", "cancelled", "queued", "running"):
        rule_run_resp = client.post(
            "/api/feedback-runs",
            json={
                "project_id": project.id,
                "dataset_version_id": dataset_ver["id"],
                "task_version_id": task_ver["id"],
                "producer_type": "rule",
            },
            headers=trainer_headers,
        )
        assert rule_run_resp.status_code == 201, rule_run_resp.text
        rule_run_id = rule_run_resp.json()["id"]
        db.query(models.FeedbackRun).filter(models.FeedbackRun.id == rule_run_id).update(
            {models.FeedbackRun.status: blocked_status}
        )
        db.commit()

        blocked_resp = client.post(
            "/api/feedback-runs/sets",
            json={
                "project_id": project.id,
                "feedback_run_id": rule_run_id,
                "candidates": candidate_payload,
            },
            headers=trainer_headers,
        )
        assert blocked_resp.status_code == 409, (blocked_status, blocked_resp.text)
        db.expire_all()
        run_after = db.get(models.FeedbackRun, rule_run_id)
        assert run_after.status == blocked_status
        assert run_after.output_feedback_set_version_id is None
