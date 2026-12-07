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


def test_co_learning_endpoints_hide_foreign_and_nonexistent_references_uniformly(client, db):
    from al_medlit.annotation.models import AnnotationCorrection
    from al_medlit.auth.models import User
    from al_medlit.co_learning.error_guideline_learning import service as co_service
    from al_medlit.co_learning.error_guideline_learning.schemas import ErrorPatternCreate
    from al_medlit.workspace import capability_service

    headers, resources = _create_tenant_fixture(db)
    owner_a = db.query(User).filter(User.username == "authz-owner-a").one()
    owner_b = db.query(User).filter(User.username == "authz-owner-b").one()
    capability_service.set_capability(
        db,
        resources.workspace_a_id,
        preset="full",
        actor_user_id=owner_a.id,
    )

    pattern_a = co_service.create_error_pattern(
        db,
        ErrorPatternCreate(
            project_id=resources.project_a_id,
            task_type="entity",
            error_type="boundary_error",
            description="Project A pattern",
        ),
    )
    pattern_b = co_service.create_error_pattern(
        db,
        ErrorPatternCreate(
            project_id=resources.project_b_id,
            task_type="entity",
            error_type="boundary_error",
            description="Project B pattern",
        ),
    )
    atom_a = co_service.draft_guideline_atom(db, pattern_a.id, manager_id=owner_a.username)
    atom_b = co_service.draft_guideline_atom(db, pattern_b.id, manager_id=owner_b.username)
    correction_a = AnnotationCorrection(
        project_id=resources.project_a_id,
        document_id=resources.document_a_id,
        original_annotation_id=resources.annotation_a_id,
        created_by_user_id=owner_a.id,
    )
    correction_b = AnnotationCorrection(
        project_id=resources.project_b_id,
        document_id=resources.document_b_id,
        original_annotation_id=resources.annotation_b_id,
        created_by_user_id=owner_b.id,
    )
    db.add_all([correction_a, correction_b])
    db.commit()

    # 1. POST /training-actions: project_id authorized first (403); child IDs scoped -> 404.
    for candidate_atom_id in (atom_b.id, 999999):
        unauth = client.post(
            "/api/co-learning/error-guideline/training-actions",
            json={
                "project_id": resources.project_b_id,
                "guideline_atom_id": candidate_atom_id,
                "action_type": "add_hard_examples",
                "target_model": "bert_ner",
            },
            headers=headers.owner_a,
        )
        assert unauth.status_code == 403, unauth.text

    foreign_pat = client.post(
        "/api/co-learning/error-guideline/training-actions",
        json={
            "project_id": resources.project_a_id,
            "error_pattern_id": pattern_b.id,
            "action_type": "add_hard_examples",
            "target_model": "bert_ner",
        },
        headers=headers.owner_a,
    )
    missing_pat = client.post(
        "/api/co-learning/error-guideline/training-actions",
        json={
            "project_id": resources.project_a_id,
            "error_pattern_id": 999999,
            "action_type": "add_hard_examples",
            "target_model": "bert_ner",
        },
        headers=headers.owner_a,
    )
    assert foreign_pat.status_code == 404, foreign_pat.text
    assert missing_pat.status_code == 404, missing_pat.text
    assert foreign_pat.json() == missing_pat.json()

    foreign_atom = client.post(
        "/api/co-learning/error-guideline/training-actions",
        json={
            "project_id": resources.project_a_id,
            "guideline_atom_id": atom_b.id,
            "action_type": "add_hard_examples",
            "target_model": "bert_ner",
        },
        headers=headers.owner_a,
    )
    missing_atom = client.post(
        "/api/co-learning/error-guideline/training-actions",
        json={
            "project_id": resources.project_a_id,
            "guideline_atom_id": 999999,
            "action_type": "add_hard_examples",
            "target_model": "bert_ner",
        },
        headers=headers.owner_a,
    )
    assert foreign_atom.status_code == 404, foreign_atom.text
    assert missing_atom.status_code == 404, missing_atom.text
    assert foreign_atom.json() == missing_atom.json()

    valid_action = client.post(
        "/api/co-learning/error-guideline/training-actions",
        json={
            "project_id": resources.project_a_id,
            "error_pattern_id": pattern_a.id,
            "guideline_atom_id": atom_a.id,
            "action_type": "add_hard_examples",
            "target_model": "bert_ner",
        },
        headers=headers.owner_a,
    )
    assert valid_action.status_code == 200, valid_action.text

    # 2. POST /micro-question-templates with project_id set: project auth first, atom scoped -> 404.
    for candidate_atom_id in (atom_b.id, 999999):
        unauth_mq = client.post(
            "/api/co-learning/error-guideline/micro-question-templates",
            json={
                "project_id": resources.project_b_id,
                "guideline_atom_id": candidate_atom_id,
                "error_type": "boundary_error",
                "question_text": "Probe?",
            },
            headers=headers.owner_a,
        )
        assert unauth_mq.status_code == 403, unauth_mq.text

    foreign_mq = client.post(
        "/api/co-learning/error-guideline/micro-question-templates",
        json={
            "project_id": resources.project_a_id,
            "guideline_atom_id": atom_b.id,
            "error_type": "boundary_error",
            "question_text": "Probe?",
        },
        headers=headers.owner_a,
    )
    missing_mq = client.post(
        "/api/co-learning/error-guideline/micro-question-templates",
        json={
            "project_id": resources.project_a_id,
            "guideline_atom_id": 999999,
            "error_type": "boundary_error",
            "question_text": "Probe?",
        },
        headers=headers.owner_a,
    )
    assert foreign_mq.status_code == 404, foreign_mq.text
    assert missing_mq.status_code == 404, missing_mq.text
    assert foreign_mq.json() == missing_mq.json()

    # 3. POST /micro-question-templates with project_id=None + guideline_atom_id: uniform 404.
    for caller in (headers.owner_a, headers.member_a):
        null_proj_foreign = client.post(
            "/api/co-learning/error-guideline/micro-question-templates",
            json={
                "project_id": None,
                "guideline_atom_id": atom_b.id,
                "error_type": "boundary_error",
                "question_text": "Probe?",
            },
            headers=caller,
        )
        null_proj_missing = client.post(
            "/api/co-learning/error-guideline/micro-question-templates",
            json={
                "project_id": None,
                "guideline_atom_id": 999999,
                "error_type": "boundary_error",
                "question_text": "Probe?",
            },
            headers=caller,
        )
        assert null_proj_foreign.status_code == 404, null_proj_foreign.text
        assert null_proj_missing.status_code == 404, null_proj_missing.text
        assert null_proj_foreign.json() == null_proj_missing.json()

    # Same-workspace non-manager still gets 403; manager succeeds and derives project_id.
    assert (
        client.post(
            "/api/co-learning/error-guideline/micro-question-templates",
            json={
                "project_id": None,
                "guideline_atom_id": atom_a.id,
                "error_type": "boundary_error",
                "question_text": "Member probe?",
            },
            headers=headers.member_a,
        ).status_code
        == 403
    )
    derived_mq = client.post(
        "/api/co-learning/error-guideline/micro-question-templates",
        json={
            "project_id": None,
            "guideline_atom_id": atom_a.id,
            "error_type": "boundary_error",
            "question_text": "Derived project?",
        },
        headers=headers.owner_a,
    )
    assert derived_mq.status_code == 200, derived_mq.text
    assert derived_mq.json()["project_id"] == resources.project_a_id

    # Global template (project_id=None, guideline_atom_id=None) requires superuser.
    assert (
        client.post(
            "/api/co-learning/error-guideline/micro-question-templates",
            json={
                "project_id": None,
                "guideline_atom_id": None,
                "error_type": "boundary_error",
                "question_text": "Global non-root?",
            },
            headers=headers.owner_a,
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/co-learning/error-guideline/micro-question-templates",
            json={
                "project_id": None,
                "guideline_atom_id": None,
                "error_type": "boundary_error",
                "question_text": "Global root?",
            },
            headers=headers.superuser,
        ).status_code
        == 200
    )

    # 4. Sibling ID-addressed endpoints in co_learning also hide foreign IDs as 404.
    for path_template, foreign_id, own_id, body in (
        (
            "/api/co-learning/error-guideline/patterns/from-correction/{id}",
            correction_b.id,
            correction_a.id,
            None,
        ),
        (
            "/api/co-learning/error-guideline/patterns/{id}/draft-guideline-atom",
            pattern_b.id,
            pattern_a.id,
            {"use_llm": False},
        ),
        (
            "/api/co-learning/error-guideline/guideline-atoms/{id}/approve",
            atom_b.id,
            atom_a.id,
            {"approved_by": "ignored"},
        ),
    ):
        foreign_resp = client.post(
            path_template.format(id=foreign_id),
            json=body,
            headers=headers.owner_a,
        )
        missing_resp = client.post(
            path_template.format(id=999999),
            json=body,
            headers=headers.owner_a,
        )
        assert foreign_resp.status_code == 404, (path_template, foreign_resp.text)
        assert missing_resp.status_code == 404, (path_template, missing_resp.text)
        assert foreign_resp.json() == missing_resp.json()

        # Same-workspace annotator remains 403 on own project's record.
        own_member_resp = client.post(
            path_template.format(id=own_id),
            json=body,
            headers=headers.member_a,
        )
        assert own_member_resp.status_code == 403, (path_template, own_member_resp.text)


def test_lineage_endpoints_hide_foreign_resources_as_404(client, db, tmp_path):
    from al_medlit.auth.models import User
    from al_medlit.core.storage import LocalObjectStorage
    from al_medlit.corpus.models import Document
    from al_medlit.lineage.models import AnnotationSet, LineageArtifact
    from al_medlit.lineage.schemas import CorpusSnapshotCreate, CorpusSnapshotDocumentCreate
    from al_medlit.lineage.service import freeze_corpus_snapshot
    from al_medlit.workspace import capability_service

    headers, resources = _create_tenant_fixture(db)
    owner_a = db.query(User).filter(User.username == "authz-owner-a").one()
    owner_b = db.query(User).filter(User.username == "authz-owner-b").one()
    capability_service.set_capability(
        db,
        resources.workspace_a_id,
        preset="full",
        actor_user_id=owner_a.id,
    )

    storage = LocalObjectStorage(tmp_path)
    doc_a = db.get(Document, resources.document_a_id)
    doc_b = db.get(Document, resources.document_b_id)
    struct_a = doc_a.active_structure_version
    struct_b = doc_b.active_structure_version

    snapshot_a = freeze_corpus_snapshot(
        db,
        storage,
        project_id=resources.project_a_id,
        data=CorpusSnapshotCreate(
            name="snapshot-a",
            documents=[
                CorpusSnapshotDocumentCreate(
                    document_id=doc_a.id,
                    structure_version_id=struct_a.id,
                    group_key=str(doc_a.id),
                    source_hash=struct_a.source_hash,
                )
            ],
        ),
        actor_user_id=owner_a.id,
    )
    snapshot_b = freeze_corpus_snapshot(
        db,
        storage,
        project_id=resources.project_b_id,
        data=CorpusSnapshotCreate(
            name="snapshot-b",
            documents=[
                CorpusSnapshotDocumentCreate(
                    document_id=doc_b.id,
                    structure_version_id=struct_b.id,
                    group_key=str(doc_b.id),
                    source_hash=struct_b.source_hash,
                )
            ],
        ),
        actor_user_id=owner_b.id,
    )

    ann_artifact_a = LineageArtifact(
        project_id=resources.project_a_id,
        artifact_type="annotation_set",
        content_hash="a" * 64,
        storage_key="authz/ann-set-a.json",
        content_type="application/json",
        size_bytes=2,
        manifest={},
        created_by_user_id=owner_a.id,
    )
    ann_artifact_b = LineageArtifact(
        project_id=resources.project_b_id,
        artifact_type="annotation_set",
        content_hash="b" * 64,
        storage_key="authz/ann-set-b.json",
        content_type="application/json",
        size_bytes=2,
        manifest={},
        created_by_user_id=owner_b.id,
    )
    db.add_all([ann_artifact_a, ann_artifact_b])
    db.flush()

    ann_set_a = AnnotationSet(
        project_id=resources.project_a_id,
        artifact_id=ann_artifact_a.id,
        corpus_snapshot_id=snapshot_a.id,
        name="ann-set-a",
        target_version_ids=[],
        block_count=0,
        reviewed_region_count=0,
    )
    ann_set_b = AnnotationSet(
        project_id=resources.project_b_id,
        artifact_id=ann_artifact_b.id,
        corpus_snapshot_id=snapshot_b.id,
        name="ann-set-b",
        target_version_ids=[],
        block_count=0,
        reviewed_region_count=0,
    )
    db.add_all([ann_set_a, ann_set_b])
    db.commit()

    for path_template, own_id, foreign_id in (
        ("/api/corpus-snapshots/{id}", snapshot_a.id, snapshot_b.id),
        ("/api/annotation-sets/{id}", ann_set_a.id, ann_set_b.id),
        (
            "/api/lineage/artifacts/{id}/graph",
            snapshot_a.artifact_id,
            snapshot_b.artifact_id,
        ),
    ):
        for caller in (headers.owner_a, headers.member_a):
            foreign_resp = client.get(path_template.format(id=foreign_id), headers=caller)
            missing_resp = client.get(path_template.format(id=999999), headers=caller)
            assert foreign_resp.status_code == 404, (path_template, foreign_resp.text)
            assert missing_resp.status_code == 404, (path_template, missing_resp.text)
            assert foreign_resp.json() == missing_resp.json()

        # Same-workspace annotator lacks min_role="trainer" -> 403.
        assert (
            client.get(path_template.format(id=own_id), headers=headers.member_a).status_code
            == 403
        )
        # Same-workspace owner and superuser succeed.
        assert (
            client.get(path_template.format(id=own_id), headers=headers.owner_a).status_code == 200
        )
        assert (
            client.get(path_template.format(id=foreign_id), headers=headers.superuser).status_code
            == 200
        )
        assert (
            client.get(path_template.format(id=999999), headers=headers.superuser).status_code
            == 404
        )


def test_inference_launch_hides_foreign_compute_profile_as_404(client, db):
    from test_inference_candidate_queries import _inference_scope

    from al_medlit.core.exceptions import NotFoundError
    from al_medlit.inference import service as inference_service
    from al_medlit.inference.schemas import InferenceRunCreate
    from al_medlit.project.models import Project
    from al_medlit.training.models import ComputeProfile
    from al_medlit.workspace import capability_service
    from al_medlit.workspace import service as workspace_service
    from al_medlit.workspace.models import WorkspaceMember

    scope = _inference_scope(db, with_window=False)
    db.query(WorkspaceMember).filter(WorkspaceMember.user_id == scope.user.id).update(
        {"role": "admin"}
    )
    capability_service.set_capability(
        db,
        scope.project.workspace_id,
        preset="full",
        actor_user_id=scope.user.id,
    )
    db.query(WorkspaceMember).filter(WorkspaceMember.user_id == scope.user.id).update(
        {"role": "trainer"}
    )

    other_owner = _make_user(db, "other-infer-owner")
    other_ws = workspace_service.create_team_workspace(db, other_owner, name="Other Infer WS")
    capability_service.set_capability(
        db,
        other_ws.id,
        preset="full",
        actor_user_id=other_owner.id,
    )
    other_project = Project(name="Other Infer Project", workspace_id=other_ws.id)
    db.add(other_project)
    db.flush()
    foreign_local_profile = ComputeProfile(
        project_id=other_project.id,
        name="foreign-local",
        backend="local",
        config={},
        status="active",
        created_by_user_id=other_owner.id,
    )
    foreign_slurm_profile = ComputeProfile(
        project_id=other_project.id,
        name="foreign-slurm",
        backend="ssh_slurm",
        config={"host": "cluster.example.org"},
        status="active",
        created_by_user_id=other_owner.id,
    )
    db.add_all([foreign_local_profile, foreign_slurm_profile])
    db.commit()

    trainer_headers = _headers_for(scope.user)
    other_headers = _headers_for(other_owner)

    # Unauthorized caller on scope.project.id gets 403 regardless of compute_profile_id.
    for profile_id in (scope.run.compute_profile_id, 999999):
        unauth = client.post(
            f"/api/projects/{scope.project.id}/inference/runs",
            json={
                "name": "unauth-probe",
                "corpus_snapshot_id": scope.run.corpus_snapshot_id,
                "checkpoint_id": scope.run.checkpoint_id,
                "compute_profile_id": profile_id,
                "target_version_ids": [scope.target_version.id],
                "idempotency_key": f"unauth-probe-{profile_id}",
            },
            headers=other_headers,
        )
        assert unauth.status_code == 403, unauth.text

    # Authorized trainer in scope.project gets uniform 404 for foreign vs nonexistent profile.
    missing_resp = client.post(
        f"/api/projects/{scope.project.id}/inference/runs",
        json={
            "name": "missing-profile-probe",
            "corpus_snapshot_id": scope.run.corpus_snapshot_id,
            "checkpoint_id": scope.run.checkpoint_id,
            "compute_profile_id": 999999,
            "target_version_ids": [scope.target_version.id],
            "idempotency_key": "probe-missing-profile",
        },
        headers=trainer_headers,
    )
    assert missing_resp.status_code == 404, missing_resp.text

    for foreign_profile in (foreign_local_profile, foreign_slurm_profile):
        foreign_resp = client.post(
            f"/api/projects/{scope.project.id}/inference/runs",
            json={
                "name": f"foreign-profile-probe-{foreign_profile.id}",
                "corpus_snapshot_id": scope.run.corpus_snapshot_id,
                "checkpoint_id": scope.run.checkpoint_id,
                "compute_profile_id": foreign_profile.id,
                "target_version_ids": [scope.target_version.id],
                "idempotency_key": f"probe-foreign-profile-{foreign_profile.id}",
            },
            headers=trainer_headers,
        )
        assert foreign_resp.status_code == 404, foreign_resp.text
        assert foreign_resp.json() == missing_resp.json()

        with pytest.raises(NotFoundError, match="Compute profile not found"):
            inference_service.launch_inference_run(
                db,
                project_id=scope.project.id,
                data=InferenceRunCreate(
                    name=f"svc-foreign-{foreign_profile.id}",
                    corpus_snapshot_id=scope.run.corpus_snapshot_id,
                    checkpoint_id=scope.run.checkpoint_id,
                    compute_profile_id=foreign_profile.id,
                    target_version_ids=[scope.target_version.id],
                    idempotency_key=f"svc-foreign-profile-{foreign_profile.id}",
                ),
                actor_user_id=scope.user.id,
            )


@pytest.mark.parametrize(
    "valid_color",
    [
        "#888888",
        "#111",
        "#11223344",
        "crimson",
        "rgb(37, 99, 235)",
        "rgba(37, 99, 235, 0.5)",
        "rgb(37 99 235 / 0.5)",
        "hsl(217, 91%, 60%)",
        "hsla(217, 91%, 60%, 0.75)",
    ],
)
def test_label_color_accepts_safe_css_colors(valid_color: str):
    from al_medlit.project.schemas import LabelDef

    label = LabelDef(name="Support", color=valid_color)
    assert label.color == valid_color


@pytest.mark.parametrize(
    "malicious_color",
    [
        "",
        "   ",
        "#12345",
        "#gggggg",
        "url(https://evil.example/leak.png)",
        "#2563eb; background-image: url(https://evil.example/leak.png)",
        "red; color: blue",
        "red } body { display: none",
        "expression(alert(1))",
        "var(--custom-prop)",
        "rgb(1, 2, 3)\n; url(x)",
    ],
)
def test_label_color_rejects_css_injection_vectors(client, db, malicious_color: str):
    from pydantic import ValidationError as PydanticValidationError

    from al_medlit.project.schemas import LabelDef

    with pytest.raises(PydanticValidationError, match="color"):
        LabelDef(name="Injected", color=malicious_color)

    headers, resources = _create_tenant_fixture(db)
    project_resp = client.post(
        "/api/projects",
        json={
            "workspace_id": resources.workspace_a_id,
            "name": "css-injection-project",
            "annotation_schema": {
                "labels": {"evidence_block": [{"name": "Bad", "color": malicious_color}]}
            },
        },
        headers=headers.owner_a,
    )
    assert project_resp.status_code == 422

    task_resp = client.post(
        f"/api/projects/{resources.project_a_id}/tasks",
        json={
            "annotation_type": "evidence_block",
            "labels": [{"name": "Bad", "color": malicious_color}],
        },
        headers=headers.owner_a,
    )
    assert task_resp.status_code == 422

    update_resp = client.patch(
        f"/api/projects/{resources.project_a_id}/tasks/{resources.task_a_id}",
        json={"labels": [{"name": "Bad", "color": malicious_color}]},
        headers=headers.owner_a,
    )
    assert update_resp.status_code == 422


def test_legacy_persisted_label_colors_coerce_on_read_without_weakening_writes(client, db):
    from al_medlit.project.models import Project, ProjectTask
    from al_medlit.project.schemas import LabelDef, LabelSet, ProjectRead

    headers, resources = _create_tenant_fixture(db)
    project = db.get(Project, resources.project_a_id)
    task = db.get(ProjectTask, resources.task_a_id)
    assert project is not None and task is not None

    legacy_labels = [
        {"name": "EmptyColor", "color": ""},
        {"name": "VarColor", "color": "var(--accent)"},
        {"name": "UrlColor", "color": "url(https://evil.example/x)"},
        {"name": "ValidHex", "color": "#2563eb"},
    ]
    project.annotation_schema = {"labels": {"entity": legacy_labels}}
    task.labels = [
        {"name": "EmptyColor", "color": ""},
        {"name": "VarColor", "color": "var(--accent)"},
        {"name": "UrlColor", "color": "url(https://evil.example/x)"},
        {"name": "ValidNamed", "color": "crimson"},
    ]
    legacy_list_project = Project(
        workspace_id=resources.workspace_a_id,
        name="legacy-list-schema-project",
        annotation_schema={
            "annotation_types": ["entity"],
            "labels": [{"name": "ListVarColor", "color": "var(--accent)"}],
        },
        settings={},
    )
    db.add(legacy_list_project)
    db.commit()

    expected_schema_colors = ["#888888", "#888888", "#888888", "#2563eb"]
    expected_task_colors = ["#888888", "#888888", "#888888", "crimson"]

    list_resp = client.get("/api/projects", headers=headers.owner_a)
    assert list_resp.status_code == 200, list_resp.text
    projects_by_id = {item["id"]: item for item in list_resp.json()}
    listed_schema = projects_by_id[project.id]["annotation_schema"]["labels"]["entity"]
    assert [item["color"] for item in listed_schema] == expected_schema_colors
    assert [
        item["color"] for item in projects_by_id[project.id]["tasks"][0]["labels"]
    ] == expected_task_colors
    assert [
        item["color"]
        for item in projects_by_id[legacy_list_project.id]["annotation_schema"]["labels"]["entity"]
    ] == ["#888888"]

    my_work_resp = client.get(
        "/api/projects/my-work",
        params={"workspace_id": resources.workspace_a_id},
        headers=headers.member_a,
    )
    assert my_work_resp.status_code == 200, my_work_resp.text
    assert len(my_work_resp.json()) == 1
    assert [
        item["color"] for item in my_work_resp.json()[0]["annotation_schema"]["labels"]["entity"]
    ] == expected_schema_colors
    assert [
        item["color"] for item in my_work_resp.json()[0]["tasks"][0]["labels"]
    ] == expected_task_colors

    get_resp = client.get(f"/api/projects/{project.id}", headers=headers.owner_a)
    assert get_resp.status_code == 200, get_resp.text
    assert [
        item["color"] for item in get_resp.json()["annotation_schema"]["labels"]["entity"]
    ] == expected_schema_colors
    assert [item["color"] for item in get_resp.json()["tasks"][0]["labels"]] == expected_task_colors

    tasks_resp = client.get(f"/api/projects/{project.id}/tasks", headers=headers.owner_a)
    assert tasks_resp.status_code == 200, tasks_resp.text
    assert [item["color"] for item in tasks_resp.json()[0]["labels"]] == expected_task_colors

    # Model-instance inputs (e.g. LabelSet / LabelDef) also validate and coerce cleanly.
    revalidated = ProjectRead.model_validate(
        {
            **get_resp.json(),
            "annotation_schema": LabelSet.model_construct(
                labels={
                    "entity": [
                        LabelDef.model_construct(name="LegacyModel", color="var(--accent)"),
                        LabelDef(name="Safe", color="crimson"),
                    ]
                }
            ),
        }
    )
    assert [label.color for label in revalidated.annotation_schema.labels["entity"]] == [
        "#888888",
        "crimson",
    ]

    # Writes remain strict.
    for bad_color in ("", "var(--accent)", "url(https://evil.example/x)"):
        assert (
            client.post(
                "/api/projects",
                json={
                    "workspace_id": resources.workspace_a_id,
                    "name": f"strict-create-{bad_color}",
                    "annotation_schema": {
                        "labels": {"entity": [{"name": "Bad", "color": bad_color}]}
                    },
                },
                headers=headers.owner_a,
            ).status_code
            == 422
        )
        assert (
            client.post(
                f"/api/projects/{project.id}/tasks",
                json={
                    "annotation_type": "sentence_label",
                    "labels": [{"name": "Bad", "color": bad_color}],
                },
                headers=headers.owner_a,
            ).status_code
            == 422
        )
        assert (
            client.patch(
                f"/api/projects/{project.id}/tasks/{task.id}",
                json={"labels": [{"name": "Bad", "color": bad_color}]},
                headers=headers.owner_a,
            ).status_code
            == 422
        )
