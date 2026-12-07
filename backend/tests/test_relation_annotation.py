"""Relation annotation rules: span-only targets, duplicates, type constraints."""


def _create_project(client, name: str) -> dict:
    response = client.post(
        "/api/projects",
        json={
            "name": name,
            "description": f"project {name}",
            "annotation_schema": {"labels": {}},
            "settings": {},
        },
    )
    assert response.status_code == 200
    return response.json()


def _create_document(client, project_id: int, text: str) -> dict:
    response = client.post(
        "/api/documents",
        json={
            "project_id": project_id,
            "external_id": "PMID:relation-tests",
            "title": "Relation test document",
            "text": text,
            "source": "manual",
            "metadata_": {},
        },
    )
    assert response.status_code == 200
    return response.json()


def _create_entity_annotation(
    client,
    project_id: int,
    document_id: int,
    *,
    label: str,
    start_offset: int,
    end_offset: int,
    text_span: str,
) -> dict:
    response = client.post(
        "/api/annotations",
        json={
            "project_id": project_id,
            "document_id": document_id,
            "annotation_type": "entity",
            "label": label,
            "start_offset": start_offset,
            "end_offset": end_offset,
            "text_span": text_span,
        },
    )
    assert response.status_code == 200
    return response.json()


def _create_relation(
    client,
    project_id: int,
    document_id: int,
    *,
    label: str,
    head_id: int,
    tail_id: int,
):
    return client.post(
        "/api/annotations",
        json={
            "project_id": project_id,
            "document_id": document_id,
            "annotation_type": "relation",
            "label": label,
            "head_annotation_id": head_id,
            "tail_annotation_id": tail_id,
        },
    )


DOCUMENT_TEXT = "Ibuprofen caused gastrointestinal bleeding in elderly patients."
# Offsets: "Ibuprofen" = 0-9, "gastrointestinal bleeding" = 17-42, "patients" = 54-62

VALID_CONSTRAINTS = {
    "relation_constraints": {
        "causes": {"head": ["Drug"], "tail": ["AdverseEvent"]},
    }
}


def test_relation_targets_must_be_span_annotations(client):
    project = _create_project(client, "relation-span-targets")
    document = _create_document(client, project["id"], DOCUMENT_TEXT)
    head = _create_entity_annotation(
        client,
        project["id"],
        document["id"],
        label="Drug",
        start_offset=0,
        end_offset=9,
        text_span="Ibuprofen",
    )

    doc_label_response = client.post(
        "/api/annotations",
        json={
            "project_id": project["id"],
            "document_id": document["id"],
            "annotation_type": "doc_label",
            "label": "CaseReport",
        },
    )
    assert doc_label_response.status_code == 200
    doc_label = doc_label_response.json()

    response = _create_relation(
        client,
        project["id"],
        document["id"],
        label="causes",
        head_id=head["id"],
        tail_id=doc_label["id"],
    )
    assert response.status_code == 422
    assert "span annotations" in response.json()["detail"]


def test_relation_cannot_target_another_relation(client):
    project = _create_project(client, "relation-no-relation-targets")
    document = _create_document(client, project["id"], DOCUMENT_TEXT)
    head = _create_entity_annotation(
        client,
        project["id"],
        document["id"],
        label="Drug",
        start_offset=0,
        end_offset=9,
        text_span="Ibuprofen",
    )
    tail = _create_entity_annotation(
        client,
        project["id"],
        document["id"],
        label="AdverseEvent",
        start_offset=17,
        end_offset=42,
        text_span="gastrointestinal bleeding",
    )
    relation_response = _create_relation(
        client,
        project["id"],
        document["id"],
        label="causes",
        head_id=head["id"],
        tail_id=tail["id"],
    )
    assert relation_response.status_code == 200
    relation = relation_response.json()

    nested_response = _create_relation(
        client,
        project["id"],
        document["id"],
        label="causes",
        head_id=relation["id"],
        tail_id=tail["id"],
    )
    assert nested_response.status_code == 422
    assert "span annotations" in nested_response.json()["detail"]


def test_duplicate_relations_are_rejected(client):
    project = _create_project(client, "relation-duplicates")
    document = _create_document(client, project["id"], DOCUMENT_TEXT)
    head = _create_entity_annotation(
        client,
        project["id"],
        document["id"],
        label="Drug",
        start_offset=0,
        end_offset=9,
        text_span="Ibuprofen",
    )
    tail = _create_entity_annotation(
        client,
        project["id"],
        document["id"],
        label="AdverseEvent",
        start_offset=17,
        end_offset=42,
        text_span="gastrointestinal bleeding",
    )

    first = _create_relation(
        client,
        project["id"],
        document["id"],
        label="causes",
        head_id=head["id"],
        tail_id=tail["id"],
    )
    assert first.status_code == 200

    duplicate = _create_relation(
        client,
        project["id"],
        document["id"],
        label="causes",
        head_id=head["id"],
        tail_id=tail["id"],
    )
    assert duplicate.status_code == 422
    assert "already exists" in duplicate.json()["detail"]

    different_label = _create_relation(
        client,
        project["id"],
        document["id"],
        label="treats",
        head_id=head["id"],
        tail_id=tail["id"],
    )
    assert different_label.status_code == 200

    reverse_direction = _create_relation(
        client,
        project["id"],
        document["id"],
        label="causes",
        head_id=tail["id"],
        tail_id=head["id"],
    )
    assert reverse_direction.status_code == 200


def test_update_cannot_create_duplicate_relation(client):
    project = _create_project(client, "relation-update-duplicates")
    document = _create_document(client, project["id"], DOCUMENT_TEXT)
    head = _create_entity_annotation(
        client,
        project["id"],
        document["id"],
        label="Drug",
        start_offset=0,
        end_offset=9,
        text_span="Ibuprofen",
    )
    tail = _create_entity_annotation(
        client,
        project["id"],
        document["id"],
        label="AdverseEvent",
        start_offset=17,
        end_offset=42,
        text_span="gastrointestinal bleeding",
    )
    causes = _create_relation(
        client,
        project["id"],
        document["id"],
        label="causes",
        head_id=head["id"],
        tail_id=tail["id"],
    ).json()
    treats = _create_relation(
        client,
        project["id"],
        document["id"],
        label="treats",
        head_id=head["id"],
        tail_id=tail["id"],
    ).json()

    collide = client.patch(f"/api/annotations/{treats['id']}", json={"label": "causes"})
    assert collide.status_code == 422
    assert "already exists" in collide.json()["detail"]

    self_update = client.patch(f"/api/annotations/{causes['id']}", json={"label": "causes"})
    assert self_update.status_code == 200


def test_relation_constraint_settings_round_trip(client):
    response = client.post(
        "/api/projects",
        json={
            "name": "constraint-shape-valid",
            "tasks": [
                {
                    "annotation_type": "relation",
                    "display_name": "Relations",
                    "labels": [{"name": "causes", "color": "#8e3a3a"}],
                    "settings": VALID_CONSTRAINTS,
                }
            ],
            "settings": {},
        },
    )
    assert response.status_code == 200
    task = response.json()["tasks"][0]
    assert task["settings"] == VALID_CONSTRAINTS


def test_malformed_relation_constraints_are_rejected(client):
    bad_shapes = [
        {"relation_constraints": ["causes"]},
        {"relation_constraints": {"causes": {"head": "Drug", "tail": []}}},
        {"relation_constraints": {"causes": {"heads": ["Drug"]}}},
    ]
    for index, settings in enumerate(bad_shapes):
        response = client.post(
            "/api/projects",
            json={
                "name": f"constraint-shape-bad-{index}",
                "tasks": [
                    {
                        "annotation_type": "relation",
                        "display_name": "Relations",
                        "labels": [{"name": "causes", "color": "#8e3a3a"}],
                        "settings": settings,
                    }
                ],
                "settings": {},
            },
        )
        assert response.status_code == 422, f"shape {index} was accepted"


def test_task_patch_validates_relation_constraints(client):
    project_response = client.post(
        "/api/projects",
        json={
            "name": "constraint-shape-patch",
            "tasks": [
                {
                    "annotation_type": "relation",
                    "display_name": "Relations",
                    "labels": [{"name": "causes", "color": "#8e3a3a"}],
                }
            ],
            "settings": {},
        },
    )
    assert project_response.status_code == 200
    project = project_response.json()
    task_id = project["tasks"][0]["id"]

    good_patch = client.patch(
        f"/api/projects/{project['id']}/tasks/{task_id}",
        json={"settings": VALID_CONSTRAINTS},
    )
    assert good_patch.status_code == 200
    assert good_patch.json()["settings"] == VALID_CONSTRAINTS

    bad_patch = client.patch(
        f"/api/projects/{project['id']}/tasks/{task_id}",
        json={"settings": {"relation_constraints": {"causes": {"head": 7}}}},
    )
    assert bad_patch.status_code == 422


def _create_strict_constrained_project(client, name: str) -> dict:
    response = client.post(
        "/api/projects",
        json={
            "name": name,
            "annotation_validation_mode": "strict",
            "tasks": [
                {
                    "annotation_type": "entity",
                    "display_name": "Entities",
                    "labels": [
                        {"name": "Drug", "color": "#16a34a"},
                        {"name": "AdverseEvent", "color": "#8e3a3a"},
                        {"name": "Disease", "color": "#4a5a8a"},
                    ],
                },
                {
                    "annotation_type": "relation",
                    "display_name": "Relations",
                    "labels": [
                        {"name": "causes", "color": "#8e3a3a"},
                        {"name": "treats", "color": "#16a34a"},
                    ],
                    "settings": {
                        "relation_constraints": {
                            "causes": {"head": ["Drug"], "tail": ["AdverseEvent"]},
                        }
                    },
                },
            ],
            "settings": {},
        },
    )
    assert response.status_code == 200
    return response.json()


def test_strict_mode_enforces_relation_constraints(client):
    project = _create_strict_constrained_project(client, "strict-relation-constraints")
    document = _create_document(client, project["id"], DOCUMENT_TEXT)
    drug = _create_entity_annotation(
        client,
        project["id"],
        document["id"],
        label="Drug",
        start_offset=0,
        end_offset=9,
        text_span="Ibuprofen",
    )
    adverse_event = _create_entity_annotation(
        client,
        project["id"],
        document["id"],
        label="AdverseEvent",
        start_offset=17,
        end_offset=42,
        text_span="gastrointestinal bleeding",
    )
    disease = _create_entity_annotation(
        client,
        project["id"],
        document["id"],
        label="Disease",
        start_offset=54,
        end_offset=62,
        text_span="patients",
    )

    allowed = _create_relation(
        client,
        project["id"],
        document["id"],
        label="causes",
        head_id=drug["id"],
        tail_id=adverse_event["id"],
    )
    assert allowed.status_code == 200

    bad_head = _create_relation(
        client,
        project["id"],
        document["id"],
        label="causes",
        head_id=adverse_event["id"],
        tail_id=drug["id"],
    )
    assert bad_head.status_code == 422
    assert "head" in bad_head.json()["detail"]

    bad_tail = _create_relation(
        client,
        project["id"],
        document["id"],
        label="causes",
        head_id=drug["id"],
        tail_id=disease["id"],
    )
    assert bad_tail.status_code == 422
    assert "tail" in bad_tail.json()["detail"]

    unconstrained_label = _create_relation(
        client,
        project["id"],
        document["id"],
        label="treats",
        head_id=drug["id"],
        tail_id=disease["id"],
    )
    assert unconstrained_label.status_code == 200


def test_relaxed_mode_ignores_relation_constraints(client):
    project_response = client.post(
        "/api/projects",
        json={
            "name": "relaxed-relation-constraints",
            "annotation_validation_mode": "relaxed",
            "tasks": [
                {
                    "annotation_type": "relation",
                    "display_name": "Relations",
                    "labels": [{"name": "causes", "color": "#8e3a3a"}],
                    "settings": {
                        "relation_constraints": {
                            "causes": {"head": ["Drug"], "tail": ["AdverseEvent"]},
                        }
                    },
                },
            ],
            "settings": {},
        },
    )
    assert project_response.status_code == 200
    project = project_response.json()
    document = _create_document(client, project["id"], DOCUMENT_TEXT)
    first = _create_entity_annotation(
        client,
        project["id"],
        document["id"],
        label="Anything",
        start_offset=0,
        end_offset=9,
        text_span="Ibuprofen",
    )
    second = _create_entity_annotation(
        client,
        project["id"],
        document["id"],
        label="Whatever",
        start_offset=17,
        end_offset=42,
        text_span="gastrointestinal bleeding",
    )
    response = _create_relation(
        client,
        project["id"],
        document["id"],
        label="causes",
        head_id=first["id"],
        tail_id=second["id"],
    )
    assert response.status_code == 200


def test_patch_endpoint_revalidates_dependent_relations_in_strict_mode(client):
    project = _create_strict_constrained_project(client, "strict-patch-endpoint-revalidation")
    document = _create_document(client, project["id"], DOCUMENT_TEXT)
    drug = _create_entity_annotation(
        client,
        project["id"],
        document["id"],
        label="Drug",
        start_offset=0,
        end_offset=9,
        text_span="Ibuprofen",
    )
    adverse_event = _create_entity_annotation(
        client,
        project["id"],
        document["id"],
        label="AdverseEvent",
        start_offset=17,
        end_offset=42,
        text_span="gastrointestinal bleeding",
    )
    relation = _create_relation(
        client,
        project["id"],
        document["id"],
        label="causes",
        head_id=drug["id"],
        tail_id=adverse_event["id"],
    )
    assert relation.status_code == 200

    # Changing head label from Drug -> Disease violates causes(head=["Drug"]).
    bad_head_patch = client.patch(
        f"/api/annotations/{drug['id']}",
        json={"label": "Disease"},
    )
    assert bad_head_patch.status_code == 422
    assert "head" in bad_head_patch.json()["detail"]
    assert client.get(f"/api/annotations/{drug['id']}").json()["label"] == "Drug"

    # Changing tail label from AdverseEvent -> Disease violates causes(tail=["AdverseEvent"]).
    bad_tail_patch = client.patch(
        f"/api/annotations/{adverse_event['id']}",
        json={"label": "Disease"},
    )
    assert bad_tail_patch.status_code == 422
    assert "tail" in bad_tail_patch.json()["detail"]
    assert (
        client.get(f"/api/annotations/{adverse_event['id']}").json()["label"]
        == "AdverseEvent"
    )

    # Valid update (e.g. keeping valid label or updating offsets) still succeeds.
    good_patch = client.patch(
        f"/api/annotations/{drug['id']}",
        json={"label": "Drug", "status": "accepted"},
    )
    assert good_patch.status_code == 200
    assert good_patch.json()["status"] == "accepted"


def test_human_patch_strips_confidence_while_validating_bounds(client, db):
    from al_medlit.annotation import service as annotation_service
    from al_medlit.annotation.schemas import AnnotationUpdate

    project = _create_project(client, "patch-strip-confidence")
    document = _create_document(client, project["id"], DOCUMENT_TEXT)
    entity = _create_entity_annotation(
        client,
        project["id"],
        document["id"],
        label="Drug",
        start_offset=0,
        end_offset=9,
        text_span="Ibuprofen",
    )
    assert entity["confidence"] is None

    patched = client.patch(
        f"/api/annotations/{entity['id']}",
        json={"label": "Medicine", "confidence": 0.99},
    )
    assert patched.status_code == 200, patched.text
    assert patched.json()["label"] == "Medicine"
    assert patched.json()["confidence"] is None

    null_patch = client.patch(
        f"/api/annotations/{entity['id']}",
        json={"confidence": None},
    )
    assert null_patch.status_code == 200
    assert null_patch.json()["confidence"] is None

    out_of_range = client.patch(
        f"/api/annotations/{entity['id']}",
        json={"confidence": 1.5},
    )
    assert out_of_range.status_code == 422

    # Service-layer check too:
    updated = annotation_service.update_annotation(
        db,
        entity["id"],
        AnnotationUpdate(confidence=0.75),
        actor_user_id=entity["annotator_user_id"],
    )
    assert updated is not None
    assert updated.confidence is None


def test_list_annotations_uses_document_member_when_project_id_omitted(client, db):
    from al_medlit.auth.models import User
    from al_medlit.auth.security import create_access_token
    from al_medlit.corpus import service as corpus_service
    from al_medlit.corpus.schemas import DocumentCreate
    from al_medlit.project.models import Project
    from al_medlit.workspace import service as workspace_service

    owner_a = User(username="list-ann-owner-a", password_hash="x", display_name="OA")
    owner_b = User(username="list-ann-owner-b", password_hash="x", display_name="OB")
    hybrid = User(username="list-ann-hybrid", password_hash="x", display_name="HY")
    annotator_b = User(username="list-ann-b", password_hash="x", display_name="AB")
    db.add_all([owner_a, owner_b, hybrid, annotator_b])
    db.flush()

    ws_a = workspace_service.create_team_workspace(db, owner_a, "WS A")
    ws_b = workspace_service.create_team_workspace(db, owner_b, "WS B")
    # hybrid is annotator in WS A, manager in WS B
    workspace_service.add_member(db, ws_a.id, hybrid.id, role="annotator")
    workspace_service.add_member(db, ws_b.id, hybrid.id, role="manager")
    workspace_service.add_member(db, ws_b.id, annotator_b.id, role="annotator")

    project_b = Project(name="Proj B", workspace_id=ws_b.id)
    db.add(project_b)
    db.flush()
    doc_b = corpus_service.create_document(
        db,
        DocumentCreate(project_id=project_b.id, text="Aspirin reduces fever."),
        commit=False,
    )
    db.commit()

    ab_headers = {"Authorization": f"Bearer {create_access_token(str(annotator_b.id))}"}
    hybrid_headers = {"Authorization": f"Bearer {create_access_token(str(hybrid.id))}"}

    created = client.post(
        "/api/annotations",
        json={
            "project_id": project_b.id,
            "document_id": doc_b.id,
            "annotation_type": "entity",
            "label": "Drug",
            "start_offset": 0,
            "end_offset": 7,
            "text_span": "Aspirin",
        },
        headers=ab_headers,
    )
    assert created.status_code == 200, created.text

    # Without project_id, hybrid (manager in WS B) must be allowed to filter by annotator_b.
    manager_view = client.get(
        "/api/annotations",
        params={"document_id": doc_b.id, "annotator_id": annotator_b.username},
        headers=hybrid_headers,
    )
    assert manager_view.status_code == 200, manager_view.text
    assert [row["id"] for row in manager_view.json()] == [created.json()["id"]]

    # Annotator in WS B cannot view hybrid's or owner_b's annotations via document_id only.
    denied_view = client.get(
        "/api/annotations",
        params={"document_id": doc_b.id, "annotator_id": hybrid.username},
        headers=ab_headers,
    )
    assert denied_view.status_code == 403
