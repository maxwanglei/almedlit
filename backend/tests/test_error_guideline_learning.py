from al_medlit.co_learning.error_guideline_learning.phenotyper import (
    infer_error_type_from_correction,
)


def test_boundary_error_detection():
    assert (
        infer_error_type_from_correction(
            original_span="low-dose aspirin therapy",
            corrected_span="aspirin",
            original_label="Drug",
            corrected_label="Drug",
        )
        == "boundary_error"
    )


def test_label_confusion_detection():
    assert (
        infer_error_type_from_correction(
            original_span="rash",
            corrected_span="rash",
            original_label="Disease",
            corrected_label="AdverseEvent",
        )
        == "label_confusion"
    )


def test_handle_annotation_correction_created_safely_handles_non_int_and_bool_document_ids(
    db, testing_session_factory, monkeypatch
):
    from sqlalchemy import event

    from al_medlit.annotation.models import AnnotationCorrection
    from al_medlit.co_learning.error_guideline_learning.events import (
        handle_annotation_correction_created,
    )
    from al_medlit.co_learning.error_guideline_learning.models import ErrorPattern
    from al_medlit.corpus import service as corpus_service
    from al_medlit.corpus.schemas import DocumentCreate
    from al_medlit.project.models import Project
    from al_medlit.workflow import schemas as wf_schemas
    from al_medlit.workflow import service as wf_service
    from al_medlit.workspace import capability_service
    from al_medlit.workspace import service as workspace_service

    workspace = workspace_service.ensure_default_workspace(db)
    owner = db.query(__import__("al_medlit.auth.models", fromlist=["User"]).User).first()
    if owner is None:
        from al_medlit.auth.models import User

        owner = User(username="colearn-events-owner", password_hash="pw", is_active=True)
        db.add(owner)
        db.flush()
    workspace_service.add_member(db, workspace.id, owner.id, role="admin")
    capability_service.set_capability(
        db, workspace.id, preset="full", actor_user_id=owner.id
    )
    project = Project(name="colearn-jsonb-safe", workspace_id=workspace.id)
    db.add(project)
    db.commit()

    # Document id=1 (or first created doc) tests boolean True != 1 coercion!
    non_holdout_doc = corpus_service.create_document(
        db, DocumentCreate(project_id=project.id, text="Non-holdout study text.")
    )
    protected_doc = corpus_service.create_document(
        db, DocumentCreate(project_id=project.id, text="Protected study text.")
    )
    task = wf_service.create_task_definition(
        db,
        wf_schemas.TaskDefinitionCreate(
            project_id=project.id, key="t", name="t"
        ),
        owner,
    )
    wf_service.create_task_version(
        db,
        wf_schemas.TaskVersionCreate(
            project_id=project.id,
            task_definition_id=task.id,
            task_kind="classification",
            input_schema={"text": "string"},
            output_schema={"label": ["yes", "no"]},
        ),
        owner,
    )
    dataset = wf_service.create_dataset(
        db,
        wf_schemas.DatasetCreate(project_id=project.id, name="ds", source_type="upload"),
        owner,
    )
    version = wf_service.create_dataset_version(
        db,
        wf_schemas.DatasetVersionCreate(
            project_id=project.id,
            dataset_id=dataset.id,
            source_revision="v1",
            source_format="jsonl",
            items=[
                wf_schemas.DatasetItemCreate(
                    stable_key="bool-doc",
                    payload={"text": "x", "document_id": True},
                ),
                wf_schemas.DatasetItemCreate(
                    stable_key="str-doc",
                    payload={"text": "y", "document_id": "not-an-int"},
                ),
                wf_schemas.DatasetItemCreate(
                    stable_key="prefix-str",
                    payload={"text": "z", "document_id": f"{non_holdout_doc.id}abc"},
                ),
                wf_schemas.DatasetItemCreate(
                    stable_key="huge-int",
                    payload={"text": "w", "document_id": 10**12},
                ),
                wf_schemas.DatasetItemCreate(
                    stable_key="real-protected",
                    payload={"text": "p", "document_id": protected_doc.id},
                ),
            ],
        ),
        owner,
    )
    wf_service.create_split_map(
        db,
        wf_schemas.SplitMapCreate(
            project_id=project.id,
            dataset_version_id=version.id,
            name="split",
            strategy="manual",
            assignments={
                "bool-doc": "test",
                "str-doc": "test",
                "prefix-str": "test",
                "huge-int": "test",
                "real-protected": "test",
            },
        ),
        owner,
    )
    non_holdout_corr = AnnotationCorrection(
        project_id=project.id,
        document_id=non_holdout_doc.id,
        correction_source="human",
        error_type="missed",
    )
    protected_corr = AnnotationCorrection(
        project_id=project.id,
        document_id=protected_doc.id,
        correction_source="human",
        error_type="missed",
    )
    db.add_all([non_holdout_corr, protected_corr])
    db.commit()

    executed_sql: list[str] = []

    def capture_sql(_conn, _cursor, statement, _params, _ctx, _many):
        if "dataset_items" in statement:
            executed_sql.append(statement)

    engine = testing_session_factory.kw["bind"]
    event.listen(engine, "before_cursor_execute", capture_sql)
    try:
        handle_annotation_correction_created({"correction_id": non_holdout_corr.id})
        handle_annotation_correction_created({"correction_id": protected_corr.id})
    finally:
        event.remove(engine, "before_cursor_execute", capture_sql)

    # Query must never use unsafe CAST(... AS INTEGER) on JSON document_id!
    assert executed_sql
    assert not any("AS INTEGER" in sql.upper() for sql in executed_sql), executed_sql

    db.expire_all()
    patterns = db.query(ErrorPattern).filter_by(project_id=project.id).all()
    assert len(patterns) == 1
    assert patterns[0].example_ids == [
        {"correction_id": non_holdout_corr.id, "document_id": non_holdout_doc.id}
    ]


def test_draft_guideline_atom_rejects_blank_rule_text_override(client, db):
    import pytest

    from al_medlit.co_learning.error_guideline_learning import service as co_service
    from al_medlit.core.exceptions import ValidationError

    project = client.post("/api/projects", json={"name": "blank-override"}).json()
    pattern = client.post(
        "/api/co-learning/error-guideline/patterns",
        json={
            "project_id": project["id"],
            "task_type": "entity",
            "error_type": "boundary_error",
            "description": "Boundary mismatch",
        },
    ).json()

    url = f"/api/co-learning/error-guideline/patterns/{pattern['id']}/draft-guideline-atom"
    for blank in ("", "   ", "\t\n "):
        resp = client.post(url, json={"rule_text_override": blank})
        assert resp.status_code == 422, resp.text
        with pytest.raises(ValidationError, match="blank"):
            co_service.draft_guideline_atom(db, pattern["id"], rule_text_override=blank)

    valid = client.post(url, json={"rule_text_override": "  Include dosage units.  "})
    assert valid.status_code == 200, valid.text
    assert valid.json()["rule_text"] == "Include dosage units."


def test_co_learning_list_endpoints_support_bounded_pagination(client):
    project = client.post("/api/projects", json={"name": "colearn-pagination"}).json()
    for index in range(3):
        p = client.post(
            "/api/co-learning/error-guideline/patterns",
            json={
                "project_id": project["id"],
                "task_type": "entity",
                "error_type": f"err_{index}",
                "description": f"desc {index}",
            },
        ).json()
        atom = client.post(
            f"/api/co-learning/error-guideline/patterns/{p['id']}/draft-guideline-atom",
            json={"rule_text_override": f"Rule {index}"},
        ).json()
        client.post(
            f"/api/co-learning/error-guideline/guideline-atoms/{atom['id']}/approve",
            json={"approved_by": "manager"},
        )

    for path in (
        f"/api/co-learning/error-guideline/patterns?project_id={project['id']}",
        f"/api/co-learning/error-guideline/guideline-atoms?project_id={project['id']}",
        f"/api/co-learning/error-guideline/training-actions?project_id={project['id']}",
        f"/api/co-learning/error-guideline/micro-question-templates?project_id={project['id']}",
    ):
        page1 = client.get(f"{path}&limit=2&offset=0")
        page2 = client.get(f"{path}&limit=2&offset=2")
        assert page1.status_code == 200, page1.text
        assert page2.status_code == 200, page2.text
        assert len(page1.json()) == 2
        assert len(page2.json()) == 1
        assert {x["id"] for x in page1.json()}.isdisjoint({x["id"] for x in page2.json()})
        assert client.get(f"{path}&limit=501").status_code == 422
        assert client.get(f"{path}&limit=0").status_code == 422
        assert client.get(f"{path}&offset=-1").status_code == 422
