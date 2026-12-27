"""TDD tests for 3-pool SplitMap governance, Thresholdout gates, and migration d4e7f1a2b3c8."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, inspect, text

from al_medlit.core.database import Base, register_models
from al_medlit.core.exceptions import ConflictError, ForbiddenError, ValidationError
from al_medlit.lineage.models import ImmutableRecordError
from al_medlit.workflow import models, schemas, service
from al_medlit.workflow.acquisition.pool_governance import (
    consume_check_set_gate,
    protected_pool_splits,
    validate_pool_policy,
)
from tests.test_workflow import _user
from tests.test_workflow_ingestion_selection import (
    _create_dataset,
    _create_project,
    _create_task_version,
    _upload_csv,
)

PREVIOUS_REVISION = "c5e8f2a9d4b7"
CURRENT_REVISION = "d4e7f1a2b3c8"
NOW = "2026-12-26 12:00:00+00:00"


def _run_alembic(
    direction: str,
    revision: str,
    *,
    database_url: str,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "alembic", direction, revision],
        cwd=Path(__file__).resolve().parents[1],
        env=os.environ | {"AL_MEDLIT_DATABASE_URL": database_url},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    "bad_policy",
    [
        pytest.param(
            {"working_splits": ["pool"], "check_splits": ["pool"]},
            id="working-overlaps-check",
        ),
        pytest.param(
            {"working_splits": ["pool"], "reserve_splits": ["pool"]},
            id="working-overlaps-reserve",
        ),
        pytest.param(
            {"check_splits": ["validation"], "reserve_splits": ["validation"]},
            id="check-overlaps-reserve",
        ),
        pytest.param({"max_check_gate_uses": 0}, id="zero-max-uses"),
        pytest.param({"max_check_gate_uses": True}, id="bool-max-uses"),
        pytest.param({"check_gate_uses_consumed": -1}, id="negative-consumed"),
        pytest.param({"reserve_unsealed": "yes"}, id="non-bool-unsealed"),
        pytest.param({"unknown_governance_key": 1}, id="unknown-key"),
    ],
)
def test_pool_policy_rejects_overlapping_splits_and_invalid_parameters(client, bad_policy):
    with pytest.raises(ValidationError):
        validate_pool_policy(bad_policy)

    with pytest.raises(ValueError):
        schemas.SplitMapCreate(
            project_id=1,
            dataset_version_id=1,
            name="bad-policy",
            strategy="explicit",
            assignments={"a": "pool"},
            pool_policy=bad_policy,
        )

    project = _create_project(client, f"pool-policy-reject-{len(str(bad_policy))}")
    dataset = _create_dataset(client, project["id"], "Pool", "upload")
    dv, _ = _upload_csv(client, project["id"], dataset["id"])
    resp = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": project["id"],
            "dataset_version_id": dv["id"],
            "name": "bad-policy-http",
            "strategy": "explicit",
            "assignments": {"a": "pool", "b": "pool", "c": "validation", "d": "test"},
            "pool_policy": bad_policy,
        },
    )
    assert resp.status_code == 422, resp.text


def test_protected_pool_splits_shields_check_and_reserve_from_selection(client):
    project = _create_project(client, "three-pool-selection-shield")
    project_id = project["id"]
    task_version = _create_task_version(client, project_id)
    dataset = _create_dataset(client, project_id, "Three pool dataset", "upload")
    dv, items = _upload_csv(client, project_id, dataset["id"])
    item_by_key = {item["stable_key"]: item for item in items}

    split_resp = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": project_id,
            "dataset_version_id": dv["id"],
            "name": "three-pool-map",
            "strategy": "explicit",
            "assignments": {
                "a": "pool",
                "b": "train",
                "c": "validation",
                "d": "test",
            },
            "protected_splits": ["test"],
            "pool_policy": {
                "working_splits": ["pool"],
                "check_splits": ["validation"],
                "reserve_splits": ["test"],
                "max_check_gate_uses": 3,
            },
        },
    )
    assert split_resp.status_code == 201, split_resp.text
    split_json = split_resp.json()
    assert split_json["pool_policy"]["check_splits"] == ["validation"]

    dummy_model = models.SplitMap(
        protected_splits=["test"],
        pool_policy={"check_splits": ["validation"], "reserve_splits": ["reserve"]},
    )
    assert protected_pool_splits(dummy_model) == {"test", "validation", "reserve"}

    # Selection must exclude both validation (check_splits) and test (reserve_splits),
    # and restrict to working_splits (["pool"]) -> only item 'a' is eligible!
    run_resp = client.post(
        "/api/selection-runs",
        json={
            "project_id": project_id,
            "dataset_version_id": dv["id"],
            "task_version_id": task_version["id"],
            "split_map_id": split_json["id"],
            "strategy": "all",
        },
    )
    assert run_resp.status_code == 201, run_resp.text
    mat_resp = client.post(
        f"/api/projects/{project_id}/selection-runs/{run_resp.json()['id']}/materialize"
    )
    assert mat_resp.status_code == 201, mat_resp.text
    assert [entry["dataset_item_id"] for entry in mat_resp.json()["items"]] == [
        item_by_key["a"]["id"]
    ]


def test_consume_check_set_gate_enforces_auth_budget_immutability_and_thresholdout(db):
    from al_medlit.project.models import Project
    from al_medlit.workspace import capability_service
    from al_medlit.workspace import service as workspace_service

    manager = _user(db, "gate-manager")
    trainer = _user(db, "gate-trainer")
    annotator = _user(db, "gate-annotator")
    workspace = workspace_service.create_team_workspace(db, manager, name="Gate Workspace")
    capability_service.set_capability(db, workspace.id, preset="full", actor_user_id=manager.id)
    workspace_service.add_member(db, workspace.id, trainer.id, role="trainer")
    workspace_service.add_member(db, workspace.id, annotator.id, role="annotator")
    project = Project(name="Gate Project", workspace_id=workspace.id)
    db.add(project)
    db.commit()

    dataset = service.create_dataset(
        db,
        schemas.DatasetCreate(project_id=project.id, name="Gate data", source_type="upload"),
        manager,
    )
    dv = service.create_dataset_version(
        db,
        schemas.DatasetVersionCreate(
            project_id=project.id,
            dataset_id=dataset.id,
            source_revision="rev1",
            source_format="jsonl",
            items=[
                schemas.DatasetItemCreate(stable_key="w1", payload={"text": "work"}),
                schemas.DatasetItemCreate(stable_key="c1", payload={"text": "check"}),
                schemas.DatasetItemCreate(stable_key="r1", payload={"text": "reserve"}),
            ],
        ),
        manager,
    )
    split_map = service.create_split_map(
        db,
        schemas.SplitMapCreate(
            project_id=project.id,
            dataset_version_id=dv.id,
            name="governed-gate-split",
            strategy="explicit",
            assignments={"w1": "pool", "c1": "validation", "r1": "test"},
            protected_splits=["test"],
            pool_policy={
                "working_splits": ["pool"],
                "check_splits": ["validation"],
                "reserve_splits": ["test"],
                "max_check_gate_uses": 2,
            },
        ),
        manager,
    )

    # Structural fields of SplitMap remain strictly immutable
    split_map.assignments = {"w1": "test", "c1": "test", "r1": "test"}
    with pytest.raises(ImmutableRecordError):
        db.flush()
    db.rollback()

    # Annotator cannot consume check-set gate (requires trainer role on learning module)
    with pytest.raises(ForbiddenError):
        consume_check_set_gate(
            db,
            project_id=project.id,
            split_map_id=split_map.id,
            actor=annotator,
            working_gain=0.80,
            check_gain=0.79,
            tolerance=0.05,
            noise_scale=0.002,
            seed=42,
        )

    # Use #1 (trainer): working_gain and check_gain agree within tolerance -> no check-set leak!
    first = consume_check_set_gate(
        db,
        project_id=project.id,
        split_map_id=split_map.id,
        actor=trainer,
        working_gain=0.82,
        check_gain=0.80,
        tolerance=0.06,
        noise_scale=0.002,
        seed=42,
    )
    assert first["passed"] is True
    assert first["overfit_detected"] is False
    assert first["reported_gain"] == 0.82  # Exact working_gain, check_gain NOT leaked!
    assert first["uses_consumed"] == 1
    assert first["uses_remaining"] == 1

    # Use #2 (trainer): large working-vs-check discrepancy -> overfit detected & noisy check leaked!
    second = consume_check_set_gate(
        db,
        project_id=project.id,
        split_map_id=split_map.id,
        actor=trainer,
        working_gain=0.95,
        check_gain=0.55,
        tolerance=0.05,
        noise_scale=0.005,
        seed=42,
    )
    assert second["passed"] is False
    assert second["overfit_detected"] is True
    assert second["reported_gain"] == pytest.approx(0.55, abs=0.05)
    assert second["reported_gain"] != 0.55
    assert second["reported_gain"] != 0.95
    assert second["uses_consumed"] == 2
    assert second["uses_remaining"] == 0

    # Use #3: budget (max_check_gate_uses=2) is exhausted -> ConflictError!
    with pytest.raises(ConflictError, match="Check-set evaluation gate budget is exhausted"):
        consume_check_set_gate(
            db,
            project_id=project.id,
            split_map_id=split_map.id,
            actor=trainer,
            working_gain=0.80,
            check_gain=0.80,
            tolerance=0.05,
            noise_scale=0.002,
            seed=42,
        )

    db.expire_all()
    persisted = db.get(models.SplitMap, split_map.id)
    assert persisted.pool_policy["check_gate_uses_consumed"] == 2


def test_migration_d4e7f1a2b3c8_upgrades_and_downgrades_cleanly(tmp_path: Path):
    database_url = f"sqlite:///{tmp_path / 'multi-mode-migration.db'}"
    initial = _run_alembic("upgrade", PREVIOUS_REVISION, database_url=database_url)
    assert initial.returncode == 0, initial.stderr

    engine = create_engine(database_url)
    try:
        with engine.begin() as conn:
            ws_id = conn.execute(
                text("SELECT id FROM workspaces WHERE name = 'Default' AND kind = 'team'")
            ).scalar_one()
            conn.execute(
                text(
                    "INSERT INTO projects (id, name, annotation_schema, settings, workspace_id, "
                    "created_at, updated_at) VALUES (1, 'MigProj', '{}', '{}', :ws, :now, :now)"
                ),
                {"ws": ws_id, "now": NOW},
            )
            conn.execute(
                text(
                    "INSERT INTO task_definitions "
                    "(id, project_id, key, name, created_at, updated_at) "
                    "VALUES (1, 1, 'cls', 'Classification', :now, :now)"
                ),
                {"now": NOW},
            )
            conn.execute(
                text(
                    "INSERT INTO task_versions "
                    "(id, project_id, task_definition_id, version_number, "
                    "task_kind, input_schema, output_schema, label_rules, annotation_ui, metrics, "
                    "trainer_compatibility, content_hash, created_at, updated_at) "
                    "VALUES (1, 1, 1, 1, 'classification', '{}', '{}', '{}', '{}', '[]', '[]', "
                    "'h1', :now, :now)"
                ),
                {"now": NOW},
            )
            conn.execute(
                text(
                    "INSERT INTO datasets "
                    "(id, project_id, name, source_type, purposes, created_at, "
                    "updated_at) VALUES (1, 1, 'DS', 'upload', '[]', :now, :now)"
                ),
                {"now": NOW},
            )
            conn.execute(
                text(
                    "INSERT INTO dataset_versions (id, project_id, dataset_id, version_number, "
                    "source_revision, source_format, data_schema, provenance, license_info, "
                    "content_hash, item_count, created_at, updated_at) "
                    "VALUES (1, 1, 1, 1, 'r1', 'csv', '{}', '{}', '{}', 'h2', 0, :now, :now)"
                ),
                {"now": NOW},
            )
            conn.execute(
                text(
                    "INSERT INTO split_maps (id, project_id, dataset_version_id, name, strategy, "
                    "seed, assignments, protected_splits, content_hash, created_at, updated_at) "
                    "VALUES (1, 1, 1, 'sm1', 'explicit', 42, '{}', '[\"test\"]', 'h3', :now, :now)"
                ),
                {"now": NOW},
            )
            conn.execute(
                text(
                    "INSERT INTO learning_cycles (id, project_id, name, sequence, goal, status, "
                    "current_stage, task_version_id, source_dataset_version_id, feedback_sources, "
                    "metadata, created_at, updated_at) "
                    "VALUES (1, 1, 'Cycle 1', 1, 'reannotate', 'planned', 'pool', "
                    "1, 1, '[]', '{}', :now, :now)"
                ),
                {"now": NOW},
            )
            conn.execute(
                text(
                    "INSERT INTO selection_runs (id, project_id, cycle_id, dataset_version_id, "
                    "task_version_id, split_map_id, strategy, parameters, "
                    "eligibility_filter, seed, status, created_at, updated_at) "
                    "VALUES (1, 1, 1, 1, 1, 1, 'random', '{}', '{}', 42, 'planned', :now, :now)"
                ),
                {"now": NOW},
            )

        upgraded = _run_alembic("upgrade", CURRENT_REVISION, database_url=database_url)
        assert upgraded.returncode == 0, upgraded.stderr

        inspector = inspect(engine)
        assert "pool_policy" in {col["name"] for col in inspector.get_columns("split_maps")}
        assert "operating_mode" in {col["name"] for col in inspector.get_columns("learning_cycles")}
        assert "operating_mode" in {col["name"] for col in inspector.get_columns("selection_runs")}
        assert "ix_learning_cycles_operating_mode" in {
            idx["name"] for idx in inspector.get_indexes("learning_cycles")
        }
        assert "ix_selection_runs_operating_mode" in {
            idx["name"] for idx in inspector.get_indexes("selection_runs")
        }

        with engine.connect() as conn:
            sm_policy = conn.execute(
                text("SELECT pool_policy FROM split_maps WHERE id = 1")
            ).scalar_one()
            lc_mode = conn.execute(
                text("SELECT operating_mode FROM learning_cycles WHERE id = 1")
            ).scalar_one()
            sr_mode = conn.execute(
                text("SELECT operating_mode FROM selection_runs WHERE id = 1")
            ).scalar_one()
            assert sm_policy in ("{}", {})
            assert lc_mode == "rapid_exploration"
            assert sr_mode == "rapid_exploration"

        downgraded = _run_alembic("downgrade", PREVIOUS_REVISION, database_url=database_url)
        assert downgraded.returncode == 0, downgraded.stderr

        inspector = inspect(engine)
        sm_cols = {col["name"] for col in inspector.get_columns("split_maps")}
        lc_cols = {col["name"] for col in inspector.get_columns("learning_cycles")}
        sr_cols = {col["name"] for col in inspector.get_columns("selection_runs")}
        assert "pool_policy" not in sm_cols
        assert "operating_mode" not in lc_cols
        assert "operating_mode" not in sr_cols

        reupgraded = _run_alembic("upgrade", "head", database_url=database_url)
        assert reupgraded.returncode == 0, reupgraded.stderr

        register_models()
        with engine.connect() as conn:
            diffs = compare_metadata(MigrationContext.configure(conn), Base.metadata)
            assert diffs == []
    finally:
        engine.dispose()


def test_pool_policy_check_and_reserve_propagate_to_holdout_queries_and_document_shield(
    client, db
):
    from al_medlit.corpus.models import Document
    from al_medlit.workflow.services.holdout_queries import workflow_protected_document_exists
    from al_medlit.workflow.services.holdouts import (
        protected_dataset_item_ids,
        source_split_constraints,
    )
    from tests.test_workflow_ingestion_selection import _create_feedback_set

    project = _create_project(client, "pool-policy-holdout-propagation")
    project_id = project["id"]
    task_version = _create_task_version(client, project_id)

    # Create 3 project corpus documents and snapshot them into DatasetVersion v1
    docs = []
    for key, text_body in [("work", "Work doc"), ("chk", "Check doc"), ("res", "Reserve doc")]:
        resp = client.post(
            "/api/documents",
            json={
                "project_id": project_id,
                "external_id": f"ext-{key}",
                "title": f"Title {key}",
                "text": text_body,
            },
        )
        assert resp.status_code == 200, resp.text
        docs.append(resp.json())

    dataset = _create_dataset(client, project_id, "Corpus 3-pool", "project_corpus")
    snap = client.post(
        f"/api/projects/{project_id}/datasets/{dataset['id']}/versions/project-corpus"
    )
    assert snap.status_code == 201, snap.text
    dv = snap.json()
    items_json = client.get(
        "/api/datasets/items",
        params={"project_id": project_id, "dataset_version_id": dv["id"]},
    ).json()
    key_work = f"project-document:{docs[0]['id']}"
    key_check = f"project-document:{docs[1]['id']}"
    key_reserve = f"project-document:{docs[2]['id']}"
    item_by_key = {item["stable_key"]: item for item in items_json}

    # Governed SplitMap uses ONLY pool_policy check_splits / reserve_splits (protected_splits=[])
    gov_split = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": project_id,
            "dataset_version_id": dv["id"],
            "name": "pool-policy-only-holdouts",
            "strategy": "explicit",
            "assignments": {
                key_work: "train",
                key_check: "validation",
                key_reserve: "reserve",
            },
            "protected_splits": [],
            "pool_policy": {
                "working_splits": ["train"],
                "check_splits": ["validation"],
                "reserve_splits": ["reserve"],
            },
        },
    )
    assert gov_split.status_code == 201, gov_split.text

    orm_items = (
        db.query(models.DatasetItem)
        .filter(models.DatasetItem.dataset_version_id == dv["id"])
        .all()
    )
    prot_ids = protected_dataset_item_ids(db, orm_items, task_version["id"])
    assert prot_ids == {item_by_key[key_check]["id"], item_by_key[key_reserve]["id"]}

    # workflow_protected_document_exists must match check & reserve documents
    matched_doc_ids = {
        doc_id
        for (doc_id,) in db.query(Document.id)
        .filter(
            Document.project_id == project_id,
            workflow_protected_document_exists(db, Document),
        )
        .all()
    }
    assert matched_doc_ids == {docs[1]["id"], docs[2]["id"]}

    # Assisted full-dataset round must reject check/reserve items before persisting
    context = {
        "project": project,
        "task_version": task_version,
        "dataset_version": dv,
        "item_by_key": item_by_key,
        "split_map": gov_split.json(),
    }
    fb_set = _create_feedback_set(
        client,
        context,
        [
            {"dataset_item_id": item["id"], "output": "pos", "score": 0.8}
            for item in items_json
        ],
    )
    assisted_round = client.post(
        "/api/rounds",
        json={
            "project_id": project_id,
            "name": "Assisted leak attempt",
            "dataset_version_id": dv["id"],
            "task_version_id": task_version["id"],
            "feedback_set_version_id": fb_set["id"],
            "assistance_policy": "immediate_suggestions",
            "reannotation_mode": "full_dataset",
            "open_to_all_annotators": True,
        },
    )
    assert assisted_round.status_code == 422, assisted_round.text
    assert "protect" in assisted_round.json()["detail"].lower()

    # Alternate SplitMap with empty protected_splits/pool_policy still cannot leak check/reserve
    alt_split = models.SplitMap(
        project_id=project_id,
        dataset_version_id=dv["id"],
        name="ungoverned-alternate",
        strategy="manual",
        seed=1,
        assignments={
            key_work: "pool",
            key_check: "pool",
            key_reserve: "pool",
        },
        protected_splits=[],
        pool_policy={},
        content_hash="b" * 64,
    )
    db.add(alt_split)
    db.commit()
    db.refresh(alt_split)

    alt_run = client.post(
        "/api/selection-runs",
        json={
            "project_id": project_id,
            "dataset_version_id": dv["id"],
            "task_version_id": task_version["id"],
            "split_map_id": alt_split.id,
            "strategy": "all",
        },
    )
    assert alt_run.status_code == 201, alt_run.text
    alt_mat = client.post(
        f"/api/projects/{project_id}/selection-runs/{alt_run.json()['id']}/materialize"
    )
    assert alt_mat.status_code == 201, alt_mat.text
    assert [i["dataset_item_id"] for i in alt_mat.json()["items"]] == [
        item_by_key[key_work]["id"]
    ]

    # Attach a TrainingDatasetVersion to gov_split and verify source_split_constraints
    # treats check_splits ('validation') and reserve_splits ('reserve') as protected!
    tdv = models.TrainingDatasetVersion(
        project_id=project_id,
        name="governed-tdv",
        version_number=1,
        dataset_version_id=dv["id"],
        task_version_id=task_version["id"],
        label_set_version_ids=[],
        split_map_id=gov_split.json()["id"],
        composition=[],
        preprocessing={"input_field": "text"},
        content_hash="c" * 64,
    )
    db.add(tdv)
    db.commit()

    orm_dv = db.get(models.DatasetVersion, dv["id"])
    constraints = source_split_constraints(
        db, orm_dv, orm_items, task_version["id"], prepared_only=True
    )
    assert constraints[key_check] == {"test"}
    assert constraints[key_reserve] == {"test"}
    assert "test" not in constraints[key_work]


def test_workflow_protected_document_exists_matches_literal_test_split_even_with_empty_policies(
    client, db
):
    from al_medlit.corpus.models import Document
    from al_medlit.workflow.services.holdout_queries import workflow_protected_document_exists

    project = _create_project(client, "literal-test-split-doc-shield")
    project_id = project["id"]
    docs = []
    for key in ("pool", "test"):
        resp = client.post(
            "/api/documents",
            json={
                "project_id": project_id,
                "external_id": f"doc-{key}",
                "title": f"Doc {key}",
                "text": f"Body {key}",
            },
        )
        assert resp.status_code == 200, resp.text
        docs.append(resp.json())

    dataset = _create_dataset(client, project_id, "Literal test corpus", "project_corpus")
    snap = client.post(
        f"/api/projects/{project_id}/datasets/{dataset['id']}/versions/project-corpus"
    )
    assert snap.status_code == 201, snap.text
    dv = snap.json()

    key_pool = f"project-document:{docs[0]['id']}"
    key_test = f"project-document:{docs[1]['id']}"
    split_resp = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": project_id,
            "dataset_version_id": dv["id"],
            "name": "empty-protected-literal-test",
            "strategy": "explicit",
            "assignments": {key_pool: "pool", key_test: "test"},
            "protected_splits": [],
            "pool_policy": {},
        },
    )
    assert split_resp.status_code == 201, split_resp.text

    matched_ids = {
        doc_id
        for (doc_id,) in db.query(Document.id)
        .filter(
            Document.project_id == project_id,
            workflow_protected_document_exists(db, Document),
        )
        .all()
    }
    assert matched_ids == {docs[1]["id"]}


def test_create_training_dataset_version_succeeds_with_pool_policy_check_and_reserve_splits(
    client, db
):
    from al_medlit.auth.models import User

    project = _create_project(client, "real-tdv-with-pool-policy-check-splits")
    project_id = project["id"]
    task_version = _create_task_version(client, project_id)
    dataset = _create_dataset(client, project_id, "Labeled 3-pool", "upload")
    upload = client.post(
        f"/api/projects/{project_id}/datasets/{dataset['id']}/versions/upload",
        data={"source_format": "csv", "stable_key_field": "id"},
        files={
            "file": (
                "data.csv",
                b"id,text,label\nt1,Train text,pos\nc1,Check text,neg\nr1,Reserve text,pos\n",
                "text/csv",
            )
        },
    )
    assert upload.status_code == 201, upload.text
    dv = upload.json()

    label_resp = client.post(
        "/api/datasets/label-sets/imported-field",
        json={
            "project_id": project_id,
            "dataset_version_id": dv["id"],
            "task_version_id": task_version["id"],
            "name": "Imported labels",
            "label_field": "label",
        },
    )
    assert label_resp.status_code == 201, label_resp.text
    label_set = label_resp.json()

    split_resp = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": project_id,
            "dataset_version_id": dv["id"],
            "name": "three-pool-for-training",
            "strategy": "explicit",
            "assignments": {"t1": "train", "c1": "validation", "r1": "test"},
            "protected_splits": ["test"],
            "pool_policy": {
                "working_splits": ["train"],
                "check_splits": ["validation"],
            },
        },
    )
    assert split_resp.status_code == 201, split_resp.text
    split_map = split_resp.json()

    actor = db.query(User).filter(User.username == "tester").one()
    tdv = service.create_training_dataset_version(
        db,
        schemas.TrainingDatasetVersionCreate(
            project_id=project_id,
            name="Governed 3-pool training version",
            dataset_version_id=dv["id"],
            task_version_id=task_version["id"],
            label_set_version_ids=[label_set["id"]],
            split_map_id=split_map["id"],
            preprocessing={"input_field": "text", "target_field": "label"},
        ),
        actor,
    )
    assert tdv.id is not None
    assert tdv.split_map_id == split_map["id"]


def test_prepare_training_dataset_directly_from_three_pool_working_check_reserve_split_map(
    client, db
):
    project = _create_project(client, "prepare-from-working-check-reserve")
    project_id = project["id"]
    task_def = client.post(
        "/api/tasks",
        json={"project_id": project_id, "key": "cls-3pool", "name": "Cls 3-Pool"},
    ).json()
    task_version = client.post(
        "/api/tasks/versions",
        json={
            "project_id": project_id,
            "task_definition_id": task_def["id"],
            "task_kind": "classification",
            "input_schema": {
                "type": "object",
                "required": ["text"],
                "properties": {"text": {"type": "string", "minLength": 1}},
                "additionalProperties": False,
            },
            "output_schema": {"type": "string", "enum": ["pos", "neg"]},
        },
    ).json()

    dataset = _create_dataset(client, project_id, "Three pool prepare source", "upload")
    dv = client.post(
        "/api/datasets/versions",
        json={
            "project_id": project_id,
            "dataset_id": dataset["id"],
            "source_revision": "v1",
            "source_format": "jsonl",
            "items": [
                {"stable_key": "w1", "payload": {"text": "Working text one", "label": "pos"}},
                {"stable_key": "w2", "payload": {"text": "Working text two", "label": "neg"}},
                {"stable_key": "c1", "payload": {"text": "Check text one", "label": "pos"}},
                {"stable_key": "r1", "payload": {"text": "Reserve text one", "label": "neg"}},
            ],
        },
    ).json()

    split_resp = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": project_id,
            "dataset_version_id": dv["id"],
            "name": "working-check-reserve-source",
            "strategy": "explicit",
            "assignments": {
                "w1": "working",
                "w2": "working",
                "c1": "check",
                "r1": "reserve",
            },
            "protected_splits": [],
            "pool_policy": {
                "working_splits": ["working"],
                "check_splits": ["check"],
                "reserve_splits": ["reserve"],
            },
        },
    )
    assert split_resp.status_code == 201, split_resp.text
    split_map = split_resp.json()

    prep_resp = client.post(
        f"/api/projects/{project_id}/training-datasets/prepare",
        json={
            "name": "Prepared from 3-pool",
            "task_version_id": task_version["id"],
            "sources": [
                {
                    "dataset_version_id": dv["id"],
                    "label_field": "label",
                    "split_map_id": split_map["id"],
                }
            ],
            "idempotency_key": "prep-3-pool-direct",
        },
    )
    assert prep_resp.status_code == 201, prep_resp.text
    prepared_tdv = prep_resp.json()["training_dataset_version"]
    prepared_split = db.get(models.SplitMap, prepared_tdv["split_map_id"])
    prepared_items = (
        db.query(models.DatasetItem)
        .filter(models.DatasetItem.dataset_version_id == prepared_tdv["dataset_version_id"])
        .all()
    )
    by_text = {
        item.payload["text"]: prepared_split.assignments[item.stable_key]
        for item in prepared_items
    }
    assert by_text["Check text one"] == "test"
    assert by_text["Reserve text one"] == "test"
    assert {by_text["Working text one"], by_text["Working text two"]} == {"train", "validation"}


def test_prepare_training_dataset_series_update_from_parent_with_pool_policy_check_splits(
    client, db
):
    from al_medlit.auth.models import User

    project = _create_project(client, "prepare-series-update-check-splits")
    project_id = project["id"]
    task_def = client.post(
        "/api/tasks",
        json={"project_id": project_id, "key": "cls-series", "name": "Cls Series"},
    ).json()
    task_version = client.post(
        "/api/tasks/versions",
        json={
            "project_id": project_id,
            "task_definition_id": task_def["id"],
            "task_kind": "classification",
            "input_schema": {
                "type": "object",
                "required": ["text"],
                "properties": {"text": {"type": "string", "minLength": 1}},
                "additionalProperties": False,
            },
            "output_schema": {"type": "string", "enum": ["pos", "neg"]},
        },
    ).json()

    dataset = _create_dataset(client, project_id, "Evolving 3-pool dataset", "upload")
    dv1 = client.post(
        "/api/datasets/versions",
        json={
            "project_id": project_id,
            "dataset_id": dataset["id"],
            "source_revision": "v1",
            "source_format": "jsonl",
            "items": [
                {"stable_key": "t1", "payload": {"text": "Parent train item"}},
                {"stable_key": "c1", "payload": {"text": "Parent check item"}},
                {"stable_key": "r1", "payload": {"text": "Parent reserve item"}},
            ],
        },
    ).json()

    actor = db.query(User).filter(User.username == "tester").one()
    ls1 = service.create_label_set_version(
        db,
        schemas.LabelSetVersionCreate(
            project_id=project_id,
            dataset_version_id=dv1["id"],
            task_version_id=task_version["id"],
            name="Parent labels",
            source_kind="imported",
            labels={"t1": "pos", "c1": "neg", "r1": "pos"},
        ),
        actor,
    )
    sm1 = client.post(
        "/api/datasets/split-maps",
        json={
            "project_id": project_id,
            "dataset_version_id": dv1["id"],
            "name": "parent-governed-split",
            "strategy": "explicit",
            "assignments": {"t1": "train", "c1": "validation", "r1": "test"},
            "protected_splits": ["test"],
            "pool_policy": {
                "working_splits": ["train"],
                "check_splits": ["validation"],
            },
        },
    ).json()
    parent_tdv = service.create_training_dataset_version(
        db,
        schemas.TrainingDatasetVersionCreate(
            project_id=project_id,
            name="Governed series",
            dataset_version_id=dv1["id"],
            task_version_id=task_version["id"],
            label_set_version_ids=[ls1.id],
            split_map_id=sm1["id"],
            preprocessing={"input_field": "text"},
        ),
        actor,
    )

    dv2 = client.post(
        "/api/datasets/versions",
        json={
            "project_id": project_id,
            "dataset_id": dataset["id"],
            "source_revision": "v2",
            "source_format": "jsonl",
            "items": [
                {"stable_key": "t1", "payload": {"text": "Parent train item", "label": "pos"}},
                {"stable_key": "c1", "payload": {"text": "Parent check item", "label": "neg"}},
                {"stable_key": "r1", "payload": {"text": "Parent reserve item", "label": "pos"}},
                {"stable_key": "n1", "payload": {"text": "New validation item", "label": "neg"}},
            ],
        },
    ).json()

    update_resp = client.post(
        f"/api/projects/{project_id}/training-datasets/prepare",
        json={
            "name": "Governed series",
            "training_dataset_id": parent_tdv.training_dataset_id,
            "task_version_id": task_version["id"],
            "parent_version_id": parent_tdv.id,
            "sources": [{"dataset_version_id": dv2["id"], "label_field": "label"}],
            "idempotency_key": "prep-3-pool-update-v2",
        },
    )
    assert update_resp.status_code == 201, update_resp.text
    child_tdv = update_resp.json()["training_dataset_version"]
    assert child_tdv["version_number"] == 2
    child_split = db.get(models.SplitMap, child_tdv["split_map_id"])
    child_items = (
        db.query(models.DatasetItem)
        .filter(models.DatasetItem.dataset_version_id == child_tdv["dataset_version_id"])
        .all()
    )
    by_text = {
        item.payload["text"]: child_split.assignments[item.stable_key]
        for item in child_items
    }
    assert by_text["Parent train item"] == "train"
    assert by_text["Parent check item"] == "test"
    assert by_text["Parent reserve item"] == "test"
    assert by_text["New validation item"] == "validation"


def test_training_run_execution_supports_governed_three_pool_split_maps(db, monkeypatch):
    from al_medlit.training.evaluators.contracts import EvaluatorPluginRegistry
    from al_medlit.training.run_execution import (
        _load_pinned_run,
        _protected_test_evaluation_input,
        _training_input,
        execute_training_run,
    )
    from al_medlit.training.trainers.contracts import TrainerPluginRegistry
    from tests.test_training_run_execution import (
        FakeEvaluator,
        FakeTrainer,
        MemoryObjectStorage,
        _training_run_fixture,
    )

    monkeypatch.setenv("AL_MEDLIT_WORKER_IMAGE_DIGEST", "a" * 64)
    storage = MemoryObjectStorage()
    scope = _training_run_fixture(
        db,
        storage=storage,
        suffix="three-pool-exec",
    )

    # 1. 3-pool SplitMap with working/check/reserve + train/test and protected_splits=[]
    ds = service.create_dataset(
        db,
        schemas.DatasetCreate(
            project_id=scope.project.id,
            name="Three-pool run execution dataset",
            source_type="upload",
        ),
        scope.actor,
    )
    dv = service.create_dataset_version(
        db,
        schemas.DatasetVersionCreate(
            project_id=scope.project.id,
            dataset_id=ds.id,
            source_revision="v1",
            source_format="jsonl",
            items=[
                schemas.DatasetItemCreate(stable_key="tr1", payload={"text": "train item"}),
                schemas.DatasetItemCreate(stable_key="wk1", payload={"text": "working item"}),
                schemas.DatasetItemCreate(stable_key="ck1", payload={"text": "check item"}),
                schemas.DatasetItemCreate(stable_key="rv1", payload={"text": "reserve item"}),
                schemas.DatasetItemCreate(stable_key="te1", payload={"text": "test item"}),
            ],
        ),
        scope.actor,
    )
    sm_three_pool = service.create_split_map(
        db,
        schemas.SplitMapCreate(
            project_id=scope.project.id,
            dataset_version_id=dv.id,
            name="three-pool-working-check-reserve",
            strategy="explicit",
            assignments={
                "tr1": "train",
                "wk1": "working",
                "ck1": "check",
                "rv1": "reserve",
                "te1": "test",
            },
            protected_splits=[],
            pool_policy={
                "working_splits": ["train", "working"],
                "check_splits": ["check"],
                "reserve_splits": ["reserve", "test"],
            },
        ),
        scope.actor,
    )
    ls_all = service.create_label_set_version(
        db,
        schemas.LabelSetVersionCreate(
            project_id=scope.project.id,
            dataset_version_id=dv.id,
            task_version_id=scope.task.id,
            name="all-labeled-3pool",
            source_kind="imported",
            labels={
                "tr1": {"label": "positive"},
                "wk1": {"label": "negative"},
                "ck1": {"label": "positive"},
                "rv1": {"label": "negative"},
                "te1": {"label": "positive"},
            },
        ),
        scope.actor,
    )
    tdv_three_pool = service.create_training_dataset_version(
        db,
        schemas.TrainingDatasetVersionCreate(
            project_id=scope.project.id,
            name="tdv-working-check-reserve",
            dataset_version_id=dv.id,
            task_version_id=scope.task.id,
            label_set_version_ids=[ls_all.id],
            split_map_id=sm_three_pool.id,
        ),
        scope.actor,
    )
    run_three_pool = service.create_training_run(
        db,
        schemas.TrainingRunCreate(
            project_id=scope.project.id,
            registered_model_id=scope.registered.id,
            task_version_id=scope.task.id,
            training_dataset_version_id=tdv_three_pool.id,
            recipe_version_id=scope.recipe_version.id,
            environment_id=scope.environment.id,
            storage_policy_id=scope.storage_policy.id,
            idempotency_key="run-three-pool-wcr",
            evaluation_plan={"splits": ["test"], "metrics": ["accuracy"]},
            config=scope.run.config,
            seed=42,
            artifact_reservation_bytes=1024 * 1024,
        ),
        scope.actor,
    )

    pinned_wcr = _load_pinned_run(db, run_three_pool)
    ti_wcr = _training_input(
        db,
        pinned_wcr,
        {"target_field": "label"},
        base_model=None,
    )
    assert [row["text"] for row in ti_wcr.rows] == ["train item"]
    assert ti_wcr.validation_rows == ()

    eval_in_wcr = _protected_test_evaluation_input(
        db,
        pinned_wcr,
        {"target_field": "label"},
        ti_wcr,
        model_fingerprint="f" * 64,
    )
    assert [row["text"] for row in eval_in_wcr.rows] == ["test item"]

    trainer = FakeTrainer(
        key="sklearn_tfidf",
        recipe_key="tfidf_logistic_regression",
        runtime_class="classical-cpu",
        output_name="model.skops",
    )
    trainers = TrainerPluginRegistry()
    trainers.register(trainer)
    evaluators = EvaluatorPluginRegistry()
    evaluators.register(
        FakeEvaluator(recipe_key="tfidf_logistic_regression", trainer=trainer)
    )
    completed = execute_training_run(
        db,
        storage,
        training_run_id=run_three_pool.id,
        trainer_registry=trainers,
        evaluator_registry=evaluators,
    )
    assert completed.status == "succeeded"

    # 2. SplitMap with check_splits=["validation"] and reserve_splits=["test"] (protected_splits=[])
    dv2 = service.create_dataset_version(
        db,
        schemas.DatasetVersionCreate(
            project_id=scope.project.id,
            dataset_id=ds.id,
            source_revision="v2",
            source_format="jsonl",
            items=[
                schemas.DatasetItemCreate(stable_key="t1", payload={"text": "train v2"}),
                schemas.DatasetItemCreate(stable_key="c1", payload={"text": "check val v2"}),
                schemas.DatasetItemCreate(stable_key="r1", payload={"text": "reserve test v2"}),
            ],
        ),
        scope.actor,
    )
    sm_check_val = service.create_split_map(
        db,
        schemas.SplitMapCreate(
            project_id=scope.project.id,
            dataset_version_id=dv2.id,
            name="check-splits-validation",
            strategy="explicit",
            assignments={"t1": "train", "c1": "validation", "r1": "test"},
            protected_splits=[],
            pool_policy={
                "working_splits": ["train"],
                "check_splits": ["validation"],
                "reserve_splits": ["test"],
            },
        ),
        scope.actor,
    )
    # 2a. Unlabeled check item c1: validate_source_split_assignments & _protected_test_labels pass
    ls_unlabeled_check = service.create_label_set_version(
        db,
        schemas.LabelSetVersionCreate(
            project_id=scope.project.id,
            dataset_version_id=dv2.id,
            task_version_id=scope.task.id,
            name="train-and-reserve-only",
            source_kind="imported",
            labels={
                "t1": {"label": "positive"},
                "r1": {"label": "negative"},
            },
        ),
        scope.actor,
    )
    tdv_check_val = service.create_training_dataset_version(
        db,
        schemas.TrainingDatasetVersionCreate(
            project_id=scope.project.id,
            name="tdv-check-val-unlabeled",
            dataset_version_id=dv2.id,
            task_version_id=scope.task.id,
            label_set_version_ids=[ls_unlabeled_check.id],
            split_map_id=sm_check_val.id,
        ),
        scope.actor,
    )
    run_check_val = service.create_training_run(
        db,
        schemas.TrainingRunCreate(
            project_id=scope.project.id,
            registered_model_id=scope.registered.id,
            task_version_id=scope.task.id,
            training_dataset_version_id=tdv_check_val.id,
            recipe_version_id=scope.recipe_version.id,
            environment_id=scope.environment.id,
            storage_policy_id=scope.storage_policy.id,
            idempotency_key="run-check-val-unlabeled",
            evaluation_plan={"splits": ["test"], "metrics": ["accuracy"]},
            config=scope.run.config,
            seed=43,
            artifact_reservation_bytes=1024 * 1024,
        ),
        scope.actor,
    )
    pinned_cv = _load_pinned_run(db, run_check_val)
    ti_cv = _training_input(db, pinned_cv, {"target_field": "label"}, base_model=None)
    assert [row["text"] for row in ti_cv.rows] == ["train v2"]
    assert ti_cv.validation_rows == ()
    eval_cv = _protected_test_evaluation_input(
        db,
        pinned_cv,
        {"target_field": "label"},
        ti_cv,
        model_fingerprint="e" * 64,
    )
    assert [row["text"] for row in eval_cv.rows] == ["reserve test v2"]

    # 2b. Labeled check item c1 in check_splits=["validation"] MUST NOT leak into validation_rows
    ls_labeled_check = service.create_label_set_version(
        db,
        schemas.LabelSetVersionCreate(
            project_id=scope.project.id,
            dataset_version_id=dv2.id,
            task_version_id=scope.task.id,
            name="labeled-check-val-leak",
            source_kind="imported",
            labels={
                "t1": {"label": "positive"},
                "c1": {"label": "negative"},
                "r1": {"label": "negative"},
            },
        ),
        scope.actor,
    )
    tdv_leak = service.create_training_dataset_version(
        db,
        schemas.TrainingDatasetVersionCreate(
            project_id=scope.project.id,
            name="tdv-check-val-labeled",
            dataset_version_id=dv2.id,
            task_version_id=scope.task.id,
            label_set_version_ids=[ls_labeled_check.id],
            split_map_id=sm_check_val.id,
        ),
        scope.actor,
    )
    run_leak = service.create_training_run(
        db,
        schemas.TrainingRunCreate(
            project_id=scope.project.id,
            registered_model_id=scope.registered.id,
            task_version_id=scope.task.id,
            training_dataset_version_id=tdv_leak.id,
            recipe_version_id=scope.recipe_version.id,
            environment_id=scope.environment.id,
            storage_policy_id=scope.storage_policy.id,
            idempotency_key="run-check-val-labeled",
            evaluation_plan={"splits": ["test"], "metrics": ["accuracy"]},
            config=scope.run.config,
            seed=44,
            artifact_reservation_bytes=1024 * 1024,
        ),
        scope.actor,
    )
    pinned_leak = _load_pinned_run(db, run_leak)
    with pytest.raises(ValidationError, match="Protected split 'validation'"):
        _training_input(db, pinned_leak, {"target_field": "label"}, base_model=None)




