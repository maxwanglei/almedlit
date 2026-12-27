"""Regression tests for Phase 5 training temp cleanup, txn scope, and post-publish safety."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from test_training_run_execution import FakeTrainer, MemoryObjectStorage, _training_run_fixture

from al_medlit.core.database import Base, register_models
from al_medlit.core.exceptions import ConflictError
from al_medlit.model_artifacts.models import ArtifactPackage
from al_medlit.training import run_execution
from al_medlit.training.trainers.contracts import TrainerPluginRegistry
from al_medlit.workflow import models, schemas, service

BACKEND_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _worker_image_digest(monkeypatch):
    monkeypatch.setenv("AL_MEDLIT_WORKER_IMAGE_DIGEST", "a" * 64)


def _registry(trainer: FakeTrainer) -> TrainerPluginRegistry:
    registry = TrainerPluginRegistry()
    registry.register(trainer)
    return registry


def _wait_for_path(path: Path, process: subprocess.Popen, *, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while not path.exists():
        assert process.poll() is None, f"Process exited early with rc={process.returncode}"
        assert time.monotonic() < deadline, f"Timed out waiting for {path}"
        time.sleep(0.02)


def _setup_sqlite_training_run(tmp_path: Path, *, suffix: str) -> tuple[str, int, int]:
    database_url = f"sqlite:///{tmp_path / f'training_{suffix}.db'}"
    register_models()
    engine = create_engine(database_url)
    Base.metadata.create_all(engine)
    try:
        with Session(engine, autoflush=False) as db:
            scope = _training_run_fixture(db, storage=MemoryObjectStorage(), suffix=suffix)
            return database_url, scope.project.id, scope.run.id
    finally:
        engine.dispose()


def _base_subprocess_env(tmp_path: Path, database_url: str, tmpdir: Path) -> dict[str, str]:
    tmpdir.mkdir(parents=True, exist_ok=True)
    return {
        **os.environ,
        "AL_MEDLIT_DATABASE_URL": database_url,
        "AL_MEDLIT_WORKER_IMAGE_DIGEST": "a" * 64,
        "AL_MEDLIT_TRAINING_SUPERVISOR_POLL_SECONDS": "0.1",
        "AL_MEDLIT_TRAINING_TERMINATION_GRACE_SECONDS": "0.3",
        "TMPDIR": str(tmpdir),
        "PYTHONPATH": os.pathsep.join(
            [str(tmp_path), str(BACKEND_DIR), str(BACKEND_DIR / "tests")]
        ),
    }


def test_compute_sigterm_cleans_up_temp_directory(tmp_path):
    """SIGTERM on a compute worker must unwind finally blocks and delete al-medlit-run-*."""
    database_url, _project_id, run_id = _setup_sqlite_training_run(tmp_path, suffix="sigterm")
    engine = create_engine(database_url)
    try:
        with Session(engine, autoflush=False) as db:
            _, claimed = run_execution._claim_training_run(
                db, run_id, execution_token="sigterm-token"
            )
            assert claimed
    finally:
        engine.dispose()

    ready_marker = tmp_path / "compute_ready.txt"
    run_tmp = tmp_path / "run_tmp"
    (tmp_path / "sitecustomize.py").write_text(
        "import os, pathlib, time\n"
        "from test_training_run_execution import FakeTrainer, MemoryObjectStorage\n"
        "from al_medlit.training import trainers\n"
        "from al_medlit.training.trainers.contracts import TrainerPluginRegistry\n"
        "from al_medlit.core import storage\n"
        "class SleepingTrainer(FakeTrainer):\n"
        "    def train(self, *, destination, **kwargs):\n"
        "        pathlib.Path(os.environ['READY_MARKER']).write_text(str(destination.parent))\n"
        "        time.sleep(60)\n"
        "        return super().train(destination=destination, **kwargs)\n"
        "reg = TrainerPluginRegistry()\n"
        "reg.register(SleepingTrainer(\n"
        "    key='sklearn_tfidf', recipe_key='tfidf_logistic_regression',\n"
        "    runtime_class='classical-cpu', output_name='model.skops'))\n"
        "trainers.trainer_plugins = reg\n"
        "storage.get_object_storage = MemoryObjectStorage\n"
    )

    env = _base_subprocess_env(tmp_path, database_url, run_tmp)
    env["READY_MARKER"] = str(ready_marker)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "al_medlit.training.supervision",
            "compute",
            str(run_id),
            "sigterm-token",
        ],
        cwd=str(BACKEND_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        _wait_for_path(ready_marker, proc)
        run_dir = Path(ready_marker.read_text().strip())
        assert run_dir.exists()
        assert run_dir.name.startswith(f"al-medlit-run-{run_id}-")

        os.kill(proc.pid, signal.SIGTERM)
        proc.wait(timeout=15)

        assert not run_dir.exists(), f"Temp run dir leaked after SIGTERM: {run_dir}"
        leftovers = [entry.name for entry in run_tmp.iterdir() if entry.is_dir()]
        assert leftovers == [], f"Leftover temp dirs after SIGTERM: {leftovers}"
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)


def test_supervisor_cleans_up_temp_directory_even_when_compute_ignores_sigterm(tmp_path):
    """Even a SIGKILLed compute child must leave zero temp directories behind."""
    database_url, project_id, run_id = _setup_sqlite_training_run(tmp_path, suffix="sigkill")
    ready_marker = tmp_path / "sigkill_ready.txt"
    sup_tmp = tmp_path / "sup_tmp"

    (tmp_path / "sitecustomize.py").write_text(
        "import os, pathlib, signal, time\n"
        "from test_training_run_execution import FakeTrainer, MemoryObjectStorage\n"
        "from al_medlit.training import trainers\n"
        "from al_medlit.training.trainers.contracts import TrainerPluginRegistry\n"
        "from al_medlit.core import storage\n"
        "class IgnoringTrainer(FakeTrainer):\n"
        "    def train(self, *, destination, **kwargs):\n"
        "        signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "        pathlib.Path(os.environ['READY_MARKER']).write_text(str(destination.parent))\n"
        "        time.sleep(60)\n"
        "        return super().train(destination=destination, **kwargs)\n"
        "reg = TrainerPluginRegistry()\n"
        "reg.register(IgnoringTrainer(\n"
        "    key='sklearn_tfidf', recipe_key='tfidf_logistic_regression',\n"
        "    runtime_class='classical-cpu', output_name='model.skops'))\n"
        "trainers.trainer_plugins = reg\n"
        "storage.get_object_storage = MemoryObjectStorage\n"
    )

    env = _base_subprocess_env(tmp_path, database_url, sup_tmp)
    env["READY_MARKER"] = str(ready_marker)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from al_medlit.training.supervision import run_supervised_training; "
            f"run_supervised_training({run_id})",
        ],
        cwd=str(BACKEND_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    engine = create_engine(database_url)
    try:
        _wait_for_path(ready_marker, proc)
        run_dir = Path(ready_marker.read_text().strip())
        assert run_dir.exists()

        with Session(engine, autoflush=False) as db:
            service.transition_training_run(
                db,
                project_id,
                run_id,
                schemas.TrainingRunTransition(status="cancelled"),
            )
        proc.wait(timeout=15)

        assert not run_dir.exists(), f"Temp run dir leaked after SIGKILL: {run_dir}"
        leftovers = [entry.name for entry in sup_tmp.iterdir() if entry.is_dir()]
        assert leftovers == [], f"Leftover temp dirs after SIGKILL: {leftovers}"
    finally:
        engine.dispose()
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)


@pytest.mark.parametrize("base", [False, True])
def test_execute_training_run_closes_transaction_during_train(db, base):
    """db.in_transaction() must be False throughout plugin.train() for plain and base-model runs."""
    storage = MemoryObjectStorage()
    kwargs = dict(
        recipe_key="tfidf_logistic_regression",
        plugin_key="sklearn_tfidf",
        environment_class="classical-cpu",
    )
    if base:
        kwargs = dict(
            recipe_key="transformer_sequence_classification",
            plugin_key="huggingface_sequence",
            environment_class="transformer-cpu",
            with_base_model=True,
        )
    scope = _training_run_fixture(
        db,
        storage=storage,
        suffix="txn-base" if base else "txn-plain",
        **kwargs,
    )
    seen: dict[str, bool] = {}

    class InspectingTrainer(FakeTrainer):
        def train(self, **train_kwargs):
            seen["in_transaction_during_train"] = db.in_transaction()
            return super().train(**train_kwargs)

    trainer = InspectingTrainer(
        key=kwargs["plugin_key"],
        recipe_key=kwargs["recipe_key"],
        runtime_class=kwargs["environment_class"],
        output_name="model.safetensors" if base else "model.skops",
    )
    run = run_execution.execute_training_run(
        db,
        storage,
        training_run_id=scope.run.id,
        trainer_registry=_registry(trainer),
    )

    assert run.status == "succeeded"
    assert seen["in_transaction_during_train"] is False


def test_execute_training_run_rechecks_cancellation_after_train_without_publishing(
    db, testing_session_factory
):
    """If a run is cancelled while plugin.train() runs, post-train recheck stops before publish."""
    storage = MemoryObjectStorage()
    scope = _training_run_fixture(db, storage=storage, suffix="cancel-during-train")
    packages_before = db.query(ArtifactPackage).count()
    seen: dict[str, bool] = {}

    class CancellingTrainer(FakeTrainer):
        def train(self, **train_kwargs):
            seen["in_transaction_during_train"] = db.in_transaction()
            with testing_session_factory() as other_db:
                service.transition_training_run(
                    other_db,
                    scope.project.id,
                    scope.run.id,
                    schemas.TrainingRunTransition(status="cancelled"),
                )
            return super().train(**train_kwargs)

    trainer = CancellingTrainer(
        key="sklearn_tfidf",
        recipe_key="tfidf_logistic_regression",
        runtime_class="classical-cpu",
        output_name="model.skops",
    )

    with pytest.raises(ConflictError):
        run_execution.execute_training_run(
            db,
            storage,
            training_run_id=scope.run.id,
            trainer_registry=_registry(trainer),
        )

    assert seen["in_transaction_during_train"] is False
    db.expire_all()
    persisted = db.get(models.TrainingRun, scope.run.id)
    assert persisted is not None
    assert persisted.status == "cancelled"
    assert db.query(models.ModelVersion).count() == 0
    assert db.query(ArtifactPackage).count() == packages_before


def test_execute_training_run_preserves_succeeded_run_when_post_publish_cleanup_fails(
    db, monkeypatch
):
    """A cleanup exception after _finish_training_run commits must only log, never fail the run."""
    storage = MemoryObjectStorage()
    scope = _training_run_fixture(db, storage=storage, suffix="post-publish-cleanup")
    trainer = FakeTrainer(
        key="sklearn_tfidf",
        recipe_key="tfidf_logistic_regression",
        runtime_class="classical-cpu",
        output_name="model.skops",
    )

    real_rmtree = shutil.rmtree
    blocked_paths: list[Path] = []

    def flaky_rmtree(path, *args, **kwargs):
        path_obj = Path(path)
        if path_obj.name.startswith(f"al-medlit-run-{scope.run.id}-"):
            blocked_paths.append(path_obj)
            raise PermissionError(f"Simulated post-publish cleanup error for {path_obj}")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", flaky_rmtree)
    try:
        finished = run_execution.execute_training_run(
            db,
            storage,
            training_run_id=scope.run.id,
            trainer_registry=_registry(trainer),
        )
    finally:
        for path_obj in blocked_paths:
            if path_obj.exists():
                real_rmtree(path_obj, ignore_errors=True)

    assert blocked_paths, "Expected post-publish cleanup to attempt removing al-medlit-run-*"
    assert finished.status == "succeeded"
    assert finished.output_model_version_id is not None
    assert finished.failure_code is None
    db.expire_all()
    reloaded = db.get(models.TrainingRun, scope.run.id)
    assert reloaded is not None
    assert reloaded.status == "succeeded"
    assert reloaded.failure_code is None


def test_supervise_training_run_preserves_succeeded_run_on_post_commit_lease_loss(tmp_path):
    """Slow post-commit cleanup that triggers heartbeat False must not fail a succeeded run."""
    database_url, _project_id, run_id = _setup_sqlite_training_run(tmp_path, suffix="after-commit")
    after_commit_tmp = tmp_path / "after_commit_tmp"

    (tmp_path / "sitecustomize.py").write_text(
        "import shutil, time\n"
        "from pathlib import Path\n"
        "from test_training_run_execution import FakeTrainer, MemoryObjectStorage\n"
        "from al_medlit.training import trainers\n"
        "from al_medlit.training.trainers.contracts import TrainerPluginRegistry\n"
        "from al_medlit.core import storage\n"
        "reg = TrainerPluginRegistry()\n"
        "reg.register(FakeTrainer(\n"
        "    key='sklearn_tfidf', recipe_key='tfidf_logistic_regression',\n"
        "    runtime_class='classical-cpu', output_name='model.skops'))\n"
        "trainers.trainer_plugins = reg\n"
        "storage.get_object_storage = MemoryObjectStorage\n"
        "real_rmtree = shutil.rmtree\n"
        "def slow_rmtree(path, *args, **kwargs):\n"
        "    if Path(path).name.startswith('al-medlit-run-'):\n"
        "        time.sleep(1.2)\n"
        "    return real_rmtree(path, *args, **kwargs)\n"
        "shutil.rmtree = slow_rmtree\n"
    )

    env = _base_subprocess_env(tmp_path, database_url, after_commit_tmp)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from al_medlit.training.supervision import run_supervised_training; "
            f"run_supervised_training({run_id})",
        ],
        cwd=str(BACKEND_DIR),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert proc.returncode == 0, (
        f"Supervisor failed after run already succeeded (rc={proc.returncode}).\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    engine = create_engine(database_url)
    try:
        with Session(engine, autoflush=False) as db:
            run = db.get(models.TrainingRun, run_id)
            assert run is not None
            assert run.status == "succeeded"
            assert run.output_model_version_id is not None
            assert run.failure_code is None
    finally:
        engine.dispose()

    leftovers = [entry.name for entry in after_commit_tmp.iterdir() if entry.is_dir()]
    assert leftovers == [], f"Leftover temp dirs after post-commit race: {leftovers}"
