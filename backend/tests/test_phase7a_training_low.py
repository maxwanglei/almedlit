"""Regression tests for Phase 7A Slice 3 (training, compute, and scoring low fixes)."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import types
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy.orm import Session

from al_medlit.core.exceptions import ConflictError, ValidationError
from al_medlit.inference.models import InferenceRun
from al_medlit.model_artifacts import service as artifact_service
from al_medlit.model_artifacts.models import ArtifactPackage
from al_medlit.training import maintenance, remote_cleanup, runner
from al_medlit.training.artifact_loading import validate_executable_package
from al_medlit.training.compute.base import ComputeBackendError
from al_medlit.training.compute.slurm import InputTransferFile, SSHSlurmComputeBackend
from al_medlit.training.model_types.evidence_neural.config import EvidenceBiLSTMConfig
from al_medlit.training.model_types.evidence_neural.data import EvidenceTextDocument
from al_medlit.training.model_types.evidence_neural.vocabulary import (
    SEPARATOR_TOKEN,
    build_vocabulary,
)
from al_medlit.training.models import ComputeProfile
from al_medlit.training.run_execution import (
    _evaluation_plan_splits,
    _load_pinned_run,
    execute_training_run,
)
from al_medlit.training.trainers.contracts import TrainingInput
from al_medlit.training.trainers.sklearn_tfidf import SklearnTfidfTrainer
from al_medlit.workflow import models as workflow_models
from al_medlit.workflow import schemas as workflow_schemas
from al_medlit.workflow import service as workflow_service
from al_medlit.workflow.services.feedback_scoring import (
    _claim_feedback_scoring_run,
    _finalize_feedback_scoring_run,
    _mark_feedback_scoring_failed,
    execute_feedback_scoring_run,
    heartbeat_feedback_scoring_run,
    request_feedback_run_materialization,
)
from scripts import runtime_preflight, start_worker


def _make_slurm_profile(db: Session, *, project_id: int, user_id: int, name: str) -> ComputeProfile:
    profile = ComputeProfile(
        project_id=project_id,
        name=name,
        backend="ssh_slurm",
        config={},
        status="active",
        created_by_user_id=user_id,
    )
    db.add(profile)
    db.flush()
    return profile


def test_remote_cleanup_processes_oldest_first_and_skips_failing_runs(
    db: Session, object_storage, monkeypatch
):
    from test_inference_candidate_queries import _inference_scope

    now = datetime.now(UTC)
    scope = _inference_scope(db, run_status="failed")
    profile = _make_slurm_profile(
        db,
        project_id=scope.project.id,
        user_id=scope.user.id,
        name="slurm-cleanup-order",
    )
    scope.run.compute_profile_id = profile.id
    scope.run.completed_at = now - timedelta(days=8)

    # Create 99 more old failing runs plus one newer healthy run and one older-but-higher-ID run.
    failing_ids = [scope.run.id]
    for index in range(99):
        run = InferenceRun(
            project_id=scope.project.id,
            corpus_snapshot_id=scope.run.corpus_snapshot_id,
            checkpoint_id=scope.run.checkpoint_id,
            compute_profile_id=profile.id,
            name=f"failing-run-{index}",
            target_version_ids=scope.run.target_version_ids,
            window_config={},
            decoder_config={},
            status="failed",
            idempotency_key=f"failing-key-{index}",
            external_job_id=f"slurm:fail-{index}",
            completed_at=now - timedelta(days=8) + timedelta(seconds=index + 1),
            created_by_user_id=scope.user.id,
        )
        db.add(run)
        db.flush()
        failing_ids.append(run.id)

    oldest_high_id = InferenceRun(
        project_id=scope.project.id,
        corpus_snapshot_id=scope.run.corpus_snapshot_id,
        checkpoint_id=scope.run.checkpoint_id,
        compute_profile_id=profile.id,
        name="oldest-high-id",
        target_version_ids=scope.run.target_version_ids,
        window_config={},
        decoder_config={},
        status="failed",
        idempotency_key="oldest-high-id",
        external_job_id="slurm:oldest",
        completed_at=now - timedelta(days=20),
        created_by_user_id=scope.user.id,
    )
    healthy_newest = InferenceRun(
        project_id=scope.project.id,
        corpus_snapshot_id=scope.run.corpus_snapshot_id,
        checkpoint_id=scope.run.checkpoint_id,
        compute_profile_id=profile.id,
        name="healthy-101",
        target_version_ids=scope.run.target_version_ids,
        window_config={},
        decoder_config={},
        status="failed",
        idempotency_key="healthy-101",
        external_job_id="slurm:healthy",
        completed_at=now - timedelta(days=7, hours=1),
        created_by_user_id=scope.user.id,
    )
    db.add_all([oldest_high_id, healthy_newest])
    db.commit()

    failing_keys = {f"inference-{run_id}" for run_id in failing_ids}
    attempted: list[str] = []

    class FakeSlurmBackend(SSHSlurmComputeBackend):
        def __init__(self) -> None:
            pass

        def collect_scheduler_logs(self, *, job_key: str, output_root: Path) -> None:
            attempted.append(job_key)
            if job_key in failing_keys:
                raise ComputeBackendError("remote node unreachable")

        def cleanup_job_directory(self, job_key: str) -> None:
            if job_key in failing_keys:
                raise ComputeBackendError("remote node unreachable")

        def cleanup_expired_base_models(self) -> int:
            return 0

    monkeypatch.setattr(
        remote_cleanup,
        "build_compute_backend",
        lambda _profile: FakeSlurmBackend(),
    )

    # Oldest completed_at (even with a higher ID) must be cleaned first when limit=1.
    assert remote_cleanup.cleanup_remote_inference_jobs(db, object_storage, limit=1) == 1
    assert attempted == [f"inference-{oldest_high_id.id}"]

    # Pass 1 tries the 100 failing runs and backs them off; pass 2 skips them and cleans run 101.
    attempted.clear()
    pass1 = remote_cleanup.cleanup_remote_inference_jobs(db, object_storage, limit=100)
    pass2 = remote_cleanup.cleanup_remote_inference_jobs(db, object_storage, limit=100)
    pass3 = remote_cleanup.cleanup_remote_inference_jobs(db, object_storage, limit=100)

    assert [pass1, pass2, pass3] == [0, 1, 0]
    assert len(attempted) == 101
    assert attempted[-1] == f"inference-{healthy_newest.id}"

    db.expire_all()
    assert "remote_cleanup_completed_at" in db.get(InferenceRun, healthy_newest.id).metrics
    first_failed = db.get(InferenceRun, failing_ids[0])
    assert first_failed.metrics.get("remote_cleanup_failure_count") == 1
    assert first_failed.metrics.get("remote_cleanup_retry_after") is not None

    # After backoff elapses, failed runs become eligible to retry again.
    attempted.clear()
    retry_pass = remote_cleanup.cleanup_remote_inference_jobs(
        db,
        object_storage,
        limit=1,
        now=now + timedelta(hours=2),
    )
    assert retry_pass == 0
    assert attempted == [f"inference-{failing_ids[0]}"]


def test_cancel_after_publishing_trained_model_archives_package(db: Session, monkeypatch):
    from test_training_run_execution import (
        FakeTrainer,
        MemoryObjectStorage,
        TrainerPluginRegistry,
        _training_run_fixture,
    )

    monkeypatch.setenv("AL_MEDLIT_WORKER_IMAGE_DIGEST", "a" * 64)
    storage = MemoryObjectStorage()
    scope = _training_run_fixture(
        db,
        storage=storage,
        suffix="cancel-after-publish",
        evaluation_plan={"splits": ["validation"], "metrics": ["accuracy"]},
    )
    trainer = FakeTrainer(
        key="sklearn_tfidf",
        recipe_key="tfidf_logistic_regression",
        runtime_class="classical-cpu",
        output_name="model.skops",
    )
    trainers = TrainerPluginRegistry()
    trainers.register(trainer)

    orig_publish = artifact_service.publish_artifact_package
    cancelled_once = {"done": False}

    def cancel_immediately_after_publish(*args, **kwargs):
        package = orig_publish(*args, **kwargs)
        if not cancelled_once["done"] and package.package_kind == "trained_model":
            cancelled_once["done"] = True
            with Session(bind=db.get_bind()) as other:
                workflow_service.transition_training_run(
                    other,
                    scope.project.id,
                    scope.run.id,
                    workflow_schemas.TrainingRunTransition(status="cancelled"),
                )
        return package

    with pytest.raises(ConflictError):
        execute_training_run(
            db,
            storage,
            training_run_id=scope.run.id,
            trainer_registry=trainers,
            artifact_publisher=cancel_immediately_after_publish,
        )

    db.expire_all()
    run = db.get(workflow_models.TrainingRun, scope.run.id)
    assert run.status == "cancelled"
    assert run.output_model_version_id is None
    assert (
        db.query(workflow_models.ModelVersion)
        .filter_by(registered_model_id=scope.registered.id)
        .count()
        == 0
    )
    packages = (
        db.query(ArtifactPackage)
        .filter_by(project_id=scope.project.id, package_kind="trained_model")
        .all()
    )
    assert len(packages) == 1
    assert packages[0].retention is not None
    assert packages[0].retention.archived_at is not None
    with pytest.raises(ConflictError, match="archived"):
        validate_executable_package(packages[0], package_format="skops")


def test_cancel_after_promoting_candidate_archives_trained_model_and_records_candidate_dependency(
    db: Session, monkeypatch
):
    from test_training_evaluation_preflight import (
        EvaluatorPluginRegistry,
        FakeEvaluator,
        FakeTrainer,
        MemoryObjectStorage,
        TrainerPluginRegistry,
        _training_run_fixture,
    )

    monkeypatch.setenv("AL_MEDLIT_WORKER_IMAGE_DIGEST", "a" * 64)
    storage = MemoryObjectStorage()
    scope = _training_run_fixture(
        db,
        storage=storage,
        suffix="cancel-after-promote",
        evaluation_plan={"splits": ["test"], "metrics": ["accuracy"]},
    )
    trainer = FakeTrainer(
        key="sklearn_tfidf",
        recipe_key="tfidf_logistic_regression",
        runtime_class="classical-cpu",
        output_name="model.skops",
    )
    trainers = TrainerPluginRegistry()
    trainers.register(trainer)
    evaluators = EvaluatorPluginRegistry()
    evaluators.register(FakeEvaluator(recipe_key="tfidf_logistic_regression", trainer=trainer))

    orig_publish = artifact_service.publish_artifact_package
    cancelled_once = {"done": False}

    def cancel_after_promoted_publish(*args, **kwargs):
        package = orig_publish(*args, **kwargs)
        if not cancelled_once["done"] and package.package_kind == "trained_model":
            cancelled_once["done"] = True
            with Session(bind=db.get_bind()) as other:
                workflow_service.transition_training_run(
                    other,
                    scope.project.id,
                    scope.run.id,
                    workflow_schemas.TrainingRunTransition(status="cancelled"),
                )
        return package

    with pytest.raises(ConflictError):
        execute_training_run(
            db,
            storage,
            training_run_id=scope.run.id,
            trainer_registry=trainers,
            evaluator_registry=evaluators,
            artifact_publisher=cancel_after_promoted_publish,
        )

    db.expire_all()
    run = db.get(workflow_models.TrainingRun, scope.run.id)
    assert run.status == "cancelled"
    by_kind = {
        pkg.package_kind: pkg
        for pkg in db.query(ArtifactPackage)
        .filter(
            ArtifactPackage.project_id == scope.project.id,
            ArtifactPackage.package_kind.in_(("trained_model", "model_candidate")),
        )
        .all()
    }
    assert set(by_kind) == {"trained_model", "model_candidate"}
    # The promoted deployable trained_model package is archived and non-executable.
    promoted = by_kind["trained_model"]
    assert promoted.retention is not None
    assert promoted.retention.archived_at is not None
    with pytest.raises(ConflictError, match="archived"):
        validate_executable_package(promoted, package_format="skops")
    # Candidate remains protected by immutable lineage dependency until promoted/eval purge.
    cleanups = {
        entry["artifact_package_id"]: entry
        for entry in run.runtime_snapshot.get("abandoned_package_cleanups", [])
    }
    assert cleanups[promoted.id]["status"] == "archived"
    assert cleanups[by_kind["model_candidate"].id]["status"] == "protected"
    assert "package dependency" in cleanups[by_kind["model_candidate"].id]["reason"]


def test_start_worker_probes_actual_scratch_disk_and_fails_on_low_space(tmp_path, monkeypatch):
    actual_scratch = tmp_path / "fast-tmp" / "nested-does-not-exist"
    attempt_root = tmp_path / "attempt-locks" / "nested-attempt"
    report_path = tmp_path / "runtime-report.json"

    monkeypatch.setenv("AL_MEDLIT_RUNTIME_PROFILE", "classical-cpu")
    monkeypatch.setenv("AL_MEDLIT_WORKER_QUEUE", "classical-cpu")
    monkeypatch.setenv("AL_MEDLIT_WORKER_IMAGE_DIGEST", "a" * 64)
    monkeypatch.setenv("AL_MEDLIT_RUNTIME_REPORT_PATH", str(report_path))
    monkeypatch.setenv("AL_MEDLIT_LOCAL_ATTEMPT_ROOT", str(attempt_root))
    monkeypatch.setenv("TMPDIR", str(actual_scratch))

    observed_scratch_roots: list[str] = []
    monkeypatch.setattr(start_worker, "_run_security_checks", lambda: None)

    def spy_readiness(profile_key, *, scratch_root, worker_image_digest, **kwargs):
        observed_scratch_roots.append(str(scratch_root))
        return SimpleNamespace(ready=True)

    monkeypatch.setattr(start_worker, "collect_runtime_readiness", spy_readiness)
    monkeypatch.setattr(
        start_worker,
        "compute_profile_fragment",
        lambda report: {"ready": report.ready},
    )
    monkeypatch.setattr(start_worker.os, "execvp", lambda *_args: None)

    start_worker.main()

    assert observed_scratch_roots == [str(actual_scratch)]

    # Exercise real disk check: TMPDIR has too little free space while attempt_root has 10G.
    low_scratch = tmp_path / "low-scratch"
    low_scratch.mkdir()
    ok_attempts = tmp_path / "ok-attempts"
    ok_attempts.mkdir()
    monkeypatch.setenv("TMPDIR", str(low_scratch / "uncreated-subdir"))
    monkeypatch.setenv("AL_MEDLIT_LOCAL_ATTEMPT_ROOT", str(ok_attempts / "uncreated-subdir"))

    def real_readiness(profile_key, *, scratch_root, worker_image_digest):
        return runtime_preflight.collect_runtime_readiness(
            profile_key,
            scratch_root=scratch_root,
            worker_image_digest=worker_image_digest,
            storage_probe=lambda: True,
        )

    monkeypatch.setattr(start_worker, "collect_runtime_readiness", real_readiness)
    monkeypatch.setattr(
        start_worker,
        "compute_profile_fragment",
        runtime_preflight.compute_profile_fragment,
    )
    monkeypatch.setattr(runtime_preflight.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(runtime_preflight.importlib.metadata, "version", lambda _dist: "1.0.0")
    monkeypatch.setattr(
        runtime_preflight,
        "_probe_device",
        lambda _required: ("cpu", True, 16 * 1024**3),
    )

    low_usage = shutil._ntuple_diskusage(10 * 1024**3, 10 * 1024**3 - 1024, 1024)
    ok_usage = shutil._ntuple_diskusage(50 * 1024**3, 10 * 1024**3, 40 * 1024**3)

    def fake_disk_usage(path):
        resolved = Path(path).resolve()
        if resolved == low_scratch.resolve() or low_scratch.resolve() in resolved.parents:
            return low_usage
        return ok_usage

    monkeypatch.setattr(runtime_preflight.shutil, "disk_usage", fake_disk_usage)
    monkeypatch.setattr(shutil, "disk_usage", fake_disk_usage)

    with pytest.raises(SystemExit, match="not ready"):
        start_worker.main()
    written = json.loads(report_path.read_text(encoding="utf-8"))
    assert written["readiness_report"]["ready"] is False
    assert written["readiness_report"]["scratch_available_bytes"] == 1024


@pytest.mark.parametrize(
    "bad_plan",
    [
        {"splits": None},
        {"splits": 5},
        {"splits": "test"},
        {"splits": [None]},
        {"splits": [""]},
        {"splits": ["bogus"]},
        {"protected_splits": None},
        {"protected_splits": 5},
        {"protected_splits": "test"},
    ],
)
def test_null_and_invalid_evaluation_plan_splits_raise_validation_error(db: Session, bad_plan):
    from test_training_run_execution import MemoryObjectStorage, _training_run_fixture

    scope = _training_run_fixture(
        db,
        storage=MemoryObjectStorage(),
        suffix=f"bad-plan-{abs(hash(repr(bad_plan))) % 100000}",
        evaluation_plan={"splits": ["validation"], "metrics": ["accuracy"]},
    )

    with pytest.raises(ValidationError):
        workflow_service.create_training_run(
            db,
            workflow_schemas.TrainingRunCreate(
                project_id=scope.project.id,
                registered_model_id=scope.registered.id,
                task_version_id=scope.task.id,
                training_dataset_version_id=scope.training_dataset.id,
                recipe_version_id=scope.recipe_version.id,
                environment_id=scope.environment.id,
                storage_policy_id=scope.storage_policy.id,
                evaluation_plan=bad_plan,
                config=scope.run.config,
                seed=7,
                idempotency_key=f"bad-plan-key-{abs(hash(repr(bad_plan))) % 100000}",
            ),
            scope.actor,
        )

    # Also verify run_execution._evaluation_plan_splits rejects persisted invalid plans cleanly.
    scope.run.evaluation_plan = bad_plan
    db.flush()
    pinned = _load_pinned_run(db, scope.run)
    with pytest.raises(ValidationError):
        _evaluation_plan_splits(pinned)


def test_eager_scheduled_maintenance_runs_once_at_startup_despite_long_intervals(monkeypatch):
    from al_medlit.celery_app import app
    from al_medlit.training import tasks  # noqa: F401

    executed: list[tuple[float, str]] = []
    # Tick 1 (t+1s): short TestClient lifespan does not trigger sweeps;
    # Tick 2 (t+61s): all multi-hour tasks run once at startup;
    # Tick 3 (t+121s): none re-run before their 1h/6h/24h intervals elapse.
    clock = {"now": 1000.0}
    tick_times = [1001.0, 1061.0, 1121.0]

    class SteppingStopEvent:
        def __init__(self) -> None:
            self._index = 0
            self._stopped = False

        def wait(self, _timeout: float) -> bool:
            if self._index >= len(tick_times):
                self._stopped = True
                return True
            clock["now"] = tick_times[self._index]
            self._index += 1
            return False

        def is_set(self) -> bool:
            return self._stopped

    monkeypatch.setattr(maintenance.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(
        app.conf,
        "beat_schedule",
        {
            "cleanup-remote": {
                "task": "al_medlit.inference.cleanup_remote_jobs",
                "schedule": 24 * 60 * 60.0,
            },
            "gc-blobs": {
                "task": "al_medlit.model_artifacts.garbage_collect",
                "schedule": 6 * 60 * 60.0,
            },
            "expire-res": {
                "task": "al_medlit.model_artifacts.expire_reservations",
                "schedule": 60 * 60.0,
            },
        },
    )
    for name in (
        "al_medlit.inference.cleanup_remote_jobs",
        "al_medlit.model_artifacts.garbage_collect",
        "al_medlit.model_artifacts.expire_reservations",
    ):
        monkeypatch.setattr(
            app.tasks[name],
            "run",
            lambda task_name=name: executed.append((clock["now"], task_name)),
        )

    maintenance._run_eager_schedules(SteppingStopEvent())

    assert executed == [
        (1061.0, "al_medlit.inference.cleanup_remote_jobs"),
        (1061.0, "al_medlit.model_artifacts.garbage_collect"),
        (1061.0, "al_medlit.model_artifacts.expire_reservations"),
    ]


@pytest.mark.parametrize("corrupt_payload", [b"corrupt", b"CORRUPT-WEIGHTS!"])
def test_slurm_replaces_corrupt_cached_base_model_and_reuses_repaired_cache(
    tmp_path, corrupt_payload
):
    from pathlib import PurePosixPath

    from test_slurm_output_transfer import _backend

    payload = b"REAL-WEIGHTS-123"
    local_weights = tmp_path / "weights.bin"
    local_weights.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    item = InputTransferFile(
        relative_path="base-model/weights.bin",
        local_path=local_weights,
        checksum_sha256=digest,
        size_bytes=len(payload),
        cacheable_base_model=True,
    )
    cache_path = PurePosixPath("/scratch/al-medlit/.base-model-cache") / f"{digest}.bin"
    remote_files: dict[str, bytes] = {str(cache_path): corrupt_payload}
    stats = {"uploads": 0, "removals": 0}

    class FakeRemoteRunner:
        def run(self, argv: tuple[str, ...], **_kwargs) -> subprocess.CompletedProcess:
            if argv[0] == "scp":
                stats["uploads"] += 1
                source = Path(argv[-2])
                remote_target = argv[-1].split(":", 1)[1].strip("'")
                remote_files[remote_target] = source.read_bytes()
                return subprocess.CompletedProcess(argv, 0, "", "")
            remote_cmd = argv[-1]
            if remote_cmd.startswith("mkdir "):
                return subprocess.CompletedProcess(argv, 0, "", "")
            if remote_cmd.startswith("test -f "):
                target = remote_cmd.split("test -f ", 1)[1].strip("'")
                return subprocess.CompletedProcess(argv, 0 if target in remote_files else 1, "", "")
            if remote_cmd.startswith("stat "):
                target = remote_cmd.rsplit(" ", 1)[-1].strip("'")
                if target not in remote_files:
                    return subprocess.CompletedProcess(argv, 1, "", "missing")
                return subprocess.CompletedProcess(argv, 0, f"{len(remote_files[target])}\n", "")
            if remote_cmd.startswith("sha256sum ") or "sha256" in remote_cmd:
                target = remote_cmd.rsplit(" ", 1)[-1].strip("'")
                if target not in remote_files:
                    return subprocess.CompletedProcess(argv, 1, "", "missing")
                actual = hashlib.sha256(remote_files[target]).hexdigest()
                return subprocess.CompletedProcess(argv, 0, f"{actual}  {target}\n", "")
            if remote_cmd.startswith("mv "):
                parts = remote_cmd.split()
                src, dst = parts[-2].strip("'"), parts[-1].strip("'")
                remote_files[dst] = remote_files.pop(src)
                return subprocess.CompletedProcess(argv, 0, "", "")
            if remote_cmd.startswith("ln "):
                parts = remote_cmd.split()
                src, dst = parts[-2].strip("'"), parts[-1].strip("'")
                if dst in remote_files:
                    return subprocess.CompletedProcess(argv, 1, "", "exists")
                remote_files[dst] = remote_files[src]
                return subprocess.CompletedProcess(argv, 0, "", "")
            if remote_cmd.startswith("rm "):
                target = remote_cmd.rsplit(" ", 1)[-1].strip("'")
                if target == str(cache_path):
                    stats["removals"] += 1
                remote_files.pop(target, None)
                return subprocess.CompletedProcess(argv, 0, "", "")
            raise AssertionError(f"Unexpected remote command: {argv}")

    backend = _backend(tmp_path, FakeRemoteRunner())

    # First call repairs the corrupt cache entry.
    backend._ensure_cached_base_model(item, cache_path, job_key="job-1")
    assert stats == {"uploads": 1, "removals": 1}
    assert remote_files[str(cache_path)] == payload

    # Second call reuses the repaired cache without re-uploading or removing it.
    backend._ensure_cached_base_model(item, cache_path, job_key="job-2")
    assert stats == {"uploads": 1, "removals": 1}


def test_encode_sentence_caps_target_length_so_sentence_tokens_survive():
    long_target = " ".join(f"target{i}" for i in range(80))
    sentence_a = "the patient received aspirin daily with no adverse bleeding events"
    sentence_b = "the patient received placebo daily with severe rash symptoms"
    documents = (
        EvidenceTextDocument(
            document_id="doc-1",
            target_id=1,
            target_text=long_target,
            sentences=(sentence_a, sentence_b),
        ),
    )
    vocabulary = build_vocabulary(documents, EvidenceBiLSTMConfig())

    encoded_a = vocabulary.encode_sentence(
        target_text=long_target,
        sentence=sentence_a,
        max_tokens=64,
    )
    encoded_b = vocabulary.encode_sentence(
        target_text=long_target,
        sentence=sentence_b,
        max_tokens=64,
    )

    assert encoded_a != encoded_b
    sep_id = vocabulary.token_to_id()[SEPARATOR_TOKEN]
    sep_index = encoded_a.index(sep_id)
    # Target is capped to half of the non-marker budget, so all 10 sentence tokens survive.
    assert sep_index == 32
    assert len(encoded_a) == sep_index + 1 + 10

    long_sentence = " ".join(f"word{i}" for i in range(40))
    encoded_long = vocabulary.encode_sentence(
        target_text=long_target,
        sentence=long_sentence,
        max_tokens=64,
    )
    assert len(encoded_long) == 64
    assert len(encoded_long) - (encoded_long.index(sep_id) + 1) >= 30


def test_sentence_tagger_training_seeds_rng_before_building_head(tmp_path, monkeypatch):
    events: list[tuple] = []

    class _StopAfterBuild(RuntimeError):
        pass

    fake_torch = types.ModuleType("torch")
    fake_torch.manual_seed = lambda seed: events.append(("torch.manual_seed", seed))
    fake_torch.use_deterministic_algorithms = (
        lambda enabled, warn_only=False: events.append(
            ("torch.use_deterministic_algorithms", enabled, warn_only)
        )
    )
    fake_torch.cuda = SimpleNamespace(
        is_available=lambda: True,
        manual_seed_all=lambda seed: events.append(("torch.cuda.manual_seed_all", seed)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(
        runner.random,
        "seed",
        lambda seed: events.append(("random.seed", seed)),
    )

    from al_medlit.training.model_types.evidence_block_sentence_tagger import model as tagger_model

    def spy_build(config):
        events.append(("build_sentence_tagger", config.seed))
        raise _StopAfterBuild()

    monkeypatch.setattr(tagger_model, "build_sentence_tagger", spy_build)

    dataset_path = tmp_path / "dataset.jsonl"
    dataset_path.write_text("", encoding="utf-8")

    with pytest.raises(_StopAfterBuild):
        runner._train_real_checkpoint(
            tmp_path / "checkpoint",
            dataset_path=dataset_path,
            target_version_id=None,
            raw_config={"base_model_asset_id": 1, "seed": 1337, "deterministic": True},
        )

    assert events == [
        ("random.seed", 1337),
        ("torch.manual_seed", 1337),
        ("torch.cuda.manual_seed_all", 1337),
        ("torch.use_deterministic_algorithms", True, True),
        ("build_sentence_tagger", 1337),
    ]


@pytest.mark.parametrize(
    ("task_kind", "label_vocabulary", "rows", "validation_rows"),
    [
        (
            "classification",
            (),
            (
                {"text": "Study one", "labels": "efficacy"},
                {"text": "Study two", "labels": "efficacy"},
            ),
            (),
        ),
        (
            "multilabel_classification",
            ("efficacy",),
            (
                {"text": "Study one", "labels": ["efficacy"]},
                {"text": "Study two", "labels": []},
            ),
            ({"text": "Study three", "labels": ["efficacy"]},),
        ),
        (
            "multilabel_classification",
            (),
            (
                {"text": "Study one", "labels": ["efficacy"]},
                {"text": "Study two", "labels": []},
            ),
            ({"text": "Study three", "labels": []},),
        ),
    ],
)
def test_sklearn_tfidf_rejects_one_label_inputs_with_validation_error(
    task_kind, label_vocabulary, rows, validation_rows
):
    trainer = SklearnTfidfTrainer()
    training_input = TrainingInput(
        rows=rows,
        validation_rows=validation_rows,
        dataset_fingerprint="one-label-dataset",
        split_fingerprint="one-label-split",
        task_kind=task_kind,
        task_schema={},
        label_vocabulary=label_vocabulary,
    )

    with pytest.raises(ValidationError, match="at least two"):
        trainer.plan(
            recipe_key="tfidf_logistic_regression",
            config={"fields": {"input_field": "text", "target_field": "labels"}},
            training_input=training_input,
            seed=7,
        )


def test_stalled_feedback_scoring_run_recovers_and_fences_stale_worker(
    db: Session, tmp_path, monkeypatch
):
    from test_training_run_execution import (
        FakeProbabilityModel,
        MemoryObjectStorage,
        _completed_tfidf_model,
    )

    monkeypatch.setenv("AL_MEDLIT_WORKER_IMAGE_DIGEST", "a" * 64)
    storage = MemoryObjectStorage()
    scope = _completed_tfidf_model(db, storage, suffix="stalled-scoring-recovery")
    feedback_run = workflow_service.create_feedback_run(
        db,
        workflow_schemas.FeedbackRunCreate(
            project_id=scope.project.id,
            dataset_version_id=scope.dataset.id,
            task_version_id=scope.task.id,
            producer_type="registered_model",
            model_version_id=scope.model_version.id,
        ),
        scope.actor,
    )
    first_dispatch = request_feedback_run_materialization(
        db,
        project_id=scope.project.id,
        feedback_run_id=feedback_run.id,
        actor=scope.actor,
    )
    assert first_dispatch.should_enqueue is True

    # Worker 1 claims the run and stalls (stale heartbeat).
    claimed_run, claimed = _claim_feedback_scoring_run(db, feedback_run.id)
    assert claimed is True
    worker1_token = (claimed_run.configuration or {}).get("server_scoring", {}).get("attempt_token")
    assert worker1_token

    now = datetime.now(UTC)
    assert (
        heartbeat_feedback_scoring_run(
            db,
            feedback_run.id,
            now=now - timedelta(minutes=20),
        )
        is True
    )

    # Retrying a stalled running run recovers it to queued with should_enqueue=True.
    recovered_dispatch = request_feedback_run_materialization(
        db,
        project_id=scope.project.id,
        feedback_run_id=feedback_run.id,
        actor=scope.actor,
    )
    assert recovered_dispatch.should_enqueue is True
    assert recovered_dispatch.run.status == "queued"

    # Worker 2 claims the recovered run.
    worker2_run, claimed_again = _claim_feedback_scoring_run(db, feedback_run.id)
    assert claimed_again is True
    worker2_token = (worker2_run.configuration or {}).get("server_scoring", {}).get("attempt_token")
    assert worker2_token and worker2_token != worker1_token

    # Stale Worker 1 wakes up and tries to finalize or mark failed: it must be rejected
    # and must NOT disturb Worker 2's live running attempt.
    spool_path = tmp_path / "stale-spool.jsonl"
    spool_path.write_text("", encoding="utf-8")
    with pytest.raises(ConflictError):
        _finalize_feedback_scoring_run(
            db,
            feedback_run.id,
            scope.task,
            spool_path,
            0,
            attempt_token=worker1_token,
        )
    _mark_feedback_scoring_failed(
        db,
        feedback_run.id,
        RuntimeError("stale worker error"),
        attempt_token=worker1_token,
    )
    db.expire_all()
    still_running = db.get(workflow_models.FeedbackRun, feedback_run.id)
    assert still_running.status == "running"
    assert still_running.failure_code is None

    # Now stall Worker 2 as well, and verify direct redelivery reclaims and completes the run.
    assert (
        heartbeat_feedback_scoring_run(
            db,
            feedback_run.id,
            now=now - timedelta(minutes=25),
        )
        is True
    )
    completed = execute_feedback_scoring_run(
        db,
        storage,
        feedback_run_id=feedback_run.id,
        model_loader=lambda _path: FakeProbabilityModel(),
    )
    assert completed.status == "completed"
    assert completed.output_feedback_set_version_id is not None


def test_stale_attempt_token_heartbeat_cannot_renew_after_reclaim(
    db: Session, monkeypatch
):
    from test_training_run_execution import (
        MemoryObjectStorage,
        _completed_tfidf_model,
    )

    monkeypatch.setenv("AL_MEDLIT_WORKER_IMAGE_DIGEST", "a" * 64)
    storage = MemoryObjectStorage()
    scope = _completed_tfidf_model(db, storage, suffix="stale-heartbeat-fencing")
    feedback_run = workflow_service.create_feedback_run(
        db,
        workflow_schemas.FeedbackRunCreate(
            project_id=scope.project.id,
            dataset_version_id=scope.dataset.id,
            task_version_id=scope.task.id,
            producer_type="registered_model",
            model_version_id=scope.model_version.id,
        ),
        scope.actor,
    )
    request_feedback_run_materialization(
        db,
        project_id=scope.project.id,
        feedback_run_id=feedback_run.id,
        actor=scope.actor,
    )

    worker1_run, claimed = _claim_feedback_scoring_run(db, feedback_run.id)
    assert claimed is True
    worker1_token = (worker1_run.configuration or {})["server_scoring"]["attempt_token"]

    base_now = datetime.now(UTC)
    assert (
        heartbeat_feedback_scoring_run(
            db,
            feedback_run.id,
            now=base_now - timedelta(minutes=20),
            attempt_token=worker1_token,
        )
        is True
    )

    # Worker 2 reclaims the stalled run.
    worker2_run, reclaimed = _claim_feedback_scoring_run(
        db,
        feedback_run.id,
        now=base_now,
    )
    assert reclaimed is True
    worker2_token = (worker2_run.configuration or {})["server_scoring"]["attempt_token"]
    assert worker2_token != worker1_token
    worker2_heartbeat = worker2_run.heartbeat_at

    # Stale Worker 1 heartbeat must be rejected and leave Worker 2's heartbeat untouched.
    stale_attempt_time = base_now + timedelta(minutes=5)
    assert (
        heartbeat_feedback_scoring_run(
            db,
            feedback_run.id,
            now=stale_attempt_time,
            attempt_token=worker1_token,
        )
        is False
    )
    db.expire_all()
    after_stale = db.get(workflow_models.FeedbackRun, feedback_run.id)
    assert after_stale.heartbeat_at == worker2_heartbeat

    # Active Worker 2 heartbeat succeeds.
    active_attempt_time = base_now + timedelta(minutes=6)
    assert (
        heartbeat_feedback_scoring_run(
            db,
            feedback_run.id,
            now=active_attempt_time,
            attempt_token=worker2_token,
        )
        is True
    )
    db.expire_all()
    after_active = db.get(workflow_models.FeedbackRun, feedback_run.id)
    assert after_active.heartbeat_at.replace(tzinfo=None) == active_attempt_time.replace(
        tzinfo=None
    )


def test_celery_feedback_scoring_task_arms_heartbeat_with_claimed_attempt_token(
    db: Session, testing_session_factory, monkeypatch
):
    from contextlib import contextmanager

    from test_training_run_execution import (
        FakeProbabilityModel,
        MemoryObjectStorage,
        _completed_tfidf_model,
    )

    from al_medlit.training import tasks
    from al_medlit.workflow.services import feedback_scoring

    monkeypatch.setenv("AL_MEDLIT_WORKER_IMAGE_DIGEST", "a" * 64)
    storage = MemoryObjectStorage()
    scope = _completed_tfidf_model(db, storage, suffix="celery-heartbeat-token")
    feedback_run = workflow_service.create_feedback_run(
        db,
        workflow_schemas.FeedbackRunCreate(
            project_id=scope.project.id,
            dataset_version_id=scope.dataset.id,
            task_version_id=scope.task.id,
            producer_type="registered_model",
            model_version_id=scope.model_version.id,
        ),
        scope.actor,
    )
    request_feedback_run_materialization(
        db,
        project_id=scope.project.id,
        feedback_run_id=feedback_run.id,
        actor=scope.actor,
    )

    observed_heartbeats: list[tuple[int, str | None, str | None]] = []

    @contextmanager
    def spy_heartbeat(run_id: int, *, attempt_token: str | None = None):
        with testing_session_factory() as check_db:
            persisted = check_db.get(workflow_models.FeedbackRun, run_id)
            persisted_token = (
                (persisted.configuration or {})
                .get("server_scoring", {})
                .get("attempt_token")
                if persisted is not None
                else None
            )
            observed_heartbeats.append((run_id, attempt_token, persisted_token))
        yield

    orig_execute = feedback_scoring.execute_feedback_scoring_run

    def execute_with_fake_storage(session, _storage, **kwargs):
        return orig_execute(
            session,
            storage,
            model_loader=lambda _path: FakeProbabilityModel(),
            **kwargs,
        )

    monkeypatch.setattr(tasks, "SessionLocal", testing_session_factory)
    monkeypatch.setattr(tasks, "_feedback_scoring_heartbeat", spy_heartbeat)
    monkeypatch.setattr(
        feedback_scoring,
        "execute_feedback_scoring_run",
        execute_with_fake_storage,
    )

    assert tasks.execute_feedback_scoring_task(feedback_run.id) == feedback_run.id
    assert len(observed_heartbeats) == 1
    run_id, passed_token, persisted_token = observed_heartbeats[0]
    assert run_id == feedback_run.id
    assert passed_token is not None
    assert passed_token == persisted_token

    # Duplicate delivery on an already-completed run must not start a heartbeat thread.
    observed_heartbeats.clear()
    assert tasks.execute_feedback_scoring_task(feedback_run.id) == feedback_run.id
    assert observed_heartbeats == []

    # Verify the heartbeat loop itself exits cleanly without touching heartbeat_at on stale token.
    second_run = workflow_service.create_feedback_run(
        db,
        workflow_schemas.FeedbackRunCreate(
            project_id=scope.project.id,
            dataset_version_id=scope.dataset.id,
            task_version_id=scope.task.id,
            producer_type="registered_model",
            model_version_id=scope.model_version.id,
        ),
        scope.actor,
    )
    request_feedback_run_materialization(
        db,
        project_id=scope.project.id,
        feedback_run_id=second_run.id,
        actor=scope.actor,
    )
    claimed_run, _ = _claim_feedback_scoring_run(db, second_run.id)
    original_hb = claimed_run.heartbeat_at

    class SingleTickEvent:
        def __init__(self) -> None:
            self.calls = 0

        def wait(self, _timeout: float) -> bool:
            self.calls += 1
            return self.calls > 2

    stop = SingleTickEvent()
    tasks._feedback_scoring_heartbeat_loop(
        second_run.id,
        stop,
        attempt_token="stale-worker-token",
    )
    assert stop.calls == 1
    db.expire_all()
    assert db.get(workflow_models.FeedbackRun, second_run.id).heartbeat_at == original_hb


def test_sklearn_proba_scorer_fences_record_runtime_versions_with_attempt_token(
    db: Session, monkeypatch
):
    from test_training_run_execution import (
        FakeProbabilityModel,
        MemoryObjectStorage,
        _completed_tfidf_model,
    )

    from al_medlit.workflow.services import feedback_scoring

    monkeypatch.setenv("AL_MEDLIT_WORKER_IMAGE_DIGEST", "a" * 64)
    storage = MemoryObjectStorage()
    scope = _completed_tfidf_model(db, storage, suffix="producer-runtime-versions-fence")
    feedback_run = workflow_service.create_feedback_run(
        db,
        workflow_schemas.FeedbackRunCreate(
            project_id=scope.project.id,
            dataset_version_id=scope.dataset.id,
            task_version_id=scope.task.id,
            producer_type="registered_model",
            model_version_id=scope.model_version.id,
        ),
        scope.actor,
    )
    request_feedback_run_materialization(
        db,
        project_id=scope.project.id,
        feedback_run_id=feedback_run.id,
        actor=scope.actor,
    )

    spool_calls: list[int] = []
    orig_spool = feedback_scoring._score_to_spool

    def spy_spool(*args, **kwargs):
        spool_calls.append(1)
        return orig_spool(*args, **kwargs)

    monkeypatch.setattr(feedback_scoring, "_score_to_spool", spy_spool)
    worker2_token_box: dict[str, str | None] = {"token": None}

    def stall_and_reclaim_during_model_load(_path: Path):
        # Simulate Worker 1 stalling after claim while Worker 2 reclaims the run.
        with Session(bind=db.get_bind()) as other_db:
            assert (
                heartbeat_feedback_scoring_run(
                    other_db,
                    feedback_run.id,
                    now=datetime.now(UTC) - timedelta(minutes=25),
                )
                is True
            )
            reclaimed_run, reclaimed = _claim_feedback_scoring_run(
                other_db,
                feedback_run.id,
            )
            assert reclaimed is True
            worker2_token_box["token"] = (
                reclaimed_run.configuration or {}
            )["server_scoring"]["attempt_token"]
        return FakeProbabilityModel()

    with pytest.raises(ConflictError, match="no longer running"):
        execute_feedback_scoring_run(
            db,
            storage,
            feedback_run_id=feedback_run.id,
            model_loader=stall_and_reclaim_during_model_load,
        )

    # Stale worker must be rejected at _record_runtime_versions before scoring to spool,
    # and must not overwrite runtime_versions or fail Worker 2's active run.
    assert spool_calls == []
    db.expire_all()
    active_run = db.get(workflow_models.FeedbackRun, feedback_run.id)
    assert active_run.status == "running"
    assert active_run.failure_code is None
    scoring_cfg = (active_run.configuration or {}).get("server_scoring", {})
    assert scoring_cfg.get("attempt_token") == worker2_token_box["token"]
    assert "runtime_versions" not in scoring_cfg
