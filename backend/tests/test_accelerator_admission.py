import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from al_medlit.training.supervision import _terminate_process_group, _watch_process

COMPUTE_ENTRY = """
import contextlib, os, pathlib, sys, time
from al_medlit.core import database, storage
from al_medlit.training import run_execution, supervision
database.register_models = lambda: None
database.SessionLocal = lambda: contextlib.nullcontext(None)
storage.get_object_storage = lambda: None
def execute(*args, **kwargs):
    if os.environ.get('ADMISSION_TEST_RETURN') == '1':
        pathlib.Path(sys.argv[3]).touch()
        return
    if os.fork() == 0:
        pathlib.Path(sys.argv[3] + '.child').touch()
    pathlib.Path(sys.argv[3]).touch()
    while True:
        time.sleep(0.02)
run_execution.execute_training_run = execute
pathlib.Path(sys.argv[3] + '.waiting').touch()
supervision.main()
if os.environ.get('ADMISSION_TEST_RETURN') == '1':
    pathlib.Path(sys.argv[3] + '.teardown').touch()
    while True:
        time.sleep(0.02)
"""


def _launch(tmp_path, name, profile, *, return_from_compute=False):
    marker = tmp_path / name
    return subprocess.Popen(
        [sys.executable, "-c", COMPUTE_ENTRY, "compute", "1", str(marker)],
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).parents[1]),
            "AL_MEDLIT_RUNTIME_PROFILE": profile,
            "AL_MEDLIT_LOCAL_ATTEMPT_ROOT": str(tmp_path / "shared-attempts"),
            "ADMISSION_TEST_RETURN": "1" if return_from_compute else "0",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ), marker


def _wait(path, process):
    deadline = time.monotonic() + 20
    while not path.exists():
        if process.poll() is not None:
            raise AssertionError(process.communicate(timeout=5))
        assert time.monotonic() < deadline, f"Process did not reach {path.name}"
        time.sleep(0.02)


def _stop(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGKILL)
    process.communicate(timeout=5)


def _assert_waiting(marker, process):
    deadline = time.monotonic() + 0.2
    while time.monotonic() < deadline:
        assert not marker.exists(), "Both accelerator workers entered compute together"
        assert process.poll() is None
        time.sleep(0.02)


def test_different_accelerator_workers_share_one_compute_admission(tmp_path):
    first, first_marker = _launch(tmp_path, "peft-entered", "peft-accelerator")
    second = None
    try:
        _wait(first_marker, first)
        second, second_marker = _launch(tmp_path, "qlora-entered", "qlora-cuda")
        _wait(Path(str(second_marker) + ".waiting"), second)
        _assert_waiting(second_marker, second)
        _stop(first)
        _wait(second_marker, second)
    finally:
        _stop(first)
        if second is not None:
            _stop(second)


def test_accelerator_admission_remains_held_during_interpreter_teardown(tmp_path):
    first, first_marker = _launch(
        tmp_path, "peft-finished", "peft-accelerator", return_from_compute=True,
    )
    second = None
    try:
        _wait(Path(str(first_marker) + ".teardown"), first)
        second, second_marker = _launch(tmp_path, "qlora-entered", "qlora-cuda")
        _wait(Path(str(second_marker) + ".waiting"), second)
        _assert_waiting(second_marker, second)
        _stop(first)
        _wait(second_marker, second)
    finally:
        _stop(first)
        if second is not None:
            _stop(second)


@pytest.mark.parametrize(
    ("stop", "reason"),
    [
        ("cancel", "worker_lease_lost"),
        ("deadline", "execution_deadline_exceeded"),
        ("parent_eof", "task_supervisor_lost"),
    ],
)
def test_waiting_accelerator_compute_stops_without_disturbing_holder(tmp_path, stop, reason):
    holder, holder_marker = _launch(tmp_path, "holder-entered", "peft-accelerator")
    waiter = None
    read_fd, write_fd = os.pipe()
    try:
        _wait(holder_marker, holder)
        waiter, waiter_marker = _launch(tmp_path, "waiter-entered", "qlora-cuda")
        _wait(Path(str(waiter_marker) + ".waiting"), waiter)
        _assert_waiting(waiter_marker, waiter)
        if stop == "parent_eof":
            os.close(write_fd)
            write_fd = None
        outcome = _watch_process(
            waiter,
            parent_fd=read_fd,
            heartbeat=lambda: stop != "cancel",
            max_runtime_seconds=0.2 if stop == "deadline" else 5,
            poll_seconds=0.02,
            grace_seconds=0.1,
        )
        assert outcome.reason == reason
        assert waiter.poll() is not None
        assert holder.poll() is None
        assert not waiter_marker.exists()
    finally:
        os.close(read_fd)
        if write_fd is not None:
            os.close(write_fd)
        _stop(holder)
        if waiter is not None:
            _stop(waiter)


def test_cpu_workers_can_enter_compute_concurrently(tmp_path):
    first, first_marker = _launch(tmp_path, "first-cpu", "torch-cpu")
    second = None
    try:
        _wait(first_marker, first)
        second, second_marker = _launch(tmp_path, "second-cpu", "classical-cpu")
        _wait(second_marker, second)
        assert first.poll() is None
        assert second.poll() is None
    finally:
        _stop(first)
        if second is not None:
            _stop(second)


def test_process_group_cleanup_continues_after_denied_liveness_probe(monkeypatch, tmp_path):
    process, marker = _launch(tmp_path, "compute-entered", "peft-accelerator")
    original_killpg = os.killpg
    attempted = []

    def killpg(pid, signum):
        attempted.append(signum)
        if signum == 0:
            raise PermissionError("liveness probes are denied")
        return original_killpg(pid, signum)

    try:
        _wait(marker, process)
        monkeypatch.setattr(os, "killpg", killpg)
        _terminate_process_group(process, 0.1)
        assert process.poll() is not None
        assert signal.SIGKILL in attempted
    finally:
        monkeypatch.setattr(os, "killpg", original_killpg)
        _stop(process)


@pytest.mark.parametrize("denied", [signal.SIGTERM, signal.SIGKILL])
def test_process_group_cleanup_propagates_denied_termination(monkeypatch, denied):
    process = subprocess.Popen(
        [
            sys.executable, "-c",
            "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "print('ready', flush=True); time.sleep(30)",
        ],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    original_killpg = os.killpg

    def killpg(pid, signum):
        if signum in {0, denied}:
            raise PermissionError("termination is denied")
        return original_killpg(pid, signum)

    try:
        assert process.stdout.readline() == "ready\n"
        monkeypatch.setattr(os, "killpg", killpg)
        with pytest.raises(PermissionError, match="termination is denied"):
            _terminate_process_group(process, 0.1)
        assert process.poll() is None
    finally:
        monkeypatch.setattr(os, "killpg", original_killpg)
        _stop(process)


def test_watchdog_reaps_compute_that_exits_immediately_on_sigterm():
    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True,
    )
    read_fd, write_fd = os.pipe()
    try:
        outcome = _watch_process(
            process,
            parent_fd=read_fd,
            heartbeat=lambda: True,
            max_runtime_seconds=0.2,
            poll_seconds=0.02,
            grace_seconds=0.1,
        )
        assert outcome.reason == "execution_deadline_exceeded"
        assert process.poll() is not None
    finally:
        os.close(read_fd)
        os.close(write_fd)
        _stop(process)


@pytest.mark.parametrize("status", ["running", "succeeded", "cancelled"])
def test_duplicate_delivery_exits_without_blocking_on_accelerator_lock(
    tmp_path, monkeypatch, status
):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from test_training_run_execution import MemoryObjectStorage, _training_run_fixture

    from al_medlit.core.database import Base, register_models

    monkeypatch.setenv("AL_MEDLIT_WORKER_IMAGE_DIGEST", "a" * 64)
    database_url = f"sqlite:///{tmp_path / 'training.db'}"
    register_models()
    engine = create_engine(database_url)
    try:
        Base.metadata.create_all(engine)
        with Session(engine, autoflush=False) as db:
            scope = _training_run_fixture(db, storage=MemoryObjectStorage(), suffix=f"dup-{status}")
            scope.run.status = status
            db.commit()
            run_id = scope.run.id
    finally:
        engine.dispose()

    holder, holder_marker = _launch(tmp_path, "holder-entered", "peft-accelerator")
    duplicate = None
    try:
        _wait(holder_marker, holder)
        duplicate = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import sys; from al_medlit.training.supervision import supervise_training_run; "
                f"result = supervise_training_run({run_id}, parent_fd=sys.stdin.fileno()); "
                f"sys.exit(0 if result == {run_id} else 1)",
            ],
            stdin=subprocess.PIPE,
            env={
                **os.environ,
                "PYTHONPATH": str(Path(__file__).parents[1]),
                "AL_MEDLIT_DATABASE_URL": database_url,
                "AL_MEDLIT_RUNTIME_PROFILE": "peft-accelerator",
                "AL_MEDLIT_LOCAL_ATTEMPT_ROOT": str(tmp_path / "shared-attempts"),
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        returncode = duplicate.wait(timeout=5)
        assert returncode == 0, duplicate.stderr.read()
        assert holder.poll() is None
    finally:
        if duplicate is not None:
            _stop(duplicate)
        _stop(holder)


@pytest.mark.parametrize("ignore_sigterm", [False, True])
def test_killing_supervise_terminates_compute_child_via_death_pipe(
    tmp_path, monkeypatch, ignore_sigterm
):
    import fcntl

    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from test_training_run_execution import MemoryObjectStorage, _training_run_fixture

    from al_medlit.core.database import Base, register_models

    monkeypatch.setenv("AL_MEDLIT_WORKER_IMAGE_DIGEST", "a" * 64)
    backend = Path(__file__).parents[1]
    database_url = f"sqlite:///{tmp_path / 'training.db'}"
    register_models()
    engine = create_engine(database_url)
    try:
        Base.metadata.create_all(engine)
        with Session(engine, autoflush=False) as db:
            scope = _training_run_fixture(
                db,
                storage=MemoryObjectStorage(),
                suffix=f"sigkill-{str(ignore_sigterm).lower()}",
            )
            run_id = scope.run.id
    finally:
        engine.dispose()

    site_dir = tmp_path / "site"
    site_dir.mkdir()
    (site_dir / "sitecustomize.py").write_text(
        """
import fcntl, os, pathlib, signal, time
from test_training_run_execution import FakeTrainer, MemoryObjectStorage
from al_medlit.training import trainers
from al_medlit.training.trainers.contracts import TrainerPluginRegistry
from al_medlit.core import storage

class BlockingTrainer(FakeTrainer):
    def train(self, **kwargs):
        if os.environ.get('TRAINING_IGNORE_SIGTERM') == '1':
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        resource = os.environ['TRAINING_TEST_RESOURCE']
        with open(resource, 'w') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            pathlib.Path(resource + '.supervisor_pid').write_text(str(os.getppid()))
            pathlib.Path(resource + '.compute_pid').write_text(str(os.getpid()))
            if os.environ.get('TRAINING_IGNORE_SIGTERM') == '1':
                if os.fork() == 0:
                    pathlib.Path(resource + '.ready').touch()
            else:
                pathlib.Path(resource + '.ready').touch()
            while True:
                time.sleep(0.05)

registry = TrainerPluginRegistry()
registry.register(BlockingTrainer(
    key='sklearn_tfidf', recipe_key='tfidf_logistic_regression',
    runtime_class='classical-cpu', output_name='model.skops'))
trainers.trainer_plugins = registry
storage.get_object_storage = MemoryObjectStorage
"""
    )

    resource = tmp_path / f"compute-{ignore_sigterm}.lock"
    output = tmp_path / f"compute-{ignore_sigterm}.log"
    environment = {
        **os.environ,
        "AL_MEDLIT_DATABASE_URL": database_url,
        "AL_MEDLIT_WORKER_IMAGE_DIGEST": "a" * 64,
        "AL_MEDLIT_TRAINING_SUPERVISOR_POLL_SECONDS": "0.1",
        "AL_MEDLIT_TRAINING_TERMINATION_GRACE_SECONDS": "0.1" if ignore_sigterm else "10.0",
        "TRAINING_TEST_RESOURCE": str(resource),
        "TRAINING_IGNORE_SIGTERM": "1" if ignore_sigterm else "0",
        "PYTHONPATH": os.pathsep.join([str(site_dir), str(backend), str(backend / "tests")]),
    }

    compute_pid = None
    with output.open("w") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "from al_medlit.training.tasks import execute_training_run_task; "
                f"execute_training_run_task({run_id})",
            ],
            env=environment,
            cwd=backend,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            _wait(Path(str(resource) + ".ready"), process)
            supervisor_pid = int(Path(str(resource) + ".supervisor_pid").read_text())
            compute_pid = int(Path(str(resource) + ".compute_pid").read_text())
            os.kill(supervisor_pid, signal.SIGKILL)
            process.wait(timeout=5)
            deadline = time.monotonic() + 3
            while True:
                try:
                    with resource.open("a") as handle:
                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        fcntl.flock(handle, fcntl.LOCK_UN)
                    os.kill(compute_pid, 0)
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise AssertionError(
                            f"Orphaned compute process still holds lock:\n{output.read_text()}"
                        ) from None
                    time.sleep(0.05)
                except ProcessLookupError:
                    break
                else:
                    if time.monotonic() >= deadline:
                        raise AssertionError(
                            f"Orphaned compute process {compute_pid} is still alive"
                        )
                    time.sleep(0.05)
        finally:
            if compute_pid is not None:
                try:
                    os.killpg(compute_pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            _stop(process)
