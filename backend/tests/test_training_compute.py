import hashlib
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path, PurePosixPath

import pytest

from al_medlit.training.compute.base import CommandResult, ComputeBackendError, JobBundle
from al_medlit.training.compute.config import SSHSlurmProfileConfig
from al_medlit.training.compute.slurm import (
    SlurmResources,
    SSHSlurmComputeBackend,
    SSHSlurmConfig,
    parse_sacct_state,
    parse_sbatch_job_id,
)


class FakeRunner:
    def __init__(self, results):
        self.results = list(results)
        self.commands = []

    def run(self, argv, **_kwargs):
        self.commands.append(argv)
        if self.results:
            return self.results.pop(0)
        return CommandResult(argv=argv, returncode=0, stdout="", stderr="")


class VirtualRemoteRunner:
    def __init__(self):
        self.commands = []
        self.remote_files = {}

    def run(self, argv, **_kwargs):
        self.commands.append(argv)
        if argv[0] == "scp":
            source = Path(argv[-2])
            remote_path = argv[-1].split(":", 1)[1]
            self.remote_files[remote_path] = source.read_bytes()
            return _result()
        command = shlex.split(argv[-1])
        operation = command[0]
        if operation == "mkdir":
            return _result()
        if operation == "test":
            return _result(returncode=0 if command[-1] in self.remote_files else 1)
        if operation == "stat":
            payload = self.remote_files.get(command[-1])
            if payload is None:
                return _result(stderr="missing", returncode=1)
            return _result(stdout=f"{len(payload)}\n")
        if operation == "sha256sum":
            payload = self.remote_files.get(command[-1])
            if payload is None:
                return _result(stderr="missing", returncode=1)
            digest = hashlib.sha256(payload).hexdigest()
            return _result(stdout=f"{digest}  {command[-1]}\n")
        if operation == "mv":
            source, destination = command[-2:]
            self.remote_files[destination] = self.remote_files.pop(source)
            return _result()
        if operation == "ln":
            source, destination = command[-2:]
            if destination in self.remote_files:
                return _result(returncode=1)
            self.remote_files[destination] = self.remote_files[source]
            return _result()
        if operation == "rm":
            self.remote_files.pop(command[-1], None)
            return _result()
        raise AssertionError(f"Unsupported virtual remote command: {command}")


def _result(stdout="", stderr="", returncode=0):
    return CommandResult(argv=(), returncode=returncode, stdout=stdout, stderr=stderr)


def _slurm_config(tmp_path):
    return SSHSlurmConfig(
        host="cluster.example.org",
        username="researcher",
        known_hosts_file=tmp_path / "known_hosts",
        remote_root=PurePosixPath("/scratch/al-medlit"),
        resources=SlurmResources(account="project-1", partition="gpu"),
        apptainer_image=PurePosixPath("/images/al-medlit.sif"),
        apptainer_module="apptainer/1.3.6",
    )


def test_slurm_commands_enforce_batch_mode_and_strict_host_keys(tmp_path):
    backend = SSHSlurmComputeBackend(_slurm_config(tmp_path), FakeRunner([]))
    bundle = JobBundle(
        job_key="job-1",
        command=("python", "-m", "trainer"),
        local_bundle_path=Path(tmp_path),
    )
    commands = backend.upload_commands(bundle)
    script = backend.render_sbatch_script(bundle)

    assert all("BatchMode=yes" in command for command in commands)
    assert all("StrictHostKeyChecking=yes" in command for command in commands)
    assert "#SBATCH --account=project-1" in script
    assert "module load apptainer/1.3.6" in script
    assert "apptainer exec --nv /images/al-medlit.sif python -m trainer" in script


def test_slurm_submit_poll_terminal_and_cancel_commands(tmp_path, monkeypatch):
    runner = FakeRunner(
        [
            _result(stdout="12345;cluster\n"),
            _result(stdout=""),
            _result(stdout="COMPLETED|0:0\n"),
        ]
    )
    backend = SSHSlurmComputeBackend(_slurm_config(tmp_path), runner)
    monkeypatch.setattr(backend, "_upload_verified_bundle", lambda _bundle: None)
    bundle = JobBundle(
        job_key="job-1",
        command=("python", "train.py"),
        local_bundle_path=tmp_path,
    )
    submission = backend.submit(bundle)
    state = backend.poll(submission.external_job_id)

    assert submission.external_job_id == "12345"
    assert state.status == "succeeded"
    assert state.exit_code == 0
    assert any("sbatch" in command[-1] for command in runner.commands)
    assert any("sacct" in command[-1] for command in runner.commands)


@pytest.mark.parametrize(
    "queue_result",
    [
        pytest.param(_result(stdout=" \n"), id="empty-queue"),
        pytest.param(
            _result(returncode=1, stderr="slurm_load_jobs error: Invalid job id specified"),
            id="purged-job",
        ),
        pytest.param(
            _result(returncode=1, stdout="RUNNING\n", stderr="squeue failed"),
            id="failed-queue-with-partial-output",
        ),
    ],
)
def test_slurm_poll_falls_back_to_accounting(tmp_path, queue_result):
    runner = FakeRunner([queue_result, _result(stdout="COMPLETED|0:0\n")])
    backend = SSHSlurmComputeBackend(_slurm_config(tmp_path), runner)

    state = backend.poll("12345")

    assert state.status == "succeeded"
    assert state.raw_state == "COMPLETED"
    assert state.exit_code == 0
    assert [shlex.split(command[-1]) for command in runner.commands] == [
        ["squeue", "--noheader", "--jobs", "12345", "--format", "%T"],
        [
            "sacct",
            "--noheader",
            "--parsable2",
            "--jobs",
            "12345",
            "--format",
            "State,ExitCode",
        ],
    ]


@pytest.mark.parametrize("queue_returncode", [0, 1])
def test_slurm_poll_reports_accounting_failure_after_queue_fallback(tmp_path, queue_returncode):
    runner = FakeRunner(
        [
            _result(returncode=queue_returncode, stderr="squeue unavailable"),
            _result(returncode=1, stderr="sacct unavailable"),
        ]
    )
    backend = SSHSlurmComputeBackend(_slurm_config(tmp_path), runner)

    with pytest.raises(ComputeBackendError, match="sacct unavailable"):
        backend.poll("12345")

    assert len(runner.commands) == 2


@pytest.mark.parametrize("raw_state, status", [("PENDING", "submitted"), ("RUNNING", "running")])
def test_slurm_poll_keeps_active_queue_state_without_accounting(tmp_path, raw_state, status):
    runner = FakeRunner([_result(stdout=f"{raw_state}\n")])
    backend = SSHSlurmComputeBackend(_slurm_config(tmp_path), runner)

    state = backend.poll("12345")

    assert state.status == status
    assert state.raw_state == raw_state
    assert len(runner.commands) == 1


def test_slurm_poll_returns_unknown_while_accounting_is_empty(tmp_path):
    runner = FakeRunner([_result(returncode=1, stderr="Invalid job id specified"), _result()])
    backend = SSHSlurmComputeBackend(_slurm_config(tmp_path), runner)

    state = backend.poll("12345")

    assert state.status == "unknown"
    assert len(runner.commands) == 2


def test_concurrent_slurm_submissions_share_one_job_and_sentinel(tmp_path, monkeypatch):
    """Execute the actual remote shell, replacing only cluster commands."""
    remote_root = tmp_path / "remote"
    remote_job = remote_root / "inference-1"
    remote_job.mkdir(parents=True)
    command_root = tmp_path / "bin"
    command_root.mkdir()
    attempts = tmp_path / "attempts"
    attempts.mkdir()
    release = tmp_path / "release"
    # macOS lacks the Linux flock executable. This implements its -x FD form
    # using the real OS lock, while exposing when both contenders reach it.
    (command_root / "flock").write_text(
        f"#!{sys.executable}\n"
        "import fcntl, os, pathlib, sys\n"
        f"pathlib.Path({str(attempts)!r}, f'lock-{{os.getpid()}}').touch()\n"
        "fcntl.flock(int(sys.argv[-1]), fcntl.LOCK_EX)\n",
        encoding="utf-8",
    )
    (command_root / "sbatch").write_text(
        f"#!{sys.executable}\n"
        "import os, pathlib, time\n"
        f"pathlib.Path({str(attempts)!r}, f'job-{{os.getpid()}}').touch()\n"
        "deadline = time.monotonic() + 10\n"
        f"while not pathlib.Path({str(release)!r}).exists():\n"
        "    if time.monotonic() > deadline: raise SystemExit('release timed out')\n"
        "    time.sleep(0.01)\n"
        "print(os.getpid())\n",
        encoding="utf-8",
    )
    for executable in command_root.iterdir():
        executable.chmod(0o755)
    ready = threading.Barrier(2)

    class LocalShellRunner:
        def run(self, argv, **_kwargs):
            ready.wait(timeout=5)
            result = subprocess.run(
                shlex.split(argv[-1]),
                env={**os.environ, "PATH": f"{command_root}:{os.environ['PATH']}"},
                capture_output=True,
                text=True,
                timeout=15,
            )
            return CommandResult(
                argv=argv,
                returncode=result.returncode,
                stdout=result.stdout,
                stderr=result.stderr,
            )

    backend = SSHSlurmComputeBackend(
        replace(_slurm_config(tmp_path), remote_root=PurePosixPath(str(remote_root))),
        LocalShellRunner(),
    )
    monkeypatch.setattr(backend, "_upload_verified_bundle", lambda _bundle: None)
    bundle = JobBundle(
        job_key="inference-1",
        command=("true",),
        local_bundle_path=tmp_path,
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(backend.submit, bundle) for _ in range(2)]
        try:
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                # The old shell reaches two sbatch invocations; the fixed
                # shell leaves one contender waiting on the submission lock.
                if len(list(attempts.glob("job-*"))) >= 2 or (
                    len(list(attempts.glob("lock-*"))) == 2 and list(attempts.glob("job-*"))
                ):
                    break
                time.sleep(0.01)
            else:
                pytest.fail("Concurrent submitters did not reach the external call")
        finally:
            release.touch()
        submissions = [future.result(timeout=15) for future in futures]

    assert len(list(attempts.glob("job-*"))) == 1
    assert submissions[0].external_job_id == submissions[1].external_job_id
    assert (remote_job / ".submitted-job-id").read_text().strip() == (
        submissions[0].external_job_id
    )
    assert not (remote_job / ".submitted-job-id.tmp").exists()


def test_slurm_live_metric_reader_returns_only_complete_bounded_records(tmp_path):
    runner = FakeRunner(
        [
            _result(
                stdout=(
                    '{"phase":"train","values":{"loss":0.8}}\n'
                    '{"phase":"train","values":{"loss":0.6}}'
                )
            )
        ]
    )
    backend = SSHSlurmComputeBackend(_slurm_config(tmp_path), runner)

    lines = backend.read_metric_lines(
        job_key="training-7-attempt-2",
        after_line=4,
        max_lines=20,
        max_bytes=4096,
    )

    assert lines == ('{"phase":"train","values":{"loss":0.8}}',)
    remote_command = shlex.split(runner.commands[0][-1])
    assert remote_command[:2] == ["sh", "-c"]
    assert "tail -n +5 --" in remote_command[2]
    assert "head -n 20" in remote_command[2]
    assert "head -c 4096" in remote_command[2]
    with pytest.raises(RuntimeError, match="Invalid metric line limit"):
        backend.read_metric_lines(job_key="training-7-attempt-2", max_lines=5001)


def test_slurm_parsers_reject_untrusted_job_ids_and_map_failures():
    with pytest.raises(RuntimeError, match="invalid Slurm job ID"):
        parse_sbatch_job_id("123$(touch-pwned)\n")
    failed = parse_sacct_state("OUT_OF_MEMORY|137:0\n")
    assert failed.status == "failed"
    assert failed.exit_code == 137


def test_quantization_capability_attestation_is_image_bound():
    digest = "a" * 64
    profile = {
        "host": "cluster.example.org",
        "username": "alice",
        "known_hosts_file": "/tmp/known_hosts",
        "remote_root": "/remote/jobs",
        "resources": {"account": "test"},
        "apptainer_image": "/images/runtime.sif",
        "apptainer_module": "apptainer/1.3",
    }
    validated = SSHSlurmProfileConfig.model_validate(
        {
            **profile,
            "verified_capabilities": ["cuda", "qlora_4bit"],
            "worker_image_digest": digest,
            "capability_report_sha256": "b" * 64,
        },
    )
    assert validated.verified_capabilities == ("cuda", "qlora_4bit")

    with pytest.raises(ValueError, match="also requires verified CUDA"):
        SSHSlurmProfileConfig.model_validate(
            {
                **profile,
                "verified_capabilities": ["qlora_4bit"],
                "worker_image_digest": digest,
                "capability_report_sha256": "b" * 64,
            },
        )
    with pytest.raises(ValueError, match="worker_image_digest"):
        SSHSlurmProfileConfig.model_validate(
            {
                **profile,
                "verified_capabilities": ["cuda"],
                "capability_report_sha256": "b" * 64,
            },
        )


def test_slurm_input_transfer_is_manifest_first_verified_and_base_cached(tmp_path):
    dataset = tmp_path / "training.jsonl"
    dataset.write_bytes(b"private project dataset")
    base_model = tmp_path / "base-model.zip"
    base_model.write_bytes(b"approved immutable base model")
    (tmp_path / "job.sbatch").write_text("#!/bin/bash\n", encoding="utf-8")
    job = {
        "schema_version": "al-medlit-job-v1",
        "kind": "training",
        "workspace_id": 9,
        "dataset": {
            "path": dataset.name,
            "checksum_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
            "size_bytes": dataset.stat().st_size,
        },
        "staged_base_model": {
            "path": base_model.name,
            "checksum_sha256": hashlib.sha256(base_model.read_bytes()).hexdigest(),
            "size_bytes": base_model.stat().st_size,
            "base_model_asset_id": 4,
        },
    }
    (tmp_path / "job.json").write_text(json.dumps(job), encoding="utf-8")
    runner = VirtualRemoteRunner()
    backend = SSHSlurmComputeBackend(_slurm_config(tmp_path), runner)
    first = JobBundle(
        job_key="training-1-attempt-1",
        command=("python", "-m", "trainer"),
        local_bundle_path=tmp_path,
    )

    backend._upload_verified_bundle(first)

    first_scp = [command for command in runner.commands if command[0] == "scp"]
    assert Path(first_scp[0][-2]).name == ".al-medlit-transfer-manifest.json"
    cache_paths = [path for path in runner.remote_files if "/.base-model-cache/" in path]
    assert len(cache_paths) == 1
    assert "/workspaces/9/sha256/" in cache_paths[0]
    assert runner.remote_files[cache_paths[0]] == base_model.read_bytes()
    assert all(
        payload != dataset.read_bytes()
        for path, payload in runner.remote_files.items()
        if "/.base-model-cache/" in path
    )

    command_offset = len(runner.commands)
    second = JobBundle(
        job_key="training-2-attempt-1",
        command=("python", "-m", "trainer"),
        local_bundle_path=tmp_path,
    )
    backend._upload_verified_bundle(second)
    second_scp = [command for command in runner.commands[command_offset:] if command[0] == "scp"]
    assert str(base_model) not in {command[-2] for command in second_scp}
    assert str(dataset) in {command[-2] for command in second_scp}


def test_slurm_transfers_sharded_checkpoint_packages_without_an_archive(tmp_path):
    checkpoint_file = tmp_path / "checkpoint-package" / "model-00001-of-00002.safetensors"
    checkpoint_file.parent.mkdir()
    checkpoint_file.write_bytes(b"project checkpoint shard")
    base_file = tmp_path / "base-model-package" / "model.safetensors"
    base_file.parent.mkdir()
    base_file.write_bytes(b"approved base model shard")
    (tmp_path / "job.sbatch").write_text("#!/bin/bash\n", encoding="utf-8")

    def package_item(path):
        return {
            "path": path.relative_to(tmp_path).as_posix(),
            "relative_path": path.name,
            "checksum_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size_bytes": path.stat().st_size,
        }

    (tmp_path / "job.json").write_text(
        json.dumps(
            {
                "schema_version": "al-medlit-job-v1",
                "kind": "inference",
                "workspace_id": 9,
                "checkpoint": {
                    "checksum_sha256": "a" * 64,
                    "package": {
                        "path": "checkpoint-package",
                        "files": [package_item(checkpoint_file)],
                    },
                },
                "base_model": {
                    "base_model_asset_id": 4,
                    "package": {
                        "path": "base-model-package",
                        "files": [package_item(base_file)],
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    runner = VirtualRemoteRunner()
    backend = SSHSlurmComputeBackend(_slurm_config(tmp_path), runner)

    backend._upload_verified_bundle(
        JobBundle(
            job_key="inference-8",
            command=("python", "-m", "trainer"),
            local_bundle_path=tmp_path,
        )
    )

    remote_checkpoint = "/scratch/al-medlit/inference-8/checkpoint-package/"
    assert any(path.startswith(remote_checkpoint) for path in runner.remote_files)
    assert not any(path.endswith("checkpoint.zip") for path in runner.remote_files)
    cache_payloads = [
        payload for path, payload in runner.remote_files.items() if "/.base-model-cache/" in path
    ]
    assert cache_payloads == [base_file.read_bytes()]


def test_slurm_remote_cleanup_is_scoped_to_validated_attempt_directory(tmp_path):
    runner = FakeRunner([_result()])
    backend = SSHSlurmComputeBackend(_slurm_config(tmp_path), runner)

    backend.cleanup_job_directory("training-7-attempt-2")

    remote_command = shlex.split(runner.commands[0][-1])
    assert remote_command == [
        "rm",
        "-rf",
        "--",
        "/scratch/al-medlit/training-7-attempt-2",
    ]
    with pytest.raises(RuntimeError, match="Invalid job key"):
        backend.cleanup_job_directory("../other-job")


def _valid_slurm_profile_payload(tmp_path: Path) -> dict:
    return {
        "host": "cluster.example.org",
        "username": "alice",
        "known_hosts_file": str(tmp_path / "known_hosts"),
        "remote_root": "/remote/jobs",
        "resources": {"account": "test"},
        "apptainer_image": "/images/runtime.sif",
        "apptainer_module": "apptainer/1.3",
    }


def test_slurm_rejects_injection_and_traversal_payloads(tmp_path, monkeypatch):
    from al_medlit.core.config import settings

    with pytest.raises(ComputeBackendError, match="module_prelude|module"):
        replace(_slurm_config(tmp_path), module_prelude=("; id",))

    with pytest.raises(ComputeBackendError, match="module"):
        replace(_slurm_config(tmp_path), module_prelude=("module load foo",))

    with pytest.raises(ComputeBackendError, match="module"):
        replace(_slurm_config(tmp_path), module_prelude=("module load ../evil",))

    with pytest.raises(ComputeBackendError, match="module"):
        replace(_slurm_config(tmp_path), module_prelude=("module load -bad/1.0",))

    with pytest.raises(ComputeBackendError, match="memory"):
        SlurmResources(account="project-1", memory="32G --prolog=/evil")

    with pytest.raises(ComputeBackendError, match="memory"):
        SlurmResources(account="project-1", memory="0G")

    with pytest.raises(ComputeBackendError, match="memory"):
        SlurmResources(account="project-1", memory="32G\n#SBATCH --wrap=id")

    with pytest.raises(ComputeBackendError, match="gres"):
        SlurmResources(account="project-1", gres="gpu:1 --epilog=/evil")

    with pytest.raises(ComputeBackendError, match="gres"):
        SlurmResources(account="project-1", gres="--epilog=/evil")

    with pytest.raises(ComputeBackendError, match="Apptainer"):
        replace(_slurm_config(tmp_path), apptainer_args=("--bind", "/:/host"))

    with pytest.raises(ComputeBackendError, match="Invalid SSH username"):
        replace(_slurm_config(tmp_path), username="-oProxyCommand=id")

    with pytest.raises(ComputeBackendError, match="Invalid SSH host"):
        replace(_slurm_config(tmp_path), host="-oProxyCommand=id")

    with pytest.raises(ComputeBackendError, match="Invalid Slurm account"):
        SlurmResources(account="-oEvil")

    with pytest.raises(ComputeBackendError, match="Invalid Slurm partition"):
        SlurmResources(account="project-1", partition="..")

    with pytest.raises(ComputeBackendError, match="Remote root"):
        replace(_slurm_config(tmp_path), remote_root=PurePosixPath("/remote/../etc"))

    with pytest.raises(ComputeBackendError, match="Remote root"):
        replace(_slurm_config(tmp_path), remote_root=PurePosixPath("/remote/-evil"))

    backend = SSHSlurmComputeBackend(_slurm_config(tmp_path), FakeRunner([]))
    for bad_key in ("..", ".", "-rf"):
        with pytest.raises(ComputeBackendError, match="Invalid job key"):
            backend.remote_job_directory(bad_key)

    for bad_path in (Path("/dev/null"), Path("relative/known_hosts"), Path("/etc/../known_hosts")):
        with pytest.raises(ComputeBackendError, match="known_hosts_file"):
            replace(_slurm_config(tmp_path), known_hosts_file=bad_path)

    real_kh = tmp_path / "real_known_hosts"
    real_kh.write_text("cluster.example.org ssh-ed25519 AAAA\n", encoding="utf-8")
    symlink_kh = tmp_path / "symlink_known_hosts"
    symlink_kh.symlink_to(real_kh)
    with pytest.raises(ComputeBackendError, match="symbolic link"):
        replace(_slurm_config(tmp_path), known_hosts_file=symlink_kh)

    dangling_key = tmp_path / "dangling_key"
    dangling_key.symlink_to(tmp_path / "missing_target")
    with pytest.raises(ComputeBackendError, match="symbolic link"):
        replace(_slurm_config(tmp_path), ssh_identity_file=dangling_key)

    ssh_root = tmp_path / "ssh_root"
    ssh_root.mkdir()
    outside_key = tmp_path / "outside_id"
    outside_key.write_text("secret-key\n", encoding="utf-8")
    inside_kh = ssh_root / "known_hosts"
    inside_kh.write_text("cluster.example.org ssh-ed25519 AAAA\n", encoding="utf-8")
    inside_key = ssh_root / "id_ed25519"
    inside_key.write_text("key-material\n", encoding="utf-8")

    monkeypatch.setattr(settings, "ssh_config_root", str(ssh_root))
    with pytest.raises(ComputeBackendError, match="ssh_identity_file"):
        replace(
            _slurm_config(ssh_root),
            known_hosts_file=inside_kh,
            ssh_identity_file=outside_key,
        )

    sub_link = ssh_root / "sub_link"
    sub_link.symlink_to(ssh_root)
    with pytest.raises(ComputeBackendError, match="symbolic link"):
        replace(
            _slurm_config(ssh_root),
            known_hosts_file=sub_link / "known_hosts",
        )

    valid_in_root = replace(
        _slurm_config(ssh_root),
        known_hosts_file=inside_kh,
        ssh_identity_file=inside_key,
    )
    assert valid_in_root.ssh_identity_file == inside_key

    # SSHSlurmProfileConfig must validate runtime config eagerly at model validation time.
    base_profile = _valid_slurm_profile_payload(ssh_root)
    assert SSHSlurmProfileConfig.model_validate(base_profile).host == "cluster.example.org"
    for invalid_override in (
        {"module_prelude": ["; id"]},
        {"resources": {"account": "test", "memory": "32G --prolog=/evil"}},
        {"resources": {"account": "test", "gres": "gpu:1 --epilog=/evil"}},
        {"apptainer_args": ["--bind", "/:/host"]},
        {"username": "-oProxyCommand=id"},
        {"remote_root": "/remote/../etc"},
        {"known_hosts_file": "/dev/null"},
        {"ssh_identity_file": str(outside_key)},
        {"apptainer_module": "apptainer"},
    ):
        with pytest.raises(ValueError):
            SSHSlurmProfileConfig.model_validate({**base_profile, **invalid_override})


def test_slurm_module_prelude_and_allowed_apptainer_args_render_safely(tmp_path):
    config = replace(
        _slurm_config(tmp_path),
        apptainer_args=("--nv", "--cleanenv", "--containall", "--no-home"),
        module_prelude=("module purge", "module load cuda/12.3.0"),
        resources=SlurmResources(
            account="project-1",
            partition="gpu",
            memory="64G",
            gres="gpu:a100:2",
        ),
    )
    backend = SSHSlurmComputeBackend(config, FakeRunner([]))
    script = backend.render_sbatch_script(
        JobBundle(job_key="job-1", command=("python", "-m", "trainer"), local_bundle_path=tmp_path)
    )
    assert "module purge\nmodule load cuda/12.3.0\n" in script
    assert "apptainer exec --nv --cleanenv --containall --no-home /images/al-medlit.sif" in script


def test_slurm_ssh_and_scp_commands_insert_end_of_options_separator(tmp_path):
    backend = SSHSlurmComputeBackend(_slurm_config(tmp_path), FakeRunner([]))
    bundle = JobBundle(
        job_key="job-1",
        command=("python", "-m", "trainer"),
        local_bundle_path=tmp_path,
    )

    ssh_cmd = backend.ssh_argv(("squeue",))
    target_idx = ssh_cmd.index("researcher@cluster.example.org")
    assert ssh_cmd[target_idx - 1] == "--"

    mkdir_cmd, scp_upload_cmd = backend.upload_commands(bundle)
    assert mkdir_cmd[mkdir_cmd.index("researcher@cluster.example.org") - 1] == "--"
    assert scp_upload_cmd[scp_upload_cmd.index(f"{tmp_path}/.") - 1] == "--"

    scp_download_cmd = backend.artifact_download_command(
        job_key="job-1",
        remote_relative_path="outputs/model.bin",
        local_destination=tmp_path / "model.bin",
    )
    remote_src = "researcher@cluster.example.org:/scratch/al-medlit/job-1/outputs/model.bin"
    assert scp_download_cmd[scp_download_cmd.index(remote_src) - 1] == "--"

    # Also verify _upload_verified_bundle uses '--' before local_path in scp.
    dataset = tmp_path / "training.jsonl"
    dataset.write_bytes(b"data")
    (tmp_path / "job.sbatch").write_text("#!/bin/bash\n", encoding="utf-8")
    (tmp_path / "job.json").write_text(
        json.dumps(
            {
                "schema_version": "al-medlit-job-v1",
                "kind": "training",
                "workspace_id": 1,
                "dataset": {
                    "path": dataset.name,
                    "checksum_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
                    "size_bytes": dataset.stat().st_size,
                },
            }
        ),
        encoding="utf-8",
    )
    runner = VirtualRemoteRunner()
    SSHSlurmComputeBackend(_slurm_config(tmp_path), runner)._upload_verified_bundle(bundle)
    scp_commands = [cmd for cmd in runner.commands if cmd[0] == "scp"]
    assert scp_commands
    for cmd in scp_commands:
        assert cmd[-3] == "--"
