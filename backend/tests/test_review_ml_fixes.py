from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from al_medlit.core.exceptions import ConflictError
from al_medlit.core.storage import ObjectStorageError
from al_medlit.inference import execution
from al_medlit.training.compute.base import ComputeSubmission, JobBundle
from al_medlit.training.evaluation.evidence import EvidenceEvaluationReport, comparison_tier
from al_medlit.training.model_types.evidence_peft import training
from al_medlit.training.model_types.evidence_peft.config import EvidenceLoRAConfig


@pytest.mark.parametrize("phase", ["finalization", "submission"])
def test_failed_remote_attempt_does_not_remove_retry_files(tmp_path, monkeypatch, phase):
    released = Event()
    retry_wrote = Event()
    first_finished = Event()
    outputs = []
    existing = tmp_path / "inference-run-1" / "existing.txt"
    existing.parent.mkdir()
    existing.write_text("previous attempt")

    class Session:
        def __init__(self, name):
            self.name = name

        def rollback(self):
            if self.name == "first":
                released.set()

    def run_for_session(db, run_id):
        return SimpleNamespace(
            id=run_id,
            project_id=7,
            status="running" if phase == "finalization" else "queued",
            external_job_id=None,
            compute_profile=SimpleNamespace(backend="ssh_slurm"),
            metrics={"remote_result_ready": phase == "finalization"},
            diagnostics_artifact_id=None,
        )

    def read_retry_output(db, output):
        if db.name == "first":
            raise ObjectStorageError("temporary object storage failure")
        outputs.append(output)
        retry_wrote.set()
        assert first_finished.wait(10)
        return output.read_text()

    def finalize(db, storage, *, run, work_root, **kwargs):
        output = Path(work_root) / f"inference-run-{run.id}" / "outputs" / "result.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("result")
        read_retry_output(db, output)
        run.status = "succeeded"
        return run

    bundle_sessions = {}

    def stage_bundle(db, storage, *, run_id, work_root, **kwargs):
        directory = Path(work_root) / f"inference-run-{run_id}"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "job.json").write_text("result")
        bundle = JobBundle(
            job_key="inference-1", command=("infer",), local_bundle_path=directory
        )
        bundle_sessions[str(directory)] = db.name
        return SimpleNamespace(bundle=bundle)

    def submit_bundle(backend_obj, bundle):
        session_name = bundle_sessions[str(bundle.local_bundle_path)]
        read_retry_output(
            SimpleNamespace(name=session_name),
            bundle.local_bundle_path / "job.json",
        )
        return ComputeSubmission(external_job_id="slurm:1", status="submitted")

    def commit_submission(db, *, run_id, submission, **_kwargs):
        run = run_for_session(db, run_id)
        run.status = submission.status
        run.external_job_id = submission.external_job_id
        return run

    def record_orphans(*args, **kwargs):
        assert retry_wrote.wait(10)

    monkeypatch.setattr(execution.service, "get_inference_run", run_for_session)
    monkeypatch.setattr(execution.service, "lock_inference_run", run_for_session)
    monkeypatch.setattr(execution, "_finalize_locked_remote_inference", finalize)
    monkeypatch.setattr(execution, "_stage_and_upload_inference_bundle", stage_bundle)
    monkeypatch.setattr(execution, "_submit_remote_bundle", submit_bundle)
    monkeypatch.setattr(execution, "_commit_remote_submission", commit_submission)
    monkeypatch.setattr(execution, "_record_orphans", record_orphans)
    monkeypatch.setattr(execution, "_record_orphan_if_unreferenced", record_orphans)
    backend = object.__new__(execution.SSHSlurmComputeBackend)

    def attempt(name):
        try:
            execute = (
                execution.finalize_remote_inference
                if phase == "finalization"
                else execution.execute_inference_run
            )
            return execute(
                Session(name), None, run_id=1, backend=backend, work_root=tmp_path
            )
        except Exception as exc:
            return exc
        finally:
            if name == "first":
                first_finished.set()

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(attempt, "first")
        assert released.wait(10)
        retry = executor.submit(attempt, "retry")
        first_result = first.result(timeout=20)
        retry_result = retry.result(timeout=20)

    assert isinstance(first_result, ConflictError)
    assert not isinstance(retry_result, Exception), repr(retry_result)
    assert retry_result.status == ("succeeded" if phase == "finalization" else "submitted")
    assert existing.read_text() == "previous attempt"
    assert outputs and all(not output.exists() for output in outputs)


def test_peft_evaluation_fingerprints_distinguish_invalid_output_policy(monkeypatch):
    example = training.PeftEvidenceExample(
        document_id="document",
        target_id="1",
        target_text="safety",
        sentence_ordinals=(0,),
        sentences=("No events.",),
        gold_labels=("O",),
        prompt="prompt",
    )
    monkeypatch.setattr(
        training,
        "predict_peft_examples",
        lambda *args, **kwargs: ((("O",),), 1),
    )
    config = EvidenceLoRAConfig(base_model_asset_id=1)

    def evaluate(fallback):
        payload, _ = training.evaluate_peft_examples(
            None,
            None,
            (example,),
            config=config,
            split="test",
            training_dataset_hash="train",
            validation_dataset_hash="validation",
            allow_invalid_fallback=fallback,
        )
        return EvidenceEvaluationReport.model_validate(payload["report"])

    strict = evaluate(False)
    fallback = evaluate(True)
    assert strict.decoder_fingerprint != fallback.decoder_fingerprint
    assert strict.controlled_cohort_fingerprint != fallback.controlled_cohort_fingerprint
    assert comparison_tier([strict, fallback]) == "evaluation_compatible"
    assert comparison_tier([strict, evaluate(False)]) == "controlled_cohort"
