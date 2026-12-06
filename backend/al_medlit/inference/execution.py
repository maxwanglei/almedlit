"""Dependency-free local inference used by CI and smoke deployments."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from sqlalchemy.orm import Session

from al_medlit.core.archive import (
    FORBIDDEN_PICKLE_SUFFIXES,
    ArchiveExtractionError,
    ArchiveExtractionLimits,
    extract_zip_bounded,
    write_deterministic_zip,
)
from al_medlit.core.config import settings
from al_medlit.core.exceptions import ConflictError, ValidationError
from al_medlit.core.storage import ObjectStorage, ObjectStorageError
from al_medlit.corpus.models import Document, DocumentSentence
from al_medlit.evidence.models import EvidenceTargetVersion
from al_medlit.inference import service
from al_medlit.inference.decoder import (
    DECODER_VERSION,
    DecoderConfig,
    DecoderError,
    ScoreKind,
    SentenceDecodingInput,
    aggregate_window_logits,
    decode_evidence_blocks,
)
from al_medlit.inference.models import EvidenceCandidatePrediction, InferenceRun, InferenceWindow
from al_medlit.inference.scores import (
    SENTENCE_SCORER_MODEL_TYPES,
    checkpoint_sentence_score_threshold,
    label_probabilities,
    sentence_score_probabilities,
    synthetic_logits,
)
from al_medlit.lineage.models import LineageArtifact
from al_medlit.lineage.service import (
    _record_orphan_if_unreferenced,
    add_lineage_edge,
    register_stored_artifact,
)
from al_medlit.project.models import Project
from al_medlit.training.compute.base import ComputeBackend, ComputeBackendError, JobBundle
from al_medlit.training.compute.slurm import (
    OutputTransferLimits,
    SSHSlurmComputeBackend,
)
from al_medlit.training.compute_profiles import build_compute_backend
from al_medlit.training.runner import (
    NEURAL_MODEL_TYPES,
    PEFT_MODEL_TYPES,
    RESULT_SCHEMA_VERSION,
    _resolve_torch_device,
    sha256_file,
)


def _token_count(text: str) -> int:
    return max(1, len(text.split()))


def _window_score_kind(checkpoint_manifest: dict) -> ScoreKind:
    # Mirrors the producer dispatch here and in runner.run_inference_job. Both
    # branch on this immutable manifest, so untagged remote results resolve too.
    if checkpoint_manifest.get("synthetic_mode"):
        return "logits"
    from al_medlit.training.model_types.evidence_conventional.model import (
        CONVENTIONAL_MODEL_TYPES,
    )

    model_type = str(checkpoint_manifest.get("model_type", "evidence_block_sentence_tagger"))
    if model_type in CONVENTIONAL_MODEL_TYPES | NEURAL_MODEL_TYPES | PEFT_MODEL_TYPES:
        # Hard-label producers emit one-hot rows and neural producers emit
        # softmax output; only the transformer tagger emits raw logits.
        return "probabilities"
    return "logits"


def _extract_checkpoint(
    archive_path: Path,
    destination: Path,
    *,
    limits: ArchiveExtractionLimits | None = None,
) -> Path:
    try:
        extracted = extract_zip_bounded(
            archive_path,
            destination,
            limits=limits,
            forbidden_suffixes=FORBIDDEN_PICKLE_SUFFIXES,
        )
    except ArchiveExtractionError as exc:
        raise ConflictError(f"Unsafe checkpoint archive: {exc}") from exc
    return extracted / "checkpoint"


def _materialize_artifact_package(storage, package, destination: Path, *, label: str) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    resolved_root = destination.resolve()
    for package_file in package.files:
        path = (resolved_root / package_file.relative_path).resolve()
        if not path.is_relative_to(resolved_root):
            raise ConflictError(f"{label} package contains an unsafe path")
        downloaded = storage.download_file(package_file.blob.storage_key, path)
        if (
            downloaded.checksum_sha256 != package_file.checksum_sha256
            or downloaded.size_bytes != package_file.size_bytes
        ):
            raise ConflictError(f"{label} package checksum verification failed")
    return resolved_root


def _materialize_base_model_package(storage, asset, destination: Path) -> Path:
    return _materialize_artifact_package(
        storage,
        asset.package,
        destination,
        label="Base-model",
    )


def _verified_sentence_score_threshold(storage, checkpoint, directory: Path) -> float | None:
    manifest = checkpoint.manifest
    model_type = manifest.get("model_type")
    if manifest.get("synthetic_mode") or model_type not in SENTENCE_SCORER_MODEL_TYPES:
        return None
    if _uses_direct_checkpoint_package(checkpoint):
        checkpoint_root = _materialize_artifact_package(
            storage, checkpoint.package, directory / "threshold-checkpoint", label="Checkpoint",
        )
    else:
        downloaded_path = directory / "threshold-checkpoint.zip"
        downloaded = storage.download_file(checkpoint.artifact.storage_key, downloaded_path)
        if (
            downloaded.checksum_sha256 != checkpoint.artifact.content_hash
            or downloaded.size_bytes != checkpoint.artifact.size_bytes
        ):
            raise ConflictError("Checkpoint object does not match its immutable checksum")
        checkpoint_root = _extract_checkpoint(downloaded_path, directory / "threshold-checkpoint")
    try:
        return checkpoint_sentence_score_threshold(checkpoint_root, model_type=model_type)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ConflictError("Checkpoint sentence scorer metadata is invalid") from exc


def _uses_direct_checkpoint_package(checkpoint) -> bool:
    package = checkpoint.package
    if package is None or package.package_format == "legacy_zip":
        return False
    if checkpoint.readiness != "ready" and not checkpoint.manifest.get("synthetic_mode"):
        return False
    retention = package.retention
    if (
        package.readiness != "ready"
        or retention is None
        or retention.archived_at is not None
        or retention.purged_at is not None
    ):
        raise ConflictError("Checkpoint package is archived or unavailable")
    return True


def _claim_inference_run(db: Session, run_id: int) -> tuple[InferenceRun, bool]:
    run = service.lock_inference_run(db, run_id)
    if run.status in {"succeeded", "running"}:
        db.rollback()
        return run, False
    if run.status != "queued":
        db.rollback()
        raise ConflictError(f"Inference cannot execute from status '{run.status}'")
    run.status = "running"
    run.started_at = datetime.now(UTC)
    run.external_job_id = f"local:inference-{run.id}"
    db.commit()
    return run, True


class _CorruptRemoteOutputError(ConflictError):
    """Permanent malformed or mismatched remote output artifact error."""


def _record_orphans(
    db: Session,
    storage_keys: list[str],
    *,
    origin: str,
    error: BaseException,
) -> None:
    for key in storage_keys:
        try:
            _record_orphan_if_unreferenced(db, key, origin=origin, error=error)
        except Exception:
            db.rollback()


def _mark_remote_failed(db: Session, run_id: int, exc: BaseException) -> None:
    try:
        db.rollback()
        run = service.lock_inference_run(db, run_id)
        if run.status in {"failed", "cancelled"}:
            db.rollback()
            return
        run.status = "failed"
        run.completed_at = datetime.now(UTC)
        run.failure_reason = (str(exc) or type(exc).__name__)[:500]
        db.commit()
    except Exception:
        db.rollback()


def _mark_failed(db: Session, run_id: int, exc: Exception) -> None:
    db.rollback()
    run = service.lock_inference_run(db, run_id)
    if run.status != "running":
        db.rollback()
        return
    run.status = "failed"
    run.completed_at = datetime.now(UTC)
    run.failure_reason = str(exc) or type(exc).__name__
    db.commit()


def execute_local_inference(
    db: Session,
    storage: ObjectStorage,
    *,
    run_id: int,
    work_root: str | Path | None = None,
) -> InferenceRun:
    """Execute one queued local run; a repeated or concurrent delivery is a no-op."""

    run = service.get_inference_run(db, run_id)
    if run.compute_profile.backend != "local":
        raise ValidationError("This execution path is only for local compute profiles")
    run, claimed = _claim_inference_run(db, run_id)
    if not claimed:
        return run
    uploaded_keys: list[str] = []
    try:
        scratch_root = (
            Path(work_root) if work_root is not None else Path(settings.local_attempt_root)
        )
        scratch_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(
            prefix=f"al-medlit-inference-{run_id}-", dir=scratch_root,
        ) as temporary:
            return _execute_claimed_local_inference(
                db, storage, run=run, work_root=temporary, uploaded_keys=uploaded_keys,
            )
    except DecoderError as exc:
        db.rollback()
        _record_orphans(db, uploaded_keys, origin="local_inference_rollback", error=exc)
        _mark_failed(db, run_id, exc)
        raise ValidationError(str(exc)) from exc
    except ObjectStorageError as exc:
        db.rollback()
        _record_orphans(db, uploaded_keys, origin="local_inference_rollback", error=exc)
        _mark_failed(db, run_id, exc)
        raise ConflictError(str(exc)) from exc
    except Exception as exc:
        db.rollback()
        _record_orphans(db, uploaded_keys, origin="local_inference_rollback", error=exc)
        _mark_failed(db, run_id, exc)
        raise


def _execute_claimed_local_inference(
    db: Session,
    storage: ObjectStorage,
    *,
    run: InferenceRun,
    work_root: str | Path | None,
    uploaded_keys: list[str] | None = None,
) -> InferenceRun:
    synthetic_mode = bool(run.checkpoint.manifest.get("synthetic_mode"))
    model_type = str(run.checkpoint.manifest.get("model_type", "evidence_block_sentence_tagger"))

    from al_medlit.training.model_types.evidence_conventional.model import (
        CONVENTIONAL_MODEL_TYPES,
    )

    conventional = model_type in CONVENTIONAL_MODEL_TYPES
    neural = model_type in NEURAL_MODEL_TYPES
    score_kind = _window_score_kind(run.checkpoint.manifest)

    runtime_root = (
        Path(work_root)
        if work_root is not None
        else Path(settings.local_attempt_root)
    )
    run_root = runtime_root / f"inference-run-{run.id}"
    checkpoint_path = run_root / "checkpoint.zip"
    checkpoint_root = None
    if _uses_direct_checkpoint_package(run.checkpoint):
        package = run.checkpoint.package
        checkpoint_root = _materialize_artifact_package(
            storage,
            package,
            run_root / f"checkpoint-package-{package.manifest_digest}",
            label="Checkpoint",
        )
    else:
        downloaded = storage.download_file(
            run.checkpoint.artifact.storage_key,
            checkpoint_path,
        )
        if (
            downloaded.checksum_sha256 != run.checkpoint.artifact.content_hash
            or downloaded.size_bytes != run.checkpoint.artifact.size_bytes
        ):
            raise ConflictError("Checkpoint object does not match its immutable checksum")

    predictor = None
    peft_tokenizer = None
    marker_tokenizer = None
    torch = None
    if synthetic_mode:
        token_counter = _token_count
    elif conventional:
        from al_medlit.training.model_types.evidence_conventional.model import (
            MissingConventionalDependencyError,
            actual_token_count,
            load_conventional_model,
        )

        checkpoint_root = checkpoint_root or _extract_checkpoint(
            checkpoint_path,
            run_root / "extracted",
        )
        try:
            predictor = load_conventional_model(checkpoint_root)
        except (MissingConventionalDependencyError, ValueError) as exc:
            raise ValidationError(str(exc)) from exc

        def token_counter(text: str) -> int:
            return actual_token_count(predictor, text)

    elif neural:
        from al_medlit.training.model_types.evidence_neural import load_neural_bundle
        from al_medlit.training.model_types.evidence_neural.model import (
            MissingNeuralDependencyError,
        )

        checkpoint_root = checkpoint_root or _extract_checkpoint(
            checkpoint_path,
            run_root / "extracted",
        )
        try:
            predictor = load_neural_bundle(checkpoint_root)
        except (MissingNeuralDependencyError, ValueError) as exc:
            raise ValidationError(str(exc)) from exc

        def token_counter(text: str) -> int:
            return max(1, len(predictor.vocabulary.tokenize(text)))

    elif model_type in PEFT_MODEL_TYPES:
        from al_medlit.training.model_types.evidence_peft import (
            ImmutableBaseModelReference,
        )
        from al_medlit.training.model_types.evidence_peft.training import (
            load_peft_runtime,
        )

        checkpoint_root = checkpoint_root or _extract_checkpoint(
            checkpoint_path,
            run_root / "extracted",
        )
        base_asset = service.resolve_peft_base_model_asset(db, run.checkpoint)
        base_root = _materialize_base_model_package(
            storage,
            base_asset,
            run_root / "base-model",
        )
        reference = ImmutableBaseModelReference(
            asset_id=base_asset.id,
            package_id=base_asset.package_id,
            manifest_digest=base_asset.package.manifest_digest,
            exact_revision=base_asset.exact_revision,
        )
        try:
            predictor, peft_tokenizer = load_peft_runtime(
                checkpoint_root,
                base_model_root=base_root,
                base_reference=reference,
            )
        except (RuntimeError, ValueError) as exc:
            raise ValidationError(str(exc)) from exc

        def token_counter(text: str) -> int:
            return max(
                1,
                len(peft_tokenizer.encode(text, add_special_tokens=False)),
            )
    else:
        try:
            import torch as torch_module

            from al_medlit.training.model_types.evidence_block_sentence_tagger.model import (
                MissingMLDependencyError,
                load_sentence_tagger,
            )
        except ImportError as exc:  # pragma: no cover - optional ML environment
            raise ValidationError(
                "Install the optional 'ml' dependencies for real inference"
            ) from exc
        checkpoint_root = checkpoint_root or _extract_checkpoint(
            checkpoint_path,
            run_root / "extracted",
        )
        try:
            predictor = load_sentence_tagger(checkpoint_root)
        except MissingMLDependencyError as exc:  # pragma: no cover
            raise ValidationError(str(exc)) from exc
        torch = torch_module
        _logical_device, runtime_device = _resolve_torch_device(torch, predictor.config.device)
        predictor.model.to(torch.device(runtime_device))
        predictor.model.eval()
        marker_tokenizer = predictor.tokenizer

        def token_counter(text: str) -> int:
            return max(
                1,
                len(predictor.tokenizer.encode(text, add_special_tokens=False)),
            )

    windows = service.materialize_inference_windows(
        db,
        run_id=run.id,
        token_counter=token_counter,
        max_tokens=(
            min(int(run.window_config["max_tokens"]), predictor.config.max_length)
            if marker_tokenizer is not None
            else None
        ),
        reserved_special_tokens=(
            (3 if predictor.config.target_conditioning else 2)
            if marker_tokenizer is not None
            else 4
        ),
        target_conditioning=(
            predictor.config.target_conditioning if marker_tokenizer is not None else None
        ),
        marker_tokenizer=marker_tokenizer,
        commit=False,
        persist=False,
    )

    windows_by_scope: dict[tuple[int, int, int], list[InferenceWindow]] = defaultdict(list)
    for window in windows:
        windows_by_scope[
            (window.document_id, window.structure_version_id, window.target_version_id)
        ].append(window)

    decoded_by_scope = {}
    diagnostics_scopes = []
    for (document_id, structure_version_id, target_version_id), scope_windows in sorted(
        windows_by_scope.items()
    ):
        sentences = (
            db.query(DocumentSentence)
            .filter(DocumentSentence.structure_version_id == structure_version_id)
            .order_by(DocumentSentence.ordinal)
            .all()
        )
        window_logits = []
        target_version = db.get(EvidenceTargetVersion, target_version_id)
        doc_conventional_probabilities: dict[int, tuple[float, float, float]] = {}
        if conventional and not synthetic_mode:
            from al_medlit.training.model_types.evidence_conventional.model import (
                predict_window,
            )

            values = predict_window(
                predictor,
                target_text=target_version.text,
                sentences=[
                    sentence.structure_version.document.text[
                        sentence.start_offset : sentence.end_offset
                    ]
                    for sentence in sentences
                ],
                sentence_ordinals=[sentence.ordinal for sentence in sentences],
            )
            if predictor.produces_sentence_scores:
                probabilities = sentence_score_probabilities(
                    values,
                    threshold=predictor.config.sentence_score_threshold,
                    sentence_ordinals=[sentence.ordinal for sentence in sentences],
                )
            else:
                probabilities = [label_probabilities(str(value)) for value in values]
            doc_conventional_probabilities = {
                sentence.ordinal: probabilities[index]
                for index, sentence in enumerate(sentences)
            }
        for window in scope_windows:
            selected_sentences = [
                sentence
                for sentence in sentences
                if window.start_sentence_ordinal <= sentence.ordinal <= window.end_sentence_ordinal
            ]
            if synthetic_mode:
                window_logits.append(
                    {
                        sentence.ordinal: synthetic_logits(sentence.ordinal)
                        for sentence in selected_sentences
                    }
                )
            elif conventional:
                window_logits.append(
                    {
                        sentence.ordinal: doc_conventional_probabilities[sentence.ordinal]
                        for sentence in selected_sentences
                    }
                )
            elif neural:
                from al_medlit.training.model_types.evidence_neural import (
                    EvidenceTextDocument,
                    predict_neural_model,
                )

                chunk_size = max(1, int(predictor.config.max_sentences_per_document))
                chunks = [
                    EvidenceTextDocument(
                        document_id=str(document_id),
                        target_id=target_version_id,
                        target_text=target_version.text,
                        sentences=tuple(
                            sentence.structure_version.document.text[
                                sentence.start_offset : sentence.end_offset
                            ]
                            for sentence in selected_sentences[offset : offset + chunk_size]
                        ),
                        sentence_ordinals=tuple(
                            sentence.ordinal
                            for sentence in selected_sentences[offset : offset + chunk_size]
                        ),
                    )
                    for offset in range(0, len(selected_sentences), chunk_size)
                ]
                predictions = (
                    predict_neural_model(
                        predictor,
                        tuple(chunks),
                        device=predictor.config.device,
                    )
                    if chunks
                    else ()
                )
                probs_by_ordinal: dict[int, tuple[float, float, float]] = {}
                for prediction in predictions:
                    for index, ordinal in enumerate(prediction.sentence_ordinals):
                        probs_by_ordinal[ordinal] = prediction.probabilities[index]
                window_logits.append(probs_by_ordinal)
            elif model_type in PEFT_MODEL_TYPES:
                from al_medlit.training.model_types.evidence_peft.training import (
                    predict_peft_examples,
                    prepare_peft_examples,
                )

                row = {
                    "document_id": str(document_id),
                    "target": {"id": target_version_id, "text": target_version.text},
                    "sentences": [
                        {
                            "ordinal": sentence.ordinal,
                            "text": sentence.structure_version.document.text[
                                sentence.start_offset : sentence.end_offset
                            ],
                        }
                        for sentence in selected_sentences
                    ],
                }
                try:
                    examples = prepare_peft_examples(
                        (row,),
                        peft_tokenizer,
                        predictor.config,
                        include_unreviewed=True,
                        supervised=False,
                    )
                    predicted, _valid_count = predict_peft_examples(
                        predictor,
                        peft_tokenizer,
                        examples,
                        config=predictor.config,
                        allow_invalid_fallback=True,
                    )
                except ValueError as exc:
                    raise ValidationError(str(exc)) from exc
                labels_by_ordinal = {
                    ordinal: label
                    for example, labels in zip(examples, predicted, strict=True)
                    for ordinal, label in zip(
                        example.sentence_ordinals,
                        labels,
                        strict=True,
                    )
                }
                window_logits.append(
                    {
                        sentence.ordinal: label_probabilities(labels_by_ordinal[sentence.ordinal])
                        for sentence in selected_sentences
                    }
                )
            else:
                from al_medlit.training.model_types.evidence_block_sentence_tagger.dataset import (
                    encode_sentence_markers,
                )

                encoded = encode_sentence_markers(
                    predictor.tokenizer,
                    target_text=target_version.text,
                    sentences=[
                        sentence.structure_version.document.text[
                            sentence.start_offset : sentence.end_offset
                        ]
                        for sentence in selected_sentences
                    ],
                    target_marker_token=predictor.config.target_marker_token,
                    sentence_marker_token=predictor.config.sentence_marker_token,
                    target_conditioning=predictor.config.target_conditioning,
                    max_length=predictor.config.max_length,
                )
                device = next(predictor.model.parameters()).device
                with torch.no_grad():
                    output = predictor.model(
                        input_ids=torch.tensor(
                            [encoded.input_ids], dtype=torch.long, device=device
                        ),
                        attention_mask=torch.tensor(
                            [encoded.attention_mask], dtype=torch.long, device=device
                        ),
                        sentence_marker_positions=torch.tensor(
                            [encoded.sentence_marker_positions],
                            dtype=torch.long,
                            device=device,
                        ),
                    )
                values = output["logits"][0].detach().cpu().tolist()
                window_logits.append(
                    {
                        sentence.ordinal: tuple(values[index])
                        for index, sentence in enumerate(selected_sentences)
                    }
                )
        aggregated = aggregate_window_logits(window_logits, score_kind=score_kind, method="mean")
        result = decode_evidence_blocks(
            [
                SentenceDecodingInput(
                    id=sentence.id,
                    ordinal=sentence.ordinal,
                    start_char=sentence.start_offset,
                    end_char=sentence.end_offset,
                    section_path=tuple(sentence.section.path or []),
                )
                for sentence in sentences
            ],
            aggregated,
            DecoderConfig(
                block_threshold=float(run.decoder_config["block_threshold"]),
                allow_cross_section=bool(run.decoder_config["allow_cross_section"]),
                merge_adjacent=bool(run.decoder_config["merge_adjacent"]),
                sentence_score_threshold=(
                    predictor.config.sentence_score_threshold
                    if conventional and not synthetic_mode and predictor.produces_sentence_scores
                    else None
                ),
            ),
        )
        decoded_by_scope[(document_id, structure_version_id, target_version_id)] = (
            result,
            scope_windows,
        )
        diagnostics_scopes.append(
            {
                "document_id": document_id,
                "structure_version_id": structure_version_id,
                "target_version_id": target_version_id,
                "window_ids": [window.id for window in scope_windows],
                "sentences": [
                    {
                        "ordinal": sentence.ordinal,
                        "probabilities": list(sentence.probabilities),
                        "contribution_count": sentence.contribution_count,
                        "raw_label": sentence.raw_label,
                        "decoded_label": sentence.decoded_label,
                    }
                    for sentence in result.sentences
                ],
            }
        )

    run = service.lock_inference_run(db, run.id)
    if run.status != "running":
        db.rollback()
        return run
    db.add_all([window for window in windows if window.id is None])
    db.flush()
    for scope in diagnostics_scopes:
        key = (scope["document_id"], scope["structure_version_id"], scope["target_version_id"])
        scope["window_ids"] = [window.id for window in windows_by_scope[key]]
    diagnostics_artifact_id = run.diagnostics_artifact_id
    if diagnostics_artifact_id is None:
        diagnostics_artifact_id = service.store_inference_diagnostics(
            db,
            storage,
            run_id=run.id,
            diagnostics={
                "schema_version": "inference-diagnostics-v1",
                "synthetic_mode": synthetic_mode,
                "checkpoint_id": run.checkpoint_id,
                "checkpoint_checksum_sha256": run.checkpoint.artifact.content_hash,
                "decoder_config": run.decoder_config,
                "decoder_version": DECODER_VERSION,
                "score_kind": score_kind,
                "scopes": diagnostics_scopes,
            },
            actor_user_id=run.created_by_user_id,
            commit=False,
        )
        if uploaded_keys is not None:
            diagnostics_artifact = db.get(LineageArtifact, diagnostics_artifact_id)
            if diagnostics_artifact is not None:
                uploaded_keys.append(diagnostics_artifact.storage_key)

    for (document_id, structure_version_id, target_version_id), (
        result,
        scope_windows,
    ) in decoded_by_scope.items():
        service.persist_decoder_result(
            db,
            run_id=run.id,
            document_id=document_id,
            structure_version_id=structure_version_id,
            target_version_id=target_version_id,
            result=result,
            source_window_ids=[window.id for window in scope_windows],
            diagnostics_artifact_id=diagnostics_artifact_id,
            commit=False,
        )

    db.flush()
    candidate_count = (
        db.query(EvidenceCandidatePrediction)
        .filter(EvidenceCandidatePrediction.run_id == run.id)
        .count()
    )
    run.status = "succeeded"
    run.completed_at = datetime.now(UTC)
    run.metrics = {
        **run.metrics,
        "synthetic_mode": synthetic_mode,
        "window_count": len(windows),
        "candidate_count": candidate_count,
        "checkpoint_checksum_sha256": run.checkpoint.artifact.content_hash,
        "decoder_version": DECODER_VERSION,
        "score_kind": score_kind,
    }
    db.commit()
    db.refresh(run)
    return run


def execute_local_synthetic_inference(
    db: Session,
    storage: ObjectStorage,
    *,
    run_id: int,
    work_root: str | Path | None = None,
) -> InferenceRun:
    """Backward-compatible alias retained for existing integrations."""

    return execute_local_inference(
        db,
        storage,
        run_id=run_id,
        work_root=work_root,
    )


def _canonical_json(value: object) -> bytes:
    import json

    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )


def _deterministic_zip(destination: Path, root: Path, relative_paths: list[str]) -> None:
    write_deterministic_zip(destination, root, relative_paths)


def build_inference_bundle(
    db: Session,
    storage: ObjectStorage,
    *,
    run_id: int,
    backend: SSHSlurmComputeBackend,
    work_root: str | Path | None = None,
    uploaded_keys: list[str] | None = None,
) -> JobBundle:
    run = service.get_inference_run(db, run_id)
    project = db.get(Project, run.project_id)
    if project is None:
        raise ValidationError("Inference project not found")
    root = (
        Path(work_root)
        if work_root is not None
        else Path(settings.local_attempt_root)
    )
    directory = root / f"inference-run-{run.id}"
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint_identity = run.checkpoint.artifact.content_hash
    checkpoint_input_files: list[str] = []
    checkpoint_metadata = {
        "checksum_sha256": checkpoint_identity,
        "checkpoint_id": run.checkpoint_id,
        "training_mode": run.checkpoint.training_mode,
        "manifest": run.checkpoint.manifest,
    }
    if _uses_direct_checkpoint_package(run.checkpoint):
        checkpoint_package = run.checkpoint.package
        checkpoint_prefix = "checkpoint-package"
        _materialize_artifact_package(
            storage,
            checkpoint_package,
            directory / checkpoint_prefix,
            label="Checkpoint",
        )
        package_files = [
            {
                "path": f"{checkpoint_prefix}/{item.relative_path}",
                "relative_path": item.relative_path,
                "checksum_sha256": item.checksum_sha256,
                "size_bytes": item.size_bytes,
            }
            for item in checkpoint_package.files
        ]
        checkpoint_input_files.extend(item["path"] for item in package_files)
        checkpoint_metadata["package"] = {
            "path": checkpoint_prefix,
            "manifest_sha256": checkpoint_package.manifest_digest,
            "files": package_files,
        }
    else:
        checkpoint_path = directory / "checkpoint.zip"
        downloaded = storage.download_file(
            run.checkpoint.artifact.storage_key,
            checkpoint_path,
        )
        if (
            downloaded.checksum_sha256 != checkpoint_identity
            or downloaded.size_bytes != run.checkpoint.artifact.size_bytes
        ):
            raise ConflictError("Checkpoint object does not match its immutable checksum")
        checkpoint_metadata.update(
            {
                "path": checkpoint_path.name,
                "size_bytes": downloaded.size_bytes,
            }
        )
        checkpoint_input_files.append(checkpoint_path.name)

    checkpoint_metadata["sentence_score_threshold"] = _verified_sentence_score_threshold(
        storage, run.checkpoint, directory,
    )

    base_model = None
    base_asset = None
    if run.checkpoint.model_type in PEFT_MODEL_TYPES:
        base_asset = service.resolve_peft_base_model_asset(db, run.checkpoint)
        materialized_root = _materialize_base_model_package(
            storage,
            base_asset,
            directory / "base-model-package",
        )
        base_package_files = [
            {
                "path": f"base-model-package/{item.relative_path}",
                "relative_path": item.relative_path,
                "checksum_sha256": item.checksum_sha256,
                "size_bytes": item.size_bytes,
            }
            for item in base_asset.package.files
        ]
        base_model = {
            "base_model_asset_id": base_asset.id,
            "base_model_package_id": base_asset.package_id,
            "base_model_manifest_sha256": base_asset.package.manifest_digest,
            "base_model_exact_revision": base_asset.exact_revision,
            "package": {
                "path": materialized_root.relative_to(directory).as_posix(),
                "manifest_sha256": base_asset.package.manifest_digest,
                "files": base_package_files,
            },
        }

    documents = []
    for snapshot_document in run.corpus_snapshot.documents:
        document = db.get(Document, snapshot_document.document_id)
        sentences = (
            db.query(DocumentSentence)
            .filter(DocumentSentence.structure_version_id == snapshot_document.structure_version_id)
            .order_by(DocumentSentence.ordinal)
            .all()
        )
        documents.append(
            {
                "document_id": document.id,
                "structure_version_id": snapshot_document.structure_version_id,
                "source_hash": snapshot_document.source_hash,
                "sentences": [
                    {
                        "id": sentence.id,
                        "ordinal": sentence.ordinal,
                        "paragraph_ordinal": sentence.paragraph.ordinal,
                        "section_path": list(sentence.section.path or []),
                        "text": document.text[sentence.start_offset : sentence.end_offset],
                        "start_char": sentence.start_offset,
                        "end_char": sentence.end_offset,
                    }
                    for sentence in sentences
                ],
            }
        )
    targets = []
    for target_id in run.target_version_ids:
        version = db.get(EvidenceTargetVersion, target_id)
        targets.append(
            {
                "id": version.id,
                "key": version.target.key,
                "name": version.target.name,
                "text": version.text,
            }
        )
    corpus_path = directory / "inference-input.json"
    corpus_path.write_bytes(
        _canonical_json(
            {
                "schema_version": "inference-input-v1",
                "corpus_snapshot_id": run.corpus_snapshot_id,
                "documents": documents,
                "targets": targets,
            }
        )
    )
    job_manifest = {
        "schema_version": "al-medlit-job-v1",
        "kind": "inference",
        "job_key": f"inference:{run.id}",
        "run_id": run.id,
        "workspace_id": project.workspace_id,
        "window_config": run.window_config,
        "decoder_config": run.decoder_config,
        "checkpoint": checkpoint_metadata,
        "base_model": base_model,
        "corpus": {
            "path": corpus_path.name,
            "checksum_sha256": sha256_file(corpus_path),
            "size_bytes": corpus_path.stat().st_size,
        },
        "output_directory": "outputs",
    }
    (directory / "job.json").write_bytes(_canonical_json(job_manifest))
    bundle = JobBundle(
        job_key=f"inference-{run.id}",
        command=(
            "python",
            "-m",
            "al_medlit.training.runner",
            "infer",
            "job.json",
        ),
        local_bundle_path=directory,
    )
    (directory / "job.sbatch").write_text(
        backend.render_sbatch_script(bundle),
        encoding="utf-8",
    )
    bundle_files = ["job.json", "inference-input.json", "job.sbatch", *checkpoint_input_files]
    if base_model is not None:
        bundle_files.extend(item["path"] for item in base_model["package"]["files"])
    archive_path = directory / "job-bundle.zip"
    _deterministic_zip(archive_path, directory, bundle_files)
    key = (
        f"projects/{run.project_id}/inference/runs/{run.id}/"
        f"{uuid4().hex}-job-bundle.zip"
    )
    if uploaded_keys is not None:
        uploaded_keys.append(key)
    stored = storage.put_file(key, archive_path, content_type="application/zip")
    artifact = register_stored_artifact(
        db,
        project_id=run.project_id,
        artifact_type="inference_job_bundle",
        stored=stored,
        manifest={
            "schema_version": "inference-job-bundle-v1",
            "run_id": run.id,
            "checkpoint_checksum_sha256": checkpoint_identity,
            "corpus_input_checksum_sha256": sha256_file(corpus_path),
            "files": bundle_files,
        },
        created_by_user_id=run.created_by_user_id,
        schema_version="inference-job-bundle-v1",
    )
    add_lineage_edge(
        db,
        upstream_artifact_id=run.checkpoint.artifact_id,
        downstream_artifact_id=artifact.id,
        relationship_type="bundled_for_inference",
    )
    if base_asset is not None:
        add_lineage_edge(
            db,
            upstream_artifact_id=base_asset.package.lineage_artifact_id,
            downstream_artifact_id=artifact.id,
            relationship_type="used_base_model",
        )
    add_lineage_edge(
        db,
        upstream_artifact_id=run.corpus_snapshot.artifact_id,
        downstream_artifact_id=artifact.id,
        relationship_type="bundled_for_inference",
    )
    run.metrics = {**run.metrics, "bundle_artifact_id": artifact.id}
    # Submission owns the transaction: retain its run lock while publishing
    # the external job ID, including the bundle's files and lineage records.
    db.flush()
    return bundle


def _retrieve_remote_result(
    backend: SSHSlurmComputeBackend,
    *,
    run_id: int,
    output_root: Path,
) -> dict:
    output_root.mkdir(parents=True, exist_ok=True)
    job_key = f"inference-{run_id}"
    try:
        backend.collect_outputs(
            job_key=job_key,
            output_root=output_root,
            limits=OutputTransferLimits(
                max_files=64,
                max_file_bytes=2 * 1024 * 1024 * 1024,
                max_total_bytes=4 * 1024 * 1024 * 1024,
            ),
        )
        backend.collect_scheduler_logs(job_key=job_key, output_root=output_root)
    except ComputeBackendError as exc:
        raise ConflictError(str(exc)) from exc
    manifest_path = output_root / "artifact-manifest.json"
    try:
        artifact_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        valid_manifest = (
            isinstance(artifact_manifest, dict)
            and artifact_manifest.get("schema_version") == RESULT_SCHEMA_VERSION
            and artifact_manifest.get("kind") == "inference"
            and artifact_manifest.get("job_key") == f"inference:{run_id}"
            and artifact_manifest.get("status") == "succeeded"
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _CorruptRemoteOutputError(
            "Remote inference manifest could not be read or parsed"
        ) from exc
    if not valid_manifest:
        raise _CorruptRemoteOutputError("Remote inference result does not match this run")
    scheduler_logs = [
        path.read_text(encoding="utf-8", errors="replace")
        for path in (output_root / "scheduler.stdout", output_root / "scheduler.stderr")
        if path.is_file()
    ]
    if scheduler_logs:
        with (output_root / "infer.log").open("a", encoding="utf-8") as stream:
            stream.write("\n" + "\n".join(scheduler_logs))
    return artifact_manifest


def finalize_remote_inference(
    db: Session,
    storage: ObjectStorage,
    *,
    run_id: int,
    backend: SSHSlurmComputeBackend,
    work_root: str | Path | None = None,
) -> InferenceRun:
    root = (
        Path(work_root)
        if work_root is not None
        else Path(settings.local_attempt_root)
    )
    uploaded_keys: list[str] = []
    try:
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(
            prefix=f"al-medlit-inference-finalization-{run_id}-", dir=root,
        ) as temporary:
            run = service.lock_inference_run(db, run_id)
            if run.status != "succeeded" and not (
                run.status == "running" and run.metrics.get("remote_result_ready")
            ):
                raise ConflictError("Remote inference outputs are not ready to finalize")
            if (
                run.diagnostics_artifact_id is not None
                and run.metrics.get("inference_log_artifact_id") is not None
            ):
                db.rollback()
                return run
            return _finalize_locked_remote_inference(
                db,
                storage,
                run=run,
                backend=backend,
                work_root=temporary,
                uploaded_keys=uploaded_keys,
            )
    except _CorruptRemoteOutputError as exc:
        db.rollback()
        _record_orphans(
            db,
            uploaded_keys,
            origin="inference_finalization_corrupt",
            error=exc,
        )
        _mark_remote_failed(db, run_id, exc)
        raise
    except ObjectStorageError as exc:
        db.rollback()
        _record_orphans(
            db,
            uploaded_keys,
            origin="inference_finalization_rollback",
            error=exc,
        )
        raise ConflictError(str(exc)) from exc
    except Exception as exc:
        db.rollback()
        _record_orphans(
            db,
            uploaded_keys,
            origin="inference_finalization_rollback",
            error=exc,
        )
        raise


def _finalize_locked_remote_inference(
    db: Session,
    storage: ObjectStorage,
    *,
    run: InferenceRun,
    backend: SSHSlurmComputeBackend,
    work_root: str | Path | None,
    uploaded_keys: list[str] | None = None,
) -> InferenceRun:
    root = (
        Path(work_root)
        if work_root is not None
        else Path(settings.local_attempt_root)
    )
    output_root = root / f"inference-run-{run.id}" / "outputs"
    _retrieve_remote_result(backend, run_id=run.id, output_root=output_root)
    try:
        inference_result = json.loads(
            (output_root / "inference-result.json").read_text(encoding="utf-8")
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _CorruptRemoteOutputError(
            "Remote inference results are missing or invalid JSON"
        ) from exc
    if (
        not isinstance(inference_result, dict)
        or inference_result.get("schema_version") != "inference-window-logits-v1"
        or inference_result.get("checkpoint_checksum_sha256")
        != run.checkpoint.artifact.content_hash
    ):
        raise _CorruptRemoteOutputError("Remote logits do not match the selected checkpoint")
    score_kind = _window_score_kind(run.checkpoint.manifest)

    sentence_score_threshold = _verified_sentence_score_threshold(
        storage, run.checkpoint, output_root.parent,
    )
    if sentence_score_threshold is not None and inference_result.get(
        "sentence_score_threshold"
    ) != sentence_score_threshold:
        raise _CorruptRemoteOutputError(
            "Remote sentence scorer threshold does not match the checkpoint"
        )

    rows_by_scope = defaultdict(list)
    try:
        for row in inference_result["windows"]:
            scope = (
                int(row["document_id"]),
                int(row["structure_version_id"]),
                int(row["target_version_id"]),
            )
            rows_by_scope[scope].append(row)
    except (KeyError, TypeError, ValueError) as exc:
        raise _CorruptRemoteOutputError("Remote inference windows payload is malformed") from exc

    decoded_by_scope = {}
    for (document_id, structure_version_id, target_version_id), rows in rows_by_scope.items():
        window_models = []
        window_logits = []
        for row in rows:
            try:
                stable_key = row["stable_key"]
                start_sentence_ordinal = int(row["start_sentence_ordinal"])
                end_sentence_ordinal = int(row["end_sentence_ordinal"])
                token_count = int(row["token_count"])
                parsed_logits = {int(ordinal): values for ordinal, values in row["logits"].items()}
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                raise _CorruptRemoteOutputError("Remote window logit row is malformed") from exc
            model = (
                db.query(InferenceWindow)
                .filter(
                    InferenceWindow.run_id == run.id,
                    InferenceWindow.stable_key == stable_key,
                )
                .first()
            )
            if model is None:
                model = InferenceWindow(
                    run_id=run.id,
                    document_id=document_id,
                    structure_version_id=structure_version_id,
                    target_version_id=target_version_id,
                    stable_key=stable_key,
                    start_sentence_ordinal=start_sentence_ordinal,
                    end_sentence_ordinal=end_sentence_ordinal,
                    token_count=token_count,
                    status="pending",
                )
                db.add(model)
                db.flush()
            window_models.append(model)
            window_logits.append(parsed_logits)
        try:
            aggregated = aggregate_window_logits(
                window_logits,
                score_kind=score_kind,
                method="mean",
            )
        except (DecoderError, ValueError, TypeError) as exc:
            raise _CorruptRemoteOutputError(f"Invalid remote window logits: {exc}") from exc
        sentences = (
            db.query(DocumentSentence)
            .filter(DocumentSentence.structure_version_id == structure_version_id)
            .order_by(DocumentSentence.ordinal)
            .all()
        )
        try:
            result = decode_evidence_blocks(
                [
                    SentenceDecodingInput(
                        id=sentence.id,
                        ordinal=sentence.ordinal,
                        start_char=sentence.start_offset,
                        end_char=sentence.end_offset,
                        section_path=tuple(sentence.section.path or []),
                    )
                    for sentence in sentences
                ],
                aggregated,
                DecoderConfig(
                    block_threshold=float(run.decoder_config["block_threshold"]),
                    allow_cross_section=bool(run.decoder_config["allow_cross_section"]),
                    merge_adjacent=bool(run.decoder_config["merge_adjacent"]),
                    sentence_score_threshold=sentence_score_threshold,
                ),
            )
        except (DecoderError, ValueError, TypeError) as exc:
            raise _CorruptRemoteOutputError(f"Invalid remote decoded blocks: {exc}") from exc
        decoded_by_scope[(document_id, structure_version_id, target_version_id)] = (
            result,
            [model.id for model in window_models],
        )

    log_path = output_root / "infer.log"
    if not log_path.is_file():
        raise _CorruptRemoteOutputError("Remote inference output is missing infer.log")

    diagnostics_artifact_id = run.diagnostics_artifact_id
    if diagnostics_artifact_id is None:
        diagnostics_artifact_id = service.store_inference_diagnostics(
            db,
            storage,
            run_id=run.id,
            diagnostics=inference_result,
            actor_user_id=run.created_by_user_id,
            commit=False,
        )
        if uploaded_keys is not None:
            diagnostics_artifact = db.get(LineageArtifact, diagnostics_artifact_id)
            if diagnostics_artifact is not None:
                uploaded_keys.append(diagnostics_artifact.storage_key)
    for scope, (result, window_ids) in decoded_by_scope.items():
        service.persist_decoder_result(
            db,
            run_id=run.id,
            document_id=scope[0],
            structure_version_id=scope[1],
            target_version_id=scope[2],
            result=result,
            source_window_ids=window_ids,
            diagnostics_artifact_id=diagnostics_artifact_id,
            commit=False,
        )
    log_key = (
        f"projects/{run.project_id}/inference/runs/{run.id}/"
        f"{uuid4().hex}-infer.log"
    )
    if uploaded_keys is not None:
        uploaded_keys.append(log_key)
    stored_log = storage.put_file(
        log_key,
        log_path,
        content_type="text/plain",
    )
    log_artifact = register_stored_artifact(
        db,
        project_id=run.project_id,
        artifact_type="inference_log",
        stored=stored_log,
        manifest={"schema_version": "inference-log-v1", "run_id": run.id},
        created_by_user_id=run.created_by_user_id,
        schema_version="inference-log-v1",
    )
    bundle_artifact_id = run.metrics.get("bundle_artifact_id")
    if bundle_artifact_id:
        add_lineage_edge(
            db,
            upstream_artifact_id=bundle_artifact_id,
            downstream_artifact_id=log_artifact.id,
            relationship_type="produced",
        )
    run.metrics = {
        **run.metrics,
        "window_count": sum(len(rows) for rows in rows_by_scope.values()),
        "candidate_count": (
            db.query(EvidenceCandidatePrediction)
            .filter(EvidenceCandidatePrediction.run_id == run.id)
            .count()
        ),
        "inference_log_artifact_id": log_artifact.id,
        "checkpoint_checksum_sha256": run.checkpoint.artifact.content_hash,
        "decoder_version": DECODER_VERSION,
        "score_kind": score_kind,
    }
    run.status = "succeeded"
    run.completed_at = datetime.now(UTC)
    db.commit()
    db.refresh(run)
    return run


def execute_inference_run(
    db: Session,
    storage: ObjectStorage,
    *,
    run_id: int,
    backend: ComputeBackend | None = None,
    work_root: str | Path | None = None,
) -> InferenceRun:
    run = service.get_inference_run(db, run_id)
    if run.compute_profile.backend == "local":
        return execute_local_inference(
            db,
            storage,
            run_id=run.id,
            work_root=work_root,
        )
    # Keep the lock through bundle creation and submission. A retry must
    # refresh the winner's state before deciding whether to submit again.
    run = service.lock_inference_run(db, run_id)
    selected_backend = backend or build_compute_backend(run.compute_profile)
    if not isinstance(selected_backend, SSHSlurmComputeBackend):
        raise ValidationError("SSH/Slurm inference requires the SSHSlurm compute backend")
    if run.status == "queued":
        root = (
            Path(work_root)
            if work_root is not None
            else Path(settings.local_attempt_root)
        )
        uploaded_keys: list[str] = []
        try:
            root.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(
                prefix=f"al-medlit-inference-submission-{run.id}-", dir=root,
            ) as temporary:
                bundle = build_inference_bundle(
                    db,
                    storage,
                    run_id=run.id,
                    backend=selected_backend,
                    work_root=temporary,
                    uploaded_keys=uploaded_keys,
                )
                run = service.submit_inference_run(
                    db,
                    run_id=run.id,
                    bundle=bundle,
                    backend=selected_backend,
                )
        except ObjectStorageError as exc:
            db.rollback()
            _record_orphans(
                db,
                uploaded_keys,
                origin="inference_bundle_rollback",
                error=exc,
            )
            raise ConflictError(str(exc)) from exc
        except Exception as exc:
            db.rollback()
            _record_orphans(
                db,
                uploaded_keys,
                origin="inference_bundle_rollback",
                error=exc,
            )
            raise
    elif run.status in service.OPEN_RUN_STATUSES:
        run = service.reconcile_inference_run(
            db,
            run_id=run.id,
            backend=selected_backend,
        )
    if run.status == "succeeded" or (
        run.status == "running" and run.metrics.get("remote_result_ready")
    ):
        return finalize_remote_inference(
            db,
            storage,
            run_id=run.id,
            backend=selected_backend,
            work_root=work_root,
        )
    return run
