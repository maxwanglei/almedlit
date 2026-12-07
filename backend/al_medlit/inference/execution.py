"""Dependency-free local inference used by CI and smoke deployments."""

from __future__ import annotations

import gzip
import json
import logging
from collections import defaultdict
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, joinedload

from al_medlit.core.archive import (
    FORBIDDEN_PICKLE_SUFFIXES,
    ArchiveExtractionError,
    ArchiveExtractionLimits,
    extract_zip_bounded,
    write_deterministic_zip,
)
from al_medlit.core.config import settings
from al_medlit.core.exceptions import ConflictError, NotFoundError, ValidationError
from al_medlit.core.storage import ObjectStorage, ObjectStorageError, StoredObject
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
from al_medlit.lineage.service import (
    _record_orphan_if_unreferenced,
    add_lineage_edge,
    canonical_json_bytes,
    register_stored_artifact,
)
from al_medlit.project.models import Project
from al_medlit.training.compute.base import (
    ComputeBackend,
    ComputeBackendError,
    ComputeSubmission,
    JobBundle,
)
from al_medlit.training.compute.slurm import (
    OutputTransferLimits,
    SSHSlurmComputeBackend,
)
from al_medlit.training.compute_profiles import build_compute_backend
from al_medlit.training.models import ComputeProfile
from al_medlit.training.runner import (
    NEURAL_MODEL_TYPES,
    PEFT_MODEL_TYPES,
    RESULT_SCHEMA_VERSION,
    _resolve_torch_device,
    sha256_file,
)
from al_medlit.training.windowing import (
    EvidenceBlockWindowBuilder,
    TargetCondition,
    WindowBuilderConfig,
    WindowBuildError,
    WindowSentenceInput,
)

logger = logging.getLogger(__name__)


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


@dataclass(frozen=True, slots=True)
class _PackageFileSpec:
    relative_path: str
    checksum_sha256: str
    size_bytes: int
    storage_key: str


@dataclass(frozen=True, slots=True)
class _PackageSpec:
    manifest_digest: str
    lineage_artifact_id: int
    files: tuple[_PackageFileSpec, ...]


@dataclass(frozen=True, slots=True)
class _BaseModelSpec:
    asset_id: int
    package_id: int
    exact_revision: str
    package: _PackageSpec


@dataclass(frozen=True, slots=True)
class _CheckpointSpec:
    id: int
    artifact_id: int
    artifact_storage_key: str
    artifact_content_hash: str
    artifact_size_bytes: int
    model_type: str
    training_mode: str
    manifest: dict
    use_direct_package: bool
    package: _PackageSpec | None
    base_model: _BaseModelSpec | None


@dataclass(frozen=True, slots=True)
class _PreparedInferenceBundle:
    bundle: JobBundle
    stored: StoredObject
    manifest: dict
    checkpoint_artifact_id: int
    base_model_artifact_id: int | None
    corpus_snapshot_artifact_id: int


@dataclass(frozen=True, slots=True)
class _ParsedRemoteWindow:
    stable_key: str
    document_id: int
    structure_version_id: int
    target_version_id: int
    start_sentence_ordinal: int
    end_sentence_ordinal: int
    token_count: int
    logits: dict[int, object]


@dataclass(frozen=True, slots=True)
class _DetachedLocalSentence:
    id: int
    ordinal: int
    paragraph_ordinal: int
    section_path: tuple[str, ...]
    text: str
    start_char: int
    end_char: int


@dataclass(frozen=True, slots=True)
class _DetachedLocalTarget:
    id: int
    key: str
    name: str
    text: str


@dataclass(frozen=True, slots=True)
class _LocalWindowSpec:
    stable_key: str
    document_id: int
    structure_version_id: int
    target_version_id: int
    start_sentence_ordinal: int
    end_sentence_ordinal: int
    token_count: int


def _preload_local_inference_inputs(
    db: Session,
    run: InferenceRun,
) -> tuple[
    tuple[tuple[int, int], ...],
    dict[int, tuple[_DetachedLocalSentence, ...]],
    tuple[_DetachedLocalTarget, ...],
    tuple[_LocalWindowSpec, ...],
]:
    snapshot_docs = tuple(
        (item.document_id, item.structure_version_id)
        for item in run.corpus_snapshot.documents
    )
    sentences_by_sv_id: dict[int, tuple[_DetachedLocalSentence, ...]] = {}
    for document_id, structure_version_id in snapshot_docs:
        if structure_version_id in sentences_by_sv_id:
            continue
        document = db.get(Document, document_id)
        sentence_models = (
            db.query(DocumentSentence)
            .options(
                joinedload(DocumentSentence.paragraph),
                joinedload(DocumentSentence.section),
            )
            .filter(DocumentSentence.structure_version_id == structure_version_id)
            .order_by(DocumentSentence.ordinal)
            .all()
        )
        sentences_by_sv_id[structure_version_id] = tuple(
            _DetachedLocalSentence(
                id=sentence.id,
                ordinal=sentence.ordinal,
                paragraph_ordinal=sentence.paragraph.ordinal,
                section_path=tuple(sentence.section.path or ()),
                text=document.text[sentence.start_offset : sentence.end_offset],
                start_char=sentence.start_offset,
                end_char=sentence.end_offset,
            )
            for sentence in sentence_models
        )

    targets: list[_DetachedLocalTarget] = []
    for target_id in run.target_version_ids:
        target_version = db.get(EvidenceTargetVersion, target_id)
        targets.append(
            _DetachedLocalTarget(
                id=target_version.id,
                key=target_version.target.key,
                name=target_version.target.name,
                text=target_version.text,
            )
        )

    existing_windows = tuple(
        _LocalWindowSpec(
            stable_key=window.stable_key,
            document_id=window.document_id,
            structure_version_id=window.structure_version_id,
            target_version_id=window.target_version_id,
            start_sentence_ordinal=window.start_sentence_ordinal,
            end_sentence_ordinal=window.end_sentence_ordinal,
            token_count=window.token_count,
        )
        for window in run.windows
    )
    return snapshot_docs, sentences_by_sv_id, tuple(targets), existing_windows


def _build_detached_local_windows(
    *,
    snapshot_docs: tuple[tuple[int, int], ...],
    sentences_by_sv_id: dict[int, tuple[_DetachedLocalSentence, ...]],
    targets: tuple[_DetachedLocalTarget, ...],
    existing_windows: tuple[_LocalWindowSpec, ...],
    window_config: dict,
    token_counter,
    max_tokens: int,
    reserved_special_tokens: int,
    target_conditioning: bool,
    marker_tokenizer=None,
) -> list[_LocalWindowSpec]:
    config = WindowBuilderConfig(
        max_tokens=max_tokens,
        overlap_tokens=window_config["overlap_tokens"],
        target_conditioning=target_conditioning,
        require_reviewed_gold=False,
        reject_oversized_sentences=True,
        reserved_special_tokens=reserved_special_tokens,
    )
    builder = EvidenceBlockWindowBuilder(token_counter, config)
    existing_keys = {window.stable_key for window in existing_windows}
    built_windows = list(existing_windows)

    for document_id, structure_version_id in snapshot_docs:
        sentences = sentences_by_sv_id[structure_version_id]
        sentence_inputs = [
            WindowSentenceInput(
                id=sentence.id,
                ordinal=sentence.ordinal,
                paragraph_ordinal=sentence.paragraph_ordinal,
                section_path=sentence.section_path,
                text=sentence.text,
                start_char=sentence.start_char,
                end_char=sentence.end_char,
                token_count=(
                    1 + len(marker_tokenizer.encode(sentence.text, add_special_tokens=False))
                    if marker_tokenizer is not None
                    else None
                ),
            )
            for sentence in sentences
        ]
        for target in targets:
            target_token_count = (
                (
                    1 + len(marker_tokenizer.encode(target.text, add_special_tokens=False))
                    if target_conditioning
                    else 0
                )
                if marker_tokenizer is not None
                else None
            )
            try:
                result = builder.build(
                    document_id=document_id,
                    structure_version_id=structure_version_id,
                    target=TargetCondition(
                        id=target.id,
                        key=target.key,
                        name=target.name,
                        text=target.text,
                    ),
                    sentences=sentence_inputs,
                    target_token_count=target_token_count,
                )
            except WindowBuildError as exc:
                raise ValidationError(str(exc)) from exc
            for window in result.windows:
                if window.id in existing_keys:
                    continue
                built_windows.append(
                    _LocalWindowSpec(
                        stable_key=window.id,
                        document_id=document_id,
                        structure_version_id=structure_version_id,
                        target_version_id=target.id,
                        start_sentence_ordinal=window.start_sentence_ordinal,
                        end_sentence_ordinal=window.end_sentence_ordinal,
                        token_count=window.token_count,
                    )
                )
                existing_keys.add(window.id)

    return built_windows


def _extract_package_spec(package) -> _PackageSpec:
    return _PackageSpec(
        manifest_digest=package.manifest_digest,
        lineage_artifact_id=package.lineage_artifact_id,
        files=tuple(
            _PackageFileSpec(
                relative_path=item.relative_path,
                checksum_sha256=item.checksum_sha256,
                size_bytes=item.size_bytes,
                storage_key=item.blob.storage_key,
            )
            for item in package.files
        ),
    )


def _extract_checkpoint_spec(
    db: Session,
    checkpoint,
    *,
    include_base_model: bool = False,
) -> _CheckpointSpec:
    use_direct = _uses_direct_checkpoint_package(checkpoint)
    package_spec = _extract_package_spec(checkpoint.package) if use_direct else None
    base_model_spec = None
    if include_base_model and checkpoint.model_type in PEFT_MODEL_TYPES:
        base_asset = service.resolve_peft_base_model_asset(db, checkpoint)
        base_model_spec = _BaseModelSpec(
            asset_id=base_asset.id,
            package_id=base_asset.package_id,
            exact_revision=base_asset.exact_revision,
            package=_extract_package_spec(base_asset.package),
        )
    return _CheckpointSpec(
        id=checkpoint.id,
        artifact_id=checkpoint.artifact_id,
        artifact_storage_key=checkpoint.artifact.storage_key,
        artifact_content_hash=checkpoint.artifact.content_hash,
        artifact_size_bytes=checkpoint.artifact.size_bytes,
        model_type=checkpoint.model_type,
        training_mode=checkpoint.training_mode,
        manifest=deepcopy(dict(checkpoint.manifest)),
        use_direct_package=use_direct,
        package=package_spec,
        base_model=base_model_spec,
    )


def _materialize_artifact_package(storage, package, destination: Path, *, label: str) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    resolved_root = destination.resolve()
    for package_file in package.files:
        path = (resolved_root / package_file.relative_path).resolve()
        if not path.is_relative_to(resolved_root):
            raise ConflictError(f"{label} package contains an unsafe path")
        storage_key = getattr(package_file, "storage_key", None)
        if storage_key is None:
            storage_key = package_file.blob.storage_key
        downloaded = storage.download_file(storage_key, path)
        if (
            downloaded.checksum_sha256 != package_file.checksum_sha256
            or downloaded.size_bytes != package_file.size_bytes
        ):
            raise ConflictError(f"{label} package checksum verification failed")
    return resolved_root


def _verified_sentence_score_threshold(
    storage: ObjectStorage,
    checkpoint: _CheckpointSpec,
    directory: Path,
) -> float | None:
    manifest = checkpoint.manifest
    model_type = manifest.get("model_type")
    if manifest.get("synthetic_mode") or model_type not in SENTENCE_SCORER_MODEL_TYPES:
        return None
    if checkpoint.use_direct_package and checkpoint.package is not None:
        checkpoint_root = _materialize_artifact_package(
            storage,
            checkpoint.package,
            directory / "threshold-checkpoint",
            label="Checkpoint",
        )
    else:
        downloaded_path = directory / "threshold-checkpoint.zip"
        downloaded = storage.download_file(checkpoint.artifact_storage_key, downloaded_path)
        if (
            downloaded.checksum_sha256 != checkpoint.artifact_content_hash
            or downloaded.size_bytes != checkpoint.artifact_size_bytes
        ):
            raise ConflictError("Checkpoint object does not match its immutable checksum")
        checkpoint_root = _extract_checkpoint(downloaded_path, directory / "threshold-checkpoint")
    try:
        return checkpoint_sentence_score_threshold(checkpoint_root, model_type=model_type)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ConflictError("Checkpoint sentence scorer metadata is invalid") from exc


def _lock_project_and_inference_run(db: Session, run_id: int) -> InferenceRun:
    """Lock the parent Project before InferenceRun to match add_lineage_edge order."""
    project_id = (
        db.query(InferenceRun.project_id)
        .filter(InferenceRun.id == run_id)
        .scalar()
    )
    if project_id is None:
        raise NotFoundError("Inference run not found")
    (
        db.query(Project)
        .filter(Project.id == project_id)
        .populate_existing()
        .with_for_update()
        .one()
    )
    return service.lock_inference_run(db, run_id)


def _upload_compressed_diagnostics(
    storage: ObjectStorage,
    *,
    workspace_id: int,
    run_id: int,
    diagnostics: dict,
    uploaded_keys: list[str] | None,
) -> StoredObject:
    compressed = gzip.compress(canonical_json_bytes(diagnostics), mtime=0)
    key = (
        f"workspaces/{workspace_id}/inference/{run_id}/"
        f"{uuid4().hex}-diagnostics.json.gz"
    )
    if uploaded_keys is not None:
        uploaded_keys.append(key)
    return storage.put_stream(
        key,
        BytesIO(compressed),
        length=len(compressed),
        content_type="application/gzip",
    )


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
        db.rollback()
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
    run_id = run.id
    project_id = run.project_id
    workspace_id = db.get(Project, project_id).workspace_id
    window_config = deepcopy(dict(run.window_config))
    decoder_config = deepcopy(dict(run.decoder_config))
    existing_diagnostics_artifact_id = run.diagnostics_artifact_id
    checkpoint_spec = _extract_checkpoint_spec(
        db,
        run.checkpoint,
        include_base_model=True,
    )
    snapshot_docs, sentences_by_sv_id, targets, existing_windows = (
        _preload_local_inference_inputs(db, run)
    )
    # End all read transactions before S3 downloads, windowing, inference, and decoding.
    db.rollback()

    synthetic_mode = bool(checkpoint_spec.manifest.get("synthetic_mode"))
    model_type = str(
        checkpoint_spec.manifest.get("model_type", "evidence_block_sentence_tagger")
    )

    from al_medlit.training.model_types.evidence_conventional.model import (
        CONVENTIONAL_MODEL_TYPES,
    )

    conventional = model_type in CONVENTIONAL_MODEL_TYPES
    neural = model_type in NEURAL_MODEL_TYPES
    score_kind = _window_score_kind(checkpoint_spec.manifest)

    runtime_root = (
        Path(work_root)
        if work_root is not None
        else Path(settings.local_attempt_root)
    )
    run_root = runtime_root / f"inference-run-{run_id}"
    checkpoint_path = run_root / "checkpoint.zip"
    checkpoint_root = None
    if checkpoint_spec.use_direct_package and checkpoint_spec.package is not None:
        checkpoint_root = _materialize_artifact_package(
            storage,
            checkpoint_spec.package,
            run_root / f"checkpoint-package-{checkpoint_spec.package.manifest_digest}",
            label="Checkpoint",
        )
    else:
        downloaded = storage.download_file(
            checkpoint_spec.artifact_storage_key,
            checkpoint_path,
        )
        if (
            downloaded.checksum_sha256 != checkpoint_spec.artifact_content_hash
            or downloaded.size_bytes != checkpoint_spec.artifact_size_bytes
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
        if checkpoint_spec.base_model is None:
            raise ValidationError("PEFT checkpoint is missing its immutable base model")
        base_root = _materialize_artifact_package(
            storage,
            checkpoint_spec.base_model.package,
            run_root / "base-model",
            label="Base-model",
        )
        reference = ImmutableBaseModelReference(
            asset_id=checkpoint_spec.base_model.asset_id,
            package_id=checkpoint_spec.base_model.package_id,
            manifest_digest=checkpoint_spec.base_model.package.manifest_digest,
            exact_revision=checkpoint_spec.base_model.exact_revision,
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

    window_specs = _build_detached_local_windows(
        snapshot_docs=snapshot_docs,
        sentences_by_sv_id=sentences_by_sv_id,
        targets=targets,
        existing_windows=existing_windows,
        window_config=window_config,
        token_counter=token_counter,
        max_tokens=(
            min(int(window_config["max_tokens"]), predictor.config.max_length)
            if marker_tokenizer is not None
            else int(window_config["max_tokens"])
        ),
        reserved_special_tokens=(
            (3 if predictor.config.target_conditioning else 2)
            if marker_tokenizer is not None
            else 4
        ),
        target_conditioning=(
            predictor.config.target_conditioning
            if marker_tokenizer is not None
            else checkpoint_spec.training_mode == "conditioned"
        ),
        marker_tokenizer=marker_tokenizer,
    )

    targets_by_id = {target.id: target for target in targets}
    windows_by_scope: dict[tuple[int, int, int], list[_LocalWindowSpec]] = defaultdict(list)
    for window in window_specs:
        windows_by_scope[
            (window.document_id, window.structure_version_id, window.target_version_id)
        ].append(window)

    conventional_threshold = (
        predictor.config.sentence_score_threshold
        if conventional and not synthetic_mode and predictor.produces_sentence_scores
        else None
    )
    decoded_by_scope = {}
    diagnostics_scopes = []
    for (document_id, structure_version_id, target_version_id), scope_windows in sorted(
        windows_by_scope.items()
    ):
        sentences = sentences_by_sv_id[structure_version_id]
        window_logits = []
        target = targets_by_id[target_version_id]
        doc_conventional_probabilities: dict[int, tuple[float, float, float]] = {}
        if conventional and not synthetic_mode:
            from al_medlit.training.model_types.evidence_conventional.model import (
                predict_window,
            )

            values = predict_window(
                predictor,
                target_text=target.text,
                sentences=[sentence.text for sentence in sentences],
                sentence_ordinals=[sentence.ordinal for sentence in sentences],
            )
            if predictor.produces_sentence_scores:
                probabilities = sentence_score_probabilities(
                    values,
                    threshold=conventional_threshold,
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
                        target_text=target.text,
                        sentences=tuple(
                            sentence.text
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
                    "target": {"id": target_version_id, "text": target.text},
                    "sentences": [
                        {
                            "ordinal": sentence.ordinal,
                            "text": sentence.text,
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
                    target_text=target.text,
                    sentences=[sentence.text for sentence in selected_sentences],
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
                    start_char=sentence.start_char,
                    end_char=sentence.end_char,
                    section_path=sentence.section_path,
                )
                for sentence in sentences
            ],
            aggregated,
            DecoderConfig(
                block_threshold=float(decoder_config["block_threshold"]),
                allow_cross_section=bool(decoder_config["allow_cross_section"]),
                merge_adjacent=bool(decoder_config["merge_adjacent"]),
                sentence_score_threshold=conventional_threshold,
            ),
        )
        decoded_by_scope[(document_id, structure_version_id, target_version_id)] = (
            result,
            [window.stable_key for window in scope_windows],
        )
        diagnostics_scopes.append(
            {
                "document_id": document_id,
                "structure_version_id": structure_version_id,
                "target_version_id": target_version_id,
                "window_stable_keys": [window.stable_key for window in scope_windows],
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

    diagnostics_payload = {
        "schema_version": "inference-diagnostics-v1",
        "synthetic_mode": synthetic_mode,
        "checkpoint_id": checkpoint_spec.id,
        "checkpoint_checksum_sha256": checkpoint_spec.artifact_content_hash,
        "decoder_config": decoder_config,
        "decoder_version": DECODER_VERSION,
        "score_kind": score_kind,
        "scopes": diagnostics_scopes,
    }

    stored_diagnostics = None
    if existing_diagnostics_artifact_id is None:
        stored_diagnostics = _upload_compressed_diagnostics(
            storage,
            workspace_id=workspace_id,
            run_id=run_id,
            diagnostics=diagnostics_payload,
            uploaded_keys=uploaded_keys,
        )

    run = _lock_project_and_inference_run(db, run_id)
    if run.status != "running":
        db.rollback()
        _record_orphans(
            db,
            uploaded_keys or [],
            origin="local_inference_superseded",
            error=ConflictError("Inference run is no longer running"),
        )
        return service.get_inference_run(db, run_id)

    windows_by_key = {window.stable_key: window for window in run.windows}
    new_windows: list[InferenceWindow] = []
    for window_spec in window_specs:
        if window_spec.stable_key in windows_by_key:
            continue
        model = InferenceWindow(
            run_id=run.id,
            document_id=window_spec.document_id,
            structure_version_id=window_spec.structure_version_id,
            target_version_id=window_spec.target_version_id,
            stable_key=window_spec.stable_key,
            start_sentence_ordinal=window_spec.start_sentence_ordinal,
            end_sentence_ordinal=window_spec.end_sentence_ordinal,
            token_count=window_spec.token_count,
            status="pending",
        )
        new_windows.append(model)
        windows_by_key[window_spec.stable_key] = model
    if new_windows:
        db.add_all(new_windows)
    db.flush()

    superseded_keys: list[str] = []
    diagnostics_artifact_id = run.diagnostics_artifact_id
    if diagnostics_artifact_id is None:
        diagnostics_artifact_id = service.store_inference_diagnostics(
            db,
            storage,
            run_id=run.id,
            diagnostics=diagnostics_payload,
            actor_user_id=run.created_by_user_id,
            commit=False,
            stored=stored_diagnostics,
        )
    elif stored_diagnostics is not None:
        superseded_keys.append(stored_diagnostics.key)

    for (document_id, structure_version_id, target_version_id), (
        result,
        scope_window_keys,
    ) in decoded_by_scope.items():
        service.persist_decoder_result(
            db,
            run_id=run.id,
            document_id=document_id,
            structure_version_id=structure_version_id,
            target_version_id=target_version_id,
            result=result,
            source_window_ids=[windows_by_key[key].id for key in scope_window_keys],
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
        "window_count": len(window_specs),
        "candidate_count": candidate_count,
        "checkpoint_checksum_sha256": checkpoint_spec.artifact_content_hash,
        "decoder_version": DECODER_VERSION,
        "score_kind": score_kind,
    }
    db.commit()
    db.refresh(run)
    if superseded_keys:
        _record_orphans(
            db,
            superseded_keys,
            origin="local_inference_superseded",
            error=ConflictError("Inference diagnostics already stored"),
        )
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


def _stage_and_upload_inference_bundle(
    db: Session,
    storage: ObjectStorage,
    *,
    run_id: int,
    backend: SSHSlurmComputeBackend,
    work_root: str | Path | None = None,
    uploaded_keys: list[str] | None = None,
) -> _PreparedInferenceBundle:
    run = service.get_inference_run(db, run_id)
    project = db.get(Project, run.project_id)
    if project is None:
        raise ValidationError("Inference project not found")
    workspace_id = project.workspace_id
    project_id = run.project_id
    corpus_snapshot_id = run.corpus_snapshot_id
    corpus_snapshot_artifact_id = run.corpus_snapshot.artifact_id
    window_config = deepcopy(dict(run.window_config))
    decoder_config = deepcopy(dict(run.decoder_config))
    checkpoint_spec = _extract_checkpoint_spec(
        db,
        run.checkpoint,
        include_base_model=True,
    )
    documents = []
    for snapshot_document in run.corpus_snapshot.documents:
        document = db.get(Document, snapshot_document.document_id)
        sentences = (
            db.query(DocumentSentence)
            .options(joinedload(DocumentSentence.paragraph), joinedload(DocumentSentence.section))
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
    # Release any read transaction before downloading/uploading objects in S3.
    db.rollback()

    root = (
        Path(work_root)
        if work_root is not None
        else Path(settings.local_attempt_root)
    )
    directory = root / f"inference-run-{run_id}"
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint_identity = checkpoint_spec.artifact_content_hash
    checkpoint_input_files: list[str] = []
    checkpoint_metadata = {
        "checksum_sha256": checkpoint_identity,
        "checkpoint_id": checkpoint_spec.id,
        "training_mode": checkpoint_spec.training_mode,
        "manifest": checkpoint_spec.manifest,
    }
    if checkpoint_spec.use_direct_package and checkpoint_spec.package is not None:
        checkpoint_prefix = "checkpoint-package"
        _materialize_artifact_package(
            storage,
            checkpoint_spec.package,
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
            for item in checkpoint_spec.package.files
        ]
        checkpoint_input_files.extend(item["path"] for item in package_files)
        checkpoint_metadata["package"] = {
            "path": checkpoint_prefix,
            "manifest_sha256": checkpoint_spec.package.manifest_digest,
            "files": package_files,
        }
    else:
        checkpoint_path = directory / "checkpoint.zip"
        downloaded = storage.download_file(
            checkpoint_spec.artifact_storage_key,
            checkpoint_path,
        )
        if (
            downloaded.checksum_sha256 != checkpoint_identity
            or downloaded.size_bytes != checkpoint_spec.artifact_size_bytes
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
        storage,
        checkpoint_spec,
        directory,
    )

    base_model = None
    if checkpoint_spec.base_model is not None:
        materialized_root = _materialize_artifact_package(
            storage,
            checkpoint_spec.base_model.package,
            directory / "base-model-package",
            label="Base-model",
        )
        base_package_files = [
            {
                "path": f"base-model-package/{item.relative_path}",
                "relative_path": item.relative_path,
                "checksum_sha256": item.checksum_sha256,
                "size_bytes": item.size_bytes,
            }
            for item in checkpoint_spec.base_model.package.files
        ]
        base_model = {
            "base_model_asset_id": checkpoint_spec.base_model.asset_id,
            "base_model_package_id": checkpoint_spec.base_model.package_id,
            "base_model_manifest_sha256": checkpoint_spec.base_model.package.manifest_digest,
            "base_model_exact_revision": checkpoint_spec.base_model.exact_revision,
            "package": {
                "path": materialized_root.relative_to(directory).as_posix(),
                "manifest_sha256": checkpoint_spec.base_model.package.manifest_digest,
                "files": base_package_files,
            },
        }

    corpus_path = directory / "inference-input.json"
    corpus_path.write_bytes(
        _canonical_json(
            {
                "schema_version": "inference-input-v1",
                "corpus_snapshot_id": corpus_snapshot_id,
                "documents": documents,
                "targets": targets,
            }
        )
    )
    job_manifest = {
        "schema_version": "al-medlit-job-v1",
        "kind": "inference",
        "job_key": f"inference:{run_id}",
        "run_id": run_id,
        "workspace_id": workspace_id,
        "window_config": window_config,
        "decoder_config": decoder_config,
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
        job_key=f"inference-{run_id}",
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
        f"projects/{project_id}/inference/runs/{run_id}/"
        f"{uuid4().hex}-job-bundle.zip"
    )
    if uploaded_keys is not None:
        uploaded_keys.append(key)
    stored = storage.put_file(key, archive_path, content_type="application/zip")
    return _PreparedInferenceBundle(
        bundle=bundle,
        stored=stored,
        manifest={
            "schema_version": "inference-job-bundle-v1",
            "run_id": run_id,
            "checkpoint_checksum_sha256": checkpoint_identity,
            "corpus_input_checksum_sha256": sha256_file(corpus_path),
            "files": bundle_files,
        },
        checkpoint_artifact_id=checkpoint_spec.artifact_id,
        base_model_artifact_id=(
            checkpoint_spec.base_model.package.lineage_artifact_id
            if checkpoint_spec.base_model is not None
            else None
        ),
        corpus_snapshot_artifact_id=corpus_snapshot_artifact_id,
    )


def _record_inference_bundle_artifact(
    db: Session,
    run: InferenceRun,
    prepared: _PreparedInferenceBundle,
) -> None:
    artifact = register_stored_artifact(
        db,
        project_id=run.project_id,
        artifact_type="inference_job_bundle",
        stored=prepared.stored,
        manifest=prepared.manifest,
        created_by_user_id=run.created_by_user_id,
        schema_version="inference-job-bundle-v1",
    )
    add_lineage_edge(
        db,
        upstream_artifact_id=prepared.checkpoint_artifact_id,
        downstream_artifact_id=artifact.id,
        relationship_type="bundled_for_inference",
    )
    if prepared.base_model_artifact_id is not None:
        add_lineage_edge(
            db,
            upstream_artifact_id=prepared.base_model_artifact_id,
            downstream_artifact_id=artifact.id,
            relationship_type="used_base_model",
        )
    add_lineage_edge(
        db,
        upstream_artifact_id=prepared.corpus_snapshot_artifact_id,
        downstream_artifact_id=artifact.id,
        relationship_type="bundled_for_inference",
    )
    run.metrics = {**run.metrics, "bundle_artifact_id": artifact.id}


def build_inference_bundle(
    db: Session,
    storage: ObjectStorage,
    *,
    run_id: int,
    backend: SSHSlurmComputeBackend,
    work_root: str | Path | None = None,
    uploaded_keys: list[str] | None = None,
) -> JobBundle:
    prepared = _stage_and_upload_inference_bundle(
        db,
        storage,
        run_id=run_id,
        backend=backend,
        work_root=work_root,
        uploaded_keys=uploaded_keys,
    )
    run = _lock_project_and_inference_run(db, run_id)
    _record_inference_bundle_artifact(db, run, prepared)
    db.flush()
    return prepared.bundle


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
    log_path = output_root / "infer.log"
    if log_path.is_symlink() or not log_path.is_file():
        raise _CorruptRemoteOutputError("Remote inference output is missing infer.log")
    scheduler_logs = [
        path.read_text(encoding="utf-8", errors="replace")
        for path in (output_root / "scheduler.stdout", output_root / "scheduler.stderr")
        if path.is_file()
    ]
    if scheduler_logs:
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write("\n" + "\n".join(scheduler_logs))
    return artifact_manifest


def _require_nonbool_int(value: object, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("Expected an integer value")
    if minimum is not None and value < minimum:
        raise ValueError("Integer value below allowed minimum")
    return value


def _parse_and_validate_remote_windows(
    inference_result: dict,
    expected_scopes: set[tuple[int, int, int]],
) -> dict[tuple[int, int, int], list[_ParsedRemoteWindow]]:
    windows_payload = inference_result.get("windows")
    if not isinstance(windows_payload, list) or not windows_payload:
        raise _CorruptRemoteOutputError("Remote inference output contains no windows")

    rows_by_scope: dict[tuple[int, int, int], list[_ParsedRemoteWindow]] = defaultdict(list)
    seen_keys: set[str] = set()
    for row in windows_payload:
        if not isinstance(row, dict):
            raise _CorruptRemoteOutputError("Remote inference windows payload is malformed")
        try:
            document_id = _require_nonbool_int(row["document_id"], minimum=1)
            structure_version_id = _require_nonbool_int(row["structure_version_id"], minimum=1)
            target_version_id = _require_nonbool_int(row["target_version_id"], minimum=1)
            stable_key = row["stable_key"]
            if not isinstance(stable_key, str) or not stable_key or len(stable_key) > 80:
                raise ValueError("Invalid stable_key")
            if stable_key in seen_keys:
                raise ValueError("Duplicate stable_key")
            seen_keys.add(stable_key)
            start_sentence_ordinal = _require_nonbool_int(
                row["start_sentence_ordinal"], minimum=0
            )
            end_sentence_ordinal = _require_nonbool_int(
                row["end_sentence_ordinal"], minimum=start_sentence_ordinal
            )
            token_count = _require_nonbool_int(row["token_count"], minimum=1)
            raw_logits = row["logits"]
            if not isinstance(raw_logits, dict) or not raw_logits:
                raise ValueError("Window logits must be a non-empty mapping")
            parsed_logits = {
                int(ordinal): values
                for ordinal, values in raw_logits.items()
                if not isinstance(ordinal, bool)
            }
            if len(parsed_logits) != len(raw_logits):
                raise ValueError("Invalid sentence ordinal key in logits")
        except (KeyError, TypeError, ValueError) as exc:
            raise _CorruptRemoteOutputError("Remote window logit row is malformed") from exc

        scope = (document_id, structure_version_id, target_version_id)
        rows_by_scope[scope].append(
            _ParsedRemoteWindow(
                stable_key=stable_key,
                document_id=document_id,
                structure_version_id=structure_version_id,
                target_version_id=target_version_id,
                start_sentence_ordinal=start_sentence_ordinal,
                end_sentence_ordinal=end_sentence_ordinal,
                token_count=token_count,
                logits=parsed_logits,
            )
        )

    actual_scopes = set(rows_by_scope)
    if actual_scopes - expected_scopes:
        raise _CorruptRemoteOutputError(
            "Remote inference output references invalid or unpinned scope IDs"
        )
    if not expected_scopes or expected_scopes - actual_scopes:
        raise _CorruptRemoteOutputError(
            "Remote inference output is missing expected document/target scope windows"
        )
    return rows_by_scope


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
            run = service.get_inference_run(db, run_id)
            if run.status != "succeeded" and not (
                run.status == "running" and run.metrics.get("remote_result_ready")
            ):
                db.rollback()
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
    run_id = run.id
    project_id = run.project_id
    workspace_id = db.get(Project, project_id).workspace_id
    decoder_config = deepcopy(dict(run.decoder_config))
    existing_diagnostics_artifact_id = run.diagnostics_artifact_id
    checkpoint_spec = _extract_checkpoint_spec(db, run.checkpoint)
    target_version_ids = [int(target_id) for target_id in run.target_version_ids]
    existing_target_ids = {
        target_id
        for (target_id,) in (
            db.query(EvidenceTargetVersion.id)
            .filter(EvidenceTargetVersion.id.in_(target_version_ids))
            .all()
        )
    }
    snapshot_docs = [
        (item.document_id, item.structure_version_id)
        for item in run.corpus_snapshot.documents
    ]
    sentences_by_sv_id: dict[int, list[SentenceDecodingInput]] = {}
    for _doc_id, sv_id in snapshot_docs:
        if sv_id in sentences_by_sv_id:
            continue
        sentences = (
            db.query(DocumentSentence)
            .options(joinedload(DocumentSentence.section))
            .filter(DocumentSentence.structure_version_id == sv_id)
            .order_by(DocumentSentence.ordinal)
            .all()
        )
        sentences_by_sv_id[sv_id] = [
            SentenceDecodingInput(
                id=sentence.id,
                ordinal=sentence.ordinal,
                start_char=sentence.start_offset,
                end_char=sentence.end_offset,
                section_path=tuple(sentence.section.path or []),
            )
            for sentence in sentences
        ]
    expected_scopes = {
        (doc_id, sv_id, target_id)
        for doc_id, sv_id in snapshot_docs
        if sentences_by_sv_id.get(sv_id)
        for target_id in target_version_ids
        if target_id in existing_target_ids
    }
    # End any read transaction before SCP/SSH retrieval, decoding, and S3 I/O.
    db.rollback()

    root = (
        Path(work_root)
        if work_root is not None
        else Path(settings.local_attempt_root)
    )
    output_root = root / f"inference-run-{run_id}" / "outputs"
    _retrieve_remote_result(backend, run_id=run_id, output_root=output_root)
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
        != checkpoint_spec.artifact_content_hash
    ):
        raise _CorruptRemoteOutputError("Remote logits do not match the selected checkpoint")
    score_kind = _window_score_kind(checkpoint_spec.manifest)

    sentence_score_threshold = _verified_sentence_score_threshold(
        storage, checkpoint_spec, output_root.parent,
    )
    if sentence_score_threshold is not None and inference_result.get(
        "sentence_score_threshold"
    ) != sentence_score_threshold:
        raise _CorruptRemoteOutputError(
            "Remote sentence scorer threshold does not match the checkpoint"
        )

    rows_by_scope = _parse_and_validate_remote_windows(
        inference_result, expected_scopes
    )

    decoded_by_scope = {}
    for (document_id, structure_version_id, target_version_id), rows in rows_by_scope.items():
        try:
            aggregated = aggregate_window_logits(
                [row.logits for row in rows],
                score_kind=score_kind,
                method="mean",
            )
        except (DecoderError, ValueError, TypeError) as exc:
            raise _CorruptRemoteOutputError(f"Invalid remote window logits: {exc}") from exc
        try:
            result = decode_evidence_blocks(
                sentences_by_sv_id[structure_version_id],
                aggregated,
                DecoderConfig(
                    block_threshold=float(decoder_config["block_threshold"]),
                    allow_cross_section=bool(decoder_config["allow_cross_section"]),
                    merge_adjacent=bool(decoder_config["merge_adjacent"]),
                    sentence_score_threshold=sentence_score_threshold,
                ),
            )
        except (DecoderError, ValueError, TypeError) as exc:
            raise _CorruptRemoteOutputError(f"Invalid remote decoded blocks: {exc}") from exc
        decoded_by_scope[(document_id, structure_version_id, target_version_id)] = (
            result,
            rows,
        )

    log_path = output_root / "infer.log"
    if log_path.is_symlink() or not log_path.is_file():
        raise _CorruptRemoteOutputError("Remote inference output is missing infer.log")

    stored_diagnostics = None
    if existing_diagnostics_artifact_id is None:
        stored_diagnostics = _upload_compressed_diagnostics(
            storage,
            workspace_id=workspace_id,
            run_id=run_id,
            diagnostics=inference_result,
            uploaded_keys=uploaded_keys,
        )

    log_key = (
        f"projects/{project_id}/inference/runs/{run_id}/"
        f"{uuid4().hex}-infer.log"
    )
    if uploaded_keys is not None:
        uploaded_keys.append(log_key)
    stored_log = storage.put_file(
        log_key,
        log_path,
        content_type="text/plain",
    )

    run = _lock_project_and_inference_run(db, run_id)
    if (
        run.diagnostics_artifact_id is not None
        and run.metrics.get("inference_log_artifact_id") is not None
    ):
        db.rollback()
        _record_orphans(
            db,
            uploaded_keys or [],
            origin="inference_finalization_superseded",
            error=ConflictError("Remote inference was already finalized"),
        )
        return service.get_inference_run(db, run_id)
    if run.status != "succeeded" and not (
        run.status == "running" and run.metrics.get("remote_result_ready")
    ):
        db.rollback()
        raise ConflictError("Remote inference outputs are not ready to finalize")

    superseded_keys: list[str] = []
    diagnostics_artifact_id = run.diagnostics_artifact_id
    if diagnostics_artifact_id is None:
        diagnostics_artifact_id = service.store_inference_diagnostics(
            db,
            storage,
            run_id=run.id,
            diagnostics=inference_result,
            actor_user_id=run.created_by_user_id,
            commit=False,
            stored=stored_diagnostics,
        )
    elif stored_diagnostics is not None:
        superseded_keys.append(stored_diagnostics.key)

    existing_windows = {
        window.stable_key: window
        for window in (
            db.query(InferenceWindow)
            .filter(InferenceWindow.run_id == run.id)
            .all()
        )
    }
    for scope, (result, parsed_rows) in decoded_by_scope.items():
        window_models: list[InferenceWindow] = []
        for parsed_row in parsed_rows:
            model = existing_windows.get(parsed_row.stable_key)
            if model is None:
                model = InferenceWindow(
                    run_id=run.id,
                    document_id=parsed_row.document_id,
                    structure_version_id=parsed_row.structure_version_id,
                    target_version_id=parsed_row.target_version_id,
                    stable_key=parsed_row.stable_key,
                    start_sentence_ordinal=parsed_row.start_sentence_ordinal,
                    end_sentence_ordinal=parsed_row.end_sentence_ordinal,
                    token_count=parsed_row.token_count,
                    status="pending",
                )
                db.add(model)
                existing_windows[parsed_row.stable_key] = model
            elif (
                model.document_id != parsed_row.document_id
                or model.structure_version_id != parsed_row.structure_version_id
                or model.target_version_id != parsed_row.target_version_id
            ):
                raise _CorruptRemoteOutputError(
                    "Remote inference window key conflicts with an existing window scope"
                )
            window_models.append(model)
        try:
            db.flush()
            service.persist_decoder_result(
                db,
                run_id=run.id,
                document_id=scope[0],
                structure_version_id=scope[1],
                target_version_id=scope[2],
                result=result,
                source_window_ids=[model.id for model in window_models],
                diagnostics_artifact_id=diagnostics_artifact_id,
                commit=False,
            )
        except (ValidationError, IntegrityError) as exc:
            raise _CorruptRemoteOutputError(str(exc)) from exc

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
        "checkpoint_checksum_sha256": checkpoint_spec.artifact_content_hash,
        "decoder_version": DECODER_VERSION,
        "score_kind": score_kind,
    }
    run.status = "succeeded"
    run.completed_at = datetime.now(UTC)
    db.commit()
    db.refresh(run)
    if superseded_keys:
        _record_orphans(
            db,
            superseded_keys,
            origin="inference_finalization_superseded",
            error=ConflictError("Inference diagnostics already stored"),
        )
    return run


def _submit_remote_bundle(
    backend: SSHSlurmComputeBackend,
    bundle: JobBundle,
) -> ComputeSubmission:
    try:
        return backend.submit(bundle)
    except (ComputeBackendError, ObjectStorageError) as exc:
        raise ConflictError(str(exc)) from exc


def _commit_remote_submission(
    db: Session,
    *,
    run_id: int,
    prepared: _PreparedInferenceBundle,
    submission: ComputeSubmission,
    backend: SSHSlurmComputeBackend,
    uploaded_keys: list[str],
) -> InferenceRun:
    run = _lock_project_and_inference_run(db, run_id)
    if run.external_job_id is not None:
        db.rollback()
        _record_orphans(
            db,
            uploaded_keys,
            origin="inference_bundle_superseded",
            error=ConflictError("Inference run was already submitted"),
        )
        return service.get_inference_run(db, run_id)
    if run.status != "queued":
        terminal_status = run.status
        db.rollback()
        _record_orphans(
            db,
            uploaded_keys,
            origin="inference_bundle_superseded",
            error=ConflictError(f"Inference run status changed to '{terminal_status}'"),
        )
        if terminal_status in {"cancelled", "failed"}:
            try:
                backend.cancel(submission.external_job_id)
            except (ComputeBackendError, ObjectStorageError) as exc:
                logger.warning(
                    "Best-effort remote cancel failed for inference run %s (%s): %s",
                    run_id,
                    submission.external_job_id,
                    exc,
                )
        return service.get_inference_run(db, run_id)

    _record_inference_bundle_artifact(db, run, prepared)
    run.external_job_id = submission.external_job_id
    run.status = submission.status
    now = datetime.now(UTC)
    if submission.status == "running":
        run.started_at = now
    if submission.status in service.TERMINAL_RUN_STATUSES:
        run.completed_at = now
    run.metrics = {
        **run.metrics,
        "compute_submission": submission.metadata,
    }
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
    selected_backend = backend or build_compute_backend(run.compute_profile)
    if not isinstance(selected_backend, SSHSlurmComputeBackend):
        db.rollback()
        raise ValidationError("SSH/Slurm inference requires the SSHSlurm compute backend")
    status = run.status
    external_job_id = run.external_job_id
    remote_result_ready = bool(run.metrics.get("remote_result_ready"))
    # End the initial read transaction before S3, SCP, SSH submit(), or poll().
    db.rollback()

    if status == "queued" and external_job_id is None:
        root = (
            Path(work_root)
            if work_root is not None
            else Path(settings.local_attempt_root)
        )
        uploaded_keys: list[str] = []
        try:
            root.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(
                prefix=f"al-medlit-inference-submission-{run_id}-", dir=root,
            ) as temporary:
                prepared = _stage_and_upload_inference_bundle(
                    db,
                    storage,
                    run_id=run_id,
                    backend=selected_backend,
                    work_root=temporary,
                    uploaded_keys=uploaded_keys,
                )
                submission = _submit_remote_bundle(selected_backend, prepared.bundle)
                run = _commit_remote_submission(
                    db,
                    run_id=run_id,
                    prepared=prepared,
                    submission=submission,
                    backend=selected_backend,
                    uploaded_keys=uploaded_keys,
                )
                status = run.status
                remote_result_ready = bool(run.metrics.get("remote_result_ready"))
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
    elif (
        status in service.OPEN_RUN_STATUSES
        and external_job_id is not None
        and not remote_result_ready
    ):
        try:
            state = selected_backend.poll(external_job_id)
        except (ComputeBackendError, ObjectStorageError) as exc:
            raise ConflictError(str(exc)) from exc
        run = service.lock_inference_run(db, run_id)
        if run.external_job_id is not None and run.status in service.OPEN_RUN_STATUSES:
            service._apply_run_state(run, state)
            if run.status == "succeeded" and run.compute_profile.backend == "ssh_slurm":
                run.status = "running"
                run.completed_at = None
                run.metrics = {**run.metrics, "remote_result_ready": True}
            db.commit()
            db.refresh(run)
        else:
            db.rollback()
            run = service.get_inference_run(db, run_id)
        status = run.status
        remote_result_ready = bool(run.metrics.get("remote_result_ready"))

    if status == "succeeded" or (status == "running" and remote_result_ready):
        return finalize_remote_inference(
            db,
            storage,
            run_id=run_id,
            backend=selected_backend,
            work_root=work_root,
        )
    return run


def _as_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def reconcile_stale_inference_runs(
    db: Session,
    *,
    now: datetime | None = None,
    stale_after_seconds: int | None = None,
    limit: int = 200,
    should_stop: Callable[[], bool] | None = None,
) -> list[int]:
    """Fail abandoned local running inference runs past timeout."""

    timeout_seconds = (
        settings.training_max_runtime_seconds
        if stale_after_seconds is None
        else stale_after_seconds
    )
    if timeout_seconds < 60:
        raise ValidationError("Inference worker timeout must be at least 60 seconds")
    if should_stop is not None and should_stop():
        return []
    effective_now = now or datetime.now(UTC)
    cutoff = effective_now - timedelta(seconds=timeout_seconds)
    bounded_limit = min(max(limit, 1), 1000)

    def candidates():
        after_id = 0
        while True:
            batch = (
                db.query(InferenceRun)
                .join(ComputeProfile, ComputeProfile.id == InferenceRun.compute_profile_id)
                .filter(
                    ComputeProfile.backend == "local",
                    InferenceRun.status == "running",
                    InferenceRun.id > after_id,
                )
                .order_by(InferenceRun.id)
                .limit(200)
                .all()
            )
            if not batch:
                return
            after_id = batch[-1].id
            yield from batch

    recovered_ids: list[int] = []
    for candidate in candidates():
        if should_stop is not None and should_stop():
            db.rollback()
            break
        if len(recovered_ids) >= bounded_limit:
            break
        activity_at = candidate.started_at or candidate.updated_at or candidate.created_at
        if activity_at is not None and _as_utc(activity_at) > cutoff:
            continue
        run = service.lock_inference_run(db, candidate.id)
        if should_stop is not None and should_stop():
            db.rollback()
            break
        locked_activity_at = run.started_at or run.updated_at or run.created_at
        if (
            run.status != "running"
            or run.compute_profile is None
            or run.compute_profile.backend != "local"
            or (locked_activity_at is not None and _as_utc(locked_activity_at) > cutoff)
        ):
            db.rollback()
            continue
        run.status = "failed"
        run.completed_at = effective_now
        run.failure_reason = (
            "Local inference execution timed out after worker became unresponsive."
        )
        run.metrics = {
            **(run.metrics or {}),
            "local_recovery": {
                "detected_at": effective_now.isoformat(),
                "started_at": (
                    locked_activity_at.isoformat()
                    if locked_activity_at is not None
                    else None
                ),
                "stale_after_seconds": timeout_seconds,
                "outcome": "failed_timeout",
            },
        }
        db.commit()
        recovered_ids.append(run.id)
    db.rollback()
    return recovered_ids
