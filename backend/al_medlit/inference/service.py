import gzip
import logging
from collections.abc import Iterable
from datetime import UTC, datetime
from io import BytesIO
from uuid import uuid4

from sqlalchemy import and_, literal, or_, select, tuple_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from al_medlit.annotation.models import Annotation
from al_medlit.auth.models import User
from al_medlit.auth.tenancy import (
    assert_project_member,
    get_project_scoped_resource,
    has_assignment_bypass,
    resource_access_clause,
)
from al_medlit.core.exceptions import ConflictError, ForbiddenError, NotFoundError, ValidationError
from al_medlit.core.storage import ObjectStorage, ObjectStorageError, StoredObject
from al_medlit.corpus.models import Document, DocumentSentence
from al_medlit.evidence import service as evidence_service
from al_medlit.evidence.models import EvidenceTargetVersion
from al_medlit.evidence.schemas import EvidenceBlockPayloadV1
from al_medlit.guideline import service as guideline_service
from al_medlit.inference.decoder import DecoderResult
from al_medlit.inference.models import (
    EvidenceCandidatePrediction,
    EvidencePredictionReview,
    InferenceRun,
    InferenceWindow,
)
from al_medlit.inference.schemas import (
    EvidenceCandidatePredictionRead,
    InferenceCheckpointCreate,
    InferenceComputeProfileCreate,
    InferenceRunCreate,
    InferenceRunRead,
    InferenceRunSummaryRead,
    PredictionReviewCreate,
    PredictionReviewRead,
)
from al_medlit.lineage.models import CorpusSnapshot, CorpusSnapshotDocument
from al_medlit.lineage.service import (
    add_lineage_edge,
    canonical_json_bytes,
    register_stored_artifact,
)
from al_medlit.model_artifacts.models import (
    ArtifactPackage,
    ArtifactPackageRetention,
    BaseModelAsset,
)
from al_medlit.project.models import Project, ProjectTask, TaskAssignment
from al_medlit.training.compute.base import (
    ComputeBackend,
    ComputeBackendError,
    JobBundle,
    JobState,
)
from al_medlit.training.compute_profiles import build_compute_backend
from al_medlit.training.models import ComputeProfile, ModelCheckpoint
from al_medlit.training.preflight import quantization_profile_ready
from al_medlit.training.windowing import (
    EvidenceBlockWindowBuilder,
    TargetCondition,
    WindowBuilderConfig,
    WindowBuildError,
    WindowSentenceInput,
)
from al_medlit.workflow.services.holdout_queries import (
    historical_assignments,
    workflow_protected_document_exists,
)
from al_medlit.workflow.services.holdouts import _item_identity
from al_medlit.workflow.services.preparation import _normalize_doi
from al_medlit.workspace.models import WorkspaceMember

OPEN_RUN_STATUSES = {"queued", "submitted", "running"}
TERMINAL_RUN_STATUSES = {"succeeded", "failed", "cancelled"}
DEFAULT_CANDIDATE_PAGE_SIZE = 100
MAX_CANDIDATE_PAGE_SIZE = 500
logger = logging.getLogger(__name__)


def create_inference_compute_profile(
    db: Session,
    *,
    project_id: int,
    data: InferenceComputeProfileCreate,
    actor_user_id: int,
) -> ComputeProfile:
    from pydantic import ValidationError as SchemaValidationError

    from al_medlit.core.config import settings
    from al_medlit.training.compute.config import SSHSlurmProfileConfig
    from al_medlit.training.compute.slurm import validate_ssh_config_path

    if data.backend == "local":
        if data.config:
            raise ValidationError("Local inference profiles do not accept infrastructure config")
        config = {}
    else:
        actor = db.get(User, actor_user_id)
        if actor is None or not actor.is_active or not actor.is_superuser:
            raise ForbiddenError(
                "Only active superusers can register SSH/Slurm compute profiles"
            )
        if not settings.ssh_config_root.strip():
            raise ValidationError(
                "AL_MEDLIT_SSH_CONFIG_ROOT must be configured for SSH/Slurm compute profiles"
            )
        try:
            validated_profile = SSHSlurmProfileConfig.model_validate(data.config)
            validate_ssh_config_path(
                validated_profile.known_hosts_file,
                "known_hosts_file",
                require_existing_regular_file=True,
            )
            if validated_profile.ssh_identity_file is not None:
                validate_ssh_config_path(
                    validated_profile.ssh_identity_file,
                    "ssh_identity_file",
                    require_existing_regular_file=True,
                )
        except (SchemaValidationError, ComputeBackendError) as exc:
            raise ValidationError("Invalid SSH/Slurm inference profile configuration") from exc
        config = validated_profile.model_dump(mode="json")
    existing = db.query(ComputeProfile).filter(
        ComputeProfile.project_id == project_id,
        ComputeProfile.name == data.name,
    ).one_or_none()
    if existing is not None:
        if existing.backend != data.backend or existing.config != config:
            raise ConflictError("Inference compute profile name already exists with other settings")
        return existing
    profile = ComputeProfile(
        project_id=project_id, name=data.name, backend=data.backend,
        config=config, created_by_user_id=actor_user_id,
    )
    db.add(profile)
    db.commit()
    return profile


def register_inference_checkpoint(
    db: Session,
    *,
    project_id: int,
    data: InferenceCheckpointCreate,
) -> ModelCheckpoint:
    from al_medlit.training.model_types.catalog import builtin_model_descriptors

    package = db.get(ArtifactPackage, data.artifact_package_id)
    if package is None or package.project_id != project_id:
        raise NotFoundError("Model package not found in project")
    retention = (
        db.query(ArtifactPackageRetention)
        .filter(ArtifactPackageRetention.package_id == package.id)
        .populate_existing().with_for_update().one_or_none()
    )
    if (
        package.readiness != "ready" or not package.deployable
        or retention is None or retention.archived_at is not None
        or retention.purged_at is not None
    ):
        raise ValidationError("Inference checkpoint requires an available deployable package")
    descriptor = next(
        (item for item in builtin_model_descriptors() if item.key == package.model_type), None,
    )
    if descriptor is None or descriptor.task_type != "evidence_block_sentence_tagging":
        raise ValidationError("Model package does not declare a supported evidence model type")
    contract = package.task_contract
    if contract.get("task_contract_key", contract.get("key")) != "evidence_blocks":
        raise ValidationError("Model package does not implement the evidence-block task contract")
    targets = sorted(set(data.target_version_ids))
    if len(targets) != len(data.target_version_ids):
        raise ValidationError("Target versions must be unique")
    if data.training_mode == "per_target" and len(targets) != 1:
        raise ValidationError("Per-target checkpoints require exactly one target version")
    count = db.query(EvidenceTargetVersion).join(EvidenceTargetVersion.target).filter(
        EvidenceTargetVersion.id.in_(targets),
        EvidenceTargetVersion.target.has(project_id=project_id),
    ).count()
    if count != len(targets):
        raise ValidationError("Checkpoint targets must belong to this project")
    metadata = package.metadata_ or {}
    declared_targets = metadata.get(
        "trained_target_version_ids", contract.get("target_version_ids"),
    )
    if (
        not isinstance(declared_targets, list)
        or any(not isinstance(value, int) or isinstance(value, bool) for value in declared_targets)
        or sorted(declared_targets) != targets
    ):
        raise ValidationError("Checkpoint targets must match the immutable package provenance")
    declared_mode = metadata.get("training_mode", contract.get("training_mode"))
    if declared_mode != data.training_mode:
        raise ValidationError("Checkpoint mode must match the immutable package provenance")
    declared_context = metadata.get("max_context_tokens", contract.get("max_context_tokens"))
    if (
        not isinstance(declared_context, int) or isinstance(declared_context, bool)
        or data.max_context_tokens > declared_context
    ):
        raise ValidationError("Checkpoint context exceeds the immutable package contract")
    existing = db.query(ModelCheckpoint).filter(ModelCheckpoint.package_id == package.id).first()
    if existing is not None:
        if (
            existing.training_mode != data.training_mode
            or existing.trained_target_version_ids != targets
            or existing.max_context_tokens != data.max_context_tokens
        ):
            raise ConflictError("Package checkpoint already exists with another contract")
        return existing
    checkpoint = ModelCheckpoint(
        project_id=project_id, training_job_id=None, artifact_id=package.lineage_artifact_id,
        package_id=package.id, model_type=package.model_type, training_mode=data.training_mode,
        trained_target_version_ids=targets, max_context_tokens=data.max_context_tokens,
        manifest={**package.manifest, "model_type": package.model_type}, readiness="ready",
    )
    db.add(checkpoint)
    db.commit()
    return checkpoint


def _find_inference_run_by_idempotency_key(
    db: Session,
    *,
    project_id: int,
    idempotency_key: str,
) -> InferenceRun | None:
    return (
        db.query(InferenceRun)
        .filter(
            InferenceRun.project_id == project_id,
            InferenceRun.idempotency_key == idempotency_key,
        )
        .one_or_none()
    )


def protected_holdout_document_ids(
    db: Session,
    project_id: int,
    document_ids: Iterable[int],
) -> set[int]:
    """Return document IDs protected by legacy test snapshots or workflow holdouts."""
    doc_ids = {int(doc_id) for doc_id in document_ids}
    if not doc_ids:
        return set()
    protected_ids: set[int] = {
        int(doc_id)
        for (doc_id,) in (
            db.query(CorpusSnapshotDocument.document_id)
            .join(CorpusSnapshot, CorpusSnapshot.id == CorpusSnapshotDocument.snapshot_id)
            .filter(
                CorpusSnapshot.project_id == project_id,
                CorpusSnapshotDocument.document_id.in_(doc_ids),
                CorpusSnapshotDocument.split == "test",
            )
            .all()
        )
    }
    remaining_ids = doc_ids - protected_ids
    if not remaining_ids:
        return protected_ids

    tokens_by_doc: dict[int, set[str]] = {
        doc_id: {f"project:{project_id}:document:{doc_id}"}
        for doc_id in remaining_ids
    }
    all_tokens: set[str] = set().union(*tokens_by_doc.values())
    for doc in (
        db.query(Document)
        .filter(Document.project_id == project_id, Document.id.in_(remaining_ids))
        .all()
    ):
        tokens = tokens_by_doc[doc.id]
        metadata = doc.metadata_ if isinstance(doc.metadata_, dict) else {}
        pmid = metadata.get("pmid")
        if pmid is None and doc.source in {"pmc", "pubmed", "pubmed_abstract"}:
            pmid = doc.external_id
        if isinstance(pmid, (str, int)) and not isinstance(pmid, bool):
            pmid_str = str(pmid).strip()
            if pmid_str.isdigit():
                tokens.add(f"pmid:{pmid_str}")
        doi = _normalize_doi(metadata.get("doi"))
        if doi is None and doc.source == "doi":
            doi = _normalize_doi(doc.external_id)
        if doi is not None:
            tokens.add(f"doi:{doi}")
        all_tokens.update(tokens)

    if all_tokens:
        protected_tokens: set[str] = set()
        for record in historical_assignments(
            db,
            project_id,
            None,
            protected_only=True,
            identity_ids=set(),
            identity_tokens=all_tokens,
        ):
            if not (record.protected or record.assignment == "test"):
                continue
            _ids, record_tokens = _item_identity(
                record.version,
                record.item,
                {record.item.stable_key: record.provenance},
            )
            protected_tokens.update(record_tokens & all_tokens)
        if protected_tokens:
            for doc_id, doc_tokens in tokens_by_doc.items():
                if doc_tokens & protected_tokens:
                    protected_ids.add(doc_id)

    return protected_ids


def snapshot_has_protected_documents(db: Session, snapshot: CorpusSnapshot) -> bool:
    return bool(
        protected_holdout_document_ids(
            db,
            snapshot.project_id,
            (item.document_id for item in snapshot.documents),
        )
    )


def launch_inference_run(
    db: Session,
    *,
    project_id: int,
    data: InferenceRunCreate,
    actor_user_id: int | None,
) -> InferenceRun:
    existing = _find_inference_run_by_idempotency_key(
        db,
        project_id=project_id,
        idempotency_key=data.idempotency_key,
    )
    if existing is not None:
        _assert_idempotent_request(existing, data)
        if actor_user_id is not None:
            actor = db.get(User, actor_user_id)
            member = assert_project_member(db, actor, project_id)
            if not has_assignment_bypass(actor, member) and snapshot_has_protected_documents(
                db, existing.corpus_snapshot,
            ):
                raise ForbiddenError(
                    "Protected test documents cannot be used for item-level inference"
                )
        return existing
    snapshot = db.get(CorpusSnapshot, data.corpus_snapshot_id)
    if snapshot is None or snapshot.project_id != project_id:
        raise NotFoundError("Corpus snapshot not found in project")
    if actor_user_id is not None:
        actor = db.get(User, actor_user_id)
        member = assert_project_member(db, actor, project_id)
        if not has_assignment_bypass(actor, member) and snapshot_has_protected_documents(
            db, snapshot,
        ):
            raise ForbiddenError("Protected test documents cannot be used for item-level inference")
    checkpoint = db.get(ModelCheckpoint, data.checkpoint_id)
    if checkpoint is None or checkpoint.project_id != project_id:
        raise NotFoundError("Model checkpoint not found in project")
    synthetic_smoke = bool(checkpoint.manifest.get("synthetic_mode"))
    if checkpoint.readiness != "ready" and not synthetic_smoke:
        raise ValidationError("Model checkpoint is not ready for inference")
    if (
        not synthetic_smoke
        and checkpoint.package is not None
        and (checkpoint.package.readiness != "ready" or not checkpoint.package.deployable)
    ):
        raise ValidationError("Model package is not ready for inference")
    if not synthetic_smoke and checkpoint.package is not None:
        retention = (
            db.query(ArtifactPackageRetention)
            .filter(ArtifactPackageRetention.package_id == checkpoint.package.id)
            .with_for_update()
            .one_or_none()
        )
        if (
            retention is None
            or retention.archived_at is not None
            or retention.purged_at is not None
        ):
            raise ValidationError("Model package is archived or unavailable")
    profile = get_project_scoped_resource(
        db,
        ComputeProfile,
        data.compute_profile_id,
        project_id=project_id,
        detail="Compute profile not found in project",
    )
    if profile.status != "active":
        raise ValidationError("Compute profile is not active in project")
    if profile.backend == "local" and not synthetic_smoke:
        from al_medlit.training.model_types.catalog import get_builtin_model_descriptor

        try:
            descriptor = get_builtin_model_descriptor(checkpoint.model_type)
        except KeyError as exc:
            raise ValidationError("Checkpoint model type has no supported local runtime") from exc
        if descriptor.availability.missing_dependencies:
            raise ValidationError(
                "Install this model's worker runtime before local inference: "
                + ", ".join(descriptor.capabilities.required_worker_dependencies)
            )
    if checkpoint.model_type in {"evidence_lora", "evidence_qlora"}:
        resolve_peft_base_model_asset(db, checkpoint)
        if checkpoint.model_type == "evidence_qlora" and not quantization_profile_ready(profile):
            raise ValidationError(
                "QLoRA inference requires a compute profile with verified CUDA 4-bit support"
            )
    requested_targets = set(data.target_version_ids)
    trained_targets = set(checkpoint.trained_target_version_ids)
    if checkpoint.training_mode == "conditioned":
        if not requested_targets.issubset(trained_targets):
            raise ValidationError("Conditioned checkpoint was not trained for every target")
    elif requested_targets != trained_targets or len(requested_targets) != 1:
        raise ValidationError("Per-target checkpoint accepts exactly its trained target")
    for target_id in requested_targets:
        target_version = db.get(EvidenceTargetVersion, target_id)
        if target_version is None or target_version.target.project_id != project_id:
            raise ValidationError(f"Target version {target_id} is not in project")
    if data.window_config.max_tokens > checkpoint.max_context_tokens:
        raise ValidationError("Inference context exceeds checkpoint encoder capacity")

    run = InferenceRun(
        project_id=project_id,
        corpus_snapshot_id=snapshot.id,
        checkpoint_id=checkpoint.id,
        compute_profile_id=profile.id,
        name=data.name,
        target_version_ids=sorted(requested_targets),
        window_config=data.window_config.model_dump(),
        decoder_config=data.decoder_config.model_dump(),
        status="queued",
        idempotency_key=data.idempotency_key,
        created_by_user_id=actor_user_id,
    )
    try:
        with db.begin_nested():
            db.add(run)
            db.flush()
    except IntegrityError:
        # The project/idempotency-key constraint is the serialization point.
        # Keep the surrounding request transaction usable and return the run
        # committed by the concurrent winner. If no winner exists, the
        # integrity error came from a different constraint and must surface.
        existing = _find_inference_run_by_idempotency_key(
            db,
            project_id=project_id,
            idempotency_key=data.idempotency_key,
        )
        if existing is not None:
            _assert_idempotent_request(existing, data)
            return existing
        raise
    db.commit()
    db.refresh(run)
    return run


def resolve_peft_base_model_asset(
    db: Session,
    checkpoint: ModelCheckpoint,
) -> BaseModelAsset:
    package = checkpoint.package
    if package is None or package.retention is None:
        raise ValidationError("PEFT checkpoint is missing its immutable adapter package")
    if package.retention.purged_at is not None:
        raise ValidationError("PEFT adapter package payload has been purged")
    references = [
        reference
        for reference in package.outgoing_references
        if reference.relationship_type in {"uses_base_model", "base_model"}
    ]
    if len(references) != 1:
        raise ValidationError("PEFT adapter must reference exactly one base-model package")
    base_package = references[0].target_package
    base_retention = (
        db.query(ArtifactPackageRetention)
        .filter(ArtifactPackageRetention.package_id == base_package.id)
        .with_for_update()
        .one_or_none()
    )
    asset = (
        db.query(BaseModelAsset).filter(BaseModelAsset.package_id == base_package.id).one_or_none()
    )
    if (
        asset is None
        or asset.project_id != checkpoint.project_id
        or asset.state is None
        or asset.state.readiness != "ready"
        or asset.state.archived_at is not None
        or base_package.readiness != "ready"
        or base_retention is None
        or base_retention.archived_at is not None
        or base_retention.purged_at is not None
    ):
        raise ValidationError("The immutable PEFT base model is not ready")
    manifest_base = (
        (checkpoint.manifest.get("runtime") or {}).get("adapter_manifest", {}).get("base_model", {})
    )
    if manifest_base and (
        int(manifest_base.get("asset_id", -1)) != asset.id
        or int(manifest_base.get("package_id", -1)) != base_package.id
        or manifest_base.get("manifest_digest") != base_package.manifest_digest
        or manifest_base.get("exact_revision") != asset.exact_revision
    ):
        raise ValidationError("PEFT checkpoint base-model lineage does not match the catalog")
    return asset


def materialize_inference_windows(
    db: Session,
    *,
    run_id: int,
    token_counter,
    max_tokens: int | None = None,
    reserved_special_tokens: int = 4,
    target_conditioning: bool | None = None,
    marker_tokenizer=None,
    commit: bool = True,
    persist: bool = True,
) -> list[InferenceWindow]:
    run = get_inference_run(db, run_id)
    effective_target_conditioning = (
        run.checkpoint.training_mode == "conditioned"
        if target_conditioning is None
        else target_conditioning
    )
    effective_max_tokens = (
        int(run.window_config["max_tokens"])
        if max_tokens is None
        else int(max_tokens)
    )
    config = WindowBuilderConfig(
        max_tokens=effective_max_tokens,
        overlap_tokens=run.window_config["overlap_tokens"],
        target_conditioning=effective_target_conditioning,
        require_reviewed_gold=False,
        reject_oversized_sentences=True,
        reserved_special_tokens=reserved_special_tokens,
    )
    builder = EvidenceBlockWindowBuilder(token_counter, config)
    existing_keys = {window.stable_key for window in run.windows}
    created: list[InferenceWindow] = []
    for snapshot_document in run.corpus_snapshot.documents:
        document = db.get(Document, snapshot_document.document_id)
        sentence_models = (
            db.query(DocumentSentence)
            .filter(DocumentSentence.structure_version_id == snapshot_document.structure_version_id)
            .order_by(DocumentSentence.ordinal)
            .all()
        )
        sentence_inputs = [
            WindowSentenceInput(
                id=sentence.id,
                ordinal=sentence.ordinal,
                paragraph_ordinal=sentence.paragraph.ordinal,
                section_path=tuple(sentence.section.path or []),
                text=document.text[sentence.start_offset : sentence.end_offset],
                start_char=sentence.start_offset,
                end_char=sentence.end_offset,
                token_count=(
                    1
                    + len(
                        marker_tokenizer.encode(
                            document.text[sentence.start_offset : sentence.end_offset],
                            add_special_tokens=False,
                        )
                    )
                    if marker_tokenizer is not None
                    else None
                ),
            )
            for sentence in sentence_models
        ]
        for target_id in run.target_version_ids:
            target_version = db.get(EvidenceTargetVersion, target_id)
            target_token_count = (
                (
                    1
                    + len(marker_tokenizer.encode(target_version.text, add_special_tokens=False))
                    if effective_target_conditioning
                    else 0
                )
                if marker_tokenizer is not None
                else None
            )
            try:
                result = builder.build(
                    document_id=document.id,
                    structure_version_id=snapshot_document.structure_version_id,
                    target=TargetCondition(
                        id=target_version.id,
                        key=target_version.target.key,
                        name=target_version.target.name,
                        text=target_version.text,
                    ),
                    sentences=sentence_inputs,
                    target_token_count=target_token_count,
                )
            except WindowBuildError as exc:
                raise ValidationError(str(exc)) from exc
            for window in result.windows:
                if window.id in existing_keys:
                    continue
                model = InferenceWindow(
                    run_id=run.id,
                    document_id=document.id,
                    structure_version_id=snapshot_document.structure_version_id,
                    target_version_id=target_id,
                    stable_key=window.id,
                    start_sentence_ordinal=window.start_sentence_ordinal,
                    end_sentence_ordinal=window.end_sentence_ordinal,
                    token_count=window.token_count,
                    status="pending",
                )
                created.append(model)
                existing_keys.add(window.id)
    if not persist:
        return [*run.windows, *created]
    db.add_all(created)
    db.flush()
    db.expire(run, ["windows"])
    if commit:
        db.commit()
    return list(run.windows)


def persist_decoder_result(
    db: Session,
    *,
    run_id: int,
    document_id: int,
    structure_version_id: int,
    target_version_id: int,
    result: DecoderResult,
    source_window_ids: list[int],
    diagnostics_artifact_id: int | None = None,
    commit: bool = True,
) -> list[EvidenceCandidatePrediction]:
    run = get_inference_run(db, run_id)
    if target_version_id not in run.target_version_ids:
        raise ValidationError("Target is not part of this inference run")
    snapshot_document = next(
        (item for item in run.corpus_snapshot.documents if item.document_id == document_id),
        None,
    )
    if snapshot_document is None or snapshot_document.structure_version_id != structure_version_id:
        raise ValidationError("Document structure is not pinned by this inference run")
    windows = (
        db.query(InferenceWindow)
        .filter(InferenceWindow.id.in_(source_window_ids), InferenceWindow.run_id == run.id)
        .all()
    )
    if len(windows) != len(set(source_window_ids)):
        raise ValidationError("Source windows must belong to the inference run")

    counts = {str(sentence.ordinal): sentence.contribution_count for sentence in result.sentences}
    for window in windows:
        window.sentence_contribution_counts = {
            ordinal: count
            for ordinal, count in counts.items()
            if window.start_sentence_ordinal <= int(ordinal) <= window.end_sentence_ordinal
        }
        window.status = "completed"

    boundary_keys = {
        (block.start_ordinal, block.end_ordinal)
        for block in result.blocks
    }
    existing_by_boundary: dict[tuple[int, int], EvidenceCandidatePrediction] = {}
    if boundary_keys:
        existing_candidates = (
            db.query(EvidenceCandidatePrediction)
            .filter(
                EvidenceCandidatePrediction.run_id == run.id,
                EvidenceCandidatePrediction.document_id == document_id,
                EvidenceCandidatePrediction.target_version_id == target_version_id,
                tuple_(
                    EvidenceCandidatePrediction.start_sentence_ordinal,
                    EvidenceCandidatePrediction.end_sentence_ordinal,
                ).in_(boundary_keys),
            )
            .all()
        )
        existing_by_boundary = {
            (candidate.start_sentence_ordinal, candidate.end_sentence_ordinal): candidate
            for candidate in existing_candidates
        }

    candidates: list[EvidenceCandidatePrediction] = []
    for block in result.blocks:
        boundary = (block.start_ordinal, block.end_ordinal)
        existing = existing_by_boundary.get(boundary)
        if existing is not None:
            candidates.append(existing)
            continue
        candidate = EvidenceCandidatePrediction(
            project_id=run.project_id,
            run_id=run.id,
            checkpoint_id=run.checkpoint_id,
            document_id=document_id,
            structure_version_id=structure_version_id,
            target_version_id=target_version_id,
            start_sentence_id=block.start_sentence_id,
            end_sentence_id=block.end_sentence_id,
            start_sentence_ordinal=block.start_ordinal,
            end_sentence_ordinal=block.end_ordinal,
            start_char=block.start_char,
            end_char=block.end_char,
            block_confidence=block.confidence,
            boundary_confidence={
                "start": block.start_confidence,
                "end": block.end_confidence,
            },
            uncertainty=block.uncertainty,
            decoder_version=result.decoder_version,
            source_window_ids=sorted(set(source_window_ids)),
            diagnostics_artifact_id=diagnostics_artifact_id,
            metadata_={"sentence_ordinals": list(block.sentence_ordinals)},
        )
        db.add(candidate)
        existing_by_boundary[boundary] = candidate
        candidates.append(candidate)
    db.flush()
    candidate_ids = [candidate.id for candidate in candidates]
    if commit:
        db.commit()
    if not candidate_ids:
        return []
    persisted = (
        db.query(EvidenceCandidatePrediction)
        .filter(EvidenceCandidatePrediction.id.in_(set(candidate_ids)))
        .populate_existing()
        .all()
    )
    persisted_by_id = {candidate.id: candidate for candidate in persisted}
    return [persisted_by_id[candidate_id] for candidate_id in candidate_ids]


def store_inference_diagnostics(
    db: Session,
    storage: ObjectStorage,
    *,
    run_id: int,
    diagnostics: dict,
    actor_user_id: int | None,
    commit: bool = True,
    stored: StoredObject | None = None,
) -> int:
    from al_medlit.lineage.service import _record_orphan_if_unreferenced

    uploaded_key: str | None = None
    if stored is None:
        run = get_inference_run(db, run_id)
        project_id = run.project_id
        workspace_id = db.get(Project, project_id).workspace_id
        if commit:
            db.rollback()
        compressed = gzip.compress(canonical_json_bytes(diagnostics), mtime=0)
        key = (
            f"workspaces/{workspace_id}/inference/{run_id}/"
            f"{uuid4().hex}-diagnostics.json.gz"
        )
        uploaded_key = key
        stored = storage.put_stream(
            key,
            BytesIO(compressed),
            length=len(compressed),
            content_type="application/gzip",
        )
    try:
        if commit:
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
            run = lock_inference_run(db, run_id)
            if run.diagnostics_artifact_id is not None:
                existing_id = run.diagnostics_artifact_id
                db.rollback()
                if uploaded_key is not None:
                    _record_orphan_if_unreferenced(
                        db,
                        uploaded_key,
                        origin="inference_diagnostics_superseded",
                        error=ConflictError("Inference diagnostics already stored"),
                    )
                return existing_id
        else:
            run = get_inference_run(db, run_id)

        artifact = register_stored_artifact(
            db,
            project_id=run.project_id,
            artifact_type="inference_diagnostics",
            stored=stored,
            manifest={
                "schema_version": "inference-diagnostics-v1",
                "run_id": run.id,
                "checkpoint_id": run.checkpoint_id,
                "corpus_snapshot_id": run.corpus_snapshot_id,
                "compression": "gzip",
            },
            created_by_user_id=actor_user_id,
            schema_version="inference-diagnostics-v1",
        )
        add_lineage_edge(
            db,
            upstream_artifact_id=run.checkpoint.artifact_id,
            downstream_artifact_id=artifact.id,
            relationship_type="produced_diagnostics",
        )
        add_lineage_edge(
            db,
            upstream_artifact_id=run.corpus_snapshot.artifact_id,
            downstream_artifact_id=artifact.id,
            relationship_type="inferred_over",
        )
        run.diagnostics_artifact_id = artifact.id
        if commit:
            db.commit()
        else:
            db.flush()
        return artifact.id
    except Exception as exc:
        if commit:
            db.rollback()
            if uploaded_key is not None:
                _record_orphan_if_unreferenced(
                    db,
                    uploaded_key,
                    origin="inference_diagnostics_rollback",
                    error=exc,
                )
        raise


def _load_inference_run(db: Session, run_id: int) -> InferenceRun:
    """Load fresh run state without acquiring a row lock."""
    run = (
        db.query(InferenceRun)
        .filter(InferenceRun.id == run_id)
        .populate_existing()
        .one_or_none()
    )
    if run is None:
        raise NotFoundError("Inference run not found")
    return run


def _best_effort_cancel_remote_job(
    backend: ComputeBackend,
    *,
    run_id: int,
    external_job_id: str,
) -> None:
    cancel = getattr(backend, "cancel", None)
    if not callable(cancel):
        return
    try:
        cancel(external_job_id)
    except (ComputeBackendError, ObjectStorageError) as exc:
        logger.warning(
            "Best-effort remote cancel failed for inference run %s (%s): %s",
            run_id,
            external_job_id,
            exc,
        )


def submit_inference_run(
    db: Session,
    *,
    run_id: int,
    bundle: JobBundle,
    backend: ComputeBackend,
) -> InferenceRun:
    run = _load_inference_run(db, run_id)
    if run.external_job_id is not None:
        return run
    if run.status != "queued":
        raise ConflictError(f"Inference run cannot be submitted from status '{run.status}'")
    db.rollback()
    try:
        submission = backend.submit(bundle)
    except (ComputeBackendError, ObjectStorageError) as exc:
        raise ConflictError(str(exc)) from exc

    run = lock_inference_run(db, run_id)
    if run.external_job_id is not None:
        existing_job_id = run.external_job_id
        db.rollback()
        if submission.external_job_id != existing_job_id:
            _best_effort_cancel_remote_job(
                backend,
                run_id=run_id,
                external_job_id=submission.external_job_id,
            )
        return _load_inference_run(db, run_id)
    if run.status != "queued":
        db.rollback()
        _best_effort_cancel_remote_job(
            backend,
            run_id=run_id,
            external_job_id=submission.external_job_id,
        )
        return _load_inference_run(db, run_id)

    run.external_job_id = submission.external_job_id
    run.status = submission.status
    now = datetime.now(UTC)
    if submission.status == "running":
        run.started_at = now
    if submission.status in TERMINAL_RUN_STATUSES:
        run.completed_at = now
    run.metrics = {**run.metrics, "compute_submission": submission.metadata}
    db.commit()
    db.refresh(run)
    return run


def reconcile_inference_run(
    db: Session,
    *,
    run_id: int,
    backend: ComputeBackend,
) -> InferenceRun:
    run = _load_inference_run(db, run_id)
    if run.external_job_id is None or run.status not in OPEN_RUN_STATUSES:
        return run
    external_job_id = run.external_job_id
    db.rollback()
    try:
        state = backend.poll(external_job_id)
    except (ComputeBackendError, ObjectStorageError) as exc:
        raise ConflictError(str(exc)) from exc

    run = lock_inference_run(db, run_id)
    if run.external_job_id != external_job_id or run.status not in OPEN_RUN_STATUSES:
        db.rollback()
        return _load_inference_run(db, run_id)
    _apply_run_state(run, state)
    if run.status == "succeeded" and run.compute_profile.backend == "ssh_slurm":
        run.status = "running"
        run.completed_at = None
        run.metrics = {**run.metrics, "remote_result_ready": True}
    db.commit()
    db.refresh(run)
    return run


def cancel_inference_run(
    db: Session,
    run_id: int,
    *,
    backend: ComputeBackend | None = None,
) -> InferenceRun:
    cancelled_job_id: str | None = None
    remote_state: JobState | None = None

    run = _load_inference_run(db, run_id)
    if run.status not in OPEN_RUN_STATUSES:
        return run
    if run.external_job_id is not None and run.compute_profile.backend != "local":
        cancelled_job_id = run.external_job_id
        selected_backend = backend or build_compute_backend(run.compute_profile)
        db.rollback()
        try:
            remote_state = selected_backend.cancel(cancelled_job_id)
        except (ComputeBackendError, ObjectStorageError) as exc:
            raise ConflictError(str(exc)) from exc

    while True:
        run = lock_inference_run(db, run_id)
        if run.status not in OPEN_RUN_STATUSES:
            db.rollback()
            return _load_inference_run(db, run_id)
        if run.external_job_id is None:
            state = JobState(status="cancelled", raw_state="CANCELLED_BEFORE_SUBMIT")
            break
        if run.compute_profile.backend == "local":
            # Local runs execute in process; the claim's job id names no backend job.
            state = JobState(status="cancelled", raw_state="CANCELLED_LOCAL_RUN")
            break
        if remote_state is not None and run.external_job_id == cancelled_job_id:
            state = remote_state
            break
        cancelled_job_id = run.external_job_id
        selected_backend = backend or build_compute_backend(run.compute_profile)
        db.rollback()
        try:
            remote_state = selected_backend.cancel(cancelled_job_id)
        except (ComputeBackendError, ObjectStorageError) as exc:
            raise ConflictError(str(exc)) from exc

    _apply_run_state(run, state)
    db.commit()
    db.refresh(run)
    return run


def get_inference_run(db: Session, run_id: int) -> InferenceRun:
    run = db.get(InferenceRun, run_id)
    if run is None:
        raise NotFoundError("Inference run not found")
    return run


def lock_inference_run(db: Session, run_id: int) -> InferenceRun:
    """Serialize external job transitions and refresh previously loaded state."""
    run = (
        db.query(InferenceRun)
        .filter(InferenceRun.id == run_id)
        .populate_existing()
        .with_for_update()
        .one_or_none()
    )
    if run is None:
        raise NotFoundError("Inference run not found")
    return run


def _assert_idempotent_request(run: InferenceRun, data: InferenceRunCreate) -> None:
    if (
        run.name != data.name
        or run.corpus_snapshot_id != data.corpus_snapshot_id
        or run.checkpoint_id != data.checkpoint_id
        or run.compute_profile_id != data.compute_profile_id
        or sorted(run.target_version_ids) != sorted(data.target_version_ids)
        or run.window_config != data.window_config.model_dump()
        or run.decoder_config != data.decoder_config.model_dump()
    ):
        raise ConflictError("Inference idempotency key was already used with different parameters")


def list_inference_runs(
    db: Session, project_id: int, *, limit: int = 100, offset: int = 0,
) -> list[InferenceRun]:
    return (
        db.query(InferenceRun)
        .filter(InferenceRun.project_id == project_id)
        .order_by(InferenceRun.created_at.desc(), InferenceRun.id.desc())
        .offset(max(offset, 0))
        .limit(min(max(limit, 1), 500))
        .all()
    )


def inference_run_read_for_access(
    run: InferenceRun,
    *,
    include_operational_fields: bool,
) -> InferenceRunRead | InferenceRunSummaryRead:
    if include_operational_fields:
        return InferenceRunRead.model_validate(run)
    return InferenceRunSummaryRead.model_validate(run)


def list_candidates(
    db: Session,
    *,
    run_id: int,
    user: User,
    document_id: int | None = None,
    target_version_id: int | None = None,
    status: str | None = None,
    limit: int = DEFAULT_CANDIDATE_PAGE_SIZE,
    offset: int = 0,
) -> list[EvidenceCandidatePrediction]:
    if limit < 1 or limit > MAX_CANDIDATE_PAGE_SIZE:
        raise ValidationError(
            f"Candidate page size must be between 1 and {MAX_CANDIDATE_PAGE_SIZE}"
        )
    if offset < 0:
        raise ValidationError("Candidate page offset cannot be negative")
    if status not in {None, "pending", "accepted", "modified", "rejected"}:
        raise ValidationError("Unknown candidate review status")
    manager = or_(
        literal(user.is_superuser),
        select(WorkspaceMember.id).where(
            WorkspaceMember.workspace_id == Project.workspace_id,
            WorkspaceMember.user_id == user.id,
            WorkspaceMember.role.in_(("manager", "admin")),
        ).correlate(Project).exists(),
    )

    latest_assignment_id = (
        select(TaskAssignment.id)
        .select_from(TaskAssignment)
        .join(ProjectTask, ProjectTask.id == TaskAssignment.task_id)
        .where(
            TaskAssignment.project_id == EvidenceCandidatePrediction.project_id,
            TaskAssignment.document_id == EvidenceCandidatePrediction.document_id,
            TaskAssignment.assignee_user_id == user.id,
            TaskAssignment.target_version_id
            == EvidenceCandidatePrediction.target_version_id,
            TaskAssignment.structure_version_id
            == EvidenceCandidatePrediction.structure_version_id,
            ProjectTask.project_id == EvidenceCandidatePrediction.project_id,
            ProjectTask.annotation_type == "evidence_block",
            ProjectTask.enabled.is_(True),
            TaskAssignment.status != "withdrawn",
        )
        .order_by(TaskAssignment.id.desc())
        .limit(1)
        .correlate(EvidenceCandidatePrediction)
        .scalar_subquery()
    )
    latest_review_action = (
        select(EvidencePredictionReview.action)
        .where(
            EvidencePredictionReview.prediction_id
            == EvidenceCandidatePrediction.id,
            EvidencePredictionReview.reviewer_user_id == user.id,
            or_(
                and_(
                    latest_assignment_id.is_(None),
                    EvidencePredictionReview.assignment_id.is_(None),
                ),
                EvidencePredictionReview.assignment_id == latest_assignment_id,
            ),
        )
        .order_by(EvidencePredictionReview.revision.desc())
        .limit(1)
        .correlate(EvidenceCandidatePrediction)
        .scalar_subquery()
    )
    query = (
        db.query(
            EvidenceCandidatePrediction,
            latest_assignment_id.label("review_assignment_id"),
            latest_review_action.label("review_action"),
            manager.label("manager_access"),
        )
        .options(selectinload(EvidenceCandidatePrediction.reviews))
        .join(Project, Project.id == EvidenceCandidatePrediction.project_id)
        .join(Document, Document.id == EvidenceCandidatePrediction.document_id)
        .join(InferenceRun, InferenceRun.id == EvidenceCandidatePrediction.run_id)
        .filter(
            EvidenceCandidatePrediction.run_id == run_id,
            InferenceRun.status == "succeeded",
            resource_access_clause(
                user,
                workspace_id=Project.workspace_id,
                project_id=EvidenceCandidatePrediction.project_id,
                document_id=EvidenceCandidatePrediction.document_id,
                annotation_type="evidence_block",
                target_version_id=EvidenceCandidatePrediction.target_version_id,
                structure_version_id=EvidenceCandidatePrediction.structure_version_id,
            ),
        )
    )
    protected_documents = select(CorpusSnapshotDocument.document_id).where(
        CorpusSnapshotDocument.split == "test",
    )
    query = query.filter(
        or_(
            manager,
            and_(
                ~EvidenceCandidatePrediction.document_id.in_(protected_documents),
                ~workflow_protected_document_exists(db, Document),
            ),
        )
    )
    if document_id is not None:
        query = query.filter(EvidenceCandidatePrediction.document_id == document_id)
    if target_version_id is not None:
        query = query.filter(EvidenceCandidatePrediction.target_version_id == target_version_id)
    if status is not None:
        action = {
            "accepted": "accept",
            "modified": "modify",
            "rejected": "reject",
        }.get(status)
        own_status = (
            latest_review_action.is_(None)
            if status == "pending" else latest_review_action == action
        )
        query = query.filter(or_(
            and_(manager, EvidenceCandidatePrediction.status == status),
            and_(~manager, own_status),
        ))
    rows = query.order_by(
        EvidenceCandidatePrediction.document_id,
        EvidenceCandidatePrediction.target_version_id,
        EvidenceCandidatePrediction.start_sentence_ordinal,
        EvidenceCandidatePrediction.id,
    ).offset(offset).limit(limit).all()
    candidates: list[EvidenceCandidatePrediction] = []
    review_statuses = {
        "accept": "accepted",
        "modify": "modified",
        "reject": "rejected",
        None: "pending",
    }
    for candidate, assignment_id, review_action, manager_access in rows:
        candidate._review_assignment_id = assignment_id
        candidate.review_status = (
            candidate.status if manager_access else review_statuses[review_action]
        )
        candidates.append(candidate)
    return candidates


_REVIEW_ASSIGNMENT_UNSET = object()


def set_candidate_review_status(
    candidate: EvidenceCandidatePrediction,
    reviewer_user_id: int,
    *,
    assignment_id: int | None | object = _REVIEW_ASSIGNMENT_UNSET,
) -> EvidenceCandidatePrediction:
    """Attach the request actor's decision without conflating co-annotators."""

    if assignment_id is _REVIEW_ASSIGNMENT_UNSET:
        assignment_id = getattr(
            candidate,
            "_review_assignment_id",
            _REVIEW_ASSIGNMENT_UNSET,
        )

    current = next(
        (
            review
            for review in reversed(candidate.reviews)
            if review.reviewer_user_id == reviewer_user_id
            and (assignment_id is _REVIEW_ASSIGNMENT_UNSET or review.assignment_id == assignment_id)
        ),
        None,
    )
    candidate.review_status = (
        {
            "accept": "accepted",
            "modify": "modified",
            "reject": "rejected",
        }[current.action]
        if current is not None
        else "pending"
    )
    return candidate


def candidate_read_for_user(
    candidate: EvidenceCandidatePrediction,
    reviewer_user_id: int,
    *,
    include_all_reviews: bool,
    assignment_id: int | None | object = _REVIEW_ASSIGNMENT_UNSET,
) -> EvidenceCandidatePredictionRead:
    """Serialize a prediction without exposing co-annotators' decisions."""

    if assignment_id is _REVIEW_ASSIGNMENT_UNSET:
        assignment_id = getattr(
            candidate,
            "_review_assignment_id",
            _REVIEW_ASSIGNMENT_UNSET,
        )
    if include_all_reviews:
        candidate.review_status = candidate.status
    else:
        set_candidate_review_status(
            candidate,
            reviewer_user_id,
            assignment_id=assignment_id,
        )
    result = EvidenceCandidatePredictionRead.model_validate(candidate)
    if not include_all_reviews:
        result.reviews = [
            PredictionReviewRead.model_validate(review)
            for review in candidate.reviews
            if review.reviewer_user_id == reviewer_user_id
            and (assignment_id is _REVIEW_ASSIGNMENT_UNSET or review.assignment_id == assignment_id)
        ]
        # Candidate.status and review.revision are aggregate/global fields. For
        # a restricted annotator, expose only their own decision and a local
        # revision so prior co-reviewer activity cannot be inferred.
        result.status = result.review_status
        for review in result.reviews:
            review.revision = 1
    return result


def assert_candidate_visible(
    db: Session, user: User, member, candidate: EvidenceCandidatePrediction,
) -> None:
    if candidate.run.status != "succeeded":
        raise NotFoundError("Evidence prediction is not available")
    if not has_assignment_bypass(user, member) and protected_holdout_document_ids(
        db, candidate.project_id, [candidate.document_id],
    ):
        raise ForbiddenError("Protected test predictions are restricted to managers")


def review_prediction(
    db: Session,
    *,
    prediction_id: int,
    data: PredictionReviewCreate,
    actor: User,
    required_assignment_id: int | None = None,
) -> EvidencePredictionReview:
    candidate = db.get(EvidenceCandidatePrediction, prediction_id)
    if candidate is None:
        raise NotFoundError("Evidence prediction not found")
    if protected_holdout_document_ids(db, candidate.project_id, [candidate.document_id]):
        raise ValidationError("Protected evaluation items require blind annotation")
    evidence_service._lock_evidence_scope(db, candidate.target_version_id)
    assignment = (
        db.query(TaskAssignment)
        .join(ProjectTask, ProjectTask.id == TaskAssignment.task_id)
        .filter(
            TaskAssignment.project_id == candidate.project_id,
            TaskAssignment.document_id == candidate.document_id,
            TaskAssignment.assignee_user_id == actor.id,
            TaskAssignment.target_version_id == candidate.target_version_id,
            TaskAssignment.structure_version_id == candidate.structure_version_id,
            ProjectTask.project_id == candidate.project_id,
            ProjectTask.annotation_type == "evidence_block",
            ProjectTask.enabled.is_(True),
        )
        .filter(
            TaskAssignment.id == required_assignment_id
            if required_assignment_id is not None
            else True
        )
        .order_by((TaskAssignment.status == "withdrawn").asc(), TaskAssignment.id.desc())
        .populate_existing()
        .with_for_update(of=TaskAssignment)
        .first()
    )
    if assignment is None and required_assignment_id is not None:
        raise ConflictError("Evidence assignment is no longer assigned to this reviewer")
    if (
        assignment is not None
        and assignment.status not in evidence_service.MUTABLE_ASSIGNMENT_STATUSES
    ):
        raise ConflictError("Evidence assignment is finalized and read-only")
    prediction = (
        db.query(EvidenceCandidatePrediction)
        .filter(EvidenceCandidatePrediction.id == prediction_id)
        .populate_existing()
        .with_for_update()
        .first()
    )
    if prediction is None:
        raise NotFoundError("Evidence prediction not found")
    existing_review = db.query(EvidencePredictionReview.id).filter(
        EvidencePredictionReview.prediction_id == prediction.id,
        EvidencePredictionReview.reviewer_user_id == actor.id,
    )
    existing_review = (
        existing_review.filter(EvidencePredictionReview.assignment_id == assignment.id)
        if assignment is not None
        else existing_review.filter(EvidencePredictionReview.assignment_id.is_(None))
    )
    if existing_review.first() is not None:
        raise ConflictError("You already reviewed this evidence prediction")

    if assignment is not None:
        resolved_guideline_version_id = assignment.guideline_version_id
    else:
        scoped_assignment = (
            db.query(TaskAssignment)
            .join(ProjectTask, ProjectTask.id == TaskAssignment.task_id)
            .filter(
                TaskAssignment.project_id == prediction.project_id,
                TaskAssignment.document_id == prediction.document_id,
                TaskAssignment.assignee_user_id == actor.id,
                TaskAssignment.target_version_id == prediction.target_version_id,
                TaskAssignment.structure_version_id == prediction.structure_version_id,
                TaskAssignment.status != "withdrawn",
                ProjectTask.project_id == prediction.project_id,
                ProjectTask.annotation_type == "evidence_block",
            )
            .order_by(TaskAssignment.id.desc())
            .first()
        )
        if scoped_assignment is not None:
            resolved_guideline_version_id = scoped_assignment.guideline_version_id
        else:
            active_guideline = guideline_service.get_active_guideline(
                db, prediction.project_id
            )
            resolved_guideline_version_id = (
                active_guideline.id if active_guideline is not None else None
            )

    resulting_annotation: Annotation | None = None
    selected_boundaries = None
    if data.action in {"accept", "modify"}:
        start_sentence_id = (
            data.start_sentence_id if data.action == "modify" else prediction.start_sentence_id
        )
        end_sentence_id = (
            data.end_sentence_id if data.action == "modify" else prediction.end_sentence_id
        )
        payload = EvidenceBlockPayloadV1(
            structure_version_id=prediction.structure_version_id,
            target_version_id=prediction.target_version_id,
            start_sentence_id=start_sentence_id,
            end_sentence_id=end_sentence_id,
            labels=data.labels,
            note=data.note,
        )
        resulting_annotation = evidence_service.create_evidence_block(
            db,
            {
                "project_id": prediction.project_id,
                "document_id": prediction.document_id,
                "annotator_user_id": actor.id,
                "annotator_id": actor.username,
                "guideline_version_id": resolved_guideline_version_id,
                "evidence": {
                    "prediction_id": prediction.id,
                    "inference_run_id": prediction.run_id,
                    "model_checkpoint_id": prediction.checkpoint_id,
                },
                "attributes": {"created_from_prediction": True},
            },
            payload,
            actor_user_id=actor.id,
            required_assignment_id=required_assignment_id,
            commit=False,
        )
        selected_boundaries = {
            "start_sentence_id": resulting_annotation.evidence_block.start_sentence_id,
            "end_sentence_id": resulting_annotation.evidence_block.end_sentence_id,
            "start_sentence_ordinal": (resulting_annotation.evidence_block.start_sentence_ordinal),
            "end_sentence_ordinal": resulting_annotation.evidence_block.end_sentence_ordinal,
        }

    revision = len(prediction.reviews) + 1
    review = EvidencePredictionReview(
        prediction_id=prediction.id,
        assignment_id=assignment.id if assignment is not None else None,
        guideline_version_id=resolved_guideline_version_id,
        reviewer_user_id=actor.id,
        action=data.action,
        revision=revision,
        resulting_annotation_id=(
            resulting_annotation.id if resulting_annotation is not None else None
        ),
        selected_boundaries=selected_boundaries,
        note=data.note,
        metadata_=data.metadata_,
    )
    prediction.status = {
        "accept": "accepted",
        "modify": "modified",
        "reject": "rejected",
    }[data.action]
    db.add(review)
    db.commit()
    db.refresh(review)
    return review


def _apply_run_state(run: InferenceRun, state: JobState) -> None:
    now = datetime.now(UTC)
    if state.status != "unknown":
        run.status = state.status
    if state.status == "running" and run.started_at is None:
        run.started_at = now
    if state.status in TERMINAL_RUN_STATUSES:
        run.completed_at = now
    if state.status == "failed":
        run.failure_reason = state.reason or state.raw_state
    run.metrics = {
        **run.metrics,
        "scheduler_state": state.raw_state,
        "exit_code": state.exit_code,
    }
