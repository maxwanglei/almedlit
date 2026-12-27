"""Domain operations for the canonical learning workflow."""

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from al_medlit.auth.models import User
from al_medlit.core.exceptions import (
    ConflictError,
    ForbiddenError,
    NotFoundError,
    ValidationError,
)
from al_medlit.model_artifacts.models import ArtifactPackage
from al_medlit.project.models import Project
from al_medlit.workflow import models
from al_medlit.workspace.models import WorkspaceMember

MAX_DATASET_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_DATASET_UPLOAD_ITEMS = 100_000
MAX_JSONL_LINE_BYTES = 1024 * 1024
_IN_BATCH_SIZE = 500
_PINNED_HUGGING_FACE_REVISION = re.compile(r"^[0-9a-fA-F]{40}$")
_AUTOMATIC_SELECTION_STRATEGIES = {
    "all",
    "random",
    "uncertainty",
    "diversity",
    "disagreement",
    "error_based",
    "hybrid_uncertainty_diversity",
}
_FEEDBACK_SELECTION_STRATEGIES = {
    "uncertainty",
    "diversity",
    "disagreement",
    "error_based",
    "hybrid_uncertainty_diversity",
}
_SENSITIVE_TRAINING_CONFIG_FRAGMENTS = {
    "access_token",
    "api_key",
    "credential",
    "password",
    "private_key",
    "refresh_token",
    "secret",
    "storage_key",
}
_STRUCTURED_RECORD_FIELD_ROLES = {"value", "condition", "identifier"}
_CONCEPT_MAPPING_RELATIONS = {
    "exact",
    "broader",
    "narrower",
    "unmapped_new_concept",
    "ambiguous",
}


def _normalized_sha256(value: str) -> str:
    return value.removeprefix("sha256:").lower()


@dataclass(frozen=True, slots=True)
class _FeedbackEventLineage:
    cycle: models.LearningCycle | None
    annotation_round: models.AnnotationRound | None
    round_item: models.RoundItem | None
    feedback_candidate: models.FeedbackCandidate | None
    dataset_item: models.DatasetItem | None


def _canonical_hash(value: Any) -> str:
    try:
        encoded = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError) as exc:
        raise ValidationError("Versioned platform content must be canonical JSON") from exc
    return hashlib.sha256(encoded).hexdigest()


def _task_output_hash(task: models.TaskVersion, output: Any) -> str:
    """Compare paper entities without treating their entry order as a label.

    Normalize only the comparison value, preserving immutable decision content.
    Full entity objects and duplicate counts remain significant, as do arrays
    in other task outputs or nested entity attributes.
    """
    if (
        task.annotation_ui.get("preset") == "document_entities"
        and isinstance(output, dict)
        and isinstance(output.get("entities"), list)
    ):
        output = {**output, "entities": sorted(output["entities"], key=_canonical_hash)}
    elif getattr(task, "task_kind", None) == "concept_linking" and isinstance(output, dict):
        normalized = dict(output)
        normalized.setdefault("mapping_relation", "exact")
        raw_ids = normalized.get("concept_ids")
        if isinstance(raw_ids, list) and all(isinstance(item, str) for item in raw_ids):
            normalized["concept_ids"] = sorted(raw_ids)
        output = normalized
    return _canonical_hash(output)


def _reject_sensitive_training_config(value: Any, *, path: str = "config") -> None:
    if isinstance(value, dict):
        for raw_key, nested in value.items():
            key = str(raw_key).lower()
            if any(fragment in key for fragment in _SENSITIVE_TRAINING_CONFIG_FRAGMENTS):
                raise ValidationError(f"Training {path} cannot contain credentials or secrets")
            _reject_sensitive_training_config(
                nested,
                path=f"{path}.{raw_key}",
            )
    elif isinstance(value, (list, tuple)):
        for index, nested in enumerate(value):
            _reject_sensitive_training_config(
                nested,
                path=f"{path}[{index}]",
            )


def _validate_json_schema_contract(schema: dict, *, label: str) -> None:
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ValidationError(f"{label} is not valid JSON Schema: {exc.message}") from exc


def _validate_schema_instance(
    schema: dict,
    value: Any,
    *,
    label: str,
    contract_label: str,
) -> None:
    validator = Draft202012Validator(schema)
    error = next(iter(validator.iter_errors(value)), None)
    if error is None:
        return
    path = ".".join(str(part) for part in error.absolute_path)
    location = f" at {path}" if path else ""
    raise ValidationError(
        f"{label} violates the {contract_label} schema{location}: {error.message}"
    )


def _validate_structured_record_anchors(anchors: Any, *, label: str) -> None:
    if not isinstance(anchors, list):
        raise ValidationError(f"{label} anchors must be a list of anchor objects")
    for anchor in anchors:
        if not isinstance(anchor, dict):
            raise ValidationError(f"{label} anchors entries must each be an object")
        kind = anchor.get("kind")
        locator = anchor.get("locator")
        if not isinstance(kind, str) or not kind.strip():
            raise ValidationError(f"{label} anchor kind must be a non-empty string")
        if not isinstance(locator, dict):
            raise ValidationError(f"{label} anchor locator must be an object")


def _parse_structured_record_fields_spec(
    schema: dict,
    *,
    label: str,
) -> tuple[set[str], dict[str, tuple[bool, bool]]]:
    raw_fields = schema.get("fields")
    if raw_fields is None:
        return set(), {}

    entries: list[tuple[Any, Any]] = []
    if isinstance(raw_fields, dict):
        entries = list(raw_fields.items())
    elif isinstance(raw_fields, list):
        for item in raw_fields:
            if not isinstance(item, dict):
                raise ValidationError(f"{label} fields spec entries must be objects")
            entries.append((item.get("name", item.get("key")), item))
    else:
        raise ValidationError(f"{label} fields spec must be a list or mapping")

    declared_names: set[str] = set()
    requirements: dict[str, tuple[bool, bool]] = {}
    for raw_name, spec in entries:
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValidationError(f"{label} field spec requires a non-empty field name")
        if not isinstance(spec, dict):
            raise ValidationError(f"{label} field spec for {raw_name!r} must be an object")
        role = spec.get("role")
        if role is not None and (
            not isinstance(role, str) or role not in _STRUCTURED_RECORD_FIELD_ROLES
        ):
            raise ValidationError(
                f"{label} field {raw_name!r} role must be one of "
                f"{sorted(_STRUCTURED_RECORD_FIELD_ROLES)}"
            )
        required = spec.get("required", False)
        if not isinstance(required, bool):
            raise ValidationError(f"{label} field {raw_name!r} required flag must be boolean")
        nullable = bool(spec.get("nullable", False))
        declared_names.add(raw_name)
        requirements[raw_name] = (required, nullable)
    return declared_names, requirements


def _without_undeclared_anchors(
    payload: dict[str, Any],
    *,
    schema_obj: dict[str, Any],
    declared_names: set[str],
) -> dict[str, Any]:
    if "anchors" not in payload or "anchors" in declared_names:
        return payload
    props = schema_obj.get("properties")
    if isinstance(props, dict) and "anchors" in props:
        return payload
    req = schema_obj.get("required")
    if isinstance(req, list) and "anchors" in req:
        return payload
    return {key: val for key, val in payload.items() if key != "anchors"}


def _prepare_array_records_for_schema(
    records: list[Any],
    *,
    schema: dict[str, Any],
    declared_names: set[str],
    label: str,
) -> list[Any]:
    item_schema = schema.get("items") if isinstance(schema.get("items"), dict) else {}
    prepared: list[Any] = []
    for record in records:
        if not isinstance(record, dict):
            raise ValidationError(f"{label} records must each be a dictionary")
        if "anchors" in record:
            _validate_structured_record_anchors(record["anchors"], label=label)
        prepared.append(
            _without_undeclared_anchors(
                record,
                schema_obj=item_schema,
                declared_names=declared_names,
            )
        )
    return prepared


def _validate_structured_record_output(
    task: models.TaskVersion,
    value: Any,
    *,
    label: str,
) -> None:
    schema = task.output_schema if isinstance(task.output_schema, dict) else {}
    declared_names, field_requirements = _parse_structured_record_fields_spec(
        schema,
        label=label,
    )
    schema_type = schema.get("type")
    requires_array = schema_type == "array"
    allows_array = requires_array or (
        isinstance(schema_type, list) and "array" in schema_type
    )
    schema_properties = (
        schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    )
    schema_required = schema.get("required") if isinstance(schema.get("required"), list) else []

    validate_each_record_against_schema = False
    if requires_array:
        if not isinstance(value, list):
            raise ValidationError(f"{label} must be a list of structured record objects")
        sanitized = _prepare_array_records_for_schema(
            value,
            schema=schema,
            declared_names=declared_names,
            label=label,
        )
        _validate_schema_instance(schema, sanitized, label=label, contract_label="task output")
        records = value
    elif allows_array and isinstance(value, list):
        sanitized = _prepare_array_records_for_schema(
            value,
            schema=schema,
            declared_names=declared_names,
            label=label,
        )
        _validate_schema_instance(schema, sanitized, label=label, contract_label="task output")
        records = value
    else:
        if not isinstance(value, dict):
            raise ValidationError(f"{label} must be a structured record object")
        if "anchors" in value:
            _validate_structured_record_anchors(value["anchors"], label=label)
        if "records" in value and "records" not in declared_names:
            raw_records = value["records"]
            if not isinstance(raw_records, list):
                raise ValidationError(f"{label} records must be a list of record objects")
            records = raw_records
            if "records" in schema_properties or "records" in schema_required:
                _validate_schema_instance(
                    schema,
                    _without_undeclared_anchors(
                        value,
                        schema_obj=schema,
                        declared_names=declared_names,
                    ),
                    label=label,
                    contract_label="task output",
                )
            else:
                validate_each_record_against_schema = True
        else:
            records = [value]
            if "fields" in schema_properties or "fields" in schema_required:
                _validate_schema_instance(
                    schema,
                    _without_undeclared_anchors(
                        value,
                        schema_obj=schema,
                        declared_names=declared_names,
                    ),
                    label=label,
                    contract_label="task output",
                )
            else:
                validate_each_record_against_schema = True

    for record in records:
        if not isinstance(record, dict):
            raise ValidationError(f"{label} records must each be a dictionary")
        if "anchors" in record:
            _validate_structured_record_anchors(record["anchors"], label=label)
        if "fields" in record and "fields" not in declared_names:
            if not isinstance(record["fields"], dict):
                raise ValidationError(f"{label} record fields must be a dictionary")
            field_values = record["fields"]
        else:
            field_values = record

        if not requires_array and validate_each_record_against_schema:
            _validate_schema_instance(
                schema,
                _without_undeclared_anchors(
                    field_values,
                    schema_obj=schema,
                    declared_names=declared_names,
                ),
                label=label,
                contract_label="task output",
            )

        for field_name, (is_required, nullable) in field_requirements.items():
            if not is_required:
                continue
            if field_name not in field_values or (
                field_values[field_name] is None and not nullable
            ):
                raise ValidationError(
                    f"{label} is missing required structured_record field {field_name!r}"
                )


def _validate_concept_linking_output(
    task: models.TaskVersion,
    value: Any,
    *,
    label: str,
) -> None:
    _validate_schema_instance(
        task.output_schema,
        value,
        label=label,
        contract_label="task output",
    )
    if not isinstance(value, dict):
        raise ValidationError(f"{label} must be a concept_linking object")

    concept_ids = value.get("concept_ids")
    if (
        "concept_ids" not in value
        or not isinstance(concept_ids, list)
        or any(not isinstance(cid, str) or not cid.strip() for cid in concept_ids)
    ):
        raise ValidationError(
            f"{label} requires concept_ids as a list of non-empty concept identifier strings"
        )

    if "mapping_relation" in value:
        mapping_relation = value["mapping_relation"]
        if (
            not isinstance(mapping_relation, str)
            or mapping_relation not in _CONCEPT_MAPPING_RELATIONS
        ):
            raise ValidationError(
                f"{label} mapping_relation must be one of "
                f"{sorted(_CONCEPT_MAPPING_RELATIONS)}"
            )
    else:
        mapping_relation = "exact"

    if mapping_relation in {"exact", "broader", "narrower"} and not concept_ids:
        raise ValidationError(
            f"{label} requires non-empty concept_ids when mapping_relation is "
            f"{mapping_relation!r}"
        )
    if mapping_relation == "unmapped_new_concept" and concept_ids:
        raise ValidationError(
            f"{label} requires empty concept_ids when mapping_relation is "
            "'unmapped_new_concept'"
        )

    if "selected_candidates" in value:
        selected_candidates = value["selected_candidates"]
        if not isinstance(selected_candidates, list) or any(
            not isinstance(entry, dict) for entry in selected_candidates
        ):
            raise ValidationError(
                f"{label} selected_candidates must be a list of candidate objects"
            )
    if "rationale" in value and not isinstance(value["rationale"], str):
        raise ValidationError(f"{label} rationale must be a string")


def _validate_task_input(
    task: models.TaskVersion,
    value: Any,
    *,
    label: str,
) -> None:
    _validate_schema_instance(
        task.input_schema,
        value,
        label=label,
        contract_label="task input",
    )


def _validate_task_output(
    task: models.TaskVersion,
    value: Any,
    *,
    label: str,
) -> None:
    task_kind = getattr(task, "task_kind", None)
    if task_kind == "structured_record":
        _validate_structured_record_output(task, value, label=label)
        return
    if task_kind == "concept_linking":
        _validate_concept_linking_output(task, value, label=label)
        return
    _validate_schema_instance(
        task.output_schema,
        value,
        label=label,
        contract_label="task output",
    )


def _commit(db: Session, message: str) -> None:
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError(message) from exc


def _persist(db: Session, message: str, *, commit: bool) -> None:
    if commit:
        _commit(db, message)
        return
    try:
        db.flush()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError(message) from exc


def _project(db: Session, project_id: int) -> Project:
    project = db.get(Project, project_id)
    if project is None:
        raise NotFoundError("Project not found")
    return project


def _require_actor_role(
    db: Session,
    *,
    project_id: int,
    actor: User,
    minimum_role: str,
) -> None:
    if _actor_has_role(
        db,
        project_id=project_id,
        actor=actor,
        minimum_role=minimum_role,
    ):
        return
    raise ForbiddenError(f"{minimum_role.title()} role is required")


def _actor_has_role(
    db: Session,
    *,
    project_id: int,
    actor: User,
    minimum_role: str,
) -> bool:
    if actor.is_superuser:
        return True
    project = _project(db, project_id)
    member = (
        db.query(WorkspaceMember)
        .filter(
            WorkspaceMember.workspace_id == project.workspace_id,
            WorkspaceMember.user_id == actor.id,
        )
        .one_or_none()
    )
    role_rank = {"annotator": 0, "trainer": 1, "manager": 2, "admin": 3}
    return member is not None and (role_rank.get(member.role, -1) >= role_rank[minimum_role])


def _scoped[ModelT](
    db: Session,
    model_type: type[ModelT],
    record_id: int,
    project_id: int,
    label: str,
) -> ModelT:
    record = db.get(model_type, record_id)
    if record is None or getattr(record, "project_id", None) != project_id:
        raise NotFoundError(f"{label} not found")
    return record


def _optional_package(db: Session, project_id: int, package_id: int | None) -> None:
    if package_id is None:
        return
    _scoped(db, ArtifactPackage, package_id, project_id, "Artifact package")


def _chunked[ValueT](
    values: Iterable[ValueT], size: int = _IN_BATCH_SIZE
) -> Iterable[list[ValueT]]:
    """Yield bounded slices so IN(...) clauses stay safely under SQLite variable limits."""
    items = list(values)
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _scoped_many[ModelT](
    db: Session,
    model_type: type[ModelT],
    record_ids: Iterable[int],
    project_id: int,
    label: str,
) -> dict[int, ModelT]:
    ids = sorted(set(record_ids))
    records: dict[int, ModelT] = {}
    for batch in _chunked(ids):
        rows = db.query(model_type).filter(
            model_type.id.in_(batch), model_type.project_id == project_id,
        ).all()
        records.update({record.id: record for record in rows})
    if len(records) != len(ids):
        raise NotFoundError(f"{label} not found")
    return records


def _next_version(db: Session, model_type, scope_column, scope_id: int) -> int:
    latest = db.query(func.max(model_type.version_number)).filter(scope_column == scope_id).scalar()
    return int(latest or 0) + 1


def _next_sequence(db: Session, model_type, project_id: int, *, cycle_id: int | None = None) -> int:
    query = db.query(func.max(model_type.sequence)).filter(model_type.project_id == project_id)
    if hasattr(model_type, "cycle_id"):
        if cycle_id is None:
            query = query.filter(model_type.cycle_id.is_(None))
        else:
            query = query.filter(model_type.cycle_id == cycle_id)
    return int(query.scalar() or 0) + 1
