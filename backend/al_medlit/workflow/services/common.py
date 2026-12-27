"""Domain operations for the canonical learning workflow."""

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from referencing import Registry
from referencing import exceptions as referencing_exceptions
from referencing.jsonschema import DRAFT202012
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
_EMPTY_JSON_SCHEMA_REGISTRY: Registry = Registry()
_SCHEMA_VALUE_KEYWORDS = frozenset({"const", "enum", "default", "examples"})
_SCHEMA_MAP_KEYWORDS = frozenset(
    {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"}
)
_REF_VALIDATION_ERRORS = (
    referencing_exceptions.Unresolvable,
    referencing_exceptions.Unretrievable,
    referencing_exceptions.NoSuchResource,
    referencing_exceptions.CannotDetermineSpecification,
    referencing_exceptions.NoInternalID,
    SchemaError,
    RecursionError,
)
_STRUCTURED_FIELD_SPEC_META_KEYS = frozenset({"name", "key", "role", "required", "nullable"})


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


def _declared_structured_field_names(schema: dict[str, Any]) -> set[str]:
    raw_fields = schema.get("fields")
    names: set[str] = set()
    if isinstance(raw_fields, dict):
        names.update(key for key in raw_fields if isinstance(key, str) and key.strip())
    elif isinstance(raw_fields, list):
        for entry in raw_fields:
            if isinstance(entry, dict):
                name = entry.get("name", entry.get("key"))
                if isinstance(name, str) and name.strip():
                    names.add(name)
    return names


def _schema_declares_key(
    schema_obj: dict[str, Any],
    declared_names: set[str],
    key: str,
) -> bool:
    if key in declared_names:
        return True
    props = schema_obj.get("properties")
    if isinstance(props, dict) and key in props:
        return True
    req = schema_obj.get("required")
    if isinstance(req, list) and key in req:
        return True
    return False


def _canonical_structured_record_output(task: models.TaskVersion, output: Any) -> Any:
    schema = getattr(task, "output_schema", None)
    schema = schema if isinstance(schema, dict) else {}
    declared_names = _declared_structured_field_names(schema)
    records_declared = _schema_declares_key(schema, declared_names, "records")

    if isinstance(output, list):
        raw_records: list[Any] = output
        record_schema = schema.get("items") if isinstance(schema.get("items"), dict) else {}
    elif isinstance(output, dict):
        if (
            "records" in output
            and isinstance(output["records"], list)
            and not records_declared
        ):
            raw_records = output["records"]
        else:
            raw_records = [output]
        record_schema = schema
    else:
        return output

    fields_declared = _schema_declares_key(record_schema, declared_names, "fields")
    anchors_declared = _schema_declares_key(record_schema, declared_names, "anchors")

    normalized: list[Any] = []
    for record in raw_records:
        if not isinstance(record, dict):
            normalized.append(record)
            continue
        if (
            "fields" in record
            and isinstance(record["fields"], dict)
            and not fields_declared
        ):
            rec_fields = record["fields"]
        else:
            rec_fields = record
        if anchors_declared:
            cleaned = dict(rec_fields)
        else:
            cleaned = {key: val for key, val in rec_fields.items() if key != "anchors"}
        normalized.append(cleaned)
    return sorted(normalized, key=_canonical_hash)


def _task_output_hash(task: models.TaskVersion, output: Any) -> str:
    """Compare task outputs semantically without treating wrapper/order metadata as disagreement.

    Normalize only the comparison value, preserving immutable decision content.
    Full entity objects and duplicate counts remain significant, as do arrays
    in other task outputs or nested entity attributes.
    """
    annotation_ui = getattr(task, "annotation_ui", None) or {}
    task_kind = getattr(task, "task_kind", None)
    if (
        isinstance(annotation_ui, dict)
        and annotation_ui.get("preset") == "document_entities"
        and isinstance(output, dict)
        and isinstance(output.get("entities"), list)
    ):
        output = {**output, "entities": sorted(output["entities"], key=_canonical_hash)}
    elif task_kind == "concept_linking" and isinstance(output, dict):
        normalized = {
            key: val
            for key, val in output.items()
            if key not in {"rationale", "selected_candidates"}
        }
        normalized.setdefault("mapping_relation", "exact")
        raw_ids = normalized.get("concept_ids")
        if isinstance(raw_ids, list) and all(isinstance(item, str) for item in raw_ids):
            normalized["concept_ids"] = sorted({item.strip() for item in raw_ids})
        output = normalized
    elif task_kind == "structured_record":
        output = _canonical_structured_record_output(task, output)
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


def _collect_local_refs(
    node: Any,
    *,
    label: str,
    nodes_with_refs: list[tuple[dict[str, Any], str]],
) -> None:
    if isinstance(node, list):
        for item in node:
            _collect_local_refs(item, label=label, nodes_with_refs=nodes_with_refs)
        return
    if not isinstance(node, dict):
        return
    for ref_key in ("$ref", "$dynamicRef"):
        if ref_key in node:
            ref = node[ref_key]
            if not isinstance(ref, str) or not ref.startswith("#"):
                raise ValidationError(
                    f"{label} {ref_key} must be a local '#' fragment reference"
                )
            if ref_key == "$ref":
                nodes_with_refs.append((node, ref))
    for key, val in node.items():
        if key in _SCHEMA_VALUE_KEYWORDS:
            continue
        if key in _SCHEMA_MAP_KEYWORDS:
            if isinstance(val, dict):
                for subschema in val.values():
                    _collect_local_refs(
                        subschema,
                        label=label,
                        nodes_with_refs=nodes_with_refs,
                    )
            continue
        _collect_local_refs(val, label=label, nodes_with_refs=nodes_with_refs)


def _validate_local_refs(
    schema: dict[str, Any],
    *,
    label: str,
    check_resolution: bool = True,
) -> None:
    nodes_with_refs: list[tuple[dict[str, Any], str]] = []
    _collect_local_refs(schema, label=label, nodes_with_refs=nodes_with_refs)
    if not check_resolution or not nodes_with_refs:
        return
    try:
        resource = DRAFT202012.create_resource(schema)
        base_uri = resource.id() or ""
        registry = _EMPTY_JSON_SCHEMA_REGISTRY.with_resource(base_uri, resource)
        resolver = registry.resolver(base_uri=base_uri)
    except _REF_VALIDATION_ERRORS as exc:
        raise ValidationError(f"{label} is not valid JSON Schema: {exc}") from exc

    resolved_targets: dict[tuple[int, str], Any] = {}
    for node, ref in nodes_with_refs:
        try:
            target = resolver.lookup(ref).contents
        except _REF_VALIDATION_ERRORS as exc:
            raise ValidationError(
                f"{label} has unresolvable local $ref {ref!r}: {exc}"
            ) from exc
        resolved_targets[(id(node), ref)] = target

    # Detect zero-descent $ref cycles (e.g. {"$ref": "#"} or a -> b -> a)
    # without rejecting valid recursive schemas guarded by properties/items.
    visiting: set[int] = set()
    safe: set[int] = set()

    def _check_zero_descent(node: Any) -> None:
        if not isinstance(node, dict):
            return
        node_id = id(node)
        if node_id in visiting:
            raise ValidationError(f"{label} contains an endlessly recursive $ref cycle")
        if node_id in safe:
            return
        visiting.add(node_id)
        try:
            ref = node.get("$ref")
            if isinstance(ref, str):
                target = resolved_targets.get((node_id, ref))
                if target is None:
                    try:
                        target = resolver.lookup(ref).contents
                    except _REF_VALIDATION_ERRORS as exc:
                        raise ValidationError(
                            f"{label} has unresolvable local $ref {ref!r}: {exc}"
                        ) from exc
                _check_zero_descent(target)
            for list_key in ("allOf", "anyOf", "oneOf"):
                sub_list = node.get(list_key)
                if isinstance(sub_list, list):
                    for item in sub_list:
                        _check_zero_descent(item)
            for dict_key in ("not", "if", "then", "else"):
                sub_dict = node.get(dict_key)
                if isinstance(sub_dict, dict):
                    _check_zero_descent(sub_dict)
        finally:
            visiting.remove(node_id)
        safe.add(node_id)

    for node, _ref in nodes_with_refs:
        _check_zero_descent(node)


def _validate_json_schema_contract(schema: dict, *, label: str) -> None:
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ValidationError(f"{label} is not valid JSON Schema: {exc.message}") from exc
    _validate_local_refs(schema, label=label, check_resolution=True)


def _validate_schema_instance(
    schema: dict,
    value: Any,
    *,
    label: str,
    contract_label: str,
) -> None:
    _validate_local_refs(schema, label=f"{contract_label} schema", check_resolution=False)
    try:
        validator = Draft202012Validator(schema, registry=_EMPTY_JSON_SCHEMA_REGISTRY)
        error = next(iter(validator.iter_errors(value)), None)
    except _REF_VALIDATION_ERRORS as exc:
        raise ValidationError(
            f"{label} could not be validated against the {contract_label} schema: {exc}"
        ) from exc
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


def _extract_structured_record_fields_spec(
    schema: dict,
    *,
    label: str,
) -> tuple[set[str], dict[str, tuple[bool, bool]], dict[str, dict[str, Any]]]:
    raw_fields = schema.get("fields")
    if raw_fields is None:
        return set(), {}, {}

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
    field_schemas: dict[str, dict[str, Any]] = {}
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
        raw_field_schema = {
            key: val
            for key, val in spec.items()
            if key not in _STRUCTURED_FIELD_SPEC_META_KEYS
        }
        if raw_field_schema:
            _validate_json_schema_contract(
                raw_field_schema,
                label=f"{label} field {raw_name!r} schema",
            )
            field_schema: dict[str, Any] = (
                {"anyOf": [raw_field_schema, {"type": "null"}]}
                if nullable
                else raw_field_schema
            )
        else:
            field_schema = {}
        declared_names.add(raw_name)
        requirements[raw_name] = (required, nullable)
        field_schemas[raw_name] = field_schema
    return declared_names, requirements, field_schemas


def _parse_structured_record_fields_spec(
    schema: dict,
    *,
    label: str,
) -> tuple[set[str], dict[str, tuple[bool, bool]]]:
    declared_names, requirements, _field_schemas = _extract_structured_record_fields_spec(
        schema,
        label=label,
    )
    return declared_names, requirements


def _without_undeclared_anchors(
    payload: dict[str, Any],
    *,
    schema_obj: dict[str, Any],
    declared_names: set[str],
) -> dict[str, Any]:
    if "anchors" not in payload or _schema_declares_key(schema_obj, declared_names, "anchors"):
        return payload
    return {key: val for key, val in payload.items() if key != "anchors"}


def _merge_field_schemas_into_object_schema(
    obj_schema: dict[str, Any],
    field_schemas: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if not field_schemas:
        return obj_schema
    merged = {key: val for key, val in obj_schema.items() if key != "fields"}
    existing_props = (
        dict(merged["properties"]) if isinstance(merged.get("properties"), dict) else {}
    )
    for field_name, field_schema in field_schemas.items():
        if field_name in existing_props and isinstance(existing_props[field_name], dict):
            if field_schema:
                existing_props[field_name] = {
                    "allOf": [existing_props[field_name], field_schema]
                }
        else:
            existing_props[field_name] = field_schema
    merged["properties"] = existing_props
    return merged


def _unwrap_structured_record(
    record: Any,
    *,
    record_schema: dict[str, Any],
    declared_names: set[str],
    label: str,
) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise ValidationError(f"{label} records must each be a dictionary")
    anchors_declared = _schema_declares_key(record_schema, declared_names, "anchors")
    fields_declared = _schema_declares_key(record_schema, declared_names, "fields")

    if "anchors" in record and not anchors_declared:
        _validate_structured_record_anchors(record["anchors"], label=label)

    if "fields" in record and not fields_declared:
        extra_keys = sorted(set(record) - {"fields", "anchors"})
        if extra_keys:
            raise ValidationError(
                f"{label} fields envelope contains unexpected keys: {', '.join(extra_keys)}"
            )
        if not isinstance(record["fields"], dict):
            raise ValidationError(f"{label} record fields must be a dictionary")
        return record["fields"]

    return _without_undeclared_anchors(
        record,
        schema_obj=record_schema,
        declared_names=declared_names,
    )


def _validate_structured_record_output(
    task: models.TaskVersion,
    value: Any,
    *,
    label: str,
) -> None:
    schema = task.output_schema if isinstance(task.output_schema, dict) else {}
    declared_names, field_requirements, field_schemas = _extract_structured_record_fields_spec(
        schema,
        label=label,
    )
    schema_type = schema.get("type")
    requires_array = schema_type == "array"
    allows_array = requires_array or (
        isinstance(schema_type, list) and "array" in schema_type
    )
    schema_required = schema.get("required") if isinstance(schema.get("required"), list) else []

    if requires_array or (allows_array and isinstance(value, list)):
        if not isinstance(value, list):
            raise ValidationError(f"{label} must be a list of structured record objects")
        raw_item_schema = schema.get("items") if isinstance(schema.get("items"), dict) else {}
        effective_item_schema = _merge_field_schemas_into_object_schema(
            raw_item_schema,
            field_schemas,
        )
        if (
            field_schemas
            and "additionalProperties" in schema
            and "additionalProperties" not in raw_item_schema
        ):
            effective_item_schema = {
                **effective_item_schema,
                "additionalProperties": schema["additionalProperties"],
            }
        effective_array_schema = {key: val for key, val in schema.items() if key != "fields"}
        if field_schemas:
            effective_array_schema["items"] = effective_item_schema
        unwrapped_records = [
            _unwrap_structured_record(
                record,
                record_schema=effective_item_schema,
                declared_names=declared_names,
                label=label,
            )
            for record in value
        ]
        _validate_schema_instance(
            effective_array_schema,
            unwrapped_records,
            label=label,
            contract_label="task output",
        )
        field_records = unwrapped_records
    else:
        if not isinstance(value, dict):
            raise ValidationError(f"{label} must be a structured record object")
        effective_schema = _merge_field_schemas_into_object_schema(schema, field_schemas)
        records_declared = _schema_declares_key(effective_schema, declared_names, "records")
        anchors_declared = _schema_declares_key(effective_schema, declared_names, "anchors")
        if "anchors" in value and not anchors_declared:
            _validate_structured_record_anchors(value["anchors"], label=label)

        if "records" in value and not records_declared:
            extra_keys = sorted(set(value) - {"records", "anchors"})
            if extra_keys:
                raise ValidationError(
                    f"{label} records envelope contains unexpected keys: {', '.join(extra_keys)}"
                )
            raw_records = value["records"]
            if not isinstance(raw_records, list):
                raise ValidationError(f"{label} records must be a list of record objects")
            requires_non_empty = (
                schema_type == "object"
                or bool(schema_required)
                or any(is_required for is_required, _ in field_requirements.values())
                or bool(schema.get("minProperties"))
                or bool(schema.get("minItems"))
            )
            if not raw_records and requires_non_empty:
                raise ValidationError(f"{label} records list cannot be empty")
            field_records = [
                _unwrap_structured_record(
                    record,
                    record_schema=effective_schema,
                    declared_names=declared_names,
                    label=label,
                )
                for record in raw_records
            ]
            for field_values in field_records:
                _validate_schema_instance(
                    effective_schema,
                    field_values,
                    label=label,
                    contract_label="task output",
                )
        else:
            field_values = _unwrap_structured_record(
                value,
                record_schema=effective_schema,
                declared_names=declared_names,
                label=label,
            )
            _validate_schema_instance(
                effective_schema,
                field_values,
                label=label,
                contract_label="task output",
            )
            field_records = [field_values]

    for field_values in field_records:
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
