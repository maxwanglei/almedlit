"""Read governed historical items without loading whole snapshots or manifests."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from sqlalchemy import (
    Integer,
    String,
    and_,
    case,
    cast,
    func,
    literal,
    or_,
    select,
    true,
    type_coerce,
)
from sqlalchemy.orm import Session, aliased

from al_medlit.core.types import JSONType
from al_medlit.workflow import models

_PREPARATION_KIND = "training_preparation_v1"
_IDENTITY_WHITESPACE = (
    " \t\n\r\v\f\x1c\x1d\x1e\x1f\x85\xa0\u1680"
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000"
)


def _json_member(db: Session, value, key, *, text: bool = False):
    if db.get_bind().dialect.name == "postgresql":
        if isinstance(key, str):
            key = literal(key, type_=String())
        return value.op("->>" if text else "->", return_type=String() if text else JSONType())(key)
    # Quoting the key also handles dots, quotes, and other JSON path characters.
    path = literal("$.") + func.json_quote(key)
    result = func.json_extract(value, path)
    return cast(result, String) if text else type_coerce(result, JSONType())


def _json_entries(db: Session, value, *, array: bool = False):
    if db.get_bind().dialect.name == "postgresql":
        function = func.jsonb_array_elements_text if array else func.jsonb_each_text
    else:
        function = func.json_each
    return (
        function(value).table_valued("key", "value", joins_implicitly=True)
        if not array
        else (function(value).table_valued("value", joins_implicitly=True))
    )


def _safe_json_container(db: Session, root_col, *keys, kind: str, guard=None):
    """Return a JSON object/array expression guarded against NULL or wrong JSON types."""
    empty_pg = {} if kind == "object" else []
    empty_sqlite = "{}" if kind == "object" else "[]"
    if db.get_bind().dialect.name == "postgresql":
        if keys:
            guards, _parent, _last_k, leaf = _pg_json_nav(root_col, *keys)
        else:
            guards, leaf = [], root_col
        cond = and_(*guards, func.jsonb_typeof(leaf) == kind)
        if guard is not None:
            cond = and_(guard, cond)
        return case((cond, leaf), else_=literal(empty_pg, type_=JSONType()))
    if keys:
        path = _sqlite_json_path(*keys)
        cond = func.json_type(root_col, path) == kind
        val = func.json_extract(root_col, path)
    else:
        cond = func.json_type(root_col) == kind
        val = root_col
    if guard is not None:
        cond = and_(guard, cond)
    return case((cond, val), else_=literal(empty_sqlite))


def _safe_json_object(db: Session, root_col, *keys, guard=None):
    return _safe_json_container(db, root_col, *keys, kind="object", guard=guard)


def _safe_json_array(db: Session, root_col, *keys, guard=None):
    return _safe_json_container(db, root_col, *keys, kind="array", guard=guard)


def _array_values(db: Session, values, *, integer: bool = False):
    entries = _json_entries(db, literal(list(values), type_=JSONType()), array=True)
    value = cast(entries.c.value, Integer) if integer else entries.c.value
    return select(value)


def _cte_values(db: Session, name: str, values: list[Any], *, integer: bool = False):
    """Materialize a list of scalar values once per query as a named CTE."""
    entries = _json_entries(db, literal(values, type_=JSONType()), array=True)
    value = cast(entries.c.value, Integer) if integer else entries.c.value
    cte = select(value.label("value")).cte(name)
    return select(cte.c.value)


def _has_value(db: Session, array, values):
    entries = _json_entries(db, array, array=True)
    return select(1).select_from(entries).where(entries.c.value.in_(values)).exists()


def _split_entry_is_protected(
    db: Session,
    split,
    *,
    entry_column,
    entry_select,
    include_literal_test: bool = False,
):
    safe_protected = _safe_json_array(db, split.protected_splits)
    safe_check = _safe_json_array(db, split.pool_policy, "check_splits")
    safe_reserve = _safe_json_array(db, split.pool_policy, "reserve_splits")
    clauses = [
        _has_value(db, safe_protected, entry_select),
        _has_value(db, safe_check, entry_select),
        _has_value(db, safe_reserve, entry_select),
    ]
    if include_literal_test:
        clauses.insert(0, entry_column == "test")
    return or_(*clauses)


def _mapped_input_matches(db: Session, payload, field, values: list[Any]):
    if all(isinstance(value, str) for value in values):
        return _json_member(db, payload, field, text=True).in_(_array_values(db, values))

    candidates = literal(values, type_=JSONType())
    if db.get_bind().dialect.name == "postgresql":
        entries = func.jsonb_array_elements(candidates).table_valued("value")
        return _json_member(db, payload, field).in_(select(entries.c.value))

    entries = func.json_each(candidates).table_valued("value", "type")
    candidate = case(
        (entries.c.type.in_(("array", "object")), entries.c.value),
        else_=func.json_quote(entries.c.value),
    )
    actual = func.json_quote(_json_member(db, payload, field))
    left = func.json_tree(actual).table_valued("fullkey", "type", "atom")
    right = func.json_tree(candidate).table_valued("fullkey", "type", "atom")
    correlations = (models.DatasetItem, models.TrainingDatasetVersion, entries)
    left_nodes = select(left.c.fullkey, left.c.type, left.c.atom).correlate(*correlations)
    right_nodes = select(right.c.fullkey, right.c.type, right.c.atom).correlate(*correlations)
    # Object key order is immaterial; containers and array positions remain significant.
    path = literal("$.") + func.json_quote(field)
    return (
        select(1)
        .select_from(entries)
        .where(
            func.json_type(payload, path).is_not(None),
            ~left_nodes.except_(right_nodes).exists(),
            ~right_nodes.except_(left_nodes).exists(),
        )
        .correlate(models.DatasetItem, models.TrainingDatasetVersion)
        .exists()
    )


@dataclass
class HistoricalAssignment:
    item: models.DatasetItem
    version: SimpleNamespace
    provenance: dict
    assignment: str
    protected: bool
    input_field: str


def _normalize_mapped_inputs(
    mapped_inputs: tuple[str, list[Any]] | Sequence[tuple[str, list[Any]]] | None,
) -> list[tuple[str, list[Any]]]:
    if not mapped_inputs:
        return []
    if (
        isinstance(mapped_inputs, tuple)
        and len(mapped_inputs) == 2
        and isinstance(mapped_inputs[0], str)
    ):
        target, values = mapped_inputs
        return [(target, values)] if target and values else []
    return [(target, values) for target, values in mapped_inputs if target and values]


def historical_assignments(
    db: Session,
    project_id: int,
    task_version_id: int | None,
    *,
    protected_only: bool = False,
    training_only: bool = False,
    identity_ids: set[int] | None = None,
    identity_tokens: set[str] | None = None,
    mapped_inputs: tuple[str, list[Any]] | Sequence[tuple[str, list[Any]]] | None = None,
):
    """Project only each matched item's provenance; ownership remains server-verified.

    Identity predicates deliberately admit false positives, which callers check
    with their usual Python identity rules. This keeps article matching portable
    without transferring every historical payload and per-version provenance map.
    """
    normalized_mapped_inputs = _normalize_mapped_inputs(mapped_inputs)
    if (
        identity_ids is not None
        and identity_tokens is not None
        and not identity_ids
        and not identity_tokens
        and not normalized_mapped_inputs
    ):
        return

    split = models.SplitMap
    version = models.DatasetVersion
    item = models.DatasetItem
    owner = models.TrainingDatasetVersion
    owners = select(owner.id).where(owner.split_map_id == split.id).correlate(split)
    if task_version_id is not None:
        task_definition = select(models.TaskVersion.task_definition_id).where(
            models.TaskVersion.id == task_version_id,
            models.TaskVersion.project_id == project_id,
        ).scalar_subquery()
        task_versions = select(models.TaskVersion.id).where(
            models.TaskVersion.task_definition_id == task_definition,
            models.TaskVersion.project_id == project_id,
        )
        task_owners = owners.where(owner.task_version_id.in_(task_versions))
    trusted = (
        select(owner.id)
        .where(
            owner.project_id == project_id,
            owner.dataset_version_id == version.id,
            owner.preparation_manifest["kind"].as_string() == _PREPARATION_KIND,
        )
        .correlate(version)
        .exists()
    )
    prepared = and_(version.provenance["ingestion"].as_string() == _PREPARATION_KIND, trusted)
    provenance = type_coerce(
        _safe_json_object(db, version.provenance, "items", item.stable_key, guard=prepared),
        JSONType(),
    )
    safe_assignments = _safe_json_object(db, split.assignments)
    entries = _json_entries(db, safe_assignments)
    protected = _split_entry_is_protected(
        db,
        split,
        entry_column=entries.c.value,
        entry_select=select(entries.c.value).correlate(entries, split),
    )
    input_field = owner.preprocessing["input_field"].as_string() if training_only else literal(None)
    query = (
        db.query(
            item,
            version.dataset_id,
            version.provenance["ingestion"].as_string(),
            version.provenance["stable_key_field"].as_string(),
            provenance,
            entries.c.value,
            protected,
            input_field,
        )
        .select_from(split)
        .join(entries, true())
        .join(
            item,
            and_(
                item.dataset_version_id == split.dataset_version_id,
                item.stable_key == entries.c.key,
                item.project_id == project_id,
            ),
        )
        .join(
            version, and_(version.id == item.dataset_version_id, version.project_id == project_id)
        )
        .filter(split.project_id == project_id)
    )
    if training_only:
        query = query.join(
            owner,
            and_(
                owner.split_map_id == split.id,
                owner.dataset_version_id == version.id,
                owner.project_id == project_id,
            ),
        )
        if task_version_id is not None:
            query = query.filter(owner.task_version_id.in_(task_versions))
        query = query.filter(
            entries.c.value.in_(("train", "validation", "test", "working", "check", "reserve"))
        )
    elif task_version_id is not None:
        query = query.filter(or_(
            ~func.coalesce(prepared, False), ~owners.exists(), task_owners.exists(),
        ))
    if protected_only:
        query = query.filter(protected)

    if identity_ids is not None and identity_tokens is not None:
        predicates = []
        origin_predicates = []
        ids = (
            _cte_values(db, "identity_ids", sorted(str(value) for value in identity_ids))
            if identity_ids
            else None
        )
        tokens = (
            _cte_values(db, "identity_tokens", sorted(identity_tokens))
            if identity_tokens
            else None
        )
        if ids is not None:
            predicates.append(cast(item.id, String).in_(ids))
        if tokens is not None:
            dataset = cast(version.dataset_id, String)
            group = func.coalesce(item.group_key, item.stable_key)
            predicates.extend(
                [
                    (literal("content:") + item.content_hash).in_(tokens),
                    (literal("source:") + dataset + ":item:" + item.stable_key).in_(tokens),
                    (literal("source:") + dataset + ":group:" + group).in_(tokens),
                    (
                        literal("project:")
                        + cast(item.project_id, String)
                        + ":document:"
                        + cast(item.payload["document_id"].as_string(), String)
                    ).in_(tokens),
                    _has_value(db, _safe_json_array(db, provenance, "identity_tokens"), tokens),
                ]
            )
            for value in (
                item.payload["pmid"].as_string(),
                item.payload["metadata"]["pmid"].as_string(),
                item.payload["external_id"].as_string(),
            ):
                # Strip the same whitespace as Python str.strip(), including tabs.
                predicates.append(
                    (literal("pmid:") + func.trim(cast(value, String), _IDENTITY_WHITESPACE)).in_(
                        tokens
                    )
                )
            for value in (
                item.payload["doi"].as_string(),
                item.payload["metadata"]["doi"].as_string(),
            ):
                normalized_doi = func.lower(func.trim(cast(value, String), _IDENTITY_WHITESPACE))
                for prefix in (
                    "https://doi.org/",
                    "http://doi.org/",
                    "https://dx.doi.org/",
                    "http://dx.doi.org/",
                    "doi:",
                ):
                    normalized_doi = func.replace(normalized_doi, prefix, "")
                predicates.append(
                    (literal("doi:") + func.trim(normalized_doi, _IDENTITY_WHITESPACE)).in_(tokens)
                )

        # Older prepared records can keep identities only on their origins.
        origin_array = _safe_json_array(db, provenance, "origins")
        if db.get_bind().dialect.name == "postgresql":
            origins = func.jsonb_array_elements(origin_array).table_valued(
                "value", joins_implicitly=True
            )
            origin = _safe_json_object(db, type_coerce(origins.c.value, JSONType()))
            origin_filters = []
        else:
            origins = func.json_each(origin_array).table_valued(
                "value", "type", joins_implicitly=True
            )
            origin = type_coerce(
                case((origins.c.type == "object", origins.c.value), else_=literal("{}")),
                JSONType(),
            )
            origin_filters = [origins.c.type == "object"]
        if ids is not None:
            origin_ids = _json_member(db, origin, "dataset_item_id", text=True)
            origin_predicates.append(origin_ids.in_(ids))
        if tokens is not None:
            origin_key = (
                literal("source:")
                + _json_member(db, origin, "dataset_id", text=True)
                + ":item:"
                + _json_member(db, origin, "stable_key", text=True)
            )
            origin_predicates.extend(
                [
                    origin_key.in_(tokens),
                    _has_value(db, _safe_json_array(db, origin, "identity_tokens"), tokens),
                ]
            )
        if origin_predicates:
            predicates.append(
                select(1)
                .select_from(origins)
                .where(*origin_filters, or_(*origin_predicates))
                .correlate(item, version)
                .exists()
            )
        for target, values in normalized_mapped_inputs:
            # Legacy snapshots can retain the old input field alongside labels.
            # Checking both admits extra candidates; the Python check stays exact.
            predicates.extend(
                [
                    _mapped_input_matches(db, item.payload, target, values),
                    _mapped_input_matches(
                        db, item.payload, func.coalesce(input_field, "text"), values,
                    ),
                ]
            )
        if not predicates:
            return
        query = query.filter(or_(*predicates))

    for values in db.execute(query.statement):
        (
            row,
            dataset_id,
            ingestion,
            stable_key_field,
            metadata,
            assignment,
            is_protected,
            field,
        ) = values
        yield HistoricalAssignment(
            row,
            SimpleNamespace(
                id=row.dataset_version_id,
                project_id=project_id,
                dataset_id=dataset_id,
                provenance={"ingestion": ingestion, "stable_key_field": stable_key_field},
            ),
            metadata if isinstance(metadata, dict) else {},
            assignment,
            bool(is_protected),
            field or "text",
        )


def _sqlite_json_path(*keys):
    path = literal("$")
    for key in keys:
        path = path + literal(".") + func.json_quote(key)
    return path


def _pg_json_nav(root_col, *keys):
    guards = []
    cur = root_col
    for key in keys[:-1]:
        guards.append(func.jsonb_typeof(cur) == "object")
        k = literal(key, type_=String()) if isinstance(key, str) else key
        cur = cur.op("->", return_type=JSONType())(k)
    guards.append(func.jsonb_typeof(cur) == "object")
    last_k = literal(keys[-1], type_=String()) if isinstance(keys[-1], str) else keys[-1]
    leaf = cur.op("->", return_type=JSONType())(last_k)
    return guards, cur, last_k, leaf


def _json_key_not_null(db: Session, root_col, *keys):
    if db.get_bind().dialect.name == "postgresql":
        guards, _parent, _last_k, leaf = _pg_json_nav(root_col, *keys)
        return and_(*guards, leaf.is_not(None), func.jsonb_typeof(leaf) != "null")
    path = _sqlite_json_path(*keys)
    return and_(
        func.json_type(root_col, path).is_not(None),
        func.json_type(root_col, path) != "null",
    )


def _json_string_member(db: Session, root_col, *keys):
    if db.get_bind().dialect.name == "postgresql":
        guards, parent, last_k, leaf = _pg_json_nav(root_col, *keys)
        text_val = parent.op("->>", return_type=String())(last_k)
        return case(
            (and_(*guards, func.jsonb_typeof(leaf) == "string"), text_val),
            else_=literal(None, type_=String()),
        )
    path = _sqlite_json_path(*keys)
    return case(
        (
            func.json_type(root_col, path) == "text",
            cast(func.json_extract(root_col, path), String),
        ),
        else_=literal(None, type_=String()),
    )


def _json_int_or_str_member(db: Session, root_col, *keys):
    if db.get_bind().dialect.name == "postgresql":
        guards, parent, last_k, leaf = _pg_json_nav(root_col, *keys)
        text_val = parent.op("->>", return_type=String())(last_k)
        return case(
            (and_(*guards, func.jsonb_typeof(leaf).in_(("string", "number"))), text_val),
            else_=literal(None, type_=String()),
        )
    path = _sqlite_json_path(*keys)
    return case(
        (
            func.json_type(root_col, path).in_(("text", "integer")),
            cast(func.json_extract(root_col, path), String),
        ),
        else_=literal(None, type_=String()),
    )


def json_positive_int_str_member(db: Session, root_col, key: str):
    """Return the string form of a strictly positive JSON integer member, or NULL."""
    if db.get_bind().dialect.name == "postgresql":
        k = literal(key, type_=String())
        leaf = root_col.op("->", return_type=JSONType())(k)
        txt = root_col.op("->>", return_type=String())(k)
        return case(
            (
                and_(
                    func.jsonb_typeof(root_col) == "object",
                    func.jsonb_typeof(leaf) == "number",
                    txt.is_not(None),
                    txt != "",
                    txt != "0",
                    func.trim(txt, "0123456789") == "",
                ),
                txt,
            ),
            else_=literal(None, type_=String()),
        )
    path = _sqlite_json_path(key)
    txt = cast(func.json_extract(root_col, path), String)
    return case(
        (
            and_(
                func.json_type(root_col, path) == "integer",
                txt.is_not(None),
                txt != "",
                txt != "0",
                func.trim(txt, "0123456789") == "",
            ),
            txt,
        ),
        else_=literal(None, type_=String()),
    )


_json_positive_int_str_member = json_positive_int_str_member


def _normalize_pmid_token_sql(expr):
    trimmed = func.trim(expr, _IDENTITY_WHITESPACE)
    return case(
        (
            and_(
                trimmed.is_not(None),
                trimmed != "",
                func.trim(trimmed, "0123456789") == "",
            ),
            literal("pmid:") + trimmed,
        ),
        else_=literal(None, type_=String()),
    )


_DOI_PREFIXES = (
    "https://doi.org/",
    "http://doi.org/",
    "https://dx.doi.org/",
    "http://dx.doi.org/",
    "doi:",
)


def _normalize_doi_token_sql(expr):
    lower_trimmed = func.lower(func.trim(expr, _IDENTITY_WHITESPACE))
    stripped = case(
        *(
            (
                func.substr(lower_trimmed, 1, len(prefix)) == prefix,
                func.trim(func.substr(lower_trimmed, len(prefix) + 1), _IDENTITY_WHITESPACE),
            )
            for prefix in _DOI_PREFIXES
        ),
        else_=lower_trimmed,
    )
    return case(
        (and_(stripped.is_not(None), stripped != ""), literal("doi:") + stripped),
        else_=literal(None, type_=String()),
    )


def _provenance_token_predicates(db: Session, version, item, document_model, prepared, doc_tokens):
    def _token_match(col):
        return or_(*(col == token for token in doc_tokens))

    if db.get_bind().dialect.name == "postgresql":
        guards, _parent, _last_k, item_prov = _pg_json_nav(
            version.provenance, "items", item.stable_key
        )
        safe_item_prov = case(
            (and_(prepared, *guards, func.jsonb_typeof(item_prov) == "object"), item_prov),
            else_=literal({}, type_=JSONType()),
        )
        raw_prov_tokens = safe_item_prov.op("->", return_type=JSONType())(
            literal("identity_tokens", type_=String())
        )
        safe_prov_tokens = case(
            (func.jsonb_typeof(raw_prov_tokens) == "array", raw_prov_tokens),
            else_=literal([], type_=JSONType()),
        )
        prov_tokens = func.jsonb_array_elements_text(safe_prov_tokens).table_valued(
            "value", joins_implicitly=True
        )
        raw_origins = safe_item_prov.op("->", return_type=JSONType())(
            literal("origins", type_=String())
        )
        safe_origins = case(
            (func.jsonb_typeof(raw_origins) == "array", raw_origins),
            else_=literal([], type_=JSONType()),
        )
        origins = func.jsonb_array_elements(safe_origins).table_valued(
            "value", joins_implicitly=True
        )
        origin_obj = type_coerce(origins.c.value, JSONType())
        raw_origin_tokens = origin_obj.op("->", return_type=JSONType())(
            literal("identity_tokens", type_=String())
        )
        safe_origin_tokens = case(
            (
                and_(
                    func.jsonb_typeof(origin_obj) == "object",
                    func.jsonb_typeof(raw_origin_tokens) == "array",
                ),
                raw_origin_tokens,
            ),
            else_=literal([], type_=JSONType()),
        )
        origin_tokens = func.jsonb_array_elements_text(safe_origin_tokens).table_valued(
            "value", joins_implicitly=True
        )
        return [
            select(1)
            .select_from(prov_tokens)
            .where(_token_match(prov_tokens.c.value))
            .correlate(item, version, document_model)
            .exists(),
            select(1)
            .select_from(origins)
            .join(origin_tokens, true())
            .where(_token_match(origin_tokens.c.value))
            .correlate(item, version, document_model)
            .exists(),
        ]

    prov_tokens_path = _sqlite_json_path("items", item.stable_key, "identity_tokens")
    safe_prov_tokens = case(
        (
            and_(prepared, func.json_type(version.provenance, prov_tokens_path) == "array"),
            func.json_extract(version.provenance, prov_tokens_path),
        ),
        else_=literal("[]"),
    )
    prov_tokens = func.json_each(safe_prov_tokens).table_valued(
        "value", "type", joins_implicitly=True
    )
    origins_path = _sqlite_json_path("items", item.stable_key, "origins")
    safe_origins = case(
        (
            and_(prepared, func.json_type(version.provenance, origins_path) == "array"),
            func.json_extract(version.provenance, origins_path),
        ),
        else_=literal("[]"),
    )
    origins = func.json_each(safe_origins).table_valued(
        "value", "type", joins_implicitly=True
    )
    safe_origin_tokens = case(
        (
            and_(
                origins.c.type == "object",
                func.json_type(origins.c.value, '$."identity_tokens"') == "array",
            ),
            func.json_extract(origins.c.value, '$."identity_tokens"'),
        ),
        else_=literal("[]"),
    )
    origin_tokens = func.json_each(safe_origin_tokens).table_valued(
        "value", "type", joins_implicitly=True
    )
    return [
        select(1)
        .select_from(prov_tokens)
        .where(prov_tokens.c.type == "text", _token_match(prov_tokens.c.value))
        .correlate(item, version, document_model)
        .exists(),
        select(1)
        .select_from(origins)
        .join(origin_tokens, true())
        .where(origin_tokens.c.type == "text", _token_match(origin_tokens.c.value))
        .correlate(item, version, document_model)
        .exists(),
    ]


def workflow_protected_document_exists(db: Session, document_model):
    """Return a correlated EXISTS clause matching documents held out by workflow SplitMaps."""
    doc_id_token = (
        literal("project:")
        + cast(document_model.project_id, String)
        + ":document:"
        + cast(document_model.id, String)
    )
    doc_pmid_raw = case(
        (
            _json_key_not_null(db, document_model.metadata_, "pmid"),
            _json_int_or_str_member(db, document_model.metadata_, "pmid"),
        ),
        (
            document_model.source.in_(("pmc", "pubmed", "pubmed_abstract")),
            document_model.external_id,
        ),
        else_=literal(None, type_=String()),
    )
    doc_pmid_token = _normalize_pmid_token_sql(doc_pmid_raw)
    doc_doi_token = func.coalesce(
        _normalize_doi_token_sql(_json_string_member(db, document_model.metadata_, "doi")),
        case(
            (
                document_model.source == "doi",
                _normalize_doi_token_sql(document_model.external_id),
            ),
            else_=literal(None, type_=String()),
        ),
    )
    doc_tokens = (doc_id_token, doc_pmid_token, doc_doi_token)

    split = aliased(models.SplitMap)
    item = aliased(models.DatasetItem)
    version = aliased(models.DatasetVersion)
    owner = aliased(models.TrainingDatasetVersion)
    safe_assignments = _safe_json_object(db, split.assignments)
    entries = _json_entries(db, safe_assignments)
    is_protected_split = _split_entry_is_protected(
        db,
        split,
        entry_column=entries.c.value,
        entry_select=select(entries.c.value).correlate(entries, split),
        include_literal_test=True,
    )
    trusted = (
        select(owner.id)
        .where(
            owner.project_id == document_model.project_id,
            owner.dataset_version_id == version.id,
            owner.preparation_manifest["kind"].as_string() == _PREPARATION_KIND,
        )
        .correlate(version, document_model)
        .exists()
    )
    prepared = and_(version.provenance["ingestion"].as_string() == _PREPARATION_KIND, trusted)

    item_doc_id = _json_positive_int_str_member(db, item.payload, "document_id")
    item_pmid_raw = func.coalesce(
        func.nullif(_json_int_or_str_member(db, item.payload, "pmid"), ""),
        func.nullif(_json_int_or_str_member(db, item.payload, "metadata", "pmid"), ""),
        case(
            (
                and_(
                    or_(
                        ~_json_key_not_null(db, item.payload, "pmid"),
                        _json_string_member(db, item.payload, "pmid") == "",
                    ),
                    or_(
                        ~_json_key_not_null(db, item.payload, "metadata", "pmid"),
                        _json_string_member(db, item.payload, "metadata", "pmid") == "",
                    ),
                    _json_string_member(db, item.payload, "source").in_(
                        ("pmc", "pubmed", "pubmed_abstract")
                    ),
                ),
                _json_int_or_str_member(db, item.payload, "external_id"),
            ),
            else_=literal(None, type_=String()),
        ),
    )
    item_doi_raw = func.coalesce(
        func.nullif(_json_string_member(db, item.payload, "doi"), ""),
        func.nullif(_json_string_member(db, item.payload, "metadata", "doi"), ""),
    )
    match_predicates = [
        item_doc_id == cast(document_model.id, String),
        _normalize_pmid_token_sql(item_pmid_raw) == doc_pmid_token,
        _normalize_doi_token_sql(item_doi_raw) == doc_doi_token,
        *_provenance_token_predicates(db, version, item, document_model, prepared, doc_tokens),
    ]
    return (
        select(1)
        .select_from(split)
        .join(entries, true())
        .join(
            item,
            and_(
                item.dataset_version_id == split.dataset_version_id,
                item.stable_key == entries.c.key,
                item.project_id == document_model.project_id,
            ),
        )
        .join(
            version,
            and_(
                version.id == item.dataset_version_id,
                version.project_id == document_model.project_id,
            ),
        )
        .where(
            split.project_id == document_model.project_id,
            is_protected_split,
            or_(*match_predicates),
        )
        .correlate(document_model)
        .exists()
    )
