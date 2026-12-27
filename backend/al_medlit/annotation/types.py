"""Registry of supported annotation structures."""

from dataclasses import dataclass
from typing import Literal

AnnotationType = Literal[
    "entity",
    "relation",
    "doc_label",
    "sentence_label",
    "passage_label",
    "evidence_block",
    "table_cell",
]

_TABLE_CELL_ROLES = {"data", "row_header", "col_header", "caption", "footnote"}

AnnotationSource = Literal["human", "model", "llm"]

AnnotationStatus = Literal["draft", "accepted", "rejected", "gold"]

CorrectionSource = Literal["human", "adjudication", "model"]

CorrectionSeverity = Literal["low", "medium", "high", "critical"]


@dataclass(frozen=True)
class AnnotationTypeSpec:
    name: AnnotationType
    requires_span: bool
    requires_head_tail: bool
    description: str
    selection_mode: str = "none"
    renderer_key: str = "legacy"
    relation_endpoint_allowed: bool = False
    handler_key: str = "generic"


REGISTRY: dict[str, AnnotationTypeSpec] = {
    "entity": AnnotationTypeSpec(
        name="entity",
        requires_span=True,
        requires_head_tail=False,
        description="Free-form character span with a single label.",
        selection_mode="character_span",
        relation_endpoint_allowed=True,
    ),
    "relation": AnnotationTypeSpec(
        name="relation",
        requires_span=False,
        requires_head_tail=True,
        description="Directed link from a head annotation to a tail annotation.",
        selection_mode="relation",
    ),
    "doc_label": AnnotationTypeSpec(
        name="doc_label",
        requires_span=False,
        requires_head_tail=False,
        description="A label on the whole document.",
    ),
    "sentence_label": AnnotationTypeSpec(
        name="sentence_label",
        requires_span=True,
        requires_head_tail=False,
        description="A label on a sentence span.",
        selection_mode="character_span",
        relation_endpoint_allowed=True,
    ),
    "passage_label": AnnotationTypeSpec(
        name="passage_label",
        requires_span=True,
        requires_head_tail=False,
        description="A label on an arbitrary multi-sentence span.",
        selection_mode="character_span",
        relation_endpoint_allowed=True,
    ),
    "evidence_block": AnnotationTypeSpec(
        name="evidence_block",
        requires_span=False,
        requires_head_tail=False,
        description="A target-conditioned, sentence-aligned evidence block.",
        selection_mode="sentence_range",
        renderer_key="evidence_block_v1",
        relation_endpoint_allowed=False,
        handler_key="evidence_block_v1",
    ),
    "table_cell": AnnotationTypeSpec(
        name="table_cell",
        requires_span=False,
        requires_head_tail=False,
        description="Structured table cell or header anchor with optional character offsets.",
        selection_mode="table_cell",
        relation_endpoint_allowed=True,
    ),
}


class AnnotationValidationError(ValueError):
    pass


def _is_non_bool_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_table_cell_locator(locator: object) -> None:
    if not isinstance(locator, dict):
        raise AnnotationValidationError("table_cell attributes.cell_locator must be an object")
    table_id = locator.get("table_id")
    if not isinstance(table_id, str) or not table_id.strip():
        raise AnnotationValidationError(
            "table_cell cell_locator.table_id must be a non-empty string"
        )
    row_index = locator.get("row_index")
    col_index = locator.get("col_index")
    if not _is_non_bool_int(row_index) or int(row_index) < 0:
        raise AnnotationValidationError(
            "table_cell cell_locator.row_index must be a non-negative integer"
        )
    if not _is_non_bool_int(col_index) or int(col_index) < 0:
        raise AnnotationValidationError(
            "table_cell cell_locator.col_index must be a non-negative integer"
        )
    for header_key in ("row_headers", "col_headers"):
        if header_key in locator:
            headers = locator[header_key]
            if not isinstance(headers, list) or any(not isinstance(h, str) for h in headers):
                raise AnnotationValidationError(
                    f"table_cell cell_locator.{header_key} must be a list of strings"
                )
    if "cell_role" in locator:
        cell_role = locator["cell_role"]
        if not isinstance(cell_role, str) or cell_role not in _TABLE_CELL_ROLES:
            raise AnnotationValidationError(
                f"table_cell cell_locator.cell_role must be one of {sorted(_TABLE_CELL_ROLES)}"
            )


def validate_create(values: dict) -> None:
    annotation_type = values.get("annotation_type")
    spec = REGISTRY.get(annotation_type)
    if spec is None:
        raise AnnotationValidationError(
            f"Unknown annotation_type '{annotation_type}'. Known: {sorted(REGISTRY)}"
        )

    start_offset = values.get("start_offset")
    end_offset = values.get("end_offset")
    if spec.requires_span and (start_offset is None or end_offset is None):
        raise AnnotationValidationError(
            f"{spec.name} requires start_offset and end_offset"
        )

    if annotation_type == "table_cell":
        has_valid_span = False
        if start_offset is not None or end_offset is not None:
            if (
                not _is_non_bool_int(start_offset)
                or not _is_non_bool_int(end_offset)
                or int(start_offset) < 0
                or int(start_offset) >= int(end_offset)
            ):
                raise AnnotationValidationError(
                    "table_cell start_offset and end_offset must define a valid non-negative span"
                )
            has_valid_span = True

        attributes = values.get("attributes")
        if attributes is not None and not isinstance(attributes, dict):
            raise AnnotationValidationError("table_cell attributes must be an object")

        has_valid_locator = False
        if isinstance(attributes, dict) and "cell_locator" in attributes:
            _validate_table_cell_locator(attributes["cell_locator"])
            has_valid_locator = True

        if not has_valid_span and not has_valid_locator:
            raise AnnotationValidationError(
                "table_cell requires valid (start_offset, end_offset) or attributes.cell_locator"
            )

    head_annotation_id = values.get("head_annotation_id")
    tail_annotation_id = values.get("tail_annotation_id")
    if spec.requires_head_tail:
        if head_annotation_id is None or tail_annotation_id is None:
            raise AnnotationValidationError(
                f"{spec.name} requires head_annotation_id and tail_annotation_id"
            )
    elif head_annotation_id is not None or tail_annotation_id is not None:
        raise AnnotationValidationError(
            f"{spec.name} must not set head_annotation_id or tail_annotation_id"
        )
