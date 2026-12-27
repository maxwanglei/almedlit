"""Turn raw annotations into the aligned rating matrix the metrics consume.

The output is intentionally framework-free so it can be unit-tested with simple
objects: any object exposing ``annotator_id``, ``document_id``, ``start_offset``,
``end_offset``, and ``label`` attributes works. Relations additionally expose
``annotation_type``, ``head``, and ``tail``, with span attributes on both endpoints.
"""

from collections.abc import Mapping

NONE_LABEL = "__none__"
MULTI_LABEL_PREFIX = "__multi_label__:"

type SpanKey = tuple[int, int | None, int | None]
type TableCellKey = tuple[int, str, str, int, int]
type AnchorKey = SpanKey | TableCellKey
type RelationKey = tuple[str, AnchorKey, AnchorKey]
type ItemKey = AnchorKey | RelationKey


def item_document_id(key: ItemKey) -> int:
    """Return the document id associated with an aligned item key."""
    if key[0] == "relation":
        return key[1][0]
    return key[0]


def _rating_label(labels: set[str]) -> str:
    if len(labels) == 1:
        return next(iter(labels))
    return f"{MULTI_LABEL_PREFIX}{'|'.join(sorted(labels))}"


def _is_non_bool_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _has_valid_span(start: object, end: object) -> bool:
    return (
        _is_non_bool_int(start)
        and _is_non_bool_int(end)
        and int(start) >= 0
        and int(end) > int(start)
    )


def _anchor_key(annotation, *, require_comparable_endpoint: bool = False) -> AnchorKey:
    if getattr(annotation, "annotation_type", None) == "table_cell":
        start = getattr(annotation, "start_offset", None)
        end = getattr(annotation, "end_offset", None)
        if _has_valid_span(start, end):
            return (annotation.document_id, int(start), int(end))
        attributes = getattr(annotation, "attributes", None)
        locator = attributes.get("cell_locator") if isinstance(attributes, dict) else None
        if isinstance(locator, dict):
            table_id = locator.get("table_id")
            row_index = locator.get("row_index")
            col_index = locator.get("col_index")
            if (
                isinstance(table_id, str)
                and bool(table_id.strip())
                and _is_non_bool_int(row_index)
                and int(row_index) >= 0
                and _is_non_bool_int(col_index)
                and int(col_index) >= 0
            ):
                return (
                    annotation.document_id,
                    "table_cell",
                    table_id.strip(),
                    int(row_index),
                    int(col_index),
                )
        raise ValueError(
            "IAA requires each table_cell or relation endpoint to have a valid "
            "cell_locator or span in the same document"
        )

    start = getattr(annotation, "start_offset", None)
    end = getattr(annotation, "end_offset", None)
    if require_comparable_endpoint and not _has_valid_span(start, end):
        raise ValueError(
            "IAA requires each relation endpoint to have a valid span in the same document"
        )
    return (annotation.document_id, start, end)


def _item_key(annotation) -> ItemKey:
    if getattr(annotation, "annotation_type", None) != "relation":
        return _anchor_key(annotation)

    endpoints: list[AnchorKey] = []
    for side in ("head", "tail"):
        endpoint = getattr(annotation, side, None)
        if endpoint is None:
            raise ValueError("IAA requires each relation endpoint to have a valid span")
        if endpoint.document_id != annotation.document_id:
            raise ValueError(
                "IAA requires each relation endpoint to have a valid span in the same document"
            )
        endpoints.append(_anchor_key(endpoint, require_comparable_endpoint=True))
    return ("relation", endpoints[0], endpoints[1])


def build_rating_matrix(
    annotations,
    *,
    submitted_annotators=(),
    rated_documents: Mapping[str, set[int]] | None = None,
):
    """Build the aligned rating matrix for one annotation type in one scope.

    Returns a tuple ``(annotators, items, spans_by_annotator)`` where:

    - ``annotators`` is the sorted list of distinct non-empty annotator ids.
    - ``items`` is a list of dicts, one per document/span or directed relation
      endpoint pair, mapping each annotator who rated that item's document to
      its label or ``NONE_LABEL``. When ``rated_documents`` is provided, only
      items whose document was rated by at least two annotators are emitted.
    - ``spans_by_annotator`` maps annotator id to the set of item keys it marked
      within its rated documents.

    Relation endpoints align by document and offsets rather than annotation ids.
    Raises ``ValueError`` if a relation endpoint cannot identify a valid span.
    """
    if rated_documents is None:
        annotators = sorted(
            {annotation.annotator_id for annotation in annotations if annotation.annotator_id}
            | set(submitted_annotators)
        )
        by_item: dict[ItemKey, dict[str, set[str]]] = {}
        spans_by_annotator: dict[str, set[ItemKey]] = {
            annotator: set() for annotator in annotators
        }

        for annotation in annotations:
            annotator = annotation.annotator_id
            if not annotator:
                continue

            key = _item_key(annotation)
            slot = by_item.setdefault(key, {})
            slot.setdefault(annotator, set()).add(annotation.label)
            spans_by_annotator[annotator].add(key)

        items = [
            {
                annotator: _rating_label(slot[annotator])
                if annotator in slot
                else NONE_LABEL
                for annotator in annotators
            }
            for slot in by_item.values()
        ]
        return annotators, items, spans_by_annotator

    annotators = sorted(
        annotator for annotator, docs in rated_documents.items() if annotator and docs
    )
    rated_docs_by_annotator = {
        annotator: set(rated_documents[annotator]) for annotator in annotators
    }
    raters_by_document: dict[int, list[str]] = {}
    for annotator in annotators:
        for doc_id in rated_docs_by_annotator[annotator]:
            raters_by_document.setdefault(doc_id, []).append(annotator)

    by_item = {}
    spans_by_annotator = {annotator: set() for annotator in annotators}

    for annotation in annotations:
        annotator = annotation.annotator_id
        if not annotator:
            continue
        allowed_docs = rated_docs_by_annotator.get(annotator)
        if not allowed_docs or annotation.document_id not in allowed_docs:
            continue

        key = _item_key(annotation)
        slot = by_item.setdefault(key, {})
        slot.setdefault(annotator, set()).add(annotation.label)
        spans_by_annotator[annotator].add(key)

    items = []
    for key, slot in by_item.items():
        doc_raters = raters_by_document.get(item_document_id(key), ())
        if len(doc_raters) < 2:
            continue
        items.append(
            {
                annotator: _rating_label(slot[annotator])
                if annotator in slot
                else NONE_LABEL
                for annotator in doc_raters
            }
        )
    return annotators, items, spans_by_annotator
