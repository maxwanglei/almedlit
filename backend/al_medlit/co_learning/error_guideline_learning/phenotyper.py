from collections.abc import Mapping
from typing import Any

from al_medlit.co_learning.error_guideline_learning.constants import ERROR_TYPES

_ONTOLOGY_ATTR_KEYS = frozenset(
    {
        "concept_id",
        "concept_ids",
        "ontology_id",
        "ontology_code",
        "cui",
        "umls_cui",
        "mesh_id",
        "snomed_id",
        "rxnorm_id",
        "normalized_concept",
        "normalization",
    }
)


def _cell_locator_coords(locator: object) -> tuple[str, int, int] | None:
    if not isinstance(locator, Mapping):
        return None
    table_id = locator.get("table_id")
    row_index = locator.get("row_index")
    col_index = locator.get("col_index")
    if (
        isinstance(table_id, str)
        and isinstance(row_index, int)
        and not isinstance(row_index, bool)
        and isinstance(col_index, int)
        and not isinstance(col_index, bool)
    ):
        return (table_id.strip(), row_index, col_index)
    return None


def infer_error_type_from_correction(
    *,
    original_span: str | None,
    corrected_span: str | None,
    original_label: str | None,
    corrected_label: str | None,
    evidence_changed: bool = False,
    ontology_changed: bool = False,
    original_offsets: tuple[int | None, int | None] | None = None,
    corrected_offsets: tuple[int | None, int | None] | None = None,
    original_type: str | None = None,
    corrected_type: str | None = None,
    original_relation_endpoints: tuple[int | None, int | None] | None = None,
    corrected_relation_endpoints: tuple[int | None, int | None] | None = None,
    original_attributes: Mapping[str, Any] | None = None,
    corrected_attributes: Mapping[str, Any] | None = None,
    original_present: bool | None = None,
    corrected_present: bool | None = None,
) -> str:
    """Rule-based first-pass error phenotyper.

    Compares evidence, ontology/concept attributes, annotation presence,
    annotation type, label, relation endpoints, character offsets/text span,
    table cell locators, and structured attributes.
    """

    if evidence_changed:
        return "evidence_error"

    orig_attrs = dict(original_attributes or {})
    corr_attrs = dict(corrected_attributes or {})
    has_original = (
        original_present
        if original_present is not None
        else any(
            value is not None
            for value in (
                original_span,
                original_label,
                original_type,
                original_offsets,
                original_relation_endpoints,
                original_attributes,
            )
        )
    )
    has_corrected = (
        corrected_present
        if corrected_present is not None
        else any(
            value is not None
            for value in (
                corrected_span,
                corrected_label,
                corrected_type,
                corrected_offsets,
                corrected_relation_endpoints,
                corrected_attributes,
            )
        )
    )

    if ontology_changed or (
        has_original
        and has_corrected
        and any(orig_attrs.get(key) != corr_attrs.get(key) for key in _ONTOLOGY_ATTR_KEYS)
    ):
        return "ontology_error"

    if has_original and not has_corrected:
        return "false_positive"
    if has_corrected and not has_original:
        return "missing_entity"

    if original_type and corrected_type and original_type != corrected_type:
        return "role_confusion"

    if original_label and corrected_label and original_label != corrected_label:
        return "label_confusion"

    if (
        original_relation_endpoints is not None
        and corrected_relation_endpoints is not None
        and original_relation_endpoints != corrected_relation_endpoints
    ):
        return "role_confusion"

    if (
        original_offsets is not None
        and corrected_offsets is not None
        and original_offsets != corrected_offsets
    ):
        return "boundary_error"

    if original_span and corrected_span and original_span != corrected_span:
        return "boundary_error"

    if original_present is None and corrected_present is None:
        if original_span and not corrected_span:
            return "false_positive"
        if corrected_span and not original_span:
            return "missing_entity"
    elif bool(original_span) != bool(corrected_span):
        return "boundary_error"

    if orig_attrs != corr_attrs:
        orig_loc = orig_attrs.get("cell_locator")
        corr_loc = corr_attrs.get("cell_locator")
        if orig_loc != corr_loc:
            if _cell_locator_coords(orig_loc) != _cell_locator_coords(corr_loc):
                return "boundary_error"
            return "role_confusion"
        return "role_confusion"

    return "guideline_ambiguity"


def describe_error_type(error_type: str) -> str:
    return ERROR_TYPES.get(error_type, "Unrecognized error phenotype.")
