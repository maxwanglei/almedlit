import pytest

from al_medlit.annotation import types


def _payload(**overrides):
    base = {
        "annotation_type": "entity",
        "start_offset": 0,
        "end_offset": 5,
        "head_annotation_id": None,
        "tail_annotation_id": None,
    }
    base.update(overrides)
    return base


def test_entity_requires_span():
    with pytest.raises(types.AnnotationValidationError):
        types.validate_create(_payload(start_offset=None, end_offset=None))


def test_relation_requires_head_tail():
    with pytest.raises(types.AnnotationValidationError):
        types.validate_create(_payload(annotation_type="relation"))

    types.validate_create(
        _payload(
            annotation_type="relation",
            head_annotation_id=1,
            tail_annotation_id=2,
        )
    )


def test_unknown_type_rejected():
    with pytest.raises(types.AnnotationValidationError):
        types.validate_create(_payload(annotation_type="frobnicate"))


def test_doc_label_needs_no_span():
    types.validate_create(
        _payload(
            annotation_type="doc_label",
            start_offset=None,
            end_offset=None,
        )
    )


def test_non_relation_type_rejects_head_or_tail():
    with pytest.raises(types.AnnotationValidationError, match="must not set"):
        types.validate_create(_payload(head_annotation_id=1))

    with pytest.raises(types.AnnotationValidationError, match="must not set"):
        types.validate_create(_payload(tail_annotation_id=1))


def test_evidence_block_advertises_sentence_id_selection_without_character_span():
    spec = types.REGISTRY["evidence_block"]

    assert spec.requires_span is False
    assert spec.selection_mode == "sentence_range"
    assert spec.renderer_key == "evidence_block_v1"
    assert spec.relation_endpoint_allowed is False


def test_table_cell_registry_spec_allows_relation_endpoints():
    spec = types.REGISTRY["table_cell"]

    assert spec.name == "table_cell"
    assert spec.requires_span is False
    assert spec.requires_head_tail is False
    assert spec.selection_mode == "table_cell"
    assert spec.relation_endpoint_allowed is True


def test_table_cell_accepts_offsets_or_structured_cell_locator_or_both():
    # Valid character offsets only
    types.validate_create(
        _payload(
            annotation_type="table_cell",
            start_offset=10,
            end_offset=20,
            attributes={},
        )
    )

    # Valid cell_locator only (no character offsets)
    types.validate_create(
        _payload(
            annotation_type="table_cell",
            start_offset=None,
            end_offset=None,
            attributes={
                "cell_locator": {
                    "table_id": "tbl_1",
                    "row_index": 0,
                    "col_index": 2,
                    "row_headers": ["Aspirin"],
                    "col_headers": ["Assay", "IC50 (nM)"],
                    "cell_role": "data",
                }
            },
        )
    )

    # Both offsets and cell_locator
    types.validate_create(
        _payload(
            annotation_type="table_cell",
            start_offset=0,
            end_offset=5,
            attributes={
                "cell_locator": {
                    "table_id": "tbl_1",
                    "row_index": 0,
                    "col_index": 0,
                    "cell_role": "col_header",
                }
            },
        )
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"start_offset": None, "end_offset": None, "attributes": {}},
        {"start_offset": 0, "end_offset": None, "attributes": {}},
        {"start_offset": -1, "end_offset": 4, "attributes": {}},
        {"start_offset": 5, "end_offset": 5, "attributes": {}},
        {
            "start_offset": None,
            "end_offset": None,
            "attributes": {"cell_locator": {"table_id": "", "row_index": 0, "col_index": 0}},
        },
        {
            "start_offset": None,
            "end_offset": None,
            "attributes": {"cell_locator": {"table_id": "t1", "row_index": -1, "col_index": 0}},
        },
        {
            "start_offset": None,
            "end_offset": None,
            "attributes": {"cell_locator": {"table_id": "t1", "row_index": 0, "col_index": -2}},
        },
        {
            "start_offset": 0,
            "end_offset": 5,
            "attributes": {"cell_locator": {"table_id": "t1", "row_index": -1, "col_index": 0}},
        },
        {
            "start_offset": None,
            "end_offset": None,
            "attributes": {"cell_locator": {"table_id": "t1", "row_index": True, "col_index": 0}},
        },
        {
            "start_offset": None,
            "end_offset": None,
            "attributes": {
                "cell_locator": {
                    "table_id": "t1",
                    "row_index": 0,
                    "col_index": 0,
                    "cell_role": "invalid_role",
                }
            },
        },
        {
            "start_offset": None,
            "end_offset": None,
            "attributes": {
                "cell_locator": {
                    "table_id": "t1",
                    "row_index": 0,
                    "col_index": 0,
                    "row_headers": [123],
                }
            },
        },
    ],
)
def test_table_cell_rejects_missing_or_invalid_locator_and_offsets(overrides):
    with pytest.raises(types.AnnotationValidationError):
        types.validate_create(_payload(annotation_type="table_cell", **overrides))
