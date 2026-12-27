# AL-MedLit External Plugin & Integration Guide

AL-MedLit keeps its core platform (`backend/al_medlit/`) strictly application-agnostic. Domain-specific extraction agents, ontology/concept normalizers, table parsers, and bespoke ranking heuristics live **outside** `backend/al_medlit/` and integrate through two stable boundaries:

1. **REST JSON Contracts** (`TaskVersion`, `FeedbackRun`, `FeedbackSet`, `Annotation`, `DocumentStructureRead`)
2. **Python Entry-Point Plugins** (`al_medlit.acquisition_plugins`)

---

## 1. Zero-Coupling REST Integration (`FeedbackRun` & `FeedbackSet`)

External pipelines (e.g., an LLM table/record extractor, dictionary/embedding ontology linker, or rule engine) do not need custom code inside `backend/al_medlit/` to participate in active-learning cycles or human review rounds:

1. **Define a Generic `TaskVersion`** (`POST /api/tasks` -> `POST /api/tasks/versions`):
   - `task_kind="structured_record"`:
     - Supports single-record dicts (`{"fields": {...}, "anchors": [...]}` or direct field dicts) and multi-record payloads (`{"records": [...]}` or `list[dict]` when `output_schema.type == "array"`).
     - `output_schema` may declare `required` field lists or a `fields` specification where each field declares `role: "value" | "condition" | "identifier"` and `required: bool`.
     - Optional `anchors` (`[{"kind": "table_cell", "locator": {"table_id": "t1", "row_index": 1, "col_index": 2}}]`) ground extracted values in structured tables or spans.
   - `task_kind="concept_linking"`:
     - Standardized output payload:
       ```json
       {
         "concept_ids": ["CHEBI:15365"],
         "mapping_relation": "exact",
         "selected_candidates": [{"concept_id": "CHEBI:15365", "score": 0.94}],
         "rationale": "Exact match to acetylsalicylic acid."
       }
       ```
     - `mapping_relation` supports `"exact"`, `"broader"`, `"narrower"`, `"unmapped_new_concept"`, and `"ambiguous"` (`concept_ids` may be empty only for `"unmapped_new_concept"` or `"ambiguous"`).

2. **Publish External Predictions & Candidate Signals** (`POST /api/feedback-runs` -> `POST /api/feedback-runs/sets`):
   - Register the external run (`producer_type` in `"external_llm"`, `"dictionary"`, `"rule"`, `"ensemble"`).
   - Upload `candidates` with `output` matching the `TaskVersion` contract and arbitrary acquisition signals in `explanation` (such as `uncertainty`, `embedding`, or `candidates: [{"concept_id": ..., "score": ..., "source_tier": ...}]`).

3. **Structured Tables & `table_cell` Annotations**:
   - Documents support `DocumentSection.kind = "table"` with structured grid metadata in `locator` (`{"table_id": str, "headers": [...], "rows": [...]}`).
   - Annotations support `annotation_type="table_cell"` via character offsets and/or `attributes.cell_locator` (`table_id`, `row_index`, `col_index`, optional `row_headers`, `col_headers`, `cell_role`), and can serve directly as `head_annotation_id` or `tail_annotation_id` in directed `relation` annotations.

---

## 2. Python Acquisition Plugins (`al_medlit.acquisition_plugins`)

When an external package wants to add custom `SignalProducerPlugin`, `AcquisitionUtilityPlugin`, `SamplingLawPlugin`, `CertificateEvaluatorPlugin`, or `OperatingModeDescriptor` implementations to AL-MedLit's selection engine:

### Implementing a Plugin

Implement a registrar callable `register_plugin(registries: AcquisitionRegistryBundle)` against `al_medlit.workflow.acquisition.contracts`. See [`examples/reference_concept_linker.py`](examples/reference_concept_linker.py) for a complete ~65-line example registering `"reference_concept_margin"` (`1.0 - (top1_score - top2_score)` over `explanation["candidates"]`).

### Packaging via `pyproject.toml` Entry Points

In your external package's `pyproject.toml`, declare an entry point under the `al_medlit.acquisition_plugins` group:

```toml
[project.entry-points."al_medlit.acquisition_plugins"]
my_concept_linker = "my_external_pkg.acquisition:register_plugin"
```

When installed into the Python environment, `load_external_acquisition_plugins()` discovers and registers the plugin idempotently, immediately enabling `strategy = "reference_concept_margin"` on `POST /api/selection-runs` without modifying AL-MedLit core code.
