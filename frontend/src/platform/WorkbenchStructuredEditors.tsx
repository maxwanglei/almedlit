import { NativeInput, NativeSelect } from "@/components/NativeField";
import { Plus, Trash2 } from "lucide-react";
import type React from "react";

import type { TaskVersion } from "./types";

export type StructuredFieldRole = "identifier" | "condition" | "value";

export interface StructuredFieldSpec {
  name: string;
  label: string;
  role: StructuredFieldRole;
  type: "string" | "number" | "integer" | "boolean";
  enumValues: string[] | null;
  required: boolean;
  nullable: boolean;
}

export type ConceptMappingRelation =
  | "exact"
  | "broader"
  | "narrower"
  | "unmapped_new_concept"
  | "ambiguous";

export interface ConceptCandidateOption {
  concept_id: string;
  display_name: string;
  source_tier: string | null;
  score: number | null;
}

export interface QuickTagOption {
  key: string;
  label: string;
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function humanizeKey(raw: string): string {
  const words = raw.trim().replace(/[_-]+/g, " ").split(/\s+/).filter(Boolean);
  if (!words.length) return raw;
  return words
    .map((word, index) =>
      index === 0 ? word.charAt(0).toUpperCase() + word.slice(1) : word,
    )
    .join(" ");
}

function resolvePrimitiveType(
  rawType: unknown,
): "string" | "number" | "integer" | "boolean" {
  const candidates = Array.isArray(rawType)
    ? rawType.filter((item): item is string => typeof item === "string" && item !== "null")
    : typeof rawType === "string"
      ? [rawType]
      : [];
  const primary = candidates[0] ?? "string";
  if (primary === "number" || primary === "integer" || primary === "boolean") {
    return primary;
  }
  return "string";
}

export function extractStructuredFields(
  outputSchema: Record<string, unknown>,
): StructuredFieldSpec[] {
  const itemSchema = isPlainRecord(outputSchema.items) ? outputSchema.items : null;
  const recordsProp =
    isPlainRecord(outputSchema.properties) &&
    isPlainRecord(outputSchema.properties.records) &&
    isPlainRecord(outputSchema.properties.records.items)
      ? outputSchema.properties.records.items
      : null;

  const schemaObj = itemSchema ?? recordsProp ?? outputSchema;
  const properties = isPlainRecord(schemaObj.properties) ? schemaObj.properties : {};
  const schemaRequired = new Set(
    Array.isArray(schemaObj.required)
      ? schemaObj.required.filter((item): item is string => typeof item === "string")
      : [],
  );

  const rawFields = outputSchema.fields;
  const entries: Array<[string, Record<string, unknown>]> = [];

  if (isPlainRecord(rawFields)) {
    for (const [fieldName, spec] of Object.entries(rawFields)) {
      if (fieldName.trim() && isPlainRecord(spec)) {
        entries.push([fieldName.trim(), spec]);
      }
    }
  } else if (Array.isArray(rawFields)) {
    for (const item of rawFields) {
      if (!isPlainRecord(item)) continue;
      const rawName =
        typeof item.name === "string"
          ? item.name
          : typeof item.key === "string"
            ? item.key
            : "";
      if (rawName.trim()) {
        entries.push([rawName.trim(), item]);
      }
    }
  } else if (Object.keys(properties).length > 0) {
    for (const [propName, propSpec] of Object.entries(properties)) {
      if (propName === "anchors" || propName === "records" || propName === "fields") {
        continue;
      }
      if (isPlainRecord(propSpec)) {
        entries.push([propName, propSpec]);
      }
    }
  }

  return entries.map(([name, spec]) => {
    const propSpec = isPlainRecord(properties[name]) ? properties[name] : {};
    const rawRole = spec.role ?? propSpec.role;
    const role: StructuredFieldRole =
      rawRole === "identifier" || rawRole === "condition" || rawRole === "value"
        ? rawRole
        : "value";
    const rawType = spec.type ?? propSpec.type;
    const nullable =
      Boolean(spec.nullable) ||
      (Array.isArray(rawType) && rawType.includes("null"));
    const rawEnum = spec.enum ?? propSpec.enum;
    const enumValues =
      Array.isArray(rawEnum) && rawEnum.every((item) => typeof item === "string")
        ? rawEnum
        : null;
    const required =
      typeof spec.required === "boolean"
        ? spec.required
        : schemaRequired.has(name);
    const label =
      typeof spec.label === "string" && spec.label.trim()
        ? spec.label.trim()
        : typeof propSpec.title === "string" && propSpec.title.trim()
          ? propSpec.title.trim()
          : humanizeKey(name);

    return {
      name,
      label,
      role,
      type: resolvePrimitiveType(rawType),
      enumValues,
      required,
      nullable,
    };
  });
}

export function hasStructuredFields(task: TaskVersion): boolean {
  return (
    task.task_kind === "structured_record" &&
    extractStructuredFields(task.output_schema).length > 0
  );
}

type StructuredShapeMode = "array" | "records_wrapper" | "single_or_records";

function detectStructuredShapeMode(
  outputSchema: Record<string, unknown>,
): StructuredShapeMode {
  const schemaType = outputSchema.type;
  if (schemaType === "array") return "array";
  const properties = isPlainRecord(outputSchema.properties)
    ? outputSchema.properties
    : {};
  const required = Array.isArray(outputSchema.required) ? outputSchema.required : [];
  if ("records" in properties || required.includes("records")) {
    return "records_wrapper";
  }
  if (Array.isArray(schemaType) && schemaType.includes("array")) {
    return "array";
  }
  return "single_or_records";
}

function emptyStructuredRow(fields: StructuredFieldSpec[]): Record<string, unknown> {
  const row: Record<string, unknown> = {};
  for (const field of fields) {
    row[field.name] = "";
  }
  return row;
}

function normalizeStructuredRows(
  rawValue: string,
  fields: StructuredFieldSpec[],
): Record<string, unknown>[] {
  if (!rawValue.trim()) {
    return [emptyStructuredRow(fields)];
  }
  try {
    const parsed: unknown = JSON.parse(rawValue);
    let rawRecords: unknown[] = [];
    if (Array.isArray(parsed)) {
      rawRecords = parsed;
    } else if (isPlainRecord(parsed)) {
      if (Array.isArray(parsed.records) && !fields.some((f) => f.name === "records")) {
        rawRecords = parsed.records;
      } else {
        rawRecords = [parsed];
      }
    }
    const rows = rawRecords
      .filter(isPlainRecord)
      .map((rec) => {
        const source =
          isPlainRecord(rec.fields) && !fields.some((f) => f.name === "fields")
            ? rec.fields
            : rec;
        const next: Record<string, unknown> = {};
        for (const field of fields) {
          const val = source[field.name];
          next[field.name] = val === undefined || val === null ? "" : String(val);
        }
        if (Array.isArray(rec.anchors)) {
          next.anchors = rec.anchors;
        }
        return next;
      });
    return rows.length > 0 ? rows : [emptyStructuredRow(fields)];
  } catch {
    return [emptyStructuredRow(fields)];
  }
}

export function formatStructuredEditorValue(
  task: TaskVersion,
  output: unknown,
): string {
  const fields = extractStructuredFields(task.output_schema);
  if (!fields.length) {
    return output === undefined || output === null ? "" : JSON.stringify(output, null, 2);
  }
  if (output === undefined || output === null) {
    return "";
  }
  return JSON.stringify(output, null, 2);
}

export function parseStructuredRecordOutput(
  task: TaskVersion,
  editorText: string,
): unknown {
  const fields = extractStructuredFields(task.output_schema);
  if (!fields.length) {
    try {
      return JSON.parse(editorText);
    } catch {
      throw new Error("The annotation must be valid JSON for this task.");
    }
  }

  const shapeMode = detectStructuredShapeMode(task.output_schema);
  let rows: Record<string, unknown>[];
  if (!editorText.trim()) {
    rows = [emptyStructuredRow(fields)];
  } else {
    let parsed: unknown;
    try {
      parsed = JSON.parse(editorText);
    } catch {
      throw new Error("The annotation must be valid JSON for this task.");
    }
    if (Array.isArray(parsed)) {
      if (parsed.length === 0 && (shapeMode === "array" || shapeMode === "records_wrapper")) {
        return shapeMode === "records_wrapper" ? { records: [] } : [];
      }
      rows = normalizeStructuredRows(editorText, fields);
    } else if (
      isPlainRecord(parsed) &&
      Array.isArray(parsed.records) &&
      parsed.records.length === 0 &&
      (shapeMode === "array" || shapeMode === "records_wrapper")
    ) {
      return shapeMode === "records_wrapper" ? { records: [] } : [];
    } else {
      rows = normalizeStructuredRows(editorText, fields);
    }
  }

  const builtRecords = rows.map((row, rowIndex) => {
    const prefix = rows.length > 1 ? `Record ${rowIndex + 1}: ` : "";
    const record: Record<string, unknown> = {};
    for (const field of fields) {
      const raw = row[field.name];
      const str = raw === undefined || raw === null ? "" : String(raw).trim();
      if (!str) {
        if (field.required && !field.nullable) {
          throw new Error(`${prefix}Enter a value for ${field.label}.`);
        }
        if (field.nullable) {
          record[field.name] = null;
        }
        continue;
      }
      if (field.type === "number" || field.type === "integer") {
        const numeric = Number(str);
        if (!Number.isFinite(numeric)) {
          throw new Error(`${prefix}Enter a valid number for ${field.label}.`);
        }
        if (field.type === "integer" && !Number.isInteger(numeric)) {
          throw new Error(`${prefix}Enter a whole number for ${field.label}.`);
        }
        record[field.name] = numeric;
      } else if (field.type === "boolean") {
        record[field.name] = str === "true";
      } else {
        record[field.name] = str;
      }
    }
    if (Array.isArray(row.anchors)) {
      record.anchors = row.anchors;
    }
    return record;
  });

  if (shapeMode === "array") {
    return builtRecords;
  }
  if (shapeMode === "records_wrapper") {
    return { records: builtRecords };
  }
  if (builtRecords.length === 1) {
    return builtRecords[0];
  }
  return { records: builtRecords };
}

export function StructuredRecordEditor({
  task,
  value,
  disabled,
  error,
  onChange,
}: {
  task: TaskVersion;
  value: string;
  disabled: boolean;
  error: string | null;
  onChange: (value: string) => void;
}): React.ReactElement {
  const fields = extractStructuredFields(task.output_schema);
  const shapeMode = detectStructuredShapeMode(task.output_schema);
  const allowMultiRecord =
    shapeMode === "array" ||
    shapeMode === "records_wrapper" ||
    task.output_schema.additionalProperties !== false;

  const isExplicitEmptyList = (() => {
    if (!value.trim()) return false;
    try {
      const parsed: unknown = JSON.parse(value);
      return (
        (Array.isArray(parsed) && parsed.length === 0) ||
        (isPlainRecord(parsed) &&
          Array.isArray(parsed.records) &&
          parsed.records.length === 0)
      );
    } catch {
      return false;
    }
  })();

  const rows = isExplicitEmptyList ? [] : normalizeStructuredRows(value, fields);

  const contextFields = fields.filter(
    (field) => field.role === "identifier" || field.role === "condition",
  );
  const valueFields = fields.filter((field) => field.role === "value");

  function commitRows(nextRows: Record<string, unknown>[]): void {
    if (shapeMode === "records_wrapper") {
      onChange(JSON.stringify({ records: nextRows }));
    } else if (shapeMode === "array" || nextRows.length !== 1) {
      onChange(JSON.stringify(nextRows));
    } else {
      onChange(JSON.stringify(nextRows[0]));
    }
  }

  function updateCell(rowIndex: number, fieldName: string, nextVal: string): void {
    const nextRows = rows.map((row, idx) =>
      idx === rowIndex ? { ...row, [fieldName]: nextVal } : row,
    );
    commitRows(nextRows);
  }

  function renderFieldControl(
    field: StructuredFieldSpec,
    row: Record<string, unknown>,
    rowIndex: number,
    isFirstInput: boolean,
  ): React.ReactElement {
    const cellVal =
      row[field.name] === undefined || row[field.name] === null
        ? ""
        : String(row[field.name]);
    const inputId = isFirstInput
      ? "round-annotation-input"
      : `structured-field-${rowIndex}-${field.name}`;
    const roleTag =
      field.role !== "value" ? ` (${field.role})` : "";
    const ariaLabel = `${field.label}${roleTag}`;

    if (field.enumValues && field.enumValues.length > 0) {
      return (
        <label key={field.name} className="platform-workbench-field">
          <span>
            {field.label}
            {field.required ? " *" : ""}
          </span>
          <NativeSelect
            id={inputId}
            aria-label={ariaLabel}
            disabled={disabled}
            value={cellVal}
            onChange={(event) => updateCell(rowIndex, field.name, event.target.value)}
          >
            <option value="">Select {field.label.toLowerCase()}</option>
            {field.enumValues.map((opt) => (
              <option key={opt} value={opt}>
                {opt}
              </option>
            ))}
          </NativeSelect>
        </label>
      );
    }

    if (field.type === "boolean") {
      return (
        <label key={field.name} className="platform-workbench-field">
          <span>
            {field.label}
            {field.required ? " *" : ""}
          </span>
          <NativeSelect
            id={inputId}
            aria-label={ariaLabel}
            disabled={disabled}
            value={cellVal}
            onChange={(event) => updateCell(rowIndex, field.name, event.target.value)}
          >
            <option value="">Select</option>
            <option value="true">True</option>
            <option value="false">False</option>
          </NativeSelect>
        </label>
      );
    }

    return (
      <label key={field.name} className="platform-workbench-field">
        <span>
          {field.label}
          {field.required ? " *" : ""}
        </span>
        <NativeInput
          id={inputId}
          aria-label={ariaLabel}
          type={field.type === "number" || field.type === "integer" ? "number" : "text"}
          step={field.type === "integer" ? "1" : field.type === "number" ? "any" : undefined}
          disabled={disabled}
          value={cellVal}
          onChange={(event) => updateCell(rowIndex, field.name, event.target.value)}
        />
      </label>
    );
  }

  let assignedPrimaryInput = false;

  return (
    <div
      className="platform-structured-editor"
      role="group"
      aria-label="Structured records"
      aria-describedby={error ? "round-annotation-error" : undefined}
    >
      {rows.length === 0 ? (
        <p className="platform-inline-empty">No records extracted for this source item.</p>
      ) : null}
      {rows.map((row, rowIndex) => (
        <fieldset
          key={`record-row-${rowIndex}`}
          className="platform-structured-record-card"
          disabled={disabled}
        >
          <legend>
            <span>Record {rowIndex + 1}</span>
            {allowMultiRecord &&
            (rows.length > 1 || shapeMode === "array" || shapeMode === "records_wrapper") ? (
              <button
                type="button"
                className="platform-text-action"
                disabled={disabled}
                aria-label={`Remove record ${rowIndex + 1}`}
                onClick={() => commitRows(rows.filter((_, idx) => idx !== rowIndex))}
              >
                <Trash2 size={14} aria-hidden="true" />
                Remove record
              </button>
            ) : null}
          </legend>

          {contextFields.length > 0 ? (
            <div className="platform-structured-role-group">
              <small className="platform-structured-role-heading">
                Identifier &amp; condition fields
              </small>
              <div className="platform-form-grid">
                {contextFields.map((field) => {
                  const first = !assignedPrimaryInput;
                  assignedPrimaryInput = true;
                  return renderFieldControl(field, row, rowIndex, first);
                })}
              </div>
            </div>
          ) : null}

          {valueFields.length > 0 ? (
            <div className="platform-structured-role-group">
              {contextFields.length > 0 ? (
                <small className="platform-structured-role-heading">Value fields</small>
              ) : null}
              <div className="platform-form-grid">
                {valueFields.map((field) => {
                  const first = !assignedPrimaryInput;
                  assignedPrimaryInput = true;
                  return renderFieldControl(field, row, rowIndex, first);
                })}
              </div>
            </div>
          ) : null}
        </fieldset>
      ))}

      {allowMultiRecord ? (
        <button
          type="button"
          className="platform-text-action"
          disabled={disabled}
          onClick={() => commitRows([...rows, emptyStructuredRow(fields)])}
        >
          <Plus size={15} aria-hidden="true" />
          Add record
        </button>
      ) : null}

      {error ? (
        <span id="round-annotation-error" className="platform-dialog-error" role="alert">
          {error}
        </span>
      ) : null}
    </div>
  );
}

interface ConceptLinkingDraftState {
  selectedIds: string[];
  customText: string;
  mappingRelation: ConceptMappingRelation;
}

const VALID_MAPPING_RELATIONS: readonly ConceptMappingRelation[] = [
  "exact",
  "broader",
  "narrower",
  "unmapped_new_concept",
  "ambiguous",
];

export function extractCandidateConcepts(
  payload: Record<string, unknown> | null | undefined,
): ConceptCandidateOption[] {
  if (!payload || !Array.isArray(payload.candidates)) return [];
  const options: ConceptCandidateOption[] = [];
  for (const entry of payload.candidates) {
    if (!isPlainRecord(entry)) continue;
    const rawId = entry.concept_id;
    if (typeof rawId !== "string" || !rawId.trim()) continue;
    const conceptId = rawId.trim();
    const displayName =
      typeof entry.preferred_name === "string" && entry.preferred_name.trim()
        ? entry.preferred_name.trim()
        : typeof entry.label === "string" && entry.label.trim()
          ? entry.label.trim()
          : typeof entry.name === "string" && entry.name.trim()
            ? entry.name.trim()
            : conceptId;
    const sourceTier =
      typeof entry.source_tier === "string" && entry.source_tier.trim()
        ? entry.source_tier.trim()
        : null;
    const score =
      typeof entry.score === "number" && Number.isFinite(entry.score)
        ? entry.score
        : null;
    options.push({
      concept_id: conceptId,
      display_name: displayName,
      source_tier: sourceTier,
      score,
    });
  }
  return options;
}

function parseConceptLinkingDraft(
  value: string,
  candidates: ConceptCandidateOption[],
): ConceptLinkingDraftState {
  const candidateIdSet = new Set(candidates.map((item) => item.concept_id));
  if (!value.trim()) {
    return { selectedIds: [], customText: "", mappingRelation: "exact" };
  }
  try {
    const parsed: unknown = JSON.parse(value);
    if (!isPlainRecord(parsed)) {
      return { selectedIds: [], customText: "", mappingRelation: "exact" };
    }
    const rawRelation = parsed.mapping_relation;
    const mappingRelation: ConceptMappingRelation =
      typeof rawRelation === "string" &&
      (VALID_MAPPING_RELATIONS as readonly string[]).includes(rawRelation)
        ? (rawRelation as ConceptMappingRelation)
        : "exact";

    if (typeof parsed._custom_text === "string" && Array.isArray(parsed._selected_ids)) {
      return {
        selectedIds: parsed._selected_ids.filter(
          (id): id is string => typeof id === "string" && Boolean(id.trim()),
        ),
        customText: parsed._custom_text,
        mappingRelation,
      };
    }

    const conceptIds = Array.isArray(parsed.concept_ids)
      ? parsed.concept_ids
          .filter((id): id is string => typeof id === "string")
          .map((id) => id.trim())
          .filter(Boolean)
      : [];
    const selectedIds = conceptIds.filter((id) => candidateIdSet.has(id));
    const customIds = conceptIds.filter((id) => !candidateIdSet.has(id));
    return {
      selectedIds,
      customText: customIds.join(", "),
      mappingRelation,
    };
  } catch {
    return { selectedIds: [], customText: "", mappingRelation: "exact" };
  }
}

function serializeConceptLinkingDraft(draft: ConceptLinkingDraftState): string {
  const customIds = draft.customText
    .split(",")
    .map((id) => id.trim())
    .filter(Boolean);
  const conceptIds =
    draft.mappingRelation === "unmapped_new_concept"
      ? []
      : [...new Set([...draft.selectedIds, ...customIds])];
  return JSON.stringify({
    concept_ids: conceptIds,
    mapping_relation: draft.mappingRelation,
    _selected_ids: draft.selectedIds,
    _custom_text: draft.customText,
  });
}

export function parseConceptLinkingOutput(
  value: string,
  candidates: ConceptCandidateOption[],
): { concept_ids: string[]; mapping_relation: ConceptMappingRelation } {
  const draft = parseConceptLinkingDraft(value, candidates);
  if (draft.mappingRelation === "unmapped_new_concept") {
    return {
      concept_ids: [],
      mapping_relation: "unmapped_new_concept",
    };
  }
  const customIds = draft.customText
    .split(",")
    .map((id) => id.trim())
    .filter(Boolean);
  const merged = [...new Set([...draft.selectedIds, ...customIds])];
  if (
    ["exact", "broader", "narrower"].includes(draft.mappingRelation) &&
    merged.length === 0
  ) {
    throw new Error("Select at least one candidate concept or enter a custom concept ID.");
  }
  return {
    concept_ids: merged,
    mapping_relation: draft.mappingRelation,
  };
}

export function ConceptLinkingEditor({
  value,
  payload,
  disabled,
  error,
  onChange,
}: {
  value: string;
  payload: Record<string, unknown> | null | undefined;
  disabled: boolean;
  error: string | null;
  onChange: (value: string) => void;
}): React.ReactElement {
  const candidates = extractCandidateConcepts(payload);
  const draft = parseConceptLinkingDraft(value, candidates);
  const isUnmapped = draft.mappingRelation === "unmapped_new_concept";

  function updateDraft(patch: Partial<ConceptLinkingDraftState>): void {
    const next: ConceptLinkingDraftState = {
      ...draft,
      ...patch,
    };
    if (next.mappingRelation === "unmapped_new_concept") {
      next.selectedIds = [];
      next.customText = "";
    }
    onChange(serializeConceptLinkingDraft(next));
  }

  return (
    <div
      className="platform-concept-linking-editor"
      role="group"
      aria-label="Concept linking"
      aria-describedby={error ? "round-annotation-error" : undefined}
    >
      <label className="platform-workbench-field">
        <span>Mapping relation</span>
        <NativeSelect
          id="round-annotation-input"
          aria-label="Mapping relation"
          disabled={disabled}
          value={draft.mappingRelation}
          onChange={(event) =>
            updateDraft({
              mappingRelation: event.target.value as ConceptMappingRelation,
            })
          }
        >
          <option value="exact">Exact match</option>
          <option value="broader">Broader concept</option>
          <option value="narrower">Narrower concept</option>
          <option value="unmapped_new_concept">Unmapped / new concept</option>
          <option value="ambiguous">Ambiguous</option>
        </NativeSelect>
      </label>

      {candidates.length > 0 ? (
        <fieldset className="platform-candidate-concepts" disabled={disabled || isUnmapped}>
          <legend>Candidate concepts</legend>
          <ul className="platform-candidate-list">
            {candidates.map((candidate) => {
              const checked =
                !isUnmapped && draft.selectedIds.includes(candidate.concept_id);
              return (
                <li key={candidate.concept_id}>
                  <label className="platform-candidate-option">
                    <NativeInput
                      type="checkbox"
                      checked={checked}
                      disabled={disabled || isUnmapped}
                      onChange={(event) => {
                        const nextIds = event.target.checked
                          ? [...draft.selectedIds, candidate.concept_id]
                          : draft.selectedIds.filter((id) => id !== candidate.concept_id);
                        updateDraft({ selectedIds: nextIds });
                      }}
                    />
                    <span>
                      <strong>{candidate.concept_id}</strong>
                      {" — "}
                      <span>{candidate.display_name}</span>
                      {candidate.source_tier ? (
                        <small className="platform-strategy-badge">
                          {" "}
                          {candidate.source_tier}
                        </small>
                      ) : null}
                      {candidate.score !== null ? (
                        <small> · score {candidate.score.toFixed(2)}</small>
                      ) : null}
                    </span>
                  </label>
                </li>
              );
            })}
          </ul>
        </fieldset>
      ) : (
        <p className="platform-footnote">
          No pre-ranked candidate concepts in source payload. Enter a concept ID below.
        </p>
      )}

      <label className="platform-workbench-field">
        <span>Custom concept ID</span>
        <NativeInput
          aria-label="Custom concept ID"
          placeholder="e.g. MESH:D019210 or SNOMED:102730006"
          disabled={disabled || isUnmapped}
          value={isUnmapped ? "" : draft.customText}
          onChange={(event) => updateDraft({ customText: event.target.value })}
        />
      </label>

      {error ? (
        <span id="round-annotation-error" className="platform-dialog-error" role="alert">
          {error}
        </span>
      ) : null}
    </div>
  );
}

const STRUCTURED_ERROR_TYPES: readonly QuickTagOption[] = [
  { key: "missing_record", label: "Missing record" },
  { key: "detached_field", label: "Detached field" },
  { key: "dropped_shared_context", label: "Dropped shared context" },
  { key: "collapsed_record", label: "Collapsed record" },
  { key: "truncation", label: "Truncation" },
  { key: "wrong_value_or_unit", label: "Wrong value or unit" },
  { key: "wrong_entity_attachment", label: "Wrong entity attachment" },
  { key: "invented_record", label: "Invented record" },
  { key: "wrong_concept", label: "Wrong concept" },
  { key: "concept_too_general", label: "Concept too general" },
];

const CONCEPT_LINKING_ERROR_TYPES: readonly QuickTagOption[] = [
  { key: "wrong_concept", label: "Wrong concept" },
  { key: "concept_too_general", label: "Concept too general" },
  { key: "concept_too_narrow", label: "Concept too narrow" },
  { key: "missing_synonym", label: "Missing synonym" },
  { key: "out_of_ontology_new_concept", label: "Out-of-ontology new concept" },
];

const CLASSIC_ERROR_TYPES: readonly QuickTagOption[] = [
  { key: "label_confusion", label: "Label confusion" },
  { key: "boundary_error", label: "Boundary error" },
  { key: "missing_entity", label: "Missing entity" },
  { key: "false_positive", label: "False positive" },
  { key: "evidence_error", label: "Evidence error" },
  { key: "ontology_error", label: "Ontology error" },
  { key: "role_confusion", label: "Role confusion" },
  { key: "guideline_ambiguity", label: "Guideline ambiguity" },
];

const DEFAULT_ATTRIBUTIONS: readonly QuickTagOption[] = [
  { key: "unclear_guideline", label: "Unclear guideline" },
  { key: "unclear_source", label: "Unclear source" },
];

export function errorQuickTagOptionsForTask(task: TaskVersion): {
  errorTypes: readonly QuickTagOption[];
  attributions: readonly QuickTagOption[];
} {
  const customErrors = task.annotation_ui?.error_types;
  let errorTypes: readonly QuickTagOption[];
  if (Array.isArray(customErrors) && customErrors.length > 0) {
    const parsed: QuickTagOption[] = [];
    for (const item of customErrors) {
      if (typeof item === "string" && item.trim()) {
        parsed.push({ key: item.trim(), label: humanizeKey(item) });
      } else if (isPlainRecord(item) && typeof item.key === "string" && item.key.trim()) {
        parsed.push({
          key: item.key.trim(),
          label:
            typeof item.label === "string" && item.label.trim()
              ? item.label.trim()
              : humanizeKey(item.key),
        });
      }
    }
    errorTypes = parsed.length > 0 ? parsed : CLASSIC_ERROR_TYPES;
  } else if (task.task_kind === "structured_record") {
    errorTypes = STRUCTURED_ERROR_TYPES;
  } else if (task.task_kind === "concept_linking") {
    errorTypes = CONCEPT_LINKING_ERROR_TYPES;
  } else {
    errorTypes = CLASSIC_ERROR_TYPES;
  }

  const customStages = task.annotation_ui?.stages;
  const stageTags: QuickTagOption[] = [];
  if (Array.isArray(customStages)) {
    for (const item of customStages) {
      if (isPlainRecord(item) && typeof item.key === "string" && item.key.trim()) {
        stageTags.push({
          key: item.key.trim(),
          label:
            typeof item.label === "string" && item.label.trim()
              ? item.label.trim()
              : humanizeKey(item.key),
        });
      }
    }
  }

  return {
    errorTypes,
    attributions: [...stageTags, ...DEFAULT_ATTRIBUTIONS],
  };
}

export function ErrorQuickTags({
  task,
  selectedErrorTypes,
  selectedAttribution,
  disabled,
  onToggleErrorType,
  onSelectAttribution,
}: {
  task: TaskVersion;
  selectedErrorTypes: string[];
  selectedAttribution: string | null;
  disabled: boolean;
  onToggleErrorType: (key: string) => void;
  onSelectAttribution: (key: string | null) => void;
}): React.ReactElement {
  const { errorTypes, attributions } = errorQuickTagOptionsForTask(task);

  return (
    <div
      className="platform-error-quick-tags"
      role="group"
      aria-label="Error quick-tags"
    >
      <div>
        <small>Error type (optional)</small>
        <div className="platform-quick-tag-row">
          {errorTypes.map((option) => {
            const active = selectedErrorTypes.includes(option.key);
            return (
              <button
                key={option.key}
                type="button"
                className="platform-quick-tag"
                aria-pressed={active}
                disabled={disabled}
                onClick={() => onToggleErrorType(option.key)}
              >
                {option.label}
              </button>
            );
          })}
        </div>
      </div>

      <div>
        <small>Causal stage or source attribution (optional)</small>
        <div className="platform-quick-tag-row">
          {attributions.map((option) => {
            const active = selectedAttribution === option.key;
            return (
              <button
                key={option.key}
                type="button"
                className="platform-quick-tag"
                aria-pressed={active}
                disabled={disabled}
                onClick={() =>
                  onSelectAttribution(active ? null : option.key)
                }
              >
                {option.label}
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}
