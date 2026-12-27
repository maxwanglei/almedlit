// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { afterEach, describe, expect, it } from "vitest";

import {
  ConceptLinkingEditor,
  StructuredRecordEditor,
  extractCandidateConcepts,
  formatStructuredEditorValue,
  parseConceptLinkingOutput,
  parseStructuredRecordOutput,
} from "./WorkbenchStructuredEditors";
import type { TaskVersion } from "./types";

afterEach(() => {
  cleanup();
});

function makeStructuredTask(outputSchema: Record<string, unknown>): TaskVersion {
  return {
    id: 1,
    project_id: 7,
    task_definition_id: 1,
    version_number: 1,
    task_kind: "structured_record",
    input_schema: { type: "object", properties: { text: { type: "string" } } },
    output_schema: outputSchema,
    label_rules: {},
    annotation_ui: {},
    metrics: [],
    trainer_compatibility: [],
    content_hash: "0".repeat(64),
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
  };
}

const ALL_TYPES_SCHEMA: Record<string, unknown> = {
  type: "object",
  required: ["compound", "status", "dose", "count", "active"],
  properties: {
    compound: { type: "string", role: "identifier" },
    note: { type: "string", role: "condition" },
    nullable_note: { type: ["string", "null"], role: "condition" },
    nullable_opt: { type: ["number", "null"], role: "condition" },
    optional_text: { type: "string", role: "condition" },
    status: { type: "string", enum: ["ok", "flagged", "excluded"], role: "condition" },
    dose: { type: "number", role: "value" },
    count: { type: "integer", role: "value" },
    active: { type: "boolean", role: "value" },
  },
};

function StructuredHarness({
  task,
  initialOutput,
}: {
  task: TaskVersion;
  initialOutput: unknown;
}) {
  const [val, setVal] = useState<string>(() => formatStructuredEditorValue(task, initialOutput));
  return (
    <div>
      <StructuredRecordEditor
        task={task}
        value={val}
        disabled={false}
        error={null}
        onChange={setVal}
      />
      <output data-testid="editor-raw">{val}</output>
    </div>
  );
}

function ConceptHarness({
  initialOutput,
  payload,
}: {
  initialOutput: unknown;
  payload: Record<string, unknown>;
}) {
  const [val, setVal] = useState<string>(() => JSON.stringify(initialOutput, null, 2));
  return (
    <div>
      <ConceptLinkingEditor
        value={val}
        payload={payload}
        disabled={false}
        error={null}
        onChange={setVal}
      />
      <output data-testid="concept-raw">{val}</output>
    </div>
  );
}

describe("StructuredRecordEditor data preservation", () => {
  it("preserves every field type, edge value, key presence, and unknown per-record keys on load-then-save", () => {
    const task = makeStructuredTask(ALL_TYPES_SCHEMA);
    const original = {
      compound: "  CMPD-01  ",
      note: "",
      nullable_note: null,
      // nullable_opt omitted intentionally -> must NOT become null
      // optional_text omitted intentionally -> must stay omitted
      status: "ok",
      dose: -3.25,
      count: 0,
      active: false,
      anchors: [{ kind: "table_cell", locator: { table_id: "t1", row: 2, col: 1 } }],
      unknown_scalar: "keep-me",
      unknown_nested: { tags: ["a", "b"], score: 0.91 },
    };

    const formatted = formatStructuredEditorValue(task, original);
    const saved = parseStructuredRecordOutput(task, formatted);
    expect(saved).toEqual(original);
    expect(Object.prototype.hasOwnProperty.call(saved as object, "note")).toBe(true);
    expect(Object.prototype.hasOwnProperty.call(saved as object, "nullable_note")).toBe(true);
    expect(Object.prototype.hasOwnProperty.call(saved as object, "nullable_opt")).toBe(false);
    expect(Object.prototype.hasOwnProperty.call(saved as object, "optional_text")).toBe(false);

    // Also verify zero float, negative integer, and boolean true
    const second = {
      compound: "CMPD-02",
      status: "flagged",
      dose: 0,
      count: -7,
      active: true,
    };
    const savedSecond = parseStructuredRecordOutput(
      task,
      formatStructuredEditorValue(task, second),
    );
    expect(savedSecond).toEqual(second);
    expect(Object.prototype.hasOwnProperty.call(savedSecond as object, "nullable_note")).toBe(
      false,
    );
  });

  it("preserves untouched fields across all types and unknown keys when editing a single field in UI", () => {
    const task = makeStructuredTask(ALL_TYPES_SCHEMA);
    const original = {
      compound: "  untouched-whitespace  ",
      note: "",
      nullable_note: null,
      status: "ok",
      dose: -3.25,
      count: -7,
      active: false,
      anchors: [{ kind: "span", locator: { start: 0, end: 5 } }],
      extra_meta: { source: "table-2", flags: [1, 2] },
    };

    render(<StructuredHarness task={task} initialOutput={original} />);

    // Edit ONLY the status enum field; all other fields and unknown keys must remain intact.
    fireEvent.change(screen.getByLabelText(/status/i), {
      target: { value: "flagged" },
    });

    const rawAfterEdit = screen.getByTestId("editor-raw").textContent ?? "";
    const parsed = parseStructuredRecordOutput(task, rawAfterEdit);
    expect(parsed).toEqual({
      ...original,
      status: "flagged",
    });
    expect(Object.prototype.hasOwnProperty.call(parsed as object, "note")).toBe(true);
    expect(Object.prototype.hasOwnProperty.call(parsed as object, "nullable_note")).toBe(true);
    expect(Object.prototype.hasOwnProperty.call(parsed as object, "nullable_opt")).toBe(false);
    expect(Object.prototype.hasOwnProperty.call(parsed as object, "optional_text")).toBe(false);
  });

  it("preserves unknown top-level wrapper keys and nested rec.fields outer/inner unknown keys", () => {
    const task = makeStructuredTask(ALL_TYPES_SCHEMA);
    const wrapped = {
      records: [
        {
          fields: {
            compound: "  Aspirin  ",
            note: "",
            nullable_note: null,
            status: "ok",
            dose: 0,
            count: 0,
            active: false,
            inner_extra: { nested: [true, 42] },
          },
          anchors: [{ kind: "cell", locator: { r: 1, c: 0 } }],
          outer_extra: "keep-outer",
        },
      ],
      provenance: "p1",
      confidence: 0.9,
    };

    // Untouched load-then-save
    const loadSave = parseStructuredRecordOutput(
      task,
      formatStructuredEditorValue(task, wrapped),
    );
    expect(loadSave).toEqual(wrapped);

    // UI edit of one field inside rec.fields preserves wrapper + outer + inner extras
    render(<StructuredHarness task={task} initialOutput={wrapped} />);
    fireEvent.change(screen.getByLabelText(/dose/i), {
      target: { value: "-1.5" },
    });

    const afterEdit = parseStructuredRecordOutput(
      task,
      screen.getByTestId("editor-raw").textContent ?? "",
    );
    expect(afterEdit).toEqual({
      records: [
        {
          fields: {
            compound: "  Aspirin  ",
            note: "",
            nullable_note: null,
            status: "ok",
            dose: -1.5,
            count: 0,
            active: false,
            inner_extra: { nested: [true, 42] },
          },
          anchors: [{ kind: "cell", locator: { r: 1, c: 0 } }],
          outer_extra: "keep-outer",
        },
      ],
      provenance: "p1",
      confidence: 0.9,
    });
  });

  it("preserves container shape in single_or_records mode across load, edit, and add-record", () => {
    const task = makeStructuredTask({
      type: "object",
      required: ["name"],
      properties: {
        name: { type: "string", role: "identifier" },
      },
    });

    // 1. { records: [oneRow] } stays { records: [oneRow] }
    const oneWrapped = { records: [{ name: "Alpha" }], provenance: "p1" };
    expect(
      parseStructuredRecordOutput(task, formatStructuredEditorValue(task, oneWrapped)),
    ).toEqual(oneWrapped);

    const { unmount: unmountWrapped } = render(
      <StructuredHarness task={task} initialOutput={oneWrapped} />,
    );
    fireEvent.change(screen.getByLabelText(/name/i), { target: { value: "Alpha-2" } });
    expect(
      parseStructuredRecordOutput(task, screen.getByTestId("editor-raw").textContent ?? ""),
    ).toEqual({ records: [{ name: "Alpha-2" }], provenance: "p1" });
    unmountWrapped();

    // 2. [oneRow] stays [oneRow]
    const oneArray = [{ name: "Beta", extra: 7 }];
    expect(
      parseStructuredRecordOutput(task, formatStructuredEditorValue(task, oneArray)),
    ).toEqual(oneArray);

    const { unmount: unmountArray } = render(
      <StructuredHarness task={task} initialOutput={oneArray} />,
    );
    fireEvent.change(screen.getByLabelText(/name/i), { target: { value: "Beta-2" } });
    expect(
      parseStructuredRecordOutput(task, screen.getByTestId("editor-raw").textContent ?? ""),
    ).toEqual([{ name: "Beta-2", extra: 7 }]);
    unmountArray();

    // 3. Bare { ... } stays bare until adding a second row -> switches to { records: [...] }
    const bare = { name: "Gamma", extra: "x" };
    expect(parseStructuredRecordOutput(task, formatStructuredEditorValue(task, bare))).toEqual(
      bare,
    );

    render(<StructuredHarness task={task} initialOutput={bare} />);
    fireEvent.change(screen.getByLabelText(/name/i), { target: { value: "Gamma-2" } });
    expect(
      parseStructuredRecordOutput(task, screen.getByTestId("editor-raw").textContent ?? ""),
    ).toEqual({ name: "Gamma-2", extra: "x" });

    fireEvent.click(screen.getByRole("button", { name: /Add record/i }));
    const inputs = screen.getAllByLabelText(/name/i);
    fireEvent.change(inputs[1], { target: { value: "Delta" } });
    expect(
      parseStructuredRecordOutput(task, screen.getByTestId("editor-raw").textContent ?? ""),
    ).toEqual({ records: [{ name: "Gamma-2", extra: "x" }, { name: "Delta" }] });

    // 4. Explicitly empty containers in single_or_records mode round-trip without synthesizing a row
    const emptyWrapped = { records: [], provenance: "p1" };
    expect(
      parseStructuredRecordOutput(task, formatStructuredEditorValue(task, emptyWrapped)),
    ).toEqual(emptyWrapped);
    expect(parseStructuredRecordOutput(task, formatStructuredEditorValue(task, []))).toEqual([]);
  });

  it("validates required fields, finite numbers, integers, booleans, and enumValues", () => {
    const task = makeStructuredTask(ALL_TYPES_SCHEMA);
    const valid = {
      compound: "C1",
      status: "ok",
      dose: 1.5,
      count: 2,
      active: true,
    };

    // Missing required field
    expect(() =>
      parseStructuredRecordOutput(task, JSON.stringify({ ...valid, compound: undefined })),
    ).toThrow(/Enter a value for Compound/i);

    // Invalid enum membership
    expect(() =>
      parseStructuredRecordOutput(task, JSON.stringify({ ...valid, status: "unknown_status" })),
    ).toThrow(/valid value for Status/i);

    // Non-numeric number field
    expect(() =>
      parseStructuredRecordOutput(task, JSON.stringify({ ...valid, dose: "abc" })),
    ).toThrow(/valid number for Dose/i);

    // Fractional value on integer field
    expect(() =>
      parseStructuredRecordOutput(task, JSON.stringify({ ...valid, count: 2.5 })),
    ).toThrow(/whole number for Count/i);

    // Invalid boolean value
    expect(() =>
      parseStructuredRecordOutput(task, JSON.stringify({ ...valid, active: "maybe" })),
    ).toThrow(/true or false for Active/i);
  });

  it("preserves wrapper extras on empty records_wrapper and supports UI edits to 0, negative values, and false", () => {
    const wrapperTask = makeStructuredTask({
      type: "object",
      required: ["records"],
      properties: {
        records: {
          type: "array",
          items: ALL_TYPES_SCHEMA,
        },
      },
    });
    const emptyWrapped = { records: [], provenance: "p-empty", confidence: 0.5 };
    expect(
      parseStructuredRecordOutput(
        wrapperTask,
        formatStructuredEditorValue(wrapperTask, emptyWrapped),
      ),
    ).toEqual(emptyWrapped);

    const objTask = makeStructuredTask(ALL_TYPES_SCHEMA);
    const starting = {
      compound: "C1",
      status: "ok",
      dose: 5.5,
      count: 10,
      active: true,
      extra_tag: "kept",
    };
    render(<StructuredHarness task={objTask} initialOutput={starting} />);
    fireEvent.change(screen.getByLabelText(/dose/i), { target: { value: "0" } });
    fireEvent.change(screen.getByLabelText(/count/i), { target: { value: "-7" } });
    fireEvent.change(screen.getByLabelText(/active/i), { target: { value: "false" } });

    expect(
      parseStructuredRecordOutput(objTask, screen.getByTestId("editor-raw").textContent ?? ""),
    ).toEqual({
      compound: "C1",
      status: "ok",
      dose: 0,
      count: -7,
      active: false,
      extra_tag: "kept",
    });
  });

  it("preserves numeric values on untyped fields specs and unknown keys on array schemas", () => {
    const untypedArrayTask = makeStructuredTask({
      type: "array",
      fields: {
        compound_id: { role: "identifier", required: true },
        ic50_nm: { role: "value", required: true },
      },
    });
    const original = [
      { compound_id: "CMPD-7", ic50_nm: 14.2, extra_array: [1, 2, 3] },
      { fields: { compound_id: "CMPD-8", ic50_nm: 0, inner_tag: "x" }, outer_tag: "y" },
    ];
    expect(
      parseStructuredRecordOutput(
        untypedArrayTask,
        formatStructuredEditorValue(untypedArrayTask, original),
      ),
    ).toEqual(original);
  });
});

describe("ConceptLinkingEditor data preservation", () => {
  const payload = {
    candidates: [
      { concept_id: "MESH:D019210", preferred_name: "Troponin I", score: 0.94 },
      { concept_id: "MESH:D014336", preferred_name: "Troponin", score: 0.72 },
    ],
  };
  const candidates = extractCandidateConcepts(payload);

  it("preserves unknown top-level keys and original concept_ids order on untouched load-then-save", () => {
    const original = {
      concept_ids: ["CUSTOM:99", "MESH:D014336", "MESH:D019210"],
      mapping_relation: "exact" as const,
      note: "keep",
      score: 0.9,
      rationale: "clinician rationale",
      selected_candidates: [{ concept_id: "MESH:D019210", score: 0.94 }],
    };

    const saved = parseConceptLinkingOutput(JSON.stringify(original, null, 2), candidates);
    expect(saved).toEqual(original);
    expect(saved.concept_ids).toEqual(["CUSTOM:99", "MESH:D014336", "MESH:D019210"]);
    expect("_selected_ids" in saved).toBe(false);
    expect("_custom_text" in saved).toBe(false);
  });

  it("preserves unknown top-level keys across UI edits and strips internal draft keys", () => {
    const original = {
      concept_ids: ["CUSTOM:99", "MESH:D019210"],
      mapping_relation: "exact" as const,
      note: "keep",
      score: 0.9,
      nested_meta: { reviewer: "r1" },
    };

    render(<ConceptHarness initialOutput={original} payload={payload} />);

    // 1. Changing only mapping_relation preserves both unknown keys AND original concept_ids order
    fireEvent.change(screen.getByRole("combobox", { name: "Mapping relation" }), {
      target: { value: "broader" },
    });
    const afterRelation = parseConceptLinkingOutput(
      screen.getByTestId("concept-raw").textContent ?? "",
      candidates,
    );
    expect(afterRelation).toEqual({
      ...original,
      mapping_relation: "broader",
    });
    expect("_selected_ids" in afterRelation).toBe(false);
    expect("_custom_text" in afterRelation).toBe(false);

    // 2. Toggling a second candidate checkbox still preserves unknown keys and strips internals
    fireEvent.click(screen.getByRole("checkbox", { name: /MESH:D014336/i }));
    const afterToggle = parseConceptLinkingOutput(
      screen.getByTestId("concept-raw").textContent ?? "",
      candidates,
    );
    expect(afterToggle).toEqual({
      concept_ids: ["MESH:D019210", "MESH:D014336", "CUSTOM:99"],
      mapping_relation: "broader",
      note: "keep",
      score: 0.9,
      nested_meta: { reviewer: "r1" },
    });
    expect("_selected_ids" in afterToggle).toBe(false);
    expect("_custom_text" in afterToggle).toBe(false);

    // 3. Switching to unmapped_new_concept clears concept_ids while preserving unknown keys
    fireEvent.change(screen.getByRole("combobox", { name: "Mapping relation" }), {
      target: { value: "unmapped_new_concept" },
    });
    const afterUnmapped = parseConceptLinkingOutput(
      screen.getByTestId("concept-raw").textContent ?? "",
      candidates,
    );
    expect(afterUnmapped).toEqual({
      concept_ids: [],
      mapping_relation: "unmapped_new_concept",
      note: "keep",
      score: 0.9,
      nested_meta: { reviewer: "r1" },
    });
  });
});
