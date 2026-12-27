// @vitest-environment jsdom

import { act, cleanup, fireEvent, render as testingRender, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type {
  Annotation,
  Document,
  DocumentStructureRead,
  EvidenceReviewCoverage,
  EvidenceCandidatePrediction,
  EvidenceTarget,
  InferenceRun,
  ProjectTask,
  TaskAssignment,
} from "@/types/api";

import EvidenceBlockCanvas from "./EvidenceBlockCanvas";
import { useEvidenceBlockStore } from "./evidenceBlockStore";
import { AccessProvider, createAccessSnapshot } from "@/navigation/AccessContext";

const inferenceAccess = createAccessSnapshot({ workspaceId: 1, workspaceKind: "team", membershipRole: "annotator", effectiveCapabilities: ["annotation", "inference"] });
function InferenceAccess({ children }: { children: React.ReactNode }): React.ReactElement {
  return <AccessProvider value={inferenceAccess}>{children}</AccessProvider>;
}


function render(ui: React.ReactElement) {
  return testingRender(ui, { wrapper: InferenceAccess });
}

const api = vi.hoisted(() => ({
  createAnnotation: vi.fn(),
  deleteAnnotation: vi.fn(),
  getAnnotation: vi.fn(),
  getDocumentStructure: vi.fn(),
  getEvidenceReviewCoverage: vi.fn(),
  listEvidenceTargets: vi.fn(),
  listEvidenceCommands: vi.fn(),
  listInferencePredictions: vi.fn(),
  listInferenceRuns: vi.fn(),
  markEvidenceReviewed: vi.fn(),
  mergeEvidenceBlocks: vi.fn(),
  reopenEvidenceReview: vi.fn(),
  redoEvidenceCommand: vi.fn(),
  reviewInferencePrediction: vi.fn(),
  splitEvidenceBlock: vi.fn(),
  updateAnnotation: vi.fn(),
  undoEvidenceCommand: vi.fn(),
}));

vi.mock("@/api/client", () => api);

const DOCUMENT: Document = {
  id: 41,
  project_id: 1,
  external_id: null,
  title: "Evidence document",
  text: "Alpha evidence.\n\nBeta context. Gamma result.",
  source: "test",
  metadata_: {},
  sentences: [],
  active_structure_version_id: 201,
};

const STRUCTURE: DocumentStructureRead = {
  document_id: 41,
  active_structure_version_id: 201,
  structure_version: {
    id: 201,
    document_id: 41,
    version: 1,
    segmenter_name: "builtin",
    segmenter_version: "1",
    source_hash: "hash",
    text_length: DOCUMENT.text.length,
    status: "ready",
    created_at: "2026-07-15T12:00:00Z",
  },
  range: {
    start_ordinal: 0,
    end_ordinal: 3,
    total_sentences: 3,
    has_more: false,
  },
  sections: [
    {
      id: 501,
      ordinal: 0,
      title: "Results",
      path: ["Results"],
      kind: "jats",
      start_offset: 0,
      end_offset: DOCUMENT.text.length,
      locator: null,
    },
  ],
  paragraphs: [
    {
      id: 601,
      section_id: 501,
      ordinal: 0,
      section_ordinal: 0,
      start_offset: 0,
      end_offset: 15,
      locator: null,
    },
    {
      id: 602,
      section_id: 501,
      ordinal: 1,
      section_ordinal: 1,
      start_offset: 17,
      end_offset: DOCUMENT.text.length,
      locator: null,
    },
  ],
  sentences: [
    {
      id: 701,
      section_id: 501,
      paragraph_id: 601,
      ordinal: 0,
      paragraph_ordinal: 0,
      start_offset: 0,
      end_offset: 15,
      text: "Alpha evidence.",
    },
    {
      id: 702,
      section_id: 501,
      paragraph_id: 602,
      ordinal: 1,
      paragraph_ordinal: 0,
      start_offset: 17,
      end_offset: 30,
      text: "Beta context.",
    },
    {
      id: 703,
      section_id: 501,
      paragraph_id: 602,
      ordinal: 2,
      paragraph_ordinal: 1,
      start_offset: 31,
      end_offset: DOCUMENT.text.length,
      text: "Gamma result.",
    },
  ],
};

const TARGETS: EvidenceTarget[] = [
  {
    id: 21,
    project_id: 1,
    task_id: 11,
    key: "benefit",
    name: "Benefit",
    description: null,
    is_active: true,
    active_version_id: 101,
    versions: [
      {
        id: 101,
        target_id: 21,
        version_number: 1,
        text: "Does treatment improve outcomes?",
        guidance: "Use complete supporting sentences.",
        inclusion_guidance: "Include outcome statements.",
        exclusion_guidance: "Exclude background only.",
        metadata_: {},
        created_by_user_id: 1,
        created_at: "2026-07-15T12:00:00Z",
        updated_at: "2026-07-15T12:00:00Z",
      },
    ],
    created_by_user_id: 1,
    created_at: "2026-07-15T12:00:00Z",
    updated_at: "2026-07-15T12:00:00Z",
  },
];

const TASK: ProjectTask = {
  id: 11,
  project_id: 1,
  annotation_type: "evidence_block",
  display_name: "Evidence blocks",
  description: null,
  enabled: true,
  sort_order: 0,
  labels: [{ name: "support", color: "#4d6e5b", description: "Supporting evidence" }],
  settings: {},
};

const ASSIGNMENT: TaskAssignment = {
  id: 51,
  project_id: 1,
  task_id: 11,
  document_id: 41,
  assignee_user_id: 2,
  annotator_id: "alice",
  status: "in_progress",
  assigned_by_user_id: 1,
  assigned_by: "manager",
  notes: null,
  metadata_: {},
  target_version_id: 101,
  structure_version_id: 201,
  guideline_version_id: 301,
  assignment_scope_key: "target:101",
};

const COVERAGE: EvidenceReviewCoverage = {
  project_id: 1,
  document_id: 41,
  target_version_id: 101,
  structure_version_id: 201,
  guideline_version_id: 301,
  reviewer_user_id: 2,
  intervals: [],
  events: [],
  fully_reviewed: false,
};

const INFERENCE_RUN: InferenceRun = {
  id: 7,
  project_id: 1,
  corpus_snapshot_id: 1,
  checkpoint_id: 5,
  compute_profile_id: 1,
  name: "Evidence model",
  target_version_ids: [101],
  window_config: {},
  decoder_config: {},
  status: "succeeded",
  idempotency_key: "evidence-run",
  external_job_id: null,
  diagnostics_artifact_id: null,
  started_at: null,
  completed_at: null,
  failure_reason: null,
  metrics: {},
};

function prediction(id: number): EvidenceCandidatePrediction {
  return {
    id,
    project_id: 1,
    run_id: 7,
    checkpoint_id: 5,
    document_id: DOCUMENT.id,
    structure_version_id: 201,
    target_version_id: 101,
    start_sentence_id: 701,
    end_sentence_id: 702,
    start_sentence_ordinal: 0,
    end_sentence_ordinal: 1,
    start_char: 0,
    end_char: 30,
    block_confidence: 0.87,
    boundary_confidence: {},
    uncertainty: 0.13,
    decoder_version: "evidence-block-decoder-v1",
    source_window_ids: [21],
    status: "pending",
    review_status: "pending",
    diagnostics_artifact_id: null,
    metadata_: {},
    reviews: [],
  };
}

function annotation(id = 901): Annotation {
  return {
    id,
    project_id: 1,
    document_id: 41,
    annotation_type: "evidence_block",
    label: "evidence_block",
    start_offset: 0,
    end_offset: 30,
    text_span: DOCUMENT.text.slice(0, 30),
    source: "human",
    status: "draft",
    confidence: null,
    annotator_user_id: 2,
    annotator_id: "alice",
    model_checkpoint_id: null,
    guideline_version_id: 301,
    structure_version_id: 201,
    head_annotation_id: null,
    tail_annotation_id: null,
    evidence: {},
    attributes: {},
    evidence_block: {
      annotation_id: id,
      structure_version_id: 201,
      target_version_id: 101,
      start_sentence_id: 701,
      end_sentence_id: 702,
      start_sentence_ordinal: 0,
      end_sentence_ordinal: 1,
      start_offset: 0,
      end_offset: 30,
      labels: ["support"],
      note: "Useful",
      boundary_policy: "sentence",
      revision: 1,
      locked: false,
    },
    created_at: "2026-07-15T12:00:00Z",
    updated_at: "2026-07-15T12:00:00Z",
  };
}

function renderCanvas(
  assignment: TaskAssignment | TaskAssignment[] = ASSIGNMENT,
  annotations: Annotation[] = [],
  onActiveAssignmentChange = vi.fn(),
  allowAssignmentlessEditing = false,
  selectedAssignmentId?: number | null,
) {
  return render(
    <EvidenceBlockCanvas
      projectId={1}
      document={DOCUMENT}
      task={TASK}
      assignments={Array.isArray(assignment) ? assignment : [assignment]}
      selectedAssignmentId={selectedAssignmentId}
      annotations={annotations}
      annotatorId="alice"
      allowAssignmentlessEditing={allowAssignmentlessEditing}
      busy={false}
      setBusy={vi.fn()}
      setError={vi.fn()}
      onAnnotationsChanged={vi.fn()}
      onRefreshAnnotations={vi.fn().mockResolvedValue(undefined)}
      onActiveAssignmentChange={onActiveAssignmentChange}
    />,
  );
}

function createDeferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function StatefulCanvas({
  initialAnnotations,
  task = TASK,
  onRefresh,
  setBusy = vi.fn(),
  setError = vi.fn(),
  onSaveStatusChange,
}: {
  initialAnnotations: Annotation[];
  task?: ProjectTask;
  onRefresh?: () => Promise<Annotation[]>;
  setBusy?: (busy: boolean) => void;
  setError?: (message: string | null) => void;
  onSaveStatusChange?: (status: "idle" | "saving" | "saved" | "error") => void;
}) {
  const [items, setItems] = useState<Annotation[]>(initialAnnotations);
  return (
    <EvidenceBlockCanvas
      projectId={1}
      document={DOCUMENT}
      task={task}
      assignments={[ASSIGNMENT]}
      annotations={items}
      annotatorId="alice"
      busy={false}
      setBusy={setBusy}
      setError={setError}
      onAnnotationsChanged={(upserted, removedIds = []) => {
        const removed = new Set(removedIds);
        const upsertedIds = new Set(upserted.map((item) => item.id));
        setItems((current) => [
          ...upserted,
          ...current.filter((item) => !removed.has(item.id) && !upsertedIds.has(item.id)),
        ]);
      }}
      onRefreshAnnotations={async () => {
        if (onRefresh) {
          setItems(await onRefresh());
        }
      }}
      onSaveStatusChange={onSaveStatusChange}
    />
  );
}

beforeEach(() => {
  vi.clearAllMocks();
  useEvidenceBlockStore.getState().reset();
  api.listEvidenceTargets.mockResolvedValue(TARGETS);
  api.listInferenceRuns.mockResolvedValue([]);
  api.listEvidenceCommands.mockResolvedValue([]);
  api.getDocumentStructure.mockResolvedValue(STRUCTURE);
  api.getEvidenceReviewCoverage.mockResolvedValue(COVERAGE);
  api.listInferencePredictions.mockResolvedValue([]);
  api.createAnnotation.mockResolvedValue(annotation());
  api.markEvidenceReviewed.mockResolvedValue({ ...COVERAGE, fully_reviewed: true });
  vi.spyOn(window, "confirm").mockReturnValue(true);
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("EvidenceBlockCanvas", () => {
  it("deletes an evidence block immediately and keeps Undo available", async () => {
    const user = userEvent.setup();
    api.deleteAnnotation.mockResolvedValue(undefined);
    api.listEvidenceCommands.mockResolvedValue([{
      command_group_key: "deleted-block", operation: "delete", status: "applied",
      project_id: 1, document_id: 41, target_version_id: 101, structure_version_id: 201,
      guideline_version_id: 301, actor_user_id: 2, created_at: "2026-07-15T12:00:00Z",
    }]);
    api.undoEvidenceCommand.mockResolvedValue({ affected_annotation_ids: [901] });
    renderCanvas(ASSIGNMENT, [annotation()]);
    await user.click(await screen.findByRole("button", { name: /Sentences 1–2/ }, { timeout: 5000 }));
    await user.click(screen.getByRole("button", { name: "Delete" }));
    await waitFor(() => expect(api.deleteAnnotation).toHaveBeenCalledWith(901, 1));
    expect(screen.queryByRole("alertdialog")).toBeNull();
    await user.click(await screen.findByRole("button", { name: "Undo" }));
    await waitFor(() => expect(api.undoEvidenceCommand).toHaveBeenCalledWith("deleted-block"));
  });

  it("accepts a prediction without inheriting a selected human block's metadata", async () => {
    const user = userEvent.setup();
    api.listInferenceRuns.mockResolvedValue([INFERENCE_RUN]);
    api.listInferencePredictions.mockResolvedValue([prediction(1000)]);
    api.reviewInferencePrediction.mockResolvedValue({ resulting_annotation_id: null });
    renderCanvas(ASSIGNMENT, [annotation()]);
    await user.click(await screen.findByRole("button", { name: /Sentences 1–2/ }));
    expect(screen.getByLabelText<HTMLTextAreaElement>("Note").value).toBe("Useful");
    await user.click(await screen.findByRole("button", { name: "Accept prediction 1000" }));
    await waitFor(() => expect(api.reviewInferencePrediction).toHaveBeenCalledWith(1000, expect.objectContaining({ action: "accept", labels: [], note: null })));
  });

  it("keeps annotation usable without requesting inference in an annotate workspace", async () => {
    api.listInferenceRuns.mockRejectedValue(new Error("Capability 'inference' is not enabled"));
    const setError = vi.fn();
    const annotateAccess = createAccessSnapshot({ workspaceId: 1, workspaceKind: "team", membershipRole: "annotator", effectiveCapabilities: ["annotation"] });
    render(<AccessProvider value={annotateAccess}><EvidenceBlockCanvas
      projectId={1} document={DOCUMENT} task={TASK} assignments={[ASSIGNMENT]}
      annotations={[]} annotatorId="alice" busy={false} setBusy={vi.fn()} setError={setError}
      onAnnotationsChanged={vi.fn()} onRefreshAnnotations={async () => undefined}
    /></AccessProvider>);
    await screen.findByLabelText("Note");
    expect(api.listInferenceRuns).not.toHaveBeenCalled();
    expect(screen.queryByText(/Capability 'inference'/)).toBeNull();
    const user = userEvent.setup();
    await waitFor(() => expect(api.getDocumentStructure).toHaveBeenCalled());
    await act(async () => undefined);
    expect(setError.mock.calls.filter(([message]) => typeof message === "string")).toEqual([]);
    await user.click(await screen.findByRole("button", { name: /Sentence 1, unreviewed/i }));
    fireEvent.click(screen.getByRole("button", { name: "Create block" }));
    await waitFor(() => expect(api.createAnnotation).toHaveBeenCalled());
  });

  it("requests only the current actor's history and ignores undo while busy", async () => {
    api.listEvidenceCommands.mockResolvedValue([{
      command_group_key: "own-command", operation: "update", status: "applied",
      project_id: 1, document_id: 41, target_version_id: 101, structure_version_id: 201,
      guideline_version_id: 301, actor_user_id: 2, created_at: "2026-07-15T12:00:00Z",
    }]);
    render(<EvidenceBlockCanvas
      projectId={1} document={DOCUMENT} task={TASK} assignments={[ASSIGNMENT]}
      annotations={[]} annotatorId="alice" busy setBusy={vi.fn()} setError={vi.fn()}
      onAnnotationsChanged={vi.fn()} onRefreshAnnotations={async () => undefined}
    />);
    await screen.findByLabelText("Note");
    await waitFor(() => expect(api.listEvidenceCommands).toHaveBeenCalled());
    expect(api.listEvidenceCommands).toHaveBeenCalledWith(1, expect.objectContaining({ mineOnly: true }));
    await screen.findByTitle("Undo update");
    fireEvent.keyDown(window, { key: "z", ctrlKey: true });
    expect(api.undoEvidenceCommand).not.toHaveBeenCalled();
  });

  it("preserves run discovery errors after prediction refresh effects settle", async () => {
    let rejectRuns!: (error: Error) => void;
    api.listInferenceRuns.mockImplementationOnce(
      () => new Promise<InferenceRun[]>((_resolve, reject) => { rejectRuns = reject; }),
    );
    renderCanvas();
    await screen.findByLabelText("Note");

    await act(async () => rejectRuns(new Error("Unable to discover inference runs.")));

    expect(screen.getByText("Unable to discover inference runs.")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    expect(screen.getByText("Unable to discover inference runs.")).toBeTruthy();
    expect(api.listInferencePredictions).not.toHaveBeenCalled();
  });

  it("loads every prediction page before displaying candidates, preserving scope filters", async () => {
    const predictions = Array.from({ length: 102 }, (_, index) => prediction(1000 + index));
    predictions[0].structure_version_id = 200;
    let resolveSecondPage!: (items: EvidenceCandidatePrediction[]) => void;
    api.listInferenceRuns.mockResolvedValue([INFERENCE_RUN]);
    api.listInferencePredictions
      .mockResolvedValueOnce(predictions.slice(0, 100))
      .mockImplementationOnce(() => new Promise<EvidenceCandidatePrediction[]>((resolve) => {
        resolveSecondPage = resolve;
      }));
    renderCanvas();

    await waitFor(() => expect(api.listInferencePredictions).toHaveBeenCalledTimes(2));
    expect(screen.getByText("Loading prediction candidates…")).toBeTruthy();
    expect(screen.queryByText("No candidates for this run, document, and target.")).toBeNull();
    expect(screen.queryByLabelText("Accept prediction 1001")).toBeNull();
    await act(async () => resolveSecondPage(predictions.slice(100)));

    expect(screen.getByText("101 model candidates")).toBeTruthy();
    expect(screen.getByLabelText("Accept prediction 1101")).toBeTruthy();
    expect(screen.queryByLabelText("Accept prediction 1000")).toBeNull();
    expect(api.listInferencePredictions).toHaveBeenNthCalledWith(1, 7, {
      documentId: 41, targetVersionId: 101, limit: 100, offset: 0,
    });
    expect(api.listInferencePredictions).toHaveBeenNthCalledWith(2, 7, {
      documentId: 41, targetVersionId: 101, limit: 100, offset: 100,
    });
  });

  it("reports a later prediction page failure and retries the complete list", async () => {
    const firstPage = Array.from({ length: 100 }, (_, index) => prediction(1000 + index));
    api.listInferenceRuns.mockResolvedValue([INFERENCE_RUN]);
    api.listInferencePredictions
      .mockResolvedValueOnce(firstPage)
      .mockRejectedValueOnce(new Error("Prediction service unavailable"));
    renderCanvas();

    await screen.findByText("Prediction service unavailable");
    expect(screen.queryByLabelText("Accept prediction 1000")).toBeNull();
    api.listInferencePredictions
      .mockResolvedValueOnce(firstPage)
      .mockResolvedValueOnce([prediction(1100)]);
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));

    await screen.findByText("101 model candidates");
    expect(screen.queryByText("Prediction service unavailable")).toBeNull();
    expect(screen.getByLabelText("Accept prediction 1100")).toBeTruthy();
  });

  it("discards a pending page and stops pagination when the document scope changes", async () => {
    const firstPage = Array.from({ length: 100 }, (_, index) => prediction(1000 + index));
    let resolveOldPage!: (items: EvidenceCandidatePrediction[]) => void;
    api.listInferenceRuns.mockResolvedValue([INFERENCE_RUN]);
    api.listInferencePredictions
      .mockResolvedValueOnce(firstPage)
      .mockImplementationOnce(() => new Promise<EvidenceCandidatePrediction[]>((resolve) => {
        resolveOldPage = resolve;
      }))
      .mockResolvedValueOnce([{ ...prediction(2000), document_id: 42, structure_version_id: 202 }]);
    const props = {
      projectId: 1,
      task: TASK,
      annotations: [],
      annotatorId: "alice",
      busy: false,
      setBusy: vi.fn(),
      setError: vi.fn(),
      onAnnotationsChanged: vi.fn(),
      onRefreshAnnotations: vi.fn().mockResolvedValue(undefined),
    };
    const { rerender } = render(
      <EvidenceBlockCanvas {...props} document={DOCUMENT} assignments={[ASSIGNMENT]} />,
    );
    await waitFor(() => expect(api.listInferencePredictions).toHaveBeenCalledTimes(2));

    rerender(
      <EvidenceBlockCanvas
        {...props}
        document={{ ...DOCUMENT, id: 42, active_structure_version_id: 202 }}
        assignments={[{ ...ASSIGNMENT, document_id: 42, structure_version_id: 202 }]}
      />,
    );
    await screen.findByRole("button", { name: "Accept prediction 2000" });
    await act(async () => resolveOldPage(
      Array.from({ length: 100 }, (_, index) => prediction(1100 + index)),
    ));

    expect(screen.getByText("1 model candidate")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Accept prediction 2000" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Accept prediction 1100" })).toBeNull();
    expect(api.listInferencePredictions).toHaveBeenCalledTimes(3);
    expect(api.listInferencePredictions).toHaveBeenLastCalledWith(7, {
      documentId: 42, targetVersionId: 101, limit: 100, offset: 0,
    });
  });

  it("clears loading and ignores pending pages when the target has no compatible run", async () => {
    let resolvePage!: (items: EvidenceCandidatePrediction[]) => void;
    api.listEvidenceTargets.mockResolvedValue([
      {
        ...TARGETS[0],
        versions: [
          ...TARGETS[0].versions,
          { ...TARGETS[0].versions[0], id: 102, version_number: 2 },
        ],
      },
    ]);
    api.listInferenceRuns.mockResolvedValue([INFERENCE_RUN]);
    api.listInferencePredictions.mockImplementationOnce(
      () => new Promise<EvidenceCandidatePrediction[]>((resolve) => { resolvePage = resolve; }),
    );
    renderCanvas([
      ASSIGNMENT,
      { ...ASSIGNMENT, id: 52, target_version_id: 102, assignment_scope_key: "target:102" },
    ]);
    await screen.findByText("Loading prediction candidates…");

    fireEvent.change(screen.getByLabelText("Evidence target"), { target: { value: "102" } });
    await screen.findByRole("option", { name: "No compatible runs" });
    expect(screen.queryByText("Loading prediction candidates…")).toBeNull();
    await act(async () => resolvePage([prediction(1000)]));

    expect(screen.queryByRole("button", { name: "Accept prediction 1000" })).toBeNull();
    expect(api.listInferencePredictions).toHaveBeenCalledTimes(1);
  });

  it("reports repeated prediction pages instead of looping or displaying an incomplete list", async () => {
    api.listInferenceRuns.mockResolvedValue([INFERENCE_RUN]);
    api.listInferencePredictions.mockResolvedValue(
      Array.from({ length: 100 }, (_, index) => prediction(1000 + index)),
    );
    renderCanvas();

    await screen.findByText("Prediction loading did not advance. Please refresh to try again.");
    expect(screen.queryByRole("button", { name: "Accept prediction 1000" })).toBeNull();
    expect(api.listInferencePredictions).toHaveBeenCalledTimes(2);
  });

  it("creates from sentence IDs after keyboard-safe boundary stepping", async () => {
    const user = userEvent.setup();
    renderCanvas();

    const second = await screen.findByRole(
      "button",
      { name: /Sentence 2, unreviewed/i },
      { timeout: 5000 },
    );
    await user.click(second);
    await user.click(screen.getByRole("button", { name: "Expand start" }));
    expect(
      screen
        .getByRole("button", { name: /Sentence 1, unreviewed, selected/i })
        .getAttribute("aria-pressed"),
    ).toBe("true");
    await user.click(screen.getByRole("button", { name: "support" }));
    await user.type(screen.getByLabelText("Note"), "Useful");
    await user.click(screen.getByRole("button", { name: "Create block" }));

    await waitFor(() => expect(api.createAnnotation).toHaveBeenCalledTimes(1));
    expect(api.createAnnotation).toHaveBeenCalledWith(
      expect.objectContaining({
        guideline_version_id: 301,
        evidence_block: expect.objectContaining({
          structure_version_id: 201,
          target_version_id: 101,
          start_sentence_id: 701,
          end_sentence_id: 702,
          labels: ["support"],
          note: "Useful",
        }),
      }),
    );
    expect(api.createAnnotation.mock.calls[0][0]).not.toHaveProperty("start_offset");
  });

  it("finishes a created block edit before selecting the next block", async () => {
    const user = userEvent.setup();
    renderCanvas(ASSIGNMENT, [annotation()]);
    await user.click(await screen.findByRole("button", { name: /Sentence 3, unreviewed/i }));
    await user.click(screen.getByRole("button", { name: "support" }));
    await user.type(screen.getByLabelText("Note"), "First block");
    await user.click(screen.getByRole("button", { name: "Create block" }));
    await waitFor(() => expect(api.createAnnotation).toHaveBeenCalledOnce());
    await user.click(screen.getByRole("button", { name: /Sentence 3, unreviewed/i }));
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Create block" }).disabled).toBe(false);
    expect(screen.getByRole<HTMLInputElement>("textbox", { name: "Note" }).value).toBe("");
  });

  it("separates reviewed-region selection and preserves text-input undo", async () => {
    const user = userEvent.setup();
    api.listEvidenceCommands.mockResolvedValue([
      {
        command_group_key: "command-1",
        operation: "create",
        status: "applied",
        project_id: 1,
        document_id: 41,
        target_version_id: 101,
        structure_version_id: 201,
        guideline_version_id: 301,
        actor_user_id: 2,
        created_at: "2026-07-15T12:00:00Z",
      },
    ]);
    renderCanvas();

    const note = await screen.findByLabelText("Note");
    await user.click(note);
    await user.type(note, "draft");
    fireEvent.keyDown(note, { key: "z", ctrlKey: true });
    expect(api.undoEvidenceCommand).not.toHaveBeenCalled();

    await user.click(screen.getByRole("button", { name: "Review region" }));
    await user.click(screen.getByRole("button", { name: /Sentence 1, unreviewed/i }));
    fireEvent.pointerDown(screen.getByRole("button", { name: /Sentence 3, unreviewed/i }), {
      shiftKey: true,
    });
    await user.click(screen.getByRole("button", { name: "Mark reviewed" }));

    await waitFor(() => expect(api.markEvidenceReviewed).toHaveBeenCalledTimes(1));
    expect(api.markEvidenceReviewed).toHaveBeenCalledWith(
      1,
      41,
      expect.objectContaining({
        guideline_version_id: 301,
        start_sentence_id: 701,
        end_sentence_id: 703,
      }),
    );
  });

  it("renders a submitted assignment as read-only", async () => {
    renderCanvas({ ...ASSIGNMENT, status: "submitted" });
    await screen.findByRole("button", { name: /Sentence 1, unreviewed/i });
    expect(screen.getByText("Submitted task · read-only")).toBeTruthy();
    expect((screen.getByRole("button", { name: "Create block" }) as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByLabelText("Note") as HTMLInputElement).disabled).toBe(true);
  });

  it("does not clear the active assignment when an uncontrolled canvas unmounts", async () => {
    const onActiveAssignmentChange = vi.fn();
    const { unmount } = renderCanvas(ASSIGNMENT, [], onActiveAssignmentChange);
    await waitFor(() =>
      expect(onActiveAssignmentChange).toHaveBeenLastCalledWith(ASSIGNMENT),
    );
    onActiveAssignmentChange.mockClear();

    unmount();

    expect(onActiveAssignmentChange).not.toHaveBeenCalled();
  });

  it("reports assignment and callback changes without clearing the active assignment first", async () => {
    const originalCallback = vi.fn();
    const nextCallback = vi.fn();
    const replacement = { ...ASSIGNMENT, id: 52 };
    const props = {
      projectId: 1,
      document: DOCUMENT,
      task: TASK,
      assignments: [ASSIGNMENT],
      annotations: [],
      annotatorId: "alice",
      busy: false,
      setBusy: vi.fn(),
      setError: vi.fn(),
      onAnnotationsChanged: vi.fn(),
      onRefreshAnnotations: vi.fn().mockResolvedValue(undefined),
    };
    const { rerender } = render(
      <EvidenceBlockCanvas {...props} onActiveAssignmentChange={originalCallback} />,
    );
    await waitFor(() => expect(originalCallback).toHaveBeenLastCalledWith(ASSIGNMENT));
    originalCallback.mockClear();

    rerender(<EvidenceBlockCanvas {...props} onActiveAssignmentChange={nextCallback} />);

    expect(originalCallback).not.toHaveBeenCalled();
    expect(nextCallback).toHaveBeenCalledExactlyOnceWith(ASSIGNMENT);
    nextCallback.mockClear();

    rerender(
      <EvidenceBlockCanvas
        {...props}
        assignments={[replacement]}
        onActiveAssignmentChange={nextCallback}
      />,
    );

    expect(nextCallback).toHaveBeenCalledExactlyOnceWith(replacement);
  });

  it("keeps an explicitly selected submitted round while another round is mutable", async () => {
    const submitted = { ...ASSIGNMENT, status: "submitted" as const };
    const replacement = { ...ASSIGNMENT, id: 52, status: "assigned" as const };
    const onActiveAssignmentChange = vi.fn();
    const { unmount } = renderCanvas(
      [submitted, replacement], [], onActiveAssignmentChange, false, submitted.id,
    );

    await screen.findByRole("button", { name: /Sentence 1, unreviewed/i });

    expect(screen.getByText("Submitted task · read-only")).toBeTruthy();
    expect((screen.getByLabelText("Note") as HTMLInputElement).disabled).toBe(true);
    expect(onActiveAssignmentChange).not.toHaveBeenCalled();
    unmount();
    expect(onActiveAssignmentChange).not.toHaveBeenCalled();
  });

  it("follows external assignment changes across targets and rounds on the same target", async () => {
    api.listEvidenceTargets.mockResolvedValue([
      {
        ...TARGETS[0],
        versions: [
          ...TARGETS[0].versions,
          { ...TARGETS[0].versions[0], id: 102, version_number: 2 },
        ],
      },
    ]);
    const first = { ...ASSIGNMENT, status: "submitted" as const };
    const second = { ...ASSIGNMENT, id: 52, target_version_id: 102 };
    const submittedSecond = { ...second, id: 53, status: "submitted" as const };
    const props = {
      projectId: 1,
      document: DOCUMENT,
      task: TASK,
      assignments: [first, second, submittedSecond],
      annotations: [],
      annotatorId: "alice",
      busy: false,
      setBusy: vi.fn(),
      setError: vi.fn(),
      onAnnotationsChanged: vi.fn(),
      onRefreshAnnotations: vi.fn().mockResolvedValue(undefined),
      onActiveAssignmentChange: vi.fn(),
    };
    const { rerender } = render(
      <EvidenceBlockCanvas {...props} selectedAssignmentId={first.id} />,
    );
    await screen.findByRole("button", { name: /Sentence 1, unreviewed/i });
    expect((screen.getByLabelText("Evidence target") as HTMLSelectElement).value).toBe("101");
    expect(screen.getByText("Submitted task · read-only")).toBeTruthy();

    rerender(<EvidenceBlockCanvas {...props} selectedAssignmentId={second.id} />);
    await waitFor(() =>
      expect((screen.getByLabelText("Evidence target") as HTMLSelectElement).value).toBe("102"),
    );
    expect((screen.getByLabelText("Note") as HTMLInputElement).disabled).toBe(false);

    rerender(<EvidenceBlockCanvas {...props} selectedAssignmentId={submittedSecond.id} />);
    expect((screen.getByLabelText("Evidence target") as HTMLSelectElement).value).toBe("102");
    expect(screen.getByText("Submitted task · read-only")).toBeTruthy();
    expect((screen.getByLabelText("Note") as HTMLInputElement).disabled).toBe(true);
    expect(props.onActiveAssignmentChange).not.toHaveBeenCalled();
  });

  it("updates the controlled assignment when the user chooses another evidence target", async () => {
    api.listEvidenceTargets.mockResolvedValue([
      {
        ...TARGETS[0],
        versions: [
          ...TARGETS[0].versions,
          { ...TARGETS[0].versions[0], id: 102, version_number: 2 },
        ],
      },
    ]);
    const submitted = { ...ASSIGNMENT, status: "submitted" as const };
    const replacement = { ...ASSIGNMENT, id: 52, target_version_id: 102 };
    const onActiveAssignmentChange = vi.fn();
    function ControlledCanvas() {
      const [selectedAssignmentId, setSelectedAssignmentId] = useState(submitted.id);
      return (
        <EvidenceBlockCanvas
          projectId={1}
          document={DOCUMENT}
          task={TASK}
          assignments={[submitted, replacement]}
          selectedAssignmentId={selectedAssignmentId}
          annotations={[]}
          annotatorId="alice"
          busy={false}
          setBusy={vi.fn()}
          setError={vi.fn()}
          onAnnotationsChanged={vi.fn()}
          onRefreshAnnotations={vi.fn().mockResolvedValue(undefined)}
          onActiveAssignmentChange={(assignment) => {
            onActiveAssignmentChange(assignment);
            if (assignment) setSelectedAssignmentId(assignment.id);
          }}
        />
      );
    }
    render(<ControlledCanvas />);
    await screen.findByRole("button", { name: /Sentence 1, unreviewed/i });
    expect((screen.getByLabelText("Evidence target") as HTMLSelectElement).value).toBe("101");
    expect(onActiveAssignmentChange).not.toHaveBeenCalled();

    fireEvent.change(screen.getByLabelText("Evidence target"), { target: { value: "102" } });

    expect(onActiveAssignmentChange).toHaveBeenCalledExactlyOnceWith(replacement);
    expect((screen.getByLabelText("Evidence target") as HTMLSelectElement).value).toBe("102");
    expect((screen.getByLabelText("Note") as HTMLInputElement).disabled).toBe(false);
  });

  it("clears a stale controlled assignment while choosing an available unassigned target", async () => {
    api.listEvidenceTargets.mockResolvedValue([TARGETS[0], { ...TARGETS[0], id: 12, name: "Other target", active_version_id: 102, versions: [{ ...TARGETS[0].versions[0], id: 102, target_id: 12 }] }]);
    const onActiveAssignmentChange = vi.fn();
    function ControlledCanvas() {
      const [selectedAssignmentId, setSelectedAssignmentId] = useState<number | null>(ASSIGNMENT.id);
      return <EvidenceBlockCanvas projectId={1} document={DOCUMENT} task={TASK} assignments={[]}
        selectedAssignmentId={selectedAssignmentId} annotations={[]} annotatorId="alice" busy={false}
        setBusy={vi.fn()} setError={vi.fn()} onAnnotationsChanged={vi.fn()} onRefreshAnnotations={async () => undefined}
        onActiveAssignmentChange={(assignment) => { onActiveAssignmentChange(assignment); setSelectedAssignmentId(assignment?.id ?? null); }} />;
    }
    render(<ControlledCanvas />);
    await screen.findByRole("button", { name: /Sentence 1, unreviewed/i });
    fireEvent.change(screen.getByLabelText("Evidence target"), { target: { value: "102" } });
    expect(onActiveAssignmentChange).toHaveBeenCalledWith(null);
    expect(screen.getByRole<HTMLSelectElement>("combobox", { name: "Evidence target" }).value).toBe("102");
    expect(screen.getByRole<HTMLInputElement>("textbox", { name: "Note" }).disabled).toBe(true);
  });

  it("uses personal task and setup language for evidence review", async () => {
    api.listEvidenceTargets.mockResolvedValue([]);
    renderCanvas({ ...ASSIGNMENT, status: "submitted" }, [], vi.fn(), true);

    expect(
      await screen.findByText("Submitted task · read-only"),
    ).toBeTruthy();
    expect(
      screen.getByRole("option", { name: "No targets configured" }),
    ).toBeTruthy();
    expect(
      screen.getByText(
        "Configure and activate an evidence target in the project's Tasks → Evidence setup section before annotation.",
      ),
    ).toBeTruthy();
    expect(screen.queryByText(/manager must assign/i)).toBeNull();
  });

  it("prefers a newly provisioned mutable round over the submitted round", async () => {
    const onActiveAssignmentChange = vi.fn();
    const submitted = { ...ASSIGNMENT, status: "submitted" as const };
    const replacement = { ...ASSIGNMENT, id: 52, status: "assigned" as const };

    renderCanvas([submitted, replacement], [], onActiveAssignmentChange);

    await screen.findByRole("button", { name: /Sentence 1, unreviewed/i });
    await waitFor(() =>
      expect(onActiveAssignmentChange).toHaveBeenCalledWith(
        expect.objectContaining({ id: replacement.id, status: "assigned" }),
      ),
    );
    expect(screen.queryByText(/assignment · read-only/i)).toBeNull();
  });

  it("prefers a mutable assignment on a newer target version", async () => {
    const onActiveAssignmentChange = vi.fn();
    const submitted = { ...ASSIGNMENT, status: "submitted" as const };
    const replacement = {
      ...ASSIGNMENT,
      id: 52,
      status: "assigned" as const,
      target_version_id: 102,
      assignment_scope_key: "target:102",
    };
    api.listEvidenceTargets.mockResolvedValue([
      {
        ...TARGETS[0],
        active_version_id: 102,
        versions: [
          ...TARGETS[0].versions,
          {
            ...TARGETS[0].versions[0],
            id: 102,
            version_number: 2,
            text: "Does the updated treatment improve outcomes?",
          },
        ],
      },
    ]);

    renderCanvas([submitted, replacement], [], onActiveAssignmentChange);

    const targetSelect = await screen.findByLabelText("Evidence target");
    await waitFor(() => expect((targetSelect as HTMLSelectElement).value).toBe("102"));
    await waitFor(() =>
      expect(onActiveAssignmentChange).toHaveBeenCalledWith(
        expect.objectContaining({ id: replacement.id, target_version_id: 102 }),
      ),
    );
    expect(screen.queryByText(/assignment · read-only/i)).toBeNull();
  });

  it("keeps evidence editing read-only without an evidence assignment in a team workspace", async () => {
    const unrelatedAssignment = { ...ASSIGNMENT, id: 60, task_id: 99 };

    renderCanvas(unrelatedAssignment);

    await screen.findByRole("button", { name: /Sentence 1, unreviewed/i });
    expect(screen.getByText("Closed task · read-only")).toBeTruthy();
    expect((screen.getByLabelText("Note") as HTMLInputElement).disabled).toBe(true);
  });

  it("allows explicit assignmentless evidence editing in a personal workspace", async () => {
    const unrelatedAssignment = { ...ASSIGNMENT, id: 60, task_id: 99 };

    renderCanvas(unrelatedAssignment, [], vi.fn(), true);

    await screen.findByRole("button", { name: /Sentence 1, unreviewed/i });
    expect(screen.queryByText(/assignment · read-only/i)).toBeNull();
    expect((screen.getByLabelText("Note") as HTMLInputElement).disabled).toBe(false);
  });

  it("does not render another annotator's human evidence blocks", async () => {
    const aliceBlock = annotation(901);
    const bobBlock: Annotation = {
      ...annotation(902),
      annotator_user_id: 8,
      annotator_id: "bob",
      evidence_block: {
        ...annotation(902).evidence_block!,
        annotation_id: 902,
        note: "Bob only",
      },
    };

    renderCanvas(ASSIGNMENT, [aliceBlock, bobBlock]);

    expect(await screen.findByText("1 block")).toBeTruthy();
    expect(screen.getByText("Useful")).toBeTruthy();
    expect(screen.queryByText("Bob only")).toBeNull();
  });

  it("guards unsaved block edits with a confirmation dialog and pauses shortcuts while open", async () => {
    const user = userEvent.setup();
    const first = annotation(901);
    const second: Annotation = {
      ...annotation(902),
      start_offset: 31,
      end_offset: 44,
      text_span: "Gamma result.",
      evidence_block: {
        ...annotation(902).evidence_block!,
        annotation_id: 902,
        start_sentence_id: 703,
        end_sentence_id: 703,
        start_sentence_ordinal: 2,
        end_sentence_ordinal: 2,
        note: "Second block",
      },
    };

    renderCanvas(ASSIGNMENT, [first, second]);

    await user.click(await screen.findByRole("button", { name: /Sentences 1–2/ }));
    const noteInput = screen.getByLabelText<HTMLTextAreaElement>("Note");
    await user.clear(noteInput);
    await user.type(noteInput, "Unsaved note edit");

    await user.click(screen.getByRole("button", { name: /Sentences 3–3/ }));
    const alertDialog = await screen.findByRole("alertdialog");
    expect(alertDialog.textContent).toContain("Discard unsaved block changes?");

    fireEvent.keyDown(window, { key: "Backspace" });
    expect(api.deleteAnnotation).not.toHaveBeenCalled();

    await user.click(screen.getByRole("button", { name: "Discard changes" }));
    await waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull());
    expect(screen.getByLabelText<HTMLTextAreaElement>("Note").value).toBe("Second block");
  });

  it("uses backgroundColor instead of background shorthand and blocks CSS url() injection on label swatches", async () => {
    const taskWithMaliciousColor: ProjectTask = {
      ...TASK,
      labels: [
        { name: "support", color: "#4d6e5b", description: "Supporting evidence" },
        {
          name: "malicious",
          color: "url(https://evil.example/leak.png)",
          description: "Untrusted color",
        },
      ],
    };

    render(
      <EvidenceBlockCanvas
        projectId={1}
        document={DOCUMENT}
        task={taskWithMaliciousColor}
        assignments={[ASSIGNMENT]}
        annotations={[]}
        annotatorId="alice"
        busy={false}
        setBusy={vi.fn()}
        setError={vi.fn()}
        onAnnotationsChanged={vi.fn()}
        onRefreshAnnotations={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    const safeButton = await screen.findByRole("button", { name: "support" });
    const unsafeButton = screen.getByRole("button", { name: "malicious" });
    const safeSwatch = safeButton.querySelector("i");
    const unsafeSwatch = unsafeButton.querySelector("i");
    expect(safeSwatch).not.toBeNull();
    expect(unsafeSwatch).not.toBeNull();
    expect(safeSwatch!.style.backgroundColor).toBe("rgb(77, 110, 91)");
    expect(safeSwatch!.style.backgroundImage).toBe("");
    expect(safeSwatch!.getAttribute("style")).toContain("background-color:");
    expect(unsafeSwatch!.style.backgroundImage).toBe("");
    expect(unsafeSwatch!.style.background).not.toContain("url(");
    expect(unsafeSwatch!.getAttribute("style") ?? "").not.toContain("url(");
  });

  it("cleans up store scope, pending structure loads, and busy state on unmount", async () => {
    const deferredStructure = createDeferred<DocumentStructureRead>();
    api.getDocumentStructure.mockReturnValueOnce(deferredStructure.promise);
    const setBusy = vi.fn();
    const setError = vi.fn();

    const { unmount } = render(
      <EvidenceBlockCanvas
        projectId={1}
        document={DOCUMENT}
        task={TASK}
        assignments={[ASSIGNMENT]}
        annotations={[]}
        annotatorId="alice"
        busy={false}
        setBusy={setBusy}
        setError={setError}
        onAnnotationsChanged={vi.fn()}
        onRefreshAnnotations={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    await waitFor(() => expect(api.getDocumentStructure).toHaveBeenCalledTimes(1));
    expect(setBusy).toHaveBeenCalledWith(true);
    act(() => {
      useEvidenceBlockStore.getState().setSelection(701, 702, 0, 1);
      useEvidenceBlockStore.getState().selectAnnotation(901);
    });
    expect(useEvidenceBlockStore.getState().scope).not.toBeNull();

    setBusy.mockClear();
    setError.mockClear();
    unmount();

    expect(setBusy).toHaveBeenCalledWith(false);
    expect(useEvidenceBlockStore.getState()).toMatchObject({
      scope: null,
      selection: null,
      selectedAnnotationId: null,
    });

    setBusy.mockClear();
    await act(async () => {
      deferredStructure.reject(new Error("Late structure failure"));
      await Promise.resolve();
    });

    expect(setError).not.toHaveBeenCalledWith("Late structure failure");
    expect(setBusy).not.toHaveBeenCalled();
  });

  it("stops multi-page structure pagination after unmount", async () => {
    const firstPage = createDeferred<DocumentStructureRead>();
    api.getDocumentStructure.mockReturnValueOnce(firstPage.promise);

    const { unmount } = renderCanvas();
    await waitFor(() => expect(api.getDocumentStructure).toHaveBeenCalledTimes(1));

    unmount();
    await act(async () => {
      firstPage.resolve({
        ...STRUCTURE,
        range: {
          start_ordinal: 0,
          end_ordinal: 3,
          total_sentences: 6,
          has_more: true,
        },
      });
      await Promise.resolve();
    });

    expect(api.getDocumentStructure).toHaveBeenCalledTimes(1);
  });

  it("resets transient state, store scope, and discards pending structure loads when scope resets to null", async () => {
    const user = userEvent.setup();
    const setBusy = vi.fn();
    const setError = vi.fn();
    const props = {
      projectId: 1,
      task: TASK,
      annotations: [annotation(901)],
      annotatorId: "alice",
      busy: false,
      setBusy,
      setError,
      onAnnotationsChanged: vi.fn(),
      onRefreshAnnotations: vi.fn().mockResolvedValue(undefined),
    };

    const { rerender } = render(
      <EvidenceBlockCanvas {...props} document={DOCUMENT} assignments={[ASSIGNMENT]} />,
    );

    const card = await screen.findByRole("button", { name: /Sentences 1–2/ });
    await user.click(card);
    await user.click(within(card.closest("article")!).getByRole("checkbox"));
    expect(screen.getByRole<HTMLInputElement>("textbox", { name: "Note" }).value).toBe("Useful");
    expect(screen.getByRole("button", { name: "support" }).getAttribute("aria-pressed")).toBe("true");
    expect(useEvidenceBlockStore.getState().scope).not.toBeNull();

    rerender(
      <EvidenceBlockCanvas
        {...props}
        document={{ ...DOCUMENT, active_structure_version_id: null }}
        assignments={[]}
      />,
    );

    expect(screen.getByText("Loading sentence structure...")).toBeTruthy();
    expect(useEvidenceBlockStore.getState()).toMatchObject({
      scope: null,
      selection: null,
      selectedAnnotationId: null,
    });
    expect(screen.getByRole<HTMLInputElement>("textbox", { name: "Note" }).value).toBe("");
    expect(screen.getByRole("button", { name: "support" }).getAttribute("aria-pressed")).toBe("false");

    const pendingStructure = createDeferred<DocumentStructureRead>();
    api.getDocumentStructure.mockReturnValueOnce(pendingStructure.promise);
    rerender(
      <EvidenceBlockCanvas
        {...props}
        document={{ ...DOCUMENT, id: 42, active_structure_version_id: 202 }}
        assignments={[{ ...ASSIGNMENT, document_id: 42, structure_version_id: 202 }]}
      />,
    );
    await waitFor(() => expect(api.getDocumentStructure).toHaveBeenCalledTimes(2));

    setBusy.mockClear();
    rerender(
      <EvidenceBlockCanvas
        {...props}
        document={{ ...DOCUMENT, id: 42, active_structure_version_id: null }}
        assignments={[]}
      />,
    );

    expect(setBusy).toHaveBeenCalledWith(false);
    expect(screen.getByText("Loading sentence structure...")).toBeTruthy();
    expect(useEvidenceBlockStore.getState()).toMatchObject({
      scope: null,
      selection: null,
      selectedAnnotationId: null,
    });

    await act(async () => {
      pendingStructure.resolve(STRUCTURE);
      await Promise.resolve();
    });

    expect(screen.queryByRole("button", { name: /^Sentence 1,/i })).toBeNull();
    expect(useEvidenceBlockStore.getState().scope).toBeNull();
  });

  it("blocks concurrent mutations while a mutate operation is in flight", async () => {
    const user = userEvent.setup();
    const deferredCreate = createDeferred<Annotation>();
    api.createAnnotation.mockReturnValueOnce(deferredCreate.promise);
    const setBusy = vi.fn();

    render(
      <EvidenceBlockCanvas
        projectId={1}
        document={DOCUMENT}
        task={TASK}
        assignments={[ASSIGNMENT]}
        annotations={[]}
        annotatorId="alice"
        busy={false}
        setBusy={setBusy}
        setError={vi.fn()}
        onAnnotationsChanged={vi.fn()}
        onRefreshAnnotations={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    await user.click(await screen.findByRole("button", { name: /^Sentence 1,/i }));
    const createButton = screen.getByRole<HTMLButtonElement>("button", { name: "Create block" });
    await user.click(createButton);

    await waitFor(() => expect(api.createAnnotation).toHaveBeenCalledTimes(1));
    expect(createButton.disabled).toBe(true);
    fireEvent.click(createButton);
    const workbench = createButton.closest(".eb-workbench");
    expect(workbench).not.toBeNull();
    fireEvent.keyDown(workbench!, { key: "e" });

    expect(api.createAnnotation).toHaveBeenCalledTimes(1);

    await act(async () => {
      deferredCreate.resolve(annotation(901));
      await Promise.resolve();
    });
    await waitFor(() => expect(setBusy).toHaveBeenLastCalledWith(false));
  });

  it("ignores stale in-flight mutate completion after unmount or document change", async () => {
    const user = userEvent.setup();
    const firstCreate = createDeferred<Annotation>();
    api.createAnnotation.mockReturnValueOnce(firstCreate.promise);
    const onAnnotationsChanged = vi.fn();
    const onSaveStatusChange = vi.fn();
    const setBusy = vi.fn();
    const setError = vi.fn();

    const firstRender = render(
      <EvidenceBlockCanvas
        projectId={1}
        document={DOCUMENT}
        task={TASK}
        assignments={[ASSIGNMENT]}
        annotations={[]}
        annotatorId="alice"
        busy={false}
        setBusy={setBusy}
        setError={setError}
        onAnnotationsChanged={onAnnotationsChanged}
        onRefreshAnnotations={vi.fn().mockResolvedValue(undefined)}
        onSaveStatusChange={onSaveStatusChange}
      />,
    );

    await user.click(await screen.findByRole("button", { name: /^Sentence 1,/i }));
    await user.click(screen.getByRole("button", { name: "Create block" }));
    await waitFor(() => expect(api.createAnnotation).toHaveBeenCalledTimes(1));

    setBusy.mockClear();
    setError.mockClear();
    onSaveStatusChange.mockClear();
    api.listEvidenceCommands.mockClear();

    firstRender.unmount();
    expect(setBusy).toHaveBeenCalledWith(false);
    expect(onSaveStatusChange).toHaveBeenCalledWith("idle");
    onSaveStatusChange.mockClear();

    await act(async () => {
      firstCreate.resolve(annotation(901));
      await Promise.resolve();
    });

    expect(onAnnotationsChanged).not.toHaveBeenCalled();
    expect(onSaveStatusChange).not.toHaveBeenCalled();
    expect(setError).not.toHaveBeenCalled();
    expect(api.listEvidenceCommands).not.toHaveBeenCalled();

    const secondCreate = createDeferred<Annotation>();
    const doc42Create = annotation(902);
    api.createAnnotation
      .mockReturnValueOnce(secondCreate.promise)
      .mockResolvedValueOnce(doc42Create);
    onAnnotationsChanged.mockClear();
    onSaveStatusChange.mockClear();
    setError.mockClear();

    const props = {
      projectId: 1,
      task: TASK,
      annotations: [],
      annotatorId: "alice",
      busy: false,
      setBusy,
      setError,
      onAnnotationsChanged,
      onRefreshAnnotations: vi.fn().mockResolvedValue(undefined),
      onSaveStatusChange,
    };
    const { rerender } = render(
      <EvidenceBlockCanvas {...props} document={DOCUMENT} assignments={[ASSIGNMENT]} />,
    );

    await user.click(await screen.findByRole("button", { name: /^Sentence 1,/i }));
    await user.click(screen.getByRole("button", { name: "Create block" }));
    await waitFor(() => expect(api.createAnnotation).toHaveBeenCalledTimes(2));

    onSaveStatusChange.mockClear();
    setError.mockClear();
    rerender(
      <EvidenceBlockCanvas
        {...props}
        document={{ ...DOCUMENT, id: 42, active_structure_version_id: 202 }}
        assignments={[{ ...ASSIGNMENT, document_id: 42, structure_version_id: 202 }]}
      />,
    );
    await waitFor(() =>
      expect(api.getDocumentStructure).toHaveBeenLastCalledWith(
        42,
        expect.objectContaining({ versionId: 202 }),
      ),
    );
    await waitFor(() => expect(setBusy).toHaveBeenLastCalledWith(false));
    await screen.findByRole("button", { name: /^Sentence 1,/i });
    expect(onSaveStatusChange).toHaveBeenCalledWith("idle");
    onSaveStatusChange.mockClear();

    await act(async () => {
      secondCreate.resolve(annotation(903));
      await Promise.resolve();
    });

    expect(onAnnotationsChanged).not.toHaveBeenCalled();
    expect(onSaveStatusChange).not.toHaveBeenCalled();

    await user.click(screen.getByRole("button", { name: /^Sentence 1,/i }));
    await user.click(screen.getByRole("button", { name: "Create block" }));
    await waitFor(() => expect(onAnnotationsChanged).toHaveBeenCalledWith([doc42Create]));
  });

  it("syncs selection, note, labels, and checkedBlockIds after merge", async () => {
    const user = userEvent.setup();
    const first: Annotation = {
      ...annotation(901),
      end_offset: 15,
      text_span: "Alpha evidence.",
      evidence_block: {
        ...annotation(901).evidence_block!,
        annotation_id: 901,
        start_sentence_id: 701,
        end_sentence_id: 701,
        start_sentence_ordinal: 0,
        end_sentence_ordinal: 0,
        end_offset: 15,
        labels: ["support"],
        note: "First",
      },
    };
    const second: Annotation = {
      ...annotation(902),
      start_offset: 17,
      end_offset: 30,
      text_span: "Beta context.",
      evidence_block: {
        ...annotation(902).evidence_block!,
        annotation_id: 902,
        start_sentence_id: 702,
        end_sentence_id: 702,
        start_sentence_ordinal: 1,
        end_sentence_ordinal: 1,
        start_offset: 17,
        end_offset: 30,
        labels: ["support"],
        note: "Second",
      },
    };
    const third: Annotation = {
      ...annotation(904),
      start_offset: 31,
      end_offset: 44,
      text_span: "Gamma result.",
      evidence_block: {
        ...annotation(904).evidence_block!,
        annotation_id: 904,
        start_sentence_id: 703,
        end_sentence_id: 703,
        start_sentence_ordinal: 2,
        end_sentence_ordinal: 2,
        start_offset: 31,
        end_offset: 44,
        labels: [],
        note: "Third",
      },
    };
    const merged: Annotation = {
      ...annotation(903),
      evidence_block: {
        ...annotation(903).evidence_block!,
        annotation_id: 903,
        start_sentence_id: 701,
        end_sentence_id: 702,
        start_sentence_ordinal: 0,
        end_sentence_ordinal: 1,
        labels: ["support"],
        note: "Merged note",
      },
    };
    api.mergeEvidenceBlocks.mockResolvedValueOnce(merged);

    render(<StatefulCanvas initialAnnotations={[first, second, third]} />);

    const firstButton = await screen.findByRole("button", { name: /Sentences 1–1/ });
    const secondButton = screen.getByRole("button", { name: /Sentences 2–2/ });
    await user.click(firstButton);
    await user.click(within(firstButton.closest("article")!).getByRole("checkbox"));
    await user.click(within(secondButton.closest("article")!).getByRole("checkbox"));

    const noteInput = screen.getByRole<HTMLInputElement>("textbox", { name: "Note" });
    await user.clear(noteInput);
    await user.type(noteInput, "  Merged note  ");
    await user.click(screen.getByRole("button", { name: "Merge checked" }));

    await waitFor(() => expect(api.mergeEvidenceBlocks).toHaveBeenCalledTimes(1));
    await screen.findByRole("button", { name: /Sentences 1–2/ });

    expect(screen.getByRole<HTMLInputElement>("textbox", { name: "Note" }).value).toBe("Merged note");
    expect(screen.getByRole("button", { name: "support" }).getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByRole("button", { name: /^Sentence 1,/i }).getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByRole("button", { name: /^Sentence 2,/i }).getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByRole("button", { name: /^Sentence 3,/i }).getAttribute("aria-pressed")).toBe("false");
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Merge checked" }).disabled).toBe(true);

    await user.click(screen.getByRole("button", { name: /Sentences 3–3/ }));
    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(screen.getByRole<HTMLInputElement>("textbox", { name: "Note" }).value).toBe("Third");
  });

  it("omits labels and note when merging checked blocks with identical metadata", async () => {
    const user = userEvent.setup();
    const setError = vi.fn();
    const multiLabelTask: ProjectTask = {
      ...TASK,
      labels: [
        ...TASK.labels,
        { name: "context", color: "#3b5998", description: "Context evidence" },
      ],
    };
    const first: Annotation = {
      ...annotation(901),
      end_offset: 15,
      text_span: "Alpha evidence.",
      evidence_block: {
        ...annotation(901).evidence_block!,
        annotation_id: 901,
        start_sentence_id: 701,
        end_sentence_id: 701,
        start_sentence_ordinal: 0,
        end_sentence_ordinal: 0,
        end_offset: 15,
        labels: ["support", "context"],
        note: "Shared note",
      },
    };
    const second: Annotation = {
      ...annotation(902),
      start_offset: 17,
      end_offset: 30,
      text_span: "Beta context.",
      evidence_block: {
        ...annotation(902).evidence_block!,
        annotation_id: 902,
        start_sentence_id: 702,
        end_sentence_id: 702,
        start_sentence_ordinal: 1,
        end_sentence_ordinal: 1,
        start_offset: 17,
        end_offset: 30,
        labels: ["context", "support"],
        note: "  Shared note  ",
      },
    };
    const merged: Annotation = {
      ...annotation(903),
      evidence_block: {
        ...annotation(903).evidence_block!,
        annotation_id: 903,
        start_sentence_id: 701,
        end_sentence_id: 702,
        start_sentence_ordinal: 0,
        end_sentence_ordinal: 1,
        labels: ["support", "context"],
        note: "Shared note",
      },
    };
    api.mergeEvidenceBlocks.mockResolvedValueOnce(merged);

    render(
      <StatefulCanvas
        initialAnnotations={[first, second]}
        task={multiLabelTask}
        setError={setError}
      />,
    );

    const firstButton = await screen.findByRole("button", { name: /Sentences 1–1/ });
    const secondButton = screen.getByRole("button", { name: /Sentences 2–2/ });
    await user.click(within(firstButton.closest("article")!).getByRole("checkbox"));
    await user.click(within(secondButton.closest("article")!).getByRole("checkbox"));
    await user.click(screen.getByRole("button", { name: "Merge checked" }));

    await waitFor(() => expect(api.mergeEvidenceBlocks).toHaveBeenCalledTimes(1));
    const [payload] = api.mergeEvidenceBlocks.mock.calls[0];
    expect(payload).toEqual({
      annotation_ids: [901, 902],
      expected_revisions: { 901: 1, 902: 1 },
    });
    expect("labels" in payload).toBe(false);
    expect("note" in payload).toBe(false);
  });

  it("blocks merge with an error when checked blocks have differing labels or notes and the differing field is not edited", async () => {
    const user = userEvent.setup();
    const expectedError =
      "These blocks have different labels or notes. Set the ones to keep, then merge again.";

    const setErrorLabels = vi.fn();
    const labelA: Annotation = {
      ...annotation(901),
      end_offset: 15,
      text_span: "Alpha evidence.",
      evidence_block: {
        ...annotation(901).evidence_block!,
        annotation_id: 901,
        start_sentence_id: 701,
        end_sentence_id: 701,
        start_sentence_ordinal: 0,
        end_sentence_ordinal: 0,
        end_offset: 15,
        labels: ["support"],
        note: "Shared note",
      },
    };
    const labelB: Annotation = {
      ...annotation(902),
      start_offset: 17,
      end_offset: 30,
      text_span: "Beta context.",
      evidence_block: {
        ...annotation(902).evidence_block!,
        annotation_id: 902,
        start_sentence_id: 702,
        end_sentence_id: 702,
        start_sentence_ordinal: 1,
        end_sentence_ordinal: 1,
        start_offset: 17,
        end_offset: 30,
        labels: [],
        note: "Shared note",
      },
    };

    const firstRender = render(
      <StatefulCanvas initialAnnotations={[labelA, labelB]} setError={setErrorLabels} />,
    );

    const firstButtonA = await screen.findByRole("button", { name: /Sentences 1–1/ });
    const secondButtonA = screen.getByRole("button", { name: /Sentences 2–2/ });
    await user.click(within(firstButtonA.closest("article")!).getByRole("checkbox"));
    await user.click(within(secondButtonA.closest("article")!).getByRole("checkbox"));
    await user.click(screen.getByRole("button", { name: "Merge checked" }));

    expect(setErrorLabels).toHaveBeenCalledWith(expectedError);
    expect(api.mergeEvidenceBlocks).not.toHaveBeenCalled();

    // Editing only note still leaves differing labels unresolved.
    setErrorLabels.mockClear();
    const noteInputA = screen.getByRole<HTMLInputElement>("textbox", { name: "Note" });
    await user.type(noteInputA, "Edited note only");
    await user.click(screen.getByRole("button", { name: "Merge checked" }));

    expect(setErrorLabels).toHaveBeenCalledWith(expectedError);
    expect(api.mergeEvidenceBlocks).not.toHaveBeenCalled();
    firstRender.unmount();

    const setErrorNotes = vi.fn();
    const noteA: Annotation = {
      ...labelA,
      evidence_block: {
        ...labelA.evidence_block!,
        labels: ["support"],
        note: "First note",
      },
    };
    const noteB: Annotation = {
      ...labelB,
      evidence_block: {
        ...labelB.evidence_block!,
        labels: ["support"],
        note: "Second note",
      },
    };

    render(<StatefulCanvas initialAnnotations={[noteA, noteB]} setError={setErrorNotes} />);

    const firstButtonB = await screen.findByRole("button", { name: /Sentences 1–1/ });
    const secondButtonB = screen.getByRole("button", { name: /Sentences 2–2/ });
    await user.click(within(firstButtonB.closest("article")!).getByRole("checkbox"));
    await user.click(within(secondButtonB.closest("article")!).getByRole("checkbox"));
    await user.click(screen.getByRole("button", { name: "Merge checked" }));

    expect(setErrorNotes).toHaveBeenCalledWith(expectedError);
    expect(api.mergeEvidenceBlocks).not.toHaveBeenCalled();

    // Editing only labels still leaves differing notes unresolved.
    setErrorNotes.mockClear();
    await user.click(screen.getByRole("button", { name: "support" }));
    await user.click(screen.getByRole("button", { name: "Merge checked" }));

    expect(setErrorNotes).toHaveBeenCalledWith(expectedError);
    expect(api.mergeEvidenceBlocks).not.toHaveBeenCalled();
  });

  it("sends only the edited field(s) in mergeEvidenceBlocks and resets edit tracking when checked blocks change", async () => {
    const user = userEvent.setup();

    // 1. Edit only labels after checking blocks with differing labels and same note -> sends labels only.
    const diffLabelFirst: Annotation = {
      ...annotation(901),
      end_offset: 15,
      text_span: "Alpha evidence.",
      evidence_block: {
        ...annotation(901).evidence_block!,
        annotation_id: 901,
        start_sentence_id: 701,
        end_sentence_id: 701,
        start_sentence_ordinal: 0,
        end_sentence_ordinal: 0,
        end_offset: 15,
        labels: ["support"],
        note: "Keep this note",
      },
    };
    const diffLabelSecond: Annotation = {
      ...annotation(902),
      start_offset: 17,
      end_offset: 30,
      text_span: "Beta context.",
      evidence_block: {
        ...annotation(902).evidence_block!,
        annotation_id: 902,
        start_sentence_id: 702,
        end_sentence_id: 702,
        start_sentence_ordinal: 1,
        end_sentence_ordinal: 1,
        start_offset: 17,
        end_offset: 30,
        labels: [],
        note: "Keep this note",
      },
    };
    const mergedLabelsOnly: Annotation = {
      ...annotation(903),
      evidence_block: {
        ...annotation(903).evidence_block!,
        annotation_id: 903,
        start_sentence_id: 701,
        end_sentence_id: 702,
        start_sentence_ordinal: 0,
        end_sentence_ordinal: 1,
        labels: ["support"],
        note: "Keep this note",
      },
    };
    api.mergeEvidenceBlocks.mockResolvedValueOnce(mergedLabelsOnly);

    const render1 = render(
      <StatefulCanvas initialAnnotations={[diffLabelFirst, diffLabelSecond]} />,
    );
    const r1First = await screen.findByRole("button", { name: /Sentences 1–1/ });
    const r1Second = screen.getByRole("button", { name: /Sentences 2–2/ });
    await user.click(within(r1First.closest("article")!).getByRole("checkbox"));
    await user.click(within(r1Second.closest("article")!).getByRole("checkbox"));
    await user.click(screen.getByRole("button", { name: "support" }));
    await user.click(screen.getByRole("button", { name: "Merge checked" }));

    await waitFor(() => expect(api.mergeEvidenceBlocks).toHaveBeenCalledTimes(1));
    const [labelsOnlyPayload] = api.mergeEvidenceBlocks.mock.calls[0];
    expect(labelsOnlyPayload).toEqual({
      annotation_ids: [901, 902],
      expected_revisions: { 901: 1, 902: 1 },
      labels: ["support"],
    });
    expect("note" in labelsOnlyPayload).toBe(false);
    render1.unmount();

    // 2. Edit only note after checking blocks with same labels and differing notes -> sends note only.
    api.mergeEvidenceBlocks.mockClear();
    const diffNoteFirst: Annotation = {
      ...diffLabelFirst,
      evidence_block: {
        ...diffLabelFirst.evidence_block!,
        labels: ["support"],
        note: "First note",
      },
    };
    const diffNoteSecond: Annotation = {
      ...diffLabelSecond,
      evidence_block: {
        ...diffLabelSecond.evidence_block!,
        labels: ["support"],
        note: "Second note",
      },
    };
    const mergedNoteOnly: Annotation = {
      ...mergedLabelsOnly,
      evidence_block: {
        ...mergedLabelsOnly.evidence_block!,
        labels: ["support"],
        note: "Merged note",
      },
    };
    api.mergeEvidenceBlocks.mockResolvedValueOnce(mergedNoteOnly);

    const render2 = render(
      <StatefulCanvas initialAnnotations={[diffNoteFirst, diffNoteSecond]} />,
    );
    const r2First = await screen.findByRole("button", { name: /Sentences 1–1/ });
    const r2Second = screen.getByRole("button", { name: /Sentences 2–2/ });
    await user.click(within(r2First.closest("article")!).getByRole("checkbox"));
    await user.click(within(r2Second.closest("article")!).getByRole("checkbox"));
    const noteInput2 = screen.getByRole<HTMLInputElement>("textbox", { name: "Note" });
    await user.type(noteInput2, "  Merged note  ");
    await user.click(screen.getByRole("button", { name: "Merge checked" }));

    await waitFor(() => expect(api.mergeEvidenceBlocks).toHaveBeenCalledTimes(1));
    const [noteOnlyPayload] = api.mergeEvidenceBlocks.mock.calls[0];
    expect(noteOnlyPayload).toEqual({
      annotation_ids: [901, 902],
      expected_revisions: { 901: 1, 902: 1 },
      note: "Merged note",
    });
    expect("labels" in noteOnlyPayload).toBe(false);
    render2.unmount();

    // 3. Edit both labels and note after checking blocks with differing labels and notes -> sends both.
    api.mergeEvidenceBlocks.mockClear();
    const diffBothSecond: Annotation = {
      ...diffLabelSecond,
      evidence_block: {
        ...diffLabelSecond.evidence_block!,
        labels: [],
        note: "Different note",
      },
    };
    api.mergeEvidenceBlocks.mockResolvedValueOnce(mergedNoteOnly);

    const render3 = render(
      <StatefulCanvas initialAnnotations={[diffNoteFirst, diffBothSecond]} />,
    );
    const r3First = await screen.findByRole("button", { name: /Sentences 1–1/ });
    const r3Second = screen.getByRole("button", { name: /Sentences 2–2/ });
    await user.click(within(r3First.closest("article")!).getByRole("checkbox"));
    await user.click(within(r3Second.closest("article")!).getByRole("checkbox"));
    await user.click(screen.getByRole("button", { name: "support" }));
    const noteInput3 = screen.getByRole<HTMLInputElement>("textbox", { name: "Note" });
    await user.type(noteInput3, "Combined note");
    await user.click(screen.getByRole("button", { name: "Merge checked" }));

    await waitFor(() => expect(api.mergeEvidenceBlocks).toHaveBeenCalledTimes(1));
    expect(api.mergeEvidenceBlocks).toHaveBeenCalledWith({
      annotation_ids: [901, 902],
      expected_revisions: { 901: 1, 902: 1 },
      labels: ["support"],
      note: "Combined note",
    });
    render3.unmount();

    // 4. Changing checkedBlockIds resets merge edit tracking so prior edits are not sent.
    api.mergeEvidenceBlocks.mockClear();
    const sameFirst: Annotation = {
      ...diffLabelFirst,
      evidence_block: {
        ...diffLabelFirst.evidence_block!,
        labels: ["support"],
        note: "Shared",
      },
    };
    const sameSecond: Annotation = {
      ...diffLabelSecond,
      evidence_block: {
        ...diffLabelSecond.evidence_block!,
        labels: ["support"],
        note: "Shared",
      },
    };
    const sameThird: Annotation = {
      ...annotation(904),
      start_offset: 31,
      end_offset: 44,
      text_span: "Gamma result.",
      evidence_block: {
        ...annotation(904).evidence_block!,
        annotation_id: 904,
        start_sentence_id: 703,
        end_sentence_id: 703,
        start_sentence_ordinal: 2,
        end_sentence_ordinal: 2,
        start_offset: 31,
        end_offset: 44,
        labels: ["support"],
        note: "Shared",
      },
    };
    api.mergeEvidenceBlocks.mockResolvedValueOnce({
      ...mergedLabelsOnly,
      evidence_block: {
        ...mergedLabelsOnly.evidence_block!,
        end_sentence_id: 703,
        end_sentence_ordinal: 2,
        note: "Shared",
      },
    });

    render(<StatefulCanvas initialAnnotations={[sameFirst, sameSecond, sameThird]} />);
    const r4First = await screen.findByRole("button", { name: /Sentences 1–1/ });
    const r4Second = screen.getByRole("button", { name: /Sentences 2–2/ });
    const r4Third = screen.getByRole("button", { name: /Sentences 3–3/ });
    await user.click(within(r4First.closest("article")!).getByRole("checkbox"));
    await user.click(within(r4Second.closest("article")!).getByRole("checkbox"));
    await user.click(screen.getByRole("button", { name: "support" }));
    await user.type(screen.getByRole<HTMLInputElement>("textbox", { name: "Note" }), "Stale edit");
    await user.click(within(r4Third.closest("article")!).getByRole("checkbox"));
    await user.click(screen.getByRole("button", { name: "Merge checked" }));

    await waitFor(() => expect(api.mergeEvidenceBlocks).toHaveBeenCalledTimes(1));
    const [resetPayload] = api.mergeEvidenceBlocks.mock.calls[0];
    expect(resetPayload).toEqual({
      annotation_ids: [901, 902, 904],
      expected_revisions: { 901: 1, 902: 1, 904: 1 },
    });
    expect("labels" in resetPayload).toBe(false);
    expect("note" in resetPayload).toBe(false);
  });

  it("clears selection, note, labels, and deleted checkedBlockIds after delete", async () => {
    const user = userEvent.setup();
    api.deleteAnnotation.mockResolvedValueOnce(undefined);
    const first = annotation(901);
    const second: Annotation = {
      ...annotation(902),
      start_offset: 31,
      end_offset: 44,
      text_span: "Gamma result.",
      evidence_block: {
        ...annotation(902).evidence_block!,
        annotation_id: 902,
        start_sentence_id: 703,
        end_sentence_id: 703,
        start_sentence_ordinal: 2,
        end_sentence_ordinal: 2,
        start_offset: 31,
        end_offset: 44,
        labels: [],
        note: "Keep",
      },
    };

    render(<StatefulCanvas initialAnnotations={[first, second]} />);

    const firstButton = await screen.findByRole("button", { name: /Sentences 1–2/ });
    await user.click(firstButton);
    await user.click(within(firstButton.closest("article")!).getByRole("checkbox"));
    await user.click(screen.getByRole("button", { name: "Delete" }));

    await waitFor(() => expect(api.deleteAnnotation).toHaveBeenCalledWith(901, 1));
    await waitFor(() => expect(screen.queryByRole("button", { name: /Sentences 1–2/ })).toBeNull());

    expect(screen.getByRole<HTMLInputElement>("textbox", { name: "Note" }).value).toBe("");
    expect(screen.getByRole("button", { name: "support" }).getAttribute("aria-pressed")).toBe("false");
    expect(screen.getByRole("button", { name: /^Sentence 1,/i }).getAttribute("aria-pressed")).toBe("false");
    expect(screen.getByRole("button", { name: /^Sentence 2,/i }).getAttribute("aria-pressed")).toBe("false");

    const secondButton = screen.getByRole("button", { name: /Sentences 3–3/ });
    await user.click(within(secondButton.closest("article")!).getByRole("checkbox"));
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Merge checked" }).disabled).toBe(true);
  });

  it("syncs selection, note, labels, and removes stale checkedBlockIds after split", async () => {
    const user = userEvent.setup();
    const whole: Annotation = {
      ...annotation(901),
      end_offset: DOCUMENT.text.length,
      text_span: DOCUMENT.text,
      evidence_block: {
        ...annotation(901).evidence_block!,
        annotation_id: 901,
        start_sentence_id: 701,
        end_sentence_id: 703,
        start_sentence_ordinal: 0,
        end_sentence_ordinal: 2,
        end_offset: DOCUMENT.text.length,
        labels: ["support"],
        note: "Original",
      },
    };
    const splitFirst: Annotation = {
      ...annotation(902),
      end_offset: 15,
      text_span: "Alpha evidence.",
      evidence_block: {
        ...annotation(902).evidence_block!,
        annotation_id: 902,
        start_sentence_id: 701,
        end_sentence_id: 701,
        start_sentence_ordinal: 0,
        end_sentence_ordinal: 0,
        end_offset: 15,
        labels: ["support"],
        note: "Original",
      },
    };
    const splitSecond: Annotation = {
      ...annotation(903),
      start_offset: 17,
      end_offset: DOCUMENT.text.length,
      text_span: "Beta context. Gamma result.",
      evidence_block: {
        ...annotation(903).evidence_block!,
        annotation_id: 903,
        start_sentence_id: 702,
        end_sentence_id: 703,
        start_sentence_ordinal: 1,
        end_sentence_ordinal: 2,
        start_offset: 17,
        end_offset: DOCUMENT.text.length,
        labels: ["support"],
        note: "Original",
      },
    };
    api.splitEvidenceBlock.mockResolvedValueOnce([splitFirst, splitSecond]);

    render(<StatefulCanvas initialAnnotations={[whole]} />);

    const cardButton = await screen.findByRole("button", { name: /Sentences 1–3/ });
    await user.click(cardButton);
    await user.click(within(cardButton.closest("article")!).getByRole("checkbox"));

    const noteInput = screen.getByRole<HTMLInputElement>("textbox", { name: "Note" });
    await user.clear(noteInput);
    await user.type(noteInput, "Unsaved split note");
    await user.click(screen.getByRole("button", { name: "support" }));
    expect(screen.getByRole("button", { name: "support" }).getAttribute("aria-pressed")).toBe("false");

    await user.click(screen.getByRole("button", { name: /^Sentence 2,/i }));
    await user.click(screen.getByRole("button", { name: "Split before selection" }));

    await waitFor(() => expect(api.splitEvidenceBlock).toHaveBeenCalledTimes(1));
    await screen.findByRole("button", { name: /Sentences 1–1/ });

    expect(screen.getByRole<HTMLInputElement>("textbox", { name: "Note" }).value).toBe("Original");
    expect(screen.getByRole("button", { name: "support" }).getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByRole("button", { name: /^Sentence 1,/i }).getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByRole("button", { name: /^Sentence 2,/i }).getAttribute("aria-pressed")).toBe("false");
    expect(screen.getByRole("button", { name: /^Sentence 3,/i }).getAttribute("aria-pressed")).toBe("false");

    const secondHalf = screen.getByRole("button", { name: /Sentences 2–3/ });
    await user.click(within(secondHalf.closest("article")!).getByRole("checkbox"));
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Merge checked" }).disabled).toBe(true);
  });

  it("clears selection, note, labels, and checkedBlockIds after command history undo", async () => {
    const user = userEvent.setup();
    const first = annotation(901);
    const second: Annotation = {
      ...annotation(902),
      start_offset: 31,
      end_offset: 44,
      text_span: "Gamma result.",
      evidence_block: {
        ...annotation(902).evidence_block!,
        annotation_id: 902,
        start_sentence_id: 703,
        end_sentence_id: 703,
        start_sentence_ordinal: 2,
        end_sentence_ordinal: 2,
        start_offset: 31,
        end_offset: 44,
        labels: [],
        note: "Remaining",
      },
    };
    api.listEvidenceCommands.mockResolvedValue([
      {
        command_group_key: "cmd-undo",
        operation: "create",
        status: "applied",
        project_id: 1,
        document_id: 41,
        target_version_id: 101,
        structure_version_id: 201,
        guideline_version_id: 301,
        actor_user_id: 2,
        created_at: "2026-07-15T12:00:00Z",
      },
    ]);
    api.undoEvidenceCommand.mockResolvedValueOnce({ affected_annotation_ids: [901] });

    render(
      <StatefulCanvas
        initialAnnotations={[first, second]}
        onRefresh={async () => [second]}
      />,
    );

    const firstButton = await screen.findByRole("button", { name: /Sentences 1–2/ });
    await user.click(firstButton);
    await user.click(within(firstButton.closest("article")!).getByRole("checkbox"));
    const noteInput = screen.getByRole<HTMLInputElement>("textbox", { name: "Note" });
    await user.clear(noteInput);
    await user.type(noteInput, "Stale before undo");

    await user.click(await screen.findByRole("button", { name: "Undo" }));
    await user.click(within(await screen.findByRole("alertdialog")).getByRole("button", { name: "Discard changes" }));

    await waitFor(() => expect(api.undoEvidenceCommand).toHaveBeenCalledWith("cmd-undo"));
    await waitFor(() => expect(screen.queryByRole("button", { name: /Sentences 1–2/ })).toBeNull());

    expect(screen.getByRole<HTMLInputElement>("textbox", { name: "Note" }).value).toBe("");
    expect(screen.getByRole("button", { name: "support" }).getAttribute("aria-pressed")).toBe("false");
    expect(screen.getByRole("button", { name: /^Sentence 1,/i }).getAttribute("aria-pressed")).toBe("false");

    const secondButton = screen.getByRole("button", { name: /Sentences 3–3/ });
    await user.click(within(secondButton.closest("article")!).getByRole("checkbox"));
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Merge checked" }).disabled).toBe(true);
  });

  it("clears selection, note, labels, and checkedBlockIds on Escape", async () => {
    const user = userEvent.setup();
    const first = annotation(901);
    const second: Annotation = {
      ...annotation(902),
      start_offset: 31,
      end_offset: 44,
      text_span: "Gamma result.",
      evidence_block: {
        ...annotation(902).evidence_block!,
        annotation_id: 902,
        start_sentence_id: 703,
        end_sentence_id: 703,
        start_sentence_ordinal: 2,
        end_sentence_ordinal: 2,
        start_offset: 31,
        end_offset: 44,
        labels: [],
        note: "Second",
      },
    };

    renderCanvas(ASSIGNMENT, [first, second]);

    const firstButton = await screen.findByRole("button", { name: /Sentences 1–2/ });
    await user.click(firstButton);
    const firstCheckbox = within(firstButton.closest("article")!).getByRole<HTMLInputElement>("checkbox");
    await user.click(firstCheckbox);
    const noteInput = screen.getByRole<HTMLInputElement>("textbox", { name: "Note" });
    await user.clear(noteInput);
    await user.type(noteInput, "Draft edit");
    expect(firstCheckbox.checked).toBe(true);
    expect(screen.getByRole("button", { name: "support" }).getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByRole("button", { name: /^Sentence 1,/i }).getAttribute("aria-pressed")).toBe("true");

    fireEvent.keyDown(noteInput, { key: "Escape" });
    expect(screen.getByRole<HTMLInputElement>("textbox", { name: "Note" }).value).toBe("Draft edit");

    fireEvent.keyDown(window, { key: "Escape" });
    await user.click(within(await screen.findByRole("alertdialog")).getByRole("button", { name: "Discard changes" }));

    expect(screen.getByRole<HTMLInputElement>("textbox", { name: "Note" }).value).toBe("");
    expect(screen.getByRole("button", { name: "support" }).getAttribute("aria-pressed")).toBe("false");
    expect(screen.getByRole("button", { name: /^Sentence 1,/i }).getAttribute("aria-pressed")).toBe("false");
    expect(firstCheckbox.checked).toBe(false);
    expect(firstButton.closest("article")!.className).not.toContain("active");

    await user.click(firstButton);
    await user.click(firstCheckbox);
    fireEvent.keyDown(window, { key: "Escape" });

    expect(screen.getByRole<HTMLInputElement>("textbox", { name: "Note" }).value).toBe("");
    expect(screen.getByRole("button", { name: "support" }).getAttribute("aria-pressed")).toBe("false");
    expect(screen.getByRole("button", { name: /^Sentence 1,/i }).getAttribute("aria-pressed")).toBe("false");
    expect(firstCheckbox.checked).toBe(false);
  });

  it("resets save status to idle on unmount or scope change during an in-flight save", async () => {
    const user = userEvent.setup();
    const firstCreate = createDeferred<Annotation>();
    api.createAnnotation.mockReturnValueOnce(firstCreate.promise);
    const onSaveStatusChange = vi.fn();
    const setBusy = vi.fn();

    const firstRender = render(
      <EvidenceBlockCanvas
        projectId={1}
        document={DOCUMENT}
        task={TASK}
        assignments={[ASSIGNMENT]}
        annotations={[]}
        annotatorId="alice"
        busy={false}
        setBusy={setBusy}
        setError={vi.fn()}
        onAnnotationsChanged={vi.fn()}
        onRefreshAnnotations={vi.fn().mockResolvedValue(undefined)}
        onSaveStatusChange={onSaveStatusChange}
      />,
    );

    await user.click(await screen.findByRole("button", { name: /^Sentence 1,/i }));
    await user.click(screen.getByRole("button", { name: "Create block" }));
    await waitFor(() => expect(onSaveStatusChange).toHaveBeenCalledWith("saving"));

    setBusy.mockClear();
    onSaveStatusChange.mockClear();
    firstRender.unmount();
    expect(setBusy).toHaveBeenCalledWith(false);
    expect(onSaveStatusChange).toHaveBeenCalledWith("idle");

    const secondCreate = createDeferred<Annotation>();
    api.createAnnotation.mockReturnValueOnce(secondCreate.promise);
    setBusy.mockClear();
    onSaveStatusChange.mockClear();

    const props = {
      projectId: 1,
      task: TASK,
      annotations: [],
      annotatorId: "alice",
      busy: false,
      setBusy,
      setError: vi.fn(),
      onAnnotationsChanged: vi.fn(),
      onRefreshAnnotations: vi.fn().mockResolvedValue(undefined),
      onSaveStatusChange,
    };
    const { rerender } = render(
      <EvidenceBlockCanvas {...props} document={DOCUMENT} assignments={[ASSIGNMENT]} />,
    );

    await user.click(await screen.findByRole("button", { name: /^Sentence 1,/i }));
    await user.click(screen.getByRole("button", { name: "Create block" }));
    await waitFor(() => expect(onSaveStatusChange).toHaveBeenCalledWith("saving"));

    onSaveStatusChange.mockClear();
    rerender(
      <EvidenceBlockCanvas
        {...props}
        document={{ ...DOCUMENT, id: 42, active_structure_version_id: 202 }}
        assignments={[{ ...ASSIGNMENT, document_id: 42, structure_version_id: 202 }]}
      />,
    );
    await waitFor(() => expect(onSaveStatusChange).toHaveBeenCalledWith("idle"));

    await act(async () => {
      firstCreate.resolve(annotation(901));
      secondCreate.resolve(annotation(902));
      await Promise.resolve();
    });
  });

  it("emits onDirtyChange, guards undo and Escape when edits are unsaved, and ignores Escape while typing in Note", async () => {
    const user = userEvent.setup();
    const onDirtyChange = vi.fn();
    api.listEvidenceCommands.mockResolvedValue([
      {
        command_group_key: "cmd-undo-dirty",
        operation: "create",
        status: "applied",
        project_id: 1,
        document_id: 41,
        target_version_id: 101,
        structure_version_id: 201,
        guideline_version_id: 301,
        actor_user_id: 2,
        created_at: "2026-07-15T12:00:00Z",
      },
    ]);
    api.undoEvidenceCommand.mockResolvedValue({ affected_annotation_ids: [901] });

    const { unmount } = render(
      <EvidenceBlockCanvas
        projectId={1}
        document={DOCUMENT}
        task={TASK}
        assignments={[ASSIGNMENT]}
        annotations={[annotation(901)]}
        annotatorId="alice"
        busy={false}
        setBusy={vi.fn()}
        setError={vi.fn()}
        onAnnotationsChanged={vi.fn()}
        onRefreshAnnotations={vi.fn().mockResolvedValue(undefined)}
        onDirtyChange={onDirtyChange}
      />,
    );

    await user.click(await screen.findByRole("button", { name: /Sentences 1–2/ }));
    expect(onDirtyChange).toHaveBeenLastCalledWith(false);

    const noteInput = screen.getByRole<HTMLInputElement>("textbox", { name: "Note" });
    await user.clear(noteInput);
    await user.type(noteInput, "Unsaved evidence edit");
    expect(onDirtyChange).toHaveBeenLastCalledWith(true);

    // Pressing Escape inside Note input must not discard unsaved edits.
    fireEvent.keyDown(noteInput, { key: "Escape" });
    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(noteInput.value).toBe("Unsaved evidence edit");

    // Clicking Undo while dirty asks before discarding edits.
    await user.click(await screen.findByRole("button", { name: "Undo" }));
    const undoDialog = await screen.findByRole("alertdialog");
    expect(undoDialog.textContent).toContain("Discard unsaved block changes?");
    expect(api.undoEvidenceCommand).not.toHaveBeenCalled();
    await user.click(within(undoDialog).getByRole("button", { name: "Cancel" }));
    expect(noteInput.value).toBe("Unsaved evidence edit");

    // Pressing Escape outside an input while dirty asks before discarding.
    fireEvent.keyDown(window, { key: "Escape" });
    const escDialog = await screen.findByRole("alertdialog");
    expect(escDialog.textContent).toContain("Discard unsaved block changes?");
    await user.click(within(escDialog).getByRole("button", { name: "Cancel" }));
    expect(noteInput.value).toBe("Unsaved evidence edit");

    // Unmounting while dirty notifies parent that dirty state is cleared.
    onDirtyChange.mockClear();
    unmount();
    expect(onDirtyChange).toHaveBeenCalledWith(false);
  });

  it("resets editor labels and note when choosing a prediction so modifying it does not inherit the previous block's metadata", async () => {
    const user = userEvent.setup();
    const nonOverlappingPrediction: EvidenceCandidatePrediction = {
      ...prediction(1000),
      start_sentence_id: 703,
      end_sentence_id: 703,
      start_sentence_ordinal: 2,
      end_sentence_ordinal: 2,
      start_char: 31,
      end_char: DOCUMENT.text.length,
    };
    api.listInferenceRuns.mockResolvedValue([INFERENCE_RUN]);
    api.listInferencePredictions.mockResolvedValue([nonOverlappingPrediction]);
    api.reviewInferencePrediction.mockResolvedValue({ resulting_annotation_id: null });

    renderCanvas(ASSIGNMENT, [annotation(901)]);

    // Select an existing human block with labels=["support"] and note="Useful".
    await user.click(await screen.findByRole("button", { name: /Sentences 1–2/ }));
    expect(screen.getByRole<HTMLInputElement>("textbox", { name: "Note" }).value).toBe("Useful");
    expect(screen.getByRole("button", { name: "support" }).getAttribute("aria-pressed")).toBe("true");

    // Choose a prediction candidate: editor labels and note must reset before modify.
    const predictionSection = screen.getByRole("region", { name: "Model prediction candidates" });
    await user.click(within(predictionSection).getByRole("button", { name: /Sentences 3–3/ }));

    expect(screen.getByRole<HTMLInputElement>("textbox", { name: "Note" }).value).toBe("");
    expect(screen.getByRole("button", { name: "support" }).getAttribute("aria-pressed")).toBe("false");

    await user.click(
      screen.getByRole("button", { name: "Modify prediction 1000 using selected sentences" }),
    );
    await waitFor(() =>
      expect(api.reviewInferencePrediction).toHaveBeenCalledWith(
        1000,
        expect.objectContaining({
          action: "modify",
          start_sentence_id: 703,
          end_sentence_id: 703,
          labels: [],
          note: null,
        }),
      ),
    );
  });

  it("ignores non-primary pointer buttons and stops dragging on window pointercancel", async () => {
    renderCanvas(ASSIGNMENT, []);
    const s1 = await screen.findByRole("button", { name: /Sentence 1, .*Alpha evidence\./ });
    const s2 = screen.getByRole("button", { name: /Sentence 2, .*Beta context\./ });
    const s3 = screen.getByRole("button", { name: /Sentence 3, .*Gamma result\./ });

    // Right-click must not select or start dragging.
    fireEvent.pointerDown(s1, { button: 2 });
    fireEvent.pointerEnter(s2);
    expect(s1.getAttribute("aria-pressed")).toBe("false");
    expect(s2.getAttribute("aria-pressed")).toBe("false");

    // Primary button starts drag; pointercancel cancels drag so pointerEnter stops extending.
    fireEvent.pointerDown(s1, { button: 0 });
    expect(s1.getAttribute("aria-pressed")).toBe("true");
    fireEvent(window, new Event("pointercancel"));
    fireEvent.pointerEnter(s2);
    expect(s1.getAttribute("aria-pressed")).toBe("true");
    expect(s2.getAttribute("aria-pressed")).toBe("false");

    // Right-clicking another sentence while a selection exists keeps the current selection intact.
    fireEvent.pointerDown(s3, { button: 2 });
    fireEvent.pointerEnter(s2);
    expect(s1.getAttribute("aria-pressed")).toBe("true");
    expect(s2.getAttribute("aria-pressed")).toBe("false");
    expect(s3.getAttribute("aria-pressed")).toBe("false");
  });

  it("surfaces review coverage load failures on initial load while keeping document structure rendered", async () => {
    const setError = vi.fn();
    api.getEvidenceReviewCoverage.mockRejectedValueOnce(new Error("Coverage service unavailable"));

    render(
      <EvidenceBlockCanvas
        projectId={1}
        document={DOCUMENT}
        task={TASK}
        assignments={[ASSIGNMENT]}
        annotations={[]}
        annotatorId="alice"
        busy={false}
        setBusy={vi.fn()}
        setError={setError}
        onAnnotationsChanged={vi.fn()}
        onRefreshAnnotations={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    expect(await screen.findByText("Alpha evidence.")).toBeTruthy();
    await waitFor(() =>
      expect(setError).toHaveBeenCalledWith("Coverage service unavailable"),
    );
    expect(screen.getByText("Review incomplete")).toBeTruthy();
  });

  it("surfaces review coverage load failures after undo while finishing the command refresh", async () => {
    const user = userEvent.setup();
    const setError = vi.fn();
    const onRefreshAnnotations = vi.fn().mockResolvedValue(undefined);
    api.listEvidenceCommands.mockResolvedValue([
      {
        command_group_key: "cmd-cov-fail",
        operation: "create",
        status: "applied",
        project_id: 1,
        document_id: 41,
        target_version_id: 101,
        structure_version_id: 201,
        guideline_version_id: 301,
        actor_user_id: 2,
        created_at: "2026-07-15T12:00:00Z",
      },
    ]);
    api.undoEvidenceCommand.mockResolvedValue({ affected_annotation_ids: [901] });
    api.getEvidenceReviewCoverage
      .mockResolvedValueOnce({ ...COVERAGE, fully_reviewed: true })
      .mockRejectedValueOnce(new Error("Coverage refresh failed"));

    render(
      <EvidenceBlockCanvas
        projectId={1}
        document={DOCUMENT}
        task={TASK}
        assignments={[ASSIGNMENT]}
        annotations={[annotation(901)]}
        annotatorId="alice"
        busy={false}
        setBusy={vi.fn()}
        setError={setError}
        onAnnotationsChanged={vi.fn()}
        onRefreshAnnotations={onRefreshAnnotations}
      />,
    );

    expect(await screen.findByText("Fully reviewed")).toBeTruthy();
    await user.click(await screen.findByRole("button", { name: "Undo" }));

    await waitFor(() => expect(api.undoEvidenceCommand).toHaveBeenCalledWith("cmd-cov-fail"));
    await waitFor(() => expect(onRefreshAnnotations).toHaveBeenCalled());
    await waitFor(() =>
      expect(setError).toHaveBeenCalledWith("Coverage refresh failed"),
    );
    expect(await screen.findByText("Review incomplete")).toBeTruthy();
  });
});
