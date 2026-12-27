// @vitest-environment jsdom

import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { useEffect, useState } from "react";
import { BrowserRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import AnnotatorWorkspace, { type AnnotationMutationAdapter } from "@/pages/AnnotatorWorkspace";
import type {
  Annotation,
  AnnotationWorkbench,
  AnnotationWorkbenchTask,
  Document,
  Project,
  TaskAssignment,
  TaskAssignmentStatus,
} from "@/types/api";

const mocks = vi.hoisted(() => ({
  createAnnotation: vi.fn(),
  createSubmission: vi.fn(),
  deleteAnnotation: vi.fn(),
  reopenPersonalTaskAssignment: vi.fn(),
  updateAnnotation: vi.fn(),
}));

vi.mock("@/api/client", () => ({
  createAnnotation: mocks.createAnnotation,
  createSubmission: mocks.createSubmission,
  deleteAnnotation: mocks.deleteAnnotation,
  reopenPersonalTaskAssignment: mocks.reopenPersonalTaskAssignment,
  updateAnnotation: mocks.updateAnnotation,
}));

vi.mock("@/features/evidence-block/EvidenceBlockCanvas", () => ({
  default: function EvidenceCanvas({
    assignments,
    selectedAssignmentId,
    onActiveAssignmentChange,
    onDirtyChange,
  }: {
    assignments: TaskAssignment[];
    selectedAssignmentId?: number | null;
    onActiveAssignmentChange: (assignment: TaskAssignment | null) => void;
    onDirtyChange?: (dirty: boolean) => void;
  }): React.ReactElement {
    const [selectedId, setSelectedId] = useState(assignments[0]?.id ?? null);
    const activeId = selectedAssignmentId === undefined ? selectedId : selectedAssignmentId;
    const selected = assignments.find((item) => item.id === activeId) ?? null;
    useEffect(() => {
      if (selectedAssignmentId !== undefined) return;
      onActiveAssignmentChange(selected);
    }, [onActiveAssignmentChange, selected, selectedAssignmentId]);
    return (
      <div>
        <label>
          Evidence canvas assignment
          <select
            value={activeId ?? ""}
            onChange={(event) => {
              const assignmentId = Number(event.target.value);
              setSelectedId(assignmentId);
              onActiveAssignmentChange(assignments.find((item) => item.id === assignmentId) ?? null);
            }}
          >
            {assignments.map((item) => (
              <option key={item.id} value={item.id}>Target {item.target_version_id}</option>
            ))}
          </select>
        </label>
        <button type="button" onClick={() => onDirtyChange?.(true)}>
          Mock mark evidence dirty
        </button>
        <button type="button" onClick={() => onDirtyChange?.(false)}>
          Mock mark evidence clean
        </button>
      </div>
    );
  },
}));

const entityTask: AnnotationWorkbenchTask = {
  id: 1,
  project_id: 1,
  annotation_type: "entity",
  display_name: "Entity labels",
  description: null,
  enabled: true,
  sort_order: 0,
  labels: [{ name: "Disease", color: "#4d6e5b", description: null }],
  settings: {},
  annotation_type_spec: {
    name: "entity",
    requires_span: true,
    requires_head_tail: false,
    description: "Entity spans",
    selection_mode: "character_span",
    renderer_key: "legacy",
    relation_endpoint_allowed: true,
    handler_key: "generic",
  },
};

const documentItem: Document = {
  id: 1,
  project_id: 1,
  external_id: "PMID-1",
  title: "Clinical trial abstract",
  text: "Disease text",
  source: "test",
  metadata_: {},
  sentences: [[0, 12]],
  active_structure_version_id: 1,
};

const project: Project = {
  id: 1,
  name: "Personal pilot",
  description: null,
  annotation_schema: { labels: { entity: entityTask.labels } },
  annotation_validation_mode: "strict",
  tasks: [entityTask],
  settings: {},
  workspace_id: 1,
};

const workbench: AnnotationWorkbench = {
  project,
  document: documentItem,
  active_guideline: null,
  guideline_versions_by_id: {},
  tasks: [entityTask],
  annotation_type_specs: [entityTask.annotation_type_spec],
  annotations: [],
  assignments: [],
  correction_locked_annotation_ids: [],
};

function assignment(id: number, status: TaskAssignmentStatus): TaskAssignment {
  return {
    id,
    project_id: 1,
    task_id: 1,
    document_id: 1,
    assignee_user_id: 1,
    annotator_id: "max",
    status,
    assigned_by_user_id: 1,
    assigned_by: "max",
    notes: null,
    metadata_: {},
    target_version_id: null,
    structure_version_id: 1,
    guideline_version_id: null,
    assignment_scope_key: `test-${id}`,
  };
}

interface HarnessProps {
  personal: boolean;
  initialAssignments?: TaskAssignment[];
  finishFirstOnRefresh?: boolean;
  initialWorkbench?: AnnotationWorkbench;
  setError?: (message: string | null) => void;
  refreshProjectData?: () => Promise<void>;
  refreshWorkbench?: () => Promise<void>;
}

function Harness({
  personal,
  initialAssignments = [assignment(10, "assigned")],
  finishFirstOnRefresh = false,
  initialWorkbench = workbench,
  setError: setErrorProp,
  refreshProjectData: refreshProjectDataProp,
  refreshWorkbench: refreshWorkbenchProp,
}: HarnessProps): React.ReactElement {
  const [assignments, setAssignments] = useState(initialAssignments);
  const [selectedDocumentId, setSelectedDocumentId] = useState<number | null>(1);
  const [currentWorkbench, setWorkbench] = useState<AnnotationWorkbench | null>(
    initialWorkbench,
  );
  const [busy, setBusy] = useState(false);

  return (
    <BrowserRouter>
      <AnnotatorWorkspace
        projects={[initialWorkbench.project]}
        selectedProject={initialWorkbench.project}
        selectedProjectId={1}
        setSelectedProjectId={vi.fn()}
        documents={[documentItem]}
        assignments={assignments}
        annotatorId="max"
        projectProgress={null}
        selectedDocumentId={selectedDocumentId}
        setSelectedDocumentId={setSelectedDocumentId}
        workbench={currentWorkbench}
        setWorkbench={setWorkbench}
        busy={busy}
        setBusy={setBusy}
        setError={setErrorProp ?? vi.fn()}
        refreshProjectData={
          refreshProjectDataProp ??
          (async () => {
            if (mocks.reopenPersonalTaskAssignment.mock.calls.length > 0) {
              setAssignments((current) =>
                current.map((item, index) =>
                  index === 0 ? { ...item, status: "in_progress" } : item,
                ),
              );
            } else if (finishFirstOnRefresh) {
              setAssignments((current) =>
                current.map((item, index) =>
                  index === 0 ? { ...item, status: "submitted" } : item,
                ),
              );
            }
          })
        }
        refreshWorkbench={refreshWorkbenchProp ?? (async () => undefined)}
        allowAssignmentlessSubmit={personal}
        onLogout={vi.fn()}
      />
    </BrowserRouter>
  );
}

const classificationTask: AnnotationWorkbenchTask = {
  ...entityTask,
  id: 2,
  annotation_type: "doc_label",
  display_name: "Paper relevance",
  labels: [{ name: "Clinical", color: "#4d6e5b", description: null }],
  annotation_type_spec: { ...entityTask.annotation_type_spec, name: "doc_label", requires_span: false, selection_mode: "document" },
};
const navigationDocuments = [documentItem, ...[2, 3].map((id) => ({
  ...documentItem, id, title: `Paper ${id}`, external_id: `PMID-${id}`, text: `Text for paper ${id}`,
}))];
const navigationTasks = [classificationTask, entityTask];
const navigationProject = { ...project, tasks: navigationTasks };
const navigationAssignments = navigationDocuments.flatMap((document) => navigationTasks.map((task, index) => ({
  ...assignment(document.id * 10 + index, document.id === 1 ? "submitted" : "assigned"),
  task_id: task.id,
  document_id: document.id,
})));
const navigationApi: AnnotationMutationAdapter = {
  ...mocks,
  setDocumentLabel: vi.fn(),
};

function NavigationHarness({ canonical = true, defaultView = "annotate" }: { canonical?: boolean; defaultView?: "progress" | "annotate" }): React.ReactElement {
  const [documentId, setDocumentId] = useState<number | null>(1);
  const document = navigationDocuments.find((candidate) => candidate.id === documentId)!;
  return <BrowserRouter><AnnotatorWorkspace
    projects={[navigationProject]} selectedProject={navigationProject} selectedProjectId={1}
    setSelectedProjectId={vi.fn()} documents={navigationDocuments} assignments={navigationAssignments}
    annotatorId="max" projectProgress={null} selectedDocumentId={documentId} setSelectedDocumentId={setDocumentId}
    workbench={{ ...workbench, project: navigationProject, document, tasks: navigationTasks,
      annotation_type_specs: navigationTasks.map((task) => task.annotation_type_spec),
      assignments: navigationAssignments.filter((item) => item.document_id === documentId) }}
    setWorkbench={() => undefined} busy={false} setBusy={vi.fn()} setError={vi.fn()}
    refreshProjectData={async () => undefined} refreshWorkbench={async () => undefined}
    allowAssignmentlessSubmit annotationApi={canonical ? navigationApi : undefined} defaultView={defaultView}
  /></BrowserRouter>;
}

beforeEach(() => {
  window.history.replaceState(null, "", "/annotator/workbench");
  vi.clearAllMocks();
  mocks.createSubmission.mockResolvedValue({});
  mocks.reopenPersonalTaskAssignment.mockResolvedValue({
    ...assignment(10, "in_progress"),
  });
  Object.defineProperty(globalThis, "ResizeObserver", {
    configurable: true,
    value: class {
      observe(): void {}
      disconnect(): void {}
    },
  });
});

afterEach(cleanup);

describe("AnnotatorWorkspace workspace language", () => {
  it("uses personal task language and removes literal pseudo-icons", () => {
    render(<Harness personal />);
    fireEvent.click(
      screen.getByRole("button", { name: /Clinical trial abstract.*Start/ }),
    );

    expect(new URLSearchParams(window.location.search).get("view")).toBe(
      "annotate",
    );
    expect(new URLSearchParams(window.location.search).get("document")).toBe(
      "1",
    );
    expect(
      (screen.getByRole("combobox", { name: "Task" }) as HTMLSelectElement)
        .value,
    ).toBe("10");
    expect(screen.getByRole("option", { name: "Entity labels · To do" })).toBeTruthy();
    expect(
      screen.getByRole("button", { name: "Submit task for this paper" }),
    ).toBeTruthy();
    expect(screen.queryByText("Edit")).toBeNull();
    expect(screen.queryByText("Chart")).toBeNull();
    expect(screen.queryByRole("button", { name: "Submit assignment" })).toBeNull();
  });

  it("preserves team assignment language", () => {
    render(<Harness personal={false} />);
    fireEvent.click(screen.getByRole("tab", { name: /Annotate/ }));

    expect(
      (
        screen.getByRole("combobox", {
          name: "Assignment to submit",
        }) as HTMLSelectElement
      ).value,
    ).toBe("10");
    expect(
      screen.getByRole("option", { name: "Entity labels · To do" }),
    ).toBeTruthy();
    expect(screen.getByRole("button", { name: "Submit task for this paper" })).toBeTruthy();
  });

  it("shows only observed team metrics and an honest empty activity state", () => {
    render(<Harness personal={false} />);

    const annotations = screen
      .getByText("Annotations on document")
      .closest("article");
    expect(annotations).not.toBeNull();
    expect(within(annotations as HTMLElement).getByText("0")).toBeTruthy();
    expect(
      within(annotations as HTMLElement).getByText("PMID-1"),
    ).toBeTruthy();

    const agreement = screen.getByText("Agreement").closest("article");
    expect(agreement).not.toBeNull();
    expect(
      within(agreement as HTMLElement).getByText("Not available"),
    ).toBeTruthy();
    expect(
      within(agreement as HTMLElement).getByText(
        "No agreement result loaded",
      ),
    ).toBeTruthy();
    expect(
      screen.getByText("No recent annotation activity is available."),
    ).toBeTruthy();
    expect(screen.queryByText("148")).toBeNull();
    expect(screen.queryByText("0.84")).toBeNull();
    expect(screen.queryByText(/prototype activity/i)).toBeNull();
  });

  it("shows the exact paper/task scope and does not submit on the first click", () => {
    render(<Harness personal />);
    fireEvent.click(
      screen.getByRole("button", { name: /Clinical trial abstract.*Start/ }),
    );
    fireEvent.click(
      screen.getByRole("button", { name: "Submit task for this paper" }),
    );

    const dialog = screen.getByRole("dialog", {
      name: "Submit this paper task?",
    });
    expect(dialog).toBeTruthy();
    expect(within(dialog).getByText("Clinical trial abstract")).toBeTruthy();
    expect(within(dialog).getByText("Entity labels")).toBeTruthy();
    expect(
      screen.getByText(
        "This submits only the selected task for this paper. It does not complete that task for your other papers.",
      ),
    ).toBeTruthy();
    expect(screen.getByText("This paper task has no annotations.")).toBeTruthy();
    expect(
      (
        screen.getByRole("button", {
          name: "Submit with no annotations",
        }) as HTMLButtonElement
      ).disabled,
    ).toBe(true);
    expect(mocks.createSubmission).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: "Keep editing" }));
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(mocks.createSubmission).not.toHaveBeenCalled();
  });

  it("holds a finished personal task in review until the user continues", async () => {
    render(
      <Harness
        personal
        initialAssignments={[assignment(10, "assigned"), assignment(11, "assigned")]}
        finishFirstOnRefresh
      />,
    );
    fireEvent.click(
      screen.getByRole("button", { name: /Clinical trial abstract.*Start/ }),
    );
    fireEvent.click(
      screen.getByRole("button", { name: "Submit task for this paper" }),
    );
    fireEvent.click(
      screen.getByRole("checkbox", {
        name: "I confirm that this paper has no annotations for this task.",
      }),
    );
    fireEvent.click(
      screen.getByRole("button", { name: "Submit with no annotations" }),
    );

    await waitFor(() =>
      expect(mocks.createSubmission).toHaveBeenCalledWith(1, 1, {
        annotator_id: "max",
        assignment_id: 10,
      }),
    );
    expect(await screen.findByText("Submitted")).toBeTruthy();
    expect(
      (screen.getByRole("combobox", { name: "Task" }) as HTMLSelectElement)
        .value,
    ).toBe("10");
    expect(new URLSearchParams(window.location.search).get("assignment")).toBe(
      "10",
    );
    expect(screen.getByRole("button", { name: "Back to My Work" })).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Next task" }));

    await waitFor(() =>
      expect(
        (screen.getByRole("combobox", { name: "Task" }) as HTMLSelectElement)
          .value,
      ).toBe("11"),
    );
    expect(new URLSearchParams(window.location.search).get("assignment")).toBe(
      "11",
    );
    expect(
      screen.getByRole("button", { name: "Submit task for this paper" }),
    ).toBeTruthy();
    expect(screen.queryByText("Submitted")).toBeNull();
  });

  it("lets a personal user reopen a submitted paper task and edit again", async () => {
    render(
      <Harness
        personal
        initialAssignments={[assignment(10, "submitted")]}
      />,
    );
    fireEvent.click(
      screen.getByRole("button", { name: /Clinical trial abstract.*Review/ }),
    );

    fireEvent.click(
      screen.getByRole("button", { name: "Reopen this paper task" }),
    );
    expect(
      screen.getByRole("dialog", {
        name: "Reopen this paper task for editing?",
      }),
    ).toBeTruthy();
    expect(
      screen.getByText(
        "Your earlier submission will remain saved. You can edit the annotations and submit a corrected version when ready.",
      ),
    ).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Reopen and edit" }));

    await waitFor(() =>
      expect(mocks.reopenPersonalTaskAssignment).toHaveBeenCalledWith(1, 10),
    );
    expect(
      await screen.findByRole("button", {
        name: "Submit task for this paper",
      }),
    ).toBeTruthy();
    expect(
      screen.queryByRole("button", { name: "Reopen this paper task" }),
    ).toBeNull();
  });
});

describe("explicit assignment selection", () => {
  const evidenceTask: AnnotationWorkbenchTask = {
    ...entityTask,
    annotation_type: "evidence_block",
    display_name: "Evidence blocks",
    annotation_type_spec: {
      ...entityTask.annotation_type_spec,
      name: "evidence_block",
      selection_mode: "sentence_range",
      renderer_key: "evidence_block",
    },
  };
  const evidenceWorkbench: AnnotationWorkbench = {
    ...workbench,
    project: { ...project, tasks: [evidenceTask] },
    tasks: [evidenceTask],
    annotation_type_specs: [evidenceTask.annotation_type_spec],
  };

  it.each(["URL", "task dropdown"])(
    "opens and reopens a submitted task chosen through the %s while another task is open",
    async (source) => {
      window.history.replaceState(
        null,
        "",
        `/my-work/rounds/1?project=1&document=1&assignment=${source === "URL" ? 10 : 11}&view=annotate`,
      );
      render(
        <Harness
          personal
          initialAssignments={[
            assignment(10, "submitted"),
            { ...assignment(11, "assigned"), task_id: classificationTask.id },
          ]}
          initialWorkbench={{
            ...workbench,
            project: navigationProject,
            tasks: navigationTasks,
            annotation_type_specs: navigationTasks.map((task) => task.annotation_type_spec),
          }}
        />,
      );
      if (source === "task dropdown") {
        fireEvent.change(screen.getByRole("combobox", { name: "Task" }), {
          target: { value: "10" },
        });
      }

      expect((screen.getByRole("combobox", { name: "Task" }) as HTMLSelectElement).value).toBe("10");
      expect(new URLSearchParams(window.location.search).get("assignment")).toBe("10");
      expect(screen.queryByRole("button", { name: "Submit assignment" })).toBeNull();
      fireEvent.click(screen.getByRole("button", { name: "Reopen this paper task" }));
      fireEvent.click(screen.getByRole("button", { name: "Reopen and edit" }));

      await waitFor(() => expect(mocks.reopenPersonalTaskAssignment).toHaveBeenCalledWith(1, 10));
      expect(await screen.findByRole("button", { name: "Submit task for this paper" })).toBeTruthy();
      expect((screen.getByRole("combobox", { name: "Task" }) as HTMLSelectElement).value).toBe("10");
      expect(new URLSearchParams(window.location.search).get("assignment")).toBe("10");
    },
  );

  it("submits the evidence canvas assignment chosen after submitting another target", async () => {
    window.history.replaceState(
      null,
      "",
      "/my-work/rounds/1?project=1&document=1&assignment=10&view=annotate&tool=evidence",
    );
    render(
      <Harness
        personal
        finishFirstOnRefresh
        initialAssignments={[
          { ...assignment(10, "assigned"), target_version_id: 100 },
          { ...assignment(11, "assigned"), target_version_id: 101 },
        ]}
        initialWorkbench={evidenceWorkbench}
      />,
    );

    const submitBlankTask = (): void => {
      fireEvent.click(screen.getByRole("button", { name: "Submit task for this paper" }));
      fireEvent.click(screen.getByRole("checkbox", {
        name: "I confirm that this paper has no annotations for this task.",
      }));
      fireEvent.click(screen.getByRole("button", { name: "Submit with no annotations" }));
    };
    submitBlankTask();
    await waitFor(() => expect(mocks.createSubmission).toHaveBeenNthCalledWith(1, 1, 1, {
      annotator_id: "max",
      assignment_id: 10,
    }));
    await screen.findByRole("button", { name: "Reopen this paper task" });

    fireEvent.change(screen.getByRole("combobox", { name: "Evidence canvas assignment" }), {
      target: { value: "11" },
    });

    expect((screen.getByRole("combobox", { name: "Evidence canvas assignment" }) as HTMLSelectElement).value).toBe("11");
    expect((screen.getByRole("combobox", { name: "Task" }) as HTMLSelectElement).value).toBe("11");
    expect(new URLSearchParams(window.location.search).get("assignment")).toBe("11");
    submitBlankTask();
    await waitFor(() => expect(mocks.createSubmission).toHaveBeenNthCalledWith(2, 1, 1, {
      annotator_id: "max",
      assignment_id: 11,
    }));
  });

  it("keeps the team submit control in sync with the evidence canvas assignment", async () => {
    window.history.replaceState(
      null,
      "",
      "/annotator/workbench?project=1&document=1&assignment=10&view=annotate&tool=evidence",
    );
    render(
      <Harness
        personal={false}
        initialAssignments={[
          { ...assignment(10, "submitted"), target_version_id: 100 },
          { ...assignment(11, "assigned"), target_version_id: 101 },
        ]}
        initialWorkbench={evidenceWorkbench}
      />,
    );

    const submissionChoice = screen.getByRole("combobox", { name: "Assignment to submit" });
    const canvasChoice = screen.getByRole("combobox", { name: "Evidence canvas assignment" });
    expect((submissionChoice as HTMLSelectElement).value).toBe("10");
    expect((canvasChoice as HTMLSelectElement).value).toBe("10");
    expect((screen.getByRole("button", { name: "Submit task for this paper" }) as HTMLButtonElement).disabled).toBe(true);

    fireEvent.change(submissionChoice, { target: { value: "11" } });
    expect((canvasChoice as HTMLSelectElement).value).toBe("11");
    fireEvent.click(screen.getByRole("button", { name: "Submit task for this paper" }));
    fireEvent.click(screen.getByRole("checkbox", {
      name: "I confirm that this paper has no annotations for this task.",
    }));
    fireEvent.click(screen.getByRole("button", { name: "Submit with no annotations" }));

    await waitFor(() => expect(mocks.createSubmission).toHaveBeenCalledWith(1, 1, {
      annotator_id: "max",
      assignment_id: 11,
    }));
  });
});

describe("annotation tool selection", () => {
  const evidenceTask: AnnotationWorkbenchTask = {
    ...entityTask,
    id: 3,
    annotation_type: "evidence_block",
    display_name: "Evidence blocks",
    labels: [],
    annotation_type_spec: {
      ...entityTask.annotation_type_spec,
      name: "evidence_block",
      requires_span: false,
      selection_mode: "sentence_range",
      renderer_key: "evidence_block",
    },
  };
  const relationTask: AnnotationWorkbenchTask = {
    ...entityTask,
    id: 2,
    annotation_type: "relation",
    display_name: "Relations",
    labels: [{ name: "Associated with", color: "#4d6e5b", description: null }],
    annotation_type_spec: {
      ...entityTask.annotation_type_spec,
      name: "relation",
      requires_span: false,
      requires_head_tail: true,
      selection_mode: "head_tail",
    },
  };
  const mixedTasks = [evidenceTask, entityTask, relationTask];
  const mixedAssignments = [
    { ...assignment(30, "assigned"), task_id: evidenceTask.id, target_version_id: 100 },
    assignment(10, "assigned"),
    { ...assignment(20, "assigned"), task_id: relationTask.id },
  ];
  const mixedDocuments = navigationDocuments.slice(0, 2);
  const documentAssignments = [
    assignment(10, "assigned"),
    { ...assignment(30, "assigned"), document_id: 2, task_id: evidenceTask.id, target_version_id: 100 },
  ];
  const mixedProject = { ...project, tasks: mixedTasks };

  function DocumentToolHarness({ initialDocumentId }: { initialDocumentId: number }): React.ReactElement {
    const [documentId, setDocumentId] = useState<number | null>(initialDocumentId);
    const document = mixedDocuments.find((item) => item.id === documentId)!;
    return <BrowserRouter><AnnotatorWorkspace
      projects={[mixedProject]} selectedProject={mixedProject} selectedProjectId={1}
      setSelectedProjectId={vi.fn()} documents={mixedDocuments} assignments={documentAssignments}
      annotatorId="max" projectProgress={null} selectedDocumentId={documentId} setSelectedDocumentId={setDocumentId}
      workbench={{ ...workbench, project: mixedProject, document, tasks: mixedTasks,
        annotation_type_specs: mixedTasks.map((task) => task.annotation_type_spec) }}
      setWorkbench={() => undefined} busy={false} setBusy={vi.fn()} setError={vi.fn()}
      refreshProjectData={async () => undefined} refreshWorkbench={async () => undefined}
      onLogout={vi.fn()}
    /></BrowserRouter>;
  }

  function renderMixedWorkspace(
    query: string,
    personal = false,
    initialAssignments: TaskAssignment[] = mixedAssignments,
  ): void {
    window.history.replaceState(null, "", `/annotator/workbench?project=1&document=1&view=annotate&${query}`);
    render(<Harness personal={personal} initialAssignments={initialAssignments} initialWorkbench={{
      ...workbench,
      project: { ...project, tasks: mixedTasks },
      tasks: mixedTasks,
      annotation_type_specs: mixedTasks.map((task) => task.annotation_type_spec),
    }} />);
  }

  afterEach(() => vi.restoreAllMocks());

  it("keeps an explicit legacy tool URL when an evidence assignment is selected", () => {
    renderMixedWorkspace("assignment=30&tool=legacy");

    expect(new URLSearchParams(window.location.search).get("tool")).toBe("legacy");
    expect(screen.getByRole("button", { name: /^Spans & relations/ }).getAttribute("aria-pressed")).toBe("true");
    expect(screen.queryByRole("combobox", { name: "Evidence canvas assignment" })).toBeNull();
    expect((screen.getByRole("combobox", { name: "Assignment to submit" }) as HTMLSelectElement).value).toBe("30");
    expect((screen.getByRole("button", { name: "Submit task for this paper" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it.each([
    { assignmentId: 30, tool: "evidence" },
    { assignmentId: 10, tool: "legacy" },
  ])("infers $tool for requested assignment $assignmentId when the URL has no explicit tool", ({ assignmentId, tool }) => {
    renderMixedWorkspace(`assignment=${assignmentId}`);

    expect(new URLSearchParams(window.location.search).get("tool")).toBe(tool);
    expect((screen.getByRole("combobox", { name: "Assignment to submit" }) as HTMLSelectElement).value).toBe(String(assignmentId));
    if (tool === "evidence") {
      expect((screen.getByRole("combobox", { name: "Evidence canvas assignment" }) as HTMLSelectElement).value).toBe("30");
    } else {
      expect(screen.queryByRole("combobox", { name: "Evidence canvas assignment" })).toBeNull();
    }
  });

  it("selects the matching tool when the assignment dropdown changes between evidence, entities, and relations", () => {
    renderMixedWorkspace("assignment=30&tool=evidence");

    const assignments = screen.getByRole("combobox", { name: "Assignment to submit" });
    for (const assignmentId of [10, 20]) {
      fireEvent.change(assignments, { target: { value: String(assignmentId) } });
      expect(new URLSearchParams(window.location.search).get("tool")).toBe("legacy");
      expect((assignments as HTMLSelectElement).value).toBe(String(assignmentId));
      expect(screen.queryByRole("combobox", { name: "Evidence canvas assignment" })).toBeNull();
    }
    expect((screen.getByRole("button", { name: /^Associated with/ }) as HTMLButtonElement).disabled).toBe(false);

    fireEvent.change(assignments, { target: { value: "30" } });
    expect(new URLSearchParams(window.location.search).get("tool")).toBe("evidence");
    expect((screen.getByRole("combobox", { name: "Evidence canvas assignment" }) as HTMLSelectElement).value).toBe("30");
  });

  it.each([
    { finishedId: 30, nextId: 10, currentTool: "evidence", nextTool: "legacy" },
    { finishedId: 10, nextId: 30, currentTool: "legacy", nextTool: "evidence" },
  ])("opens the matching $nextTool tool for Next task after assignment $finishedId", ({ finishedId, nextId, currentTool, nextTool }) => {
    renderMixedWorkspace(
      `assignment=${finishedId}&tool=${currentTool}`,
      true,
      mixedAssignments.map((item) => item.id === finishedId ? { ...item, status: "submitted" } : item),
    );

    fireEvent.click(screen.getByRole("button", { name: "Next task" }));

    expect((screen.getByRole("combobox", { name: "Task" }) as HTMLSelectElement).value).toBe(String(nextId));
    expect(new URLSearchParams(window.location.search).get("tool")).toBe(nextTool);
    expect((screen.getByRole("button", { name: "Submit task for this paper" }) as HTMLButtonElement).disabled).toBe(false);
    if (nextTool === "evidence") {
      expect((screen.getByRole("combobox", { name: "Evidence canvas assignment" }) as HTMLSelectElement).value).toBe("30");
    } else {
      expect(screen.queryByRole("combobox", { name: "Evidence canvas assignment" })).toBeNull();
    }
  });

  it.each([
    { documentId: 1, assignmentId: 10, tool: "legacy", direction: "Next", nextDocumentId: 2, nextAssignmentId: 30, nextTool: "evidence" },
    { documentId: 2, assignmentId: 30, tool: "evidence", direction: "Prev", nextDocumentId: 1, nextAssignmentId: 10, nextTool: "legacy" },
  ])("opens the matching $nextTool tool after moving to document $nextDocumentId", ({ documentId, assignmentId, tool, direction, nextDocumentId, nextAssignmentId, nextTool }) => {
    window.history.replaceState(
      null,
      "",
      `/annotator/workbench?project=1&document=${documentId}&assignment=${assignmentId}&view=annotate&tool=${tool}`,
    );
    render(<DocumentToolHarness initialDocumentId={documentId} />);

    fireEvent.click(screen.getByRole("button", { name: direction }));

    expect(new URLSearchParams(window.location.search).get("document")).toBe(String(nextDocumentId));
    expect((screen.getByRole("combobox", { name: "Assignment to submit" }) as HTMLSelectElement).value).toBe(String(nextAssignmentId));
    expect(new URLSearchParams(window.location.search).get("tool")).toBe(nextTool);
    expect((screen.getByRole("button", { name: "Submit task for this paper" }) as HTMLButtonElement).disabled).toBe(false);
    if (nextTool === "evidence") {
      expect((screen.getByRole("combobox", { name: "Evidence canvas assignment" }) as HTMLSelectElement).value).toBe("30");
    } else {
      expect(screen.queryByRole("combobox", { name: "Evidence canvas assignment" })).toBeNull();
    }
  });

  it("switches from evidence to spans and relations and back when evidence is the first assignment", () => {
    renderMixedWorkspace("assignment=30&tool=evidence");

    fireEvent.click(screen.getByRole("button", { name: /^Spans & relations/ }));
    expect(new URLSearchParams(window.location.search).get("tool")).toBe("legacy");
    expect((screen.getByRole("combobox", { name: "Assignment to submit" }) as HTMLSelectElement).value).toBe("10");
    expect(screen.queryByRole("combobox", { name: "Evidence canvas assignment" })).toBeNull();
    expect(screen.getByRole("button", { name: /^Disease/ })).toBeTruthy();
    expect(screen.getByRole("button", { name: /^Associated with/ })).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Evidence blocks/ }));
    expect(new URLSearchParams(window.location.search).get("tool")).toBe("evidence");
    expect((screen.getByRole("combobox", { name: "Assignment to submit" }) as HTMLSelectElement).value).toBe("30");
    expect((screen.getByRole("combobox", { name: "Evidence canvas assignment" }) as HTMLSelectElement).value).toBe("30");
  });

  it("preserves the evidence assignment and tool while switching mobile panes", () => {
    vi.spyOn(window, "matchMedia").mockImplementation((query) => ({
      matches: true,
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: () => false,
    }));
    renderMixedWorkspace("assignment=30&tool=evidence&pane=document");

    expect(screen.getByRole("combobox", { name: "Evidence canvas assignment" })).toBeTruthy();
    for (const pane of ["Queue", "Tools", "Review", "Document"]) {
      fireEvent.click(screen.getByRole("tab", { name: pane }));
      expect(new URLSearchParams(window.location.search).get("pane")).toBe(pane.toLowerCase());
      expect(new URLSearchParams(window.location.search).get("assignment")).toBe("30");
      expect(new URLSearchParams(window.location.search).get("tool")).toBe("evidence");
      expect((screen.getByRole("combobox", { name: "Assignment to submit" }) as HTMLSelectElement).value).toBe("30");
      if (pane !== "Document") {
        expect(screen.queryByRole("combobox", { name: "Evidence canvas assignment" })).toBeNull();
      }
    }
    expect((screen.getByRole("combobox", { name: "Evidence canvas assignment" }) as HTMLSelectElement).value).toBe("30");
  });
});

describe("paper navigation", () => {
  it("initializes a bare round URL before advancing, reloading, and going Back", async () => {
    window.history.replaceState(null, "", "/my-work/rounds/1");
    const mounted = render(<NavigationHarness />);
    await waitFor(() => expect(new URLSearchParams(window.location.search).get("document")).toBe("1"));
    expect(new URLSearchParams(window.location.search).get("assignment")).toBe("10");
    expect((screen.getByRole("combobox", { name: "Task" }) as HTMLSelectElement).value).toBe("10");
    fireEvent.click(screen.getByRole("button", { name: "Next document" }));
    await waitFor(() => expect(new URLSearchParams(window.location.search).get("document")).toBe("2"));
    mounted.unmount();
    render(<NavigationHarness />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Paper 2 · To do" }).getAttribute("aria-current")).toBe("true"));
    expect((screen.getByRole("combobox", { name: "Task" }) as HTMLSelectElement).value).toBe("20");
    act(() => window.history.back());
    await waitFor(() => expect(new URLSearchParams(window.location.search).get("document")).toBe("1"));
    await waitFor(() => expect((screen.getByRole("combobox", { name: "Task" }) as HTMLSelectElement).value).toBe("10"));
  });

  it("initializes an empty-query My Work page and continues to the next unfinished paper", async () => {
    window.history.replaceState(null, "", "/my-work");
    render(<NavigationHarness defaultView="progress" />);
    expect(screen.getByRole("heading", { name: "My Work" })).toBeTruthy();
    await waitFor(() => expect(new URLSearchParams(window.location.search).get("document")).toBe("1"));
    expect(new URLSearchParams(window.location.search).get("assignment")).toBe("10");
    fireEvent.click(screen.getByRole("button", { name: "Continue annotating" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Paper 2 · To do" }).getAttribute("aria-current")).toBe("true"));
    expect(new URLSearchParams(window.location.search).get("document")).toBe("2");
    expect(new URLSearchParams(window.location.search).get("assignment")).toBe("20");
  });

  it.each([true, false])("moves from a submitted paper through Next document and queue, restoring browser history (canonical=%s)", async (canonical) => {
    window.history.replaceState(null, "", "/my-work/rounds/1?project=1&document=1&assignment=10&view=annotate");
    render(<NavigationHarness canonical={canonical} />);
    fireEvent.click(screen.getByRole("button", { name: "Next document" }));
    await waitFor(() => expect(new URLSearchParams(window.location.search).get("document")).toBe("2"));
    await waitFor(() => expect(screen.getByRole("button", { name: "Paper 2 · To do" }).getAttribute("aria-current")).toBe("true"));
    expect((screen.getByRole("combobox", { name: "Task" }) as HTMLSelectElement).value).toBe("20");
    expect(new URLSearchParams(window.location.search).get("assignment")).toBe("20");

    fireEvent.click(screen.getByRole("button", { name: "Paper 3 · To do" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Paper 3 · To do" }).getAttribute("aria-current")).toBe("true"));
    expect(new URLSearchParams(window.location.search).get("document")).toBe("3");
    expect((screen.getByRole("combobox", { name: "Task" }) as HTMLSelectElement).value).toBe("30");

    act(() => window.history.back());
    await waitFor(() => expect(new URLSearchParams(window.location.search).get("document")).toBe("2"));
    await waitFor(() => expect(screen.getByRole("button", { name: "Paper 2 · To do" }).getAttribute("aria-current")).toBe("true"));
    act(() => window.history.forward());
    await waitFor(() => expect(screen.getByRole("button", { name: "Paper 3 · To do" }).getAttribute("aria-current")).toBe("true"));
    expect(mocks.createSubmission).not.toHaveBeenCalled();
  });

  it.each([
    { requested: 10, resolved: 20 },
    { requested: 21, resolved: 21 },
  ])("opens a deep-linked paper with assignment $requested resolved to $resolved", async ({ requested, resolved }) => {
    window.history.replaceState(null, "", `/my-work/rounds/1?project=1&document=2&assignment=${requested}&view=annotate`);
    render(<NavigationHarness />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Paper 2 · To do" }).getAttribute("aria-current")).toBe("true"));
    expect(new URLSearchParams(window.location.search).get("document")).toBe("2");
    expect((screen.getByRole("combobox", { name: "Task" }) as HTMLSelectElement).value).toBe(String(resolved));
    expect(new URLSearchParams(window.location.search).get("assignment")).toBe(String(resolved));
  });
});


const labelChoices = [
  { name: "Clinical", color: "#4d6e5b", description: null },
  { name: "Excluded", color: "#4d6e5b", description: null },
];
function labelWorkbench(type: "doc_label" | "sentence_label", withAnnotation = true): AnnotationWorkbench {
  const task: AnnotationWorkbenchTask = { ...classificationTask, annotation_type: type, labels: labelChoices,
    annotation_type_spec: { ...classificationTask.annotation_type_spec, name: type, requires_span: type === "sentence_label", selection_mode: type === "sentence_label" ? "sentence_range" : "document" } };
  const annotation: Annotation = {
    id: 71, project_id: 1, document_id: 1, annotation_type: type, label: "Clinical",
    start_offset: type === "sentence_label" ? 0 : null, end_offset: type === "sentence_label" ? 12 : null,
    text_span: type === "sentence_label" ? documentItem.text : null,
    source: "human", status: "draft", annotator_id: "max", annotator_user_id: 1,
    confidence: null, model_checkpoint_id: null, guideline_version_id: null, structure_version_id: 1,
    head_annotation_id: null, tail_annotation_id: null, evidence: {}, attributes: {}, evidence_block: null,
    created_at: "2026-01-01T00:00:00Z", updated_at: "2026-01-01T00:00:00Z",
  };
  return { ...workbench, project: { ...project, tasks: [task] }, tasks: [task],
    annotation_type_specs: [task.annotation_type_spec], annotations: withAnnotation ? [annotation] : [] };
}

describe("annotation label safety and shortcuts", () => {
  beforeEach(() => {
    window.history.replaceState(null, "", "/annotator/workbench?view=annotate&document=1");
    mocks.createAnnotation.mockResolvedValue(labelWorkbench("doc_label").annotations[0]);
    mocks.deleteAnnotation.mockResolvedValue(undefined);
  });
  it.each(["doc_label", "sentence_label"] satisfies Array<"doc_label" | "sentence_label">)("relabels %s without deleting its record and preserves it if saving fails", async (type) => {
    const initialWorkbench = labelWorkbench(type);
    mocks.updateAnnotation.mockRejectedValue(new Error("Save unavailable"));
    render(<Harness personal initialAssignments={[]} initialWorkbench={initialWorkbench} />);
    if (type === "sentence_label") fireEvent.click(screen.getByRole("button", { name: "Change label for sentence 1, Clinical" }));
    fireEvent.click(screen.getByRole(type === "sentence_label" ? "menuitem" : "button", { name: /Excluded/ }));
    await waitFor(() => expect(mocks.updateAnnotation).toHaveBeenCalledWith(71, { label: "Excluded" }));
    expect(mocks.deleteAnnotation).not.toHaveBeenCalled();
    expect(mocks.createAnnotation).not.toHaveBeenCalled();
    expect(screen.getAllByText("Clinical").length).toBeGreaterThan(0);
  });

  it("disables document-label actions while the save is unresolved", async () => {
    mocks.updateAnnotation.mockImplementation(() => new Promise(() => undefined));
    render(<Harness personal initialAssignments={[]} initialWorkbench={labelWorkbench("doc_label")} />);
    fireEvent.click(screen.getByRole("button", { name: /Excluded/ }));
    expect(screen.getByRole("button", { name: /^Clinical\s*Selected$/ }).hasAttribute("disabled")).toBe(true);
    expect(screen.getByRole("button", { name: /Excluded/ }).hasAttribute("disabled")).toBe(true);
    fireEvent.keyDown(window, { key: "1", altKey: true });
    expect(mocks.updateAnnotation).toHaveBeenCalledTimes(1);
    expect(mocks.deleteAnnotation).not.toHaveBeenCalled();
  });

  it("uses Alt-number for document labels and ignores modifier combinations or an open dialog", async () => {
    const initialWorkbench = labelWorkbench("doc_label");
    const original = initialWorkbench.annotations[0];
    mocks.updateAnnotation.mockResolvedValue({ ...original, label: "Excluded" });
    render(<Harness personal initialAssignments={[]} initialWorkbench={initialWorkbench} />);
    fireEvent.keyDown(window, { key: "2", altKey: true, ctrlKey: true });
    expect(mocks.updateAnnotation).not.toHaveBeenCalled();
    const dialog = document.createElement("div");
    dialog.setAttribute("role", "dialog");
    document.body.append(dialog);
    fireEvent.keyDown(window, { key: "2", altKey: true });
    expect(mocks.updateAnnotation).not.toHaveBeenCalled();
    dialog.remove();
    fireEvent.keyDown(window, { key: "2", altKey: true });
    await waitFor(() => expect(mocks.updateAnnotation).toHaveBeenCalledWith(71, { label: "Excluded" }));
  });

  it("uses the sentence menu's number keys without switching views", async () => {
    const initialWorkbench = labelWorkbench("sentence_label");
    mocks.updateAnnotation.mockResolvedValue({ ...initialWorkbench.annotations[0], label: "Excluded" });
    render(<Harness personal initialAssignments={[]} initialWorkbench={initialWorkbench} />);
    fireEvent.click(screen.getByRole("button", { name: "Change label for sentence 1, Clinical" }));
    fireEvent.keyDown(window, { key: "2" });
    await waitFor(() => expect(mocks.updateAnnotation).toHaveBeenCalledWith(71, { label: "Excluded" }));
    expect(screen.getByText("Disease text")).toBeTruthy();
  });

  it("does not leave the paper editor when pressing 2", () => {
    render(<NavigationHarness />);
    fireEvent.keyDown(window, { key: "2" });
    expect(screen.getByRole("button", { name: /Next document/ })).toBeTruthy();
  });
});

describe("document task links", () => {
  it("selects the linked document task and allows the picker to select another task", async () => {
    window.history.replaceState(null, "", "/my-work?project=1&document=1&view=annotate&task=1&tool=legacy");
    render(<NavigationHarness canonical={false} />);
    await waitFor(() => expect(screen.getByRole("combobox", { name: "Task" })).toHaveProperty("value", "11"));
    fireEvent.change(screen.getByRole("combobox", { name: "Task" }), { target: { value: "10" } });
    await waitFor(() => expect(screen.getByRole("combobox", { name: "Task" })).toHaveProperty("value", "10"));
    expect(new URLSearchParams(window.location.search).get("task")).toBe("2");
  });

  it("ignores a task outside the current project", async () => {
    window.history.replaceState(null, "", "/my-work?project=1&document=1&view=annotate&task=999&tool=legacy");
    render(<NavigationHarness canonical={false} />);
    await waitFor(() => expect(screen.getByRole("combobox", { name: "Task" })).toHaveProperty("value", "10"));
  });
});

describe("modal dialog inline errors", () => {
  const lockedSpan: Annotation = {
    id: 51,
    project_id: 1,
    document_id: 1,
    annotation_type: "entity",
    label: "Disease",
    start_offset: 0,
    end_offset: 7,
    text_span: "Disease",
    source: "human",
    status: "draft",
    confidence: null,
    annotator_user_id: 1,
    annotator_id: "max",
    model_checkpoint_id: null,
    guideline_version_id: null,
    structure_version_id: 1,
    head_annotation_id: null,
    tail_annotation_id: null,
    evidence: {},
    attributes: {},
    evidence_block: null,
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
  };

  beforeEach(() => {
    window.history.replaceState(null, "", "/annotator/workbench");
    vi.clearAllMocks();
    mocks.createSubmission.mockResolvedValue({});
    mocks.reopenPersonalTaskAssignment.mockResolvedValue({
      ...assignment(10, "in_progress"),
    });
  });

  it("shows submission errors inline inside the submit dialog and clears on dismiss", async () => {
    mocks.createSubmission.mockRejectedValue(new Error("Submission rejected by server"));
    render(<Harness personal />);
    fireEvent.click(screen.getByRole("button", { name: /Clinical trial abstract.*Start/ }));
    fireEvent.click(screen.getByRole("button", { name: "Submit task for this paper" }));

    const dialog = screen.getByRole("dialog", { name: "Submit this paper task?" });
    fireEvent.click(within(dialog).getByRole("checkbox", {
      name: "I confirm that this paper has no annotations for this task.",
    }));
    fireEvent.click(within(dialog).getByRole("button", { name: "Submit with no annotations" }));

    await waitFor(() => expect(mocks.createSubmission).toHaveBeenCalledTimes(1));
    const alert = await within(dialog).findByRole("alert");
    expect(alert.textContent).toBe("Submission rejected by server");
    expect(screen.getByRole("dialog", { name: "Submit this paper task?" })).toBeTruthy();

    fireEvent.click(within(dialog).getByRole("button", { name: "Keep editing" }));
    expect(screen.queryByRole("dialog")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Submit task for this paper" }));
    const reopened = screen.getByRole("dialog", { name: "Submit this paper task?" });
    expect(within(reopened).queryByRole("alert")).toBeNull();
  });

  it.each(["project", "workbench"] as const)(
    "shows Changes saved instead of Save failed when post-submit %s refresh rejects",
    async (failingRefresh) => {
      const setError = vi.fn();
      const refreshError = new Error(`Post-submit ${failingRefresh} refresh failed`);
      render(
        <Harness
          personal
          setError={setError}
          refreshProjectData={
            failingRefresh === "project" ? async () => { throw refreshError; } : async () => undefined
          }
          refreshWorkbench={
            failingRefresh === "workbench" ? async () => { throw refreshError; } : async () => undefined
          }
        />,
      );
      fireEvent.click(screen.getByRole("button", { name: /Clinical trial abstract.*Start/ }));
      fireEvent.click(screen.getByRole("button", { name: "Submit task for this paper" }));

      const dialog = screen.getByRole("dialog", { name: "Submit this paper task?" });
      fireEvent.click(within(dialog).getByRole("checkbox", {
        name: "I confirm that this paper has no annotations for this task.",
      }));
      fireEvent.click(within(dialog).getByRole("button", { name: "Submit with no annotations" }));

      await waitFor(() => expect(mocks.createSubmission).toHaveBeenCalledTimes(1));
      await waitFor(() => expect(setError).toHaveBeenCalledWith(refreshError.message));
      expect(screen.queryByRole("dialog")).toBeNull();
      expect(screen.queryByText("Save failed")).toBeNull();
      expect(screen.getByText("Changes saved")).toBeTruthy();
    },
  );

  it("shows reopen errors inline inside the reopen dialog and clears on dismiss", async () => {
    mocks.reopenPersonalTaskAssignment.mockRejectedValue(new Error("Round already closed"));
    render(<Harness personal initialAssignments={[assignment(10, "submitted")]} />);
    fireEvent.click(screen.getByRole("button", { name: /Clinical trial abstract.*Review/ }));
    fireEvent.click(screen.getByRole("button", { name: "Reopen this paper task" }));

    const dialog = screen.getByRole("dialog", { name: "Reopen this paper task for editing?" });
    fireEvent.click(within(dialog).getByRole("button", { name: "Reopen and edit" }));

    await waitFor(() => expect(mocks.reopenPersonalTaskAssignment).toHaveBeenCalledTimes(1));
    const alert = await within(dialog).findByRole("alert");
    expect(alert.textContent).toBe("Round already closed");
    expect(screen.getByRole("dialog", { name: "Reopen this paper task for editing?" })).toBeTruthy();

    fireEvent.click(within(dialog).getByRole("button", { name: "Keep read-only" }));
    expect(screen.queryByRole("dialog")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Reopen this paper task" }));
    const reopened = screen.getByRole("dialog", { name: "Reopen this paper task for editing?" });
    expect(within(reopened).queryByRole("alert")).toBeNull();
  });

  it("shows correction-lock errors inline inside the delete dialog for keyboard Delete", async () => {
    render(
      <Harness
        personal
        initialWorkbench={{
          ...workbench,
          annotations: [lockedSpan],
          correction_locked_annotation_ids: [51],
        }}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: /Clinical trial abstract.*Start/ }));
    const docPanel = screen.getByRole("tabpanel", { name: "Document" });
    fireEvent.click(within(docPanel).getByRole("button", { name: "Disease: Disease" }));
    fireEvent.keyDown(screen.getByRole("menu", { name: "Annotation actions" }), { key: "Escape" });
    fireEvent.keyDown(window, { key: "Delete" });

    const dialog = screen.getByRole("alertdialog", { name: "Delete annotation?" });
    fireEvent.click(within(dialog).getByRole("button", { name: "Delete annotation" }));

    const alert = await within(dialog).findByRole("alert");
    expect(alert.textContent).toBe("This annotation is referenced by a correction and cannot be deleted.");
    expect(mocks.deleteAnnotation).not.toHaveBeenCalled();

    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("alertdialog")).toBeNull();
  });

  it("shows relation-lock errors inline inside the delete dialog for keyboard Backspace", async () => {
    const relationTask: AnnotationWorkbenchTask = {
      ...entityTask,
      id: 2,
      annotation_type: "relation",
      display_name: "Relations",
      labels: [{ name: "Associated", color: "#4d6e5b", description: null }],
      annotation_type_spec: {
        ...entityTask.annotation_type_spec,
        name: "relation",
        requires_span: false,
        requires_head_tail: true,
        selection_mode: "head_tail",
      },
    };
    const secondSpan: Annotation = {
      ...lockedSpan,
      id: 52,
      start_offset: 8,
      end_offset: 12,
      text_span: "text",
    };
    const relation: Annotation = {
      ...lockedSpan,
      id: 61,
      annotation_type: "relation",
      label: "Associated",
      start_offset: null,
      end_offset: null,
      text_span: null,
      head_annotation_id: 51,
      tail_annotation_id: 52,
    };

    render(
      <Harness
        personal
        initialWorkbench={{
          ...workbench,
          project: {
            ...project,
            tasks: [entityTask, relationTask],
            annotation_schema: {
              labels: {
                entity: entityTask.labels,
                relation: relationTask.labels,
              },
            },
          },
          tasks: [entityTask, relationTask],
          annotation_type_specs: [entityTask.annotation_type_spec, relationTask.annotation_type_spec],
          annotations: [lockedSpan, secondSpan, relation],
        }}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: /Clinical trial abstract.*Start/ }));
    const docPanel = screen.getByRole("tabpanel", { name: "Document" });
    fireEvent.click(within(docPanel).getByRole("button", { name: "Disease: Disease" }));
    fireEvent.keyDown(screen.getByRole("menu", { name: "Annotation actions" }), { key: "Escape" });
    fireEvent.keyDown(window, { key: "Backspace" });

    const dialog = screen.getByRole("alertdialog", { name: "Delete annotation?" });
    fireEvent.click(within(dialog).getByRole("button", { name: "Delete annotation" }));

    const alert = await within(dialog).findByRole("alert");
    expect(alert.textContent).toBe("Delete the referencing relation from its own assignment before deleting this annotation.");
    expect(mocks.deleteAnnotation).not.toHaveBeenCalled();
  });

  it("clears busy and save status when unmounting or changing scope during a save or reopen and ignores stale completions", async () => {
    let resolveCreate!: (value: Annotation) => void;
    mocks.createAnnotation.mockImplementationOnce(
      () => new Promise<Annotation>((resolve) => { resolveCreate = resolve; }),
    );
    const setBusy = vi.fn();
    const docWorkbench: AnnotationWorkbench = {
      ...workbench,
      project: { ...project, tasks: [classificationTask], annotation_schema: { labels: { doc_label: classificationTask.labels } } },
      tasks: [classificationTask],
      annotation_type_specs: [classificationTask.annotation_type_spec],
    };
    const docAssignment = { ...assignment(10, "assigned"), task_id: classificationTask.id };

    const firstRender = render(
      <BrowserRouter>
        <AnnotatorWorkspace
          projects={[docWorkbench.project]}
          selectedProject={docWorkbench.project}
          selectedProjectId={1}
          setSelectedProjectId={vi.fn()}
          documents={[documentItem]}
          assignments={[docAssignment]}
          annotatorId="max"
          projectProgress={null}
          selectedDocumentId={1}
          setSelectedDocumentId={vi.fn()}
          workbench={docWorkbench}
          setWorkbench={vi.fn()}
          busy={false}
          setBusy={setBusy}
          setError={vi.fn()}
          refreshProjectData={async () => undefined}
          refreshWorkbench={async () => undefined}
          defaultView="annotate"
        />
      </BrowserRouter>,
    );

    fireEvent.click(within(screen.getByRole("tabpanel", { name: "Tools" })).getByRole("button", { name: /Clinical/ }));
    expect(setBusy).toHaveBeenCalledWith(true);

    setBusy.mockClear();
    firstRender.unmount();
    expect(setBusy).toHaveBeenCalledWith(false);

    setBusy.mockClear();
    await act(async () => {
      resolveCreate({
        ...lockedSpan,
        id: 201,
        annotation_type: "doc_label",
        label: "Clinical",
        start_offset: null,
        end_offset: null,
        text_span: null,
      });
      await Promise.resolve();
    });
    expect(setBusy).not.toHaveBeenCalled();

    // Changing document scope while a save is in flight clears busy and saveStatus and ignores stale completion.
    let resolveScopedCreate!: (value: Annotation) => void;
    mocks.createAnnotation.mockImplementationOnce(
      () => new Promise<Annotation>((resolve) => { resolveScopedCreate = resolve; }),
    );
    const doc2: Document = { ...documentItem, id: 2, external_id: "PMID-2", title: "Second paper" };
    const doc2Workbench: AnnotationWorkbench = { ...docWorkbench, document: doc2 };
    const scopedBusy = vi.fn();
    const baseProps = {
      projects: [docWorkbench.project],
      selectedProject: docWorkbench.project,
      selectedProjectId: 1,
      setSelectedProjectId: vi.fn(),
      documents: [documentItem, doc2],
      assignments: [docAssignment, { ...assignment(11, "assigned"), task_id: classificationTask.id, document_id: 2 }],
      annotatorId: "max",
      projectProgress: null,
      setSelectedDocumentId: vi.fn(),
      setWorkbench: vi.fn(),
      busy: false,
      setBusy: scopedBusy,
      setError: vi.fn(),
      refreshProjectData: async () => undefined,
      refreshWorkbench: async () => undefined,
      defaultView: "annotate" as const,
    };

    const { rerender } = render(
      <BrowserRouter>
        <AnnotatorWorkspace {...baseProps} selectedDocumentId={1} workbench={docWorkbench} />
      </BrowserRouter>,
    );

    fireEvent.click(within(screen.getByRole("tabpanel", { name: "Tools" })).getByRole("button", { name: /Clinical/ }));
    expect(screen.getByRole("status").textContent).toContain("Saving…");

    scopedBusy.mockClear();
    rerender(
      <BrowserRouter>
        <AnnotatorWorkspace {...baseProps} selectedDocumentId={2} workbench={doc2Workbench} />
      </BrowserRouter>,
    );
    await waitFor(() => expect(scopedBusy).toHaveBeenCalledWith(false));
    expect(screen.getByRole("status").textContent).toContain("No unsaved changes");

    await act(async () => {
      resolveScopedCreate({
        ...lockedSpan,
        id: 202,
        annotation_type: "doc_label",
        label: "Clinical",
        start_offset: null,
        end_offset: null,
        text_span: null,
      });
      await Promise.resolve();
    });
    expect(screen.getByRole("status").textContent).toContain("No unsaved changes");

    // Unmounting while reopenPersonalTaskAssignment is in flight clears busy.
    let resolveReopen!: (value: TaskAssignment) => void;
    mocks.reopenPersonalTaskAssignment.mockImplementationOnce(
      () => new Promise<TaskAssignment>((resolve) => { resolveReopen = resolve; }),
    );
    const reopenBusy = vi.fn();
    const submittedAssignment = { ...docAssignment, status: "submitted" as const };
    const reopenRender = render(
      <BrowserRouter>
        <AnnotatorWorkspace
          {...baseProps}
          allowAssignmentlessSubmit
          assignments={[submittedAssignment]}
          selectedDocumentId={1}
          workbench={docWorkbench}
          setBusy={reopenBusy}
        />
      </BrowserRouter>,
    );
    fireEvent.click(screen.getByRole("button", { name: "Reopen this paper task" }));
    fireEvent.click(screen.getByRole("button", { name: "Reopen and edit" }));
    expect(reopenBusy).toHaveBeenCalledWith(true);

    reopenBusy.mockClear();
    reopenRender.unmount();
    expect(reopenBusy).toHaveBeenCalledWith(false);
    await act(async () => {
      resolveReopen({ ...submittedAssignment, status: "in_progress" });
      await Promise.resolve();
    });
  });

  it("asks before leaving or submitting when evidence block edits are unsaved", async () => {
    const evidenceTask: AnnotationWorkbenchTask = {
      ...entityTask,
      id: 3,
      annotation_type: "evidence_block",
      display_name: "Evidence blocks",
      labels: [{ name: "support", color: "#4d6e5b", description: null }],
      annotation_type_spec: {
        ...entityTask.annotation_type_spec,
        name: "evidence_block",
        requires_span: false,
        selection_mode: "sentence_range",
        renderer_key: "evidence_block_v1",
        relation_endpoint_allowed: false,
        handler_key: "evidence_block_v1",
      },
    };
    const doc2: Document = { ...documentItem, id: 2, external_id: "PMID-2", title: "Second paper" };
    const project2: Project = { ...project, id: 2, name: "Second project" };
    const mixedProject: Project = { ...project, tasks: [evidenceTask, entityTask] };
    const mixedWorkbench: AnnotationWorkbench = {
      ...workbench,
      project: mixedProject,
      tasks: [evidenceTask, entityTask],
      annotation_type_specs: [evidenceTask.annotation_type_spec, entityTask.annotation_type_spec],
    };
    const evidenceAssignment: TaskAssignment = {
      ...assignment(30, "in_progress"),
      task_id: evidenceTask.id,
      target_version_id: 101,
    };
    const entityAssignment: TaskAssignment = {
      ...assignment(31, "assigned"),
      task_id: entityTask.id,
    };
    const doc2Assignment: TaskAssignment = {
      ...assignment(32, "assigned"),
      task_id: evidenceTask.id,
      document_id: 2,
      target_version_id: 101,
    };
    const setSelectedDocumentId = vi.fn();
    window.history.replaceState(null, "", "/annotator/workbench?view=annotate&tool=evidence&document=1&assignment=30");

    render(
      <BrowserRouter>
        <AnnotatorWorkspace
          projects={[mixedProject, project2]}
          selectedProject={mixedProject}
          selectedProjectId={1}
          setSelectedProjectId={vi.fn()}
          documents={[documentItem, doc2]}
          assignments={[evidenceAssignment, entityAssignment, doc2Assignment]}
          annotatorId="max"
          projectProgress={null}
          selectedDocumentId={1}
          setSelectedDocumentId={setSelectedDocumentId}
          workbench={mixedWorkbench}
          setWorkbench={vi.fn()}
          busy={false}
          setBusy={vi.fn()}
          setError={vi.fn()}
          refreshProjectData={async () => undefined}
          refreshWorkbench={async () => undefined}
          defaultView="annotate"
        />
      </BrowserRouter>,
    );

    // Mark evidence edits dirty via EvidenceBlockCanvas callback.
    fireEvent.click(screen.getByRole("button", { name: "Mock mark evidence dirty" }));

    // 1. Leaving via My Work tab asks first; Cancel keeps user on Annotate.
    fireEvent.click(screen.getByRole("tab", { name: /My Work/ }));
    let dialog = screen.getByRole("alertdialog");
    expect(dialog.textContent).toContain("Discard unsaved evidence block edits?");
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(screen.getByRole("button", { name: "Mock mark evidence dirty" })).toBeTruthy();

    // 2. Switching documents via Next asks first; Cancel does not change selected document.
    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    dialog = screen.getByRole("alertdialog");
    expect(dialog.textContent).toContain("Discard unsaved evidence block edits?");
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(setSelectedDocumentId).not.toHaveBeenCalled();

    // 3. Switching project asks first.
    fireEvent.change(screen.getByLabelText("Project"), { target: { value: "2" } });
    dialog = screen.getByRole("alertdialog");
    expect(dialog.textContent).toContain("Discard unsaved evidence block edits?");
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));

    // 4. Switching assignment asks first.
    fireEvent.change(screen.getByLabelText("Assignment to submit"), { target: { value: "31" } });
    dialog = screen.getByRole("alertdialog");
    expect(dialog.textContent).toContain("Discard unsaved evidence block edits?");
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));

    // 5. Switching annotation tool away from Evidence asks first.
    fireEvent.click(screen.getByRole("button", { name: "Spans & relations" }));
    dialog = screen.getByRole("alertdialog");
    expect(dialog.textContent).toContain("Discard unsaved evidence block edits?");
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));

    // 6. Submitting asks before opening the submit dialog; confirming proceeds to submit dialog.
    fireEvent.click(screen.getByRole("button", { name: "Submit task for this paper" }));
    dialog = screen.getByRole("alertdialog");
    expect(dialog.textContent).toContain("Submit with unsaved evidence block edits?");
    expect(screen.queryByRole("dialog", { name: "Submit this assignment?" })).toBeNull();
    fireEvent.click(within(dialog).getByRole("button", { name: /Submit|Discard/i }));
    expect(screen.getByRole("dialog", { name: "Submit this assignment?" })).toBeTruthy();
  });

  it("assigns unique label hotkeys without collisions and ignores shortcuts while typing, composing, or in evidence mode", () => {
    const collidingLabels = [
      { name: "Drug", color: "#4d6e5b", description: null },
      { name: "Disease", color: "#4d6e5b", description: null },
      { name: "Dose", color: "#4d6e5b", description: null },
      { name: "AAA", color: "#4d6e5b", description: null },
      { name: "AA", color: "#4d6e5b", description: null },
      { name: "A", color: "#4d6e5b", description: null },
      { name: "A1", color: "#4d6e5b", description: null },
      { name: "A2", color: "#4d6e5b", description: null },
      { name: "A3", color: "#4d6e5b", description: null },
      { name: "A4", color: "#4d6e5b", description: null },
      { name: "A5", color: "#4d6e5b", description: null },
      { name: "A6", color: "#4d6e5b", description: null },
      { name: "A7", color: "#4d6e5b", description: null },
      { name: "A8", color: "#4d6e5b", description: null },
      { name: "A9", color: "#4d6e5b", description: null },
    ];
    const relationTask: AnnotationWorkbenchTask = {
      ...entityTask,
      id: 2,
      annotation_type: "relation",
      display_name: "Relations",
      labels: [
        { name: "Regulates", color: "#4d6e5b", description: null },
        { name: "Relates", color: "#4d6e5b", description: null },
      ],
      annotation_type_spec: {
        ...entityTask.annotation_type_spec,
        name: "relation",
        requires_span: false,
        requires_head_tail: true,
        selection_mode: "relation",
      },
    };
    const evidenceTask: AnnotationWorkbenchTask = {
      ...entityTask,
      id: 3,
      annotation_type: "evidence_block",
      display_name: "Evidence blocks",
      labels: [{ name: "support", color: "#4d6e5b", description: null }],
      annotation_type_spec: {
        ...entityTask.annotation_type_spec,
        name: "evidence_block",
        requires_span: false,
        selection_mode: "sentence_range",
        renderer_key: "evidence_block_v1",
        relation_endpoint_allowed: false,
        handler_key: "evidence_block_v1",
      },
    };
    const multiEntityTask: AnnotationWorkbenchTask = {
      ...entityTask,
      labels: collidingLabels,
    };
    const multiProject: Project = {
      ...project,
      annotation_validation_mode: "relaxed",
      tasks: [multiEntityTask, relationTask, evidenceTask],
      annotation_schema: { labels: { entity: collidingLabels, relation: relationTask.labels } },
    };
    const multiWorkbench: AnnotationWorkbench = {
      ...workbench,
      project: multiProject,
      tasks: [multiEntityTask, relationTask, evidenceTask],
      annotation_type_specs: [
        multiEntityTask.annotation_type_spec,
        relationTask.annotation_type_spec,
        evidenceTask.annotation_type_spec,
      ],
    };

    render(
      <BrowserRouter>
        <div>
          <div role="textbox" tabIndex={0} data-testid="aria-textbox">
            <span>nested text</span>
          </div>
          <AnnotatorWorkspace
            projects={[multiProject]}
            selectedProject={multiProject}
            selectedProjectId={1}
            setSelectedProjectId={vi.fn()}
            documents={[documentItem]}
            assignments={[assignment(10, "assigned"), { ...assignment(11, "assigned"), task_id: relationTask.id }, { ...assignment(12, "assigned"), task_id: evidenceTask.id }]}
            annotatorId="max"
            projectProgress={null}
            selectedDocumentId={1}
            setSelectedDocumentId={vi.fn()}
            workbench={multiWorkbench}
            setWorkbench={vi.fn()}
            busy={false}
            setBusy={vi.fn()}
            setError={vi.fn()}
            refreshProjectData={async () => undefined}
            refreshWorkbench={async () => undefined}
            defaultView="annotate"
          />
        </div>
      </BrowserRouter>,
    );

    const toolsPane = screen.getByRole("tabpanel", { name: "Tools" });
    const entityHeading = within(toolsPane).getByRole("heading", { name: "Entity labels" });
    const entitySection = entityHeading.closest("section")!;
    const entityKbds = Array.from(entitySection.querySelectorAll("kbd")).map((el) => el.textContent);
    expect(entityKbds.length).toBeGreaterThan(0);
    expect(new Set(entityKbds).size).toBe(entityKbds.length);
    // Reserved keys R (relation), 1 and 2 (views) must not be assigned.
    expect(entityKbds).not.toContain("R");
    expect(entityKbds).not.toContain("1");
    expect(entityKbds).not.toContain("2");
    // Exhausted colliding labels omit <kbd> rather than duplicating.
    expect(entityKbds.length).toBeLessThan(collidingLabels.length);

    // Shortcuts ignored when event.target is inside a [role="textbox"] even if focus isn't on input.
    const ariaTextbox = screen.getByTestId("aria-textbox");
    fireEvent.keyDown(ariaTextbox.firstElementChild!, { key: "2" });
    expect(screen.getByRole("tab", { name: /Annotate/ }).getAttribute("aria-selected")).toBe("true");

    // Shortcuts ignored while IME composing.
    fireEvent.keyDown(window, { key: "2", isComposing: true });
    expect(screen.getByRole("tab", { name: /Annotate/ }).getAttribute("aria-selected")).toBe("true");

    // Global 1/2 shortcuts ignored when annotationTool === "evidence".
    fireEvent.click(screen.getByRole("button", { name: "Evidence blocks" }));
    fireEvent.keyDown(window, { key: "2" });
    expect(screen.getByRole("tab", { name: /Annotate/ }).getAttribute("aria-selected")).toBe("true");
  });

  it("preserves a newer text selection made while an earlier span save is in flight", async () => {
    let resolveCreate!: (value: Annotation) => void;
    mocks.createAnnotation.mockImplementationOnce(
      () => new Promise<Annotation>((resolve) => { resolveCreate = resolve; }),
    );
    const removeAllRanges = vi.fn();

    render(<Harness personal />);
    fireEvent.click(screen.getByRole("button", { name: /Clinical trial abstract.*Start/ }));

    const sentence = screen.getByRole("group", { name: "Sentence 1" });
    const textNode = sentence.firstChild!;
    const mockSelection = (start: number, end: number) => {
      const range = {
        startContainer: textNode,
        startOffset: start,
        endContainer: textNode,
        endOffset: end,
        getBoundingClientRect: () => ({ left: 20, top: 40, width: 40, height: 16, right: 60, bottom: 56 }),
      };
      vi.spyOn(window, "getSelection").mockReturnValue({
        isCollapsed: false,
        rangeCount: 1,
        getRangeAt: () => range,
        removeAllRanges,
      } as unknown as Selection);
    };

    // Select "Disease" (0..7) and trigger save.
    mockSelection(0, 7);
    fireEvent.mouseUp(sentence);
    const firstPicker = screen.getByRole("group", { name: "Choose a span label" });
    expect(firstPicker.textContent).toContain('"Disease"');
    fireEvent.click(within(firstPicker).getByRole("button", { name: /Disease/ }));

    // While first save is in flight, user highlights "text" (8..12).
    mockSelection(8, 12);
    fireEvent.mouseUp(sentence);
    expect(screen.getByRole("group", { name: "Choose a span label" }).textContent).toContain('"text"');

    // Resolve first save: the newer "text" selection must survive and removeAllRanges must NOT run.
    await act(async () => {
      resolveCreate({
        ...lockedSpan,
        id: 301,
        start_offset: 0,
        end_offset: 7,
        text_span: "Disease",
      });
      await Promise.resolve();
    });

    expect(screen.getByRole("group", { name: "Choose a span label" }).textContent).toContain('"text"');
    expect(removeAllRanges).not.toHaveBeenCalled();
  });

  it("renders My Work and Annotate without crashing for table_cell and unknown future annotation types", () => {
    const tableCellTask = {
      id: 4,
      project_id: 1,
      annotation_type: "table_cell" as const,
      display_name: "Table cells",
      description: null,
      enabled: true,
      sort_order: 1,
      labels: [{ name: "Header", color: "#4d6e5b", description: null }],
      settings: {},
    };
    const unknownTask = {
      id: 5,
      project_id: 1,
      annotation_type: "future_widget" as AnnotationWorkbenchTask["annotation_type"],
      display_name: "Future widget",
      description: null,
      enabled: true,
      sort_order: 2,
      labels: [],
      settings: {},
    };
    const mixedProject: Project = {
      ...project,
      tasks: [entityTask, tableCellTask, unknownTask],
      annotation_schema: {
        labels: {
          entity: entityTask.labels,
        },
      },
    };

    // 1. My Work view with workbench=null (exercises toWorkbenchTask fallback).
    const progressRender = render(
      <BrowserRouter>
        <AnnotatorWorkspace
          projects={[mixedProject]}
          selectedProject={mixedProject}
          selectedProjectId={1}
          setSelectedProjectId={vi.fn()}
          documents={[documentItem]}
          assignments={[assignment(10, "assigned"), { ...assignment(11, "assigned"), task_id: 4 }]}
          annotatorId="max"
          projectProgress={null}
          selectedDocumentId={null}
          setSelectedDocumentId={vi.fn()}
          workbench={null}
          setWorkbench={vi.fn()}
          busy={false}
          setBusy={vi.fn()}
          setError={vi.fn()}
          refreshProjectData={async () => undefined}
          refreshWorkbench={async () => undefined}
          allowAssignmentlessSubmit
          defaultView="progress"
        />
      </BrowserRouter>,
    );
    expect(screen.getByRole("heading", { name: "My Work" })).toBeTruthy();
    progressRender.unmount();

    // 2. Annotate view when workbench.tasks omits annotation_type_spec on table_cell and unknown types.
    const partialWorkbench: AnnotationWorkbench = {
      ...workbench,
      project: mixedProject,
      tasks: [
        entityTask,
        tableCellTask as unknown as AnnotationWorkbenchTask,
        unknownTask as unknown as AnnotationWorkbenchTask,
      ],
    };
    render(
      <BrowserRouter>
        <AnnotatorWorkspace
          projects={[mixedProject]}
          selectedProject={mixedProject}
          selectedProjectId={1}
          setSelectedProjectId={vi.fn()}
          documents={[documentItem]}
          assignments={[assignment(10, "assigned"), { ...assignment(11, "assigned"), task_id: 4 }]}
          annotatorId="max"
          projectProgress={null}
          selectedDocumentId={1}
          setSelectedDocumentId={vi.fn()}
          workbench={partialWorkbench}
          setWorkbench={vi.fn()}
          busy={false}
          setBusy={vi.fn()}
          setError={vi.fn()}
          refreshProjectData={async () => undefined}
          refreshWorkbench={async () => undefined}
          defaultView="annotate"
        />
      </BrowserRouter>,
    );
    expect(screen.getByRole("heading", { name: "Clinical trial abstract" })).toBeTruthy();
  });
});
