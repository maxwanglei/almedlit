// @vitest-environment jsdom

import { useState } from "react";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import PlatformDialog from "./PlatformDialog";
import type { RoundDraft } from "./api";
import {
  EMPTY_PLATFORM_PROJECT_DATA,
  type PlatformProjectData,
} from "./types";

function Harness(): React.ReactElement {
  const [open, setOpen] = useState(false);
  const complete = async (): Promise<void> => undefined;
  return (
    <>
      <button type="button" onClick={() => setOpen(true)}>
        Open dialog
      </button>
      {open ? (
        <PlatformDialog
          kind="task"
          data={EMPTY_PLATFORM_PROJECT_DATA}
          busy={false}
          onClose={() => setOpen(false)}
          onCreateDataset={complete}
          onCreateRound={complete}
          onScoreFeedback={complete}
          onCreateTask={complete}
        />
      ) : null}
    </>
  );
}

it("retains one round intent through retries and starts a new intent on a new form", async () => {
  const user = userEvent.setup();
  const intents: string[] = [];
  const onCreateRound = vi.fn(async (draft: RoundDraft) => {
    intents.push(draft.creationIntentId);
    throw new Error("Response lost");
  });
  const complete = async (): Promise<void> => undefined;
  const form = () => <PlatformDialog kind="round" data={learningProjectData()} busy={false}
    onClose={vi.fn()} onCreateDataset={complete} onCreateRound={onCreateRound}
    onScoreFeedback={complete} onCreateTask={complete} />;
  const first = render(form());
  await user.type(screen.getByLabelText("Round name"), "Retry this round");
  await user.click(screen.getByLabelText("Open to all workspace annotators"));
  await user.click(screen.getByRole("button", { name: "Create" }));
  await waitFor(() => expect(onCreateRound).toHaveBeenCalledTimes(1));
  await user.click(screen.getByRole("button", { name: "Create" }));
  await waitFor(() => expect(onCreateRound).toHaveBeenCalledTimes(2));
  expect(intents[0]).toMatch(/^[0-9a-f-]{36}$/);
  expect(intents[1]).toBe(intents[0]);
  first.unmount();
  render(form());
  await user.type(screen.getByLabelText("Round name"), "Retry this round");
  await user.click(screen.getByLabelText("Open to all workspace annotators"));
  await user.click(screen.getByRole("button", { name: "Create" }));
  await waitFor(() => expect(onCreateRound).toHaveBeenCalledTimes(3));
  expect(intents[2]).not.toBe(intents[0]);
});

function learningProjectData(): PlatformProjectData {
  return {
    ...EMPTY_PLATFORM_PROJECT_DATA,
    projectModules: { ...EMPTY_PLATFORM_PROJECT_DATA.projectModules, effective: ["learning"] },
    workspaceMembers: [],
    taskVersions: [
      {
        id: 12,
        project_id: 1,
        task_definition_id: 11,
        version_number: 1,
        task_kind: "classification",
        input_schema: {},
        output_schema: { type: "string", enum: ["include", "exclude"] },
        label_rules: {},
        annotation_ui: {},
        metrics: ["f1"],
        trainer_compatibility: ["tfidf_logistic_regression"],
        content_hash: "task-hash",
      },
    ],
    datasets: [
      {
        id: 21,
        project_id: 1,
        name: "Screening pool",
        description: null,
        source_type: "upload",
      },
    ],
    datasetVersions: [
      {
        id: 22,
        project_id: 1,
        dataset_id: 21,
        version_number: 1,
        source_uri: null,
        source_revision: "upload-1",
        source_format: "jsonl",
        data_schema: {},
        provenance: {},
        license_info: {},
        content_hash: "dataset-hash",
        item_count: 100,
        artifact_package_id: null,
      },
    ],
    models: [
      {
        id: 80,
        project_id: 1,
        name: "Screening baseline",
        description: null,
        lifecycle_status: "candidate",
      },
    ],
    modelVersions: [
      {
        id: 81,
        project_id: 1,
        registered_model_id: 80,
        version_number: 2,
        parent_version_id: null,
        task_version_id: 12,
        training_dataset_version_id: null,
        family: "conventional_ml",
        framework: "scikit-learn",
        base_model: {},
        training_method: "full",
        recipe_key: "tfidf_logistic_regression",
        recipe_version: "1",
        parameters: { fields: { input_field: "text", target_field: "label" } },
        metrics: {},
        runtime_digest: "runtime-hash",
        content_hash: "model-hash",
        checkpoint_package_id: 501,
      },
    ],
    cycles: [
      {
        id: 5,
        project_id: 1,
        name: "Uncertain abstracts",
        sequence: 2,
        status: "active",
        current_stage: "feedback",
        task_version_id: 12,
        source_dataset_version_id: 22,
        baseline_model_version_id: 81,
        feedback_sources: [],
        output_training_dataset_version_id: null,
        output_model_version_id: null,
        metadata: {},
      },
    ],
    splitMaps: [
      {
        id: 41,
        project_id: 1,
        dataset_version_id: 22,
        name: "Governed split",
        strategy: "group_stratified",
        seed: 42,
        group_key_field: null,
        assignments: {},
        protected_splits: ["test", "validation"],
        content_hash: "split-hash",
      },
    ],
    feedbackRuns: [
      {
        id: 72,
        project_id: 1,
        dataset_version_id: 22,
        task_version_id: 12,
        producer_type: "registered_model",
        cycle_id: null,
        model_version_id: 81,
        provider: null,
        external_model_id: null,
        exact_revision: null,
        prompt_template_hash: null,
        configuration: {},
        data_egress_policy: {},
        status: "completed",
        output_feedback_set_version_id: 73,
        failure_code: null,
        failure_reason: null,
        started_at: null,
        heartbeat_at: null,
        completed_at: "2026-08-18T12:00:00Z",
      },
    ],
    feedbackSets: [
      {
        id: 73,
        project_id: 1,
        feedback_run_id: 72,
        dataset_version_id: 22,
        task_version_id: 12,
        version_number: 1,
        output_schema: { type: "string" },
        candidate_count: 100,
        content_hash: "feedback-hash",
        artifact_package_id: null,
      },
    ],
  };
}

function renderCreationDialog(kind: "dataset" | "task") {
  const onCreateDataset = vi.fn().mockResolvedValue(undefined);
  const onCreateTask = vi.fn().mockResolvedValue(undefined);
  const onClose = vi.fn();
  const complete = async (): Promise<void> => undefined;
  render(
    <PlatformDialog
      kind={kind}
      data={EMPTY_PLATFORM_PROJECT_DATA}
      busy={false}
      onClose={onClose}
      onCreateDataset={onCreateDataset}
      onCreateRound={complete}
      onScoreFeedback={complete}
      onCreateTask={onCreateTask}
    />,
  );
  return { onCreateDataset, onCreateTask, onClose };
}

beforeEach(() => {
  Object.defineProperty(window, "requestAnimationFrame", {
    configurable: true,
    value: (callback: FrameRequestCallback) => {
      callback(0);
      return 1;
    },
  });
  Object.defineProperty(window, "cancelAnimationFrame", {
    configurable: true,
    value: vi.fn(),
  });
});

afterEach(() => {
  cleanup();
});

describe("PlatformDialog creation validation", () => {
  it.each(["", " , , "])("preserves a NER draft with invalid labels %j until corrected", async (invalidLabels) => {
    const user = userEvent.setup();
    const { onCreateTask, onClose } = renderCreationDialog("task");
    await user.type(screen.getByLabelText("Name"), "Clinical entities");
    await user.type(screen.getByLabelText("Stable key"), "clinical_entities");
    await user.selectOptions(screen.getByLabelText("Task kind"), "paper_entities");
    const labels = screen.getByLabelText<HTMLInputElement>("Allowed labels");
    fireEvent.change(labels, { target: { value: invalidLabels } });

    await act(async () => { fireEvent.submit(labels.closest("form")!); });

    expect((await screen.findByRole("alert")).textContent).toMatch(/label/i);
    expect(onCreateTask).not.toHaveBeenCalled();
    expect(onClose).not.toHaveBeenCalled();
    expect(labels.value).toBe(invalidLabels);
    expect(screen.getByLabelText<HTMLInputElement>("Name").value).toBe("Clinical entities");
    await user.clear(labels);
    await user.type(labels, "Disease, Drug");
    await user.click(screen.getByRole("button", { name: "Create" }));

    await waitFor(() => expect(onCreateTask).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({
      key: "clinical_entities",
      annotationMode: "paper_entities",
      labelValues: ["Disease", "Drug"],
    })));
    expect(onClose).toHaveBeenCalledOnce();
  });

  it("requires non-empty labels for NER while allowing open outputs", async () => {
    const user = userEvent.setup();
    renderCreationDialog("task");
    const labels = screen.getByLabelText<HTMLInputElement>("Allowed labels");
    expect(labels.required).toBe(false);

    await user.selectOptions(screen.getByLabelText("Task kind"), "paper_entities");

    expect(labels.required).toBe(true);
    expect(labels.checkValidity()).toBe(false);
    fireEvent.change(labels, { target: { value: ", ," } });
    expect(labels.checkValidity()).toBe(false);
    expect(labels.placeholder).not.toContain("optional");
    expect(screen.getByText(/NER requires at least one/i)).toBeTruthy();
    await user.selectOptions(screen.getByLabelText("Task kind"), "generation");
    expect(labels.required).toBe(false);
    expect(labels.checkValidity()).toBe(true);
  });

  it("offers only supported public snapshot formats when switching from Other", async () => {
    const user = userEvent.setup();
    renderCreationDialog("dataset");
    await user.selectOptions(screen.getByLabelText("Source"), "generated");
    await user.selectOptions(screen.getByLabelText("Format"), "other");

    await user.selectOptions(screen.getByLabelText("Source"), "public_registry");

    const format = screen.getByRole<HTMLSelectElement>("combobox", { name: "Format" });
    expect(within(format).getAllByRole("option").map((option) => option.getAttribute("value")))
      .toEqual(["csv", "jsonl", "parquet"]);
    expect(format.value).toBe("jsonl");
  });

  it.each(["main", "a".repeat(39), "a".repeat(41), "g".repeat(40)])(
    "preserves a public snapshot draft with invalid revision %s until corrected",
    async (invalidRevision) => {
      const user = userEvent.setup();
      const { onCreateDataset, onClose } = renderCreationDialog("dataset");
      await user.type(screen.getByLabelText("Name"), "Clinical abstracts");
      await user.selectOptions(screen.getByLabelText("Source"), "public_registry");
      await user.type(screen.getByLabelText("Hugging Face dataset"), "lab/clinical");
      const file = new File(['{"text":"example"}\n'], "clinical.jsonl", { type: "application/json" });
      await user.upload(screen.getByLabelText(/^Pinned dataset snapshot/), file);
      const revision = screen.getByLabelText<HTMLInputElement>("Exact revision");
      await user.type(revision, invalidRevision);

      await act(async () => { fireEvent.submit(revision.closest("form")!); });

      expect((await screen.findByRole("alert")).textContent).toMatch(/revision|commit/i);
      expect(onCreateDataset).not.toHaveBeenCalled();
      expect(onClose).not.toHaveBeenCalled();
      expect(revision.value).toBe(invalidRevision);
      expect(revision.checkValidity()).toBe(false);
      expect(screen.getByLabelText<HTMLInputElement>("Name").value).toBe("Clinical abstracts");
      expect(screen.getByLabelText<HTMLInputElement>(/^Pinned dataset snapshot/).files?.[0]).toBe(file);
      await user.clear(revision);
      await user.type(revision, "a".repeat(40));
      expect(revision.checkValidity()).toBe(true);
      await act(async () => { fireEvent.submit(revision.closest("form")!); });

      await waitFor(() => expect(onCreateDataset).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({
        name: "Clinical abstracts",
        sourceType: "public_registry",
        sourceRevision: "a".repeat(40),
        sourceFormat: "jsonl",
        file,
      })));
      expect(onClose).toHaveBeenCalledOnce();
    },
  );
});

describe("PlatformDialog accessibility", () => {
  it("moves focus inside, traps Tab, closes with Escape, and restores focus", async () => {
    const user = userEvent.setup();
    render(<Harness />);
    const trigger = screen.getByRole("button", { name: "Open dialog" });

    await user.click(trigger);

    const dialog = screen.getByRole("dialog", { name: "Define NLP task" });
    expect(dialog.getAttribute("aria-modal")).toBe("true");
    const name = screen.getByRole("textbox", { name: "Name" });
    await waitFor(() => expect(document.activeElement).toBe(name));

    const close = screen.getByRole("button", { name: "Close" });
    const create = screen.getByRole("button", { name: "Create" });
    close.focus();
    await user.tab({ shift: true });
    expect(document.activeElement).toBe(create);
    await user.tab();
    expect(document.activeElement).toBe(close);

    await user.keyboard("{Escape}");

    expect(screen.queryByRole("dialog")).toBeNull();
    expect(document.activeElement).toBe(trigger);
    expect(document.body.style.overflow).toBe("");
  });

  it("creates a blind full-dataset round without unavailable optional controls", async () => {
    const user = userEvent.setup();
    const onCreateRound = vi.fn().mockResolvedValue(undefined);
    const onClose = vi.fn();
    const complete = async (): Promise<void> => undefined;
    const data: PlatformProjectData = {
      ...EMPTY_PLATFORM_PROJECT_DATA,
      workspaceMembers: [
        {
          id: 1,
          workspace_id: 1,
          user_id: 7,
          username: "annotator",
          display_name: "Project Annotator",
          email: null,
          role: "annotator",
          is_active: true,
        },
      ],
      taskVersions: [
        {
          id: 12,
          project_id: 1,
          task_definition_id: 11,
          version_number: 1,
          task_kind: "classification",
          input_schema: {},
          output_schema: {},
          label_rules: {},
          annotation_ui: {},
          metrics: ["f1"],
          trainer_compatibility: [],
          content_hash: "task-hash",
        },
      ],
      datasetVersions: [
        {
          id: 22,
          project_id: 1,
          dataset_id: 21,
          version_number: 1,
          source_uri: null,
          source_revision: "upload-1",
          source_format: "jsonl",
          data_schema: {},
          provenance: {},
          license_info: {},
          content_hash: "dataset-hash",
          item_count: 10,
          artifact_package_id: null,
        },
      ],
    };

    render(
      <PlatformDialog
        kind="round"
        data={data}
        busy={false}
        onClose={onClose}
        onCreateDataset={complete}
        onCreateRound={onCreateRound}
        onScoreFeedback={complete}
        onCreateTask={complete}
      />,
    );

    expect(screen.queryByLabelText("Learning cycle")).toBeNull();
    expect(screen.queryByRole("combobox", { name: /Model feedback set/ })).toBeNull();
    expect(screen.queryByLabelText("Pinned guideline")).toBeNull();
    expect(screen.queryByRole("radio", { name: /Targeted subset/ })).toBeNull();
    expect(screen.queryByLabelText("Feedback visibility")).toBeNull();
    expect(screen.queryByLabelText("Selection strategy")).toBeNull();

    await user.type(screen.getByLabelText("Round name"), "Initial annotation");
    await user.click(
      screen.getByRole("checkbox", { name: /Project Annotator/ }),
    );
    await user.click(screen.getByRole("button", { name: "Create" }));

    await waitFor(() =>
      expect(onCreateRound).toHaveBeenCalledWith(
        expect.objectContaining({
          name: "Initial annotation",
          cycleId: null,
          splitMapId: null,
          feedbackSetVersionId: null,
          assistancePolicy: "blind",
          reannotationMode: "full_dataset",
          selectionStrategy: "all",
          annotatorUserIds: [7],
        }),
      ),
    );
  });

  it("excludes empty generated versions from round creation", () => {
    const data = learningProjectData();
    data.datasetVersions = data.datasetVersions.map((version) => ({ ...version, item_count: 0 }));
    const complete = vi.fn();
    render(<PlatformDialog kind="round" data={data} busy={false} currentUserId={7} onClose={vi.fn()} onCreateDataset={complete} onCreateRound={complete} onScoreFeedback={complete} onCreateTask={complete} />);
    expect(screen.getByRole<HTMLSelectElement>("combobox", { name: "Dataset version" }).options.length).toBe(0);
    expect(screen.getByRole<HTMLButtonElement>("button", { name: /^Create/ }).disabled).toBe(true);
    expect(screen.getByRole("button", { name: "Create" }).getAttribute("aria-busy")).toBeNull();
    expect(screen.getByRole("button", { name: "Create" }).textContent).not.toContain("Loading");
  });

  it("offers the existing project corpus as a dataset source", async () => {
    const user = userEvent.setup();
    const onCreateDataset = vi.fn().mockResolvedValue(undefined);
    const complete = async (): Promise<void> => undefined;

    render(
      <PlatformDialog
        kind="dataset"
        data={EMPTY_PLATFORM_PROJECT_DATA}
        busy={false}
        onClose={vi.fn()}
        onCreateDataset={onCreateDataset}
        onCreateRound={complete}
        onScoreFeedback={complete}
        onCreateTask={complete}
      />,
    );

    await user.type(screen.getByRole("textbox", { name: "Name" }), "Project corpus");
    await user.selectOptions(
      screen.getByRole("combobox", { name: "Source" }),
      "project_corpus",
    );
    await user.click(screen.getByRole("button", { name: "Create" }));

    await waitFor(() =>
      expect(onCreateDataset).toHaveBeenCalledWith(
        expect.objectContaining({
          name: "Project corpus",
          sourceType: "project_corpus",
          file: null,
        }),
      ),
    );
  });

  it("pins scoring resources from a compatible cycle", async () => {
    const user = userEvent.setup();
    const onScoreFeedback = vi.fn().mockResolvedValue(undefined);
    const complete = async (): Promise<void> => undefined;
    render(
      <PlatformDialog
        kind="feedbackScore"
        data={learningProjectData()}
        busy={false}
        onClose={vi.fn()}
        onCreateDataset={complete}
        onCreateRound={complete}
        onScoreFeedback={onScoreFeedback}
        onCreateTask={complete}
      />,
    );

    await user.selectOptions(screen.getByLabelText("Learning cycle"), "5");
    expect(screen.getByLabelText("Classification task").hasAttribute("disabled")).toBe(true);
    expect(screen.getByLabelText("Dataset version").hasAttribute("disabled")).toBe(true);
    expect(screen.getByLabelText("TF-IDF model").hasAttribute("disabled")).toBe(true);
    await user.click(screen.getByRole("button", { name: "Start scoring" }));

    await waitFor(() => expect(onScoreFeedback).toHaveBeenCalledWith({
      cycleId: 5,
      taskVersionId: 12,
      datasetVersionId: 22,
      modelVersionId: 81,
    }));
  });

  it("creates uncertainty rounds with an explicit split and compatible feedback", async () => {
    const user = userEvent.setup();
    const onCreateRound = vi.fn().mockResolvedValue(undefined);
    const complete = async (): Promise<void> => undefined;
    render(
      <PlatformDialog
        kind="round"
        data={learningProjectData()}
        busy={false}
        onClose={vi.fn()}
        onCreateDataset={complete}
        onCreateRound={onCreateRound}
        onScoreFeedback={complete}
        onCreateTask={complete}
      />,
    );

    await user.type(screen.getByLabelText("Round name"), "Highest uncertainty");
    await user.click(screen.getByRole("radio", { name: /Targeted subset/ }));
    await user.selectOptions(screen.getByLabelText("Selection strategy"), "uncertainty");
    await user.selectOptions(
      screen.getByRole("combobox", { name: /Model feedback set/ }),
      "73",
    );
    await user.click(screen.getByLabelText("Open to all workspace annotators"));
    await user.click(screen.getByRole("button", { name: "Create" }));

    await waitFor(() => expect(onCreateRound).toHaveBeenCalledWith(
      expect.objectContaining({
        splitMapId: 41,
        feedbackSetVersionId: 73,
        reannotationMode: "targeted_subset",
        selectionStrategy: "uncertainty",
        assistancePolicy: "blind",
      }),
    ));
  });

  it("prefills a round from the scoring panel's selected feedback set", () => {
    const complete = async (): Promise<void> => undefined;
    render(<PlatformDialog kind="round" data={learningProjectData()} busy={false} initialFeedbackSetVersionId={73}
      onClose={vi.fn()} onCreateDataset={complete} onCreateRound={complete} onScoreFeedback={complete} onCreateTask={complete} />);
    expect(screen.getByRole<HTMLSelectElement>("combobox", { name: /Model feedback set/ }).value).toBe("73");
    expect(screen.getByRole<HTMLSelectElement>("combobox", { name: "Selection strategy" }).value).toBe("uncertainty");
  });

  it("reinitializes RoundForm when initialFeedbackSetVersionId changes from feedback set A to feedback set B", () => {
    const complete = async (): Promise<void> => undefined;
    const data = learningProjectData();
    data.feedbackRuns = [
      ...data.feedbackRuns,
      {
        ...data.feedbackRuns[0],
        id: 74,
        output_feedback_set_version_id: 75,
        completed_at: "2026-08-19T12:00:00Z",
      },
    ];
    data.feedbackSets = [
      ...data.feedbackSets,
      {
        ...data.feedbackSets[0],
        id: 75,
        feedback_run_id: 74,
        version_number: 2,
        content_hash: "feedback-hash-2",
      },
    ];
    const { rerender } = render(
      <PlatformDialog
        kind="round"
        data={data}
        busy={false}
        initialFeedbackSetVersionId={73}
        onClose={vi.fn()}
        onCreateDataset={complete}
        onCreateRound={complete}
        onScoreFeedback={complete}
        onCreateTask={complete}
      />,
    );
    expect(
      screen.getByRole<HTMLSelectElement>("combobox", { name: /Model feedback set/ }).value,
    ).toBe("73");

    rerender(
      <PlatformDialog
        kind="round"
        data={data}
        busy={false}
        initialFeedbackSetVersionId={75}
        onClose={vi.fn()}
        onCreateDataset={complete}
        onCreateRound={complete}
        onScoreFeedback={complete}
        onCreateTask={complete}
      />,
    );
    expect(
      screen.getByRole<HTMLSelectElement>("combobox", { name: /Model feedback set/ }).value,
    ).toBe("75");

    rerender(
      <PlatformDialog
        kind="round"
        data={data}
        busy={false}
        initialFeedbackSetVersionId={null}
        onClose={vi.fn()}
        onCreateDataset={complete}
        onCreateRound={complete}
        onScoreFeedback={complete}
        onCreateTask={complete}
      />,
    );
    expect(screen.getByRole<HTMLInputElement>("radio", { name: /Full dataset/ }).checked).toBe(true);
  });

  it("rotates creationIntentId when round draft fields change after a failed submit", async () => {
    const user = userEvent.setup();
    const intents: string[] = [];
    const onCreateRound = vi.fn(async (draft: RoundDraft) => {
      intents.push(draft.creationIntentId);
      throw new Error("Validation failed");
    });
    const complete = async (): Promise<void> => undefined;
    render(
      <PlatformDialog
        kind="round"
        data={learningProjectData()}
        busy={false}
        onClose={vi.fn()}
        onCreateDataset={complete}
        onCreateRound={onCreateRound}
        onScoreFeedback={complete}
        onCreateTask={complete}
      />,
    );

    await user.type(screen.getByLabelText("Round name"), "Original name");
    await user.click(screen.getByLabelText("Open to all workspace annotators"));
    await user.click(screen.getByRole("button", { name: "Create" }));
    await waitFor(() => expect(onCreateRound).toHaveBeenCalledTimes(1));

    await user.click(screen.getByRole("button", { name: "Create" }));
    await waitFor(() => expect(onCreateRound).toHaveBeenCalledTimes(2));
    expect(intents[1]).toBe(intents[0]);

    await user.type(screen.getByLabelText("Round name"), " v2");
    await user.click(screen.getByRole("button", { name: "Create" }));
    await waitFor(() => expect(onCreateRound).toHaveBeenCalledTimes(3));
    expect(intents[2]).not.toBe(intents[0]);
  });

  it("renders distinct task labels with name, version, and kind in round and feedback scoring dialogs", () => {
    const complete = async (): Promise<void> => undefined;
    const base = learningProjectData();
    const data: PlatformProjectData = {
      ...base,
      taskDefinitions: [
        {
          id: 11,
          project_id: 1,
          key: "abstract_screening",
          name: "Abstract screening",
          description: null,
        },
        {
          id: 13,
          project_id: 1,
          key: "trial_eligibility",
          name: "Trial eligibility",
          description: null,
        },
      ],
      taskVersions: [
        base.taskVersions[0],
        {
          ...base.taskVersions[0],
          id: 14,
          task_definition_id: 13,
          version_number: 1,
          content_hash: "task-hash-2",
        },
        {
          ...base.taskVersions[0],
          id: 15,
          task_definition_id: 999,
          version_number: 2,
          task_kind: "span_extraction",
          annotation_ui: { preset: "document_entities" },
          content_hash: "task-hash-3",
        },
      ],
    };

    const { rerender } = render(
      <PlatformDialog
        kind="round"
        data={data}
        busy={false}
        onClose={vi.fn()}
        onCreateDataset={complete}
        onCreateRound={complete}
        onScoreFeedback={complete}
        onCreateTask={complete}
      />,
    );
    const roundTaskSelect = screen.getByRole<HTMLSelectElement>("combobox", {
      name: "Task version",
    });
    expect(Array.from(roundTaskSelect.options).map((option) => option.textContent)).toEqual([
      "Abstract screening · v1 · Classification",
      "Trial eligibility · v1 · Classification",
      "Named entities (NER) · v2",
    ]);

    rerender(
      <PlatformDialog
        kind="feedbackScore"
        data={data}
        busy={false}
        onClose={vi.fn()}
        onCreateDataset={complete}
        onCreateRound={complete}
        onScoreFeedback={complete}
        onCreateTask={complete}
      />,
    );
    const scoringTaskSelect = screen.getByRole<HTMLSelectElement>("combobox", {
      name: "Classification task",
    });
    expect(Array.from(scoringTaskSelect.options).map((option) => option.textContent)).toEqual([
      "Select a task",
      "Abstract screening · v1 · Classification",
      "Trial eligibility · v1 · Classification",
    ]);
  });
});
