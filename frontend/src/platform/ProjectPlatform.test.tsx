// @vitest-environment jsdom

import { useState } from "react";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { createAccessSnapshot } from "@/navigation/AccessContext";
import type { Project } from "@/types/api";

import PlatformDialog from "./PlatformDialog";
import ProjectPlatform, { type PlatformDialogKind } from "./ProjectPlatform";
import { EMPTY_PLATFORM_PROJECT_DATA, type PlatformProjectData } from "./types";
import { usePlatformProject } from "./usePlatformProject";

const apiMocks = vi.hoisted(() => ({
  loadPlatformProject: vi.fn(),
  createTaskWithVersion: vi.fn(),
  createDatasetWithVersion: vi.fn(),
  createRound: vi.fn(),
  getAnnotationRound: vi.fn(),
  transitionRound: vi.fn(),
  scoreFeedbackRun: vi.fn(),
  updateProjectModules: vi.fn(),
  getAcquisitionDescriptors: vi.fn(),
  listSelectionRuns: vi.fn(),
  createSelectionRun: vi.fn(),
  materializeSelectionRun: vi.fn(),
  createRoundFromSelectionSet: vi.fn(),
  evaluateProjectCertificates: vi.fn(),
}));

vi.mock("./api", async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  ...apiMocks,
}));

const project: Project = {
  id: 7,
  workspace_id: 5,
  name: "Clinical study",
  description: "Initial description",
  annotation_schema: { labels: {} },
  annotation_validation_mode: "strict",
  tasks: [],
  settings: { modules: ["data", "annotate", "learning", "models", "activity"] },
};

function buildPlatformData(): PlatformProjectData {
  return {
    ...EMPTY_PLATFORM_PROJECT_DATA,
    projectModules: {
      project_id: 7,
      selected: ["data", "annotate", "learning", "models", "activity"],
      effective: ["data", "annotate", "learning", "models", "activity"],
      workspace_capabilities: ["annotation", "training", "active_learning", "co_learning"],
    },
    datasets: [
      {
        id: 21,
        project_id: 7,
        name: "Screening corpus",
        description: null,
        source_type: "upload",
      },
    ],
    datasetVersions: [
      {
        id: 22,
        project_id: 7,
        dataset_id: 21,
        version_number: 1,
        source_uri: null,
        source_revision: "rev-1",
        source_format: "jsonl",
        data_schema: {},
        provenance: {},
        license_info: {},
        content_hash: "ds-hash",
        item_count: 100,
        artifact_package_id: null,
      },
    ],
    taskDefinitions: [
      {
        id: 11,
        project_id: 7,
        key: "screening",
        name: "Screening",
        description: null,
      },
    ],
    taskVersions: [
      {
        id: 12,
        project_id: 7,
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
    splitMaps: [
      {
        id: 41,
        project_id: 7,
        dataset_version_id: 22,
        name: "Governed split",
        strategy: "group_stratified",
        seed: 42,
        group_key_field: null,
        assignments: {},
        split_counts: { working: 80, check: 10, reserve: 10 },
        protected_splits: ["check", "reserve"],
        content_hash: "split-hash",
      },
    ],
    models: [
      {
        id: 80,
        project_id: 7,
        name: "Screening baseline",
        description: null,
        lifecycle_status: "candidate",
      },
    ],
    modelVersions: [
      {
        id: 81,
        project_id: 7,
        registered_model_id: 80,
        version_number: 1,
        parent_version_id: null,
        task_version_id: 12,
        training_dataset_version_id: null,
        family: "conventional_ml",
        framework: "scikit-learn",
        base_model: {},
        training_method: "full",
        recipe_key: "tfidf_logistic_regression",
        recipe_version: "1",
        parameters: {},
        metrics: {},
        runtime_digest: "runtime-1",
        content_hash: "model-1",
        checkpoint_package_id: 501,
      },
    ],
    feedbackRuns: [
      {
        id: 70,
        project_id: 7,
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
      {
        id: 71,
        project_id: 7,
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
        output_feedback_set_version_id: 74,
        failure_code: null,
        failure_reason: null,
        started_at: null,
        heartbeat_at: null,
        completed_at: "2026-08-19T12:00:00Z",
      },
    ],
    feedbackSets: [
      {
        id: 73,
        project_id: 7,
        feedback_run_id: 70,
        dataset_version_id: 22,
        task_version_id: 12,
        version_number: 1,
        output_schema: { type: "string" },
        candidate_count: 100,
        content_hash: "fb-hash-1",
        artifact_package_id: null,
      },
      {
        id: 74,
        project_id: 7,
        feedback_run_id: 71,
        dataset_version_id: 22,
        task_version_id: 12,
        version_number: 2,
        output_schema: { type: "string" },
        candidate_count: 100,
        content_hash: "fb-hash-2",
        artifact_package_id: null,
      },
    ],
  };
}

const access = createAccessSnapshot({
  workspaceId: 5,
  workspaceKind: "team",
  membershipRole: "manager",
  effectiveCapabilities: ["annotation", "training", "active_learning", "co_learning"],
});

beforeEach(() => {
  vi.resetAllMocks();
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
  apiMocks.loadPlatformProject.mockResolvedValue(buildPlatformData());
});

afterEach(cleanup);

describe("ProjectPlatform resilience across reloads and mutations", () => {
  it("preserves typed input inside a mounted platform tab across a background reload", async () => {
    const user = userEvent.setup();
    const data = buildPlatformData();
    const baseProps = {
      pathname: "/projects/7/settings",
      project,
      projects: [project],
      documents: [],
      assignments: [],
      progress: null,
      data,
      loading: false,
      refreshing: false,
      busy: false,
      error: null,
      mutationError: null,
      access,
      currentUserId: 9,
      dialog: null as PlatformDialogKind,
      onDialogChange: vi.fn(),
      onProjectSelect: vi.fn(),
      onNavigate: vi.fn(),
      onOpenRound: vi.fn(),
      onUpdateProject: vi.fn(),
      onUpdateModules: vi.fn(),
      onRefresh: vi.fn().mockResolvedValue(undefined),
    };

    const { rerender } = render(<ProjectPlatform {...baseProps} />);
    const nameInput = screen.getByLabelText<HTMLInputElement>("Project name");
    await user.clear(nameInput);
    await user.type(nameInput, "Unsaved draft title");
    expect(nameInput.value).toBe("Unsaved draft title");

    rerender(<ProjectPlatform {...baseProps} refreshing />);

    expect(screen.getByLabelText<HTMLInputElement>("Project name")).toBe(nameInput);
    expect(nameInput.value).toBe("Unsaved draft title");
    expect(screen.queryByText("Loading project resources…")).toBeNull();
    expect(screen.getByRole("status").textContent).toMatch(/Refreshing/i);

    rerender(<ProjectPlatform {...baseProps} refreshing={false} />);
    expect(screen.getByLabelText<HTMLInputElement>("Project name")).toBe(nameInput);
    expect(nameInput.value).toBe("Unsaved draft title");
  });

  it("shows mutationError in its own banner and keeps the active tab mounted", async () => {
    const user = userEvent.setup();
    const data = buildPlatformData();
    const baseProps = {
      pathname: "/projects/7/settings",
      project,
      projects: [project],
      documents: [],
      assignments: [],
      progress: null,
      data,
      loading: false,
      refreshing: false,
      busy: false,
      error: null,
      mutationError: null as string | null,
      access,
      currentUserId: 9,
      dialog: null as PlatformDialogKind,
      onDialogChange: vi.fn(),
      onProjectSelect: vi.fn(),
      onNavigate: vi.fn(),
      onOpenRound: vi.fn(),
      onUpdateProject: vi.fn(),
      onUpdateModules: vi.fn(),
      onRefresh: vi.fn().mockResolvedValue(undefined),
    };

    const { rerender } = render(<ProjectPlatform {...baseProps} />);
    const nameInput = screen.getByLabelText<HTMLInputElement>("Project name");
    await user.type(nameInput, " draft");

    rerender(
      <ProjectPlatform
        {...baseProps}
        error={null}
        mutationError="Task key already exists"
      />,
    );

    expect(screen.getByLabelText<HTMLInputElement>("Project name")).toBe(nameInput);
    expect(nameInput.value).toBe("Clinical study draft");
    const alert = screen.getByRole("alert");
    expect(alert.textContent).toContain("Task key already exists");
    expect(alert.textContent).not.toContain("Project data could not be loaded");
  });

  it("closes PlatformDialog, keeps the tab mounted, and shows a refresh error banner when post-save reload fails", async () => {
    const user = userEvent.setup();
    apiMocks.createTaskWithVersion.mockResolvedValueOnce({ id: 91 });

    function Harness(): React.ReactElement {
      const platform = usePlatformProject(7, 5, true, "settings");
      const [dialog, setDialog] = useState<PlatformDialogKind>(null);
      return (
        <>
          <button type="button" onClick={() => setDialog("task")}>
            Open task dialog
          </button>
          <ProjectPlatform
            pathname="/projects/7/settings"
            project={project}
            projects={[project]}
            documents={[]}
            assignments={[]}
            progress={null}
            data={platform.data}
            loading={platform.loading}
            refreshing={platform.refreshing}
            busy={platform.busy}
            error={platform.error}
            mutationError={platform.mutationError}
            access={access}
            currentUserId={9}
            dialog={dialog}
            onDialogChange={(next) => setDialog(next)}
            onProjectSelect={vi.fn()}
            onNavigate={vi.fn()}
            onOpenRound={vi.fn()}
            onUpdateProject={vi.fn()}
            onUpdateModules={vi.fn()}
            onRefresh={platform.reload}
            dialogContent={
              dialog ? (
                <PlatformDialog
                  kind={dialog}
                  data={platform.data}
                  busy={platform.busy}
                  onClose={() => setDialog(null)}
                  onCreateDataset={platform.addDataset}
                  onCreateRound={platform.addRound}
                  onScoreFeedback={platform.scoreFeedback}
                  onCreateTask={platform.addTask}
                />
              ) : undefined
            }
          />
        </>
      );
    }

    render(<Harness />);
    const nameInput = await screen.findByLabelText<HTMLInputElement>("Project name");
    await user.clear(nameInput);
    await user.type(nameInput, "Keep my edit");

    apiMocks.loadPlatformProject.mockRejectedValueOnce(new Error("Refresh gateway timeout"));
    await user.click(screen.getByRole("button", { name: "Open task dialog" }));
    await screen.findByRole("dialog", { name: "Define NLP task" });
    await user.type(screen.getByLabelText("Name"), "Adverse events");
    await user.type(screen.getByLabelText("Stable key"), "adverse_events");
    await user.click(screen.getByRole("button", { name: "Create" }));

    await waitFor(() => expect(apiMocks.createTaskWithVersion).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

    expect(screen.getByLabelText<HTMLInputElement>("Project name")).toBe(nameInput);
    expect(nameInput.value).toBe("Keep my edit");
    const alert = screen.getByRole("alert");
    expect(alert.textContent).toContain("Refresh gateway timeout");
  });

  it("keeps LearningScreen materialized selection visible across onRefresh reload", async () => {
    apiMocks.getAcquisitionDescriptors.mockResolvedValue({
      operating_modes: [
        {
          key: "rapid_exploration",
          label: "Rapid Exploration",
          description: "Fast exploration.",
          default_sampling_law: "deterministic_top_k",
          default_epsilon_floor: null,
          default_assistance_policy: "immediate_suggestions",
          lock_assistance_policy: false,
          require_positive_propensity: false,
          require_pool_governance: false,
          enable_review_timers: false,
          enable_error_tagging: false,
        },
      ],
      signal_producers: [],
      acquisition_utilities: [
        {
          key: "uncertainty",
          kind: "utility",
          label: "Prediction Uncertainty",
          description: "Uncertainty ranking.",
          compatible_task_kinds: [],
          parameter_schema: { properties: {} },
          required_signals: [],
          supports_group_units: true,
          certified_propensity: false,
        },
      ],
      sampling_laws: [
        {
          key: "deterministic_top_k",
          kind: "sampling_law",
          label: "Deterministic Top-K",
          description: "Top-K.",
          compatible_task_kinds: [],
          parameter_schema: {},
          required_signals: [],
          supports_group_units: true,
          certified_propensity: false,
        },
      ],
      certificate_evaluators: [],
      error_taxonomy_presets: [],
    });
    apiMocks.listSelectionRuns.mockResolvedValue([]);
    apiMocks.createSelectionRun.mockResolvedValue({
      id: 95,
      project_id: 7,
      dataset_version_id: 22,
      task_version_id: 12,
      cycle_id: null,
      split_map_id: 41,
      feedback_set_version_id: null,
      operating_mode: "rapid_exploration",
      strategy: "uncertainty",
      parameters: { limit: 25 },
      eligibility_filter: {},
      seed: 1,
      status: "planned",
    });
    apiMocks.materializeSelectionRun.mockResolvedValue({
      id: 105,
      project_id: 7,
      selection_run_id: 95,
      version_number: 1,
      items: [{ dataset_item_id: 1001, rank: 1, score: 0.9, probability: 1 }],
      item_count: 14,
      content_hash: "sel-105",
    });

    let resolveRefresh!: (value: PlatformProjectData) => void;
    const pendingRefresh = new Promise<PlatformProjectData>((resolve) => {
      resolveRefresh = resolve;
    });
    apiMocks.loadPlatformProject
      .mockResolvedValueOnce(buildPlatformData())
      .mockReturnValueOnce(pendingRefresh);

    function LearningHarness(): React.ReactElement {
      const platform = usePlatformProject(7, 5, true, "learning");
      return (
        <ProjectPlatform
          pathname="/projects/7/learning"
          project={project}
          projects={[project]}
          documents={[]}
          assignments={[]}
          progress={null}
          data={platform.data}
          loading={platform.loading}
          refreshing={platform.refreshing}
          busy={platform.busy}
          error={platform.error}
          mutationError={platform.mutationError}
          access={access}
          currentUserId={9}
          dialog={null}
          onDialogChange={vi.fn()}
          onProjectSelect={vi.fn()}
          onNavigate={vi.fn()}
          onOpenRound={vi.fn()}
          onUpdateProject={vi.fn()}
          onUpdateModules={vi.fn()}
          onRefresh={platform.reload}
        />
      );
    }

    render(<LearningHarness />);
    const materializeBtn = await screen.findByRole("button", { name: "Materialize selection" });
    fireEvent.click(materializeBtn);

    await waitFor(() => expect(apiMocks.loadPlatformProject).toHaveBeenCalledTimes(2));
    // Materialized banner stays mounted WHILE refresh is in flight
    expect(await screen.findByText(/Selection set v1 materialized/i)).toBeTruthy();
    expect(screen.getByText("Refreshing project resources…")).toBeTruthy();

    await act(async () => {
      resolveRefresh(buildPlatformData());
      await pendingRefresh;
    });

    // Materialized banner remains visible AFTER refresh completes
    expect(screen.getByText(/Selection set v1 materialized/i)).toBeTruthy();
    expect(screen.getByRole("button", { name: /Open annotation round from selection/i })).toBeTruthy();
  });

  it("initializes RoundForm with feedback set B after clicking Create round from feedback set A", async () => {
    const user = userEvent.setup();
    const data = buildPlatformData();
    const complete = vi.fn().mockResolvedValue(undefined);

    function RoundsHarness(): React.ReactElement {
      const [dialogState, setDialogState] = useState<{
        kind: Exclude<PlatformDialogKind, null>;
        feedbackSetId?: number | null;
      } | null>(null);
      const [search, setSearch] = useState("");
      return (
        <ProjectPlatform
          pathname="/projects/7/rounds"
          search={search}
          project={project}
          projects={[project]}
          documents={[]}
          assignments={[]}
          progress={null}
          data={data}
          loading={false}
          refreshing={false}
          busy={false}
          error={null}
          mutationError={null}
          access={access}
          currentUserId={9}
          dialog={dialogState?.kind ?? null}
          onDialogChange={(kind, options) => {
            setDialogState(kind ? { kind, feedbackSetId: options?.feedbackSetId } : null);
          }}
          onProjectSelect={vi.fn()}
          onNavigate={(path) => {
            const idx = path.indexOf("?");
            setSearch(idx >= 0 ? path.slice(idx) : "");
          }}
          onOpenRound={vi.fn()}
          onUpdateProject={complete}
          onUpdateModules={complete}
          onRefresh={complete}
          dialogContent={
            dialogState ? (
              <PlatformDialog
                kind={dialogState.kind}
                data={data}
                busy={false}
                initialFeedbackSetVersionId={dialogState.feedbackSetId}
                onClose={() => setDialogState(null)}
                onCreateDataset={complete}
                onCreateRound={complete}
                onScoreFeedback={complete}
                onCreateTask={complete}
              />
            ) : undefined
          }
        />
      );
    }

    render(<RoundsHarness />);

    await user.click(screen.getByRole("button", { name: "Create round from feedback set v1" }));
    expect(
      screen.getByRole<HTMLSelectElement>("combobox", { name: /Model feedback set/ }).value,
    ).toBe("73");

    await user.click(screen.getByRole("button", { name: "Close" }));
    expect(screen.queryByRole("dialog")).toBeNull();

    await user.click(screen.getByRole("button", { name: "Create round from feedback set v2" }));
    expect(
      screen.getByRole<HTMLSelectElement>("combobox", { name: /Model feedback set/ }).value,
    ).toBe("74");
  });

  it("does not render the retired planned-scoring notice on rounds when learning module is disabled", () => {
    const data = buildPlatformData();
    data.projectModules = {
      project_id: 7,
      selected: ["data", "annotate", "models", "activity"],
      effective: ["data", "annotate", "models", "activity"],
      workspace_capabilities: ["annotation", "training", "active_learning"],
    };

    render(
      <ProjectPlatform
        pathname="/projects/7/rounds"
        project={project}
        projects={[project]}
        documents={[]}
        assignments={[]}
        progress={null}
        data={data}
        loading={false}
        refreshing={false}
        busy={false}
        error={null}
        mutationError={null}
        access={access}
        currentUserId={9}
        dialog={null}
        onDialogChange={vi.fn()}
        onProjectSelect={vi.fn()}
        onNavigate={vi.fn()}
        onOpenRound={vi.fn()}
        onUpdateProject={vi.fn()}
        onUpdateModules={vi.fn()}
        onRefresh={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    expect(screen.queryByText(/Model scoring is planned/i)).toBeNull();
  });
});
