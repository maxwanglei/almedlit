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
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import LearningScreen from "./LearningScreen";
import {
  EMPTY_PLATFORM_PROJECT_DATA,
  type AcquisitionDescriptors,
  type PlatformProjectData,
} from "./types";

const apiMocks = vi.hoisted(() => ({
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

function buildDescriptors(): AcquisitionDescriptors {
  return {
    operating_modes: [
      {
        key: "rapid_exploration",
        label: "Rapid Exploration",
        description: "Fast deterministic or uniform exploration.",
        default_sampling_law: "deterministic_top_k",
        default_epsilon_floor: null,
        default_assistance_policy: "immediate_suggestions",
        lock_assistance_policy: false,
        require_positive_propensity: false,
        require_pool_governance: false,
        enable_review_timers: false,
        enable_error_tagging: false,
      },
      {
        key: "guided_co_learning",
        label: "Guided Co-Learning",
        description: "Positive-propensity active co-learning.",
        default_sampling_law: "poisson_pps",
        default_epsilon_floor: 0.05,
        default_assistance_policy: "reveal_after_first_pass",
        lock_assistance_policy: false,
        require_positive_propensity: true,
        require_pool_governance: false,
        enable_review_timers: false,
        enable_error_tagging: true,
      },
      {
        key: "certified_audit",
        label: "Certified Audit",
        description: "Design-based audit mode with 3-pool governance.",
        default_sampling_law: "poisson_pps",
        default_epsilon_floor: 0.02,
        default_assistance_policy: "reveal_after_first_pass",
        lock_assistance_policy: false,
        require_positive_propensity: true,
        require_pool_governance: true,
        enable_review_timers: true,
        enable_error_tagging: true,
      },
      {
        key: "blind_gold_sampling",
        label: "Blind Gold Sampling",
        description: "Stratified positive-propensity blind benchmark sampling.",
        default_sampling_law: "stratified_propensity",
        default_epsilon_floor: 0.02,
        default_assistance_policy: "blind",
        lock_assistance_policy: true,
        require_positive_propensity: true,
        require_pool_governance: false,
        enable_review_timers: false,
        enable_error_tagging: false,
      },
    ],
    signal_producers: [
      {
        key: "rule_heuristics",
        kind: "signal_producer",
        label: "Zero-Label Rule Heuristics",
        description: "Rule-based ambiguity signals.",
        compatible_task_kinds: ["structured_record", "classification"],
        parameter_schema: {},
        required_signals: [],
        supports_group_units: true,
        certified_propensity: false,
      },
    ],
    acquisition_utilities: [
      {
        key: "uncertainty",
        kind: "utility",
        label: "Prediction Uncertainty",
        description: "Ranks items by uncertainty.",
        compatible_task_kinds: [],
        parameter_schema: { properties: {} },
        required_signals: [],
        supports_group_units: true,
        certified_propensity: false,
      },
      {
        key: "contextual_bandit",
        kind: "utility",
        label: "Contextual Bandit (LinUCB)",
        description: "Fits ridge-regression posterior over yield per expert minute.",
        compatible_task_kinds: [],
        parameter_schema: {
          properties: {
            method: {
              type: "string",
              enum: ["linucb", "thompson_sampling"],
            },
            alpha: {
              type: "number",
            },
            history_scope: {
              type: "string",
              enum: ["project", "cycle"],
            },
          },
        },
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
        description: "Top-K greedy selection.",
        compatible_task_kinds: [],
        parameter_schema: {},
        required_signals: [],
        supports_group_units: true,
        certified_propensity: false,
      },
      {
        key: "poisson_pps",
        kind: "sampling_law",
        label: "Poisson PPS",
        description: "Probability proportional to size with epsilon floor.",
        compatible_task_kinds: [],
        parameter_schema: {},
        required_signals: [],
        supports_group_units: true,
        certified_propensity: true,
      },
      {
        key: "stratified_propensity",
        kind: "sampling_law",
        label: "Stratified Propensity",
        description: "Neyman/proportional stratified sampling.",
        compatible_task_kinds: [],
        parameter_schema: {},
        required_signals: [],
        supports_group_units: true,
        certified_propensity: true,
      },
    ],
    certificate_evaluators: [],
    error_taxonomy_presets: [],
  };
}

function buildProjectData(): PlatformProjectData {
  return {
    ...EMPTY_PLATFORM_PROJECT_DATA,
    projectModules: {
      project_id: 7,
      selected: ["data", "annotate", "learning", "models"],
      effective: ["data", "annotate", "learning", "models"],
      workspace_capabilities: ["annotation", "active_learning", "co_learning"],
    },
    datasets: [
      {
        id: 21,
        project_id: 7,
        name: "Clinical cohort",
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
        item_count: 250,
        artifact_package_id: null,
      },
    ],
    taskDefinitions: [
      {
        id: 30,
        project_id: 7,
        key: "lab_extraction",
        name: "Lab record extraction",
        description: null,
      },
    ],
    taskVersions: [
      {
        id: 31,
        project_id: 7,
        task_definition_id: 30,
        version_number: 2,
        task_kind: "structured_record",
        input_schema: {},
        output_schema: {},
        label_rules: {},
        annotation_ui: {},
        metrics: [],
        trainer_compatibility: [],
        content_hash: "task-hash",
      },
    ],
    splitMaps: [
      {
        id: 41,
        project_id: 7,
        dataset_version_id: 22,
        name: "Governed 3-pool split",
        strategy: "grouped_stratified",
        seed: 42,
        group_key_field: "document_id",
        assignments: {},
        split_counts: {
          working: 200,
          check: 30,
          reserve: 20,
        },
        protected_splits: ["check", "reserve"],
        pool_policy: {
          working_splits: ["working"],
          check_splits: ["check"],
          reserve_splits: ["reserve"],
          max_check_gate_uses: 5,
          check_gate_uses_consumed: 1,
          reserve_unsealed: false,
        },
        content_hash: "split-hash",
      },
    ],
    feedbackSets: [
      {
        id: 51,
        project_id: 7,
        feedback_run_id: 50,
        dataset_version_id: 22,
        task_version_id: 31,
        version_number: 1,
        output_schema: {},
        candidate_count: 200,
        content_hash: "fb-1",
        artifact_package_id: null,
      },
      {
        id: 52,
        project_id: 7,
        feedback_run_id: 53,
        dataset_version_id: 22,
        task_version_id: 31,
        version_number: 2,
        output_schema: {},
        candidate_count: 200,
        content_hash: "fb-2",
        artifact_package_id: null,
      },
    ],
    cycles: [
      {
        id: 61,
        project_id: 7,
        name: "Cycle 1 — Omission audit",
        sequence: 1,
        goal: "error_remediation",
        operating_mode: "certified_audit",
        status: "active",
        current_stage: "annotate",
        task_version_id: 31,
        source_dataset_version_id: 22,
        baseline_model_version_id: null,
        feedback_sources: [],
        output_training_dataset_version_id: null,
        output_model_version_id: null,
        metadata: {},
      },
    ],
    rounds: [
      {
        id: 71,
        project_id: 7,
        cycle_id: 61,
        name: "Audit Round 1",
        sequence: 1,
        dataset_version_id: 22,
        task_version_id: 31,
        guideline_revision_id: null,
        selection_set_version_id: 81,
        feedback_set_version_id: 52,
        assistance_policy: "reveal_after_first_pass",
        reannotation_mode: "targeted_subset",
        annotator_user_ids: [9],
        open_to_all_annotators: true,
        reason: null,
        status: "closed",
        opened_at: "2026-12-01T10:00:00Z",
        closed_at: "2026-12-02T10:00:00Z",
      },
    ],
  };
}

beforeEach(() => {
  vi.resetAllMocks();
  apiMocks.getAcquisitionDescriptors.mockResolvedValue(buildDescriptors());
  apiMocks.listSelectionRuns.mockResolvedValue([
    {
      id: 90,
      project_id: 7,
      dataset_version_id: 22,
      task_version_id: 31,
      cycle_id: 61,
      feedback_set_version_id: 51,
      split_map_id: 41,
      operating_mode: "certified_audit",
      strategy: "uncertainty",
      parameters: { limit: 25 },
      eligibility_filter: {},
      seed: 42,
      status: "completed",
    },
  ]);
});

afterEach(cleanup);

describe("LearningScreen", () => {
  it("renders all 4 operating modes from descriptors and applies mode defaults when switched", async () => {
    render(
      <LearningScreen
        projectId={7}
        data={buildProjectData()}
        currentUserId={9}
        canManageRounds
        onOpenRound={vi.fn()}
        onRefresh={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    const rapidBtn = await screen.findByRole("button", { name: /Rapid Exploration/i });
    const guidedBtn = screen.getByRole("button", { name: /Guided Co-Learning/i });
    const auditBtn = screen.getByRole("button", { name: /Certified Audit/i });
    const goldBtn = screen.getByRole("button", { name: /Blind Gold Sampling/i });

    expect(rapidBtn.getAttribute("aria-pressed")).toBe("true");
    expect(guidedBtn).toBeTruthy();
    expect(auditBtn).toBeTruthy();
    expect(goldBtn).toBeTruthy();

    fireEvent.click(auditBtn);
    expect(auditBtn.getAttribute("aria-pressed")).toBe("true");
    expect(
      (screen.getByRole("combobox", { name: "Sampling law" }) as HTMLSelectElement).value,
    ).toBe("poisson_pps");
    expect(
      (screen.getByRole("spinbutton", { name: "Epsilon floor" }) as HTMLInputElement).value,
    ).toBe("0.02");
    expect(
      (
        within(screen.getByRole("combobox", { name: "Sampling law" })).getByRole("option", {
          name: /Deterministic Top-K/i,
        }) as HTMLOptionElement
      ).disabled,
    ).toBe(true);
  });

  it("auto-renders plugin parameter_schema fields, materializes a selection run, and opens a round", async () => {
    const onOpenRound = vi.fn();
    const onRefresh = vi.fn().mockResolvedValue(undefined);
    apiMocks.createSelectionRun.mockResolvedValue({
      id: 95,
      project_id: 7,
      dataset_version_id: 22,
      task_version_id: 31,
      cycle_id: 61,
      split_map_id: 41,
      feedback_set_version_id: 52,
      operating_mode: "guided_co_learning",
      strategy: "contextual_bandit",
      parameters: {},
      eligibility_filter: {},
      seed: 101,
      status: "planned",
    });
    apiMocks.materializeSelectionRun.mockResolvedValue({
      id: 105,
      project_id: 7,
      selection_run_id: 95,
      version_number: 1,
      items: [{ dataset_item_id: 1001, rank: 1, score: 0.91, probability: 0.25 }],
      item_count: 18,
      content_hash: "sel-hash",
    });
    apiMocks.createRoundFromSelectionSet.mockResolvedValue({
      id: 88,
      project_id: 7,
      name: "Bandit batch",
      sequence: 2,
      status: "open",
    });

    render(
      <LearningScreen
        projectId={7}
        data={buildProjectData()}
        currentUserId={9}
        canManageRounds
        onOpenRound={onOpenRound}
        onRefresh={onRefresh}
      />,
    );

    await screen.findByRole("button", { name: /Guided Co-Learning/i });
    fireEvent.click(screen.getByRole("button", { name: /Guided Co-Learning/i }));

    fireEvent.change(screen.getByRole("combobox", { name: "Utility strategy" }), {
      target: { value: "contextual_bandit" },
    });

    // Dynamic parameter_schema fields rendered for contextual_bandit
    const methodSelect = await screen.findByRole("combobox", { name: /Method/i });
    const alphaInput = screen.getByRole("spinbutton", { name: /Alpha/i });
    fireEvent.change(methodSelect, { target: { value: "thompson_sampling" } });
    fireEvent.change(alphaInput, { target: { value: "1.5" } });

    fireEvent.change(screen.getByRole("combobox", { name: "Unit mode" }), {
      target: { value: "group" },
    });
    fireEvent.change(screen.getByRole("textbox", { name: "Stratum field" }), {
      target: { value: "journal" },
    });
    fireEvent.change(screen.getByRole("combobox", { name: "Budget mode" }), {
      target: { value: "expert_minutes" },
    });
    fireEvent.change(screen.getByRole("spinbutton", { name: "Expert minutes budget" }), {
      target: { value: "45" },
    });

    fireEvent.click(screen.getByRole("button", { name: "Materialize selection" }));

    await waitFor(() =>
      expect(apiMocks.createSelectionRun).toHaveBeenCalledWith(
        expect.objectContaining({
          project_id: 7,
          dataset_version_id: 22,
          task_version_id: 31,
          split_map_id: 41,
          operating_mode: "guided_co_learning",
          strategy: "contextual_bandit",
          parameters: expect.objectContaining({
            method: "thompson_sampling",
            alpha: 1.5,
            unit_mode: "group",
            stratum_field: "journal",
            sampling_law: "poisson_pps",
            epsilon_floor: 0.05,
            budget_mode: "expert_minutes",
            max_expert_minutes: 45,
          }),
        }),
      ),
    );
    await waitFor(() =>
      expect(apiMocks.materializeSelectionRun).toHaveBeenCalledWith(7, 95),
    );

    expect(await screen.findByText(/18 items/i)).toBeTruthy();

    fireEvent.click(
      screen.getByRole("button", { name: /Open annotation round from selection/i }),
    );
    await waitFor(() =>
      expect(apiMocks.createRoundFromSelectionSet).toHaveBeenCalledWith(
        7,
        expect.objectContaining({
          selectionSetVersionId: 105,
          datasetVersionId: 22,
          taskVersionId: 31,
          cycleId: 61,
          feedbackSetVersionId: 52,
          assistancePolicy: "reveal_after_first_pass",
          annotatorUserIds: [],
          openToAllAnnotators: true,
        }),
      ),
    );
    expect(onOpenRound).toHaveBeenCalledWith(88);
  });

  it("forces blind assistance policy and open-round empty annotatorUserIds when selection has no feedback set", async () => {
    apiMocks.createSelectionRun.mockResolvedValue({
      id: 96,
      project_id: 7,
      dataset_version_id: 22,
      task_version_id: 31,
      cycle_id: null,
      split_map_id: 41,
      feedback_set_version_id: null,
      operating_mode: "rapid_exploration",
      strategy: "uncertainty",
      parameters: { limit: 25 },
      eligibility_filter: {},
      seed: 42,
      status: "planned",
    });
    apiMocks.materializeSelectionRun.mockResolvedValue({
      id: 106,
      project_id: 7,
      selection_run_id: 96,
      version_number: 1,
      items: [{ dataset_item_id: 1001, rank: 1, score: 0.5, probability: 1 }],
      item_count: 10,
      content_hash: "sel-106",
    });
    apiMocks.createRoundFromSelectionSet.mockResolvedValue({
      id: 89,
      project_id: 7,
      name: "Blind round",
      sequence: 2,
      status: "open",
    });

    render(
      <LearningScreen
        projectId={7}
        data={buildProjectData()}
        currentUserId={9}
        canManageRounds
        onOpenRound={vi.fn()}
        onRefresh={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    await screen.findByRole("button", { name: "Materialize selection" });
    fireEvent.click(screen.getByRole("button", { name: "Materialize selection" }));
    await screen.findByRole("button", { name: /Open annotation round from selection/i });
    fireEvent.click(
      screen.getByRole("button", { name: /Open annotation round from selection/i }),
    );

    await waitFor(() =>
      expect(apiMocks.createRoundFromSelectionSet).toHaveBeenCalledWith(
        7,
        expect.objectContaining({
          selectionSetVersionId: 106,
          cycleId: null,
          feedbackSetVersionId: null,
          assistancePolicy: "blind",
          annotatorUserIds: [],
          openToAllAnnotators: true,
        }),
      ),
    );
  });

  it("ignores stale async responses and resets round/feedback state when projectId switches", async () => {
    let resolveStaleSelection!: (value: unknown) => void;
    const staleSelectionPromise = new Promise((resolve) => {
      resolveStaleSelection = resolve;
    });
    let resolveStaleCert!: (value: unknown) => void;
    const staleCertPromise = new Promise((resolve) => {
      resolveStaleCert = resolve;
    });

    apiMocks.createSelectionRun.mockReturnValueOnce(staleSelectionPromise);
    apiMocks.evaluateProjectCertificates
      .mockReturnValueOnce(staleCertPromise)
      .mockResolvedValueOnce({
        project_id: 8,
        ipw_error_certificate: {
          certificate_kind: "ipw_error_certificate",
          unit_mode: "item",
          estimator: "hajek",
          point_estimate: 0.02,
          hajek_estimate: 0.02,
          horvitz_thompson_estimate: 0.02,
          upper_bound: 0.04,
          lower_bound: 0.01,
          confidence_level: 0.95,
          target_ceiling: null,
          certified: null,
          total_eligible_units: 100,
          reviewed_unit_count: 20,
          effective_sample_size: 20,
          opportunistic_excluded_count: 0,
          raw_error_count: 0,
          repeat_error_count: 0,
          repeat_error_rate: 0,
          errors_per_100_reviews: 0,
          total_expert_hours: 0.5,
          errors_per_expert_hour: 0,
        },
        blast_radius_certificate: null,
        stopping_criteria: {
          certificate_kind: "stopping_criteria",
          should_stop: false,
          quality_certified: false,
          stop_reason: null,
          criteria: {},
          badges: [],
        },
      });

    const project7Data = buildProjectData();
    const project8Data: PlatformProjectData = {
      ...buildProjectData(),
      projectModules: {
        ...project7Data.projectModules,
        project_id: 8,
      },
      datasets: [{ ...project7Data.datasets[0], id: 201, project_id: 8 }],
      datasetVersions: [
        { ...project7Data.datasetVersions[0], id: 202, project_id: 8, dataset_id: 201 },
      ],
      taskDefinitions: [{ ...project7Data.taskDefinitions[0], id: 300, project_id: 8 }],
      taskVersions: [
        {
          ...project7Data.taskVersions[0],
          id: 301,
          project_id: 8,
          task_definition_id: 300,
        },
      ],
      splitMaps: [
        {
          ...project7Data.splitMaps[0],
          id: 401,
          project_id: 8,
          dataset_version_id: 202,
        },
      ],
      feedbackSets: [],
      cycles: [],
      rounds: [
        {
          ...project7Data.rounds[0],
          id: 81,
          project_id: 8,
          cycle_id: null,
          dataset_version_id: 202,
          task_version_id: 301,
          selection_set_version_id: 801,
          feedback_set_version_id: null,
          name: "Project 8 Audit",
        },
      ],
    };

    const { rerender } = render(
      <LearningScreen
        projectId={7}
        data={project7Data}
        currentUserId={9}
        canManageRounds
        onOpenRound={vi.fn()}
        onRefresh={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    await screen.findByRole("button", { name: "Materialize selection" });
    fireEvent.change(screen.getByRole("combobox", { name: "Prior feedback set" }), {
      target: { value: "51" },
    });
    fireEvent.change(screen.getByRole("combobox", { name: "Current feedback set" }), {
      target: { value: "52" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Materialize selection" }));
    fireEvent.click(screen.getByRole("button", { name: "Evaluate certificates" }));

    // Simulate descriptor refresh failure on project 8 while descriptors stay populated
    apiMocks.getAcquisitionDescriptors.mockRejectedValueOnce(
      new Error("Descriptors refresh failed"),
    );

    rerender(
      <LearningScreen
        projectId={8}
        data={project8Data}
        currentUserId={9}
        canManageRounds
        onOpenRound={vi.fn()}
        onRefresh={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    expect(await screen.findByText("Descriptors refresh failed")).toBeTruthy();

    await act(async () => {
      resolveStaleSelection({
        id: 95,
        project_id: 7,
        dataset_version_id: 22,
        task_version_id: 31,
        split_map_id: 41,
        operating_mode: "rapid_exploration",
        strategy: "uncertainty",
        parameters: {},
        eligibility_filter: {},
        seed: 1,
        status: "planned",
      });
      resolveStaleCert({
        project_id: 7,
        ipw_error_certificate: {
          certificate_kind: "ipw_error_certificate",
          unit_mode: "item",
          estimator: "hajek",
          point_estimate: 0.99,
          hajek_estimate: 0.99,
          horvitz_thompson_estimate: 0.99,
          upper_bound: 0.99,
          lower_bound: 0.9,
          confidence_level: 0.95,
          target_ceiling: null,
          certified: null,
          total_eligible_units: 200,
          reviewed_unit_count: 40,
          effective_sample_size: 36,
          opportunistic_excluded_count: 0,
          raw_error_count: 39,
          repeat_error_count: 0,
          repeat_error_rate: 0,
          errors_per_100_reviews: 99,
          total_expert_hours: 1,
          errors_per_expert_hour: 39,
        },
        blast_radius_certificate: null,
        stopping_criteria: {
          certificate_kind: "stopping_criteria",
          should_stop: false,
          quality_certified: false,
          stop_reason: null,
          criteria: {},
          badges: [],
        },
      });
    });

    expect(apiMocks.materializeSelectionRun).not.toHaveBeenCalled();
    expect(screen.queryByText("99.0%")).toBeNull();

    // Evaluate on project 8: must use round 81 (NOT leaked round 71) and null feedback sets
    fireEvent.click(screen.getByRole("button", { name: "Evaluate certificates" }));
    await waitFor(() =>
      expect(apiMocks.evaluateProjectCertificates).toHaveBeenLastCalledWith(
        8,
        expect.objectContaining({
          round_ids: [81],
          prior_feedback_set_version_id: null,
          current_feedback_set_version_id: null,
        }),
      ),
    );
  });

  it("allows clearing certificate split map and prunes incompatible signal producers and group unitMode", async () => {
    const customDescriptors = buildDescriptors();
    customDescriptors.acquisition_utilities.push({
      key: "item_only_utility",
      kind: "utility",
      label: "Item-Only Utility",
      description: "Does not support group aggregation.",
      compatible_task_kinds: [],
      parameter_schema: {},
      required_signals: [],
      supports_group_units: false,
      certified_propensity: false,
    });
    apiMocks.getAcquisitionDescriptors.mockResolvedValueOnce(customDescriptors);

    const data = buildProjectData();
    data.taskDefinitions.push({
      id: 35,
      project_id: 7,
      key: "concept_norm",
      name: "Concept normalization",
      description: null,
    });
    data.taskVersions.push({
      id: 36,
      project_id: 7,
      task_definition_id: 35,
      version_number: 1,
      task_kind: "concept_linking",
      input_schema: {},
      output_schema: {},
      label_rules: {},
      annotation_ui: {},
      metrics: [],
      trainer_compatibility: [],
      content_hash: "cl-hash",
    });

    apiMocks.createSelectionRun.mockResolvedValue({
      id: 97,
      project_id: 7,
      dataset_version_id: 22,
      task_version_id: 36,
      split_map_id: 41,
      operating_mode: "rapid_exploration",
      strategy: "item_only_utility",
      parameters: {},
      eligibility_filter: {},
      seed: 1,
      status: "planned",
    });
    apiMocks.materializeSelectionRun.mockResolvedValue({
      id: 107,
      project_id: 7,
      selection_run_id: 97,
      version_number: 1,
      items: [{ dataset_item_id: 1001, rank: 1 }],
      item_count: 5,
      content_hash: "sel-107",
    });
    apiMocks.evaluateProjectCertificates.mockResolvedValue({
      project_id: 7,
      ipw_error_certificate: {
        certificate_kind: "ipw_error_certificate",
        unit_mode: "item",
        estimator: "hajek",
        point_estimate: 0.01,
        hajek_estimate: 0.01,
        horvitz_thompson_estimate: 0.01,
        upper_bound: 0.03,
        lower_bound: 0.0,
        confidence_level: 0.95,
        target_ceiling: null,
        certified: null,
        total_eligible_units: 200,
        reviewed_unit_count: 20,
        effective_sample_size: 20,
        opportunistic_excluded_count: 0,
        raw_error_count: 0,
        repeat_error_count: 0,
        repeat_error_rate: 0,
        errors_per_100_reviews: 0,
        total_expert_hours: 0.5,
        errors_per_expert_hour: 0,
      },
      blast_radius_certificate: null,
      stopping_criteria: {
        certificate_kind: "stopping_criteria",
        should_stop: false,
        quality_certified: false,
        stop_reason: null,
        criteria: {},
        badges: [],
      },
    });

    render(
      <LearningScreen
        projectId={7}
        data={data}
        currentUserId={9}
        canManageRounds
        onOpenRound={vi.fn()}
        onRefresh={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    await screen.findByRole("button", { name: "Materialize selection" });

    // Switch back to structured_record task 31 to check rule_heuristics producer, then switch to concept_linking task 36
    fireEvent.change(screen.getByRole("combobox", { name: "Task version" }), {
      target: { value: "31" },
    });
    fireEvent.click(screen.getByRole("checkbox", { name: /Zero-Label Rule Heuristics/i }));
    fireEvent.change(screen.getByRole("combobox", { name: "Unit mode" }), {
      target: { value: "group" },
    });

    // Switch to concept_linking task 36 (rule_heuristics is incompatible) and item_only_utility (group unsupported)
    fireEvent.change(screen.getByRole("combobox", { name: "Task version" }), {
      target: { value: "36" },
    });
    fireEvent.change(screen.getByRole("combobox", { name: "Utility strategy" }), {
      target: { value: "item_only_utility" },
    });

    expect((screen.getByRole("combobox", { name: "Unit mode" }) as HTMLSelectElement).value).toBe(
      "item",
    );

    fireEvent.click(screen.getByRole("button", { name: "Materialize selection" }));
    await waitFor(() =>
      expect(apiMocks.createSelectionRun).toHaveBeenCalledWith(
        expect.objectContaining({
          task_version_id: 36,
          strategy: "item_only_utility",
          parameters: expect.not.objectContaining({
            signal_producers: expect.anything(),
          }),
        }),
      ),
    );
    expect(apiMocks.createSelectionRun).toHaveBeenCalledWith(
      expect.objectContaining({
        parameters: expect.objectContaining({
          unit_mode: "item",
        }),
      }),
    );

    // Clear Certificate split map to "No split map filter" and ensure it stays cleared
    const certSplitSelect = screen.getByRole("combobox", {
      name: "Certificate split map",
    }) as HTMLSelectElement;
    fireEvent.change(certSplitSelect, { target: { value: "" } });
    expect(certSplitSelect.value).toBe("");

    fireEvent.click(screen.getByRole("button", { name: "Evaluate certificates" }));
    await waitFor(() =>
      expect(apiMocks.evaluateProjectCertificates).toHaveBeenCalledWith(
        7,
        expect.objectContaining({
          split_map_id: null,
        }),
      ),
    );
  });

  it("displays 3-pool SplitMap governance counts, check-gate budget, and learning summary", async () => {
    render(
      <LearningScreen
        projectId={7}
        data={buildProjectData()}
        currentUserId={9}
        canManageRounds
        onOpenRound={vi.fn()}
        onRefresh={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    await screen.findByRole("heading", { name: /3-pool governance/i });
    expect(screen.getByText("200")).toBeTruthy();
    expect(screen.getByText("30")).toBeTruthy();
    expect(screen.getByText("20")).toBeTruthy();
    expect(screen.getByText(/1 \/ 5/)).toBeTruthy();
    expect(screen.getByText(/Cycle 1 — Omission audit/)).toBeTruthy();
  });

  it("evaluates honest IPW error certificate, blast-radius reuse, and stopping criteria badges", async () => {
    apiMocks.evaluateProjectCertificates.mockResolvedValue({
      project_id: 7,
      ipw_error_certificate: {
        certificate_kind: "ipw_error_certificate",
        unit_mode: "item",
        estimator: "hajek",
        point_estimate: 0.032,
        hajek_estimate: 0.032,
        horvitz_thompson_estimate: 0.031,
        upper_bound: 0.048,
        lower_bound: 0.012,
        confidence_level: 0.95,
        target_ceiling: 0.05,
        certified: true,
        total_eligible_units: 200,
        reviewed_unit_count: 40,
        effective_sample_size: 36.4,
        opportunistic_excluded_count: 2,
        raw_error_count: 1,
        repeat_error_count: 0,
        repeat_error_rate: 0.01,
        errors_per_100_reviews: 2.5,
        total_expert_hours: 1.75,
        errors_per_expert_hour: 0.57,
      },
      blast_radius_certificate: {
        certificate_kind: "blast_radius_certificate",
        unit_mode: "item",
        point_estimate: 0.029,
        upper_bound: 0.045,
        confidence_level: 0.95,
        target_ceiling: 0.05,
        certified: true,
        total_eligible_units: 200,
        unchanged_count: 180,
        changed_count: 20,
        unchanged_fraction: 0.9,
        changed_fraction: 0.1,
        unchanged_point_estimate: 0.028,
        unchanged_upper_bound: 0.043,
        changed_point_estimate: 0.038,
        changed_upper_bound: 0.063,
        reused_unchanged_review_count: 35,
        post_repair_changed_review_count: 10,
        estimated_labels_saved: 42,
        opportunistic_excluded_count: 0,
      },
      stopping_criteria: {
        certificate_kind: "stopping_criteria",
        should_stop: true,
        quality_certified: true,
        stop_reason: "criteria_met",
        criteria: {},
        badges: [
          {
            criterion: "target_error_ceiling",
            label: "Certified Error Ceiling",
            configured: true,
            threshold: 0.05,
            observed: 0.045,
            met: true,
            status: "met",
          },
          {
            criterion: "max_repeat_error_rate",
            label: "Repeat Error Rate",
            configured: true,
            threshold: 0.02,
            observed: 0.01,
            met: true,
            status: "met",
          },
        ],
      },
    });

    render(
      <LearningScreen
        projectId={7}
        data={buildProjectData()}
        currentUserId={9}
        canManageRounds
        onOpenRound={vi.fn()}
        onRefresh={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    await screen.findByRole("button", { name: "Evaluate certificates" });
    fireEvent.change(screen.getByRole("spinbutton", { name: "Target error ceiling" }), {
      target: { value: "0.05" },
    });
    fireEvent.change(screen.getByRole("combobox", { name: "Prior feedback set" }), {
      target: { value: "51" },
    });
    fireEvent.change(screen.getByRole("combobox", { name: "Current feedback set" }), {
      target: { value: "52" },
    });

    fireEvent.click(screen.getByRole("button", { name: "Evaluate certificates" }));

    await waitFor(() =>
      expect(apiMocks.evaluateProjectCertificates).toHaveBeenCalledWith(
        7,
        expect.objectContaining({
          round_ids: [71],
          target_error_ceiling: 0.05,
          prior_feedback_set_version_id: 51,
          current_feedback_set_version_id: 52,
        }),
      ),
    );

    expect(await screen.findByText("3.2%")).toBeTruthy();
    expect(screen.getByText("4.8%")).toBeTruthy();
    expect(screen.getByText("1.0%")).toBeTruthy();
    expect(screen.getByText(/180/)).toBeTruthy();
    expect(screen.getByText(/42/)).toBeTruthy();
    expect(screen.getByText("Certified Error Ceiling")).toBeTruthy();
    expect(screen.getByText("Repeat Error Rate")).toBeTruthy();
    expect(screen.getByText(/Ready to stop/i)).toBeTruthy();
  });

  it("renders checked signal producer parameter_schema fields and includes entered values in createSelectionRun", async () => {
    const customDescriptors = buildDescriptors();
    customDescriptors.signal_producers.push(
      {
        key: "inference_checkpoint_bridge",
        kind: "signal_producer",
        label: "Inference Checkpoint Bridge",
        description: "Bridges completed InferenceRun span predictions.",
        compatible_task_kinds: ["structured_record", "span_extraction"],
        parameter_schema: {
          properties: {
            inference_run_id: { type: "integer" },
          },
        },
        required_signals: [],
        supports_group_units: true,
        certified_propensity: false,
      },
      {
        key: "multi_source_comparator",
        kind: "signal_producer",
        label: "Multi-Source Comparator",
        description: "Compares candidate disagreements across feedback sets.",
        compatible_task_kinds: [],
        parameter_schema: {
          properties: {
            feedback_set_version_ids: { type: "array" },
            candidate_key: { type: "string" },
          },
        },
        required_signals: [],
        supports_group_units: true,
        certified_propensity: false,
      },
    );
    apiMocks.getAcquisitionDescriptors.mockResolvedValueOnce(customDescriptors);
    apiMocks.createSelectionRun.mockResolvedValue({
      id: 98,
      project_id: 7,
      dataset_version_id: 22,
      task_version_id: 31,
      split_map_id: 41,
      operating_mode: "rapid_exploration",
      strategy: "uncertainty",
      parameters: {},
      eligibility_filter: {},
      seed: 7,
      status: "planned",
    });
    apiMocks.materializeSelectionRun.mockResolvedValue({
      id: 108,
      project_id: 7,
      selection_run_id: 98,
      version_number: 1,
      items: [{ dataset_item_id: 1001, rank: 1 }],
      item_count: 12,
      content_hash: "sel-108",
    });

    render(
      <LearningScreen
        projectId={7}
        data={buildProjectData()}
        currentUserId={9}
        canManageRounds
        onOpenRound={vi.fn()}
        onRefresh={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    await screen.findByRole("button", { name: "Materialize selection" });

    // Before checking signal producers, their parameter_schema fields are not rendered
    expect(screen.queryByRole("spinbutton", { name: /Inference run id/i })).toBeNull();
    expect(
      screen.queryByRole("textbox", { name: /Feedback set version ids/i }),
    ).toBeNull();

    // Check both signal producers -> dynamic parameter inputs render
    fireEvent.click(
      screen.getByRole("checkbox", { name: /Inference Checkpoint Bridge/i }),
    );
    fireEvent.click(
      screen.getByRole("checkbox", { name: /Multi-Source Comparator/i }),
    );

    const inferenceRunInput = await screen.findByRole("spinbutton", {
      name: /Inference run id/i,
    });
    const feedbackSetIdsInput = screen.getByRole("textbox", {
      name: /Feedback set version ids/i,
    });
    const candidateKeyInput = screen.getByRole("textbox", {
      name: /Candidate key/i,
    });

    fireEvent.change(inferenceRunInput, { target: { value: "42" } });
    fireEvent.change(feedbackSetIdsInput, { target: { value: "51, 52" } });
    fireEvent.change(candidateKeyInput, { target: { value: "primary" } });

    fireEvent.click(screen.getByRole("button", { name: "Materialize selection" }));

    await waitFor(() =>
      expect(apiMocks.createSelectionRun).toHaveBeenCalledWith(
        expect.objectContaining({
          project_id: 7,
          strategy: "uncertainty",
          parameters: expect.objectContaining({
            signal_producers: [
              "inference_checkpoint_bridge",
              "multi_source_comparator",
            ],
            inference_run_id: 42,
            feedback_set_version_ids: [51, 52],
            candidate_key: "primary",
          }),
        }),
      ),
    );
  });
});

describe("certificate round picker", () => {
  it("offers closed rounds only and evaluates exactly one", async () => {
    const data = buildProjectData();
    data.rounds = [
      { ...data.rounds[0], id: 71, sequence: 1, name: "Closed audit A", status: "closed" },
      { ...data.rounds[0], id: 72, sequence: 2, name: "Closed audit B", status: "closed" },
      { ...data.rounds[0], id: 73, sequence: 3, name: "Open audit", status: "open", closed_at: null },
    ];
    apiMocks.evaluateProjectCertificates.mockResolvedValue({
      project_id: 7,
      ipw_error_certificate: {
        certificate_kind: "ipw_error_certificate",
        unit_mode: "item",
        estimator: "hajek",
        point_estimate: 0.1,
        hajek_estimate: 0.1,
        horvitz_thompson_estimate: 0.1,
        upper_bound: 0.2,
        lower_bound: 0.05,
        confidence_level: 0.95,
        target_ceiling: null,
        certified: null,
        total_eligible_units: 20,
        reviewed_unit_count: 20,
        effective_sample_size: 20,
        opportunistic_excluded_count: 0,
        raw_error_count: 2,
        repeat_error_count: 0,
        repeat_error_rate: 0,
        errors_per_100_reviews: 10,
        total_expert_hours: 1,
        errors_per_expert_hour: 2,
      },
      blast_radius_certificate: null,
      stopping_criteria: {
        certificate_kind: "stopping_criteria",
        should_stop: false,
        quality_certified: false,
        stop_reason: null,
        criteria: {},
        badges: [],
      },
    });
    render(
      <LearningScreen
        projectId={7}
        data={data}
        currentUserId={9}
        canManageRounds
        onOpenRound={vi.fn()}
        onRefresh={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    await screen.findByRole("button", { name: "Evaluate certificates" });
    const picker = screen.getByRole("radiogroup", { name: "Evaluated annotation round" });
    expect(within(picker).queryByRole("checkbox")).toBeNull();
    expect(within(picker).queryByText(/Open audit/)).toBeNull();
    const first = within(picker).getByRole("radio", { name: /Closed audit A/ });
    const second = within(picker).getByRole("radio", { name: /Closed audit B/ });
    fireEvent.click(first);
    fireEvent.click(second);
    expect((first as HTMLInputElement).checked).toBe(false);
    expect((second as HTMLInputElement).checked).toBe(true);

    fireEvent.click(screen.getByRole("button", { name: "Evaluate certificates" }));
    await waitFor(() =>
      expect(apiMocks.evaluateProjectCertificates).toHaveBeenCalledWith(
        7,
        expect.objectContaining({ round_ids: [72] }),
      ),
    );
  });
});
