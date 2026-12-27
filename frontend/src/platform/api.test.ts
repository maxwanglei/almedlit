// @vitest-environment jsdom

import { beforeEach, describe, expect, it, vi } from "vitest";

import { expandEffectiveRoles } from "@/navigation/AccessContext";
import type { WorkspaceRole } from "@/types/api";

import {
  addRoundDecision,
  createDatasetWithVersion,
  createExecutionEnvironment,
  createRound,
  createRoundFromSelectionSet,
  createStoragePolicy,
  createTaskWithVersion,
  createTrainingOnlyProject,
  defaultTaskVersionPayload,
  findWorkspaceModel,
  findWorkspaceTrainingRun,
  getRoundWorkContext,
  getFeedbackRun,
  launchTrainingRun,
  listWorkspaceRoundWorkContexts,
  listWorkspaceModels,
  listWorkspaceTrainingContexts,
  listWorkspaceTrainingRuns,
  loadPlatformProject,
  loadRoundWork,
  scoreFeedbackRun,
  validateDatasetDraft,
  validateTaskDraft,
  verifyExecutionEnvironment,
} from "./api";
import type { DatasetDraft, TaskDraft, RoundDraft, RoundCreationProgress } from "./api";
import {
  EMPTY_PLATFORM_PROJECT_DATA,
  type PlatformProjectData,
  type ProjectModule,
  type RoundWorkRound,
  type TrainingRecipeDescriptor,
} from "./types";

const mocks = vi.hoisted(() => ({
  listBaseModels: vi.fn(),
  listWorkspaceMembers: vi.fn(),
  request: vi.fn(),
}));

vi.mock("@/api/client", () => ({
  listBaseModels: mocks.listBaseModels,
  listWorkspaceMembers: mocks.listWorkspaceMembers,
  request: mocks.request,
}));

function bodyOf(call: unknown[]): Record<string, unknown> {
  const init = call[1] as RequestInit | undefined;
  return JSON.parse(String(init?.body)) as Record<string, unknown>;
}

function datasetDraft(overrides: Partial<DatasetDraft> = {}): DatasetDraft {
  return {
    name: "Public benchmark",
    description: "",
    sourceType: "public_registry",
    sourceUri: "",
    sourceRevision: "a".repeat(40),
    sourceFormat: "jsonl",
    license: "Apache-2.0",
    file: new File(['{"text":"Example"}\n'], "benchmark.jsonl"),
    stableKeyField: "",
    groupKeyField: "",
    registryDatasetId: "owner/benchmark",
    registryConfigName: "default",
    ...overrides,
  };
}

function taskDraft(overrides: Partial<TaskDraft> = {}): TaskDraft {
  return {
    key: "entities",
    name: "Named entities",
    description: "",
    taskKind: "span_extraction",
    annotationMode: "paper_entities",
    labelValues: ["Disease"],
    ...overrides,
  };
}

beforeEach(() => {
  vi.clearAllMocks();
  mocks.listBaseModels.mockResolvedValue([]);
  mocks.listWorkspaceMembers.mockResolvedValue([]);
});

describe("platform API orchestration", () => {
  it("loads parent collections and pinned metadata for quality round rows", async () => {
    mocks.request.mockImplementation(async (path: string) => {
      if (path === "/projects/7/modules") return { project_id: 7, selected: ["data", "annotate", "activity"], effective: ["data", "annotate", "activity"], workspace_capabilities: ["annotation"] };
      if (path === "/datasets?project_id=7") return [{ id: 21 }];
      if (path === "/datasets/versions?project_id=7&dataset_id=21") return [{ id: 22, version_number: 3 }];
      if (path === "/workflow-guidelines?project_id=7") return [{ id: 31 }];
      if (path === "/workflow-guidelines/revisions?project_id=7&guideline_id=31") return [{ id: 32, version_number: 4 }];
      return [];
    });
    const data = await loadPlatformProject(7, "quality", undefined, ["manager"]);
    expect(data.datasetVersions).toEqual([{ id: 22, version_number: 3 }]);
    expect(data.guidelineRevisions).toEqual([{ id: 32, version_number: 4 }]);
  });
  it.each(["overview", "models"] as const)("loads a models-only project's %s without data routes", async (scope) => {
    mocks.request.mockImplementation(async (path: string) => {
      if (path === "/projects/7/modules") return { project_id: 7, selected: ["models"], effective: ["models"], workspace_capabilities: ["inference"] };
      if (path === "/models?project_id=7") return [{ id: 81 }];
      if (path === "/models/versions?project_id=7&registered_model_id=81") return [{ id: 82, registered_model_id: 81 }];
      if (path === "/models/81/versions/82/evaluations?project_id=7") return [];
      throw new Error(`403 unavailable module for ${path}`);
    });
    const data = await loadPlatformProject(7, scope);
    expect(data.models).toEqual([{ id: 81 }]);
    expect(data.taskDefinitions).toEqual([]);
    expect(data.trainingDatasets).toEqual([]);
  });

  it("loads task continuation and source setup context on Tasks", async () => {
    mocks.request.mockImplementation(async (path: string) => {
      if (path === "/projects/7/modules") return { project_id: 7, selected: ["data", "annotate"], effective: ["data", "annotate"], workspace_capabilities: ["annotation"] };
      return [];
    });
    await loadPlatformProject(7, "tasks", 5, ["manager"]);
    expect(mocks.request).toHaveBeenCalledWith("/rounds?project_id=7");
    expect(mocks.request).toHaveBeenCalledWith("/datasets?project_id=7");
  });

  it("uses project-scoped administrator contracts for runtime and storage setup", async () => {
    mocks.request
      .mockResolvedValueOnce({ id: 131 })
      .mockResolvedValueOnce({ id: 131, status: "available" })
      .mockResolvedValueOnce({ id: 141 });

    await createExecutionEnvironment(7, {
      name: " Classical CPU ",
      environmentClass: "classical-cpu",
      imageDigest: ` sha256:${"a".repeat(64)} `,
      packageManifest: { "scikit-learn": "1.7.1" },
      hardwareConstraints: { device: "cpu" },
    });
    await verifyExecutionEnvironment(7, 131, "available", {
      image_digest_verified: true,
      device: "cpu",
    });
    await createStoragePolicy(7, {
      name: " Research artifacts ",
      backend: "minio",
      artifactPrefix: " workspaces/5/artifact-blobs ",
      retentionClass: "indefinite",
      encryption: { mode: "SSE-S3" },
      cachePolicy: { scope: "workspace" },
      isDefault: true,
    });

    expect(mocks.request.mock.calls.map(([path]) => path)).toEqual([
      "/environments",
      "/environments/131/verification?project_id=7",
      "/storage/policies",
    ]);
    expect(bodyOf(mocks.request.mock.calls[0])).toEqual({
      project_id: 7,
      name: "Classical CPU",
      environment_class: "classical-cpu",
      image_digest: `sha256:${"a".repeat(64)}`,
      package_manifest: { "scikit-learn": "1.7.1" },
      hardware_constraints: { device: "cpu" },
    });
    expect(bodyOf(mocks.request.mock.calls[1])).toEqual({
      status: "available",
      verification_report: {
        image_digest_verified: true,
        device: "cpu",
      },
    });
    expect(bodyOf(mocks.request.mock.calls[2])).toEqual({
      project_id: 7,
      name: "Research artifacts",
      backend: "minio",
      artifact_prefix: "workspaces/5/artifact-blobs",
      retention_class: "indefinite",
      encryption: { mode: "SSE-S3" },
      cache_policy: { scope: "workspace" },
      is_default: true,
    });
  });

  it("uses workspace aggregation reads with explicit paging and filters", async () => {
    mocks.request.mockImplementation(async (path: string) => {
      if (
        path ===
        "/workspaces/5/training-contexts?project_id=7&limit=100"
      ) {
        return { items: [{ project_id: 7 }], next_cursor: null };
      }
      if (
        path ===
        "/workspaces/5/training-runs?project_id=7&status=running&family=deep_learning&limit=50"
      ) {
        return {
          items: [{ id: 151 }],
          next_cursor: 140,
        };
      }
      if (
        path ===
        "/workspaces/5/models?project_id=7&family=deep_learning&cursor=140&limit=25"
      ) {
        return {
          items: [
            {
              id: 81,
              latest_version: {
                id: 82,
                family: "deep_learning",
                source_dataset_version_number: 3,
                runtime_name: "Transformer CPU",
                storage_policy_name: "Research artifacts",
                creator_display_name: "Vera Version",
              },
            },
          ],
          next_cursor: null,
        };
      }
      throw new Error(`Unexpected request: ${path}`);
    });

    const contexts = await listWorkspaceTrainingContexts(
      5,
      undefined,
      { projectId: 7, limit: 100 },
    );
    const runs = await listWorkspaceTrainingRuns(5, {
      projectId: 7,
      status: "running",
      family: "deep_learning",
    });
    const models = await listWorkspaceModels(5, {
      projectId: 7,
      family: "deep_learning",
      cursor: 140,
      limit: 25,
    });

    expect(contexts.items).toEqual([{ project_id: 7 }]);
    expect(runs.next_cursor).toBe(140);
    expect(models.items[0]?.latest_version).toMatchObject({
      family: "deep_learning",
      source_dataset_version_number: 3,
      runtime_name: "Transformer CPU",
      storage_policy_name: "Research artifacts",
      creator_display_name: "Vera Version",
    });
  });

  it("pages canonical training history", async () => {
    mocks.request.mockResolvedValue({
      items: [],
      next_cursor: null,
    });

    await listWorkspaceTrainingRuns(5, {
      cursor: 140,
      limit: 25,
    });

    expect(mocks.request).toHaveBeenCalledWith(
      "/workspaces/5/training-runs?cursor=140&limit=25",
    );
  });

  it("falls back to authorized project reads only when aggregation is unavailable", async () => {
    mocks.request.mockImplementation(async (path: string) => {
      if (path.startsWith("/workspaces/5/training-contexts?")) {
        throw { status: 404 };
      }
      if (path === "/projects/7/modules") {
        return {
          project_id: 7,
          selected: ["data", "train", "models"],
          effective: ["data", "train", "models"],
          workspace_capabilities: ["training"],
        };
      }
      if (path.startsWith("/tasks?")) return [];
      if (path.startsWith("/datasets?")) return [];
      if (path.startsWith("/models?")) return [];
      if (path.startsWith("/training-runs?")) return [];
      if (path === "/training/recipes") return [];
      if (path.startsWith("/training-recipes?")) return [];
      if (path.startsWith("/environments?")) {
        return [{ id: 131, status: "available" }];
      }
      if (path.startsWith("/storage/policies?")) return [{ id: 141 }];
      if (path.startsWith("/datasets/training-versions?")) return [];
      throw new Error(`Unexpected request: ${path}`);
    });

    const page = await listWorkspaceTrainingContexts(
      5,
      [
        {
          id: 7,
          name: "Standalone baseline",
          description: "Public data",
          annotation_schema: { labels: {} },
          annotation_validation_mode: "strict",
          tasks: [],
          settings: {},
          workspace_id: 5,
        },
      ],
      { limit: 100 },
    );

    expect(page.items).toEqual([
      expect.objectContaining({
        project_id: 7,
        project_name: "Standalone baseline",
        training_only: true,
        available_environment_count: 1,
        storage_policy_count: 1,
      }),
    ]);
  });

  it("creates a training-only provenance project without Annotation", async () => {
    mocks.request.mockResolvedValue({ id: 44, name: "Public baseline" });

    await createTrainingOnlyProject(
      5,
      " Public baseline ",
      " Pinned registry dataset ",
    );

    expect(mocks.request).toHaveBeenCalledWith(
      "/projects",
      expect.objectContaining({ method: "POST" }),
    );
    expect(bodyOf(mocks.request.mock.calls[0])).toMatchObject({
      name: "Public baseline",
      description: "Pinned registry dataset",
      workspace_id: 5,
      tasks: [],
      settings: {
        modules: ["data", "train", "models", "activity"],
        project_purpose: "training_only",
      },
    });
    expect(
      (
        bodyOf(mocks.request.mock.calls[0]).settings as {
          modules: string[];
        }
      ).modules,
    ).not.toContain("annotate");
  });

  it("loads source and training registries with annotation prerequisites without model or future-learning collections", async () => {
    mocks.request.mockImplementation(async (path: string) => {
      if (path === "/projects/7/modules") {
        return {
          project_id: 7,
          selected: ["data", "annotate", "train", "models", "activity"],
          effective: ["data", "annotate", "train", "models", "activity"],
          workspace_capabilities: ["annotation", "training", "lineage"],
        };
      }
      if (path.startsWith("/tasks?")) return [{ id: 11 }];
      if (path.startsWith("/tasks/versions?")) return [{ id: 12 }];
      if (path.startsWith("/datasets?")) return [{ id: 21 }];
      if (path.startsWith("/datasets/versions?")) return [{ id: 22 }];
      if (path.startsWith("/datasets/label-sets?")) return [{ id: 31 }];
      if (path.startsWith("/datasets/split-maps?")) return [{ id: 41 }];
      if (path.startsWith("/datasets/training-versions?")) return [{ id: 51 }];
      if (path.startsWith("/rounds?")) return [{ id: 71 }];
      throw new Error(`Unexpected request: ${path}`);
    });

    const data = await loadPlatformProject(7, "data");
    const paths = mocks.request.mock.calls.map(([path]) => String(path));

    expect(data.taskVersions).toEqual([{ id: 12 }]);
    expect(data.datasetVersions).toEqual([{ id: 22 }]);
    expect(data.labelSets).toEqual([{ id: 31 }]);
    expect(data.splitMaps).toEqual([{ id: 41 }]);
    expect(data.rounds).toEqual([{ id: 71 }]);
    expect(data.trainingDatasets).toEqual([{ id: 51 }]);
    expect(paths).not.toContain("/training-runs?project_id=7");
    expect(paths).not.toContain("/models?project_id=7");
    expect(paths.some((path) => path.startsWith("/cycles?"))).toBe(false);
    expect(paths.some((path) => path.startsWith("/feedback-runs"))).toBe(false);
    expect(paths.some((path) => path.startsWith("/workflow-guidelines"))).toBe(false);
    expect(mocks.listBaseModels).not.toHaveBeenCalled();
  });

  it("loads Train dependencies without source corpora or future-learning collections", async () => {
    mocks.request.mockImplementation(async (path: string) => {
      if (path === "/projects/7/modules") {
        return {
          project_id: 7,
          selected: ["data", "annotate", "train", "models", "activity"],
          effective: ["data", "annotate", "train", "models", "activity"],
          workspace_capabilities: ["annotation", "training", "lineage"],
        };
      }
      if (path.startsWith("/tasks?")) return [{ id: 11 }];
      if (path.startsWith("/tasks/versions?")) return [{ id: 12 }];
      if (path.startsWith("/datasets/training-versions?")) return [{ id: 51 }];
      if (path.startsWith("/models?")) return [{ id: 81 }];
      if (path.startsWith("/training-runs?")) return [{ id: 151 }];
      if (path === "/training/recipes") return [{ key: "tfidf_logreg" }];
      if (path.startsWith("/training-recipes/versions?")) return [{ id: 122 }];
      if (path.startsWith("/training-recipes?")) return [{ id: 121 }];
      if (path.startsWith("/environments?")) return [{ id: 131 }];
      if (path.startsWith("/storage/policies?")) return [{ id: 141 }];
      throw new Error(`Unexpected request: ${path}`);
    });

    const data = await loadPlatformProject(7, "train");
    const paths = mocks.request.mock.calls.map(([path]) => String(path));

    expect(data.trainingDatasets).toEqual([{ id: 51 }]);
    expect(data.trainingRuns).toEqual([{ id: 151 }]);
    expect(data.recipes).toEqual([{ key: "tfidf_logreg" }]);
    expect(data.recipeVersions).toEqual([{ id: 122 }]);
    expect(mocks.listBaseModels).toHaveBeenCalledWith(7, {
      readiness: "ready",
    });
    expect(paths).not.toContain("/datasets?project_id=7");
    expect(paths).not.toContain("/rounds?project_id=7");
    expect(paths.some((path) => path.startsWith("/cycles?"))).toBe(false);
    expect(paths.some((path) => path.startsWith("/feedback-runs"))).toBe(false);
    expect(paths.some((path) => path.startsWith("/workflow-guidelines"))).toBe(false);
  });

  it("loads only assignment-scoped dataset records through round work items", async () => {
    mocks.request.mockImplementation(async (path: string) => {
      if (path === "/rounds/71/work-items?project_id=7") {
        return [
          {
            round_item: {
              id: 711,
              annotation_round_id: 71,
              dataset_item_id: 221,
            },
            dataset_item: {
              id: 221,
              stable_key: "selected-pool-item",
              payload: { text: "Assigned text" },
            },
          },
        ];
      }
      if (path === "/rounds/71/decisions?project_id=7") {
        return [{ id: 801, round_item_id: 711 }];
      }
      if (path === "/rounds/71/submissions?project_id=7") {
        return [{ id: 901, annotation_round_id: 71 }];
      }
      throw new Error(`Unexpected request: ${path}`);
    });

    const work = await loadRoundWork(7, {
      id: 71,
      project_id: 7,
      dataset_version_id: 22,
    } as RoundWorkRound);
    const paths = mocks.request.mock.calls.map(([path]) => String(path));

    expect(work.roundItems).toEqual([
      expect.objectContaining({ id: 711, dataset_item_id: 221 }),
    ]);
    expect(work.datasetItems).toEqual([
      expect.objectContaining({
        id: 221,
        stable_key: "selected-pool-item",
        payload: { text: "Assigned text" },
      }),
    ]);
    expect(work.decisions).toEqual([{ id: 801, round_item_id: 711 }]);
    expect(work.submissions).toEqual([
      { id: 901, annotation_round_id: 71 },
    ]);
    expect(paths).toEqual([
      "/rounds/71/work-items?project_id=7",
      "/rounds/71/decisions?project_id=7",
      "/rounds/71/submissions?project_id=7",
    ]);
    expect(paths.some((path) => path.startsWith("/datasets/items?"))).toBe(
      false,
    );
    expect(paths).not.toContain("/rounds/71/items?project_id=7");
  });

  it("loads every page of round work, decisions, and submissions", async () => {
    mocks.request.mockImplementation(async (path: string) => {
      const url = new URL(path, "https://example.test");
      const offset = Number(url.searchParams.get("offset") ?? 0);
      const count = offset === 0 ? 100 : offset === 100 ? 5 : 0;
      return Array.from({ length: count }, (_, index) => {
        const id = offset + index + 1;
        if (url.pathname.endsWith("/work-items")) {
          return { round_item: { id }, dataset_item: { id } };
        }
        return { id };
      });
    });

    const work = await loadRoundWork(7, {
      id: 71, project_id: 7, name: "Large round", sequence: 1,
      dataset_version_id: 22, task_version_id: 31, assistance_policy: "blind",
      feedback_available: false, status: "open", opened_at: null, closed_at: null,
    });

    for (const records of [work.roundItems, work.datasetItems, work.decisions, work.submissions]) {
      expect(records).toHaveLength(105);
      expect(records.map((record) => record.id)).toEqual(
        Array.from({ length: 105 }, (_, index) => index + 1),
      );
    }
    expect(mocks.request).toHaveBeenCalledWith("/rounds/71/work-items?project_id=7&offset=100");
    expect(mocks.request).toHaveBeenCalledWith("/rounds/71/decisions?project_id=7&offset=100");
    expect(mocks.request).toHaveBeenCalledWith("/rounds/71/submissions?project_id=7&offset=100");
  });

  it.each([
    { role: "manager", modules: [], preset: "annotate" },
    { role: "manager", modules: [], preset: "annotate_train with Activity disabled" },
    { role: "trainer", modules: [], preset: "annotate" },
    { role: "trainer", modules: ["activity"], preset: "annotate_train" },
    { role: "trainer", modules: ["activity", "learning"], preset: "annotate_train_al" },
    { role: "trainer", modules: ["activity", "guidelines", "learning"], preset: "full" },
    { role: undefined, modules: ["activity", "guidelines"], preset: "unknown role" },
  ] satisfies Array<{ role: WorkspaceRole | undefined; modules: ProjectModule[]; preset: string }>)(
    "loads rounds for $role on $preset without requesting forbidden guidelines",
    async ({ role, modules }) => {
      mocks.request.mockImplementation(async (path: string) => {
        if (path === "/projects/7/modules") {
          return {
            project_id: 7,
            selected: ["data", "annotate", "activity", "guidelines", ...modules],
            effective: ["data", "annotate", ...modules],
            workspace_capabilities: ["annotation"],
          };
        }
        if (path.startsWith("/workflow-guidelines")) {
          throw { status: 403, detail: "Guidelines unavailable for this role or module configuration" };
        }
        if (path === "/tasks?project_id=7") return [{ id: 11 }];
        if (path === "/tasks/versions?project_id=7&task_definition_id=11") return [{ id: 12 }];
        if (path === "/datasets?project_id=7") return [{ id: 21 }];
        if (path === "/datasets/versions?project_id=7&dataset_id=21") return [{ id: 22 }];
        if (path === "/rounds?project_id=7") return [{ id: 71 }];
        if (path === "/cycles?project_id=7") return [];
        if (path === "/feedback-runs?project_id=7") return [];
        if (path === "/feedback-runs/sets?project_id=7") return [];
        if (path === "/datasets/split-maps?project_id=7") return [];
        throw new Error(`Unexpected request: ${path}`);
      });

      const data = await loadPlatformProject(7, "rounds", 5, expandEffectiveRoles(role, "team"));

      expect(data.rounds).toEqual([{ id: 71 }]);
      expect(data.taskVersions).toEqual([{ id: 12 }]);
      expect(data.datasetVersions).toEqual([{ id: 22 }]);
      expect(data.guidelines).toEqual([]);
      expect(data.guidelineRevisions).toEqual([]);
      expect(mocks.request.mock.calls.some(([path]) => String(path).startsWith("/workflow-guidelines"))).toBe(false);
    },
  );

  describe("optional guideline resources for rounds", () => {
    let responses: Record<string, unknown>;

    beforeEach(() => {
      responses = {
        "/projects/7/modules": {
          project_id: 7,
          selected: ["data", "annotate", "activity", "guidelines"],
          effective: ["data", "annotate", "activity"],
          workspace_capabilities: ["annotation", "lineage"],
        },
        "/tasks?project_id=7": [{ id: 11 }],
        "/tasks/versions?project_id=7&task_definition_id=11": [{ id: 12 }],
        "/datasets?project_id=7": [{ id: 21 }],
        "/datasets/versions?project_id=7&dataset_id=21": [{ id: 22 }],
        "/rounds?project_id=7": [{ id: 71 }],
        "/workflow-guidelines?project_id=7": [{ id: 81 }, { id: 82 }],
        "/workflow-guidelines/revisions?project_id=7&guideline_id=81": [{ id: 91 }],
        "/workflow-guidelines/revisions?project_id=7&guideline_id=82": [{ id: 92 }],
      };
      mocks.request.mockImplementation(async (path: string) => {
        const response = responses[path];
        if (response instanceof Error) throw response;
        if (response === undefined) throw new Error(`Unexpected request: ${path}`);
        return response;
      });
    });

    it.each([
      { role: "manager", kind: "team", module: "activity" },
      { role: "manager", kind: "team", module: "guidelines" },
      { role: "admin", kind: "team", module: "activity" },
      { role: "admin", kind: "team", module: "guidelines" },
      { role: "annotator", kind: "individual", module: "guidelines" },
    ])("loads guidelines for $kind $role with effective $module", async ({ role, kind, module }) => {
      responses["/projects/7/modules"] = {
        project_id: 7,
        selected: ["data", "annotate", module],
        effective: ["data", "annotate", module],
        workspace_capabilities: ["annotation", "co_learning", "lineage"],
      };

      const data = await loadPlatformProject(7, "rounds", 5, expandEffectiveRoles(role, kind));

      expect(data.guidelines).toEqual([{ id: 81 }, { id: 82 }]);
      expect(data.guidelineRevisions).toEqual([{ id: 91 }, { id: 92 }]);
      expect(data.rounds).toEqual([{ id: 71 }]);
    });

    it.each([
      { path: "/workflow-guidelines?project_id=7", status: 403 },
      { path: "/workflow-guidelines?project_id=7", status: 500 },
      { path: "/workflow-guidelines/revisions?project_id=7&guideline_id=81", status: 403 },
      { path: "/workflow-guidelines/revisions?project_id=7&guideline_id=81", status: 500 },
    ])("retains rounds and other successful resources when $path fails with $status", async ({ path, status }) => {
      responses[path] = Object.assign(new Error("Guidelines unavailable"), { status });

      const data = await loadPlatformProject(7, "rounds", 5, expandEffectiveRoles("manager", "team"));

      expect(data.rounds).toEqual([{ id: 71 }]);
      expect(data.taskVersions).toEqual([{ id: 12 }]);
      expect(data.datasetVersions).toEqual([{ id: 22 }]);
      expect(data.guidelines).toEqual(path.includes("/revisions?") ? [{ id: 81 }, { id: 82 }] : []);
      expect(data.guidelineRevisions).toEqual(path.includes("/revisions?") ? [{ id: 92 }] : []);
    });

    it.each([
      "/projects/7/modules",
      "/rounds?project_id=7",
      "/tasks/versions?project_id=7&task_definition_id=11",
      "/datasets/versions?project_id=7&dataset_id=21",
    ])("still rejects when required resource %s fails", async (path) => {
      const error = Object.assign(new Error("Required resource unavailable"), { status: 403 });
      responses[path] = error;

      await expect(loadPlatformProject(7, "rounds", 5, ["manager"])).rejects.toBe(error);
    });
  });

  it("loads scoring resources on rounds only when learning and models are enabled", async () => {
    mocks.request.mockImplementation(async (path: string) => {
      if (path === "/projects/7/modules") {
        return {
          project_id: 7,
          selected: ["data", "annotate", "learning", "models"],
          effective: ["data", "annotate", "learning", "models"],
          workspace_capabilities: ["annotation", "active_learning", "training"],
        };
      }
      return [];
    });

    await loadPlatformProject(7, "rounds", 5);
    const paths = mocks.request.mock.calls.map(([path]) => String(path));

    expect(paths).toContain("/cycles?project_id=7");
    expect(paths).toContain("/feedback-runs?project_id=7");
    expect(paths).toContain("/feedback-runs/sets?project_id=7");
    expect(paths).toContain("/datasets/split-maps?project_id=7");
    expect(paths).toContain("/models?project_id=7");
  });

  it("creates, materializes, and polls a project-scoped feedback run", async () => {
    mocks.request
      .mockResolvedValueOnce({ id: 91, status: "planned" })
      .mockResolvedValueOnce({ id: 91, status: "queued" })
      .mockResolvedValueOnce({ id: 91, status: "running" });
    const draft = {
      datasetVersionId: 22,
      taskVersionId: 12,
      cycleId: 5,
      modelVersionId: 81,
    };

    const created = await scoreFeedbackRun(7, draft);
    await getFeedbackRun(7, created.id);

    expect(mocks.request.mock.calls.map(([path]) => path)).toEqual([
      "/feedback-runs",
      "/projects/7/feedback-runs/91/materialize",
      "/projects/7/feedback-runs/91",
    ]);
    expect(bodyOf(mocks.request.mock.calls[0])).toMatchObject({
      project_id: 7,
      dataset_version_id: 22,
      task_version_id: 12,
      cycle_id: 5,
      producer_type: "registered_model",
      model_version_id: 81,
    });
  });

  it("uses sanitized round context endpoints for My Work navigation", async () => {
    mocks.request
      .mockResolvedValueOnce({ round: { id: 71 } })
      .mockResolvedValueOnce([{ round: { id: 71 } }]);

    await getRoundWorkContext(71, 10);
    await listWorkspaceRoundWorkContexts(10);

    expect(mocks.request.mock.calls.map(([path]) => path)).toEqual([
      "/rounds/71/work-context?workspace_id=10",
      "/workspaces/10/my-work/rounds",
    ]);
  });

  it("loads canonical task references for inference-only overview readiness", async () => {
    mocks.request.mockImplementation(async (path: string) => {
      if (path === "/projects/7/modules") return { project_id: 7, selected: ["data", "models"], effective: ["data", "models"], workspace_capabilities: ["inference"] };
      if (path === "/tasks?project_id=7") return [{ id: 11 }];
      if (path.startsWith("/tasks/versions?")) return [{ id: 12, task_kind: "classification" }];
      return [];
    });
    const data = await loadPlatformProject(7, "overview");
    expect(data.taskVersions).toEqual([{ id: 12, task_kind: "classification" }]);
    const paths = mocks.request.mock.calls.map(([path]) => String(path));
    expect(paths).not.toContain("/rounds?project_id=7");
    expect(paths).not.toContain("/training-runs?project_id=7");
    expect(paths).not.toContain("/datasets/training-versions?project_id=7");
  });

  it("keeps Activity on released operational history without future datasets", async () => {
    mocks.request.mockImplementation(async (path: string) => {
      if (path === "/projects/7/modules") {
        return {
          project_id: 7,
          selected: ["activity"],
          effective: ["activity"],
          workspace_capabilities: ["lineage"],
        };
      }
      if (path.startsWith("/rounds?")) return [{ id: 71 }];
      if (path.startsWith("/training-runs/151/evaluations?")) return [{ id: 152 }];
      if (path.startsWith("/training-runs?")) return [{ id: 151 }];
      throw new Error(`Unexpected request: ${path}`);
    });

    const data = await loadPlatformProject(7, "activity");
    const paths = mocks.request.mock.calls.map(([path]) => String(path));

    expect(data.rounds).toEqual([{ id: 71 }]);
    expect(data.trainingRuns).toEqual([{ id: 151 }]);
    expect(data.modelEvaluations).toEqual([{ id: 152 }]);
    expect(data.cycles).toEqual([]);
    expect(paths).not.toContain("/feedback-runs?project_id=7");
    expect(paths).not.toContain("/feedback-runs/sets?project_id=7");
    expect(paths).not.toContain("/workflow-guidelines?project_id=7");
    expect(paths.some((path) => path.startsWith("/cycles?"))).toBe(false);
    expect(paths.some((path) => path.includes("/proposals?"))).toBe(false);
    expect(paths.some((path) => path.includes("/impact-evaluations?"))).toBe(false);
  });

  it.each([
    {
      scope: "overview" as const,
      expected: [
        "/datasets?project_id=7",
        "/datasets/split-maps?project_id=7",
        "/models?project_id=7",
        "/rounds?project_id=7",
        "/training-runs?project_id=7",
        "/tasks?project_id=7",
        "/datasets/training-versions?project_id=7",
      ],
      loadsMembers: false,
    },
    {
      scope: "rounds" as const,
      expected: [
        "/datasets?project_id=7",
        "/workflow-guidelines?project_id=7",
        "/rounds?project_id=7",
        "/tasks?project_id=7",
      ],
      loadsMembers: true,
    },
    {
      scope: "models" as const,
      expected: [
        "/datasets/training-versions?project_id=7",
        "/models?project_id=7",
        "/tasks?project_id=7",
      ],
      loadsMembers: false,
    },
    {
      scope: "settings" as const,
      expected: [
        "/datasets?project_id=7",
        "/environments?project_id=7",
        "/rounds?project_id=7",
        "/storage/policies?project_id=7",
        "/tasks?project_id=7",
      ],
      loadsMembers: false,
    },
  ])(
    "uses the $scope top-level collection boundary",
    async ({ scope, expected, loadsMembers }) => {
      mocks.request.mockImplementation(async (path: string) => {
        if (path === "/projects/7/modules") {
          return {
            project_id: 7,
            selected: ["data", "annotate", "train", "models", "activity"],
            effective: ["data", "annotate", "train", "models", "activity"],
            workspace_capabilities: ["annotation", "training", "lineage"],
          };
        }
        return [];
      });

      await loadPlatformProject(7, scope, 5, expandEffectiveRoles("manager", "team"));
      const collectionPaths = mocks.request.mock.calls
        .map(([path]) => String(path))
        .filter((path) => path !== "/projects/7/modules")
        .sort();

      expect(collectionPaths).toEqual([...expected].sort());
      if (loadsMembers) {
        expect(mocks.listWorkspaceMembers).toHaveBeenCalledWith(5);
      } else {
        expect(mocks.listWorkspaceMembers).not.toHaveBeenCalled();
      }
      expect(
        collectionPaths.some(
          (path) =>
            path.startsWith("/cycles?") ||
            path.startsWith("/feedback-runs") ||
            path.includes("/proposals?") ||
            path.includes("/impact-evaluations?"),
        ),
      ).toBe(false);
    },
  );

  it("creates a task identity before its immutable task version", async () => {
    mocks.request.mockImplementation(async (path: string) => {
      if (path === "/tasks") return { id: 11 };
      if (path === "/tasks/versions") return { id: 12 };
      throw new Error(`Unexpected request: ${path}`);
    });

    await createTaskWithVersion(7, {
      key: "screening",
      name: "Screening",
      description: "Abstract relevance",
      taskKind: "classification",
      labelValues: ["include", "exclude"],
    });

    expect(mocks.request.mock.calls.map(([path]) => path)).toEqual([
      "/tasks",
      "/tasks/versions",
    ]);
    expect(bodyOf(mocks.request.mock.calls[0])).toMatchObject({
      project_id: 7,
      key: "screening",
      name: "Screening",
    });
    expect(bodyOf(mocks.request.mock.calls[1])).toMatchObject({
      project_id: 7,
      task_definition_id: 11,
      task_kind: "classification",
      label_rules: {
        values: ["include", "exclude"],
        closed_set: true,
      },
      output_schema: {
        type: "string",
        enum: ["include", "exclude"],
      },
    });
  });

  it.each([
    { labels: [], existingId: undefined },
    { labels: [" ", "\t"], existingId: undefined },
    { labels: [], existingId: 11 },
  ])("rejects empty entity labels before creating a task or retrying its version ($existingId)", async ({ labels, existingId }) => {
    const draft = taskDraft({ labelValues: labels });
    const onDefinitionCreated = vi.fn();
    mocks.request.mockResolvedValue({ id: 11 });

    await expect(createTaskWithVersion(7, draft, onDefinitionCreated, existingId)).rejects.toThrow(
      "Enter at least one entity label for document annotation.",
    );

    expect(mocks.request).not.toHaveBeenCalled();
    expect(onDefinitionCreated).not.toHaveBeenCalled();
    expect(() => validateTaskDraft(draft)).toThrow("Enter at least one entity label for document annotation.");
  });

  it("retains the task definition after a version failure and reuses it for retry", async () => {
    const definition = { id: 11, key: "entities", name: "Named entities" };
    const onDefinitionCreated = vi.fn();
    let versionAttempts = 0;
    mocks.request.mockImplementation(async (path: string) => {
      if (path === "/tasks") return definition;
      if (path === "/tasks/versions") {
        expect(onDefinitionCreated).toHaveBeenCalledExactlyOnceWith(definition);
        versionAttempts += 1;
        if (versionAttempts === 1) throw new Error("Task version failed");
        return { id: 12 };
      }
      throw new Error(`Unexpected request: ${path}`);
    });

    await expect(createTaskWithVersion(7, taskDraft(), onDefinitionCreated)).rejects.toThrow("Task version failed");
    await expect(createTaskWithVersion(7, taskDraft(), onDefinitionCreated, definition.id)).resolves.toEqual({ id: 12 });

    expect(mocks.request.mock.calls.map(([path]) => path)).toEqual([
      "/tasks", "/tasks/versions", "/tasks/versions",
    ]);
    expect(bodyOf(mocks.request.mock.calls[2]).task_definition_id).toBe(definition.id);
    expect(onDefinitionCreated).toHaveBeenCalledExactlyOnceWith(definition);
  });

  it.each([
    { description: "blank name", overrides: { name: " " } },
    { description: "missing snapshot", overrides: { file: null } },
    { description: "missing upload", overrides: { sourceType: "upload", file: null } },
    { description: "empty upload", overrides: { sourceType: "upload", file: new File([], "empty.csv") } },
    { description: "unsupported public format", overrides: { sourceFormat: "other" } },
    { description: "corpus public format", overrides: { sourceFormat: "project_corpus" } },
    { description: "corpus upload format", overrides: { sourceType: "upload", sourceFormat: "project_corpus" } },
    { description: "missing revision", overrides: { sourceRevision: " " } },
    { description: "mutable revision", overrides: { sourceRevision: "main" } },
    { description: "short revision", overrides: { sourceRevision: "a".repeat(39) } },
    { description: "long revision", overrides: { sourceRevision: "a".repeat(41) } },
    { description: "nonhex revision", overrides: { sourceRevision: "g".repeat(40) } },
    { description: "missing registry ID", overrides: { registryDatasetId: " " } },
    { description: "invalid registry ID", overrides: { registryDatasetId: "owner/dataset/extra" } },
    { description: "invalid configuration", overrides: { registryConfigName: "bad/config" } },
    { description: "blank generated revision", overrides: { sourceType: "generated", sourceRevision: " " } },
    { description: "empty document selection", overrides: { sourceType: "project_corpus", documentIds: [] } },
    { description: "invalid document selection", overrides: { sourceType: "project_corpus", documentIds: [0] } },
  ] satisfies Array<{ description: string; overrides: Partial<DatasetDraft> }>)(
    "rejects $description before creating a dataset definition",
    async ({ overrides }) => {
      const draft = datasetDraft(overrides);
      const onDefinitionCreated = vi.fn();
      mocks.request.mockResolvedValue({ id: 21 });

      expect(() => validateDatasetDraft(draft)).toThrow();
      await expect(createDatasetWithVersion(7, draft, onDefinitionCreated)).rejects.toThrow();

      expect(mocks.request).not.toHaveBeenCalled();
      expect(onDefinitionCreated).not.toHaveBeenCalled();
    },
  );

  it("validates a corrected dataset draft before retrying an existing definition", async () => {
    mocks.request.mockResolvedValue({ id: 22 });

    await expect(createDatasetWithVersion(7, datasetDraft({ sourceRevision: "main" }), undefined, 21)).rejects.toThrow();

    expect(mocks.request).not.toHaveBeenCalled();
  });

  it("retains the dataset definition after ingestion failure and reuses it for retry", async () => {
    const definition = { id: 21, name: "Public benchmark", source_type: "public_registry" };
    const onDefinitionCreated = vi.fn();
    let versionAttempts = 0;
    mocks.request.mockImplementation(async (path: string) => {
      if (path === "/datasets") return definition;
      if (path === "/projects/7/datasets/21/versions/public-registry-snapshot") {
        expect(onDefinitionCreated).toHaveBeenCalledExactlyOnceWith(definition);
        versionAttempts += 1;
        if (versionAttempts === 1) throw new Error("Snapshot ingestion failed");
        return { id: 22 };
      }
      throw new Error(`Unexpected request: ${path}`);
    });

    await expect(createDatasetWithVersion(7, datasetDraft(), onDefinitionCreated)).rejects.toThrow("Snapshot ingestion failed");
    await expect(createDatasetWithVersion(7, datasetDraft(), onDefinitionCreated, definition.id)).resolves.toEqual({ id: 22 });

    expect(mocks.request.mock.calls.map(([path]) => path)).toEqual([
      "/datasets",
      "/projects/7/datasets/21/versions/public-registry-snapshot",
      "/projects/7/datasets/21/versions/public-registry-snapshot",
    ]);
    expect(onDefinitionCreated).toHaveBeenCalledExactlyOnceWith(definition);
  });

  it("routes uploaded data through multipart ingestion", async () => {
    mocks.request.mockImplementation(async (path: string, init?: RequestInit) => {
      if (path === "/datasets") return { id: 21 };
      if (
        path === "/projects/7/datasets/21/versions/upload" &&
        init?.body instanceof FormData
      ) {
        return { id: 22 };
      }
      throw new Error(`Unexpected request: ${path}`);
    });
    const file = new File(["id,patient,text\na,p1,Example\n"], "records.csv", {
      type: "text/csv",
    });

    await createDatasetWithVersion(7, {
      name: "Uploaded corpus",
      description: "",
      sourceType: "upload",
      sourceUri: "",
      sourceRevision: "",
      sourceFormat: "csv",
      license: "CC-BY-4.0",
      file,
      stableKeyField: "id",
      groupKeyField: "patient",
      registryDatasetId: "",
      registryConfigName: "",
    });

    const upload = mocks.request.mock.calls[1] as [string, RequestInit];
    expect(upload[0]).toBe("/projects/7/datasets/21/versions/upload");
    expect(upload[1].body).toBeInstanceOf(FormData);
    const form = upload[1].body as FormData;
    expect(form.get("file")).toBe(file);
    expect(form.get("source_format")).toBe("csv");
    expect(form.get("stable_key_field")).toBe("id");
    expect(form.get("group_key_field")).toBe("patient");
  });

  it("materializes an existing project corpus instead of creating an empty version", async () => {
    mocks.request.mockImplementation(async (path: string) => {
      if (path === "/datasets") return { id: 21 };
      if (
        path ===
        "/projects/7/datasets/21/versions/project-corpus"
      ) {
        return { id: 22, item_count: 3 };
      }
      throw new Error(`Unexpected request: ${path}`);
    });

    await createDatasetWithVersion(7, {
      name: "Current project corpus",
      description: "",
      sourceType: "project_corpus",
      sourceUri: "",
      sourceRevision: "",
      sourceFormat: "project_corpus",
      license: "",
      file: null,
      stableKeyField: "",
      groupKeyField: "",
      registryDatasetId: "",
      registryConfigName: "",
    });

    expect(mocks.request).toHaveBeenCalledTimes(2);
    expect(mocks.request.mock.calls[1][0]).toBe(
      "/projects/7/datasets/21/versions/project-corpus",
    );
    expect(bodyOf(mocks.request.mock.calls[1])).toEqual({});
  });

  it("uploads a pinned public-registry snapshot with its immutable revision", async () => {
    mocks.request.mockImplementation(async (path: string, init?: RequestInit) => {
      if (path === "/datasets") return { id: 21 };
      if (
        path ===
          "/projects/7/datasets/21/versions/public-registry-snapshot" &&
        init?.body instanceof FormData
      ) {
        return { id: 22 };
      }
      throw new Error(`Unexpected request: ${path}`);
    });
    const file = new File(["snapshot"], "benchmark.parquet", {
      type: "application/octet-stream",
    });

    await createDatasetWithVersion(7, {
      name: "Public benchmark",
      description: "",
      sourceType: "public_registry",
      sourceUri: "",
      sourceRevision: "a".repeat(40),
      sourceFormat: "parquet",
      license: "Apache-2.0",
      file,
      stableKeyField: "",
      groupKeyField: "",
      registryDatasetId: "owner/benchmark",
      registryConfigName: "default",
    });

    const upload = mocks.request.mock.calls[1] as [string, RequestInit];
    expect(upload[0]).toBe(
      "/projects/7/datasets/21/versions/public-registry-snapshot",
    );
    const form = upload[1].body as FormData;
    expect(form.get("file")).toBe(file);
    expect(form.get("registry_dataset_id")).toBe("owner/benchmark");
    expect(form.get("exact_revision")).toBe("a".repeat(40));
    expect(form.get("config_name")).toBe("default");
    expect(form.get("license_identifier")).toBe("Apache-2.0");
  });

  it("materializes targeted selection before creating an annotation round", async () => {
    mocks.request.mockImplementation(async (path: string) => {
      if (path === "/selection-runs") return { id: 61 };
      if (path === "/projects/7/selection-runs/61/materialize") return { id: 62 };
      if (path === "/rounds") return { id: 71 };
      if (path === "/rounds/71/transition?project_id=7") {
        return { id: 71, status: "open" };
      }
      throw new Error(`Unexpected request: ${path}`);
    });

    await createRound(7, {
      creationIntentId: crypto.randomUUID(),
      name: "False-negative review",
      datasetVersionId: 22,
      taskVersionId: 12,
      cycleId: 5,
      splitMapId: 41,
      guidelineRevisionId: 9,
      feedbackSetVersionId: 73,
      assistancePolicy: "reveal_after_first_pass",
      reannotationMode: "targeted_subset",
      selectionStrategy: "random",
      selectionLimit: 25,
      annotatorUserIds: [7],
      openToAllAnnotators: false,
      reason: "Review model misses",
    });

    expect(mocks.request.mock.calls.map(([path]) => path)).toEqual([
      "/selection-runs",
      "/projects/7/selection-runs/61/materialize",
      "/rounds",
      "/rounds/71/transition?project_id=7",
    ]);
    expect(bodyOf(mocks.request.mock.calls[0])).toMatchObject({
      split_map_id: 41,
      feedback_set_version_id: 73,
      strategy: "random",
      parameters: { limit: 25 },
    });
    expect(bodyOf(mocks.request.mock.calls[2])).toMatchObject({
      selection_set_version_id: 62,
      feedback_set_version_id: 73,
      guideline_revision_id: 9,
      assistance_policy: "reveal_after_first_pass",
      annotator_user_ids: [7],
      open_to_all_annotators: false,
    });
    expect(bodyOf(mocks.request.mock.calls[3])).toEqual({ status: "open" });
  });

  it("lets the server assign a fresh selection seed for each targeted round", async () => {
    mocks.request.mockImplementation(async (path: string) => {
      if (path === "/selection-runs") return { id: 61 };
      if (path === "/projects/7/selection-runs/61/materialize") return { id: 62 };
      if (path === "/rounds") return { id: 71 };
      if (path === "/rounds/71/transition?project_id=7") {
        return { id: 71, status: "open" };
      }
      throw new Error(`Unexpected request: ${path}`);
    });

    for (let index = 0; index < 2; index += 1) {
      await createRound(7, {
        creationIntentId: crypto.randomUUID(),
        name: `Random round ${index + 1}`,
        datasetVersionId: 22,
        taskVersionId: 12,
        cycleId: null,
        splitMapId: 41,
        guidelineRevisionId: null,
        feedbackSetVersionId: null,
        assistancePolicy: "reveal_after_first_pass",
        reannotationMode: "targeted_subset",
        selectionStrategy: "random",
        selectionLimit: 25,
        annotatorUserIds: [7],
        openToAllAnnotators: false,
        reason: "Expand the annotation pool",
      });
    }

    const selectionRequests = mocks.request.mock.calls.filter(
      ([path]) => path === "/selection-runs",
    );
    expect(selectionRequests).toHaveLength(2);
    for (const call of selectionRequests) {
      expect(bodyOf(call)).not.toHaveProperty("seed");
    }
  });

  it("reuses a materialized selection after round creation fails", async () => {
    let roundCalls = 0;
    mocks.request.mockImplementation(async (path: string) => {
      if (path === "/selection-runs") return { id: 61 };
      if (path === "/projects/7/selection-runs/61/materialize") return { id: 62 };
      if (path === "/rounds") {
        if (++roundCalls === 1) throw new Error("Round service unavailable");
        return { id: 71 };
      }
      if (path === "/rounds/71/transition?project_id=7") return { id: 71, status: "open" };
      throw new Error(`Unexpected request: ${path}`);
    });
    const draft = {
      creationIntentId: crypto.randomUUID(), name: "Retry round", datasetVersionId: 22, taskVersionId: 12, cycleId: null,
      splitMapId: 41, guidelineRevisionId: null, feedbackSetVersionId: null,
      assistancePolicy: "blind", reannotationMode: "targeted_subset", selectionStrategy: "random",
      selectionLimit: 25, annotatorUserIds: [7], openToAllAnnotators: false, reason: "",
    } satisfies RoundDraft;
    const progress: RoundCreationProgress = { selectionRunId: null, selectionSetVersionId: null, roundId: null };
    await expect(createRound(7, draft, undefined, progress)).rejects.toThrow("Round service unavailable");
    await createRound(7, draft, undefined, progress);
    expect(mocks.request.mock.calls.filter(([path]) => path === "/selection-runs")).toHaveLength(1);
    expect(mocks.request.mock.calls.filter(([path]) => path.includes("/materialize"))).toHaveLength(1);
    expect(mocks.request.mock.calls.filter(([path]) => path === "/rounds")).toHaveLength(2);
  });

  it("retries a lost round creation response with the same request key", async () => {
    let roundCalls = 0;
    mocks.request.mockImplementation(async (path: string) => {
      if (path === "/rounds") {
        if (++roundCalls === 1) throw new Error("Creation response lost");
        return { id: 71, status: "draft" };
      }
      if (path === "/rounds/71/transition?project_id=7") return { id: 71, status: "open" };
      throw new Error(`Unexpected request: ${path}`);
    });
    const draft = {
      creationIntentId: crypto.randomUUID(), name: "Lost response", datasetVersionId: 22, taskVersionId: 12, cycleId: null,
      splitMapId: null, guidelineRevisionId: null, feedbackSetVersionId: null,
      assistancePolicy: "blind", reannotationMode: "full_dataset", selectionStrategy: "all",
      selectionLimit: 25, annotatorUserIds: [7], openToAllAnnotators: false, reason: "",
    } satisfies RoundDraft;
    const progress: RoundCreationProgress = { selectionRunId: null, selectionSetVersionId: null, roundId: null };
    await expect(createRound(7, draft, undefined, progress)).rejects.toThrow("Creation response lost");
    expect(progress.roundId).toBeNull();
    await expect(createRound(7, draft, undefined, progress)).resolves.toMatchObject({ id: 71, status: "open" });
    const creations = mocks.request.mock.calls.filter(([path]) => path === "/rounds");
    expect(creations).toHaveLength(2);
    for (const call of creations) expect(bodyOf(call)).toMatchObject({ request_key: draft.creationIntentId });
  });

  it("accepts a replayed creation whose round is already open", async () => {
    mocks.request.mockResolvedValue({ id: 71, status: "open" });
    await expect(createRound(7, {
      creationIntentId: crypto.randomUUID(), name: "Already opened", datasetVersionId: 22, taskVersionId: 12, cycleId: null,
      splitMapId: null, guidelineRevisionId: null, feedbackSetVersionId: null,
      assistancePolicy: "blind", reannotationMode: "full_dataset", selectionStrategy: "all",
      selectionLimit: 25, annotatorUserIds: [7], openToAllAnnotators: false, reason: "",
    })).resolves.toMatchObject({ id: 71, status: "open" });
    expect(mocks.request).toHaveBeenCalledOnce();
  });

  it.each(["closed", "cancelled"])("requires a new form when replayed creation is %s", async (status) => {
    mocks.request.mockResolvedValue({ id: 71, status });
    await expect(createRound(7, {
      creationIntentId: crypto.randomUUID(), name: "Terminal round", datasetVersionId: 22, taskVersionId: 12, cycleId: null,
      splitMapId: null, guidelineRevisionId: null, feedbackSetVersionId: null,
      assistancePolicy: "blind", reannotationMode: "full_dataset", selectionStrategy: "all",
      selectionLimit: 25, annotatorUserIds: [7], openToAllAnnotators: false, reason: "",
    })).rejects.toThrow("Open a new round form");
    expect(mocks.request).toHaveBeenCalledOnce();
  });

  it("createRoundFromSelectionSet sends request_key, notifies onCreated before transition, and refuses terminal replays", async () => {
    const onCreated = vi.fn();
    mocks.request.mockImplementation(async (path: string) => {
      if (path === "/rounds") return { id: 81, status: "draft" };
      if (path === "/rounds/81/transition?project_id=7") {
        throw new Error("Transition failed");
      }
      throw new Error(`Unexpected request: ${path}`);
    });

    await expect(
      createRoundFromSelectionSet(7, {
        name: "Selection round",
        datasetVersionId: 22,
        taskVersionId: 31,
        selectionSetVersionId: 501,
        assistancePolicy: "blind",
        requestKey: "selection-set-7-501",
        onCreated,
      }),
    ).rejects.toThrow("Transition failed");

    expect(bodyOf(mocks.request.mock.calls[0])).toMatchObject({
      request_key: "selection-set-7-501",
      selection_set_version_id: 501,
    });
    expect(onCreated).toHaveBeenCalledWith({ id: 81, status: "draft" });

    mocks.request.mockReset();
    mocks.request.mockResolvedValueOnce({ id: 81, status: "cancelled" });
    await expect(
      createRoundFromSelectionSet(7, {
        name: "Selection round",
        datasetVersionId: 22,
        taskVersionId: 31,
        selectionSetVersionId: 501,
        assistancePolicy: "blind",
        requestKey: "selection-set-7-501",
      }),
    ).rejects.toThrow(/closed or cancelled/i);
    expect(mocks.request).toHaveBeenCalledOnce();
  });

  it("validates configuration and pins recipe, model, runtime, and storage at launch", async () => {
    const descriptor: TrainingRecipeDescriptor = {
      schema_version: "training-recipe-descriptor-v1",
      key: "tfidf_logreg",
      version: "1.0.0",
      label: "TF-IDF logistic regression",
      description: "Linear baseline",
      model_family: "conventional_ml",
      architecture_family: "linear_classifier",
      parameterization: "full",
      supported_task_kinds: ["classification"],
      trainer_key: "sklearn_tfidf_logreg",
      implementation_status: "implemented",
      environment: {
        runtime_class: "classical-cpu",
        packages: ["scikit-learn"],
        devices: ["cpu"],
        minimum_memory_gb: 4,
        requires_verified_environment: true,
        setup_hint: "Use verified CPU.",
      },
      config_schema: {},
      artifact_formats: ["joblib"],
    };
    const data: PlatformProjectData = {
      ...EMPTY_PLATFORM_PROJECT_DATA,
      recipes: [descriptor],
    };
    vi.spyOn(crypto, "randomUUID").mockReturnValue(
      "00000000-0000-4000-8000-000000000000",
    );
    mocks.request.mockImplementation(async (path: string) => {
      if (path.includes("/validate-configuration")) {
        return {
          valid: true,
          normalized_config: { max_features: 1000 },
          errors: [],
        };
      }
      if (path === "/training-recipes/trusted/tfidf_logreg?project_id=7") {
        return { id: 122 };
      }
      if (path === "/models?project_id=7") return [];
      if (path === "/models") return { id: 81 };
      if (path === "/training-runs") return { id: 151 };
      throw new Error(`Unexpected request: ${path}`);
    });

    await launchTrainingRun(
      7,
      {
        modelName: "Relevance baseline",
        taskVersionId: 12,
        trainingDatasetVersionId: 51,
        recipeKey: "tfidf_logreg",
        recipeVersionId: null,
        environmentId: 131,
        storagePolicyId: 141,
        seed: 73,
        config: { max_features: 999 },
        evaluationPlan: { splits: ["test"] },
      },
      data,
      { key: crypto.randomUUID(), modelId: null, recipeVersionId: null },
    );

    expect(mocks.request.mock.calls.map(([path]) => path)).toEqual([
      "/training/recipes/tfidf_logreg/validate-configuration",
      "/training-recipes/trusted/tfidf_logreg?project_id=7",
      "/models?project_id=7",
      "/models",
      "/training-runs",
    ]);
    expect(bodyOf(mocks.request.mock.calls[4])).toMatchObject({
      project_id: 7,
      registered_model_id: 81,
      recipe_version_id: 122,
      environment_id: 131,
      storage_policy_id: 141,
      config: { max_features: 1000 },
      evaluation_plan: { splits: ["test"] },
      idempotency_key: "00000000-0000-4000-8000-000000000000",
    });
  });
  it.each(["model", "run"])("retries an ambiguous %s response with the same model and idempotency key", async (lostResponse) => {
    const descriptor: TrainingRecipeDescriptor = {
      schema_version: "training-recipe-descriptor-v1",
      key: "tfidf_logreg",
      version: "1.0.0",
      label: "TF-IDF logistic regression",
      description: "Linear baseline",
      model_family: "conventional_ml",
      architecture_family: "linear_classifier",
      parameterization: "full",
      supported_task_kinds: ["classification"],
      trainer_key: "sklearn_tfidf_logreg",
      implementation_status: "implemented",
      environment: {
        runtime_class: "classical-cpu",
        packages: ["scikit-learn"],
        devices: ["cpu"],
        minimum_memory_gb: 4,
        requires_verified_environment: true,
        setup_hint: "Use verified CPU.",
      },
      config_schema: {},
      artifact_formats: ["joblib"],
    };
    const data: PlatformProjectData = {
      ...EMPTY_PLATFORM_PROJECT_DATA,
      recipes: [descriptor],
    };
    vi.spyOn(crypto, "randomUUID").mockReturnValue(
      "00000000-0000-4000-8000-000000000000",
    );
    let modelCreated = false;
    let launchCount = 0;
    mocks.request.mockImplementation(async (path: string) => {
      if (path.includes("/validate-configuration")) {
        return {
          valid: true,
          normalized_config: { max_features: 1000 },
          errors: [],
        };
      }
      if (path === "/training-recipes/trusted/tfidf_logreg?project_id=7") {
        return { id: 122 };
      }
      if (path === "/models?project_id=7") return modelCreated ? [{ id: 81, project_id: 7, name: "Relevance baseline" }] : [{ id: 999, project_id: 8, name: "Relevance baseline" }];
      if (path === "/models") {
        if (modelCreated) throw new Error("Model already exists");
        modelCreated = true;
        if (lostResponse === "model") throw new Error("Response lost");
        return { id: 81, project_id: 7, name: "Relevance baseline" };
      }
      if (path === "/training-runs") {
        if (++launchCount === 1 && lostResponse === "run") throw new Error("Response lost");
        return { id: 151 };
      }
      throw new Error(`Unexpected request: ${path}`);
    });

    const attempt = { key: "unchanged-draft", modelId: null, recipeVersionId: null };
    const launch = () => launchTrainingRun(
      7,
      {
        modelName: "Relevance baseline",
        taskVersionId: 12,
        trainingDatasetVersionId: 51,
        recipeKey: "tfidf_logreg",
        recipeVersionId: null,
        environmentId: 131,
        storagePolicyId: 141,
        seed: 73,
        config: { max_features: 999 },
        evaluationPlan: { splits: ["test"] },
      },
      data,
      attempt,
    );
    await expect(launch()).rejects.toThrow("Response lost");
    await expect(launch()).resolves.toMatchObject({ id: 151 });
    const runs = mocks.request.mock.calls.filter(([path]) => path === "/training-runs");
    expect(runs).toHaveLength(lostResponse === "run" ? 2 : 1);
    if (lostResponse === "run") expect(bodyOf(runs[0])).toEqual(bodyOf(runs[1]));
    expect(bodyOf(runs[0])).toMatchObject({ registered_model_id: 81, idempotency_key: "unchanged-draft" });
    expect(mocks.request.mock.calls.filter(([path]) => path === "/models")).toHaveLength(1);
  });
});

it("sends assisted annotation and its feedback disposition in one request", async () => {
  mocks.request.mockResolvedValue({ id: 501 });
  await addRoundDecision(7, { roundItemId: 410, output: "Relevant", supersedesDecisionId: null, decisionKind: "annotation", isInitialCheckpoint: false, rationale: "", feedbackDecision: { exposureId: 701, decision: "accepted" } });
  expect(mocks.request).toHaveBeenCalledTimes(1);
  expect(mocks.request).toHaveBeenCalledWith("/rounds/decisions", expect.objectContaining({ method: "POST", body: JSON.stringify({ project_id: 7, round_item_id: 410, supersedes_decision_id: null, output: "Relevant", decision_kind: "annotation", is_initial_checkpoint: false, rationale: null, feedback_decision: { exposure_id: 701, decision: "accepted" } }) }));
});

describe("workspace fallback cursor pagination and collection scoping", () => {
  const projectA = {
    id: 7,
    name: "Project A",
    description: null,
    annotation_schema: { labels: {} },
    annotation_validation_mode: "strict" as const,
    tasks: [],
    settings: {},
    workspace_id: 5,
  };
  const projectB = { ...projectA, id: 8, name: "Project B" };

  it("paginates fallback training runs with cursor/limit, scopes by projectId, and populates base_model", async () => {
    mocks.listBaseModels.mockResolvedValue([
      {
        id: 161,
        project_id: 7,
        display_name: "BioBERT",
        provider: "huggingface",
        source_model_id: "dmis-lab/biobert-v1.1",
        exact_revision: "rev-1",
      },
    ]);
    mocks.request.mockImplementation(async (path: string) => {
      if (path.startsWith("/workspaces/5/training-runs?")) throw { status: 404 };
      if (path === "/projects/7/modules") {
        return { project_id: 7, selected: ["data", "train", "models"], effective: ["data", "train", "models"], workspace_capabilities: ["training"] };
      }
      if (path === "/projects/8/modules") {
        throw new Error("Should not load Project B when filtering by projectId=7");
      }
      if (path === "/training-runs?project_id=7") {
        return [
          {
            id: 101,
            project_id: 7,
            registered_model_id: 81,
            task_version_id: 12,
            training_dataset_version_id: 51,
            recipe_version_id: 122,
            environment_id: 131,
            storage_policy_id: 141,
            idempotency_key: "k-101",
            status: "running",
            seed: 42,
            config: { base_model_asset_id: 161 },
            evaluation_plan: {},
            output_model_version_id: null,
          },
          {
            id: 102,
            project_id: 7,
            registered_model_id: 81,
            task_version_id: 12,
            training_dataset_version_id: 51,
            recipe_version_id: 122,
            environment_id: 131,
            storage_policy_id: 141,
            idempotency_key: "k-102",
            status: "queued",
            seed: 42,
            config: {},
            evaluation_plan: {},
            output_model_version_id: null,
          },
          {
            id: 103,
            project_id: 7,
            registered_model_id: 81,
            task_version_id: 12,
            training_dataset_version_id: 51,
            recipe_version_id: 122,
            environment_id: 131,
            storage_policy_id: 141,
            idempotency_key: "k-103",
            status: "succeeded",
            seed: 42,
            config: {},
            evaluation_plan: {},
            output_model_version_id: null,
          },
        ];
      }
      if (path === "/tasks?project_id=7") return [{ id: 11, project_id: 7, key: "rel", name: "Relevance" }];
      if (path === "/tasks/versions?project_id=7&task_definition_id=11") return [{ id: 12, project_id: 7, task_definition_id: 11, version_number: 1, task_kind: "classification" }];
      if (path === "/models?project_id=7") return [{ id: 81, project_id: 7, name: "Classifier" }];
      if (path === "/datasets/training-versions?project_id=7") return [{ id: 51, project_id: 7, name: "Training v1", dataset_version_id: 22 }];
      if (path === "/training/recipes") return [{ key: "hf_cls", model_family: "deep_learning", trainer_key: "huggingface_sequence_classifier", parameterization: "full" }];
      if (path === "/training-recipes?project_id=7") return [{ id: 121, project_id: 7, key: "hf_cls", name: "HF Classifier" }];
      if (path === "/training-recipes/versions?project_id=7&training_recipe_id=121") return [{ id: 122, project_id: 7, training_recipe_id: 121 }];
      if (path === "/environments?project_id=7") return [{ id: 131, project_id: 7, name: "CPU" }];
      if (path === "/storage/policies?project_id=7") return [{ id: 141, project_id: 7, name: "MinIO" }];
      throw new Error(`Unexpected request: ${path}`);
    });

    const page1 = await listWorkspaceTrainingRuns(5, { projectId: 7, limit: 2 }, [projectA, projectB]);
    expect(page1.items.map((item) => item.id)).toEqual([103, 102]);
    expect(page1.next_cursor).toBe(102);

    const page2 = await listWorkspaceTrainingRuns(5, { projectId: 7, cursor: page1.next_cursor ?? undefined, limit: 2 }, [projectA, projectB]);
    expect(page2.items.map((item) => item.id)).toEqual([101]);
    expect(page2.next_cursor).toBeNull();
    expect(page2.items[0]?.base_model).toMatchObject({
      asset_id: 161,
      source_model_id: "dmis-lab/biobert-v1.1",
      exact_revision: "rev-1",
    });
    expect(page2.items[0]?.framework).toBe("transformers");

    const found = await findWorkspaceTrainingRun(5, 101, [projectA]);
    expect(found?.id).toBe(101);

    const manyRuns = Array.from({ length: 101 }, (_, index) => ({
      id: index + 1,
      project_id: 7,
      registered_model_id: 81,
      task_version_id: 12,
      training_dataset_version_id: 51,
      recipe_version_id: 122,
      environment_id: 131,
      storage_policy_id: 141,
      idempotency_key: `k-${index + 1}`,
      status: "succeeded",
      seed: 42,
      config: {},
      evaluation_plan: {},
      output_model_version_id: null,
    }));
    const prevImpl = mocks.request.getMockImplementation()!;
    mocks.request.mockImplementation(async (path: string) =>
      path === "/training-runs?project_id=7" ? manyRuns : prevImpl(path),
    );
    expect((await findWorkspaceTrainingRun(5, 1, [projectA]))?.id).toBe(1);
  });

  it("paginates fallback models with cursor/limit and scopes by projectId", async () => {
    const modelsList = [
      { id: 11, project_id: 7, name: "Model 11", lifecycle_status: "active" },
      { id: 12, project_id: 7, name: "Model 12", lifecycle_status: "active" },
      { id: 13, project_id: 7, name: "Model 13", lifecycle_status: "active" },
    ];
    mocks.request.mockImplementation(async (path: string) => {
      if (path.startsWith("/workspaces/5/models?")) throw { status: 404 };
      if (path === "/projects/7/modules") {
        return { project_id: 7, selected: ["data", "models"], effective: ["data", "models"], workspace_capabilities: ["inference"] };
      }
      if (path === "/projects/8/modules") {
        throw new Error("Should not load Project B when filtering by projectId=7");
      }
      if (path === "/models?project_id=7") {
        return modelsList;
      }
      return [];
    });

    const page1 = await listWorkspaceModels(5, { projectId: 7, limit: 2 }, [projectA, projectB]);
    expect(page1.items.map((item) => item.id)).toEqual([13, 12]);
    expect(page1.next_cursor).toBe(12);

    const page2 = await listWorkspaceModels(5, { projectId: 7, cursor: page1.next_cursor ?? undefined, limit: 2 }, [projectA, projectB]);
    expect(page2.items.map((item) => item.id)).toEqual([11]);
    expect(page2.next_cursor).toBeNull();

    const manyModels = Array.from({ length: 101 }, (_, index) => ({
      id: index + 1,
      project_id: 7,
      name: `Model ${index + 1}`,
      lifecycle_status: "active",
    }));
    const prevModelsImpl = mocks.request.getMockImplementation()!;
    mocks.request.mockImplementation(async (path: string) =>
      path === "/models?project_id=7" ? manyModels : prevModelsImpl(path),
    );
    const found = await findWorkspaceModel(5, 1, [projectA]);
    expect(found?.id).toBe(1);
  });

  it("paginates fallback training contexts with projectId, cursor, and limit", async () => {
    mocks.request.mockImplementation(async (path: string) => {
      if (path.startsWith("/workspaces/5/training-contexts?")) throw { status: 404 };
      if (path === "/projects/7/modules" || path === "/projects/8/modules") {
        const id = path.includes("/7/") ? 7 : 8;
        return { project_id: id, selected: ["data", "train", "models"], effective: ["data", "train", "models"], workspace_capabilities: ["training"] };
      }
      return [];
    });

    const page1 = await listWorkspaceTrainingContexts(5, [projectA, projectB], { limit: 1 });
    expect(page1.items.map((item) => item.project_id)).toEqual([8]);
    expect(page1.next_cursor).toBe(8);

    const page2 = await listWorkspaceTrainingContexts(5, [projectA, projectB], { cursor: page1.next_cursor ?? undefined, limit: 1 });
    expect(page2.items.map((item) => item.project_id)).toEqual([7]);
    expect(page2.next_cursor).toBeNull();

    const filtered = await listWorkspaceTrainingContexts(5, [projectA, projectB], { projectId: 7, limit: 50 });
    expect(filtered.items.map((item) => item.project_id)).toEqual([7]);
    expect(filtered.next_cursor).toBeNull();
  });

  it("declares concept_linking and structured_record payload fields in input_schema.properties so round work-items preserve candidates and tables", () => {
    const conceptPayload = defaultTaskVersionPayload(7, 11, "concept_linking");
    const conceptInput = conceptPayload.input_schema as {
      type: string;
      required?: string[];
      properties: Record<string, unknown>;
      additionalProperties?: boolean;
    };
    expect(conceptInput.type).toBe("object");
    expect(conceptInput.required).toBeUndefined();
    expect(conceptInput.additionalProperties).toBe(true);
    expect(Object.keys(conceptInput.properties)).toEqual(
      expect.arrayContaining(["text", "mention", "context", "candidates"]),
    );

    const structuredPayload = defaultTaskVersionPayload(7, 11, "structured_record");
    const structuredInput = structuredPayload.input_schema as {
      type: string;
      required?: string[];
      properties: Record<string, unknown>;
      additionalProperties?: boolean;
    };
    expect(structuredInput.type).toBe("object");
    expect(structuredInput.required).toBeUndefined();
    expect(structuredInput.additionalProperties).toBe(true);
    expect(Object.keys(structuredInput.properties)).toEqual(
      expect.arrayContaining(["text", "passage", "table", "tables", "candidates"]),
    );
  });
});
