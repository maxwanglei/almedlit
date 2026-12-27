import { formatTaskKind } from "@/lib/taskPresentation";
import {
  listBaseModels,
  listWorkspaceMembers,
  request,
} from "@/api/client";
import type { Project, WorkspaceRole } from "@/types/api";

import type { TrainingLaunchDraft } from "./TrainingScreen";
import { createPaperEntityTaskVersionPayload } from "./paperTaskContracts";
import type {
  AcquisitionDescriptors,
  AnnotationRound,
  AnnotationDecision,
  AssistancePolicy,
  CertificateEvaluatePayload,
  CertificateEvaluation,
  Dataset,
  DatasetItem,
  DatasetVersion,
  ExecutionEnvironment,
  FeedbackReveal,
  FeedbackRun,
  FeedbackSetVersion,
  Guideline,
  GuidelineRevision,
  LabelSetVersion,
  LearningCycle,
  ModelEvaluation,
  ModelVersion,
  PlatformProjectData,
  ProjectModule,
  ProjectModules,
  RegisteredModel,
  ReviewOrigin,
  RoundWorkContext,
  RoundWorkItemIdentity,
  RoundWorkRound,
  RoundSubmission,
  SelectionRun,
  SelectionRunCreatePayload,
  SelectionSet,
  SplitMap,
  StoragePolicy,
  TaskDefinition,
  TaskKind,
  TaskVersion,
  TrainingDatasetVersion,
  TrainingRecipe,
  TrainingRecipeDescriptor,
  TrainingRecipeVersion,
  TrainingRun,
  WorkspaceModel,
  WorkspacePage,
  WorkspaceTrainingContext,
  WorkspaceTrainingFilters,
  WorkspaceTrainingRun,
  WorkspaceTrainingRunPage,
} from "./types";

export type PlatformLoadScope =
  | "overview"
  | "data"
  | "tasks"
  | "rounds"
  | "learning"
  | "quality"
  | "activity"
  | "settings"
  | "inference"
  | "train"
  | "models";

type PlatformCollection =
  | "baseModels"
  | "cycles"
  | "datasetVersions"
  | "datasets"
  | "feedbackRuns"
  | "feedbackSets"
  | "guidelineRevisions"
  | "guidelines"
  | "labelSets"
  | "members"
  | "modelEvaluations"
  | "modelVersions"
  | "models"
  | "projectRecipes"
  | "recipeVersions"
  | "recipes"
  | "rounds"
  | "splitMaps"
  | "storagePolicies"
  | "taskVersions"
  | "tasks"
  | "trainingDatasets"
  | "trainingRuns"
  | "environments";

async function requestRoundPages<T>(path: string): Promise<T[]> {
  const items = await request<T[]>(path);
  let page = items;
  while (page.length === 100) {
    const separator = path.includes("?") ? "&" : "?";
    page = await request<T[]>(`${path}${separator}offset=${items.length}`);
    items.push(...page);
  }
  return items;
}

function collectionPlan(
  scope: PlatformLoadScope,
  effectiveModules: ProjectModule[],
  effectiveRoles: readonly WorkspaceRole[],
): Set<PlatformCollection> {
  const plan = new Set<PlatformCollection>();
  const enabled = new Set(effectiveModules);
  const add = (...collections: PlatformCollection[]): void => {
    collections.forEach((collection) => plan.add(collection));
  };

  if (scope === "overview") {
    if (enabled.has("data")) {
      add("datasets", "datasetVersions", "labelSets", "splitMaps");
    }
    if (enabled.has("annotate")) add("rounds", "tasks", "taskVersions");
    if (enabled.has("models")) {
      add("models", "modelVersions");
      if (enabled.has("data")) add("tasks", "taskVersions");
    }
    if (enabled.has("train")) add("trainingRuns", "trainingDatasets");
    return plan;
  }

  if (scope === "data" && enabled.has("data")) {
    add(
      "tasks",
      "taskVersions",
      "datasets",
      "datasetVersions",
      "labelSets",
      "splitMaps",
    );
    if (enabled.has("annotate")) add("rounds", "members");
    if (enabled.has("train")) add("trainingDatasets");
    return plan;
  }

  if (scope === "inference" && enabled.has("data") && enabled.has("models")) {
    add("datasets", "datasetVersions", "tasks", "taskVersions", "models", "modelVersions");
    return plan;
  }

  if (scope === "tasks" && enabled.has("data")) {
    add("tasks", "taskVersions", "datasets", "datasetVersions");
    if (enabled.has("annotate")) add("rounds");
    return plan;
  }

  if (scope === "rounds" && enabled.has("annotate")) {
    add(
      "tasks",
      "taskVersions",
      "datasets",
      "datasetVersions",
      "rounds",
      "members",
    );
    if (
      (effectiveRoles.includes("manager") || effectiveRoles.includes("admin")) &&
      (enabled.has("guidelines") || enabled.has("activity"))
    ) {
      add("guidelines", "guidelineRevisions");
    }
    if (enabled.has("learning")) {
      add("cycles", "splitMaps", "feedbackRuns", "feedbackSets");
    }
    if (enabled.has("learning") && enabled.has("models")) {
      add("models", "modelVersions");
    }
    return plan;
  }

  if (scope === "learning" && enabled.has("learning")) {
    if (enabled.has("data")) {
      add("tasks", "taskVersions", "datasets", "datasetVersions", "splitMaps");
    }
    if (enabled.has("annotate")) {
      add("rounds", "members");
    }
    add("cycles", "feedbackRuns", "feedbackSets");
    if (enabled.has("models")) {
      add("models", "modelVersions");
    }
    return plan;
  }

  if (scope === "quality" && enabled.has("annotate")) {
    add("tasks", "taskVersions", "rounds", "datasets", "datasetVersions");
    if (enabled.has("guidelines") || enabled.has("activity")) add("guidelines", "guidelineRevisions");
    return plan;
  }

  if (scope === "train" && enabled.has("train")) {
    add(
      "tasks",
      "taskVersions",
      "trainingDatasets",
      "models",
      "trainingRuns",
      "recipes",
      "baseModels",
      "projectRecipes",
      "recipeVersions",
      "environments",
      "storagePolicies",
    );
    return plan;
  }

  if (scope === "models" && enabled.has("models")) {
    if (enabled.has("data")) add("tasks", "taskVersions", "trainingDatasets");
    add(
      "models",
      "modelVersions",
      "modelEvaluations",
    );
    return plan;
  }

  if (scope === "activity" && enabled.has("activity")) {
    add(
      "rounds",
      "trainingRuns",
      "modelEvaluations",
    );
    return plan;
  }

  if (scope === "settings") {
    if (enabled.has("data")) {
      add("datasets");
    }
    if (enabled.has("annotate")) {
      add("tasks", "taskVersions", "rounds");
    }
    if (enabled.has("train")) {
      add("environments", "storagePolicies");
    }
    return plan;
  }

  return plan;
}

function projectQuery(projectId: number): string {
  return `project_id=${encodeURIComponent(projectId)}`;
}

function post<T>(path: string, payload: unknown): Promise<T> {
  return request<T>(path, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function updateProjectModules(
  projectId: number,
  selected: ProjectModule[],
): Promise<ProjectModules> {
  return request<ProjectModules>(`/projects/${projectId}/modules`, {
    method: "PATCH",
    body: JSON.stringify({ selected }),
  });
}

export interface ExecutionEnvironmentDraft {
  name: string;
  environmentClass: string;
  imageDigest: string;
  packageManifest: Record<string, unknown>;
  hardwareConstraints: Record<string, unknown>;
}

export function createExecutionEnvironment(
  projectId: number,
  draft: ExecutionEnvironmentDraft,
): Promise<ExecutionEnvironment> {
  return post<ExecutionEnvironment>("/environments", {
    project_id: projectId,
    name: draft.name.trim(),
    environment_class: draft.environmentClass,
    image_digest: draft.imageDigest.trim(),
    package_manifest: draft.packageManifest,
    hardware_constraints: draft.hardwareConstraints,
  });
}

export function verifyExecutionEnvironment(
  projectId: number,
  environmentId: number,
  status: "available" | "unavailable",
  verificationReport: Record<string, unknown>,
): Promise<ExecutionEnvironment> {
  return post<ExecutionEnvironment>(
    `/environments/${environmentId}/verification?${projectQuery(projectId)}`,
    {
      status,
      verification_report: verificationReport,
    },
  );
}

export interface StoragePolicyDraft {
  name: string;
  backend: "minio" | "local";
  artifactPrefix: string;
  retentionClass: "indefinite" | "resume_14d";
  encryption: Record<string, unknown>;
  cachePolicy: Record<string, unknown>;
  isDefault: boolean;
}

export function createStoragePolicy(
  projectId: number,
  draft: StoragePolicyDraft,
): Promise<StoragePolicy> {
  return post<StoragePolicy>("/storage/policies", {
    project_id: projectId,
    name: draft.name.trim(),
    backend: draft.backend,
    artifact_prefix: draft.artifactPrefix.trim(),
    retention_class: draft.retentionClass,
    encryption: draft.encryption,
    cache_policy: draft.cachePolicy,
    is_default: draft.isDefault,
  });
}

async function loadOptionalCollection<T>(loader: () => Promise<T[]>): Promise<T[]> {
  try {
    return await loader();
  } catch {
    return [];
  }
}

async function loadChildCollections<T>(
  parents: Array<{ id: number }>,
  path: (id: number) => string,
  { optional = false }: { optional?: boolean } = {},
): Promise<T[]> {
  const collections = await Promise.all(
    parents.map((parent) => {
      const loader = () => request<T[]>(path(parent.id));
      return optional ? loadOptionalCollection(loader) : loader();
    }),
  );
  return collections.flat();
}

export async function loadPlatformProject(
  projectId: number,
  scope: PlatformLoadScope,
  workspaceId?: number,
  effectiveRoles: readonly WorkspaceRole[] = [],
): Promise<PlatformProjectData> {
  const query = projectQuery(projectId);
  const projectModules = await request<ProjectModules>(
    `/projects/${projectId}/modules`,
  );
  const plan = collectionPlan(scope, projectModules.effective, effectiveRoles);
  const loadWhen = <T>(
    collection: PlatformCollection,
    loader: () => Promise<T[]>,
  ): Promise<T[]> => plan.has(collection) ? loader() : Promise.resolve([]);
  const [
    taskDefinitions,
    datasets,
    cycles,
    rounds,
    feedbackRuns,
    feedbackSets,
    models,
    guidelines,
    trainingRuns,
    recipes,
    baseModels,
    projectRecipes,
    environments,
    storagePolicies,
    trainingDatasets,
    splitMaps,
  ] = await Promise.all([
    loadWhen("tasks", () => request<TaskDefinition[]>(`/tasks?${query}`)),
    loadWhen("datasets", () => request<Dataset[]>(`/datasets?${query}`)),
    loadWhen("cycles", () =>
      request<LearningCycle[]>(`/cycles?${query}`),
    ),
    loadWhen("rounds", () =>
      requestRoundPages<AnnotationRound>(`/rounds?${query}`),
    ),
    loadWhen("feedbackRuns", () =>
      request<FeedbackRun[]>(`/feedback-runs?${query}`),
    ),
    loadWhen("feedbackSets", () =>
      request<FeedbackSetVersion[]>(`/feedback-runs/sets?${query}`),
    ),
    loadWhen("models", () =>
      request<RegisteredModel[]>(`/models?${query}`),
    ),
    // Guidelines are optional round metadata; failures must not discard core resources.
    loadWhen("guidelines", () =>
      loadOptionalCollection(() =>
        request<Guideline[]>(`/workflow-guidelines?${query}`),
      ),
    ),
    loadWhen("trainingRuns", () =>
      request<TrainingRun[]>(`/training-runs?${query}`),
    ),
    loadWhen("recipes", () =>
      request<TrainingRecipeDescriptor[]>("/training/recipes"),
    ),
    loadWhen("baseModels", () =>
      listBaseModels(projectId, { readiness: "ready" }),
    ),
    loadWhen("projectRecipes", () =>
      request<TrainingRecipe[]>(`/training-recipes?${query}`),
    ),
    loadWhen("environments", () =>
      request<ExecutionEnvironment[]>(`/environments?${query}`),
    ),
    loadWhen("storagePolicies", () =>
      request<StoragePolicy[]>(`/storage/policies?${query}`),
    ),
    loadWhen("trainingDatasets", () =>
      request<TrainingDatasetVersion[]>(`/datasets/training-versions?${query}`),
    ),
    loadWhen("splitMaps", () =>
      request<SplitMap[]>(`/datasets/split-maps?${query}`),
    ),
  ]);

  const [taskVersions, datasetVersions, modelVersions, guidelineRevisions, recipeVersions] =
    await Promise.all([
      loadChildCollections<TaskVersion>(
        plan.has("taskVersions") ? taskDefinitions : [],
        (id) => `/tasks/versions?${query}&task_definition_id=${id}`,
      ),
      loadChildCollections<DatasetVersion>(
        plan.has("datasetVersions") ? datasets : [],
        (id) => `/datasets/versions?${query}&dataset_id=${id}`,
      ),
      loadChildCollections<ModelVersion>(
        plan.has("modelVersions") ? models : [],
        (id) => `/models/versions?${query}&registered_model_id=${id}`,
      ),
      loadChildCollections<GuidelineRevision>(
        plan.has("guidelineRevisions") ? guidelines : [],
        (id) => `/workflow-guidelines/revisions?${query}&guideline_id=${id}`,
        { optional: true },
      ),
      loadChildCollections<TrainingRecipeVersion>(
        plan.has("recipeVersions") ? projectRecipes : [],
        (id) => `/training-recipes/versions?${query}&training_recipe_id=${id}`,
      ),
    ]);

  const labelSets = await loadChildCollections<LabelSetVersion>(
    plan.has("labelSets") ? datasetVersions : [],
    (id) => `/datasets/label-sets?${query}&dataset_version_id=${id}`,
  );
  const modelEvaluations = plan.has("modelEvaluations")
    ? modelVersions.length
      ? await loadChildCollections<ModelEvaluation>(
          modelVersions,
          (id) => {
            const version = modelVersions.find((item) => item.id === id);
            return `/models/${version?.registered_model_id ?? 0}/versions/${id}/evaluations?${query}`;
          },
        )
      : await loadChildCollections<ModelEvaluation>(
          trainingRuns,
          (id) => `/training-runs/${id}/evaluations?${query}`,
        )
    : [];
  const workspaceMembers = workspaceId && plan.has("members")
    ? await listWorkspaceMembers(workspaceId)
    : [];

  return {
    workspaceMembers,
    projectModules,
    taskDefinitions,
    taskVersions,
    datasets,
    datasetVersions,
    labelSets,
    splitMaps,
    trainingDatasets,
    cycles,
    rounds,
    feedbackRuns,
    feedbackSets,
    models,
    modelVersions,
    modelEvaluations,
    guidelines,
    guidelineRevisions,
    trainingRuns,
    recipes,
    baseModels,
    projectRecipes,
    recipeVersions,
    environments,
    storagePolicies,
  };
}

function workspaceFilterQuery(
  filters: WorkspaceTrainingFilters = {},
): string {
  const query = new URLSearchParams();
  if (filters.projectId !== undefined) {
    query.set("project_id", String(filters.projectId));
  }
  if (filters.status) query.set("status", filters.status);
  if (filters.creatorUserId !== undefined) {
    query.set("creator_user_id", String(filters.creatorUserId));
  }
  if (filters.taskVersionId !== undefined) {
    query.set("task_version_id", String(filters.taskVersionId));
  }
  if (filters.family) query.set("family", filters.family);
  if (filters.cursor !== undefined) query.set("cursor", String(filters.cursor));
  query.set("limit", String(filters.limit ?? 50));
  return query.toString();
}

function unsupportedWorkspaceAggregate(error: unknown): boolean {
  if (!error || typeof error !== "object" || !("status" in error)) {
    return false;
  }
  const status = Number((error as { status: unknown }).status);
  return status === 404 || status === 405 || status === 501;
}

async function workspaceProjects(
  workspaceId: number,
  supplied: Project[] | undefined,
): Promise<Project[]> {
  if (supplied) return supplied;
  return request<Project[]>(
    `/projects?workspace_id=${encodeURIComponent(workspaceId)}`,
  );
}

async function fallbackTrainingProjects(
  workspaceId: number,
  supplied: Project[] | undefined,
  scope: "train" | "models" = "train",
  projectId?: number,
): Promise<Array<{ project: Project; data: PlatformProjectData }>> {
  const projects = (await workspaceProjects(workspaceId, supplied)).filter(
    (project) => projectId === undefined || project.id === projectId,
  );
  const results = await Promise.all(
    projects.map(async (project) => {
      const modules = await request<ProjectModules>(
        `/projects/${project.id}/modules`,
      );
      if (!modules.effective.includes(scope)) return null;
      return {
        project,
        data: await loadPlatformProject(project.id, scope, workspaceId),
      };
    }),
  );
  return results.filter(
    (
      result,
    ): result is { project: Project; data: PlatformProjectData } =>
      result !== null,
  );
}

function paginateCursor<T>(
  items: T[],
  getId: (item: T) => number,
  filters: Pick<WorkspaceTrainingFilters, "cursor" | "limit">,
): WorkspacePage<T> {
  const sorted = [...items].sort((left, right) => getId(right) - getId(left));
  const afterCursor =
    filters.cursor !== undefined
      ? sorted.filter((item) => getId(item) < filters.cursor!)
      : sorted;
  const limit = Math.min(Math.max(filters.limit ?? 50, 1), 100);
  const pageItems = afterCursor.slice(0, limit);
  const nextCursor =
    afterCursor.length > limit && pageItems.length > 0
      ? getId(pageItems[pageItems.length - 1])
      : null;
  return {
    items: pageItems,
    next_cursor: nextCursor,
  };
}

function taskLabel(
  data: PlatformProjectData,
  taskVersionId: number,
): { name: string; kind: TaskKind } {
  const version = data.taskVersions.find((item) => item.id === taskVersionId);
  const definition = version
    ? data.taskDefinitions.find(
        (item) => item.id === version.task_definition_id,
      )
    : undefined;
  return {
    name:
      definition?.name ??
      (version ? formatTaskKind(version.task_kind, version.annotation_ui?.preset) : undefined) ??
      `Task version ${taskVersionId}`,
    kind: version?.task_kind ?? "classification",
  };
}

function fallbackEvaluation(
  data: PlatformProjectData,
  modelVersionId: number | null,
  trainingRunId?: number,
): ModelEvaluation | undefined {
  return [...data.modelEvaluations]
    .filter(
      (item) =>
        (modelVersionId !== null && item.model_version_id === modelVersionId) ||
        (trainingRunId !== undefined &&
          item.training_run_id === trainingRunId),
    )
    .sort((left, right) => right.id - left.id)[0];
}

export async function listWorkspaceTrainingContexts(
  workspaceId: number,
  projects?: Project[],
  filters: Pick<WorkspaceTrainingFilters, "projectId" | "cursor" | "limit"> = {},
): Promise<WorkspacePage<WorkspaceTrainingContext>> {
  try {
    return await request<WorkspacePage<WorkspaceTrainingContext>>(
      `/workspaces/${workspaceId}/training-contexts?${workspaceFilterQuery(filters)}`,
    );
  } catch (error) {
    if (!unsupportedWorkspaceAggregate(error)) throw error;
  }
  const contexts = await fallbackTrainingProjects(
    workspaceId,
    projects,
    "train",
    filters.projectId,
  );
  const items: WorkspaceTrainingContext[] = contexts.map(({ project, data }) => ({
    project_id: project.id,
    project_name: project.name,
    project_description: project.description,
    training_only:
      data.projectModules.effective.includes("train") &&
      !data.projectModules.effective.includes("annotate"),
    effective_modules: data.projectModules.effective,
    task_version_count: data.taskVersions.length,
    training_dataset_version_count: data.trainingDatasets.length,
    environment_count: data.environments.length,
    available_environment_count: data.environments.filter(
      (item) => item.status === "available",
    ).length,
    storage_policy_count: data.storagePolicies.length,
  }));
  return paginateCursor(items, (item) => item.project_id, filters);
}

function fallbackRunFramework(trainerKey: string | undefined): string {
  if (!trainerKey) return "Pending";
  if (trainerKey.startsWith("sklearn")) return "scikit-learn";
  if (trainerKey.startsWith("huggingface")) return "transformers";
  return trainerKey.replace(/_/g, " ");
}

function fallbackRunBaseModel(
  data: PlatformProjectData,
  run: TrainingRun,
  outputVersion: ModelVersion | undefined,
): Record<string, unknown> {
  if (outputVersion?.base_model && Object.keys(outputVersion.base_model).length > 0) {
    return outputVersion.base_model;
  }
  const assetId = run.config?.base_model_asset_id;
  if (typeof assetId !== "number" || !Number.isInteger(assetId)) {
    return outputVersion?.base_model ?? {};
  }
  const asset = data.baseModels.find((item) => item.id === assetId);
  if (!asset) {
    return { asset_id: assetId };
  }
  return {
    asset_id: asset.id,
    display_name: asset.display_name,
    provider: asset.provider,
    source_model_id: asset.source_model_id,
    source_identity: `${asset.provider} / ${asset.source_model_id}`,
    exact_revision: asset.exact_revision,
  };
}

function fallbackTrainingRun(
  project: Project,
  data: PlatformProjectData,
  run: TrainingRun,
): WorkspaceTrainingRun {
  const model = data.models.find(
    (item) => item.id === run.registered_model_id,
  );
  const outputVersion = run.output_model_version_id
    ? data.modelVersions.find(
        (item) => item.id === run.output_model_version_id,
      )
    : undefined;
  const recipeVersion = data.recipeVersions.find(
    (item) => item.id === run.recipe_version_id,
  );
  const recipe = data.projectRecipes.find(
    (item) => item.id === recipeVersion?.training_recipe_id,
  );
  const descriptor = data.recipes.find(
    (item) => item.key === recipe?.key,
  );
  const trainingDataset = data.trainingDatasets.find(
    (item) => item.id === run.training_dataset_version_id,
  );
  const datasetVersion = trainingDataset
    ? data.datasetVersions.find(
        (item) => item.id === trainingDataset.dataset_version_id,
      )
    : undefined;
  const task = taskLabel(data, run.task_version_id);
  const evaluation = fallbackEvaluation(
    data,
    run.output_model_version_id,
    run.id,
  );
  return {
    ...run,
    project_name: project.name,
    project_description: project.description,
    model_name: model?.name ?? `Model ${run.registered_model_id}`,
    family: outputVersion?.family ?? descriptor?.model_family ?? "pending",
    framework:
      outputVersion?.framework ??
      fallbackRunFramework(descriptor?.trainer_key),
    base_model: fallbackRunBaseModel(data, run, outputVersion),
    training_method:
      outputVersion?.training_method ?? descriptor?.parameterization ?? "pending",
    task_name: task.name,
    task_kind: task.kind,
    training_dataset_name:
      trainingDataset?.name ??
      `Training dataset ${run.training_dataset_version_id}`,
    dataset_version_number: datasetVersion?.version_number ?? null,
    recipe_name: descriptor?.label ?? recipe?.name ?? `Recipe ${run.recipe_version_id}`,
    runtime_name:
      data.environments.find((item) => item.id === run.environment_id)?.name ??
      `Environment ${run.environment_id}`,
    storage_policy_name:
      data.storagePolicies.find(
        (item) => item.id === run.storage_policy_id,
      )?.name ?? `Storage policy ${run.storage_policy_id}`,
    evaluation_status: evaluation?.status ?? null,
    evaluation_split: evaluation?.split_name ?? null,
    evaluation_metrics: evaluation?.metrics ?? {},
    creator_username: null,
    creator_display_name: null,
  };
}

export async function listWorkspaceTrainingRuns(
  workspaceId: number,
  filters: WorkspaceTrainingFilters = {},
  projects?: Project[],
): Promise<WorkspaceTrainingRunPage> {
  try {
    const page = await request<Partial<WorkspaceTrainingRunPage> & {
      items: WorkspaceTrainingRun[];
      next_cursor: number | null;
    }>(
      `/workspaces/${workspaceId}/training-runs?${workspaceFilterQuery(filters)}`,
    );
    return {
      items: page.items,
      next_cursor: page.next_cursor,
    };
  } catch (error) {
    if (!unsupportedWorkspaceAggregate(error)) throw error;
  }
  const projectData = await fallbackTrainingProjects(
    workspaceId,
    projects,
    "train",
    filters.projectId,
  );
  const items = projectData
    .flatMap(({ project, data }) =>
      data.trainingRuns.map((run) =>
        fallbackTrainingRun(project, data, run),
      ),
    )
    .filter(
      (run) =>
        (filters.projectId === undefined ||
          run.project_id === filters.projectId) &&
        (!filters.status || run.status === filters.status) &&
        (filters.creatorUserId === undefined ||
          run.created_by_user_id === filters.creatorUserId) &&
        (filters.taskVersionId === undefined ||
          run.task_version_id === filters.taskVersionId) &&
        (!filters.family || run.family === filters.family),
    );
  return paginateCursor(items, (run) => run.id, filters);
}

function fallbackWorkspaceModel(
  project: Project,
  data: PlatformProjectData,
  model: RegisteredModel,
): WorkspaceModel {
  const latestVersion =
    data.modelVersions
      .filter((item) => item.registered_model_id === model.id)
      .sort(
        (left, right) => right.version_number - left.version_number,
      )[0] ?? null;
  const task = latestVersion
    ? taskLabel(data, latestVersion.task_version_id)
    : null;
  const trainingDataset = latestVersion?.training_dataset_version_id
    ? data.trainingDatasets.find(
        (item) => item.id === latestVersion.training_dataset_version_id,
      )
    : undefined;
  const evaluation = latestVersion
    ? fallbackEvaluation(data, latestVersion.id)
    : undefined;
  return {
    ...model,
    project_name: project.name,
    project_description: project.description,
    latest_version: latestVersion,
    task_name: task?.name ?? null,
    task_kind: task?.kind ?? null,
    training_dataset_name: trainingDataset?.name ?? null,
    evaluation_status: evaluation?.status ?? null,
    evaluation_split: evaluation?.split_name ?? null,
    evaluation_metrics: evaluation?.metrics ?? {},
    creator_username: null,
    creator_display_name: null,
  };
}

export async function listWorkspaceModels(
  workspaceId: number,
  filters: WorkspaceTrainingFilters = {},
  projects?: Project[],
): Promise<WorkspacePage<WorkspaceModel>> {
  try {
    return await request<WorkspacePage<WorkspaceModel>>(
      `/workspaces/${workspaceId}/models?${workspaceFilterQuery(filters)}`,
    );
  } catch (error) {
    if (!unsupportedWorkspaceAggregate(error)) throw error;
  }
  const projectData = await fallbackTrainingProjects(
    workspaceId,
    projects,
    "models",
    filters.projectId,
  );
  const items = projectData
    .flatMap(({ project, data }) =>
      data.models.map((model) =>
        fallbackWorkspaceModel(project, data, model),
      ),
    )
    .filter(
      (model) =>
        (filters.projectId === undefined ||
          model.project_id === filters.projectId) &&
        (!filters.status || model.lifecycle_status === filters.status) &&
        (filters.creatorUserId === undefined ||
          model.created_by_user_id === filters.creatorUserId) &&
        (filters.taskVersionId === undefined ||
          model.latest_version?.task_version_id === filters.taskVersionId) &&
        (!filters.family ||
          model.latest_version?.family === filters.family),
    );
  return paginateCursor(items, (model) => model.id, filters);
}

export async function findWorkspaceTrainingRun(
  workspaceId: number,
  runId: number,
  projects?: Project[],
): Promise<WorkspaceTrainingRun | null> {
  let cursor: number | undefined;
  do {
    const page = await listWorkspaceTrainingRuns(
      workspaceId,
      { cursor, limit: 100 },
      projects,
    );
    const match = page.items.find((item) => item.id === runId);
    if (match) return match;
    cursor = page.next_cursor ?? undefined;
  } while (cursor !== undefined);
  return null;
}

export async function findWorkspaceModel(
  workspaceId: number,
  modelId: number,
  projects?: Project[],
): Promise<WorkspaceModel | null> {
  let cursor: number | undefined;
  do {
    const page = await listWorkspaceModels(
      workspaceId,
      { cursor, limit: 100 },
      projects,
    );
    const match = page.items.find((item) => item.id === modelId);
    if (match) return match;
    cursor = page.next_cursor ?? undefined;
  } while (cursor !== undefined);
  return null;
}

export async function createTrainingOnlyProject(
  workspaceId: number,
  name: string,
  description: string,
): Promise<Project> {
  return post<Project>("/projects", {
    name: name.trim(),
    description: description.trim() || null,
    annotation_schema: { labels: {} },
    annotation_validation_mode: "strict",
    tasks: [],
    settings: {
      modules: ["data", "train", "models", "activity"],
      project_purpose: "training_only",
    },
    workspace_id: workspaceId,
  });
}

export function cancelTrainingRun(
  projectId: number,
  trainingRunId: number,
): Promise<TrainingRun> {
  return post<TrainingRun>(
    `/training-runs/${trainingRunId}/transition?${projectQuery(projectId)}`,
    { status: "cancelled" },
  );
}

export interface DatasetDraft {
  name: string;
  description: string;
  sourceType: Dataset["source_type"];
  sourceUri: string;
  sourceRevision: string;
  sourceFormat: "csv" | "jsonl" | "parquet" | "project_corpus" | "other";
  license: string;
  file: File | null;
  stableKeyField: string;
  groupKeyField: string;
  registryDatasetId: string;
  registryConfigName: string;
  documentIds?: number[];
  purposes?: Dataset["purposes"];
}

export function validateDatasetDraft(draft: DatasetDraft): void {
  const name = draft.name.trim();
  if (!name) throw new Error("Enter a dataset name.");
  if ([...name].length > 255) throw new Error("Dataset names must be 255 characters or fewer.");

  if (draft.sourceType === "project_corpus") {
    if (draft.documentIds && (
      draft.documentIds.length === 0 ||
      draft.documentIds.some((id) => !Number.isInteger(id) || id <= 0)
    )) throw new Error("Select at least one valid project document.");
    return;
  }

  if (draft.sourceType === "upload" || draft.sourceType === "public_registry") {
    if (!draft.file) {
      throw new Error(draft.sourceType === "upload"
        ? "Choose a CSV, JSONL, or Parquet file."
        : "Choose an exported snapshot of the pinned public dataset.");
    }
    if (draft.file.size === 0) throw new Error("Choose a dataset file that is not empty.");
    if (draft.file.size > 25 * 1024 * 1024) throw new Error("Dataset files must be 25 MB or smaller.");
    if ([...draft.stableKeyField.trim()].length > 255) throw new Error("Stable ID fields must be 255 characters or fewer.");
    if ([...draft.groupKeyField.trim()].length > 255) throw new Error("Group ID fields must be 255 characters or fewer.");

    if (draft.sourceType === "upload") {
      if (!["csv", "jsonl", "parquet", "other"].includes(draft.sourceFormat)) {
        throw new Error("Dataset uploads must be CSV, JSONL, or Parquet.");
      }
      if (draft.sourceFormat === "other" && !/\.(csv|jsonl|ndjson|parquet)$/i.test(draft.file.name)) {
        throw new Error("Choose a CSV, JSONL, or Parquet file, or select its format explicitly.");
      }
      return;
    }

    if (!["csv", "jsonl", "parquet"].includes(draft.sourceFormat)) {
      throw new Error("Public dataset snapshots must be CSV, JSONL, or Parquet.");
    }
    const registryId = draft.registryDatasetId.trim();
    if (registryId.length > 255 || !/^[A-Za-z0-9][A-Za-z0-9_.-]*(?:\/[A-Za-z0-9][A-Za-z0-9_.-]*)?$/.test(registryId)) {
      throw new Error("Enter a valid Hugging Face dataset ID, such as owner/dataset.");
    }
    if (!/^[0-9a-fA-F]{40}$/.test(draft.sourceRevision.trim())) {
      throw new Error("Public datasets require an exact 40-character hexadecimal commit revision.");
    }
    const configuration = draft.registryConfigName.trim();
    if (configuration && (configuration.length > 255 || !/^[A-Za-z0-9][A-Za-z0-9_.-]*$/.test(configuration))) {
      throw new Error("Enter a valid dataset configuration of at most 255 letters, numbers, periods, underscores, or hyphens.");
    }
    if ([...draft.license.trim()].length > 255) throw new Error("License identifiers must be 255 characters or fewer.");
    return;
  }

  const revision = draft.sourceRevision.trim();
  if (!revision) throw new Error("Enter an exact dataset revision.");
  if ([...revision].length > 255) throw new Error("Dataset revisions must be 255 characters or fewer.");
  if ([...draft.sourceUri.trim()].length > 1024) throw new Error("Dataset source URIs must be 1024 characters or fewer.");
}

export async function createDatasetWithVersion(
  projectId: number,
  draft: DatasetDraft,
  onDefinitionCreated?: (dataset: Dataset) => void,
  existingDefinitionId?: number | null,
): Promise<DatasetVersion> {
  validateDatasetDraft(draft);
  let datasetId = existingDefinitionId;
  if (!datasetId) {
    const dataset = await post<Dataset>("/datasets", {
      project_id: projectId,
      name: draft.name.trim(),
      description: draft.description.trim() || null,
      source_type: draft.sourceType,
      purposes: draft.purposes ?? [],
    });
    datasetId = dataset.id;
    onDefinitionCreated?.(dataset);
  }
  if (draft.sourceType === "project_corpus") {
    return post<DatasetVersion>(
      `/projects/${projectId}/datasets/${datasetId}/versions/project-corpus`,
      draft.documentIds ? { document_ids: draft.documentIds } : {},
    );
  }
  if (draft.sourceType === "upload") {
    if (!draft.file) throw new Error("Choose a CSV, JSONL, or Parquet file.");
    const form = new FormData();
    form.set("file", draft.file);
    form.set("source_format", draft.sourceFormat === "other" ? "auto" : draft.sourceFormat);
    if (draft.stableKeyField.trim()) form.set("stable_key_field", draft.stableKeyField.trim());
    if (draft.groupKeyField.trim()) form.set("group_key_field", draft.groupKeyField.trim());
    return request<DatasetVersion>(
      `/projects/${projectId}/datasets/${datasetId}/versions/upload`,
      { method: "POST", body: form },
    );
  }
  if (draft.sourceType === "public_registry") {
    if (!draft.file) {
      throw new Error("Choose an exported snapshot of the pinned public dataset.");
    }
    if (draft.sourceFormat === "other") {
      throw new Error("Public dataset snapshots must be CSV, JSONL, or Parquet.");
    }
    const form = new FormData();
    form.set("file", draft.file);
    form.set("registry_dataset_id", draft.registryDatasetId.trim());
    form.set("exact_revision", draft.sourceRevision.trim());
    form.set("source_format", draft.sourceFormat);
    if (draft.registryConfigName.trim()) {
      form.set("config_name", draft.registryConfigName.trim());
    }
    if (draft.license.trim()) {
      form.set("license_identifier", draft.license.trim());
    }
    if (draft.stableKeyField.trim()) {
      form.set("stable_key_field", draft.stableKeyField.trim());
    }
    if (draft.groupKeyField.trim()) {
      form.set("group_key_field", draft.groupKeyField.trim());
    }
    return request<DatasetVersion>(
      `/projects/${projectId}/datasets/${datasetId}/versions/public-registry-snapshot`,
      { method: "POST", body: form },
    );
  }
  return post<DatasetVersion>("/datasets/versions", {
    project_id: projectId,
    dataset_id: datasetId,
    source_uri: draft.sourceUri.trim() || null,
    source_revision: draft.sourceRevision.trim(),
    source_format: draft.sourceFormat,
    data_schema: {},
    provenance: {
      import_method: draft.sourceType,
      pinned: Boolean(draft.sourceRevision.trim()),
    },
    license_info: draft.license.trim() ? { identifier: draft.license.trim() } : {},
    items: [],
  });
}

export interface TaskDraft {
  key: string;
  name: string;
  description: string;
  taskKind: TaskKind;
  labelValues: string[];
  annotationMode?: "paper_entities";
}

export function validateTaskDraft(draft: TaskDraft): void {
  const name = draft.name.trim();
  if (!name) throw new Error("Enter a task name.");
  if ([...name].length > 255) throw new Error("Task names must be 255 characters or fewer.");
  const key = draft.key.trim();
  if (key.length > 120 || !/^[a-z0-9][a-z0-9_.-]*$/.test(key)) {
    throw new Error("Enter a task key of at most 120 lowercase letters, numbers, periods, underscores, or hyphens, starting with a letter or number.");
  }
  if (draft.annotationMode === "paper_entities") {
    createPaperEntityTaskVersionPayload(0, 0, draft.labelValues);
  }
}

export async function createTaskWithVersion(
  projectId: number,
  draft: TaskDraft,
  onDefinitionCreated?: (task: TaskDefinition) => void,
  existingDefinitionId?: number | null,
): Promise<TaskVersion> {
  validateTaskDraft(draft);
  const payload = draft.annotationMode === "paper_entities"
    ? createPaperEntityTaskVersionPayload(projectId, existingDefinitionId ?? 0, draft.labelValues)
    : defaultTaskVersionPayload(projectId, existingDefinitionId ?? 0, draft.taskKind);
  if (draft.annotationMode !== "paper_entities") {
    payload.label_rules = {
      values: draft.labelValues,
      closed_set: draft.labelValues.length > 0,
    };
    if (draft.labelValues.length && draft.taskKind === "classification") {
      payload.output_schema = { type: "string", enum: draft.labelValues };
    } else if (
      draft.labelValues.length &&
      draft.taskKind === "multilabel_classification"
    ) {
      payload.output_schema = {
        type: "array",
        items: { type: "string", enum: draft.labelValues },
        uniqueItems: true,
      };
    }
  }
  const task = existingDefinitionId ? { id: existingDefinitionId } : await post<TaskDefinition>("/tasks", {
    project_id: projectId,
    key: draft.key.trim(),
    name: draft.name.trim(),
    description: draft.description.trim() || null,
  });
  if (!existingDefinitionId) onDefinitionCreated?.(task as TaskDefinition);
  return post<TaskVersion>("/tasks/versions", { ...payload, task_definition_id: task.id });
}

export function getAnnotationRound(roundId: number): Promise<AnnotationRound> {
  return request<AnnotationRound>(`/rounds/${roundId}`);
}

export function getRoundWorkContext(
  roundId: number,
  workspaceId?: number,
): Promise<RoundWorkContext> {
  const query =
    workspaceId === undefined ? "" : `?workspace_id=${workspaceId}`;
  return request<RoundWorkContext>(`/rounds/${roundId}/work-context${query}`);
}

export function listWorkspaceRoundWorkContexts(
  workspaceId: number,
): Promise<RoundWorkContext[]> {
  return requestRoundPages<RoundWorkContext>(
    `/workspaces/${workspaceId}/my-work/rounds`,
  );
}

export interface RoundDraft {
  creationIntentId: string;
  name: string;
  datasetVersionId: number;
  taskVersionId: number;
  cycleId: number | null;
  splitMapId: number | null;
  guidelineRevisionId: number | null;
  feedbackSetVersionId: number | null;
  assistancePolicy: AnnotationRound["assistance_policy"];
  reannotationMode: AnnotationRound["reannotation_mode"];
  selectionStrategy:
    | "all"
    | "random"
    | "uncertainty"
    | "diversity"
    | "disagreement"
    | "error_based"
    | "hybrid_uncertainty_diversity";
  selectionLimit: number;
  annotatorUserIds: number[];
  openToAllAnnotators: boolean;
  reason: string;
}

export interface RoundCreationProgress {
  selectionRunId: number | null;
  selectionSetVersionId: number | null;
  roundId: number | null;
}

export async function createRound(
  projectId: number,
  draft: RoundDraft,
  onCreated?: (round: AnnotationRound) => void,
  progress: RoundCreationProgress = { selectionRunId: null, selectionSetVersionId: null, roundId: null },
): Promise<AnnotationRound> {
  let selectionSetVersionId: number | null = null;
  if (draft.reannotationMode === "targeted_subset") {
    if (draft.splitMapId === null) {
      throw new Error(
        "Select a governed train, validation, test, and pool split before selecting annotation items.",
      );
    }
    if (progress.selectionRunId === null) {
      const selectionRun = await post<{ id: number }>("/selection-runs", {
        project_id: projectId,
        dataset_version_id: draft.datasetVersionId,
        task_version_id: draft.taskVersionId,
        cycle_id: draft.cycleId,
        feedback_set_version_id: draft.feedbackSetVersionId,
        split_map_id: draft.splitMapId,
        strategy: draft.selectionStrategy,
        parameters: { limit: draft.selectionLimit },
        eligibility_filter: {},
      });
      progress.selectionRunId = selectionRun.id;
    }
    if (progress.selectionSetVersionId === null) {
      const selectionSet = await post<{ id: number }>(
        `/projects/${projectId}/selection-runs/${progress.selectionRunId}/materialize`,
        {},
      );
      progress.selectionSetVersionId = selectionSet.id;
    }
    selectionSetVersionId = progress.selectionSetVersionId;
  }
  const annotationRound = await post<AnnotationRound>("/rounds", {
    request_key: draft.creationIntentId,
    project_id: projectId,
    name: draft.name.trim(),
    dataset_version_id: draft.datasetVersionId,
    task_version_id: draft.taskVersionId,
    cycle_id: draft.cycleId,
    guideline_revision_id: draft.guidelineRevisionId,
    selection_set_version_id: selectionSetVersionId,
    feedback_set_version_id: draft.feedbackSetVersionId,
    assistance_policy: draft.assistancePolicy,
    reannotation_mode: draft.reannotationMode,
    annotator_user_ids: draft.annotatorUserIds,
    open_to_all_annotators: draft.openToAllAnnotators,
    reason: draft.reason.trim() || null,
  });
  progress.roundId = annotationRound.id;
  onCreated?.(annotationRound);
  if (annotationRound.status === "open") return annotationRound;
  if (annotationRound.status === "closed" || annotationRound.status === "cancelled") {
    throw new Error("This round creation attempt is already closed or cancelled. Open a new round form to create another round.");
  }
  return post<AnnotationRound>(
    `/rounds/${annotationRound.id}/transition?${projectQuery(projectId)}`,
    { status: "open" },
  );
}

export function getAcquisitionDescriptors(): Promise<AcquisitionDescriptors> {
  return request<AcquisitionDescriptors>("/acquisition/descriptors");
}

export function listSelectionRuns(projectId: number): Promise<SelectionRun[]> {
  return request<SelectionRun[]>(`/selection-runs?${projectQuery(projectId)}`);
}

export function createSelectionRun(
  payload: SelectionRunCreatePayload,
): Promise<SelectionRun> {
  return post<SelectionRun>("/selection-runs", {
    project_id: payload.project_id,
    dataset_version_id: payload.dataset_version_id,
    task_version_id: payload.task_version_id,
    cycle_id: payload.cycle_id ?? null,
    feedback_set_version_id: payload.feedback_set_version_id ?? null,
    split_map_id: payload.split_map_id ?? null,
    operating_mode: payload.operating_mode ?? "rapid_exploration",
    strategy: payload.strategy,
    parameters: payload.parameters ?? {},
    eligibility_filter: payload.eligibility_filter ?? {},
    ...(payload.seed !== undefined ? { seed: payload.seed } : {}),
  });
}

export function materializeSelectionRun(
  projectId: number,
  selectionRunId: number,
): Promise<SelectionSet> {
  return post<SelectionSet>(
    `/projects/${projectId}/selection-runs/${selectionRunId}/materialize`,
    {},
  );
}

export async function createRoundFromSelectionSet(
  projectId: number,
  payload: {
    name: string;
    datasetVersionId: number;
    taskVersionId: number;
    selectionSetVersionId: number;
    cycleId?: number | null;
    feedbackSetVersionId?: number | null;
    assistancePolicy: AssistancePolicy;
    annotatorUserIds?: number[];
    openToAllAnnotators?: boolean;
    reason?: string | null;
    requestKey?: string;
    onCreated?: (round: AnnotationRound) => void;
  },
): Promise<AnnotationRound> {
  const annotatorIds = payload.annotatorUserIds ?? [];
  const openToAll = payload.openToAllAnnotators ?? annotatorIds.length === 0;
  const round = await post<AnnotationRound>("/rounds", {
    ...(payload.requestKey ? { request_key: payload.requestKey } : {}),
    project_id: projectId,
    name: payload.name.trim(),
    dataset_version_id: payload.datasetVersionId,
    task_version_id: payload.taskVersionId,
    cycle_id: payload.cycleId ?? null,
    guideline_revision_id: null,
    selection_set_version_id: payload.selectionSetVersionId,
    feedback_set_version_id: payload.feedbackSetVersionId ?? null,
    assistance_policy: payload.assistancePolicy,
    reannotation_mode: "targeted_subset",
    annotator_user_ids: openToAll ? [] : annotatorIds,
    open_to_all_annotators: openToAll,
    reason: payload.reason?.trim() || null,
  });
  payload.onCreated?.(round);
  if (round.status === "open") return round;
  if (round.status === "closed" || round.status === "cancelled") {
    throw new Error(
      "This round creation attempt is already closed or cancelled. Materialize a new selection or retry with a fresh round.",
    );
  }
  return post<AnnotationRound>(
    `/rounds/${round.id}/transition?${projectQuery(projectId)}`,
    { status: "open" },
  );
}

export function evaluateProjectCertificates(
  projectId: number,
  payload: CertificateEvaluatePayload,
): Promise<CertificateEvaluation> {
  return post<CertificateEvaluation>(
    `/projects/${projectId}/certificates/evaluate`,
    payload,
  );
}

export interface FeedbackScoringDraft {
  datasetVersionId: number;
  taskVersionId: number;
  cycleId: number | null;
  modelVersionId: number;
}

export function createFeedbackRun(
  projectId: number,
  draft: FeedbackScoringDraft,
): Promise<FeedbackRun> {
  return post<FeedbackRun>("/feedback-runs", {
    project_id: projectId,
    dataset_version_id: draft.datasetVersionId,
    task_version_id: draft.taskVersionId,
    cycle_id: draft.cycleId,
    producer_type: "registered_model",
    model_version_id: draft.modelVersionId,
    configuration: {},
    data_egress_policy: {},
  });
}

export function materializeFeedbackRun(
  projectId: number,
  feedbackRunId: number,
): Promise<FeedbackRun> {
  return post<FeedbackRun>(
    `/projects/${projectId}/feedback-runs/${feedbackRunId}/materialize`,
    {},
  );
}

export function getFeedbackRun(
  projectId: number,
  feedbackRunId: number,
): Promise<FeedbackRun> {
  return request<FeedbackRun>(
    `/projects/${projectId}/feedback-runs/${feedbackRunId}`,
  );
}

export async function scoreFeedbackRun(
  projectId: number,
  draft: FeedbackScoringDraft,
): Promise<FeedbackRun> {
  const run = await createFeedbackRun(projectId, draft);
  return materializeFeedbackRun(projectId, run.id);
}

export interface RoundWorkData {
  roundItems: RoundWorkItemIdentity[];
  datasetItems: DatasetItem[];
  decisions: AnnotationDecision[];
  submissions: RoundSubmission[];
}

interface RoundWorkItem {
  round_item: RoundWorkItemIdentity;
  dataset_item: DatasetItem;
}

export async function loadRoundWork(
  projectId: number,
  round: RoundWorkRound,
): Promise<RoundWorkData> {
  const query = projectQuery(projectId);
  const [workItems, decisions, submissions] = await Promise.all([
    requestRoundPages<RoundWorkItem>(`/rounds/${round.id}/work-items?${query}`),
    requestRoundPages<AnnotationDecision>(`/rounds/${round.id}/decisions?${query}`),
    requestRoundPages<RoundSubmission>(`/rounds/${round.id}/submissions?${query}`),
  ]);
  return {
    roundItems: workItems.map((item) => item.round_item),
    datasetItems: workItems.map((item) => item.dataset_item),
    decisions,
    submissions,
  };
}

export function addRoundDecision(
  projectId: number,
  payload: {
    roundItemId: number;
    output: unknown;
    supersedesDecisionId: number | null;
    decisionKind: AnnotationDecision["decision_kind"];
    reviewOrigin?: ReviewOrigin;
    isInitialCheckpoint: boolean;
    activeReviewSeconds?: number;
    evidenceMarkingSeconds?: number;
    errorTags?: Record<string, unknown>;
    rationale: string;
    feedbackDecision?: {
      exposureId: number;
      decision: "accepted" | "modified" | "rejected" | "ignored";
    };
  },
): Promise<AnnotationDecision> {
  return post<AnnotationDecision>("/rounds/decisions", {
    project_id: projectId,
    round_item_id: payload.roundItemId,
    supersedes_decision_id: payload.supersedesDecisionId,
    output: payload.output,
    decision_kind: payload.decisionKind,
    ...(payload.reviewOrigin !== undefined
      ? { review_origin: payload.reviewOrigin }
      : {}),
    is_initial_checkpoint: payload.isInitialCheckpoint,
    ...(payload.activeReviewSeconds !== undefined
      ? { active_review_seconds: payload.activeReviewSeconds }
      : {}),
    ...(payload.evidenceMarkingSeconds !== undefined
      ? { evidence_marking_seconds: payload.evidenceMarkingSeconds }
      : {}),
    ...(payload.errorTags !== undefined && Object.keys(payload.errorTags).length > 0
      ? { error_tags: payload.errorTags }
      : {}),
    rationale: payload.rationale.trim() || null,
    ...(payload.feedbackDecision ? { feedback_decision: {
      exposure_id: payload.feedbackDecision.exposureId,
      decision: payload.feedbackDecision.decision,
    } } : {}),
  });
}

export function submitRoundDecisions(
  projectId: number,
  roundId: number,
  decisionIds: number[],
): Promise<RoundSubmission> {
  return post<RoundSubmission>("/rounds/submissions", {
    project_id: projectId,
    annotation_round_id: roundId,
    decision_ids: decisionIds,
  });
}

export function revealRoundFeedback(
  projectId: number,
  roundId: number,
  roundItemId: number,
): Promise<FeedbackReveal> {
  return post<FeedbackReveal>(
    `/rounds/${roundId}/items/${roundItemId}/feedback-reveal`,
    {
      project_id: projectId,
      candidate_key: "primary",
      context: { surface: "project_annotation_workbench" },
    },
  );
}

export function transitionRound(
  projectId: number,
  roundId: number,
  status: "open" | "closed" | "cancelled",
): Promise<AnnotationRound> {
  return post<AnnotationRound>(
    `/rounds/${roundId}/transition?${projectQuery(projectId)}`,
    { status },
  );
}

export function publishRoundLabelSet(
  projectId: number,
  roundId: number,
  payload: {
    name: string;
    sourceKind: "human" | "adjudicated";
    submissionIds: number[];
  },
): Promise<LabelSetVersion> {
  return post<LabelSetVersion>(`/rounds/${roundId}/label-sets`, {
    project_id: projectId,
    name: payload.name,
    source_kind: payload.sourceKind,
    submission_ids: payload.submissionIds,
    parent_version_id: null,
    composition_policy: "replace",
  });
}

async function ensureRecipeVersion(
  projectId: number,
  descriptor: TrainingRecipeDescriptor,
): Promise<TrainingRecipeVersion> {
  return post<TrainingRecipeVersion>(
    `/training-recipes/trusted/${encodeURIComponent(descriptor.key)}?${projectQuery(projectId)}`,
    {},
  );
}

export interface TrainingLaunchAttempt {
  key: string;
  modelId: number | null;
  recipeVersionId: number | null;
}

export async function launchTrainingRun(
  projectId: number,
  draft: TrainingLaunchDraft,
  data: PlatformProjectData,
  attempt: TrainingLaunchAttempt,
): Promise<TrainingRun> {
  const descriptor = data.recipes.find((item) => item.key === draft.recipeKey);
  if (!descriptor) throw new Error("The selected training recipe is no longer available.");
  const validation = await post<{
    valid: boolean;
    normalized_config: Record<string, unknown> | null;
    errors: string[];
  }>(`/training/recipes/${encodeURIComponent(draft.recipeKey)}/validate-configuration`, {
    config: draft.config,
  });
  if (!validation.valid) {
    throw new Error(validation.errors.join("; ") || "The recipe configuration is invalid.");
  }

  if (attempt.recipeVersionId === null) {
    attempt.recipeVersionId = (await ensureRecipeVersion(projectId, descriptor)).id;
  }
  if (attempt.modelId === null) {
    const matches = (item: RegisteredModel): boolean => item.project_id === projectId &&
      item.name.localeCompare(draft.modelName, undefined, { sensitivity: "accent" }) === 0;
    const models = data.models.some(matches)
      ? data.models
      : await request<RegisteredModel[]>(`/models?${projectQuery(projectId)}`);
    const model = models.find(matches) ?? await post<RegisteredModel>("/models", {
      project_id: projectId,
      name: draft.modelName,
      description: null,
    });
    attempt.modelId = model.id;
  }

  return post<TrainingRun>("/training-runs", {
    project_id: projectId,
    registered_model_id: attempt.modelId,
    task_version_id: draft.taskVersionId,
    training_dataset_version_id: draft.trainingDatasetVersionId,
    recipe_version_id: attempt.recipeVersionId,
    environment_id: draft.environmentId,
    storage_policy_id: draft.storagePolicyId,
    idempotency_key: attempt.key,
    parent_model_version_id: null,
    evaluation_plan: draft.evaluationPlan,
    config: validation.normalized_config ?? draft.config,
    seed: draft.seed,
  });
}

export function defaultTaskVersionPayload(
  projectId: number,
  taskDefinitionId: number,
  taskKind: TaskKind,
): Record<string, unknown> {
  const contracts: Record<TaskKind, {
    output_schema: Record<string, unknown>;
    metrics: string[];
    trainers: string[];
  }> = {
    regression: {
      output_schema: { type: "number" },
      metrics: ["mae", "rmse", "r2"],
      trainers: ["tfidf_linear_regression"],
    },
    classification: {
      output_schema: { type: "string" },
      metrics: ["macro_f1", "precision", "recall", "accuracy"],
      trainers: ["tfidf_logistic_regression", "transformer_sequence_classification"],
    },
    multilabel_classification: {
      output_schema: { type: "array", items: { type: "string" }, uniqueItems: true },
      metrics: ["micro_f1", "macro_f1", "precision", "recall"],
      trainers: ["tfidf_logistic_regression", "transformer_sequence_classification"],
    },
    token_labeling: {
      output_schema: {
        type: "array",
        items: { type: "string" },
      },
      metrics: ["entity_f1", "token_f1"],
      trainers: ["transformer_token_classification"],
    },
    span_extraction: {
      output_schema: {
        type: "object",
        required: ["start", "end"],
        properties: {
          start: { type: "integer", minimum: 0 },
          end: { type: "integer", minimum: 1 },
          label: { type: "string" },
        },
      },
      metrics: ["span_f1", "exact_match"],
      trainers: ["transformer_span_extraction"],
    },
    relation_extraction: {
      output_schema: {
        type: "array",
        items: {
          type: "object",
          required: ["head", "tail", "type"],
          properties: {
            head: { type: "string" },
            tail: { type: "string" },
            type: { type: "string" },
          },
        },
      },
      metrics: ["relation_f1", "precision", "recall"],
      trainers: [],
    },
    ranking: {
      output_schema: {
        type: "array",
        items: { type: "string" },
      },
      metrics: ["ndcg", "mrr", "map"],
      trainers: [],
    },
    generation: {
      output_schema: {
        type: "object",
        required: ["completion"],
        properties: { completion: { type: "string" } },
      },
      metrics: ["rouge_l", "bleu", "bertscore"],
      trainers: [
        "causal_lm_sft_full",
        "causal_lm_sft_lora",
        "causal_lm_sft_qlora",
        "seq2seq_lm_sft_full",
        "seq2seq_lm_sft_lora",
        "seq2seq_lm_sft_qlora",
      ],
    },
    instruction_tuning: {
      output_schema: {
        type: "object",
        required: ["completion"],
        properties: { completion: { type: "string" } },
      },
      metrics: ["validation_loss", "perplexity"],
      trainers: [
        "causal_lm_sft_full",
        "causal_lm_sft_lora",
        "causal_lm_sft_qlora",
        "seq2seq_lm_sft_full",
        "seq2seq_lm_sft_lora",
        "seq2seq_lm_sft_qlora",
      ],
    },
    structured_record: {
      output_schema: {
        type: "array",
        items: { type: "object" },
      },
      metrics: ["record_f1", "field_f1"],
      trainers: [],
    },
    concept_linking: {
      output_schema: {
        type: "object",
        required: ["concept_ids"],
        properties: {
          concept_ids: {
            type: "array",
            items: { type: "string" },
          },
          mapping_relation: {
            type: "string",
            enum: [
              "exact",
              "broader",
              "narrower",
              "unmapped_new_concept",
              "ambiguous",
            ],
          },
        },
      },
      metrics: ["accuracy", "top_k_recall"],
      trainers: [],
    },
  };
  const contract = contracts[taskKind];
  const inputSchema =
    taskKind === "token_labeling"
      ? {
          type: "object",
          required: ["tokens"],
          properties: {
            tokens: {
              type: "array",
              minItems: 1,
              items: { type: "string", minLength: 1 },
            },
          },
        }
      : taskKind === "generation" || taskKind === "instruction_tuning"
        ? {
            type: "object",
            required: ["prompt"],
            properties: { prompt: { type: "string", minLength: 1 } },
          }
        : taskKind === "concept_linking"
          ? {
              type: "object",
              properties: {
                text: { type: "string" },
                mention: { type: "string" },
                context: { type: "string" },
                candidates: {
                  type: "array",
                  items: { type: "object" },
                },
              },
              additionalProperties: true,
            }
          : taskKind === "structured_record"
            ? {
                type: "object",
                properties: {
                  text: { type: "string" },
                  passage: { type: "string" },
                  caption: { type: "string" },
                  title: { type: "string" },
                  table: { type: "object" },
                  tables: {
                    type: "array",
                    items: { type: "object" },
                  },
                  headers: { type: "array" },
                  rows: { type: "array" },
                  footnotes: { type: ["array", "string"] },
                  candidates: {
                    type: "array",
                    items: { type: "object" },
                  },
                },
                additionalProperties: true,
              }
            : {
                type: "object",
                required: ["text"],
                properties: { text: { type: "string", minLength: 1 } },
              };
  return {
    project_id: projectId,
    task_definition_id: taskDefinitionId,
    task_kind: taskKind,
    input_schema: inputSchema,
    output_schema: contract.output_schema,
    label_rules: {},
    annotation_ui: { preset: taskKind },
    metrics: contract.metrics,
    trainer_compatibility: contract.trainers,
  };
}
