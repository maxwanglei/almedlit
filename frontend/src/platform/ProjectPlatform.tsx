import { NativeSelect } from "@/components/NativeField";
import LoadingState from "@/components/LoadingState";
import { useEffect, type ReactNode } from "react";
import { Banner, Button } from "@/ui";

import { shouldHandleSpaClick } from "@/components/ModuleSwitcher";
import {
  canPerform,
  effectiveRoleLabel,
  type AccessSnapshot,
} from "@/navigation/AccessContext";
import { canAccessProjectSection } from "@/navigation/moduleNavigation";
import type {
  DocumentSummary,
  Project,
  ProjectProgress,
  ProjectTask,
  ProjectUpdate,
  TaskAssignment,
} from "@/types/api";

import ActivityScreen from "./ActivityScreen";
import AnnotateScreen from "./AnnotateScreen";
import DataScreen from "./DataScreen";
import EvidenceSetupPanel from "./EvidenceSetupPanel";
import SourceDatasetSetup from "./SourceDatasetSetup";
import InferenceScreen from "./InferenceScreen";
import LearningScreen from "./LearningScreen";
import {
  parseProjectPlatformRoute,
  PROJECT_ROUTE_REGISTRY,
  projectPlatformPath,
  projectSupportsSection,
  type ProjectPlatformTab,
} from "./navigation";
import OverviewScreen from "./OverviewScreen";
import QualityScreen from "./QualityScreen";
import SettingsScreen from "./SettingsScreen";
import type { Dataset, PlatformProjectData, ProjectModule } from "./types";

export type PlatformDialogKind =
  | "dataset"
  | "task"
  | "round"
  | "feedbackScore"
  | null;

interface ProjectPlatformProps {
  pathname: string;
  search?: string;
  project: Project;
  projects: Project[];
  documents: DocumentSummary[];
  assignments: TaskAssignment[];
  progress: ProjectProgress | null;
  data: PlatformProjectData;
  loading: boolean;
  refreshing?: boolean;
  busy: boolean;
  error: string | null;
  mutationError?: string | null;
  access: AccessSnapshot;
  currentUserId: number | null;
  dialog: PlatformDialogKind;
  onDialogChange: (
    dialog: PlatformDialogKind,
    options?: { feedbackSetId?: number | null },
  ) => void;
  onProjectSelect: (projectId: number, tab: ProjectPlatformTab) => void;
  onNavigate: (path: string, mode?: "push" | "replace") => void;
  onOpenRound: (roundId: number) => void;
  onUpdateProject: (payload: ProjectUpdate) => Promise<void>;
  onUpdateModules: (selected: ProjectModule[]) => Promise<void>;
  onRefresh: () => Promise<void>;
  onDocumentsImported?: () => Promise<unknown>;
  onEvidenceChanged?: () => Promise<unknown>;
  dialogContent?: ReactNode;
}

export default function ProjectPlatform({
  pathname,
  search = "",
  project,
  projects,
  documents,
  assignments,
  progress,
  data,
  loading,
  refreshing = false,
  busy,
  error,
  mutationError = null,
  access,
  currentUserId,
  dialog,
  onDialogChange,
  onProjectSelect,
  onNavigate,
  onOpenRound,
  onUpdateProject,
  onUpdateModules,
  onRefresh,
  onDocumentsImported,
  onEvidenceChanged = onRefresh,
  dialogContent,
}: ProjectPlatformProps): React.ReactElement {
  const route = parseProjectPlatformRoute(pathname);
  const params = new URLSearchParams(search);
  const sourceTab = params.get("tab") === "training" ? "training" : "source";
  const queryId = (key: string): number | null => { const value = Number(params.get(key)); return Number.isSafeInteger(value) && value > 0 ? value : null; };
  const requestedTab = route?.tab ?? "overview";
  const effectiveModules = new Set(data.projectModules.effective);
  const hasDataForCurrentProject = data.projectModules.project_id === project.id;
  const moduleConfigReady = hasDataForCurrentProject;
  const showInitialLoading = loading && !hasDataForCurrentProject;
  const showInitialError = !showInitialLoading && Boolean(error) && !hasDataForCurrentProject;
  const isRefreshing = refreshing || (loading && hasDataForCurrentProject);
  const visibleTabs = PROJECT_ROUTE_REGISTRY.filter(
    (item) =>
      canAccessProjectSection(access, item.id) &&
      (item.id !== "inference" || effectiveModules.has("data")) &&
      (item.backendModule === null || effectiveModules.has(item.backendModule)),
  );
  const canManageAnnotation = canAccessProjectSection(access, "tasks");
  const canInfer = canPerform(access, "inference:run") && effectiveModules.has("data") && effectiveModules.has("models");
  const canManageSources = canPerform(access, "projects:create");
  const openImport = (dataset?: Dataset): void => onNavigate(`/projects/${project.id}/data?tab=source&flow=import${dataset ? `&datasetId=${dataset.id}` : ""}`);
  const openDocumentTask = canPerform(access, "annotation:work") && effectiveModules.has("annotate")
    ? (task: ProjectTask): void => onNavigate(`/my-work?project=${project.id}&view=annotate&task=${task.id}&tool=${task.annotation_type === "evidence_block" ? "evidence" : "legacy"}`)
    : undefined;
  const setupTask = (taskVersionId: number): void => {
    const collections = data.datasets.filter((dataset) => dataset.source_type === "project_corpus");
    const versions = data.datasetVersions.filter((version) => collections.some((dataset) => dataset.id === version.dataset_id));
    const latest = collections.length === 1 ? [...versions].sort((a, b) => b.version_number - a.version_number)[0] : null;
    onNavigate(latest
      ? `/projects/${project.id}/data?tab=source&flow=import&datasetId=${latest.dataset_id}&datasetVersionId=${latest.id}&taskVersionId=${taskVersionId}`
      : `/projects/${project.id}/data?tab=source&taskVersionId=${taskVersionId}`);
  };
  const canScore =
    canPerform(access, "learning:score") &&
    effectiveModules.has("learning") &&
    effectiveModules.has("models");
  const tab =
    !moduleConfigReady ||
    visibleTabs.some((item) => item.id === requestedTab)
      ? requestedTab
      : "overview";

  useEffect(() => {
    if (
      !loading &&
      moduleConfigReady &&
      route &&
      route.tab !== tab
    ) {
      onNavigate(projectPlatformPath(project.id, tab), "replace");
    }
  }, [
    loading,
    moduleConfigReady,
    onNavigate,
    project.id,
    route,
    tab,
  ]);

  function navigateTab(nextTab: ProjectPlatformTab): void {
    onNavigate(projectPlatformPath(project.id, nextTab));
  }

  let content: React.ReactElement;
  switch (tab) {
    case "data": {
      const canImportFlow = sourceTab === "source" && params.get("flow") === "import" && canManageSources;
      const canAnnotateFromSource = canManageAnnotation && effectiveModules.has("annotate");
      content = (
        canImportFlow ? <SourceDatasetSetup key={`${project.id}:${currentUserId ?? "anon"}`} projectId={project.id} projectName={project.name} data={data} currentUserId={currentUserId}
          datasetId={queryId("datasetId")} datasetVersionId={queryId("datasetVersionId")} initialTaskVersionId={queryId("taskVersionId")} canAnnotate={canAnnotateFromSource} canInfer={canInfer}
          onRefresh={onRefresh} onImported={onDocumentsImported} onNavigate={onNavigate} /> : <>
          {sourceTab === "source" && canAnnotateFromSource && queryId("taskVersionId") ? <p role="status">Choose a source collection below for the selected annotation task.</p> : null}
          <DataScreen
          data={data}
          legacyDocumentCount={documents.length}
          onCreate={() => onDialogChange("dataset")}
          activeTab={sourceTab}
          onTabChange={(next) => onNavigate(`/projects/${project.id}/data?tab=${next}`)}
          onImport={canManageSources ? openImport : undefined}
          onAnnotate={canAnnotateFromSource ? (dataset, version) => onNavigate(`/projects/${project.id}/data?tab=source&flow=import&datasetId=${dataset.id}&datasetVersionId=${version.id}${queryId("taskVersionId") ? `&taskVersionId=${queryId("taskVersionId")}` : ""}`) : undefined}
          onPredict={canInfer ? (version) => onNavigate(`/projects/${project.id}/inference?datasetVersionId=${version.id}`) : undefined}
          onCreateTraining={effectiveModules.has("train") ? () => onNavigate(`/training/data?projectId=${project.id}&flow=prepare`) : undefined}
          onTrain={(version) => onNavigate(`/training/new?projectId=${project.id}&trainingDatasetVersionId=${version.id}`)}
          onNewTrainingVersion={(version) => onNavigate(`/training/data?projectId=${project.id}&flow=prepare&trainingDatasetId=${version.training_dataset_id}&trainingDatasetVersionId=${version.id}`)}
          onPrepareTraining={
            effectiveModules.has("train")
              ? (dataset: Dataset) =>
                  onNavigate(
                    `/training/data?projectId=${project.id}&flow=prepare&datasetId=${dataset.id}`,
                  )
              : undefined
          }
        /></>
      );
      break;
    }
    case "inference":
      content = <InferenceScreen projectId={project.id} data={data} currentUserId={currentUserId} canReview={canManageAnnotation && effectiveModules.has("annotate")} onOpenRound={onOpenRound} onNavigate={onNavigate} onRefresh={onRefresh} onImport={canManageSources ? () => openImport() : () => onDialogChange("dataset")} onOpenModels={canPerform(access, "models:read") ? () => onNavigate(`/models?projectId=${project.id}`) : undefined} />;
      break;
    case "tasks":
      content = (
        <>
        <AnnotateScreen
          view="tasks"
          projectTasks={project.tasks}
          onOpenDocumentTask={openDocumentTask}
          data={data}
          onCreateRound={(feedbackSetId) => {
            if (feedbackSetId) onNavigate(`/projects/${project.id}/rounds?feedbackSetId=${feedbackSetId}`);
            else if (params.has("feedbackSetId")) onNavigate(`/projects/${project.id}/rounds`);
            onDialogChange("round", { feedbackSetId: feedbackSetId ?? null });
          }}
          onCreateTask={() => onDialogChange("task")}
          onSetupTask={canManageAnnotation ? setupTask : undefined}
          onOpenRound={onOpenRound}
          currentUserId={currentUserId}
          canManage={canManageAnnotation}
          projectId={project.id}
          onCreateScore={() => onDialogChange("feedbackScore")}
          onRefresh={onRefresh}
        />
        {canManageAnnotation && effectiveModules.has("annotate") ? <EvidenceSetupPanel
          projectId={project.id} workspaceId={access.workspaceId} busy={busy}
          onChanged={onEvidenceChanged} onNavigate={onNavigate}
        /> : null}
        </>
      );
      break;
    case "rounds":
      content = (
        <AnnotateScreen
          view="rounds"
          data={data}
          onCreateRound={(feedbackSetId) => {
            if (feedbackSetId) onNavigate(`/projects/${project.id}/rounds?feedbackSetId=${feedbackSetId}`);
            else if (params.has("feedbackSetId")) onNavigate(`/projects/${project.id}/rounds`);
            onDialogChange("round", { feedbackSetId: feedbackSetId ?? null });
          }}
          onCreateTask={() => onDialogChange("task")}
          onOpenRound={onOpenRound}
          currentUserId={currentUserId}
          canManage={canManageAnnotation}
          canScore={canScore}
          projectId={project.id}
          onCreateScore={() => onDialogChange("feedbackScore")}
          onRefresh={onRefresh}
        />
      );
      break;
    case "learning":
      content = (
        <LearningScreen
          projectId={project.id}
          data={data}
          currentUserId={currentUserId}
          canManageRounds={canManageAnnotation && effectiveModules.has("annotate")}
          onOpenRound={onOpenRound}
          onRefresh={onRefresh}
        />
      );
      break;
    case "quality":
      content = (
        <QualityScreen
          data={data}
          progress={progress}
          projectId={project.id}
          documents={documents}
          assignments={assignments}
          allowSoloGold={access.isWorkspaceOwner}
          onSetupEvidence={() => onNavigate(`/projects/${project.id}/tasks#evidence-setup`)}
        />
      );
      break;
    case "activity":
      content = <ActivityScreen data={data} />;
      break;
    case "settings":
      content = (
        <SettingsScreen
          project={project}
          data={data}
          busy={busy}
          onUpdateProject={onUpdateProject}
          onUpdateModules={onUpdateModules}
        />
      );
      break;
    default:
      content = (
        <OverviewScreen
          data={data}
          capabilities={access.effectiveCapabilities.filter((capability) => access.blockedCapabilities[capability] === undefined)}
          projectTasks={project.tasks}
          onOpenDocumentTask={openDocumentTask}
          onSetupTask={canManageAnnotation ? setupTask : undefined}
          documents={documents}
          assignments={assignments}
          progress={progress}
          currentUserId={currentUserId}
          onOpenData={() => onNavigate(`/projects/${project.id}/data?tab=source`)}
          onImport={canManageSources && effectiveModules.has("data") ? () => openImport() : undefined}
          onContinueAnnotation={canPerform(access, "annotation:work") && effectiveModules.has("annotate") ? onOpenRound : undefined}
          onSetupAnnotation={canManageAnnotation && effectiveModules.has("data") && effectiveModules.has("annotate") ? () => onNavigate(`/projects/${project.id}/data?tab=source`) : undefined}
          onOpenInference={canInfer ? () => navigateTab("inference") : undefined}
          onOpenLearning={canAccessProjectSection(access, "learning") && effectiveModules.has("learning") ? () => navigateTab("learning") : undefined}
          onCreateTraining={canPerform(access, "training:launch") && effectiveModules.has("train") ? () => onNavigate(`/training/data?projectId=${project.id}&flow=prepare`) : undefined}
          onTrainModel={canPerform(access, "training:launch") && effectiveModules.has("train") ? (versionId) => onNavigate(`/training/new?projectId=${project.id}&trainingDatasetVersionId=${versionId}`) : undefined}
          onOpenTraining={canPerform(access, "training:read") ? () =>
            onNavigate(`/training?projectId=${project.id}`)
          : undefined}
          onOpenModels={canPerform(access, "models:read") ? () =>
            onNavigate(`/models?projectId=${project.id}`)
          : undefined}
        />
      );
  }

  return (
    <div className="platform-shell">
      <div className="platform-context-bar">
        <label>
          <span>Project</span>
          <NativeSelect
            value={project.id}
            onChange={(event) => {
              const nextProjectId = Number(event.target.value);
              const nextProject = projects.find(
                (item) => item.id === nextProjectId,
              );
              const nextTab =
                nextProject &&
                canAccessProjectSection(access, tab) &&
                projectSupportsSection(nextProject, tab, access.effectiveCapabilities.filter((capability) => access.blockedCapabilities[capability] === undefined))
                  ? tab
                  : "overview";
              onProjectSelect(nextProjectId, nextTab);
            }}
          >
            {projects.map((item) => (
              <option key={item.id} value={item.id}>{item.name}</option>
            ))}
          </NativeSelect>
        </label>
        <div>
          <strong>{project.name}</strong>
          <span>{project.description ?? "No project description"}</span>
        </div>
        <span className="platform-role">
          {effectiveModules.has("train") && !effectiveModules.has("annotate")
            ? "Training-only"
            : effectiveRoleLabel(access)}
        </span>
      </div>

      <div className="platform-mobile-tab">
        <label>
          <span>Project section</span>
          <NativeSelect value={tab} onChange={(event) => navigateTab(event.target.value as ProjectPlatformTab)}>
            {visibleTabs.map((item) => (
              <option key={item.id} value={item.id}>{item.label}</option>
            ))}
          </NativeSelect>
        </label>
      </div>

      <div className="platform-workspace">
        <nav className="platform-sidebar" aria-label="Project">
          {visibleTabs.map((item) => (
            <a
              key={item.id}
              href={projectPlatformPath(project.id, item.id)}
              aria-current={tab === item.id ? "page" : undefined}
              onClick={(event) => {
                if (!shouldHandleSpaClick(event)) {
                  return;
                }
                event.preventDefault();
                navigateTab(item.id);
              }}
            >
              {item.label}
            </a>
          ))}
        </nav>
        <main id="main-content" className="platform-main" tabIndex={-1}>
          {showInitialLoading ? (
            <LoadingState label="Loading project resources…" />
          ) : showInitialError ? (
            <>
              <Banner
                status="error"
                title="Project data could not be loaded"
                description={error}
                container="section"
              />
              <Button label="Retry loading project" onClick={() => void onRefresh()} />
            </>
          ) : (
            <>
              {isRefreshing ? (
                <p className="platform-refresh-status" role="status" aria-live="polite">
                  Refreshing project resources…
                </p>
              ) : null}
              {error ? (
                <Banner
                  status="error"
                  title="Project data could not be refreshed"
                  description={error}
                  container="section"
                  endContent={
                    <Button
                      label="Retry"
                      variant="secondary"
                      isDisabled={isRefreshing}
                      onClick={() => void onRefresh()}
                    />
                  }
                />
              ) : null}
              {mutationError ? (
                <Banner
                  status="error"
                  title="Project update could not be completed"
                  description={mutationError}
                  container="section"
                />
              ) : null}
              <div key={project.id}>{content}</div>
            </>
          )}
        </main>
      </div>

      {dialog ? dialogContent : null}
    </div>
  );
}
