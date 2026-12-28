import { formatTaskKind } from "@/lib/taskPresentation";
import { useState } from "react";

import type { ProjectTask } from "@/types/api";

import { transitionRound } from "./api";
import {
  PlatformEmpty,
  PlatformPageHeader,
  PlatformSection,
  PlatformStatus,
} from "./components";
import ModelScoringPanel from "./ModelScoringPanel";
import type { PlatformProjectData } from "./types";

export default function AnnotateScreen({
  view,
  data,
  onCreateRound,
  onCreateTask,
  onSetupTask,
  projectTasks = [],
  onOpenDocumentTask,
  onOpenRound,
  currentUserId,
  canManage,
  canScore = false,
  projectId = data.projectModules.project_id,
  onCreateScore = () => undefined,
  onRefresh = async () => undefined,
}: {
  view: "tasks" | "rounds";
  data: PlatformProjectData;
  onCreateRound: (feedbackSetId?: number) => void;
  onCreateTask: () => void;
  projectTasks?: ProjectTask[];
  onOpenDocumentTask?: (task: ProjectTask) => void;
  onSetupTask?: (taskVersionId: number) => void;
  onOpenRound: (roundId: number) => void;
  currentUserId: number | null;
  canManage: boolean;
  canScore?: boolean;
  projectId?: number;
  onCreateScore?: () => void;
  onRefresh?: () => Promise<void>;
}): React.ReactElement {
  const [pendingRound, setPendingRound] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  async function recoverRound(roundId: number, status: "open" | "cancelled"): Promise<void> {
    setPendingRound(roundId);
    setError(null);
    try {
      await transitionRound(projectId, roundId, status);
      await onRefresh();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Round update failed.");
    } finally {
      setPendingRound(null);
    }
  }
  const showingTasks = view === "tasks";

  return (
    <div className="platform-page">
      <PlatformPageHeader
        title={showingTasks ? "Tasks" : "Team & rounds"}
        description={
          showingTasks
            ? "Manage annotation tasks and start work on a saved source collection."
            : "Organize assignments, monitor rounds, and retain immutable submission history."
        }
        actionLabel={
          canManage ? (showingTasks ? "New task" : "New round") : undefined
        }
        actionDisabled={
          !showingTasks &&
          (!data.datasetVersions.some((version) => version.item_count > 0) || !data.taskVersions.length)
        }
        onAction={
          canManage
            ? showingTasks
              ? onCreateTask
              : () => onCreateRound()
            : undefined
        }
      />

      {error ? <p className="platform-error" role="alert">{error}</p> : null}
      {showingTasks && projectTasks.length ? (
        <PlatformSection title="Document tasks" description="Annotation tasks for documents in this project.">
          {projectTasks.map((task) => (
            <div key={task.id} className="platform-doc-task-row">
              <strong>{task.display_name}</strong>
              {task.enabled && onOpenDocumentTask ? (
                <button type="button" className="platform-text-action" onClick={() => onOpenDocumentTask(task)}>
                  Open {task.display_name}
                </button>
              ) : <span className="platform-doc-task-status">{task.enabled ? "Annotation access required" : "Disabled"}</span>}
            </div>
          ))}
        </PlatformSection>
      ) : null}
      {showingTasks ? <PlatformSection
        title="Annotation tasks"
        description="Choose a task and collection to start annotation. Earlier task versions and submitted work remain available."
      >
        {data.taskDefinitions.length ? (
          <div
            className="platform-table-scroll"
            role="region"
            aria-label="Annotation tasks table"
            tabIndex={0}
          >
            <table className="platform-table">
              <thead>
                <tr>
                  <th scope="col">Task</th>
                  <th scope="col">Version</th>
                  <th scope="col">Kind</th>
                  <th scope="col">Metrics</th>
                  <th scope="col">Annotation</th>
                </tr>
              </thead>
              <tbody>
                {data.taskDefinitions.flatMap((task) => {
                  const versions = data.taskVersions
                    .filter((version) => version.task_definition_id === task.id)
                    .sort((left, right) => right.version_number - left.version_number);
                  if (!versions.length) return [<tr key={`task-${task.id}`}><td><strong>{task.name}</strong></td><td colSpan={4}>Task setup is incomplete. No task version has been saved yet.</td></tr>];
                  return versions.map((version, index) => (
                      <tr key={version.id}>
                        <td><strong>{task.name}</strong></td>
                        <td>v{version.version_number}{index > 0 ? " · Previous version" : " · Current"}</td>
                        <td>{formatTaskKind(version.task_kind, version.annotation_ui?.preset)}</td>
                        <td>{version.metrics.join(", ") || "Not set"}</td>
                        <td>{data.rounds.filter((round) => round.task_version_id === version.id && round.status === "open" && (round.open_to_all_annotators || (currentUserId !== null && round.annotator_user_ids.includes(currentUserId)))).map((round) => <button key={round.id} type="button" className="platform-text-action" onClick={() => onOpenRound(round.id)}>Continue {task.name} · {round.name}</button>)}
                          {canManage && onSetupTask ? <button type="button" className="platform-text-action" onClick={() => onSetupTask(version.id)}>Set up {task.name}{index > 0 ? ` · v${version.version_number}` : ""}</button> : null}
                        </td>
                      </tr>
                    ));
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <PlatformEmpty
            title="No annotation tasks yet"
            detail="Create a classification or named entity task for papers, or configure another task for compatible data."
            actionLabel={canManage ? "Create task" : undefined}
            onAction={canManage ? onCreateTask : undefined}
          />
        )}
      </PlatformSection> : null}

      {!showingTasks ? <PlatformSection
        title="Annotation rounds"
        description="Each round pins its task, dataset, assignments, and submitted decisions."
      >
        {data.rounds.length ? (
          <div
            className="platform-table-scroll platform-table-scroll--summary"
            role="region"
            aria-label="Annotation rounds table"
            tabIndex={0}
          >
            <table className="platform-table platform-table--summary">
              <thead>
                <tr>
                  <th scope="col">Round</th>
                  <th scope="col">Status</th>
                  <th scope="col">Dataset</th>
                  <th scope="col">Task</th>
                  <th scope="col">Guideline</th>
                  <th scope="col">Reason</th>
                  <th scope="col"><span className="sr-only">Actions</span></th>
                </tr>
              </thead>
              <tbody>
                {[...data.rounds]
                  .sort((left, right) => right.sequence - left.sequence)
                  .map((round) => {
                    const assigned =
                      round.open_to_all_annotators ||
                      (currentUserId !== null &&
                        round.annotator_user_ids.includes(currentUserId));
                    const canOpen =
                      (round.status === "open" || round.status === "closed") &&
                      (canManage || assigned);
                    return (
                    <tr key={round.id}>
                      <td data-label="Round" data-priority="identity">
                        <strong>{round.name}</strong>
                        <span>Round {round.sequence}</span>
                      </td>
                      <td data-label="Status" data-priority="status">
                        <PlatformStatus value={round.status} />
                      </td>
                      <td data-label="Dataset">{data.datasetVersions.find((version) => version.id === round.dataset_version_id) ? `v${data.datasetVersions.find((version) => version.id === round.dataset_version_id)?.version_number}` : "Version unavailable"}</td>
                      <td data-label="Task">{data.taskVersions.find((version) => version.id === round.task_version_id) ? `v${data.taskVersions.find((version) => version.id === round.task_version_id)?.version_number}` : "Version unavailable"}</td>
                      <td data-label="Guideline">
                        {round.guideline_revision_id
                          ? data.guidelineRevisions.find((revision) => revision.id === round.guideline_revision_id) ? `Revision ${data.guidelineRevisions.find((revision) => revision.id === round.guideline_revision_id)?.version_number}` : "Revision unavailable"
                          : "Not pinned"}
                      </td>
                      <td data-label="Reason">{round.reason ?? "Initial annotation"}</td>
                      <td data-label="Action" data-priority="action">
                        <div className="platform-row-actions">
                          {canManage && round.status === "draft" ? (
                            <>
                              <button type="button" className="platform-text-action" disabled={pendingRound !== null} onClick={() => void recoverRound(round.id, "open")}>
                                Open draft {round.name}
                              </button>
                              <button type="button" className="platform-text-action" disabled={pendingRound !== null} onClick={() => void recoverRound(round.id, "cancelled")}>
                                Cancel draft {round.name}
                              </button>
                            </>
                          ) : null}
                          <button
                            type="button"
                            className="platform-text-action"
                            disabled={!canOpen}
                            onClick={() => onOpenRound(round.id)}
                          >
                            {round.status === "open" && assigned ? "Annotate" : "Review"}
                          </button>
                        </div>
                      </td>
                    </tr>
                    );
                  })}
              </tbody>
            </table>
          </div>
        ) : (
          <PlatformEmpty
            title="No rounds yet"
            detail={
              canManage
                ? "Create a blind annotation round after adding a task and dataset."
                : "No annotation rounds have been assigned to this project."
            }
            actionLabel={canManage ? "Create round" : undefined}
            onAction={canManage ? () => onCreateRound() : undefined}
          />
        )}
      </PlatformSection> : null}

      {!showingTasks && canScore ? (
        <ModelScoringPanel
          projectId={projectId}
          data={data}
          onCreate={onCreateScore}
          onRefresh={onRefresh}
          onCreateRound={canManage ? onCreateRound : undefined}
        />
      ) : null}
    </div>
  );
}
