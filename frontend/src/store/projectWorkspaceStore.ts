import { create } from "zustand";
import { immer } from "zustand/middleware/immer";

import {
  type AssignmentScope,
  getProjectProgress,
  listDocumentSummaries,
  listMyWorkProjects,
  listProjects,
  listTaskAssignments,
} from "@/api/client";
import type { DocumentSummary, Project, ProjectProgress, TaskAssignment } from "@/types/api";

interface ProjectWorkspaceState {
  projects: Project[];
  documents: DocumentSummary[];
  assignments: TaskAssignment[];
  projectProgress: ProjectProgress | null;
  selectedProjectId: number | null;
  selectedDocumentId: number | null;
  projectsLoaded: boolean;
  dataLoadedProjectId: number | null;
  dataLoadedScope: AssignmentScope | null;
  loading: boolean;
  busy: boolean;
  error: string | null;
  setSelectedProjectId: (projectId: number | null) => void;
  setSelectedDocumentId: (documentId: number | null) => void;
  setBusy: (busy: boolean) => void;
  setError: (message: string | null) => void;
  reset: () => void;
  clearProjectData: () => void;
  replaceProject: (project: Project) => void;
  loadProjects: (
    preferredProjectId?: number | null,
    force?: boolean,
    workspaceId?: number | null,
    assignmentScoped?: boolean,
  ) => Promise<number | null>;
  loadProjectData: (
    projectId: number,
    force?: boolean,
    scope?: AssignmentScope,
  ) => Promise<number | null>;
}

function chooseProjectId(
  projects: Project[],
  preferredProjectId?: number | null,
  currentProjectId?: number | null,
): number | null {
  if (
    preferredProjectId !== undefined &&
    preferredProjectId !== null &&
    projects.some((project) => project.id === preferredProjectId)
  ) {
    return preferredProjectId;
  }
  if (
    currentProjectId !== undefined &&
    currentProjectId !== null &&
    projects.some((project) => project.id === currentProjectId)
  ) {
    return currentProjectId;
  }
  return projects[0]?.id ?? null;
}

function clearedProjectDataFields() {
  return {
    documents: [] as DocumentSummary[],
    assignments: [] as TaskAssignment[],
    projectProgress: null as ProjectProgress | null,
    selectedDocumentId: null as number | null,
    dataLoadedProjectId: null as number | null,
    dataLoadedScope: null as AssignmentScope | null,
    busy: false,
  };
}

function initialProjectWorkspaceState() {
  return {
    projects: [] as Project[],
    selectedProjectId: null as number | null,
    projectsLoaded: false,
    loading: false,
    error: null as string | null,
    ...clearedProjectDataFields(),
  };
}

let projectListRequestId = 0;
let projectDataRequestId = 0;

export const useProjectWorkspaceStore = create<ProjectWorkspaceState>()(
  immer((set, get) => {
    const applyProjectSelection = (
      nextProjectId: number | null,
      projectsUpdate?: Project[],
    ): void => {
      if (get().selectedProjectId !== nextProjectId) {
        projectDataRequestId += 1;
      }
      set((state) => {
        if (state.selectedProjectId !== nextProjectId) {
          Object.assign(state, clearedProjectDataFields());
        }
        if (projectsUpdate !== undefined) {
          state.projects = projectsUpdate;
          state.projectsLoaded = true;
        }
        state.selectedProjectId = nextProjectId;
      });
    };

    return {
      ...initialProjectWorkspaceState(),
      setSelectedProjectId: (projectId) => {
        applyProjectSelection(projectId);
      },
      setSelectedDocumentId: (documentId) =>
        set((state) => {
          state.selectedDocumentId = documentId;
        }),
      setBusy: (busy) =>
        set((state) => {
          state.busy = busy;
        }),
      setError: (message) =>
        set((state) => {
          state.error = message;
        }),
      reset: () => {
        projectListRequestId += 1;
        projectDataRequestId += 1;
        set((state) => {
          Object.assign(state, initialProjectWorkspaceState());
        });
      },
      clearProjectData: () => {
        projectDataRequestId += 1;
        set((state) => {
          Object.assign(state, clearedProjectDataFields());
        });
      },
      replaceProject: (project) =>
        set((state) => {
          const index = state.projects.findIndex((candidate) => candidate.id === project.id);
          if (index >= 0) {
            state.projects[index] = project;
          } else {
            state.projects.unshift(project);
          }
        }),
      loadProjects: async (
        preferredProjectId,
        force = false,
        workspaceId = null,
        assignmentScoped = false,
      ) => {
        const current = get();
        if (current.projectsLoaded && !force) {
          const nextProjectId = chooseProjectId(
            current.projects,
            preferredProjectId,
            current.selectedProjectId,
          );
          applyProjectSelection(nextProjectId);
          return nextProjectId;
        }

        const requestId = ++projectListRequestId;
        set((state) => {
          state.loading = true;
          state.error = null;
        });
        try {
          const projects =
            assignmentScoped && workspaceId !== null
              ? await listMyWorkProjects(workspaceId)
              : await listProjects(workspaceId);
          if (requestId !== projectListRequestId) {
            return get().selectedProjectId;
          }
          const nextProjectId = chooseProjectId(
            projects,
            preferredProjectId,
            get().selectedProjectId,
          );
          applyProjectSelection(nextProjectId, projects);
          return nextProjectId;
        } catch (caught) {
          if (requestId !== projectListRequestId) {
            return get().selectedProjectId;
          }
          set((state) => {
            state.error = caught instanceof Error ? caught.message : "Unable to load projects";
          });
          throw caught;
        } finally {
          if (requestId === projectListRequestId) {
            set((state) => {
              state.loading = false;
            });
          }
        }
      },
      loadProjectData: async (projectId, force = false, scope = "all") => {
        const current = get();
        if (current.selectedProjectId !== projectId) {
          return current.selectedDocumentId;
        }
        if (current.dataLoadedProjectId === projectId && current.dataLoadedScope === scope && !force) {
          return current.selectedDocumentId;
        }

        const requestId = ++projectDataRequestId;
        set((state) => {
          state.busy = true;
          state.error = null;
        });
        try {
          const [documents, assignments, progress] = await Promise.all([
            listDocumentSummaries(projectId, { scope }),
            listTaskAssignments(projectId, { scope }),
            getProjectProgress(projectId, scope),
          ]);

          const latest = get();
          if (requestId !== projectDataRequestId || latest.selectedProjectId !== projectId) {
            return latest.selectedDocumentId;
          }

          if (
            progress.project_id !== projectId ||
            documents.some((documentItem) => documentItem.project_id !== projectId) ||
            assignments.some((assignment) => assignment.project_id !== projectId)
          ) {
            throw new Error("Project data response did not match the requested project");
          }

          const currentDocumentId = latest.selectedDocumentId;
          const nextDocumentId =
            currentDocumentId !== null &&
            documents.some((documentItem) => documentItem.id === currentDocumentId)
              ? currentDocumentId
              : documents[0]?.id ?? null;

          set((state) => {
            state.documents = documents;
            state.assignments = assignments;
            state.projectProgress = progress;
            state.selectedDocumentId = nextDocumentId;
            state.dataLoadedProjectId = projectId;
            state.dataLoadedScope = scope;
          });
          return nextDocumentId;
        } catch (caught) {
          if (requestId !== projectDataRequestId || get().selectedProjectId !== projectId) {
            return get().selectedDocumentId;
          }
          set((state) => {
            state.error = caught instanceof Error ? caught.message : "Unable to load project data";
          });
          throw caught;
        } finally {
          if (requestId === projectDataRequestId && get().selectedProjectId === projectId) {
            set((state) => {
              state.busy = false;
            });
          }
        }
      },
    };
  }),
);
