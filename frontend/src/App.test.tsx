// @vitest-environment jsdom

import { Component, type ReactNode, useSyncExternalStore } from "react";
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import App from "./App";
import { ApiError } from "@/api/client";
import { publishMembershipChange, publishSessionChange, subscribeSessionChanges } from "@/auth/session";
import { clearPreloadError, registerPreloadErrorHandler } from "@/lib/preloadErrorRecovery";

const mocks = vi.hoisted(() => {
  const projectState = {
    projects: [],
    documents: [],
    assignments: [],
    projectProgress: null,
    selectedProjectId: null,
    selectedDocumentId: null,
    loading: false,
    busy: false,
    error: null,
    setSelectedProjectId: vi.fn(),
    setSelectedDocumentId: vi.fn(),
    setBusy: vi.fn(),
    setError: vi.fn(),
    clearProjectData: vi.fn(),
    replaceProject: vi.fn(),
    loadProjects: vi.fn().mockResolvedValue(null),
    loadProjectData: vi.fn().mockResolvedValue(null),
    reset: vi.fn(),
  };
  const projectStore = Object.assign(vi.fn(() => projectState), {
    getState: vi.fn(() => projectState),
  });
  const evidenceState = { reset: vi.fn() };
  const evidenceStore = Object.assign(vi.fn(), {
    getState: vi.fn(() => evidenceState),
  });
  const platformState: {
    current: {
      enabled: boolean;
      projectId: number;
      loading: boolean;
      refreshing: boolean;
      error: string | null;
      mutationError: string | null;
      dataOverrides?: Record<string, unknown>;
    };
  } = {
    current: {
      enabled: false,
      projectId: 0,
      loading: false,
      refreshing: false,
      error: null,
      mutationError: null,
    },
  };
  const platformListeners = new Set<() => void>();
  return {
    evidenceState,
    evidenceStore,
    getAnnotationWorkbench: vi.fn(),
    getRoundWorkContext: vi.fn(),
    listWorkspaceRoundWorkContexts: vi.fn(),
    getMe: vi.fn(),
    getWorkspaceCapabilities: vi.fn(),
    logout: vi.fn(),
    updateProject: vi.fn(),
    usePlatformProject: vi.fn(),
    projectState,
    projectStore,
    renderFailures: { projects: false, annotator: false, accountAction: false },
    uncaughtRenderError: vi.fn(),
    platformState,
    platformListeners,
    platformReload: vi.fn().mockResolvedValue(undefined),
    platformAddTask: vi.fn().mockResolvedValue(undefined),
    getPlatformSnapshot: () => platformState.current,
    subscribePlatform: (listener: () => void) => {
      platformListeners.add(listener);
      return () => { platformListeners.delete(listener); };
    },
  };
});

vi.mock("@/api/client", async (importOriginal) => ({
  ...await importOriginal<Record<string, unknown>>(),
  getAnnotationWorkbench: mocks.getAnnotationWorkbench,
  getMe: mocks.getMe,
  getWorkspaceCapabilities: mocks.getWorkspaceCapabilities,
  logout: mocks.logout,
  updateProject: mocks.updateProject,
}));

vi.mock("@/platform/api", async (importOriginal) => {
  const actual = await importOriginal<Record<string, unknown>>();
  return {
    ...actual,
    getRoundWorkContext: mocks.getRoundWorkContext,
    listWorkspaceRoundWorkContexts: mocks.listWorkspaceRoundWorkContexts,
  };
});

vi.mock("@/store/projectWorkspaceStore", () => ({
  useProjectWorkspaceStore: mocks.projectStore,
}));

vi.mock("@/features/evidence-block/evidenceBlockStore", () => ({
  useEvidenceBlockStore: mocks.evidenceStore,
}));

vi.mock("@/pages/AnnotatorWorkspace", () => ({
  default: ({
    moduleSwitcher,
    workspaceSwitcher,
    roundContexts,
  }: {
    moduleSwitcher?: ReactNode;
    workspaceSwitcher?: ReactNode;
    roundContexts?: Array<{ round: { id: number } }>;
  }) => {
    if (mocks.renderFailures.annotator) throw new Error("Annotation screen exploded");
    return <section
      aria-label="Mock annotator workspace"
      data-round-contexts={roundContexts?.map((item) => item.round.id).join(",")}
    >
      {moduleSwitcher}
      {workspaceSwitcher}
    </section>;
  },
}));
vi.mock("@/pages/IndexPage", () => ({
  default: ({
    onOpenAuth,
  }: {
    onOpenAuth: (mode: "login" | "register") => void;
  }) => (
    <main aria-label="Mock index page">
      <button type="button" onClick={() => onOpenAuth("login")}>
        Open mock login
      </button>
      <button type="button" onClick={() => onOpenAuth("register")}>
        Open mock register
      </button>
    </main>
  ),
}));
vi.mock("@/pages/LoginPage", () => ({
  default: ({
    initialMode = "login",
    onBackToIndex,
    onAuthed,
  }: {
    initialMode?: "login" | "register";
    onBackToIndex?: () => void;
    onAuthed: (justRegistered: boolean) => void;
  }) => (
    <main aria-label="Mock login page" data-initial-mode={initialMode}>
      <button type="button" onClick={() => onAuthed(true)}>Register mock user</button>
      <button type="button" onClick={() => onAuthed(false)}>Sign in mock user</button>
      {onBackToIndex ? (
        <button type="button" onClick={onBackToIndex}>Back to overview</button>
      ) : null}
    </main>
  ),
}));
vi.mock("@/pages/AcceptInvitePage", () => ({
  default: ({
    token,
    signedIn,
    onAccepted,
  }: {
    token: string;
    signedIn: boolean;
    onAccepted: (workspaceId: number) => void;
  }) => (
    <main
      aria-label="Mock invite acceptance"
      data-token={token}
      data-signed-in={String(signedIn)}
    >
      <button type="button" onClick={() => onAccepted(20)}>
        Complete mock invite
      </button>
    </main>
  ),
}));
vi.mock("@/pages/AccountActionPage", () => ({
  default: ({ token }: { token: string }) => {
    if (mocks.renderFailures.accountAction) throw new Error("Account screen exploded");
    return <main aria-label="Mock account action" data-token={token} />;
  },
}));
vi.mock("@/pages/OnboardingPresetPicker", () => ({
  default: ({ onDone }: { onDone: () => Promise<void> }) => (
    <button type="button" onClick={() => void onDone()}>
      Complete onboarding
    </button>
  ),
}));
vi.mock("@/platform/ProjectPlatform", () => ({
  default: ({
    project,
    moduleSwitcher,
    loading,
    refreshing,
    mutationError,
    onUpdateProject,
    onDialogChange,
    dialogContent,
    onEvidenceChanged,
  }: {
    project: { id: number; name: string };
    moduleSwitcher?: ReactNode;
    loading: boolean;
    refreshing?: boolean;
    mutationError?: string | null;
    onUpdateProject: (payload: { name: string }) => Promise<void>;
    onDialogChange: (
      kind: "task" | "round" | null,
      options?: { feedbackSetId?: number | null },
    ) => void;
    dialogContent?: ReactNode;
    onEvidenceChanged: () => Promise<void>;
  }) => (
    <section
      aria-label="Mock project platform"
      data-project-id={project.id}
      data-loading={String(loading)}
      data-refreshing={String(Boolean(refreshing))}
      data-mutation-error={mutationError ?? ""}
    >
      {project.name}
      {moduleSwitcher}
      <button type="button" onClick={() => onDialogChange("task")}>Define mock task</button>
      <button type="button" onClick={() => onDialogChange("round", { feedbackSetId: 73 })}>Create round A</button>
      <button type="button" onClick={() => onDialogChange("round", { feedbackSetId: 74 })}>Create round B</button>
      <button type="button" onClick={() => onDialogChange("round", { feedbackSetId: null })}>Create default round</button>
      {dialogContent}
      <button type="button" onClick={() => void onEvidenceChanged()}>Refresh mock evidence</button>
      <button
        type="button"
        onClick={() => void onUpdateProject({ name: `${project.name} updated` })}
      >
        Update mock project
      </button>
    </section>
  ),
}));
vi.mock("@/platform/ProjectsWorkspace", () => ({
  default: () => {
    if (mocks.renderFailures.projects) throw new Error("Projects screen exploded");
    return <section aria-label="Mock projects directory">
      <h1>Projects</h1>
    </section>;
  },
}));
vi.mock("@/platform/RoundWorkbench", () => ({
  default: ({
    round,
    task,
    onRefresh,
  }: {
    round: { id: number; name: string };
    task: { id: number; name?: string };
    onRefresh: () => Promise<void>;
  }) => (
    <main
      id="main-content"
      aria-label="Mock round workbench"
      data-round-id={round.id}
      data-task-version-id={task.id}
    >
      <h1>{round.name}</h1>
      <button onClick={() => void onRefresh()}>Refresh round</button>
    </main>
  ),
}));
vi.mock("@/platform/PaperRoundWorkspace", () => ({
  default: ({ context, contexts, taskInventory, overviewControls }: { context: { round: { id: number } }; contexts: Array<{ round: { id: number } }>; taskInventory?: React.ReactNode; overviewControls?: React.ReactNode }) => (
    <section aria-label="Mock paper annotation workspace" data-round-id={context.round.id} data-round-contexts={contexts.map((item) => item.round.id).join(",")}>{overviewControls}{taskInventory}</section>
  ),
}));
vi.mock("@/platform/MyWorkTaskInventory", () => ({
  default: ({ project, canReadAllTasks }: { project: { id: number; workflow_task_count?: number }; canReadAllTasks: boolean }) => (
    <section aria-label="Mock saved annotation tasks" data-project-id={project.id} data-task-count={project.workflow_task_count} data-read-all={String(canReadAllTasks)} />
  ),
}));
vi.mock("@/platform/TrainingWorkspace", () => ({
  default: ({
    view,
    runId,
  }: {
    view: string;
    runId: number | null;
  }) => (
    <main
      id="main-content"
      aria-label="Mock training workspace"
      data-run-id={runId ?? undefined}
    >
      <h1>Training</h1>
      <span>{view}</span>
    </main>
  ),
}));
vi.mock("@/platform/ModelsWorkspace", () => ({
  default: ({
    view,
    modelId,
    versionId,
  }: {
    view: string;
    modelId: number | null;
    versionId: number | null;
  }) => (
    <main
      id="main-content"
      aria-label="Mock models workspace"
      data-model-id={modelId ?? undefined}
      data-version-id={versionId ?? undefined}
    >
      <h1>Models</h1>
      <span>{view}</span>
    </main>
  ),
}));
vi.mock("@/platform/WorkspaceSettings", () => ({
  default: () => (
    <main id="main-content" aria-label="Mock workspace settings">
      <h1>Workspace settings</h1>
    </main>
  ),
}));
vi.mock("@/platform/SystemAdministration", () => ({
  default: () => (
    <main id="main-content" aria-label="Mock system administration">
      <h1>System administration</h1>
    </main>
  ),
}));
vi.mock("@/platform/usePlatformProject", () => ({
  usePlatformProject: (
    projectId: number | null,
    ...rest: unknown[]
  ) => {
    mocks.usePlatformProject(projectId, ...rest);
    const snapshot = useSyncExternalStore(mocks.subscribePlatform, mocks.getPlatformSnapshot);
    return {
    data: {
      projectModules: {
        project_id: snapshot.enabled ? snapshot.projectId : projectId ?? 0,
        selected: [],
        effective: [],
        workspace_capabilities: [],
      },
      taskDefinitions: [],
      taskVersions: [],
      datasets: [],
      datasetVersions: [],
      labelSets: [],
      splitMaps: [],
      trainingDatasets: [],
      cycles: [],
      rounds: [],
      models: [],
      modelVersions: [],
      guidelines: [],
      guidelineRevisions: [],
      trainingRuns: [],
      recipes: [],
      baseModels: [],
      projectRecipes: [],
      recipeVersions: [],
      environments: [],
      storagePolicies: [],
      workspaceMembers: [],
      feedbackRuns: [],
      feedbackSets: [],
      ...(snapshot.enabled ? snapshot.dataOverrides : undefined),
    },
    loading: snapshot.enabled && snapshot.loading,
    refreshing: snapshot.enabled && snapshot.refreshing,
    busy: false,
    error: snapshot.enabled ? snapshot.error : null,
    mutationError: snapshot.enabled ? snapshot.mutationError : null,
    reload: snapshot.enabled ? mocks.platformReload : vi.fn(),
    addDataset: vi.fn(),
    addCycle: vi.fn(),
    addRound: vi.fn(),
    addGuideline: vi.fn(),
    addTask: mocks.platformAddTask,
    prepareTrainingData: vi.fn(),
    launch: vi.fn(),
    enablePlatform: vi.fn(),
    setModules: vi.fn(),
    };
  },
}));

const me = {
  user: {
    id: 7,
    username: "alice",
    display_name: "Alice",
    is_active: true,
    is_superuser: false,
  },
  memberships: [
    {
      workspace_id: 10,
      workspace_name: "Personal",
      workspace_kind: "individual",
      role: "admin",
    },
    {
      workspace_id: 20,
      workspace_name: "Research team",
      workspace_kind: "team",
      role: "annotator",
    },
  ],
};

function installStorage(): void {
  const values = new Map<string, string>();
  const localStorage = {
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => values.set(key, value),
    removeItem: (key: string) => values.delete(key),
    clear: () => values.clear(),
    key: (index: number) => Array.from(values.keys())[index] ?? null,
    get length() {
      return values.size;
    },
  } as Storage;
  Object.defineProperty(window, "localStorage", {
    configurable: true,
    value: localStorage,
  });
}

function setPlatformState(updates: Partial<typeof mocks.platformState.current>): void {
  mocks.platformState.current = { ...mocks.platformState.current, ...updates };
  mocks.platformListeners.forEach((listener) => listener());
}

beforeEach(() => {
  installStorage();
  window.history.replaceState(null, "", "/");
  vi.clearAllMocks();
  mocks.platformReload.mockReset().mockResolvedValue(undefined);
  mocks.platformAddTask.mockReset().mockResolvedValue(undefined);
  setPlatformState({
    enabled: false,
    projectId: 0,
    loading: false,
    refreshing: false,
    error: null,
    mutationError: null,
    dataOverrides: undefined,
  });
  mocks.renderFailures.projects = false;
  mocks.renderFailures.annotator = false;
  mocks.renderFailures.accountAction = false;
  mocks.getMe.mockResolvedValue(me);
  mocks.logout.mockResolvedValue(undefined);
  mocks.getWorkspaceCapabilities.mockImplementation(async (workspaceId: number) => ({
    workspace_id: workspaceId,
    preset: "annotation_only",
    overrides: [],
    effective: ["annotation"],
    blocked: {},
  }));
  mocks.getRoundWorkContext.mockResolvedValue({
    project: {
      id: 81,
      name: "Assigned project",
    },
    round: {
      id: 71,
      project_id: 81,
      name: "Assigned screening",
      sequence: 1,
      dataset_version_id: 22,
      task_version_id: 12,
      assistance_policy: "blind",
      feedback_available: false,
      status: "open",
      opened_at: null,
      closed_at: null,
      created_at: "2026-07-28T12:00:00Z",
      updated_at: "2026-07-28T12:00:00Z",
    },
    task: {
      id: 11,
      key: "screening",
      name: "Screening",
    },
    task_version: {
      id: 12,
      project_id: 81,
      task_definition_id: 11,
      version_number: 1,
      task_kind: "classification",
      input_schema: {},
      output_schema: { enum: ["Include", "Exclude"] },
      label_rules: {},
      annotation_ui: {},
      metrics: ["accuracy"],
      trainer_compatibility: [],
      content_hash: "task-hash",
    },
    cycle: null,
    guideline: null,
  });
  mocks.listWorkspaceRoundWorkContexts.mockResolvedValue([]);
  mocks.projectState.loadProjects.mockResolvedValue(null);
  mocks.projectState.loadProjectData.mockResolvedValue(null);
  mocks.updateProject.mockImplementation(
    async (projectId: number, payload: Record<string, unknown>) => ({
      id: projectId,
      name: "Updated project",
      description: null,
      annotation_schema: [],
      annotation_validation_mode: "relaxed",
      tasks: [],
      settings: {},
      workspace_id: 10,
      ...payload,
    }),
  );
  Object.assign(mocks.projectState, {
    projects: [],
    selectedProjectId: null,
  });
});

class LastResortBoundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state: { error: Error | null } = { error: null };

  static getDerivedStateFromError(error: Error): { error: Error } {
    return { error };
  }

  componentDidCatch(error: Error): void {
    mocks.uncaughtRenderError(error.message);
  }

  render(): ReactNode {
    return this.state.error
      ? <main aria-label="Uncontained App error">{this.state.error.message}</main>
      : this.props.children;
  }
}

async function waitForScreenFailure(): Promise<void> {
  await waitFor(() => expect(
    screen.queryByRole("heading", { name: "This screen could not be opened" })
      ?? screen.queryByLabelText("Uncontained App error"),
  ).toBeTruthy());
  expect(mocks.uncaughtRenderError).not.toHaveBeenCalled();
  expect(screen.getByRole("alert")).toBeTruthy();
  expect(screen.getByRole("button", { name: "Retry" })).toBeTruthy();
  expect(screen.getByRole("button", { name: "Reload" })).toBeTruthy();
}

describe("App screen error recovery", () => {
  beforeEach(() => {
    clearPreloadError();
    vi.spyOn(console, "error").mockImplementation(() => undefined);
  });

  afterEach(() => {
    clearPreloadError();
    vi.restoreAllMocks();
  });

  it("keeps the authenticated shell after a lazy screen crashes and retries without resetting the session", async () => {
    window.localStorage.setItem("al-medlit.currentAnnotatorId", "alice");
    const sessionChanged = vi.fn();
    const unsubscribe = subscribeSessionChanges(sessionChanged);
    try {
      render(<LastResortBoundary><App /></LastResortBoundary>);
      await screen.findByLabelText("Mock annotator workspace");
      const projectsLink = screen.getByRole("link", { name: "Projects" });
      const sessionReads = mocks.getMe.mock.calls.length;
      mocks.renderFailures.projects = true;

      fireEvent.click(projectsLink);

      await waitForScreenFailure();
      expect(screen.getByRole("link", { name: "Projects" })).toBe(projectsLink);
      expect(screen.getByRole("link", { name: "My Work" })).toBeTruthy();
      expect(screen.getByRole("button", { name: "Sign out" })).toBeTruthy();
      mocks.renderFailures.projects = false;
      fireEvent.click(screen.getByRole("button", { name: "Retry" }));

      expect(await screen.findByLabelText("Mock projects directory")).toBeTruthy();
      expect(screen.queryByRole("alert")).toBeNull();
      expect(screen.getByRole("link", { name: "Projects" })).toBe(projectsLink);
      expect(mocks.getMe).toHaveBeenCalledTimes(sessionReads);
      expect(mocks.projectState.reset).not.toHaveBeenCalled();
      expect(mocks.evidenceState.reset).not.toHaveBeenCalled();
      expect(mocks.logout).not.toHaveBeenCalled();
      expect(sessionChanged).not.toHaveBeenCalled();
      expect(window.localStorage.getItem("al-medlit.currentAnnotatorId")).toBe("alice");
    } finally {
      unsubscribe();
    }
  });

  it.each([
    { destination: "/my-work", screenName: "Mock annotator workspace" },
    { destination: "/projects?status=ready", screenName: "Mock projects directory" },
    { destination: "/projects#details", screenName: "Mock projects directory" },
  ])("recovers on navigation to $destination without requiring Retry", async ({ destination, screenName }) => {
    window.history.replaceState(null, "", "/projects");
    mocks.renderFailures.projects = true;
    render(<LastResortBoundary><App /></LastResortBoundary>);
    await waitForScreenFailure();
    mocks.renderFailures.projects = false;

    if (destination === "/my-work") {
      fireEvent.click(screen.getByRole("link", { name: "My Work" }));
    } else {
      act(() => {
        window.history.pushState(null, "", destination);
        window.dispatchEvent(new PopStateEvent("popstate"));
      });
    }

    expect(await screen.findByLabelText(screenName)).toBeTruthy();
    expect(screen.queryByRole("alert")).toBeNull();
    expect(`${window.location.pathname}${window.location.search}${window.location.hash}`).toBe(destination);
  });

  it("recovers at the same route after changing workspace", async () => {
    window.history.replaceState(null, "", "/my-work");
    mocks.getMe.mockResolvedValue({
      ...me,
      memberships: me.memberships.map((membership) => ({ ...membership, role: "admin" })),
    });
    mocks.renderFailures.annotator = true;
    render(<LastResortBoundary><App /></LastResortBoundary>);
    await waitForScreenFailure();
    mocks.renderFailures.annotator = false;

    fireEvent.change(screen.getByLabelText("Workspace"), { target: { value: "20" } });
    fireEvent.click(screen.getByRole("button", { name: "Switch workspace" }));

    expect(await screen.findByLabelText("Mock annotator workspace")).toBeTruthy();
    expect((screen.getByLabelText("Workspace") as HTMLSelectElement).value).toBe("20");
    expect(window.location.pathname).toBe("/my-work");
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("recovers a public lazy account screen while preserving its secure-link URL", async () => {
    window.history.replaceState(null, "", "/account-actions/reset-token?source=email#reset");
    mocks.getMe.mockRejectedValue(new ApiError(401, "No active session"));
    mocks.renderFailures.accountAction = true;
    render(<LastResortBoundary><App /></LastResortBoundary>);
    await waitForScreenFailure();

    mocks.renderFailures.accountAction = false;
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));

    expect((await screen.findByLabelText("Mock account action")).getAttribute("data-token")).toBe("reset-token");
    expect(window.location.pathname).toBe("/account-actions/reset-token");
    expect(window.location.search).toBe("?source=email");
    expect(window.location.hash).toBe("#reset");
    expect(screen.queryByRole("button", { name: "Register mock user" })).toBeNull();
  });

  it("offers preload recovery without replacing a healthy screen or resetting its session", async () => {
    const unregister = registerPreloadErrorHandler();
    try {
      render(<LastResortBoundary><App /></LastResortBoundary>);
      const workspace = await screen.findByLabelText("Mock annotator workspace");
      const projectsLink = screen.getByRole("link", { name: "Projects" });
      const sessionReads = mocks.getMe.mock.calls.length;
      const preloadFailure = new Event("vite:preloadError", { cancelable: true });
      Object.defineProperty(preloadFailure, "payload", { value: new Error("Loading screen chunk failed") });

      act(() => { window.dispatchEvent(preloadFailure); });

      expect(preloadFailure.defaultPrevented).toBe(true);
      expect(await screen.findByText("A screen update could not be loaded")).toBeTruthy();
      expect(screen.getByRole("button", { name: "Reload" })).toBeTruthy();
      expect(screen.getByLabelText("Mock annotator workspace")).toBe(workspace);
      expect(screen.getByRole("link", { name: "Projects" })).toBe(projectsLink);
      fireEvent.click(screen.getByRole("button", { name: "Keep working" }));

      expect(screen.queryByText("A screen update could not be loaded")).toBeNull();
      expect(screen.getByLabelText("Mock annotator workspace")).toBe(workspace);
      expect(mocks.getMe).toHaveBeenCalledTimes(sessionReads);
      expect(mocks.projectState.reset).not.toHaveBeenCalled();
      expect(mocks.evidenceState.reset).not.toHaveBeenCalled();
      expect(mocks.logout).not.toHaveBeenCalled();
    } finally {
      unregister();
    }
  });
});

afterEach(() => {
  cleanup();
});

describe("App session probe recovery", () => {
  it.each(["cold load", "expired session"])("restores the full deep link after %s and login", async (mode) => {
    const destination = "/projects?folder=screening#evidence";
    window.history.replaceState(null, "", destination);
    if (mode === "cold load") {
      mocks.getMe.mockRejectedValueOnce(new ApiError(401, "Sign in required"));
    }
    render(<App />);
    if (mode === "expired session") {
      await screen.findByLabelText("Mock projects directory");
      act(() => publishSessionChange(false));
    }
    const signIn = await screen.findByRole("button", { name: "Sign in mock user" });
    expect(window.location.pathname + window.location.search + window.location.hash).toBe(destination);
    fireEvent.click(signIn);
    await screen.findByLabelText("Mock projects directory");
    expect(window.location.pathname + window.location.search + window.location.hash).toBe(destination);
  });

  it("does not adopt a project route outside the workspace project list", async () => {
    window.history.replaceState(null, "", "/projects/999/overview");
    Object.assign(mocks.projectState, {
      selectedProjectId: 81,
      projects: [{ id: 81, name: "Accessible project", workspace_id: 10,
        description: null, tasks: [], settings: {}, annotation_schema: [],
        annotation_validation_mode: "relaxed" }],
    });
    render(<App />);
    await screen.findByRole("heading", { name: "Project not found" });
    expect(mocks.projectState.setSelectedProjectId).not.toHaveBeenCalledWith(999);
    expect(mocks.projectState.loadProjectData).not.toHaveBeenCalledWith(999, false, "all");
    expect(mocks.projectState.selectedProjectId).toBe(81);
  });

  const deepLink = "/projects?folder=screening#evidence";

  it.each([
    { label: "getMe 502", stage: "getMe", error: new ApiError(502, "Bad gateway") },
    { label: "getMe network error", stage: "getMe", error: new TypeError("Failed to fetch") },
    { label: "capabilities 502", stage: "capabilities", error: new ApiError(502, "Bad gateway") },
    { label: "capabilities 403", stage: "capabilities", error: new ApiError(403, "Forbidden") },
  ])("preserves the session and deep link after $label, then retries successfully", async ({ stage, error }) => {
    window.history.replaceState(null, "", deepLink);
    window.localStorage.setItem("al-medlit.currentAnnotatorId", "alice");
    const probe = stage === "getMe" ? mocks.getMe : mocks.getWorkspaceCapabilities;
    probe.mockRejectedValueOnce(error);
    const sessionChanged = vi.fn();
    const unsubscribe = subscribeSessionChanges(sessionChanged);
    try {
      render(<App />);
      await waitFor(() => expect(
        screen.queryByRole("heading", { name: "Cannot reach server" })
          ?? screen.queryByRole("button", { name: "Register mock user" }),
      ).toBeTruthy());

      expect(sessionChanged).not.toHaveBeenCalled();
      expect(screen.getByRole("heading", { name: "Cannot reach server" })).toBeTruthy();
      expect(screen.queryByRole("button", { name: "Register mock user" })).toBeNull();
      expect(window.localStorage.getItem("al-medlit.currentAnnotatorId")).toBe("alice");
      expect(window.localStorage.getItem("al_medlit_session_event")).toBeNull();
      expect(`${window.location.pathname}${window.location.search}${window.location.hash}`).toBe(deepLink);
      expect(mocks.projectState.reset).not.toHaveBeenCalled();
      expect(mocks.evidenceState.reset).not.toHaveBeenCalled();
      expect(mocks.projectState.loadProjects).not.toHaveBeenCalled();
      expect(mocks.projectState.loadProjectData).not.toHaveBeenCalled();
      expect(mocks.usePlatformProject.mock.calls.some(([, , enabled]) => enabled === true)).toBe(false);
      expect(mocks.getRoundWorkContext).not.toHaveBeenCalled();
      expect(mocks.listWorkspaceRoundWorkContexts).not.toHaveBeenCalled();

      fireEvent.click(screen.getByRole("button", { name: "Retry" }));

      expect(await screen.findByLabelText("Mock projects directory")).toBeTruthy();
      expect(screen.queryByRole("heading", { name: "Cannot reach server" })).toBeNull();
      expect(`${window.location.pathname}${window.location.search}${window.location.hash}`).toBe(deepLink);
      expect(window.localStorage.getItem("al-medlit.currentAnnotatorId")).toBe("alice");
      expect(sessionChanged).not.toHaveBeenCalled();
      expect(mocks.projectState.reset).not.toHaveBeenCalled();
      expect(mocks.evidenceState.reset).not.toHaveBeenCalled();
    } finally {
      unsubscribe();
    }
  });

  it.each(["getMe", "capabilities"])("adopts a confirmed 401 logout from %s without rebroadcasting it", async (stage) => {
    window.history.replaceState(null, "", deepLink);
    const probe = stage === "getMe" ? mocks.getMe : mocks.getWorkspaceCapabilities;
    probe.mockImplementationOnce(async () => {
      publishSessionChange(false);
      throw new ApiError(401, "Session expired");
    });
    const sessionChanged = vi.fn();
    const unsubscribe = subscribeSessionChanges(sessionChanged);
    try {
      render(<App />);

      expect(await screen.findByRole("button", { name: "Register mock user" })).toBeTruthy();
      expect(sessionChanged).toHaveBeenCalledExactlyOnceWith(false);
      expect(mocks.projectState.reset).toHaveBeenCalledTimes(1);
      expect(mocks.evidenceState.reset).toHaveBeenCalledTimes(1);
      expect(screen.queryByRole("heading", { name: "Cannot reach server" })).toBeNull();
    } finally {
      unsubscribe();
    }
  });

  it("keeps an invite's signed-in state unresolved after a 503 and retries without losing its token", async () => {
    const inviteUrl = "/invites/recovery-token?source=email#accept";
    window.history.replaceState(null, "", inviteUrl);
    mocks.getMe.mockRejectedValueOnce(new ApiError(503, "Service unavailable"));
    const sessionChanged = vi.fn();
    const unsubscribe = subscribeSessionChanges(sessionChanged);
    try {
      render(<App />);
      await waitFor(() => expect(
        screen.queryByRole("heading", { name: "Cannot reach server" })
          ?? screen.queryByLabelText("Mock invite acceptance"),
      ).toBeTruthy());

      expect(sessionChanged).not.toHaveBeenCalled();
      expect(screen.getByRole("heading", { name: "Cannot reach server" })).toBeTruthy();
      expect(screen.queryByLabelText("Mock invite acceptance")).toBeNull();
      expect(`${window.location.pathname}${window.location.search}${window.location.hash}`).toBe(inviteUrl);
      fireEvent.click(screen.getByRole("button", { name: "Retry" }));

      const invitation = await screen.findByLabelText("Mock invite acceptance");
      expect(invitation.getAttribute("data-token")).toBe("recovery-token");
      expect(invitation.getAttribute("data-signed-in")).toBe("true");
      expect(`${window.location.pathname}${window.location.search}${window.location.hash}`).toBe(inviteUrl);
      expect(sessionChanged).not.toHaveBeenCalled();
      expect(mocks.projectState.reset).not.toHaveBeenCalled();
    } finally {
      unsubscribe();
    }
  });

  it.each(["resolves", "rejects"])("ignores an old retry that %s after another tab signs out", async (outcome) => {
    let resolveRetry!: (value: typeof me) => void;
    let rejectRetry!: (error: Error) => void;
    const retry = new Promise<typeof me>((resolve, reject) => {
      resolveRetry = resolve;
      rejectRetry = reject;
    });
    mocks.getMe.mockRejectedValueOnce(new ApiError(502, "Bad gateway"))
      .mockImplementationOnce(() => retry);
    const sessionChanged = vi.fn();
    const unsubscribe = subscribeSessionChanges(sessionChanged);
    try {
      render(<App />);
      await screen.findByRole("heading", { name: "Cannot reach server" });
      fireEvent.click(screen.getByRole("button", { name: "Retry" }));
      await waitFor(() => expect(mocks.getMe).toHaveBeenCalledTimes(2));
      act(() => publishSessionChange(false));
      await screen.findByLabelText("Mock index page");

      await act(async () => {
        if (outcome === "resolves") resolveRetry(me);
        else rejectRetry(new ApiError(502, "Late bad gateway"));
        await retry.catch(() => undefined);
      });

      expect(screen.getByLabelText("Mock index page")).toBeTruthy();
      expect(screen.queryByRole("heading", { name: "Cannot reach server" })).toBeNull();
      expect(screen.queryByLabelText("Mock annotator workspace")).toBeNull();
      expect(mocks.getWorkspaceCapabilities).not.toHaveBeenCalled();
      expect(mocks.projectState.loadProjects).not.toHaveBeenCalled();
      expect(sessionChanged).toHaveBeenCalledExactlyOnceWith(false);
      expect(mocks.projectState.reset).toHaveBeenCalledTimes(1);
    } finally {
      unsubscribe();
    }
  });
});

describe("App project platform load recovery", () => {
  const projectUrl = "/projects/81/data?dataset=42#rows";

  beforeEach(() => {
    window.history.replaceState(null, "", projectUrl);
    window.localStorage.setItem("al-medlit.currentAnnotatorId", "alice");
    Object.assign(mocks.projectState, {
      selectedProjectId: 81,
      projects: [{
        id: 81,
        name: "Collection study",
        description: null,
        annotation_schema: [],
        annotation_validation_mode: "relaxed",
        tasks: [],
        settings: { modules: ["data", "activity"] },
        workspace_id: 10,
      }],
    });
    mocks.projectState.loadProjects.mockResolvedValue(81);
    setPlatformState({ enabled: true, projectId: 0, error: "Dataset collection failed" });
  });

  async function waitForPlatformRequest(): Promise<void> {
    await waitFor(() => expect(mocks.usePlatformProject.mock.calls.some(
      ([projectId, , enabled]) => projectId === 81 && enabled === true,
    )).toBe(true));
  }

  it("closes a saved task dialog even when refreshing the project list fails", async () => {
    setPlatformState({ projectId: 81, loading: false, error: null });
    render(<App />);
    await screen.findByLabelText("Mock project platform");
    await waitForPlatformRequest();
    fireEvent.click(screen.getByRole("button", { name: "Define mock task" }));
    const dialog = await screen.findByRole("dialog", { name: "Define NLP task" });
    fireEvent.change(screen.getByLabelText("Name"), { target: { value: "Clinical entities" } });
    fireEvent.change(screen.getByLabelText("Stable key"), { target: { value: "clinical_entities" } });
    mocks.projectState.loadProjects.mockRejectedValueOnce(new Error("Project list unavailable"));
    fireEvent.submit(dialog.querySelector("form")!);

    await waitFor(() => expect(mocks.platformAddTask).toHaveBeenCalledOnce());
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "Define NLP task" })).toBeNull());
    expect(mocks.projectState.loadProjects).toHaveBeenLastCalledWith(81, true, 10);
  });

  it("routes store loading to refreshing and forwards mutationError once platform data is ready", async () => {
    mocks.projectState.loading = true;
    try {
      setPlatformState({
        projectId: 81,
        loading: false,
        refreshing: false,
        error: null,
        mutationError: "Save rejected",
      });
      render(<App />);
      const platformEl = await screen.findByLabelText("Mock project platform");
      await waitForPlatformRequest();

      expect(platformEl.getAttribute("data-loading")).toBe("false");
      expect(platformEl.getAttribute("data-refreshing")).toBe("true");
      expect(platformEl.getAttribute("data-mutation-error")).toBe("Save rejected");
    } finally {
      mocks.projectState.loading = false;
    }
  });

  it("initializes RoundForm with explicit feedbackSetId B (and null) instead of stale URL feedbackSetId A", async () => {
    window.history.replaceState(null, "", "/projects/81/rounds?feedbackSetId=73");
    Object.assign(mocks.projectState, {
      projects: [{
        id: 81,
        name: "Collection study",
        description: null,
        annotation_schema: [],
        annotation_validation_mode: "relaxed",
        tasks: [],
        settings: { modules: ["data", "annotate", "learning", "models", "activity"] },
        workspace_id: 10,
      }],
    });
    setPlatformState({
      projectId: 81,
      loading: false,
      refreshing: false,
      error: null,
      mutationError: null,
      dataOverrides: {
        projectModules: {
          project_id: 81,
          selected: ["data", "annotate", "learning", "models"],
          effective: ["data", "annotate", "learning", "models"],
          workspace_capabilities: ["annotation", "active_learning"],
        },
        datasets: [{ id: 21, project_id: 81, name: "Pool", description: null, source_type: "upload" }],
        datasetVersions: [
          {
            id: 22,
            project_id: 81,
            dataset_id: 21,
            version_number: 1,
            source_uri: null,
            source_revision: "rev-1",
            source_format: "jsonl",
            data_schema: {},
            provenance: {},
            license_info: {},
            content_hash: "ds-1",
            item_count: 50,
            artifact_package_id: null,
          },
        ],
        taskVersions: [
          {
            id: 12,
            project_id: 81,
            task_definition_id: 11,
            version_number: 1,
            task_kind: "classification",
            input_schema: {},
            output_schema: {},
            label_rules: {},
            annotation_ui: {},
            metrics: ["f1"],
            trainer_compatibility: [],
            content_hash: "task-1",
          },
        ],
        splitMaps: [
          {
            id: 41,
            project_id: 81,
            dataset_version_id: 22,
            name: "Split",
            strategy: "group_stratified",
            seed: 42,
            group_key_field: null,
            assignments: {},
            protected_splits: ["test"],
            content_hash: "split-1",
          },
        ],
        feedbackRuns: [
          {
            id: 70,
            project_id: 81,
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
            project_id: 81,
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
            project_id: 81,
            feedback_run_id: 70,
            dataset_version_id: 22,
            task_version_id: 12,
            version_number: 1,
            output_schema: { type: "string" },
            candidate_count: 50,
            content_hash: "fb-1",
            artifact_package_id: null,
          },
          {
            id: 74,
            project_id: 81,
            feedback_run_id: 71,
            dataset_version_id: 22,
            task_version_id: 12,
            version_number: 2,
            output_schema: { type: "string" },
            candidate_count: 50,
            content_hash: "fb-2",
            artifact_package_id: null,
          },
        ],
      },
    });
    render(<App />);
    await screen.findByLabelText("Mock project platform");
    await waitForPlatformRequest();

    fireEvent.click(screen.getByRole("button", { name: "Create round A" }));
    await screen.findByRole("dialog", { name: "Create annotation round" });
    expect(
      screen.getByRole<HTMLSelectElement>("combobox", { name: /Model feedback set/ }).value,
    ).toBe("73");

    fireEvent.click(screen.getByRole("button", { name: "Create round B" }));
    await waitFor(() =>
      expect(
        screen.getByRole<HTMLSelectElement>("combobox", { name: /Model feedback set/ }).value,
      ).toBe("74"),
    );

    fireEvent.click(screen.getByRole("button", { name: "Create default round" }));
    await waitFor(() =>
      expect(screen.getByRole<HTMLInputElement>("radio", { name: /Full dataset/ }).checked).toBe(
        true,
      ),
    );
  });

  it("refreshes assignments and task configuration after evidence setup changes", async () => {
    setPlatformState({ projectId: 81, loading: false, error: null });
    render(<App />);
    await screen.findByLabelText("Mock project platform");
    await waitForPlatformRequest();
    fireEvent.click(screen.getByRole("button", { name: "Refresh mock evidence" }));

    await waitFor(() => expect(mocks.projectState.loadProjectData).toHaveBeenCalledWith(81, true, "all"));
    await waitFor(() => expect(mocks.projectState.loadProjects).toHaveBeenLastCalledWith(81, true, 10));
  });

  it("shows the failed collection and retries the current project without losing its route or session", async () => {
    let finishReload!: () => void;
    const pending = new Promise<void>((resolve) => { finishReload = resolve; });
    mocks.platformReload.mockImplementationOnce(async () => {
      setPlatformState({ loading: true, error: null });
      await pending;
      setPlatformState({ loading: false, error: null, projectId: 81 });
    });
    render(<App />);
    await waitForPlatformRequest();

    expect(screen.queryByText("Loading project…")).toBeNull();
    expect(screen.getByRole("heading", { name: "Project could not be loaded" })).toBeTruthy();
    expect(screen.getByRole("alert").textContent).toContain("Dataset collection failed");
    const projectsLink = screen.getByRole("link", { name: "Projects" });
    const sessionReads = mocks.getMe.mock.calls.length;
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));

    expect(mocks.platformReload).toHaveBeenCalledTimes(1);
    expect(screen.getByText("Loading project…")).toBeTruthy();
    expect(screen.queryByText("Dataset collection failed")).toBeNull();
    const retry = screen.queryByRole("button", { name: "Retry" }) as HTMLButtonElement | null;
    expect(retry === null || retry.disabled).toBe(true);
    if (retry) fireEvent.click(retry);
    expect(mocks.platformReload).toHaveBeenCalledTimes(1);
    await act(async () => {
      finishReload();
      await pending;
    });

    expect((await screen.findByLabelText("Mock project platform")).getAttribute("data-project-id")).toBe("81");
    expect(`${window.location.pathname}${window.location.search}${window.location.hash}`).toBe(projectUrl);
    expect(screen.getByRole("link", { name: "Projects" })).toBe(projectsLink);
    expect(mocks.projectState.selectedProjectId).toBe(81);
    expect(mocks.getMe).toHaveBeenCalledTimes(sessionReads);
    expect(mocks.projectState.reset).not.toHaveBeenCalled();
    expect(mocks.evidenceState.reset).not.toHaveBeenCalled();
    expect(window.localStorage.getItem("al-medlit.currentAnnotatorId")).toBe("alice");
  });

  it("shows a failed retry and keeps another retry available", async () => {
    mocks.platformReload.mockImplementationOnce(async () => {
      setPlatformState({ loading: true, error: null });
      await Promise.resolve();
      setPlatformState({ loading: false, error: "Collection is still unavailable" });
    }).mockImplementationOnce(async () => {
      setPlatformState({ loading: false, error: null, projectId: 81 });
    });
    render(<App />);
    await waitForPlatformRequest();

    expect(screen.queryByText("Loading project…")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByText("Collection is still unavailable")).toBeTruthy();
    expect(screen.getByRole("heading", { name: "Project could not be loaded" })).toBeTruthy();
    expect((screen.getByRole("button", { name: "Retry" }) as HTMLButtonElement).disabled).toBe(false);
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));

    expect(await screen.findByLabelText("Mock project platform")).toBeTruthy();
    expect(mocks.platformReload).toHaveBeenCalledTimes(2);
    expect(`${window.location.pathname}${window.location.search}${window.location.hash}`).toBe(projectUrl);
  });

  it("shows active loading before a stale collection error, then exposes the settled failure", async () => {
    setPlatformState({ loading: true });
    render(<App />);
    await waitForPlatformRequest();

    expect(screen.getByText("Loading project…")).toBeTruthy();
    expect(screen.queryByRole("heading", { name: "Project could not be loaded" })).toBeNull();
    expect(screen.queryByText("Dataset collection failed")).toBeNull();
    act(() => setPlatformState({ loading: false }));

    expect(screen.queryByText("Loading project…")).toBeNull();
    expect(screen.getByRole("heading", { name: "Project could not be loaded" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Retry" })).toBeTruthy();
  });
});

describe("App workspace selection", () => {
  it.each(["Failed to fetch", "Invalid CSRF token"])(
    "preserves the session after logout fails with %s and allows a successful retry",
    async (message) => {
      window.localStorage.setItem("al-medlit.currentAnnotatorId", "alice");
      mocks.logout.mockRejectedValueOnce(new Error(message));
      const observed = vi.fn();
      const unsubscribe = subscribeSessionChanges(observed);
      try {
        render(<App />);
        await screen.findByLabelText("Mock annotator workspace");

        fireEvent.click(screen.getByRole("button", { name: "Sign out" }));

        expect((await screen.findByRole("alert")).textContent).toContain(
          "Your session may still be active.",
        );
        expect(screen.getByLabelText("Mock annotator workspace")).toBeTruthy();
        expect(screen.queryByRole("button", { name: "Register mock user" })).toBeNull();
        expect(window.localStorage.getItem("al-medlit.currentAnnotatorId")).toBe("alice");
        expect(observed).not.toHaveBeenCalled();

        mocks.logout.mockImplementationOnce(async () => publishSessionChange(false));
        fireEvent.click(screen.getByRole("button", { name: "Retry sign out" }));

        await screen.findByLabelText("Mock index page");
        expect(window.location.pathname).toBe("/");
        expect(observed).toHaveBeenCalledWith(false);
        expect(window.localStorage.getItem("al-medlit.currentAnnotatorId")).toBeNull();
        expect(screen.queryByRole("alert")).toBeNull();
      } finally {
        unsubscribe();
      }
    },
  );

  it("keeps a pending logout visible and prevents duplicate requests", async () => {
    let resolveLogout!: () => void;
    mocks.logout.mockImplementationOnce(() => new Promise<void>((resolve) => {
      resolveLogout = resolve;
    }));
    render(<App />);
    await screen.findByLabelText("Mock annotator workspace");

    fireEvent.click(screen.getByRole("button", { name: "Sign out" }));
    fireEvent.click(screen.getByRole("button", { name: "Sign out" }));

    expect(screen.getByText("Signing out…")).toBeTruthy();
    expect(screen.getByLabelText("Mock annotator workspace")).toBeTruthy();
    expect(mocks.logout).toHaveBeenCalledTimes(1);
    await act(async () => resolveLogout());
    expect(screen.queryByText("Signing out…")).toBeNull();
  });

  it("finishes onboarding with the refreshed capability snapshot", async () => {
    mocks.getMe
      .mockRejectedValueOnce(new ApiError(401, "No active session"))
      .mockResolvedValue({
      ...me,
      memberships: [
        {
          workspace_id: 20,
          workspace_name: "New training team",
          workspace_kind: "team",
          role: "trainer",
        },
      ],
      });
    mocks.getWorkspaceCapabilities
      .mockResolvedValueOnce({
        workspace_id: 20,
        preset: "annotate",
        overrides: [],
        effective: ["annotation"],
        blocked: {},
      })
      .mockResolvedValueOnce({
        workspace_id: 20,
        preset: "train",
        overrides: [],
        effective: ["training", "lineage"],
        blocked: {},
      });

    render(<App />);
    fireEvent.click(
      await screen.findByRole("button", { name: "Open mock register" }),
    );
    fireEvent.click(
      await screen.findByRole("button", { name: "Register mock user" }),
    );
    fireEvent.click(
      await screen.findByRole("button", { name: "Complete onboarding" }),
    );

    await waitFor(() => expect(window.location.pathname).toBe("/projects"));
    expect(
      await screen.findByLabelText("Mock projects directory"),
    ).toBeTruthy();
    expect(screen.queryByRole("link", { name: "My Work" })).toBeNull();
    expect(screen.getByRole("link", { name: "Training" })).toBeTruthy();
    expect(mocks.getWorkspaceCapabilities).toHaveBeenCalledTimes(2);
  });

  it("switches memberships, persists the choice, and invalidates scoped stores", async () => {
    render(<App />);

    const selector = await screen.findByLabelText("Workspace");
    expect((selector as HTMLSelectElement).value).toBe("10");

    fireEvent.change(selector, { target: { value: "20" } });
    fireEvent.click(screen.getByRole("button", { name: "Switch workspace" }));

    await waitFor(() =>
      expect((screen.getByLabelText("Workspace") as HTMLSelectElement).value).toBe("20"),
    );
    expect(window.localStorage.getItem("al_medlit_active_workspace:7")).toBe("20");
    expect(mocks.projectState.reset).toHaveBeenCalledTimes(1);
    expect(mocks.evidenceState.reset).toHaveBeenCalledTimes(1);
    expect(mocks.getWorkspaceCapabilities).toHaveBeenCalledWith(10);
    expect(mocks.getWorkspaceCapabilities).toHaveBeenCalledWith(20);
    expect(mocks.getMe).toHaveBeenCalledTimes(2);
  });

  it("switches memberships even when the browser cannot save the workspace preference", async () => {
    render(<App />);
    const selector = await screen.findByLabelText("Workspace");
    const original = Storage.prototype.setItem;
    const denied = vi.spyOn(Storage.prototype, "setItem").mockImplementation(function (this: Storage, key, value) {
      if (key.startsWith("al_medlit_active_workspace:")) throw new Error("Storage denied");
      return original.call(this, key, value);
    });
    try {
      fireEvent.change(selector, { target: { value: "20" } });
      const confirm = screen.queryByRole("button", { name: "Switch workspace" });
      if (confirm) fireEvent.click(confirm);
      await waitFor(() => expect(mocks.getWorkspaceCapabilities).toHaveBeenCalledWith(20));
      expect(screen.getByLabelText("Workspace")).toHaveProperty("value", "20");
    } finally { denied.mockRestore(); }
  });

  it("refreshes membership changes without resetting open workspace state", async () => {
    render(<App />);
    await screen.findByLabelText("Mock annotator workspace");
    mocks.getMe.mockClear();
    act(() => publishMembershipChange());
    await waitFor(() => expect(mocks.getMe).toHaveBeenCalledOnce());
    expect(mocks.projectState.reset).not.toHaveBeenCalled();
    expect(mocks.evidenceState.reset).not.toHaveBeenCalled();
    expect(screen.getByLabelText("Mock annotator workspace")).toBeTruthy();
  });

  it("does not expose a transient not-found route while workspace capabilities load", async () => {
    let resolveTeamCapabilities: (
      value: {
        workspace_id: number;
        preset: string;
        overrides: string[];
        effective: string[];
        blocked: Record<string, string>;
      },
    ) => void = () => undefined;
    const teamCapabilities = new Promise<{
      workspace_id: number;
      preset: string;
      overrides: string[];
      effective: string[];
      blocked: Record<string, string>;
    }>((resolve) => {
      resolveTeamCapabilities = resolve;
    });
    mocks.getWorkspaceCapabilities.mockImplementation(async (workspaceId: number) => {
      if (workspaceId === 20) {
        return teamCapabilities;
      }
      return {
        workspace_id: workspaceId,
        preset: "annotation_only",
        overrides: [],
        effective: ["annotation"],
        blocked: {},
      };
    });

    render(<App />);
    await waitFor(() => expect(window.location.pathname).toBe("/my-work"));
    fireEvent.click(await screen.findByRole("link", { name: "Projects" }));
    await waitFor(() => expect(window.location.pathname).toBe("/projects"));
    fireEvent.change(screen.getByLabelText("Workspace"), {
      target: { value: "20" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Switch workspace" }));

    expect(await screen.findByText("Loading workspace…")).toBeTruthy();
    expect(window.location.pathname).toBe("/projects");
    expect(window.location.pathname).not.toBe("/not-found");

    resolveTeamCapabilities({
      workspace_id: 20,
      preset: "annotation_only",
      overrides: [],
      effective: ["annotation"],
      blocked: {},
    });
    await waitFor(() => expect(window.location.pathname).toBe("/my-work"));
  });

  it("shows personal modules and opens the stable Projects directory", async () => {
    render(<App />);

    const myWorkLink = await screen.findByRole("link", { name: "My Work" });
    const projectsLink = screen.getByRole("link", {
      name: "Projects",
    });
    expect(myWorkLink.getAttribute("aria-current")).toBe("page");
    expect(projectsLink.getAttribute("href")).toBe("/projects");

    fireEvent.click(projectsLink);

    await waitFor(() => {
      expect(window.location.pathname).toBe("/projects");
      expect(screen.getByLabelText("Mock projects directory")).toBeTruthy();
    }, { timeout: 10_000 });
    expect(
      screen.getByRole("link", { name: "Projects" }).getAttribute(
        "aria-current",
      ),
    ).toBe("page");
  });

  it("preserves the paper and annotation view when My Work loads from a saved URL", async () => {
    window.history.replaceState(null, "", "/my-work?project=81&document=42&assignment=1001&view=annotate#paper");
    render(<App />);
    await screen.findByLabelText("Mock annotator workspace");
    expect(window.location.pathname).toBe("/my-work");
    expect(window.location.search).toBe("?project=81&document=42&assignment=1001&view=annotate");
    expect(window.location.hash).toBe("#paper");
  });

  it("redirects an unauthorized team route to the role default", async () => {
    window.localStorage.setItem("al_medlit_active_workspace:7", "20");
    window.history.replaceState(null, "", "/admin/users");

    render(<App />);

    await waitFor(() => {
      expect(window.location.pathname).toBe("/my-work");
      expect(mocks.projectState.loadProjects).toHaveBeenCalledWith(
        undefined,
        true,
        20,
        true,
      );
    }, { timeout: 5_000 });
    expect(screen.getAllByRole("link", { name: "My Work" })).toHaveLength(1);
  });

  it("offers only available modules from the 404 page", async () => {
    window.history.replaceState(null, "", "/missing-page");

    render(<App />);

    expect(
      await screen.findByRole("heading", { name: "Page not found" }),
    ).toBeTruthy();
    expect(screen.getByRole("link", { name: "Open My Work" })).toBeTruthy();
    expect(
      screen.getByRole("link", { name: "Open Projects" }),
    ).toBeTruthy();
    expect(
      screen.queryByRole("link", { name: "Open Administration" }),
    ).toBeNull();
  });

  it("redirects the legacy project Models tab to the global registry", async () => {
    window.history.replaceState(
      null,
      "",
      "/projects/81/models?status=ready#versions",
    );
    Object.assign(mocks.projectState, {
      selectedProjectId: 81,
      projects: [{
        id: 81,
        name: "Model study",
        description: null,
        annotation_schema: [],
        annotation_validation_mode: "relaxed",
        tasks: [],
        settings: {},
        workspace_id: 30,
      }],
    });
    mocks.getMe.mockResolvedValue({
      ...me,
      memberships: [
        {
          workspace_id: 30,
          workspace_name: "ML team",
          workspace_kind: "team",
          role: "manager",
        },
      ],
    });
    mocks.getWorkspaceCapabilities.mockResolvedValue({
      workspace_id: 30,
      preset: "full",
      overrides: [],
      effective: ["annotation", "training"],
      blocked: {},
    });

    render(<App />);

    expect(
      await screen.findByRole("heading", { name: "Models" }),
    ).toBeTruthy();
    expect(window.location.pathname).toBe("/models");
    expect(window.location.search).toBe("?status=ready&projectId=81");
    expect(window.location.hash).toBe("#versions");
    expect(
      screen.getByRole("link", { name: "Models" }).getAttribute(
        "aria-current",
      ),
    ).toBe("page");
  });

  it("falls back from Models when the workspace lacks Training", async () => {
    window.history.replaceState(null, "", "/projects/82/models");
    Object.assign(mocks.projectState, {
      selectedProjectId: 82,
      projects: [{
        id: 82,
        name: "Review study",
        description: null,
        annotation_schema: [],
        annotation_validation_mode: "relaxed",
        tasks: [],
        settings: {},
        workspace_id: 31,
      }],
    });
    mocks.getMe.mockResolvedValue({
      ...me,
      memberships: [
        {
          workspace_id: 31,
          workspace_name: "Review team",
          workspace_kind: "team",
          role: "manager",
        },
      ],
    });

    render(<App />);

    await screen.findByLabelText("Mock annotator workspace");
    expect(window.location.pathname).toBe("/my-work");
    expect(screen.queryByRole("link", { name: "Models" })).toBeNull();
  });

  it("gives a team trainer all inherited functional workspaces", async () => {
    window.history.replaceState(null, "", "/training/new");
    mocks.getMe.mockResolvedValue({
      ...me,
      memberships: [
        {
          workspace_id: 40,
          workspace_name: "Training team",
          workspace_kind: "team",
          role: "trainer",
        },
      ],
    });
    mocks.getWorkspaceCapabilities.mockResolvedValue({
      workspace_id: 40,
      preset: "annotate_train",
      overrides: [],
      effective: ["annotation", "training"],
      blocked: {},
    });

    render(<App />);

    await screen.findByLabelText("Mock training workspace");
    expect(mocks.projectState.loadProjects).toHaveBeenCalledWith(
      undefined,
      true,
      40,
      false,
    );
    expect(
      ["My Work", "Projects", "Training", "Models"].map(
        (name) => screen.getByRole("link", { name }).getAttribute("href"),
      ),
    ).toEqual(["/my-work", "/projects", "/training", "/models"]);
    expect(screen.queryByRole("link", { name: "Workspace settings" })).toBeNull();
    expect(screen.queryByRole("link", { name: "Administration" })).toBeNull();
  });

  it("passes the canonical training run parameter through the nested route", async () => {
    window.history.replaceState(
      null,
      "",
      "/training/runs/73?projectId=81#metrics",
    );
    mocks.getWorkspaceCapabilities.mockResolvedValue({
      workspace_id: 10,
      preset: "annotate_train",
      overrides: [],
      effective: ["annotation", "training"],
      blocked: {},
    });

    render(<App />);

    const workspace = await screen.findByLabelText("Mock training workspace");
    expect(workspace.getAttribute("data-run-id")).toBe("73");
    expect(screen.getByText("run-detail")).toBeTruthy();
    expect(window.location.search).toBe("?projectId=81");
    expect(window.location.hash).toBe("#metrics");
  });

  it("preserves focus and announcements for query and hash history", async () => {
    window.history.replaceState(
      null,
      "",
      "/training?status=queued#runs",
    );
    mocks.getWorkspaceCapabilities.mockResolvedValue({
      workspace_id: 10,
      preset: "train",
      overrides: [],
      effective: ["training", "lineage"],
      blocked: {},
    });

    render(<App />);

    const heading = await screen.findByRole("heading", { name: "Training" });
    await waitFor(() => {
      expect(document.title).toBe("Training | AL-MedLit");
      expect(
        screen.getByText(
          "Training loaded.",
        ),
      ).toBeTruthy();
      expect(document.activeElement).toBe(heading);
    });

    const trainingLink = screen.getByRole("link", { name: "Training" });
    trainingLink.focus();
    document.title = "Stale title";
    act(() => {
      window.history.pushState(
        null,
        "",
        "/training?status=running#metrics",
      );
      window.dispatchEvent(new PopStateEvent("popstate"));
    });

    await waitFor(() => {
      expect(window.location.search).toBe("?status=running");
      expect(document.title).toBe("Training | AL-MedLit");
      expect(
        screen.getByText(
          "Training loaded.",
        ),
      ).toBeTruthy();
      expect(document.activeElement).toBe(trainingLink);
    });

    screen.getByRole("link", { name: "Training" }).focus();
    document.title = "Stale title";
    act(() => window.history.back());

    await waitFor(() => {
      expect(window.location.search).toBe("?status=queued");
      expect(window.location.hash).toBe("#runs");
      expect(document.title).toBe("Training | AL-MedLit");
      expect(
        screen.getByText(
          "Training loaded.",
        ),
      ).toBeTruthy();
      expect(document.activeElement).toBe(trainingLink);
    });
  });

  it("passes model and version parameters through the nested registry route", async () => {
    window.history.replaceState(null, "", "/models/31/versions/47");
    mocks.getWorkspaceCapabilities.mockResolvedValue({
      workspace_id: 10,
      preset: "annotate_train",
      overrides: [],
      effective: ["annotation", "training"],
      blocked: {},
    });

    render(<App />);

    const workspace = await screen.findByLabelText("Mock models workspace");
    expect(workspace.getAttribute("data-model-id")).toBe("31");
    expect(workspace.getAttribute("data-version-id")).toBe("47");
    expect(screen.getByText("version")).toBeTruthy();
  });

  it("does not fetch manager-only legacy project data for a Trainer", async () => {
    window.history.replaceState(null, "", "/projects/81/overview");
    Object.assign(mocks.projectState, {
      selectedProjectId: 81,
      projects: [{
        id: 81,
        name: "Trainer-readable project",
        description: null,
        annotation_schema: [],
        annotation_validation_mode: "relaxed",
        tasks: [],
        settings: {
          modules: ["data", "train", "models", "activity"],
        },
        workspace_id: 40,
      }],
    });
    mocks.getMe.mockResolvedValue({
      ...me,
      memberships: [
        {
          workspace_id: 40,
          workspace_name: "Training team",
          workspace_kind: "team",
          role: "trainer",
        },
      ],
    });
    mocks.getWorkspaceCapabilities.mockResolvedValue({
      workspace_id: 40,
      preset: "train",
      overrides: [],
      effective: ["training", "lineage"],
      blocked: {},
    });

    render(<App />);

    await screen.findByLabelText("Mock project platform");
    expect(mocks.projectState.loadProjectData).not.toHaveBeenCalled();
  });

  it("uses the canonical route project for reads and writes across history navigation", async () => {
    window.history.replaceState(null, "", "/projects/81/data");
    Object.assign(mocks.projectState, {
      selectedProjectId: 82,
      projects: [
        {
          id: 81,
          name: "Route-owned project",
          description: null,
          annotation_schema: [],
          annotation_validation_mode: "relaxed",
          tasks: [],
          settings: { modules: ["data", "activity"] },
          workspace_id: 10,
        },
        {
          id: 82,
          name: "Previously selected project",
          description: null,
          annotation_schema: [],
          annotation_validation_mode: "relaxed",
          tasks: [],
          settings: { modules: ["data", "activity"] },
          workspace_id: 10,
        },
      ],
    });

    render(<App />);

    let project = await screen.findByLabelText("Mock project platform");
    expect(project.getAttribute("data-project-id")).toBe("81");
    await waitFor(() =>
      expect(mocks.projectState.loadProjectData).toHaveBeenCalledWith(
        81,
        false,
        "all",
      ),
    );
    expect(mocks.projectState.loadProjectData).not.toHaveBeenCalledWith(
      82,
      expect.anything(),
      expect.anything(),
    );

    fireEvent.click(screen.getByRole("button", { name: "Update mock project" }));
    await waitFor(() =>
      expect(mocks.updateProject).toHaveBeenLastCalledWith(
        81,
        { name: "Route-owned project updated" },
      ),
    );

    act(() => {
      window.history.pushState(null, "", "/projects/82/data");
      window.dispatchEvent(new PopStateEvent("popstate"));
    });
    project = await screen.findByLabelText("Mock project platform");
    await waitFor(() =>
      expect(project.getAttribute("data-project-id")).toBe("82"),
    );
    fireEvent.click(screen.getByRole("button", { name: "Update mock project" }));
    await waitFor(() =>
      expect(mocks.updateProject).toHaveBeenLastCalledWith(
        82,
        { name: "Previously selected project updated" },
      ),
    );

    act(() => window.history.back());
    await waitFor(() => expect(window.location.pathname).toBe("/projects/81/data"));
    await waitFor(() => expect(
      screen.getByLabelText("Mock project platform").getAttribute(
        "data-project-id",
      ),
    ).toBe("81"));

    act(() => window.history.forward());
    await waitFor(() => expect(window.location.pathname).toBe("/projects/82/data"));
    await waitFor(() => expect(
      screen.getByLabelText("Mock project platform").getAttribute(
        "data-project-id",
      ),
    ).toBe("82"));
  });

  it("shows system Administration only to a deployment superuser", async () => {
    window.history.replaceState(null, "", "/admin/health");
    mocks.getMe.mockResolvedValue({
      ...me,
      user: { ...me.user, is_superuser: true },
      memberships: [
        {
          workspace_id: 50,
          workspace_name: "Operations",
          workspace_kind: "team",
          role: "admin",
        },
      ],
    });
    mocks.getWorkspaceCapabilities.mockResolvedValue({
      workspace_id: 50,
      preset: "full",
      overrides: [],
      effective: ["annotation", "training"],
      blocked: {},
    });

    render(<App />);

    await screen.findByLabelText("Mock system administration");
    expect(
      screen.getByRole("link", { name: "Administration" }).getAttribute(
        "aria-current",
      ),
    ).toBe("page");
    expect(screen.getByRole("link", { name: "Workspace settings" })).toBeTruthy();
  });

  it("resolves a direct assigned-round URL to its owning project", async () => {
    window.history.replaceState(null, "", "/my-work/rounds/71");

    render(<App />);

    await waitFor(() =>
      expect(mocks.getRoundWorkContext).toHaveBeenCalledWith(71, 10),
    );
    expect(mocks.projectState.setSelectedProjectId).toHaveBeenCalledWith(81);
    expect(
      await screen.findByLabelText("Mock round workbench"),
    ).toBeTruthy();
    expect(
      mocks.usePlatformProject.mock.calls.some(
        ([projectId, , enabled]) => projectId !== null || enabled === true,
      ),
    ).toBe(false);
    expect(window.location.pathname).toBe("/my-work/rounds/71");
  });

  it.each(["/my-work?project=1", "/my-work/rounds/1?view=annotate"])(
    "composes paper work with task inventory only on the overview at %s",
    async (path) => {
      window.history.replaceState(null, "", path);
      const project = { id: 1, name: "Tucatinib screening project", description: null,
        annotation_schema: { labels: {} }, annotation_validation_mode: "relaxed", tasks: [],
        workflow_task_count: 2, workflow_round_count: 1, settings: { modules: ["data", "annotate", "models", "train", "activity"] }, workspace_id: 10 };
      const context = {
        project: { id: 1, name: project.name },
        round: { id: 1, project_id: 1, name: "Tucatinib screening project papers annotation", sequence: 1, dataset_version_id: 1,
          task_version_id: 1, assistance_policy: "blind", feedback_available: false, status: "open", opened_at: null, closed_at: null },
        task: { id: 1, key: "paper_classification_1", name: "Paper relevance" },
        task_version: { id: 1, project_id: 1, task_definition_id: 1, version_number: 1, task_kind: "classification",
          input_schema: { type: "object", required: ["text"], properties: { text: { type: "string", minLength: 1 } } },
          output_schema: { type: "string", enum: ["in vitro", "clinical", "not relevance"] },
          label_rules: { values: ["in vitro", "clinical", "not relevance"], closed_set: true }, annotation_ui: { preset: "classification" },
          metrics: ["macro_f1", "precision", "recall", "accuracy"], trainer_compatibility: ["tfidf_logistic_regression", "transformer_sequence_classification"], content_hash: "live-task-contract" },
        cycle: null, guideline: null,
      };
      Object.assign(mocks.projectState, { projects: [project], selectedProjectId: 1 });
      mocks.projectState.loadProjects.mockResolvedValue(1);
      mocks.getRoundWorkContext.mockResolvedValue(context);
      mocks.listWorkspaceRoundWorkContexts.mockResolvedValue([context]);

      render(<App />);

      const editor = await screen.findByLabelText("Mock paper annotation workspace");
      expect(editor.getAttribute("data-round-id")).toBe("1");
      expect(screen.queryByLabelText("Mock round workbench")).toBeNull();
      expect(screen.queryByLabelText("Mock annotator workspace")).toBeNull();
      if (path.startsWith("/my-work?")) {
        const inventory = screen.getByLabelText("Mock saved annotation tasks");
        expect(inventory.getAttribute("data-task-count")).toBe("2");
        expect(inventory.getAttribute("data-read-all")).toBe("true");
        expect(editor.contains(inventory)).toBe(true);
        expect(screen.getAllByRole("combobox", { name: "Project" })).toHaveLength(1);
      } else {
        expect(screen.queryByLabelText("Mock saved annotation tasks")).toBeNull();
        expect(screen.queryByRole("combobox", { name: "Project" })).toBeNull();
      }
    },
  );

  it("loads My Work rounds from the assignment-scoped workspace endpoint", async () => {
    window.history.replaceState(null, "", "/my-work");
    const context = await mocks.getRoundWorkContext(71);
    mocks.getRoundWorkContext.mockClear();
    mocks.listWorkspaceRoundWorkContexts.mockResolvedValue([context]);

    render(<App />);

    await waitFor(() =>
      expect(mocks.listWorkspaceRoundWorkContexts).toHaveBeenCalledWith(10),
    );
    await waitFor(() => expect(
      screen
        .getByLabelText("Mock annotator workspace")
        .getAttribute("data-round-contexts"),
    ).toBe("71"));
    expect(mocks.getRoundWorkContext).not.toHaveBeenCalled();
    expect(
      mocks.usePlatformProject.mock.calls.some(
        ([projectId, , enabled]) => projectId !== null || enabled === true,
      ),
    ).toBe(false);
  });

  it("retains the round queue while navigating between My Work and a round", async () => {
    window.history.replaceState(null, "", "/my-work");
    render(<App />);
    await screen.findByLabelText("Mock annotator workspace");
    await waitFor(() => expect(mocks.listWorkspaceRoundWorkContexts).toHaveBeenCalledTimes(1));
    act(() => {
      window.history.pushState(null, "", "/my-work/rounds/71");
      window.dispatchEvent(new PopStateEvent("popstate"));
    });
    await screen.findByLabelText("Mock round workbench");
    act(() => {
      window.history.pushState(null, "", "/my-work");
      window.dispatchEvent(new PopStateEvent("popstate"));
    });
    await screen.findByLabelText("Mock annotator workspace");
    expect(mocks.listWorkspaceRoundWorkContexts).toHaveBeenCalledTimes(1);
  });

  it("removes a closed round from the retained queue after a round refresh", async () => {
    const context = await mocks.getRoundWorkContext(71);
    mocks.getRoundWorkContext.mockClear();
    mocks.listWorkspaceRoundWorkContexts.mockResolvedValue([context]);
    window.history.replaceState(null, "", "/my-work/rounds/71");
    render(<App />);
    await screen.findByLabelText("Mock round workbench");
    await waitFor(() => expect(mocks.listWorkspaceRoundWorkContexts).toHaveBeenCalledTimes(1));
    mocks.getRoundWorkContext.mockResolvedValue({ ...context, round: { ...context.round, status: "closed" } });
    fireEvent.click(screen.getByRole("button", { name: "Refresh round" }));
    await waitFor(() => expect(mocks.getRoundWorkContext).toHaveBeenCalledTimes(2));
    await act(async () => { await Promise.resolve(); });
    act(() => {
      window.history.pushState(null, "", "/my-work");
      window.dispatchEvent(new PopStateEvent("popstate"));
    });
    expect((await screen.findByLabelText("Mock annotator workspace")).getAttribute("data-round-contexts")).toBe("");
    expect(mocks.listWorkspaceRoundWorkContexts).toHaveBeenCalledTimes(1);
  });

  it("keeps the real system administration URL and location state for superusers", async () => {
    window.history.replaceState(
      null,
      "",
      "/admin/users?tab=members#invite",
    );
    mocks.getMe.mockResolvedValue({
      ...me,
      user: { ...me.user, is_superuser: true },
      memberships: [
        {
          workspace_id: 60,
          workspace_name: "Research administration",
          workspace_kind: "team",
          role: "admin",
        },
      ],
    });

    render(<App />);

    await screen.findByLabelText("Mock system administration");
    expect(window.location.pathname).toBe("/admin/users");
    expect(window.location.search).toBe("?tab=members");
    expect(window.location.hash).toBe("#invite");
  });

  it("defaults exact admin URLs for a superuser without a workspace membership", async () => {
    window.history.replaceState(null, "", "/admin");
    mocks.getMe.mockResolvedValue({
      ...me,
      user: { ...me.user, is_superuser: true },
      memberships: [],
    });

    render(<App />);

    await screen.findByLabelText("Mock system administration");
    await waitFor(() => expect(window.location.pathname).toBe("/admin/users"));
  });

  it("preserves an invite URL when a stored session token is stale", async () => {
    window.history.replaceState(null, "", "/invites/invite-token?source=test#accept");
    mocks.getMe.mockRejectedValueOnce(new ApiError(401, "Invalid bearer token"));

    render(<App />);

    const page = await screen.findByLabelText("Mock invite acceptance");
    expect(page.getAttribute("data-token")).toBe("invite-token");
    expect(page.getAttribute("data-signed-in")).toBe("false");
    expect(window.location.pathname).toBe("/invites/invite-token");
    expect(window.location.search).toBe("?source=test");
    expect(window.location.hash).toBe("#accept");
  });

  it("preserves an account-action URL when a stored session token is stale", async () => {
    window.history.replaceState(null, "", "/account-actions/reset-token");
    mocks.getMe.mockRejectedValueOnce(new ApiError(401, "Invalid bearer token"));

    render(<App />);

    const page = await screen.findByLabelText("Mock account action");
    expect(page.getAttribute("data-token")).toBe("reset-token");
    expect(window.location.pathname).toBe("/account-actions/reset-token");
  });

  it.each([
    { path: "/admin/unknown", isSuperuser: false },
    { path: "/admin/users/extra", isSuperuser: false },
    { path: "/admin/unknown", isSuperuser: true },
  ])("renders 404 instead of SystemAdministration at $path (isSuperuser=$isSuperuser)", async ({ path, isSuperuser }) => {
    window.history.replaceState(null, "", path);
    mocks.getMe.mockResolvedValue({
      ...me,
      user: { ...me.user, is_superuser: isSuperuser },
      memberships: [
        {
          workspace_id: 10,
          workspace_name: "Personal",
          workspace_kind: "individual",
          role: "admin",
        },
      ],
    });

    render(<App />);

    expect(
      await screen.findByRole("heading", { name: "Page not found" }),
    ).toBeTruthy();
    expect(screen.queryByLabelText("Mock system administration")).toBeNull();
    expect(document.title).toBe("Page not found | AL-MedLit");
    if (!isSuperuser) {
      expect(
        screen.queryByRole("link", { name: "Open Administration" }),
      ).toBeNull();
    }
  });

  it("blocks legacy /projects/:id/train for users lacking Training access", async () => {
    window.history.replaceState(
      null,
      "",
      "/projects/81/train?status=running#runs",
    );
    Object.assign(mocks.projectState, {
      selectedProjectId: null,
      projects: [{
        id: 81,
        name: "Annotation study",
        description: null,
        annotation_schema: [],
        annotation_validation_mode: "relaxed",
        tasks: [],
        settings: {},
        workspace_id: 20,
      }],
    });
    mocks.getMe.mockResolvedValue({
      ...me,
      memberships: [
        {
          workspace_id: 20,
          workspace_name: "Annotation team",
          workspace_kind: "team",
          role: "annotator",
        },
      ],
    });

    render(<App />);

    await screen.findByLabelText("Mock annotator workspace");
    expect(screen.queryByLabelText("Mock training workspace")).toBeNull();
    expect(window.location.pathname).toBe("/my-work");
    expect(window.location.search).toBe("?status=running");
    expect(window.location.hash).toBe("#runs");
    expect(mocks.projectState.setSelectedProjectId).not.toHaveBeenCalledWith(81);
    expect(
      screen.queryByText("Training is now an independent workspace. Training loaded."),
    ).toBeNull();
    expect(
      screen.getByText(
        "That destination is unavailable in this workspace. Your default workspace loaded.",
      ),
    ).toBeTruthy();
  });

  it("redirects legacy /projects/:id/train for trainers with Training capability", async () => {
    window.history.replaceState(
      null,
      "",
      "/projects/81/train?status=running#runs",
    );
    mocks.getMe.mockResolvedValue({
      ...me,
      memberships: [
        {
          workspace_id: 40,
          workspace_name: "Training team",
          workspace_kind: "team",
          role: "trainer",
        },
      ],
    });
    mocks.getWorkspaceCapabilities.mockResolvedValue({
      workspace_id: 40,
      preset: "annotate_train",
      overrides: [],
      effective: ["annotation", "training"],
      blocked: {},
    });

    render(<App />);

    await screen.findByLabelText("Mock training workspace");
    expect(window.location.pathname).toBe("/training");
    expect(window.location.search).toBe("?status=running&projectId=81");
    expect(window.location.hash).toBe("#runs");
  });

  it("resets workspace state and invalidates stale membership refreshes on signed-in invite acceptance", async () => {
    window.history.replaceState(null, "", "/my-work");
    render(<App />);
    await screen.findByLabelText("Mock annotator workspace");
    expect((screen.getByLabelText("Workspace") as HTMLSelectElement).value).toBe("10");

    act(() => {
      window.history.pushState(null, "", "/invites/team-invite");
      window.dispatchEvent(new PopStateEvent("popstate"));
    });
    const invitation = await screen.findByLabelText("Mock invite acceptance");
    expect(invitation.getAttribute("data-signed-in")).toBe("true");

    let resolveStaleRefresh!: (value: typeof me) => void;
    const staleRefresh = new Promise<typeof me>((resolve) => {
      resolveStaleRefresh = resolve;
    });
    mocks.getMe.mockClear();
    mocks.projectState.reset.mockClear();
    mocks.evidenceState.reset.mockClear();
    mocks.projectState.setError.mockClear();
    mocks.getMe
      .mockImplementationOnce(() => staleRefresh)
      .mockResolvedValueOnce(me);

    act(() => {
      publishMembershipChange();
      fireEvent.click(screen.getByRole("button", { name: "Complete mock invite" }));
    });

    await screen.findByLabelText("Mock annotator workspace");
    expect((screen.getByLabelText("Workspace") as HTMLSelectElement).value).toBe("20");
    expect(mocks.projectState.reset).toHaveBeenCalledTimes(1);
    expect(mocks.evidenceState.reset).toHaveBeenCalledTimes(1);
    expect(mocks.getWorkspaceCapabilities).toHaveBeenLastCalledWith(20);

    await act(async () => {
      resolveStaleRefresh({
        ...me,
        memberships: [me.memberships[0]],
      });
      await staleRefresh;
    });

    expect((screen.getByLabelText("Workspace") as HTMLSelectElement).value).toBe("20");
    expect(
      mocks.projectState.setError.mock.calls.filter(([message]) => message !== null),
    ).toEqual([]);
  });

  it("shows the public index page at / when signed out and supports / <-> /login navigation", async () => {
    mocks.getMe.mockRejectedValueOnce(new ApiError(401, "Sign in required"));
    render(<App />);

    await screen.findByLabelText("Mock index page");
    expect(document.title).toBe("AL-MedLit — Active Learning for Biomedical NLP");
    expect(screen.queryByLabelText("Mock login page")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Open mock login" }));
    const loginPage = await screen.findByLabelText("Mock login page");
    expect(window.location.pathname).toBe("/login");
    expect(loginPage.getAttribute("data-initial-mode")).toBe("login");
    expect(document.title).toBe("Sign in | AL-MedLit");

    fireEvent.click(screen.getByRole("button", { name: "Back to overview" }));
    await screen.findByLabelText("Mock index page");
    expect(window.location.pathname).toBe("/");

    fireEvent.click(screen.getByRole("button", { name: "Open mock login" }));
    fireEvent.click(await screen.findByRole("button", { name: "Sign in mock user" }));

    await screen.findByLabelText("Mock annotator workspace");
    expect(window.location.pathname).toBe("/my-work");
    expect(window.location.search).toBe("");
  });

  it("opens /login?mode=register from the index page and strips mode after sign-in", async () => {
    mocks.getMe.mockRejectedValueOnce(new ApiError(401, "Sign in required"));
    render(<App />);

    fireEvent.click(await screen.findByRole("button", { name: "Open mock register" }));
    const loginPage = await screen.findByLabelText("Mock login page");
    expect(`${window.location.pathname}${window.location.search}`).toBe("/login?mode=register");
    expect(loginPage.getAttribute("data-initial-mode")).toBe("register");

    fireEvent.click(screen.getByRole("button", { name: "Sign in mock user" }));
    await screen.findByLabelText("Mock annotator workspace");
    expect(window.location.pathname).toBe("/my-work");
    expect(window.location.search).toBe("");
  });

  it("redirects an authenticated visit to /login?mode=register without leaking query params", async () => {
    window.history.replaceState(null, "", "/login?mode=register");
    render(<App />);

    await screen.findByLabelText("Mock annotator workspace");
    expect(window.location.pathname).toBe("/my-work");
    expect(window.location.search).toBe("");
    expect(screen.queryByRole("heading", { name: "Page not found" })).toBeNull();
  });

  it("renders a working skip link on invite and account-action session-check and error screens", async () => {
    // 1. Invite route while session check is pending, then fails with 503
    let rejectInviteMe!: (error: Error) => void;
    mocks.getMe.mockImplementationOnce(
      () => new Promise((_, reject) => {
        rejectInviteMe = reject;
      }),
    );
    window.history.replaceState(null, "", "/invites/skip-link-token");
    const first = render(<App />);

    const pendingInviteSkip = screen.getByRole("link", { name: "Skip to main content" });
    expect(pendingInviteSkip.getAttribute("href")).toBe("#main-content");
    fireEvent.click(pendingInviteSkip);
    expect(document.activeElement).toBe(document.getElementById("main-content"));

    rejectInviteMe(new ApiError(503, "Service unavailable"));
    await screen.findByRole("heading", { name: "Cannot reach server" });
    const errorInviteSkip = screen.getByRole("link", { name: "Skip to main content" });
    errorInviteSkip.focus();
    fireEvent.click(errorInviteSkip);
    expect(document.activeElement).toBe(document.getElementById("main-content"));
    first.unmount();

    // 2. Account-action route while session check is pending, then fails with 503
    let rejectAccountMe!: (error: Error) => void;
    mocks.getMe.mockImplementationOnce(
      () => new Promise((_, reject) => {
        rejectAccountMe = reject;
      }),
    );
    window.history.replaceState(null, "", "/account-actions/skip-link-token");
    render(<App />);

    const pendingAccountSkip = screen.getByRole("link", { name: "Skip to main content" });
    expect(pendingAccountSkip.getAttribute("href")).toBe("#main-content");
    fireEvent.click(pendingAccountSkip);
    expect(document.activeElement).toBe(document.getElementById("main-content"));

    rejectAccountMe(new ApiError(503, "Service unavailable"));
    await screen.findByRole("heading", { name: "Cannot reach server" });
    const errorAccountSkip = screen.getByRole("link", { name: "Skip to main content" });
    errorAccountSkip.focus();
    fireEvent.click(errorAccountSkip);
    expect(document.activeElement).toBe(document.getElementById("main-content"));
  });

  it("does not overwrite stored workspace preference on failed switch and offers WorkspaceSwitcher recovery", async () => {
    render(<App />);

    const selector = await screen.findByLabelText("Workspace");
    expect((selector as HTMLSelectElement).value).toBe("10");
    expect(window.localStorage.getItem("al_medlit_active_workspace:7")).toBe("10");

    // Switching to workspace 20 fails during capability load.
    mocks.getWorkspaceCapabilities.mockImplementationOnce(async () => {
      throw new ApiError(503, "Workspace capabilities unavailable");
    });

    fireEvent.change(selector, { target: { value: "20" } });
    fireEvent.click(screen.getByRole("button", { name: "Switch workspace" }));

    await screen.findByRole("heading", { name: "Cannot reach server" });

    // Stored preference must remain the last working workspace (10), not 20.
    expect(window.localStorage.getItem("al_medlit_active_workspace:7")).toBe("10");

    // Recovery screen exposes WorkspaceSwitcher so the user can switch back to workspace 10.
    const recoverySelector = screen.getByLabelText("Workspace") as HTMLSelectElement;
    expect(recoverySelector.disabled).toBe(false);
    fireEvent.change(recoverySelector, { target: { value: "10" } });
    fireEvent.click(screen.getByRole("button", { name: "Switch workspace" }));

    await screen.findByLabelText("Mock annotator workspace");
    expect((screen.getByLabelText("Workspace") as HTMLSelectElement).value).toBe("10");
    expect(window.localStorage.getItem("al_medlit_active_workspace:7")).toBe("10");
  });
});
