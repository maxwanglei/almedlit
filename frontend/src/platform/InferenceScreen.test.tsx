// @vitest-environment jsdom

import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import InferenceScreen from "./InferenceScreen";
import { EMPTY_PLATFORM_PROJECT_DATA, type PlatformProjectData } from "./types";
import type { PredictionRun } from "./predictionApi";
import { publishSessionChange } from "@/auth/session";

const mocks = vi.hoisted(() => ({ list: vi.fn(), create: vi.fn(), results: vi.fn(), review: vi.fn(), retry: vi.fn(), download: vi.fn() }));
vi.mock("./predictionApi", () => ({
  listPredictionRuns: mocks.list, createPredictionRun: mocks.create,
  getPredictionResults: mocks.results, createPredictionReview: mocks.review,
  retryPredictionRun: mocks.retry,
  downloadPredictions: mocks.download,
  predictionDownloadUrl: (project: number, run: number, format: string) => `/api/projects/${project}/prediction-runs/${run}/download?format=${format}`,
}));

const run: PredictionRun = { id: 91, project_id: 7, name: "Tucatinib predictions", dataset_version_id: 22, task_version_id: 12, model_version_id: 81, status: "completed", result_count: 3, failure_reason: null, completed_at: null };
const data: PlatformProjectData = {
  ...EMPTY_PLATFORM_PROJECT_DATA,
  datasets: [{ id: 2, project_id: 7, name: "Tucatinib papers", description: null, source_type: "project_corpus" }],
  datasetVersions: [{ id: 22, project_id: 7, dataset_id: 2, version_number: 1, item_count: 3, source_uri: null, source_revision: "abc", source_format: "jsonl", data_schema: {}, provenance: {}, license_info: {}, content_hash: "abc", artifact_package_id: null }],
  taskVersions: [{ id: 12, project_id: 7, task_definition_id: 1, version_number: 1, task_kind: "classification", input_schema: {}, output_schema: {}, label_rules: {}, annotation_ui: {}, metrics: [], trainer_compatibility: [], content_hash: "task" }],
  models: [{ id: 8, project_id: 7, name: "Study classifier", description: null, lifecycle_status: "active" }],
  modelVersions: [{ id: 81, project_id: 7, registered_model_id: 8, version_number: 1, parent_version_id: null, task_version_id: 12, training_dataset_version_id: null, family: "conventional_ml", framework: "scikit-learn", base_model: {}, training_method: "supervised", recipe_key: "tfidf_logistic_regression", recipe_version: "1", parameters: {}, metrics: {}, runtime_digest: "runtime", content_hash: "model", checkpoint_package_id: 1 }],
};
const rows = [
  { dataset_item_id: 101, stable_key: "PMID-1", title: "First paper", text: "Evidence", prediction: "positive", confidence: 0.9, uncertainty: 0.1, already_submitted: false, protected: false },
  { dataset_item_id: 102, stable_key: "PMID-2", title: "Submitted paper", text: "Evidence", prediction: "negative", confidence: 0.8, uncertainty: 0.2, already_submitted: true, protected: false },
  { dataset_item_id: 103, stable_key: "PMID-3", title: "Holdout paper", text: "Evidence", prediction: "positive", confidence: 0.7, uncertainty: 0.3, already_submitted: false, protected: true },
];

beforeEach(() => {
  vi.clearAllMocks();
  sessionStorage.clear();
  window.history.replaceState({}, "", "/projects/7/inference");
  mocks.list.mockResolvedValue([]);
  mocks.results.mockResolvedValue({ items: rows, total: 3, offset: 0, limit: 50 });
});
afterEach(() => { cleanup(); vi.useRealTimers(); });

const mount = (overrides: Partial<React.ComponentProps<typeof InferenceScreen>> = {}) => render(<InferenceScreen projectId={7} data={data} currentUserId={1} canReview onNavigate={(path) => window.history.pushState({}, "", path)} onOpenRound={vi.fn()} onRefresh={vi.fn().mockResolvedValue(undefined)} {...overrides} />);

describe("Standalone inference", () => {
  it("discards a late created prediction after logout", async () => {
    sessionStorage.setItem("prediction-draft:7", JSON.stringify({ name: run.name, datasetVersionId: 22, modelVersionId: 81, step: 2 }));
    let resolveCreate!: (value: PredictionRun) => void;
    mocks.create.mockReturnValue(new Promise<PredictionRun>((resolve) => { resolveCreate = resolve; }));
    const onNavigate = vi.fn();
    const rendered = mount({ onNavigate });
    await screen.findByText("No prediction runs yet");
    fireEvent.click(screen.getByRole("button", { name: "Run predictions" }));
    expect(mocks.create).toHaveBeenCalledTimes(1);
    publishSessionChange(false);
    rendered.unmount();
    await act(async () => { resolveCreate(run); });
    expect(onNavigate).not.toHaveBeenCalled();
    expect(sessionStorage.getItem("prediction-draft:7")).toBeNull();
  });

  it("announces export failures instead of downloading an error response", async () => {
    window.history.replaceState({}, "", "/projects/7/inference?predictionRunId=91");
    mocks.list.mockResolvedValue([run]);
    mocks.download.mockRejectedValue(new Error("Prediction export is unavailable. Retry later."));
    mount();
    fireEvent.click(await screen.findByRole("link", { name: "Download CSV" }));
    expect((await screen.findByRole("alert")).textContent).toContain("Retry later");
    expect(mocks.download).toHaveBeenCalledWith(7, 91, "csv");
  });

  it("preserves request identity after a failed create and preselects the source link", async () => {
    window.history.replaceState({}, "", "/projects/7/inference?datasetVersionId=22");
    mocks.create.mockRejectedValueOnce(new Error("Connection interrupted")).mockResolvedValueOnce({ ...run, status: "queued" });
    mount();
    await screen.findByText("No prediction runs yet");
    expect((screen.getByLabelText("Source dataset") as HTMLSelectElement).value).toBe("22");
    fireEvent.click(screen.getByRole("button", { name: "Continue to model" }));
    fireEvent.change(screen.getByLabelText("Prediction name"), { target: { value: "Tucatinib predictions" } });
    fireEvent.change(screen.getByLabelText("Trained model"), { target: { value: "81" } });
    fireEvent.click(screen.getByRole("button", { name: "Review predictions" }));
    fireEvent.click(screen.getByRole("button", { name: "Run predictions" }));
    await screen.findByRole("alert");
    fireEvent.click(screen.getByRole("button", { name: "Run predictions" }));
    await waitFor(() => expect(mocks.create).toHaveBeenCalledTimes(2));
    expect(mocks.create.mock.calls[0][1].request_key).toBe(mocks.create.mock.calls[1][1].request_key);
    expect(mocks.create.mock.calls[1][1].dataset_version_id).toBe(22);
  });

  it("excludes protected and submitted results, then opens a pinned original-item review", async () => {
    mocks.list.mockResolvedValue([run]);
    mocks.review.mockResolvedValue({ round_id: 55, item_count: 1, excluded_submitted: 0, excluded_protected: 0 });
    const onOpenRound = vi.fn();
    mount({ onOpenRound });
    fireEvent.click(await screen.findByRole("button", { name: "View results" }));
    await screen.findByText("First paper");
    expect((screen.getByLabelText("Review PMID-2") as HTMLInputElement).disabled).toBe(true);
    expect((screen.getByLabelText("Review PMID-3") as HTMLInputElement).disabled).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "Select eligible results on this page" }));
    fireEvent.click(screen.getByRole("button", { name: "Create review round" }));
    await waitFor(() => expect(onOpenRound).toHaveBeenCalledWith(55));
    expect(mocks.review.mock.calls[0][2]).toMatchObject({ dataset_item_ids: [101], include_submitted: false });
    expect(screen.getByRole("link", { name: "Download CSV" }).getAttribute("href")).toContain("/91/download?format=csv");
  });

  it("restores a completed run from its URL and allows explicit submitted re-review", async () => {
    window.history.replaceState({}, "", "/projects/7/inference?predictionRunId=91");
    mocks.list.mockResolvedValue([run]);
    mount();
    await screen.findByText("First paper");
    fireEvent.click(screen.getByLabelText("Include previously submitted annotations for another review"));
    expect((screen.getByLabelText("Review PMID-2") as HTMLInputElement).disabled).toBe(false);
    expect((screen.getByLabelText("Review PMID-3") as HTMLInputElement).disabled).toBe(true);
  });

  it("stops polling after unmount", async () => {
    vi.useFakeTimers();
    mocks.list.mockResolvedValue([{ ...run, status: "running" }]);
    const rendered = mount();
    await act(async () => { await Promise.resolve(); });
    await act(async () => { await vi.advanceTimersByTimeAsync(3_000); });
    expect(mocks.list).toHaveBeenCalledTimes(2);
    rendered.unmount();
    await act(async () => { await vi.advanceTimersByTimeAsync(6_000); });
    expect(mocks.list).toHaveBeenCalledTimes(2);
  });

  it("restores a retryable prediction draft and request key after remount", async () => {
    sessionStorage.setItem("prediction-draft:7", JSON.stringify({ name: "Tucatinib predictions", datasetVersionId: 22, modelVersionId: 81, step: 2, request: { fingerprint: JSON.stringify({ name: "Tucatinib predictions", dataset_version_id: 22, model_version_id: 81 }), key: "persisted-request-key" } }));
    mocks.create.mockResolvedValue({ ...run, status: "queued" });
    mount();
    await screen.findByText("No prediction runs yet");
    fireEvent.click(screen.getByRole("button", { name: "Run predictions" }));
    await waitFor(() => expect(mocks.create).toHaveBeenCalled());
    expect(mocks.create.mock.calls[0][1].request_key).toBe("persisted-request-key");
  });

  it("restores run selection on browser history navigation", async () => {
    mocks.list.mockResolvedValue([run]);
    mount();
    await screen.findByRole("button", { name: "View results" });
    await act(async () => {
      window.history.pushState({}, "", "/projects/7/inference?predictionRunId=91");
      window.dispatchEvent(new PopStateEvent("popstate"));
    });
    await screen.findByText("First paper");
    await act(async () => {
      window.history.pushState({}, "", "/projects/7/inference");
      window.dispatchEvent(new PopStateEvent("popstate"));
    });
    expect(screen.queryByText("First paper")).toBeNull();
  });
});

it("opens a created review round even if the project summary cannot refresh", async () => {
  mocks.list.mockResolvedValue([run]);
  mocks.review.mockResolvedValue({ round_id: 55, item_count: 1, excluded_submitted: 0, excluded_protected: 0 });
  const onOpenRound = vi.fn();
  mount({ onOpenRound, onRefresh: vi.fn().mockRejectedValue(new Error("Summary offline")) });
  fireEvent.click(await screen.findByRole("button", { name: "View results" }));
  await screen.findByText("First paper");
  fireEvent.click(screen.getByRole("button", { name: "Select eligible results on this page" }));
  fireEvent.click(screen.getByRole("button", { name: "Create review round" }));
  await waitFor(() => expect(onOpenRound).toHaveBeenCalledWith(55));
});
it("restarts dataset review when a source link overrides a saved wizard dataset", async () => {
  sessionStorage.setItem("prediction-draft:7", JSON.stringify({ name: "Old source prediction", datasetVersionId: 999, modelVersionId: 81, step: 2, request: { key: "old", fingerprint: "old" } }));
  window.history.replaceState({}, "", "/projects/7/inference?datasetVersionId=22");
  mount();
  await screen.findByText("No prediction runs yet");
  expect(screen.getByLabelText("Source dataset")).toHaveProperty("value", "22");
  expect(screen.queryByRole("button", { name: "Run predictions" })).toBeNull();
});
it("offers retry for planned runs", async () => {
  mocks.list.mockResolvedValue([{ ...run, status: "planned" }]);
  mount();
  expect(await screen.findByRole("button", { name: "Retry run" })).toBeTruthy();
});
it("clears the transient refresh notice after status polling recovers", async () => {
  vi.useFakeTimers();
  mocks.list.mockResolvedValue([{ ...run, status: "running" }]);
  mount();
  await act(async () => undefined);
  mocks.list.mockRejectedValueOnce(new Error("Temporary network failure"));
  await act(async () => { await vi.advanceTimersByTimeAsync(3_000); });
  expect(screen.getByText(/Status could not be refreshed/)).toBeTruthy();
  await act(async () => { await vi.advanceTimersByTimeAsync(3_000); });
  expect(screen.queryByText(/Status could not be refreshed/)).toBeNull();
});

it("selects a run through the router callback", async () => {
  const onNavigate = vi.fn();
  mocks.list.mockResolvedValue([run]);
  mount({ onNavigate });
  fireEvent.click(await screen.findByRole("button", { name: "View results" }));
  expect(onNavigate).toHaveBeenCalledWith("/projects/7/inference?predictionRunId=91");
});

it("does not call a failed prediction-run request an empty list", async () => {
  mocks.list.mockRejectedValue(new Error("Prediction service offline"));
  mount();
  expect((await screen.findByRole("alert")).textContent).toContain("Prediction service offline");
  expect(screen.queryByText("No prediction runs yet")).toBeNull();
  expect(screen.getByRole("button", { name: "Refresh status" })).toBeTruthy();
});

it("clips astral review round names on code-point boundaries and isolates stored drafts by userId", async () => {
  const astralName = "🧬".repeat(250);
  mocks.list.mockResolvedValue([{ ...run, id: 99, name: astralName }]);
  sessionStorage.setItem(
    "prediction-draft:7",
    JSON.stringify({ userId: 99, name: "Other user secret draft", datasetVersionId: 22, modelVersionId: 81, step: 2, request: { key: "other", fingerprint: "other" } }),
  );
  mount({ currentUserId: 1 });
  const sourceSelect = screen.getByLabelText<HTMLSelectElement>("Source dataset");
  expect(sourceSelect.value).toBe("");
  expect(screen.queryByRole("button", { name: "Run predictions" })).toBeNull();
  fireEvent.change(sourceSelect, { target: { value: "22" } });
  fireEvent.click(screen.getByRole("button", { name: "Continue to model" }));
  expect(screen.getByLabelText<HTMLInputElement>("Prediction name").value).toBe("");
  fireEvent.click(await screen.findByRole("button", { name: "View results" }));
  const reviewInput = await screen.findByLabelText<HTMLInputElement>("Review round name");
  expect(Array.from(reviewInput.value).length).toBeLessThanOrEqual(255);
  const lastCodeUnit = reviewInput.value.charCodeAt(reviewInput.value.length - 1);
  expect(lastCodeUnit < 0xd800 || lastCodeUnit > 0xdbff).toBe(true);
});

it("does not let an earlier refresh overwrite a newly created or retried run", async () => {
  let resolvePoll!: (value: PredictionRun[]) => void;
  mocks.list
    .mockResolvedValueOnce([])
    .mockReturnValueOnce(
      new Promise<PredictionRun[]>((resolve) => {
        resolvePoll = resolve;
      }),
    );
  mocks.create.mockResolvedValue({ ...run, id: 105, name: "Fresh run", status: "queued" });
  mount();
  await screen.findByText("No prediction runs yet");

  fireEvent.click(screen.getByRole("button", { name: "Refresh status" }));
  fireEvent.change(screen.getByLabelText("Source dataset"), { target: { value: "22" } });
  fireEvent.click(screen.getByRole("button", { name: "Continue to model" }));
  fireEvent.change(screen.getByLabelText("Prediction name"), { target: { value: "Fresh run" } });
  fireEvent.change(screen.getByLabelText("Trained model"), { target: { value: "81" } });
  fireEvent.click(screen.getByRole("button", { name: "Review predictions" }));
  fireEvent.click(screen.getByRole("button", { name: "Run predictions" }));

  await screen.findByRole("heading", { name: "Fresh run" });
  expect(screen.getByRole("cell", { name: "Fresh run" })).toBeTruthy();
  await act(async () => {
    resolvePoll([]);
  });
  expect(screen.getByRole("heading", { name: "Fresh run" })).toBeTruthy();
  expect(screen.getByRole("cell", { name: "Fresh run" })).toBeTruthy();
});

it("ignores stale create completions across project switches and malformed query params", async () => {
  window.history.replaceState({}, "", "/projects/7/inference?datasetVersionId=-5&predictionRunId=abc");
  let resolveCreate!: (value: PredictionRun) => void;
  mocks.create.mockReturnValue(
    new Promise<PredictionRun>((resolve) => {
      resolveCreate = resolve;
    }),
  );
  const onNavigate = vi.fn();
  const { rerender } = mount({ projectId: 7, onNavigate });
  await screen.findByText("No prediction runs yet");
  expect((screen.getByLabelText("Source dataset") as HTMLSelectElement).value).toBe("");

  fireEvent.change(screen.getByLabelText("Source dataset"), { target: { value: "22" } });
  fireEvent.click(screen.getByRole("button", { name: "Continue to model" }));
  fireEvent.change(screen.getByLabelText("Prediction name"), { target: { value: "Project 7 run" } });
  fireEvent.change(screen.getByLabelText("Trained model"), { target: { value: "81" } });
  fireEvent.click(screen.getByRole("button", { name: "Review predictions" }));
  const form = screen.getByRole("button", { name: "Run predictions" }).closest("form")!;
  fireEvent.submit(form);
  fireEvent.submit(form);
  expect(mocks.create).toHaveBeenCalledTimes(1);

  rerender(
    <InferenceScreen
      projectId={8}
      data={data}
      currentUserId={1}
      canReview
      onNavigate={onNavigate}
      onOpenRound={vi.fn()}
      onRefresh={vi.fn().mockResolvedValue(undefined)}
    />,
  );
  rerender(
    <InferenceScreen
      projectId={7}
      data={data}
      currentUserId={1}
      canReview
      onNavigate={onNavigate}
      onOpenRound={vi.fn()}
      onRefresh={vi.fn().mockResolvedValue(undefined)}
    />,
  );
  await act(async () => {
    resolveCreate({ ...run, id: 109, name: "Stale Project 7 run" });
  });
  expect(onNavigate).not.toHaveBeenCalled();
  expect(screen.queryByText("Stale Project 7 run")).toBeNull();
});
