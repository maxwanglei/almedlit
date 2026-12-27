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

import RoundWorkbench from "./RoundWorkbench";
import type { RoundWorkData } from "./api";
import type { AnnotationDecision, RoundWorkRound, TaskVersion } from "./types";

const mocks = vi.hoisted(() => ({
  addRoundDecision: vi.fn(),
  loadRoundWork: vi.fn(),
  publishRoundLabelSet: vi.fn(),
  revealRoundFeedback: vi.fn(),
  submitRoundDecisions: vi.fn(),
  transitionRound: vi.fn(),
}));

vi.mock("./api", () => mocks);

function deferred<T>(): {
  promise: Promise<T>;
  resolve: (value: T) => void;
} {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((nextResolve) => {
    resolve = nextResolve;
  });
  return { promise, resolve };
}

// Work renders before its load operation finishes; edit only once the save control is live.
async function waitForSaveReady(): Promise<void> {
  await waitFor(() => expect(screen.getByRole("button", { name: "Save decision" })).toHaveProperty("disabled", false));
}

function round(id: number, name: string): RoundWorkRound {
  return {
    id,
    project_id: 7,
    name,
    sequence: id,
    dataset_version_id: 21,
    task_version_id: 31,
    assistance_policy: "blind",
    feedback_available: false,
    status: "open",
    opened_at: null,
    closed_at: null,
  };
}

function roundWork(roundId: number, text: string): RoundWorkData {
  return {
    roundItems: [
      {
        id: roundId * 10,
        project_id: 7,
        annotation_round_id: roundId,
        dataset_item_id: roundId * 100,
        selection_rank: 1,
        selection_score: 0.42,
        selection_reason: { strategy: "uncertainty" },
      },
    ],
    datasetItems: [
      {
        id: roundId * 100,
        project_id: 7,
        dataset_version_id: 21,
        stable_key: `item-${roundId}`,
        group_key: null,
        payload: { text },
        content_hash: `hash-${roundId}`,
      },
    ],
    decisions: [],
    submissions: [],
  };
}

const task: TaskVersion = {
  id: 31,
  project_id: 7,
  task_definition_id: 30,
  version_number: 1,
  task_kind: "classification",
  input_schema: {},
  output_schema: { enum: ["Relevant", "Not relevant"] },
  label_rules: {},
  annotation_ui: {},
  metrics: ["accuracy"],
  trainer_compatibility: [],
  content_hash: "task-hash",
};

function decision(
  roundItemId: number,
  id: number,
  kind: AnnotationDecision["decision_kind"],
): AnnotationDecision {
  return {
    id,
    project_id: 7,
    round_item_id: roundItemId,
    supersedes_decision_id: null,
    output: "Relevant",
    decision_kind: kind,
    is_initial_checkpoint: false,
    rationale: null,
    annotator_user_id: 12,
    content_hash: `decision-${id}`,
  };
}

beforeEach(() => {
  vi.resetAllMocks();
});

afterEach(cleanup);

describe("RoundWorkbench", () => {
  it("rejects blank regression but accepts explicit zero", async () => {
    mocks.loadRoundWork.mockResolvedValue(roundWork(41, "Numeric source"));
    mocks.addRoundDecision.mockResolvedValue({ ...decision(410, 501, "annotation"), output: 0 });
    render(<RoundWorkbench round={round(41, "Regression")} task={{ ...task, task_kind: "regression", output_schema: { type: "number" } }} currentUserId={12} canManage onClose={vi.fn()} onRefresh={vi.fn()} />);
    await screen.findByRole("spinbutton", { name: "Value" });
    await waitFor(() => expect(screen.getByRole("button", { name: "Save decision" })).toHaveProperty("disabled", false));
    fireEvent.click(screen.getByRole("button", { name: "Save decision" }));
    expect(await screen.findByRole("alert")).toHaveProperty("textContent", "Enter a valid numeric value.");
    expect(mocks.addRoundDecision).not.toHaveBeenCalled();
    expect(screen.getByRole("spinbutton", { name: "Value" }).getAttribute("aria-invalid")).toBe("true");
    expect(document.activeElement).toBe(screen.getByRole("spinbutton", { name: "Value" }));
    fireEvent.change(screen.getByRole("spinbutton", { name: "Value" }), { target: { value: "0" } });
    mocks.addRoundDecision.mockResolvedValue({ ...decision(410, 501, "annotation"), output: 0 });
    fireEvent.click(screen.getByRole("button", { name: "Save decision" }));
    await waitFor(() => expect(mocks.addRoundDecision).toHaveBeenCalledWith(7, expect.objectContaining({ output: 0 })));
  });

  it("confirms round closure and keeps a failed close error inside the dialog", async () => {
    mocks.loadRoundWork.mockResolvedValue(roundWork(41, "Source"));
    mocks.transitionRound.mockRejectedValue(new Error("Close failed"));
    render(<RoundWorkbench round={round(41, "Round")} task={task} currentUserId={12} canManage onClose={vi.fn()} onRefresh={vi.fn()} />);
    fireEvent.click(await screen.findByRole("button", { name: "Close round" }));
    expect(mocks.transitionRound).not.toHaveBeenCalled();
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Cancel" }));
    expect(mocks.transitionRound).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Close round" }));
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Close round" }));
    expect(await within(screen.getByRole("alertdialog")).findByRole("alert")).toHaveProperty("textContent", "Close failed");
  });

  it("round-trips plain classification text and retains save confirmation", async () => {
    const saved = decision(410, 501, "annotation");
    mocks.loadRoundWork.mockResolvedValue({ ...roundWork(41, "Text source"), decisions: [saved] });
    mocks.addRoundDecision.mockResolvedValue({ ...saved, id: 502, supersedes_decision_id: 501 });
    render(<RoundWorkbench round={round(41, "Classification")} task={{ ...task, output_schema: { type: "string" } }} currentUserId={12} canManage onClose={vi.fn()} onRefresh={vi.fn()} />);
    await screen.findByDisplayValue("Relevant");
    fireEvent.click(screen.getByRole("button", { name: "Save decision" }));
    await waitFor(() => expect(mocks.addRoundDecision).toHaveBeenCalledWith(7, expect.objectContaining({ output: "Relevant", supersedesDecisionId: 501 })));
    expect(await screen.findByText("Decision saved.")).toBeTruthy();
  });

  it("keeps a delayed save attached to its item after navigating", async () => {
    const work = roundWork(41, "First source");
    work.roundItems.push({ ...work.roundItems[0], id: 411, dataset_item_id: 4101 });
    work.datasetItems.push({
      ...work.datasetItems[0],
      id: 4101,
      stable_key: "second-item",
      payload: { text: "Second source" },
    });
    work.decisions = [{ ...decision(411, 502, "annotation"), output: "Not relevant" }];
    mocks.loadRoundWork.mockResolvedValue(work);
    const save = deferred<AnnotationDecision>();
    mocks.addRoundDecision.mockReturnValue(save.promise);
    render(<RoundWorkbench round={round(41, "Round")} task={task} currentUserId={12} canManage onClose={vi.fn()} onRefresh={vi.fn()} />);

    await screen.findByText("First source");
    await waitForSaveReady();
    fireEvent.change(screen.getByRole("combobox", { name: "Label" }), {
      target: { value: "Relevant" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save decision" }));
    fireEvent.click(screen.getByRole("button", { name: "Next item" }));
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Discard changes" }));
    await screen.findByText("Second source");
    expect(screen.getByRole("combobox", { name: "Label" })).toHaveProperty("value", "Not relevant");

    await act(async () => save.resolve(decision(410, 501, "annotation")));

    expect(screen.getByRole("combobox", { name: "Label" })).toHaveProperty("value", "Not relevant");
    expect(screen.getByText("2 of 2 decided")).toBeTruthy();
    fireEvent.change(screen.getByRole("combobox", { name: "Label" }), {
      target: { value: "Relevant" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Previous item" }));
    expect(screen.getByRole("alertdialog")).toHaveProperty("textContent", expect.stringContaining("Discard unsaved edits?"));
  });

  it("ignores a save response after switching rounds", async () => {
    mocks.loadRoundWork
      .mockResolvedValueOnce(roundWork(41, "Old source"))
      .mockResolvedValueOnce(roundWork(42, "Current source"));
    const save = deferred<AnnotationDecision>();
    mocks.addRoundDecision.mockReturnValue(save.promise);
    const onClose = vi.fn();
    const onRefresh = vi.fn();
    const rendered = render(<RoundWorkbench round={round(41, "Old round")} task={task} currentUserId={12} canManage onClose={onClose} onRefresh={onRefresh} />);
    await screen.findByText("Old source");
    await waitForSaveReady();
    fireEvent.change(screen.getByRole("combobox", { name: "Label" }), {
      target: { value: "Relevant" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save decision" }));

    rendered.rerender(<RoundWorkbench round={round(42, "Current round")} task={task} currentUserId={12} canManage onClose={onClose} onRefresh={onRefresh} />);
    await screen.findByText("Current source");
    await act(async () => save.resolve(decision(410, 501, "annotation")));

    expect(screen.getByText("0 of 1 decided")).toBeTruthy();
    expect(screen.getByRole("combobox", { name: "Label" })).toHaveProperty("value", "");
    expect(screen.queryByText("Decision saved.")).toBeNull();
  });

  it("keeps feedback editing disabled until a pending save completes", async () => {
    mocks.loadRoundWork.mockResolvedValue(roundWork(41, "Assisted source"));
    mocks.revealRoundFeedback.mockResolvedValue({
      exposure: { id: 701 },
      candidate: { output: "Relevant", score: 0.8 },
    });
    const save = deferred<AnnotationDecision>();
    mocks.addRoundDecision.mockReturnValue(save.promise);
    render(<RoundWorkbench round={{ ...round(41, "Assisted round"), assistance_policy: "immediate_suggestions", feedback_available: true }} task={task} currentUserId={12} canManage onClose={vi.fn()} onRefresh={vi.fn()} />);
    await screen.findByRole("region", { name: "Revealed feedback" });
    fireEvent.click(screen.getByRole("button", { name: "Use suggestion" }));
    fireEvent.click(screen.getByRole("button", { name: "Save decision" }));

    expect(screen.getByRole("button", { name: "Use suggestion" })).toHaveProperty("disabled", true);
    expect(screen.getByRole("combobox", { name: "Feedback decision" })).toHaveProperty("disabled", true);

    await act(async () => save.resolve(decision(410, 501, "annotation")));

    expect(screen.getByRole("button", { name: "Use suggestion" })).toHaveProperty("disabled", false);
    expect(screen.getByRole("combobox", { name: "Feedback decision" })).toHaveProperty("disabled", false);
  });

  it("keeps publication confirmation through refresh and prevents duplicates", async () => {
    const work = { ...roundWork(41, "Published source"), submissions: [{ id: 601, project_id: 7, annotation_round_id: 41, annotator_user_id: 12, sequence: 1, decision_ids: [501], content_hash: "submission" }] };
    mocks.loadRoundWork.mockImplementation(async () => structuredClone(work));
    mocks.publishRoundLabelSet.mockResolvedValue({ name: "Published labels", version_number: 1 });
    const closed = { ...round(41, "Closed"), status: "closed" };
    const onRefresh = vi.fn(async () => { rendered.rerender(<RoundWorkbench round={{ ...closed }} task={{ ...task }} currentUserId={12} canManage onClose={vi.fn()} onRefresh={onRefresh} />); });
    const rendered = render(<RoundWorkbench round={closed} task={task} currentUserId={12} canManage onClose={vi.fn()} onRefresh={onRefresh} />);
    fireEvent.click(await screen.findByRole("button", { name: "Publish label set" }));
    expect(mocks.publishRoundLabelSet).not.toHaveBeenCalled();
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Publish label set" }));
    await waitFor(() => expect(onRefresh).toHaveBeenCalledOnce());
    await waitFor(() => expect(mocks.loadRoundWork).toHaveBeenCalledTimes(2));
    expect(await screen.findByText("Published labels v1 published.")).toBeTruthy();
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Publish label set" }).disabled).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "Publish label set" }));
    expect(mocks.publishRoundLabelSet).toHaveBeenCalledOnce();
  });

  it("lets a manager adjudicate, finalize, and publish a closed round", async () => {
    const closedRound = {
      ...round(41, "Closed disagreement"),
      status: "closed",
      assistance_policy: "immediate_suggestions" as const,
      feedback_available: true,
    };
    const saved = decision(410, 501, "adjudication");
    mocks.loadRoundWork.mockResolvedValue(roundWork(41, "Disputed source record"));
    mocks.addRoundDecision.mockResolvedValue(saved);
    mocks.submitRoundDecisions.mockResolvedValue({
      id: 601,
      project_id: 7,
      annotation_round_id: 41,
      decision_ids: [501],
      annotator_user_id: 12,
      sequence: 1,
    });
    mocks.publishRoundLabelSet.mockResolvedValue({
      name: "Closed disagreement finalized labels",
      version_number: 1,
    });
    const onRefresh = vi.fn().mockResolvedValue(undefined);
    render(
      <RoundWorkbench
        round={closedRound}
        task={task}
        currentUserId={12}
        canManage
        onClose={vi.fn()}
        onRefresh={onRefresh}
      />,
    );

    const decisionType = await screen.findByRole("combobox", { name: "Decision type" });
    await waitForSaveReady();
    expect((decisionType as HTMLSelectElement).disabled).toBe(false);
    expect((decisionType as HTMLSelectElement).value).toBe("adjudication");
    expect((screen.getByRole("option", { name: "Annotation" }) as HTMLOptionElement).disabled).toBe(true);
    expect((screen.getByRole("option", { name: "Correction" }) as HTMLOptionElement).disabled).toBe(true);
    expect((screen.getByRole("combobox", { name: "Label" }) as HTMLSelectElement).disabled).toBe(false);
    fireEvent.change(screen.getByRole("combobox", { name: "Label" }), {
      target: { value: "Relevant" },
    });
    fireEvent.change(screen.getByRole("textbox", { name: "Rationale" }), {
      target: { value: "Resolved against the source record." },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save decision" }));
    await waitFor(() => expect(mocks.addRoundDecision).toHaveBeenCalledWith(7, {
      roundItemId: 410,
      output: "Relevant",
      supersedesDecisionId: null,
      decisionKind: "adjudication",
      isInitialCheckpoint: false,
      rationale: "Resolved against the source record.",
    }));
    await waitFor(() => expect(
      (screen.getByRole("button", { name: "Finalize submission" }) as HTMLButtonElement).disabled,
    ).toBe(false));
    fireEvent.click(screen.getByRole("button", { name: "Finalize submission" }));
    expect(mocks.submitRoundDecisions).not.toHaveBeenCalled();
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Finalize submission" }));
    await waitFor(() => expect(mocks.submitRoundDecisions).toHaveBeenCalledWith(7, 41, [501]));
    await screen.findByText("Submission 1 finalized.");
    fireEvent.change(screen.getByRole("combobox", { name: "Label set source" }), {
      target: { value: "adjudicated" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Publish label set" }));
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Publish label set" }));
    await waitFor(() => expect(mocks.publishRoundLabelSet).toHaveBeenCalledWith(7, 41, {
      name: "Closed disagreement finalized labels",
      sourceKind: "adjudicated",
      submissionIds: [601],
    }));
    expect(mocks.transitionRound).not.toHaveBeenCalled();
    expect(mocks.revealRoundFeedback).not.toHaveBeenCalled();
    expect(onRefresh).toHaveBeenCalledOnce();
  });

  it("keeps closed ordinary annotation controls disabled for non-managers", async () => {
    const work = roundWork(41, "Completed ordinary source");
    work.decisions = [decision(410, 501, "annotation")];
    mocks.loadRoundWork.mockResolvedValue(work);
    render(
      <RoundWorkbench
        round={{ ...round(41, "Closed round"), status: "closed" }}
        task={task}
        currentUserId={12}
        canManage={false}
        onClose={vi.fn()}
        onRefresh={vi.fn().mockResolvedValue(undefined)}
      />,
    );
    await screen.findByText("Completed ordinary source");
    expect(screen.queryByRole("combobox", { name: "Decision type" })).toBeNull();
    expect((screen.getByRole("combobox", { name: "Label" }) as HTMLSelectElement).disabled).toBe(true);
    expect((screen.getByRole("textbox", { name: "Rationale" }) as HTMLTextAreaElement).disabled).toBe(true);
    for (const name of ["Save decision", "Finalize submission"]) {
      const button = screen.getByRole("button", { name });
      expect((button as HTMLButtonElement).disabled).toBe(true);
      fireEvent.click(button);
    }
    expect(mocks.addRoundDecision).not.toHaveBeenCalled();
    expect(mocks.submitRoundDecisions).not.toHaveBeenCalled();
  });

  it("keeps closed-round finalization disabled when only ordinary decisions exist", async () => {
    const work = roundWork(41, "Ordinary decision only");
    work.decisions = [decision(410, 501, "annotation")];
    mocks.loadRoundWork.mockResolvedValue(work);
    render(
      <RoundWorkbench
        round={{ ...round(41, "Ordinary closed round"), status: "closed" }}
        task={task}
        currentUserId={12}
        canManage
        onClose={vi.fn()}
        onRefresh={vi.fn().mockResolvedValue(undefined)}
      />,
    );
    await screen.findByText("Ordinary decision only");
    expect((screen.getByRole("button", { name: "Save decision" }) as HTMLButtonElement).disabled).toBe(false);
    const finalize = screen.getByRole("button", { name: "Finalize submission" });
    expect((finalize as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(finalize);
    expect(mocks.submitRoundDecisions).not.toHaveBeenCalled();
  });

  it("finalizes only adjudication decisions on a closed round with mixed decisions", async () => {
    const work = roundWork(41, "Ordinary decision needing adjudication");
    work.roundItems.push({ ...work.roundItems[0], id: 411, dataset_item_id: 4101 });
    work.datasetItems.push({ ...work.datasetItems[0], id: 4101, stable_key: "second-item" });
    work.decisions = [decision(410, 501, "annotation"), decision(411, 502, "adjudication")];
    mocks.loadRoundWork.mockResolvedValue(work);
    mocks.submitRoundDecisions.mockResolvedValue({
      id: 602,
      project_id: 7,
      annotation_round_id: 41,
      decision_ids: [502],
      annotator_user_id: 12,
      sequence: 1,
    });
    render(
      <RoundWorkbench
        round={{ ...round(41, "Mixed closed round"), status: "closed" }}
        task={task}
        currentUserId={12}
        canManage
        onClose={vi.fn()}
        onRefresh={vi.fn().mockResolvedValue(undefined)}
      />,
    );
    await screen.findByText("Ordinary decision needing adjudication");
    const finalize = screen.getByRole("button", { name: "Finalize submission" });
    expect((finalize as HTMLButtonElement).disabled).toBe(false);
    fireEvent.click(finalize);
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Finalize submission" }));
    await waitFor(() => expect(mocks.submitRoundDecisions).toHaveBeenCalledWith(7, 41, [502]));
  });

  it("preserves ordinary decision authoring on open rounds", async () => {
    mocks.loadRoundWork.mockResolvedValue(roundWork(41, "Open source record"));
    mocks.addRoundDecision.mockResolvedValue(decision(410, 501, "annotation"));
    render(
      <RoundWorkbench
        round={round(41, "Open annotation")}
        task={task}
        currentUserId={12}
        canManage={false}
        onClose={vi.fn()}
        onRefresh={vi.fn().mockResolvedValue(undefined)}
      />,
    );
    await screen.findByText("Open source record");
    await waitForSaveReady();
    const label = screen.getByRole("combobox", { name: "Label" });
    expect((label as HTMLSelectElement).disabled).toBe(false);
    fireEvent.change(label, { target: { value: "Relevant" } });
    fireEvent.click(screen.getByRole("button", { name: "Save decision" }));
    await waitFor(() => expect(mocks.addRoundDecision).toHaveBeenCalledWith(7, expect.objectContaining({
      decisionKind: "annotation",
      output: "Relevant",
    })));
    await waitFor(() => expect(
      (screen.getByRole("button", { name: "Finalize submission" }) as HTMLButtonElement).disabled,
    ).toBe(false));
  });

  it("retains feedback disposition checks for open assisted annotation", async () => {
    mocks.loadRoundWork.mockResolvedValue(roundWork(41, "Assisted open source"));
    mocks.addRoundDecision.mockResolvedValue(decision(410, 501, "annotation"));
    mocks.revealRoundFeedback.mockResolvedValue({
      exposure: { id: 701 },
      candidate: { output: "Relevant", score: 0.8 },
    });
    render(
      <RoundWorkbench
        round={{
          ...round(41, "Open assisted annotation"),
          assistance_policy: "immediate_suggestions",
          feedback_available: true,
        }}
        task={task}
        currentUserId={12}
        canManage={false}
        onClose={vi.fn()}
        onRefresh={vi.fn().mockResolvedValue(undefined)}
      />,
    );
    await screen.findByRole("region", { name: "Revealed feedback" });
    expect(mocks.revealRoundFeedback).toHaveBeenCalledWith(7, 41, 410);
    fireEvent.change(screen.getByRole("combobox", { name: "Label" }), {
      target: { value: "Relevant" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save decision" }));
    expect(screen.getByRole("alert").textContent).toContain(
      "Record how the feedback affected this decision.",
    );
    expect(mocks.addRoundDecision).not.toHaveBeenCalled();
    fireEvent.change(screen.getByRole("combobox", { name: "Feedback decision" }), {
      target: { value: "accepted" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save decision" }));
    await waitFor(() => expect(mocks.addRoundDecision).toHaveBeenCalledWith(7, expect.objectContaining({ feedbackDecision: { exposureId: 701, decision: "accepted" } })));
    await screen.findByText("Decision saved.");
  });

  it("ignores an older round response and its loading completion", async () => {
    const firstRound = round(41, "First round");
    const currentRound = round(42, "Current round");
    const oldWork = deferred<RoundWorkData>();
    const currentWork = deferred<RoundWorkData>();
    mocks.loadRoundWork.mockImplementation(
      async (_projectId: number, selectedRound: RoundWorkRound) =>
        selectedRound.id === firstRound.id
          ? oldWork.promise
          : currentWork.promise,
    );

    const { rerender } = render(
      <RoundWorkbench
        round={firstRound}
        task={task}
        currentUserId={12}
        canManage={false}
        onClose={vi.fn()}
        onRefresh={vi.fn().mockResolvedValue(undefined)}
      />,
    );
    await waitFor(() =>
      expect(mocks.loadRoundWork).toHaveBeenCalledWith(7, firstRound),
    );

    rerender(
      <RoundWorkbench
        round={currentRound}
        task={task}
        currentUserId={12}
        canManage={false}
        onClose={vi.fn()}
        onRefresh={vi.fn().mockResolvedValue(undefined)}
      />,
    );
    await waitFor(() =>
      expect(mocks.loadRoundWork).toHaveBeenCalledWith(7, currentRound),
    );

    await act(async () => {
      oldWork.resolve(roundWork(firstRound.id, "Stale source record"));
      await oldWork.promise;
    });
    expect(screen.getByText("Loading round…")).toBeTruthy();
    expect(screen.queryByText("Stale source record")).toBeNull();

    await act(async () => {
      currentWork.resolve(
        roundWork(currentRound.id, "Current source record"),
      );
      await currentWork.promise;
    });

    expect(await screen.findByText("Current source record")).toBeTruthy();
    expect(screen.getByText(/Priority #1/)).toBeTruthy();
    expect(screen.getByText(/Uncertainty 0.420/)).toBeTruthy();
    expect(screen.getByText("Uncertainty")).toBeTruthy();
    expect(screen.queryByText("Stale source record")).toBeNull();
  });

  it("ignores a late feedback reveal after switching rounds", async () => {
    const firstRound = {
      ...round(41, "First assisted"),
      assistance_policy: "immediate_suggestions" as const,
      feedback_available: true,
    };
    const secondRound = round(42, "Second blind");
    const firstWork = roundWork(41, "First source");
    const secondWork = roundWork(42, "Second source");
    mocks.loadRoundWork
      .mockResolvedValueOnce(firstWork)
      .mockResolvedValueOnce(secondWork);
    const pendingReveal = deferred<Awaited<ReturnType<typeof mocks.revealRoundFeedback>>>();
    mocks.revealRoundFeedback.mockReturnValue(pendingReveal.promise);

    const { rerender } = render(
      <RoundWorkbench
        round={firstRound}
        task={task}
        currentUserId={12}
        canManage={false}
        onClose={vi.fn()}
        onRefresh={vi.fn().mockResolvedValue(undefined)}
      />,
    );
    await waitFor(() => expect(mocks.revealRoundFeedback).toHaveBeenCalledWith(7, 41, 410));

    rerender(
      <RoundWorkbench
        round={secondRound}
        task={task}
        currentUserId={12}
        canManage={false}
        onClose={vi.fn()}
        onRefresh={vi.fn().mockResolvedValue(undefined)}
      />,
    );
    await screen.findByText("Second source");

    await act(async () => {
      pendingReveal.resolve({
        exposure: { id: 701 },
        candidate: { output: "Relevant", score: 0.9 },
      });
      await pendingReveal.promise;
    });

    expect(screen.queryByRole("region", { name: "Revealed feedback" })).toBeNull();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("ignores late finalize, close, and publish completions after switching rounds", async () => {
    const firstRound = round(41, "First round");
    const secondRound = round(42, "Second round");
    const firstWork = {
      ...roundWork(41, "First source"),
      decisions: [decision(410, 501, "annotation")],
      submissions: [
        {
          id: 601,
          project_id: 7,
          annotation_round_id: 41,
          annotator_user_id: 12,
          sequence: 1,
          decision_ids: [501],
          content_hash: "sub-1",
        },
      ],
    };
    const secondWork = roundWork(42, "Second source");
    mocks.loadRoundWork
      .mockResolvedValueOnce(firstWork)
      .mockResolvedValueOnce(secondWork);
    const pendingSubmit = deferred<{ id: number; sequence: number }>();
    mocks.submitRoundDecisions.mockReturnValue(pendingSubmit.promise);
    const onRefresh = vi.fn().mockResolvedValue(undefined);

    const { rerender } = render(
      <RoundWorkbench
        round={firstRound}
        task={task}
        currentUserId={12}
        canManage
        onClose={vi.fn()}
        onRefresh={onRefresh}
      />,
    );
    await screen.findByText("First source");
    fireEvent.click(screen.getByRole("button", { name: "Finalize submission" }));
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Finalize submission" }));
    await waitFor(() => expect(mocks.submitRoundDecisions).toHaveBeenCalledOnce());

    rerender(
      <RoundWorkbench
        round={secondRound}
        task={task}
        currentUserId={12}
        canManage
        onClose={vi.fn()}
        onRefresh={onRefresh}
      />,
    );
    await screen.findByText("Second source");

    await act(async () => {
      pendingSubmit.resolve({ id: 602, sequence: 2 });
      await pendingSubmit.promise;
    });
    expect(screen.queryByText("Submission 2 finalized.")).toBeNull();
    expect(screen.getByText("0 of 1 decided")).toBeTruthy();

    const thirdRound = round(43, "Third round");
    const closedFourth = { ...round(44, "Fourth closed"), status: "closed" };
    const fifthRound = round(45, "Fifth round");
    const closedWork = {
      ...roundWork(44, "Closed fourth"),
      submissions: [
        {
          id: 603,
          project_id: 7,
          annotation_round_id: 44,
          annotator_user_id: 12,
          sequence: 1,
          decision_ids: [502],
          content_hash: "sub-2",
        },
      ],
    };
    mocks.loadRoundWork
      .mockResolvedValueOnce(roundWork(43, "Third source"))
      .mockResolvedValueOnce(closedWork)
      .mockResolvedValueOnce(roundWork(45, "Fifth source"));
    const pendingClose = deferred<RoundWorkRound>();
    mocks.transitionRound.mockReturnValue(pendingClose.promise);
    const pendingPublish = deferred<{ name: string; version_number: number }>();
    mocks.publishRoundLabelSet.mockReturnValue(pendingPublish.promise);

    fireEvent.click(screen.getByRole("button", { name: "Close round" }));
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Close round" }));
    await waitFor(() => expect(mocks.transitionRound).toHaveBeenCalledOnce());

    rerender(
      <RoundWorkbench
        round={thirdRound}
        task={task}
        currentUserId={12}
        canManage
        onClose={vi.fn()}
        onRefresh={onRefresh}
      />,
    );
    await screen.findByText("Third source");

    await act(async () => {
      pendingClose.resolve({ ...secondRound, status: "closed" });
      await pendingClose.promise;
    });
    expect(onRefresh).not.toHaveBeenCalled();
    expect(screen.queryByText("Round closed.")).toBeNull();

    rerender(
      <RoundWorkbench
        round={closedFourth}
        task={task}
        currentUserId={12}
        canManage
        onClose={vi.fn()}
        onRefresh={onRefresh}
      />,
    );
    fireEvent.click(await screen.findByRole("button", { name: "Publish label set" }));
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Publish label set" }));
    await waitFor(() => expect(mocks.publishRoundLabelSet).toHaveBeenCalledOnce());

    rerender(
      <RoundWorkbench
        round={fifthRound}
        task={task}
        currentUserId={12}
        canManage
        onClose={vi.fn()}
        onRefresh={onRefresh}
      />,
    );
    await screen.findByText("Fifth source");

    await act(async () => {
      pendingPublish.resolve({ name: "Stale labels", version_number: 1 });
      await pendingPublish.promise;
    });
    expect(onRefresh).not.toHaveBeenCalled();
    expect(screen.queryByText(/Stale labels/)).toBeNull();
  });

  it("ignores stale reveal, submit, and close completions after returning A -> B -> A", async () => {
    const firstRound = {
      ...round(41, "First assisted"),
      assistance_policy: "immediate_suggestions" as const,
      feedback_available: true,
    };
    const secondRound = round(42, "Second blind");
    const alphaRound = round(43, "Alpha blind");
    const betaRound = round(44, "Beta blind");
    const firstWork = roundWork(41, "First source");
    const secondWork = roundWork(42, "Second source");
    const alphaWork = {
      ...roundWork(43, "Alpha source"),
      decisions: [decision(430, 503, "annotation")],
    };
    const betaWork = roundWork(44, "Beta source");
    mocks.loadRoundWork
      .mockResolvedValueOnce(firstWork)
      .mockResolvedValueOnce(secondWork)
      .mockResolvedValueOnce(firstWork)
      .mockResolvedValueOnce(alphaWork)
      .mockResolvedValueOnce(betaWork)
      .mockResolvedValueOnce(alphaWork)
      .mockResolvedValueOnce(betaWork)
      .mockResolvedValueOnce(alphaWork);

    const staleReveal = deferred<Awaited<ReturnType<typeof mocks.revealRoundFeedback>>>();
    const freshReveal = deferred<Awaited<ReturnType<typeof mocks.revealRoundFeedback>>>();
    mocks.revealRoundFeedback
      .mockReturnValueOnce(staleReveal.promise)
      .mockReturnValueOnce(freshReveal.promise);
    const pendingSubmit = deferred<{ id: number; sequence: number }>();
    mocks.submitRoundDecisions.mockReturnValue(pendingSubmit.promise);
    const pendingClose = deferred<RoundWorkRound>();
    mocks.transitionRound.mockReturnValue(pendingClose.promise);
    const onRefresh = vi.fn().mockResolvedValue(undefined);

    const { rerender } = render(
      <RoundWorkbench
        round={firstRound}
        task={task}
        currentUserId={12}
        canManage
        onClose={vi.fn()}
        onRefresh={onRefresh}
      />,
    );
    await waitFor(() => expect(mocks.revealRoundFeedback).toHaveBeenCalledTimes(1));

    rerender(
      <RoundWorkbench
        round={secondRound}
        task={task}
        currentUserId={12}
        canManage
        onClose={vi.fn()}
        onRefresh={onRefresh}
      />,
    );
    await screen.findByText("Second source");

    rerender(
      <RoundWorkbench
        round={firstRound}
        task={task}
        currentUserId={12}
        canManage
        onClose={vi.fn()}
        onRefresh={onRefresh}
      />,
    );
    await screen.findByText("First source");
    await waitFor(() => expect(mocks.revealRoundFeedback).toHaveBeenCalledTimes(2));

    await act(async () => {
      staleReveal.resolve({
        exposure: { id: 701 },
        candidate: { output: "Stale suggestion", score: 0.9 },
      });
      await staleReveal.promise;
    });
    expect(screen.queryByRole("region", { name: "Revealed feedback" })).toBeNull();

    rerender(
      <RoundWorkbench
        round={alphaRound}
        task={task}
        currentUserId={12}
        canManage
        onClose={vi.fn()}
        onRefresh={onRefresh}
      />,
    );
    await screen.findByText("Alpha source");
    fireEvent.click(screen.getByRole("button", { name: "Finalize submission" }));
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Finalize submission" }));
    await waitFor(() => expect(mocks.submitRoundDecisions).toHaveBeenCalledOnce());

    rerender(
      <RoundWorkbench
        round={betaRound}
        task={task}
        currentUserId={12}
        canManage
        onClose={vi.fn()}
        onRefresh={onRefresh}
      />,
    );
    await screen.findByText("Beta source");

    rerender(
      <RoundWorkbench
        round={alphaRound}
        task={task}
        currentUserId={12}
        canManage
        onClose={vi.fn()}
        onRefresh={onRefresh}
      />,
    );
    await screen.findByText("Alpha source");

    await act(async () => {
      pendingSubmit.resolve({ id: 609, sequence: 9 });
      await pendingSubmit.promise;
    });
    expect(screen.queryByText("Submission 9 finalized.")).toBeNull();
    expect(screen.queryByText(/submitted snapshot 9/)).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Close round" }));
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Close round" }));
    await waitFor(() => expect(mocks.transitionRound).toHaveBeenCalledOnce());

    rerender(
      <RoundWorkbench
        round={betaRound}
        task={task}
        currentUserId={12}
        canManage
        onClose={vi.fn()}
        onRefresh={onRefresh}
      />,
    );
    await screen.findByText("Beta source");

    rerender(
      <RoundWorkbench
        round={alphaRound}
        task={task}
        currentUserId={12}
        canManage
        onClose={vi.fn()}
        onRefresh={onRefresh}
      />,
    );
    await screen.findByText("Alpha source");

    await act(async () => {
      pendingClose.resolve({ ...alphaRound, status: "closed" });
      await pendingClose.promise;
    });
    expect(onRefresh).not.toHaveBeenCalled();
    expect(screen.queryByText("Round closed.")).toBeNull();
  });

  it("renders schema-driven structured_record inputs grouped by role with Add/Remove record and JSON fallback", async () => {
    mocks.loadRoundWork.mockResolvedValue(
      roundWork(41, "Patient serum glucose 6.4 mmol/L at fasting baseline"),
    );
    let nextDecisionId = 501;
    mocks.addRoundDecision.mockImplementation(
      async (_pid: number, payload: { output: unknown; supersedesDecisionId: number | null }) => ({
        ...decision(410, nextDecisionId++, "annotation"),
        supersedes_decision_id: payload.supersedesDecisionId,
        output: payload.output,
      }),
    );

    const structuredTask: TaskVersion = {
      ...task,
      task_kind: "structured_record",
      output_schema: {
        type: "array",
        fields: {
          analyte: { role: "identifier", type: "string", required: true },
          fasting_state: { role: "condition", type: "string" },
          concentration: { role: "value", type: "number", required: true },
        },
      },
    };

    const { unmount } = render(
      <RoundWorkbench
        round={round(41, "Structured extraction")}
        task={structuredTask}
        currentUserId={12}
        canManage={false}
        onClose={vi.fn()}
        onRefresh={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    await screen.findByText(/Patient serum glucose/);
    await waitForSaveReady();
    expect(screen.queryByRole("textbox", { name: "Structured annotation" })).toBeNull();

    fireEvent.change(screen.getByLabelText(/analyte/i), {
      target: { value: "Glucose" },
    });
    fireEvent.change(screen.getByLabelText(/fasting state/i), {
      target: { value: "fasting" },
    });
    fireEvent.change(screen.getByLabelText(/concentration/i), {
      target: { value: "6.4" },
    });

    fireEvent.click(screen.getByRole("button", { name: /Add record/i }));
    const analyteInputs = screen.getAllByLabelText(/analyte/i);
    expect(analyteInputs).toHaveLength(2);
    fireEvent.change(analyteInputs[1], { target: { value: "HbA1c" } });
    fireEvent.change(screen.getAllByLabelText(/concentration/i)[1], {
      target: { value: "5.7" },
    });

    // Remove the second record and save the single-item array
    fireEvent.click(screen.getAllByRole("button", { name: /Remove record/i })[1]);
    expect(screen.getAllByLabelText(/analyte/i)).toHaveLength(1);

    fireEvent.click(screen.getByRole("button", { name: "Save decision" }));
    await waitFor(() =>
      expect(mocks.addRoundDecision).toHaveBeenCalledWith(
        7,
        expect.objectContaining({
          output: [
            {
              analyte: "Glucose",
              fasting_state: "fasting",
              concentration: 6.4,
            },
          ],
        }),
      ),
    );
    unmount();

    // Seamless fallback to raw JSON view when schema defines no fields
    render(
      <RoundWorkbench
        round={round(41, "Schemaless structured")}
        task={{ ...task, task_kind: "structured_record", output_schema: {} }}
        currentUserId={12}
        canManage={false}
        onClose={vi.fn()}
        onRefresh={vi.fn().mockResolvedValue(undefined)}
      />,
    );
    expect(await screen.findByRole("textbox", { name: "Structured annotation" })).toBeTruthy();
  });

  it("renders concept_linking candidate selector, mapping_relation, and custom concept ID input", async () => {
    const work = roundWork(41, "Elevated cardiac troponin I");
    work.datasetItems[0].payload = {
      mention: "cardiac troponin I",
      context: "Elevated cardiac troponin I on admission.",
      candidates: [
        {
          concept_id: "MESH:D019210",
          preferred_name: "Troponin I",
          source_tier: "tier_1",
          score: 0.94,
        },
        {
          concept_id: "MESH:D014336",
          label: "Troponin",
          source_tier: "tier_2",
          score: 0.72,
        },
      ],
    };
    mocks.loadRoundWork.mockResolvedValue(work);
    let nextDecisionId = 501;
    mocks.addRoundDecision.mockImplementation(
      async (_pid: number, payload: { output: unknown; supersedesDecisionId: number | null }) => ({
        ...decision(410, nextDecisionId++, "annotation"),
        supersedes_decision_id: payload.supersedesDecisionId,
        output: payload.output,
      }),
    );

    render(
      <RoundWorkbench
        round={round(41, "Concept linking")}
        task={{ ...task, task_kind: "concept_linking", output_schema: { type: "object" } }}
        currentUserId={12}
        canManage={false}
        onClose={vi.fn()}
        onRefresh={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    const conceptGroup = within(
      await screen.findByRole("group", { name: "Concept linking" }),
    );
    await waitForSaveReady();
    const firstCandidate = conceptGroup.getByRole("checkbox", {
      name: /MESH:D019210.*Troponin I/i,
    });
    expect(conceptGroup.getByText(/tier_1/i)).toBeTruthy();
    expect(conceptGroup.getByText(/0\.94/)).toBeTruthy();

    fireEvent.click(firstCandidate);
    fireEvent.change(screen.getByRole("combobox", { name: "Mapping relation" }), {
      target: { value: "broader" },
    });
    fireEvent.change(screen.getByRole("textbox", { name: "Custom concept ID" }), {
      target: { value: "SNOMED:102730006" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save decision" }));

    await waitFor(() =>
      expect(mocks.addRoundDecision).toHaveBeenCalledWith(
        7,
        expect.objectContaining({
          output: {
            concept_ids: ["MESH:D019210", "SNOMED:102730006"],
            mapping_relation: "broader",
          },
        }),
      ),
    );

    await screen.findByText("Decision saved.");

    // Switching to unmapped_new_concept clears concept_ids to []
    fireEvent.change(screen.getByRole("combobox", { name: "Mapping relation" }), {
      target: { value: "unmapped_new_concept" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save decision" }));
    await waitFor(() =>
      expect(mocks.addRoundDecision).toHaveBeenLastCalledWith(
        7,
        expect.objectContaining({
          output: {
            concept_ids: [],
            mapping_relation: "unmapped_new_concept",
          },
        }),
      ),
    );
  });

  it("tracks active review and evidence marking seconds (pausing when hidden) and submits error quick-tags", async () => {
    let nowMs = 1_000_000;
    const nowSpy = vi.spyOn(Date, "now").mockImplementation(() => nowMs);
    let hidden = false;
    const originalHidden = Object.getOwnPropertyDescriptor(Document.prototype, "hidden");
    Object.defineProperty(document, "hidden", {
      configurable: true,
      get: () => hidden,
    });

    try {
      mocks.loadRoundWork.mockResolvedValue(roundWork(41, "Assisted source with error"));
      mocks.revealRoundFeedback.mockResolvedValue({
        exposure: { id: 701 },
        candidate: { output: "Not relevant", score: 0.65 },
      });
      mocks.addRoundDecision.mockResolvedValue(decision(410, 501, "annotation"));

      render(
        <RoundWorkbench
          round={{
            ...round(41, "Assisted co-learning"),
            assistance_policy: "immediate_suggestions",
            feedback_available: true,
          }}
          task={task}
          currentUserId={12}
          canManage={false}
          onClose={vi.fn()}
          onRefresh={vi.fn().mockResolvedValue(undefined)}
        />,
      );

      await screen.findByRole("region", { name: "Revealed feedback" });

      // 4 seconds active review while visible
      nowMs += 4_000;
      hidden = true;
      fireEvent(document, new Event("visibilitychange"));
      // 10 seconds while tab is hidden (must be ignored)
      nowMs += 10_000;
      hidden = false;
      fireEvent(document, new Event("visibilitychange"));

      // Toggle Marking evidence passage for 3 seconds
      fireEvent.click(screen.getByRole("button", { name: /Marking evidence passage/i }));
      nowMs += 3_000;
      fireEvent.click(screen.getByRole("button", { name: /Marking evidence passage/i }));

      fireEvent.change(screen.getByRole("combobox", { name: "Label" }), {
        target: { value: "Relevant" },
      });
      fireEvent.change(screen.getByRole("combobox", { name: "Feedback decision" }), {
        target: { value: "modified" },
      });

      // Select error-type and unclear_guideline quick-tags
      fireEvent.click(screen.getByRole("button", { name: "Label confusion" }));
      fireEvent.click(screen.getByRole("button", { name: "Unclear guideline" }));

      fireEvent.click(screen.getByRole("button", { name: "Save decision" }));

      await waitFor(() =>
        expect(mocks.addRoundDecision).toHaveBeenCalledWith(
          7,
          expect.objectContaining({
            output: "Relevant",
            activeReviewSeconds: 4,
            evidenceMarkingSeconds: 3,
            errorTags: {
              error_types: ["label_confusion"],
              causal_stage: "unclear_guideline",
            },
            feedbackDecision: {
              exposureId: 701,
              decision: "modified",
            },
          }),
        ),
      );
    } finally {
      nowSpy.mockRestore();
      if (originalHidden) {
        Object.defineProperty(Document.prototype, "hidden", originalHidden);
      } else {
        delete (document as unknown as Record<string, unknown>).hidden;
      }
    }
  });
});
