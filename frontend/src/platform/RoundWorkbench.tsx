import { NativeInput, NativeSelect, NativeTextarea } from "@/components/NativeField";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Check,
  ChevronLeft,
  ChevronRight,
  Clock,
  Eye,
  Highlighter,
  Save,
  Send,
  X,
} from "lucide-react";

import ConfirmDialog from "@/components/ConfirmDialog";
import { IconButton } from "@/ui";

import {
  addRoundDecision,
  loadRoundWork,
  publishRoundLabelSet,
  revealRoundFeedback,
  submitRoundDecisions,
  transitionRound,
  type RoundWorkData,
} from "./api";
import { formatStatus, PlatformStatus } from "./components";
import type {
  AnnotationDecision,
  FeedbackReveal,
  RoundWorkRound,
  TaskVersion,
} from "./types";
import {
  ConceptLinkingEditor,
  ErrorQuickTags,
  extractCandidateConcepts,
  formatStructuredEditorValue,
  hasStructuredFields,
  parseConceptLinkingOutput,
  parseStructuredRecordOutput,
  StructuredRecordEditor,
} from "./WorkbenchStructuredEditors";

interface RoundWorkbenchProps {
  round: RoundWorkRound;
  task: TaskVersion;
  currentUserId: number | null;
  canManage: boolean;
  onClose: () => void;
  onRefresh: () => Promise<void>;
}

type FeedbackDisposition = "accepted" | "modified" | "rejected" | "ignored";

type PendingDiscard =
  | { kind: "close" }
  | { kind: "item"; nextIndex: number }
  | { kind: "action"; action: "finalize" | "close" | "publish" };

function formatDecisionOutput(task: TaskVersion, output: unknown): string {
  const formatted = editorValue(task, output);
  if (formatted) return formatted;
  try {
    return JSON.stringify(output);
  } catch {
    return String(output);
  }
}

function latestDecisions(
  decisions: AnnotationDecision[],
  annotatorUserId: number | null,
): Map<number, AnnotationDecision> {
  const own = decisions.filter(
    (decision) =>
      annotatorUserId === null || decision.annotator_user_id === annotatorUserId,
  );
  const superseded = new Set(
    own
      .map((decision) => decision.supersedes_decision_id)
      .filter((id): id is number => id !== null),
  );
  return new Map(
    own
      .filter((decision) => !superseded.has(decision.id))
      .map((decision) => [decision.round_item_id, decision]),
  );
}

function enumValues(task: TaskVersion): string[] {
  const direct = task.output_schema.enum;
  if (Array.isArray(direct) && direct.every((value) => typeof value === "string")) {
    return direct;
  }
  const properties = task.output_schema.properties;
  if (properties && typeof properties === "object" && !Array.isArray(properties)) {
    const label = (properties as Record<string, unknown>).label;
    if (label && typeof label === "object" && !Array.isArray(label)) {
      const nested = (label as Record<string, unknown>).enum;
      if (Array.isArray(nested) && nested.every((value) => typeof value === "string")) {
        return nested;
      }
    }
  }
  const configured = task.label_rules.values;
  return Array.isArray(configured) &&
    configured.every((value) => typeof value === "string")
    ? configured
    : [];
}

function editorValue(task: TaskVersion, output: unknown): string {
  if (output === undefined || output === null) return "";
  if (task.task_kind === "regression") return String(output);
  if (task.task_kind === "classification") {
    if (typeof output === "string") return output;
    if (
      output &&
      typeof output === "object" &&
      !Array.isArray(output) &&
      typeof (output as Record<string, unknown>).label === "string"
    ) {
      return String((output as Record<string, unknown>).label);
    }
  }
  if (task.task_kind === "multilabel_classification" && Array.isArray(output)) {
    return output.filter((value) => typeof value === "string").join("\n");
  }
  if (
    ["generation", "instruction_tuning"].includes(task.task_kind) &&
    output &&
    typeof output === "object" &&
    !Array.isArray(output) &&
    typeof (output as Record<string, unknown>).completion === "string"
  ) {
    return String((output as Record<string, unknown>).completion);
  }
  if (task.task_kind === "structured_record") {
    return formatStructuredEditorValue(task, output);
  }
  return JSON.stringify(output, null, 2);
}

function parsedOutput(
  task: TaskVersion,
  value: string,
  itemPayload?: Record<string, unknown> | null,
): unknown {
  if (task.task_kind === "regression") {
    const number = Number(value);
    if (!value.trim() || !Number.isFinite(number)) throw new Error("Enter a valid numeric value.");
    return number;
  }
  if (task.task_kind === "classification") {
    if (!value.trim()) throw new Error("Enter a label.");
    return task.output_schema.type === "object" ? { label: value } : value;
  }
  if (task.task_kind === "multilabel_classification") {
    return [...new Set(value.split(/\r?\n|,/).map((item) => item.trim()).filter(Boolean))];
  }
  if (["generation", "instruction_tuning"].includes(task.task_kind)) {
    return task.output_schema.type === "object" ? { completion: value } : value;
  }
  if (task.task_kind === "structured_record") {
    return parseStructuredRecordOutput(task, value);
  }
  if (task.task_kind === "concept_linking") {
    return parseConceptLinkingOutput(value, extractCandidateConcepts(itemPayload));
  }
  try {
    return JSON.parse(value);
  } catch {
    throw new Error("The annotation must be valid JSON for this task.");
  }
}

function AnnotationEditor({
  task,
  value,
  payload,
  disabled,
  error,
  onChange,
}: {
  task: TaskVersion;
  value: string;
  payload?: Record<string, unknown> | null;
  disabled: boolean;
  error: string | null;
  onChange: (value: string) => void;
}): React.ReactElement {
  if (task.task_kind === "structured_record" && hasStructuredFields(task)) {
    return (
      <StructuredRecordEditor
        task={task}
        value={value}
        disabled={disabled}
        error={error}
        onChange={onChange}
      />
    );
  }
  if (task.task_kind === "concept_linking") {
    return (
      <ConceptLinkingEditor
        value={value}
        payload={payload}
        disabled={disabled}
        error={error}
        onChange={onChange}
      />
    );
  }
  const values = enumValues(task);
  if (task.task_kind === "classification" && values.length) {
    return (
      <label className="platform-workbench-field">
        <span>Label</span>
        <NativeSelect
          aria-label="Label"
          id="round-annotation-input"
          aria-invalid={Boolean(error)}
          aria-describedby={error ? "round-annotation-error" : undefined}
          required
          disabled={disabled}
          value={value}
          onChange={(event) => onChange(event.target.value)}
        >
          <option value="">Select a label</option>
          {values.map((option) => <option key={option}>{option}</option>)}
        </NativeSelect>
        {error ? <span id="round-annotation-error" className="platform-dialog-error" role="alert">{error}</span> : null}
      </label>
    );
  }
  if (task.task_kind === "regression") {
    return (
      <label className="platform-workbench-field">
        <span>Value</span>
        <NativeInput
          type="number"
          step="any"
          aria-label="Value"
          id="round-annotation-input"
          aria-invalid={Boolean(error)}
          aria-describedby={error ? "round-annotation-error" : undefined}
          required
          disabled={disabled}
          value={value}
          onChange={(event) => onChange(event.target.value)}
        />
        {error ? <span id="round-annotation-error" className="platform-dialog-error" role="alert">{error}</span> : null}
      </label>
    );
  }
  const naturalText = [
    "classification",
    "multilabel_classification",
    "generation",
    "instruction_tuning",
  ].includes(task.task_kind);
  return (
    <label className="platform-workbench-field">
      <span>
        {task.task_kind === "classification"
          ? "Label"
          : task.task_kind === "multilabel_classification"
            ? "Labels, one per line"
            : naturalText
              ? "Response"
              : "Structured annotation"}
      </span>
      <NativeTextarea
        aria-label={task.task_kind === "classification" ? "Label" : task.task_kind === "multilabel_classification" ? "Labels, one per line" : naturalText ? "Response" : "Structured annotation"}
        rows={naturalText ? 7 : 10}
        id="round-annotation-input"
        aria-invalid={Boolean(error)}
        aria-describedby={error ? "round-annotation-error" : undefined}
        required
        disabled={disabled}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        spellCheck={naturalText}
      />
      {error ? <span id="round-annotation-error" className="platform-dialog-error" role="alert">{error}</span> : null}
    </label>
  );
}

function ItemPayload({
  payload,
}: {
  payload: Record<string, unknown>;
}): React.ReactElement {
  return (
    <dl className="platform-workbench-payload">
      {Object.entries(payload).map(([name, value]) => (
        <div key={name}>
          <dt>{name.replace(/_/g, " ")}</dt>
          <dd>
            {typeof value === "string"
              ? value
              : typeof value === "object" && value !== null ? <details><summary>View {name.replace(/_/g, " ")}</summary><pre className="platform-code-block">{JSON.stringify(value, null, 2)}</pre></details> : String(value)}
          </dd>
        </div>
      ))}
    </dl>
  );
}

export default function RoundWorkbench({
  round,
  task,
  currentUserId,
  canManage,
  onClose,
  onRefresh,
}: RoundWorkbenchProps): React.ReactElement {
  const roundIdentity = `${round.project_id}:${round.id}`;
  const contextIdentity = `${roundIdentity}:${currentUserId ?? "anon"}`;
  const contextIdentityRef = useRef(contextIdentity);
  contextIdentityRef.current = contextIdentity;
  const [workEntry, setWorkEntry] = useState<{
    context: string;
    data: RoundWorkData;
  } | null>(null);
  const work = workEntry?.context === contextIdentity ? workEntry.data : null;
  const [itemIndex, setItemIndex] = useState(0);
  const [editorText, setEditorText] = useState("");
  const [rationale, setRationale] = useState("");
  const [syncedEditorKey, setSyncedEditorKey] = useState<string | null>(null);
  const [decisionKind, setDecisionKind] =
    useState<AnnotationDecision["decision_kind"]>(
      canManage && round.status === "closed" ? "adjudication" : "annotation",
    );
  const [feedbackByItem, setFeedbackByItem] =
    useState<Record<number, FeedbackReveal>>({});
  const [feedbackDisposition, setFeedbackDisposition] =
    useState<FeedbackDisposition | "">("");
  const [selectedErrorTypes, setSelectedErrorTypes] = useState<string[]>([]);
  const [selectedAttribution, setSelectedAttribution] = useState<string | null>(null);
  const [markingEvidence, setMarkingEvidence] = useState(false);
  const [timerDisplaySeconds, setTimerDisplaySeconds] = useState(0);
  const timerRef = useRef<{
    activeMs: number;
    evidenceMs: number;
    markingEvidence: boolean;
    lastTickAt: number | null;
  }>({
    activeMs: 0,
    evidenceMs: 0,
    markingEvidence: false,
    lastTickAt: null,
  });
  const [labelSourceKind, setLabelSourceKind] =
    useState<"human" | "adjudicated">("human");
  const [labelSourceTouched, setLabelSourceTouched] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [fieldError, setFieldError] = useState<{ field: "annotation" | "feedback"; message: string } | null>(null);
  const [pendingAction, setPendingAction] = useState<"finalize" | "close" | "publish" | null>(null);
  const [pendingDiscard, setPendingDiscard] = useState<PendingDiscard | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [publishedSnapshots, setPublishedSnapshots] = useState<string[]>([]);
  const publicationKey = JSON.stringify([
    round.project_id,
    round.id,
    labelSourceKind,
    work?.submissions.map((submission) => submission.id).sort((a, b) => a - b),
  ]);
  const autoRevealStarted = useRef(new Set<number>());
  const reloadRequestIdRef = useRef(0);
  const revealRequestIdRef = useRef(0);
  const contextGenerationRef = useRef(0);
  const mountedRef = useRef(true);
  const activeOpsRef = useRef(new Set<string>());
  const opSeqRef = useRef(0);

  useEffect(() => {
    mountedRef.current = true;
    const activeOps = activeOpsRef.current;
    return () => {
      mountedRef.current = false;
      contextGenerationRef.current += 1;
      revealRequestIdRef.current += 1;
      reloadRequestIdRef.current += 1;
      activeOps.clear();
    };
  }, []);

  const isCurrentContext = useCallback(
    (expectedContext: string, expectedGen: number): boolean =>
      mountedRef.current &&
      expectedContext === contextIdentityRef.current &&
      expectedGen === contextGenerationRef.current,
    [],
  );

  const startOp = useCallback((expectedContext: string, expectedGen: number): string => {
    const token = `${expectedContext}@${expectedGen}#${++opSeqRef.current}`;
    activeOpsRef.current.add(token);
    setBusy(true);
    return token;
  }, []);

  const finishOp = useCallback((token: string, expectedContext: string, expectedGen: number): void => {
    activeOpsRef.current.delete(token);
    if (!isCurrentContext(expectedContext, expectedGen)) {
      return;
    }
    const prefix = `${expectedContext}@${expectedGen}#`;
    const hasActiveForContext = [...activeOpsRef.current].some((item) =>
      item.startsWith(prefix),
    );
    setBusy(hasActiveForContext);
  }, [isCurrentContext]);

  const ownLatest = useMemo(
    () => latestDecisions(work?.decisions ?? [], currentUserId),
    [currentUserId, work?.decisions],
  );
  const currentRoundItem = work?.roundItems[itemIndex] ?? null;
  const currentDatasetItem = currentRoundItem
    ? work?.datasetItems.find(
        (item) => item.id === currentRoundItem.dataset_item_id,
      ) ?? null
    : null;
  const currentDecision = currentRoundItem
    ? ownLatest.get(currentRoundItem.id) ?? null
    : null;
  const currentFeedback = currentRoundItem && round.status === "open"
    ? feedbackByItem[currentRoundItem.id]
    : undefined;
  const currentSelectionStrategy = currentRoundItem &&
    typeof currentRoundItem.selection_reason?.strategy === "string"
      ? currentRoundItem.selection_reason.strategy
      : null;
  const currentUserSubmitted = work?.submissions
    .filter((submission) => submission.annotator_user_id === currentUserId)
    .sort((left, right) => right.sequence - left.sequence)[0];
  const canAdjudicateClosedRound = canManage && round.status === "closed";
  const canWriteDecision =
    round.status === "open" ||
    (canAdjudicateClosedRound && decisionKind === "adjudication");
  const ownAdjudications = useMemo(() => {
    if (!work) return [];
    return work.roundItems
      .map((item) => ownLatest.get(item.id))
      .filter(
        (decision): decision is AnnotationDecision =>
          decision !== undefined && decision.decision_kind === "adjudication",
      );
  }, [ownLatest, work]);
  const submittedDecisionIds = useMemo(
    () =>
      new Set(
        (work?.submissions ?? []).flatMap((submission) => submission.decision_ids),
      ),
    [work?.submissions],
  );
  const hasSubmittedAdjudication = useMemo(
    () =>
      (work?.decisions ?? []).some(
        (decision) =>
          decision.decision_kind === "adjudication" &&
          submittedDecisionIds.has(decision.id),
      ),
    [submittedDecisionIds, work?.decisions],
  );
  const peerDecisions = useMemo(() => {
    if (!work || !currentRoundItem) return [];
    const forItem = work.decisions.filter(
      (decision) =>
        decision.round_item_id === currentRoundItem.id &&
        (decision.annotator_user_id !== currentUserId ||
          decision.decision_kind !== "adjudication"),
    );
    const supersededIds = new Set(
      forItem
        .map((decision) => decision.supersedes_decision_id)
        .filter((id): id is number => id !== null),
    );
    const byAnnotator = new Map<number, AnnotationDecision>();
    for (const decision of forItem) {
      const isSubmitted = submittedDecisionIds.has(decision.id);
      const existing = byAnnotator.get(decision.annotator_user_id);
      if (!existing) {
        byAnnotator.set(decision.annotator_user_id, decision);
        continue;
      }
      const existingSubmitted = submittedDecisionIds.has(existing.id);
      if (isSubmitted && !existingSubmitted) {
        byAnnotator.set(decision.annotator_user_id, decision);
      } else if (
        isSubmitted === existingSubmitted &&
        !supersededIds.has(decision.id) &&
        (supersededIds.has(existing.id) || decision.id > existing.id)
      ) {
        byAnnotator.set(decision.annotator_user_id, decision);
      }
    }
    return [...byAnnotator.entries()]
      .sort(([left], [right]) => left - right)
      .map(([, decision]) => decision);
  }, [currentRoundItem, currentUserId, submittedDecisionIds, work]);
  const canFinalizeDecisions =
    round.status === "open" ||
    (canAdjudicateClosedRound && ownAdjudications.length > 0);
  const currentEditorKey = currentRoundItem
    ? `${currentRoundItem.id}:${currentDecision?.id ?? "none"}`
    : null;
  const savedEditorText = editorValue(task, currentDecision?.output);
  const savedRationale = currentDecision?.rationale ?? "";
  const isDirty = Boolean(
    canWriteDecision &&
      currentRoundItem &&
      syncedEditorKey === currentEditorKey &&
      (editorText !== savedEditorText ||
        rationale !== savedRationale ||
        feedbackDisposition !== ""),
  );

  const reloadWork = useCallback(async (): Promise<void> => {
    const expectedContext = contextIdentity;
    const expectedGen = contextGenerationRef.current;
    if (!isCurrentContext(expectedContext, expectedGen)) return;
    const requestId = ++reloadRequestIdRef.current;
    const isCurrentRequest = (): boolean =>
      isCurrentContext(expectedContext, expectedGen) &&
      requestId === reloadRequestIdRef.current;
    const token = startOp(expectedContext, expectedGen);
    setError(null);
    try {
      const result = await loadRoundWork(round.project_id, round);
      if (isCurrentRequest()) {
        setWorkEntry({ context: expectedContext, data: result });
      }
    } catch (caught) {
      if (isCurrentRequest()) {
        setError(
          caught instanceof Error
            ? caught.message
            : "Unable to load round work.",
        );
      }
    } finally {
      finishOp(token, expectedContext, expectedGen);
    }
  }, [contextIdentity, finishOp, isCurrentContext, round, startOp]);

  useEffect(() => {
    const activeOps = activeOpsRef.current;
    activeOps.clear();
    setMessage(null);
    setError(null);
    setFieldError(null);
    setPendingAction(null);
    setPendingDiscard(null);
    setLabelSourceTouched(false);
    setBusy(false);
    return () => {
      contextGenerationRef.current += 1;
      revealRequestIdRef.current += 1;
      activeOps.clear();
    };
  }, [contextIdentity]);

  useEffect(() => {
    setDecisionKind(canManage && round.status === "closed" ? "adjudication" : "annotation");
  }, [canManage, round.status, roundIdentity]);

  useEffect(() => {
    if (!labelSourceTouched) {
      setLabelSourceKind(hasSubmittedAdjudication ? "adjudicated" : "human");
    }
  }, [hasSubmittedAdjudication, labelSourceTouched]);

  useEffect(() => {
    if (!isDirty) return;
    const handleBeforeUnload = (event: BeforeUnloadEvent): void => {
      event.preventDefault();
      event.returnValue = "";
    };
    window.addEventListener("beforeunload", handleBeforeUnload);
    return () => window.removeEventListener("beforeunload", handleBeforeUnload);
  }, [isDirty]);

  useEffect(() => {
    if (fieldError) document.getElementById(fieldError.field === "annotation" ? "round-annotation-input" : "round-feedback-input")?.focus();
  }, [fieldError]);

  useEffect(() => {
    setWorkEntry(null);
    setItemIndex(0);
    setFeedbackByItem({});
    autoRevealStarted.current.clear();
    void reloadWork();
    return () => {
      reloadRequestIdRef.current += 1;
    };
  }, [reloadWork]);

  useEffect(() => {
    setSyncedEditorKey(currentEditorKey);
    setEditorText(editorValue(task, currentDecision?.output));
    setRationale(currentDecision?.rationale ?? "");
    setFeedbackDisposition("");
    const existingTags =
      currentDecision?.error_tags &&
      typeof currentDecision.error_tags === "object" &&
      !Array.isArray(currentDecision.error_tags)
        ? currentDecision.error_tags
        : null;
    setSelectedErrorTypes(
      existingTags && Array.isArray(existingTags.error_types)
        ? existingTags.error_types.filter(
            (item): item is string => typeof item === "string",
          )
        : [],
    );
    setSelectedAttribution(
      existingTags && typeof existingTags.causal_stage === "string"
        ? existingTags.causal_stage
        : null,
    );
    setFieldError(null);
    setError(null);
  }, [currentDecision, currentEditorKey, currentRoundItem?.id, task]);

  const flushTimerSegment = useCallback((): void => {
    const state = timerRef.current;
    if (state.lastTickAt !== null) {
      const delta = Math.max(0, Date.now() - state.lastTickAt);
      if (state.markingEvidence) {
        state.evidenceMs += delta;
      } else {
        state.activeMs += delta;
      }
      state.lastTickAt =
        typeof document !== "undefined" && document.hidden ? null : Date.now();
    }
  }, []);

  useEffect(() => {
    if (round.status !== "open" || !currentRoundItem) {
      timerRef.current = {
        activeMs: 0,
        evidenceMs: 0,
        markingEvidence: false,
        lastTickAt: null,
      };
      setMarkingEvidence(false);
      setTimerDisplaySeconds(0);
      return;
    }
    const startVisible = typeof document === "undefined" || !document.hidden;
    timerRef.current = {
      activeMs: 0,
      evidenceMs: 0,
      markingEvidence: false,
      lastTickAt: startVisible ? Date.now() : null,
    };
    setMarkingEvidence(false);
    setTimerDisplaySeconds(0);

    const handleVisibilityChange = (): void => {
      if (document.hidden) {
        flushTimerSegment();
        timerRef.current.lastTickAt = null;
      } else if (timerRef.current.lastTickAt === null) {
        timerRef.current.lastTickAt = Date.now();
      }
    };

    const interval = window.setInterval(() => {
      flushTimerSegment();
      const totalSec = Math.floor(
        (timerRef.current.activeMs + timerRef.current.evidenceMs) / 1000,
      );
      setTimerDisplaySeconds(totalSec);
    }, 1000);

    document.addEventListener("visibilitychange", handleVisibilityChange);
    return () => {
      window.clearInterval(interval);
      document.removeEventListener("visibilitychange", handleVisibilityChange);
    };
  }, [contextIdentity, currentRoundItem, flushTimerSegment, round.status]);

  function toggleEvidenceMarking(): void {
    if (round.status !== "open" || !currentRoundItem) return;
    flushTimerSegment();
    const next = !timerRef.current.markingEvidence;
    timerRef.current.markingEvidence = next;
    setMarkingEvidence(next);
  }

  const revealFeedback = useCallback(async (): Promise<void> => {
    if (!currentRoundItem || !round.feedback_available || round.status !== "open") return;
    const expectedContext = contextIdentity;
    const expectedGen = contextGenerationRef.current;
    const targetItemId = currentRoundItem.id;
    const requestId = ++revealRequestIdRef.current;
    const isCurrentReveal = (): boolean =>
      isCurrentContext(expectedContext, expectedGen) &&
      requestId === revealRequestIdRef.current;
    const token = startOp(expectedContext, expectedGen);
    setError(null);
    try {
      const revealed = await revealRoundFeedback(
        round.project_id,
        round.id,
        targetItemId,
      );
      if (!isCurrentReveal()) return;
      setFeedbackByItem((current) => ({
        ...current,
        [targetItemId]: revealed,
      }));
    } catch (caught) {
      if (isCurrentReveal()) {
        setError(caught instanceof Error ? caught.message : "Unable to reveal feedback.");
      }
    } finally {
      finishOp(token, expectedContext, expectedGen);
    }
  }, [
    contextIdentity,
    currentRoundItem,
    finishOp,
    isCurrentContext,
    round.feedback_available,
    round.id,
    round.project_id,
    round.status,
    startOp,
  ]);

  useEffect(() => {
    if (
      !currentRoundItem ||
      round.status !== "open" ||
      !round.feedback_available ||
      !["immediate_suggestions", "critique", "micro_question"].includes(
        round.assistance_policy,
      ) ||
      feedbackByItem[currentRoundItem.id] ||
      autoRevealStarted.current.has(currentRoundItem.id)
    ) {
      return;
    }
    autoRevealStarted.current.add(currentRoundItem.id);
    void revealFeedback();
  }, [
    currentRoundItem,
    feedbackByItem,
    revealFeedback,
    round.assistance_policy,
    round.feedback_available,
    round.status,
  ]);

  async function saveDecision(): Promise<void> {
    if (!canWriteDecision || !task || !currentRoundItem || currentUserId === null || busy) return;
    let output: unknown;
    try {
      output = parsedOutput(task, editorText, currentDatasetItem?.payload);
    } catch (caught) {
      setFieldError({ field: "annotation", message: caught instanceof Error ? caught.message : "Invalid annotation." });
      return;
    }
    if (currentFeedback && !feedbackDisposition) {
      setFieldError({ field: "feedback", message: "Record how the feedback affected this decision." });
      return;
    }
    const isOpenRound = round.status === "open";
    let activeReviewSeconds: number | undefined;
    let evidenceMarkingSeconds: number | undefined;
    if (isOpenRound) {
      flushTimerSegment();
      activeReviewSeconds = Math.round(timerRef.current.activeMs / 10) / 100;
      evidenceMarkingSeconds = Math.round(timerRef.current.evidenceMs / 10) / 100;
    }
    const allowErrorTags =
      round.assistance_policy !== "blind" &&
      (feedbackDisposition === "modified" ||
        feedbackDisposition === "rejected" ||
        decisionKind === "correction");
    const errorTags: Record<string, unknown> = {};
    if (allowErrorTags) {
      if (selectedErrorTypes.length > 0) {
        errorTags.error_types = selectedErrorTypes;
      }
      if (selectedAttribution) {
        errorTags.causal_stage = selectedAttribution;
      }
    }

    const expectedContext = contextIdentity;
    const expectedGen = contextGenerationRef.current;
    const token = startOp(expectedContext, expectedGen);
    setError(null);
    setFieldError(null);
    setMessage(null);
    try {
      const decision = await addRoundDecision(round.project_id, {
        roundItemId: currentRoundItem.id,
        output,
        supersedesDecisionId: currentDecision?.id ?? null,
        decisionKind,
        isInitialCheckpoint:
          !currentDecision &&
          round.assistance_policy === "reveal_after_first_pass" &&
          !currentFeedback,
        ...(activeReviewSeconds !== undefined ? { activeReviewSeconds } : {}),
        ...(evidenceMarkingSeconds !== undefined ? { evidenceMarkingSeconds } : {}),
        ...(Object.keys(errorTags).length > 0 ? { errorTags } : {}),
        rationale,
        ...(currentFeedback && feedbackDisposition ? { feedbackDecision: {
          exposureId: currentFeedback.exposure.id,
          decision: feedbackDisposition,
        } } : {}),
      });
      if (!isCurrentContext(expectedContext, expectedGen)) return;
      if (isOpenRound) {
        const visible = typeof document === "undefined" || !document.hidden;
        timerRef.current = {
          activeMs: 0,
          evidenceMs: 0,
          markingEvidence: false,
          lastTickAt: visible ? Date.now() : null,
        };
        setMarkingEvidence(false);
        setTimerDisplaySeconds(0);
      }
      setWorkEntry((current) =>
        current && current.context === expectedContext
          ? {
              context: current.context,
              data: {
                ...current.data,
                decisions: [...current.data.decisions, decision],
              },
            }
          : current,
      );
      setMessage("Decision saved.");
    } catch (caught) {
      if (isCurrentContext(expectedContext, expectedGen)) {
        setError(caught instanceof Error ? caught.message : "Unable to save decision.");
      }
    } finally {
      finishOp(token, expectedContext, expectedGen);
    }
  }

  async function submit(): Promise<void> {
    if (!canFinalizeDecisions || !work || currentUserId === null || busy) return;
    const decisions = latestDecisions(work.decisions, currentUserId);
    const decisionIds = canAdjudicateClosedRound
      ? work.roundItems
          .map((item) => decisions.get(item.id))
          .filter(
            (decision): decision is AnnotationDecision =>
              decision !== undefined && decision.decision_kind === "adjudication",
          )
          .map((decision) => decision.id)
      : work.roundItems
          .map((item) => decisions.get(item.id)?.id)
          .filter((id): id is number => id !== undefined);
    if (
      canAdjudicateClosedRound
        ? decisionIds.length === 0
        : decisionIds.length !== work.roundItems.length
    ) {
      setError(
        canAdjudicateClosedRound
          ? "Save at least one adjudication decision before submitting."
          : "Complete one current decision for every item before submitting.",
      );
      return;
    }
    const expectedContext = contextIdentity;
    const expectedGen = contextGenerationRef.current;
    const token = startOp(expectedContext, expectedGen);
    setError(null);
    try {
      const submission = await submitRoundDecisions(
        round.project_id,
        round.id,
        decisionIds,
      );
      if (!isCurrentContext(expectedContext, expectedGen)) return;
      setWorkEntry((current) =>
        current && current.context === expectedContext
          ? {
              context: current.context,
              data: {
                ...current.data,
                submissions: [...current.data.submissions, submission],
              },
            }
          : current,
      );
      setMessage(`Submission ${submission.sequence} finalized.`);
      setPendingAction(null);
    } catch (caught) {
      if (isCurrentContext(expectedContext, expectedGen)) {
        setError(caught instanceof Error ? caught.message : "Unable to submit the round.");
      }
    } finally {
      finishOp(token, expectedContext, expectedGen);
    }
  }

  async function closeRound(): Promise<void> {
    if (busy) return;
    const expectedContext = contextIdentity;
    const expectedGen = contextGenerationRef.current;
    const token = startOp(expectedContext, expectedGen);
    setError(null);
    try {
      await transitionRound(round.project_id, round.id, "closed");
      if (!isCurrentContext(expectedContext, expectedGen)) return;
      await onRefresh();
      if (!isCurrentContext(expectedContext, expectedGen)) return;
      setMessage("Round closed.");
      setPendingAction(null);
    } catch (caught) {
      if (isCurrentContext(expectedContext, expectedGen)) {
        setError(caught instanceof Error ? caught.message : "Unable to close the round.");
      }
    } finally {
      finishOp(token, expectedContext, expectedGen);
    }
  }

  async function publishLabels(): Promise<void> {
    if (!work?.submissions.length || busy || publishedSnapshots.includes(publicationKey)) return;
    const expectedContext = contextIdentity;
    const expectedGen = contextGenerationRef.current;
    const keyToRecord = publicationKey;
    const token = startOp(expectedContext, expectedGen);
    setError(null);
    try {
      const labelSet = await publishRoundLabelSet(round.project_id, round.id, {
        name: `${round.name} finalized labels`,
        sourceKind: labelSourceKind,
        submissionIds: work.submissions.map((submission) => submission.id),
      });
      if (!isCurrentContext(expectedContext, expectedGen)) return;
      setPublishedSnapshots((current) =>
        current.includes(keyToRecord) ? current : [...current, keyToRecord],
      );
      await onRefresh();
      if (!isCurrentContext(expectedContext, expectedGen)) return;
      setMessage(`${labelSet.name} v${labelSet.version_number} published.`);
      setPendingAction(null);
    } catch (caught) {
      if (isCurrentContext(expectedContext, expectedGen)) {
        setError(caught instanceof Error ? caught.message : "Unable to publish labels.");
      }
    } finally {
      finishOp(token, expectedContext, expectedGen);
    }
  }

  const canReveal =
    round.status === "open" &&
    round.feedback_available &&
    round.assistance_policy !== "blind" &&
    (round.assistance_policy !== "reveal_after_first_pass" || Boolean(currentDecision));

  function requestCloseWorkbench(): void {
    if (isDirty) {
      setPendingDiscard({ kind: "close" });
      return;
    }
    onClose();
  }

  function requestItemStep(nextIndex: number): void {
    if (nextIndex === itemIndex) return;
    if (isDirty) {
      setPendingDiscard({ kind: "item", nextIndex });
      return;
    }
    setItemIndex(nextIndex);
  }

  function requestRoundAction(action: "finalize" | "close" | "publish"): void {
    setError(null);
    if (isDirty) {
      setPendingDiscard({ kind: "action", action });
      return;
    }
    setPendingAction(action);
  }

  function confirmDiscard(): void {
    if (!pendingDiscard) return;
    const next = pendingDiscard;
    setPendingDiscard(null);
    setEditorText(savedEditorText);
    setRationale(savedRationale);
    setFeedbackDisposition("");
    setSelectedErrorTypes([]);
    setSelectedAttribution(null);
    setFieldError(null);
    if (next.kind === "close") {
      onClose();
    } else if (next.kind === "item") {
      setItemIndex(next.nextIndex);
    } else {
      setPendingAction(next.action);
    }
  }

  return (
    <section className="platform-workbench" aria-labelledby="round-workbench-title">
      <header>
        <div>
          <span>Round {round.sequence}</span>
          <h2 id="round-workbench-title">{round.name}</h2>
        </div>
        <div className="platform-workbench-header-actions">
          <PlatformStatus value={round.status} />
          <IconButton label="Close workbench" tooltip="Close workbench" variant="ghost" icon={<X size={18} aria-hidden="true" />} onClick={requestCloseWorkbench} />
        </div>
      </header>

      {error ? <p className="platform-dialog-error" role="alert">{error}</p> : null}
      {message ? <p className="platform-workbench-message" role="status">{message}</p> : null}

      {busy && !work ? <p className="platform-inline-empty">Loading round…</p> : null}
      {work && currentRoundItem && currentDatasetItem ? (
        <>
          <div className="platform-workbench-progress">
            <strong>{ownLatest.size} of {work.roundItems.length} decided</strong>
            <span>
              Item {itemIndex + 1} of {work.roundItems.length}
              {currentUserSubmitted
                ? ` · submitted snapshot ${currentUserSubmitted.sequence}`
                : ""}
            </span>
            <span className="platform-workbench-priority">
              {currentRoundItem.selection_rank != null
                ? `Priority #${currentRoundItem.selection_rank}`
                : "Full-dataset item"}
              {currentRoundItem.selection_score != null
                ? ` · ${currentSelectionStrategy === "uncertainty" ? "Uncertainty" : "Selection score"} ${currentRoundItem.selection_score.toFixed(3)}`
                : ""}
              {currentSelectionStrategy ? (
                <span className="platform-strategy-badge">
                  {formatStatus(currentSelectionStrategy)}
                </span>
              ) : null}
            </span>
            {round.status === "open" ? (
              <span className="platform-workbench-timer">
                <Clock size={14} aria-hidden="true" />
                <span>Review {timerDisplaySeconds}s</span>
                <button
                  type="button"
                  className="platform-text-action"
                  aria-pressed={markingEvidence}
                  disabled={busy || !canWriteDecision}
                  onClick={toggleEvidenceMarking}
                >
                  <Highlighter size={14} aria-hidden="true" />
                  Marking evidence passage
                </button>
              </span>
            ) : null}
          </div>

          <div className="platform-workbench-layout">
            <section aria-labelledby="round-source-title">
              <h3 id="round-source-title">Source record</h3>
              <ItemPayload payload={currentDatasetItem.payload} />
              {canManage && (round.status === "closed" || decisionKind === "adjudication") ? (
                <div className="platform-workbench-peers" role="region" aria-label="Submitted annotator decisions">
                  <h4>Submitted annotator decisions</h4>
                  {peerDecisions.length > 0 ? (
                    <ul>
                      {peerDecisions.map((peer) => (
                        <li key={peer.id}>
                          <strong>Annotator #{peer.annotator_user_id}</strong>
                          {" · "}
                          <span>{formatStatus(peer.decision_kind)}</span>
                          {submittedDecisionIds.has(peer.id) ? " (submitted)" : ""}
                          {": "}
                          <span>{formatDecisionOutput(task, peer.output)}</span>
                          {peer.rationale ? <p className="platform-footnote">{peer.rationale}</p> : null}
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="platform-inline-empty">No annotator decisions recorded for this item.</p>
                  )}
                </div>
              ) : null}
            </section>
            <section aria-labelledby="round-decision-title">
              <h3 id="round-decision-title">
                {formatStatus(task.task_kind)}
              </h3>
              {canManage ? (
                <label className="platform-workbench-field">
                  <span>Decision type</span>
                  <NativeSelect
                    value={decisionKind}
                    disabled={busy || (round.status !== "open" && !canAdjudicateClosedRound)}
                    onChange={(event) =>
                      setDecisionKind(
                        event.target.value as AnnotationDecision["decision_kind"],
                      )
                    }
                  >
                    <option value="annotation" disabled={round.status === "closed"}>Annotation</option>
                    <option value="adjudication">Adjudication</option>
                    <option value="correction" disabled={round.status === "closed"}>Correction</option>
                  </NativeSelect>
                </label>
              ) : null}
              <AnnotationEditor
                task={task}
                value={editorText}
                payload={currentDatasetItem.payload}
                disabled={busy || !canWriteDecision}
                error={fieldError?.field === "annotation" ? fieldError.message : null}
                onChange={(value) => { setSyncedEditorKey(currentEditorKey); setEditorText(value); setFieldError(null); }}
              />
              <label className="platform-workbench-field">
                <span>Rationale</span>
                <NativeTextarea
                  rows={3}
                  value={rationale}
                  disabled={busy || !canWriteDecision}
                  onChange={(event) => { setSyncedEditorKey(currentEditorKey); setRationale(event.target.value); }}
                />
              </label>

              {currentFeedback ? (
                <div className="platform-feedback-reveal" role="region" aria-label="Revealed feedback">
                  <div>
                    <strong>Feedback</strong>
                    {currentFeedback.candidate.score !== null ? (
                      <span>Score {currentFeedback.candidate.score.toFixed(3)}</span>
                    ) : null}
                  </div>
                  <details><summary>Feedback output</summary><pre className="platform-code-block">{JSON.stringify(currentFeedback.candidate.output, null, 2)}</pre></details>
                  <button
                    type="button"
                    className="platform-text-action"
                    disabled={busy || !canWriteDecision}
                    onClick={() => {
                      setSyncedEditorKey(currentEditorKey);
                      setEditorText(editorValue(task, currentFeedback.candidate.output));
                      setFeedbackDisposition("accepted");
                    }}
                  >
                    <Check size={16} aria-hidden="true" />
                    Use suggestion
                  </button>
                  <label className="platform-workbench-field">
                    <span>Feedback decision</span>
                    <NativeSelect
                      aria-label="Feedback decision"
                      id="round-feedback-input"
                      disabled={busy || !canWriteDecision}
                      aria-invalid={fieldError?.field === "feedback"}
                      aria-describedby={fieldError?.field === "feedback" ? "round-feedback-error" : undefined}
                      value={feedbackDisposition}
                      onChange={(event) => {
                        setSyncedEditorKey(currentEditorKey);
                        setFeedbackDisposition(
                          event.target.value as FeedbackDisposition | "",
                        );
                      }}
                    >
                      <option value="">Select</option>
                      <option value="accepted">Accepted</option>
                      <option value="modified">Modified</option>
                      <option value="rejected">Rejected</option>
                      <option value="ignored">Ignored</option>
                    </NativeSelect>
                    {fieldError?.field === "feedback" ? <span id="round-feedback-error" className="platform-dialog-error" role="alert">{fieldError.message}</span> : null}
                  </label>
                  {round.assistance_policy !== "blind" &&
                  (feedbackDisposition === "modified" || feedbackDisposition === "rejected") ? (
                    <ErrorQuickTags
                      task={task}
                      selectedErrorTypes={selectedErrorTypes}
                      selectedAttribution={selectedAttribution}
                      disabled={busy || !canWriteDecision}
                      onToggleErrorType={(key) => {
                        setSyncedEditorKey(currentEditorKey);
                        setSelectedErrorTypes((current) =>
                          current.includes(key)
                            ? current.filter((item) => item !== key)
                            : [...current, key],
                        );
                      }}
                      onSelectAttribution={(key) => {
                        setSyncedEditorKey(currentEditorKey);
                        setSelectedAttribution(key);
                      }}
                    />
                  ) : null}
                </div>
              ) : null}

              <div className="platform-workbench-actions">
                {canReveal && !currentFeedback ? (
                  <button type="button" onClick={() => void revealFeedback()} disabled={busy}>
                    <Eye size={17} aria-hidden="true" />
                    Reveal feedback
                  </button>
                ) : null}
                <button
                  type="button"
                  onClick={() => void saveDecision()}
                  disabled={busy || !canWriteDecision || currentUserId === null}
                >
                  <Save size={17} aria-hidden="true" />
                  Save decision
                </button>
              </div>
            </section>
          </div>

          <footer className="platform-workbench-footer">
            <div>
              <IconButton
                label="Previous item"
                tooltip="Previous item"
                icon={<ChevronLeft size={18} aria-hidden="true" />}
                isDisabled={itemIndex === 0}
                onClick={() => requestItemStep(Math.max(0, itemIndex - 1))}
              />
              <IconButton
                label="Next item"
                tooltip="Next item"
                icon={<ChevronRight size={18} aria-hidden="true" />}
                isDisabled={itemIndex >= work.roundItems.length - 1}
                onClick={() => requestItemStep(Math.min(work.roundItems.length - 1, itemIndex + 1))}
              />
            </div>
            <button
              type="button"
              onClick={() => requestRoundAction("finalize")}
              disabled={
                busy ||
                !canFinalizeDecisions ||
                currentUserId === null ||
                (round.status === "open" && ownLatest.size !== work.roundItems.length)
              }
            >
              <Send size={17} aria-hidden="true" />
              Finalize submission
            </button>
          </footer>

          {canManage ? (
            <div className="platform-workbench-manager">
              {round.status === "open" ? (
                <button type="button" onClick={() => requestRoundAction("close")} disabled={busy}>
                  Close round
                </button>
              ) : null}
              {round.status === "closed" ? (
                <>
                  <label className="platform-workbench-field">
                    <span>Label set source</span>
                    <NativeSelect
                      value={labelSourceKind}
                      onChange={(event) => {
                        setLabelSourceTouched(true);
                        setLabelSourceKind(
                          event.target.value as "human" | "adjudicated",
                        );
                      }}
                    >
                      <option value="human">Human consensus</option>
                      <option value="adjudicated">Adjudicated</option>
                    </NativeSelect>
                  </label>
                  <button
                    type="button"
                    onClick={() => requestRoundAction("publish")}
                    disabled={busy || !work.submissions.length || publishedSnapshots.includes(publicationKey)}
                  >
                    Publish label set
                  </button>
                </>
              ) : null}
            </div>
          ) : null}
        </>
      ) : work ? (
        <p className="platform-inline-empty">This round has no materialized items.</p>
      ) : null}
      <ConfirmDialog
        open={pendingDiscard !== null}
        title="Discard unsaved edits?"
        description="You have unsaved changes for this item. Save the decision first or discard your edits to continue."
        confirmLabel="Discard changes"
        destructive
        onCancel={() => setPendingDiscard(null)}
        onConfirm={confirmDiscard}
      />
      <ConfirmDialog
        open={pendingDiscard === null && pendingAction !== null}
        title={pendingAction === "close" ? "Close round?" : pendingAction === "publish" ? "Publish label set?" : "Finalize submission?"}
        description={pendingAction === "close" ? "Closing this round stops further annotation. This action cannot be undone." : pendingAction === "publish" ? "This publishes a permanent label set from the submitted decisions." : "This creates a permanent submission snapshot of your current decisions."}
        confirmLabel={pendingAction === "close" ? "Close round" : pendingAction === "publish" ? "Publish label set" : "Finalize submission"}
        busy={busy}
        error={error}
        onCancel={() => setPendingAction(null)}
        onConfirm={async () => {
          if (pendingAction === "close") await closeRound();
          else if (pendingAction === "publish") await publishLabels();
          else if (pendingAction === "finalize") await submit();
        }}
      />
    </section>
  );
}
