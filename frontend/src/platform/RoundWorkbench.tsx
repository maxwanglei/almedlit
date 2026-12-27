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
  | { kind: "action"; action: "finalize" | "close" | "publish" }
  | { kind: "decisionKind"; nextKind: AnnotationDecision["decision_kind"] }
  | { kind: "useSuggestion"; suggestionValue: string };

function sameStringSet(left: string[], right: string[]): boolean {
  const leftSet = new Set(left);
  const rightSet = new Set(right);
  if (leftSet.size !== rightSet.size) return false;
  for (const item of leftSet) {
    if (!rightSet.has(item)) return false;
  }
  return true;
}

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
    return [...new Set(value.split(/\r?\n/).map((item) => item.trim()).filter(Boolean))];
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
  const [closedRoundOverride, setClosedRoundOverride] = useState<{
    identity: string;
    status: string;
    closed_at: string | null;
  } | null>(null);
  const activeRound = useMemo<RoundWorkRound>(() => {
    if (
      round.status === "open" &&
      closedRoundOverride?.identity === roundIdentity
    ) {
      return {
        ...round,
        status: closedRoundOverride.status,
        closed_at: closedRoundOverride.closed_at,
      };
    }
    return round;
  }, [closedRoundOverride, round, roundIdentity]);
  const [unassignedFromReveal, setUnassignedFromReveal] = useState(false);
  const isUnassignedManager = useMemo(() => {
    if (!canManage || currentUserId === null) return false;
    if (unassignedFromReveal) return true;
    if (
      "open_to_all_annotators" in activeRound &&
      "annotator_user_ids" in activeRound
    ) {
      const record = activeRound as RoundWorkRound & {
        open_to_all_annotators?: boolean;
        annotator_user_ids?: number[];
      };
      return (
        record.open_to_all_annotators === false &&
        Array.isArray(record.annotator_user_ids) &&
        !record.annotator_user_ids.includes(currentUserId)
      );
    }
    return false;
  }, [activeRound, canManage, currentUserId, unassignedFromReveal]);
  const defaultDecisionKind: AnnotationDecision["decision_kind"] =
    canManage && (activeRound.status === "closed" || isUnassignedManager)
      ? "adjudication"
      : "annotation";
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
    useState<AnnotationDecision["decision_kind"]>(defaultDecisionKind);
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
    activeRound.project_id,
    activeRound.id,
    labelSourceKind,
    work?.submissions.map((submission) => submission.id).sort((a, b) => a - b),
  ]);
  const autoRevealStarted = useRef(new Set<number>());
  const inFlightRevealsRef = useRef(new Set<number>());
  const currentRoundItemIdRef = useRef<number | null>(null);
  const reloadRequestIdRef = useRef(0);
  const contextGenerationRef = useRef(0);
  const mountedRef = useRef(true);
  const activeOpsRef = useRef(new Set<string>());
  const opSeqRef = useRef(0);

  useEffect(() => {
    mountedRef.current = true;
    const activeOps = activeOpsRef.current;
    const inFlightReveals = inFlightRevealsRef.current;
    return () => {
      mountedRef.current = false;
      contextGenerationRef.current += 1;
      inFlightReveals.clear();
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
  currentRoundItemIdRef.current = currentRoundItem?.id ?? null;
  const currentDatasetItem = currentRoundItem
    ? work?.datasetItems.find(
        (item) => item.id === currentRoundItem.dataset_item_id,
      ) ?? null
    : null;
  const currentDecision = currentRoundItem
    ? ownLatest.get(currentRoundItem.id) ?? null
    : null;
  const currentFeedback = currentRoundItem && activeRound.status === "open"
    ? feedbackByItem[currentRoundItem.id]
    : undefined;
  const currentSelectionStrategy = currentRoundItem &&
    typeof currentRoundItem.selection_reason?.strategy === "string"
      ? currentRoundItem.selection_reason.strategy
      : null;
  const currentUserSubmitted = work?.submissions
    .filter((submission) => submission.annotator_user_id === currentUserId)
    .sort((left, right) => right.sequence - left.sequence)[0];
  const canAdjudicateClosedRound = canManage && activeRound.status === "closed";
  const canWriteDecision =
    activeRound.status === "open" ||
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
  const isAdjudicating =
    canManage &&
    (activeRound.status === "closed" ||
      (decisionKind === "adjudication" && ownAdjudications.length > 0));
  const canFinalizeDecisions =
    activeRound.status === "open" ||
    (canAdjudicateClosedRound && ownAdjudications.length > 0);
  const currentEditorKey = currentRoundItem
    ? `${currentRoundItem.id}:${currentDecision?.id ?? "none"}`
    : null;
  const savedEditorText = editorValue(task, currentDecision?.output);
  const savedRationale = currentDecision?.rationale ?? "";
  const { savedErrorTypes, savedAttribution } = useMemo(() => {
    const existingTags =
      currentDecision?.error_tags &&
      typeof currentDecision.error_tags === "object" &&
      !Array.isArray(currentDecision.error_tags)
        ? currentDecision.error_tags
        : null;
    return {
      savedErrorTypes:
        existingTags && Array.isArray(existingTags.error_types)
          ? existingTags.error_types.filter(
              (item): item is string => typeof item === "string",
            )
          : [],
      savedAttribution:
        existingTags && typeof existingTags.causal_stage === "string"
          ? existingTags.causal_stage
          : null,
    };
  }, [currentDecision?.error_tags]);
  const isDirty = Boolean(
    canWriteDecision &&
      currentRoundItem &&
      syncedEditorKey === currentEditorKey &&
      (editorText !== savedEditorText ||
        rationale !== savedRationale ||
        (decisionKind !== "adjudication" &&
          (feedbackDisposition !== "" ||
            !sameStringSet(selectedErrorTypes, savedErrorTypes) ||
            selectedAttribution !== savedAttribution))),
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
    const inFlightReveals = inFlightRevealsRef.current;
    activeOps.clear();
    inFlightReveals.clear();
    setUnassignedFromReveal(false);
    setMessage(null);
    setError(null);
    setFieldError(null);
    setPendingAction(null);
    setPendingDiscard(null);
    setLabelSourceTouched(false);
    setBusy(false);
    return () => {
      contextGenerationRef.current += 1;
      inFlightReveals.clear();
      activeOps.clear();
    };
  }, [contextIdentity]);

  useEffect(() => {
    setClosedRoundOverride((current) => {
      if (!current) return null;
      if (current.identity !== roundIdentity || round.status !== "open") {
        return null;
      }
      return current;
    });
  }, [round.status, roundIdentity]);

  useEffect(() => {
    setDecisionKind(defaultDecisionKind);
  }, [defaultDecisionKind, roundIdentity]);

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
    inFlightRevealsRef.current.clear();
    void reloadWork();
    return () => {
      reloadRequestIdRef.current += 1;
    };
  }, [reloadWork]);

  useEffect(() => {
    setSyncedEditorKey(currentEditorKey);
    setEditorText(savedEditorText);
    setRationale(savedRationale);
    setFeedbackDisposition("");
    setSelectedErrorTypes(savedErrorTypes);
    setSelectedAttribution(savedAttribution);
    setFieldError(null);
    setError(null);
  }, [
    currentEditorKey,
    currentRoundItem?.id,
    savedAttribution,
    savedEditorText,
    savedErrorTypes,
    savedRationale,
  ]);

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
    if (activeRound.status !== "open" || !currentRoundItem) {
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
  }, [activeRound.status, contextIdentity, currentRoundItem, flushTimerSegment]);

  function toggleEvidenceMarking(): void {
    if (activeRound.status !== "open" || !currentRoundItem) return;
    flushTimerSegment();
    const next = !timerRef.current.markingEvidence;
    timerRef.current.markingEvidence = next;
    setMarkingEvidence(next);
  }

  const revealFeedback = useCallback(async (itemIdOverride?: number): Promise<void> => {
    const targetItemId = itemIdOverride ?? currentRoundItem?.id;
    if (
      targetItemId === undefined ||
      !activeRound.feedback_available ||
      activeRound.status !== "open" ||
      decisionKind === "adjudication" ||
      inFlightRevealsRef.current.has(targetItemId)
    ) {
      return;
    }
    const expectedContext = contextIdentity;
    const expectedGen = contextGenerationRef.current;
    inFlightRevealsRef.current.add(targetItemId);
    const token = startOp(expectedContext, expectedGen);
    setError(null);
    try {
      const revealed = await revealRoundFeedback(
        activeRound.project_id,
        activeRound.id,
        targetItemId,
      );
      if (!isCurrentContext(expectedContext, expectedGen)) return;
      setFeedbackByItem((current) => ({
        ...current,
        [targetItemId]: revealed,
      }));
    } catch (caught) {
      if (!isCurrentContext(expectedContext, expectedGen)) return;
      autoRevealStarted.current.delete(targetItemId);
      const caughtMessage =
        caught instanceof Error ? caught.message : "Unable to reveal feedback.";
      if (canManage && /not assigned to this annotation round/i.test(caughtMessage)) {
        setUnassignedFromReveal(true);
        setDecisionKind("adjudication");
        setError(null);
        return;
      }
      if (currentRoundItemIdRef.current === targetItemId) {
        setError(caughtMessage);
      }
    } finally {
      if (isCurrentContext(expectedContext, expectedGen)) {
        inFlightRevealsRef.current.delete(targetItemId);
      }
      finishOp(token, expectedContext, expectedGen);
    }
  }, [
    activeRound.feedback_available,
    activeRound.id,
    activeRound.project_id,
    activeRound.status,
    canManage,
    contextIdentity,
    currentRoundItem?.id,
    decisionKind,
    finishOp,
    isCurrentContext,
    startOp,
  ]);

  useEffect(() => {
    if (
      !currentRoundItem ||
      activeRound.status !== "open" ||
      !activeRound.feedback_available ||
      decisionKind === "adjudication" ||
      !["immediate_suggestions", "critique", "micro_question"].includes(
        activeRound.assistance_policy,
      ) ||
      feedbackByItem[currentRoundItem.id] ||
      autoRevealStarted.current.has(currentRoundItem.id)
    ) {
      return;
    }
    autoRevealStarted.current.add(currentRoundItem.id);
    void revealFeedback(currentRoundItem.id);
  }, [
    activeRound.assistance_policy,
    activeRound.feedback_available,
    activeRound.status,
    currentRoundItem,
    decisionKind,
    feedbackByItem,
    revealFeedback,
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
    if (decisionKind !== "adjudication" && currentFeedback && !feedbackDisposition) {
      setFieldError({ field: "feedback", message: "Record how the feedback affected this decision." });
      return;
    }
    const isOpenRound = activeRound.status === "open";
    let activeReviewSeconds: number | undefined;
    let evidenceMarkingSeconds: number | undefined;
    if (isOpenRound) {
      flushTimerSegment();
      activeReviewSeconds = Math.round(timerRef.current.activeMs / 10) / 100;
      evidenceMarkingSeconds = Math.round(timerRef.current.evidenceMs / 10) / 100;
    }
    const allowErrorTags =
      activeRound.assistance_policy !== "blind" &&
      decisionKind !== "adjudication" &&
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
      const decision = await addRoundDecision(activeRound.project_id, {
        roundItemId: currentRoundItem.id,
        output,
        supersedesDecisionId: currentDecision?.id ?? null,
        decisionKind,
        isInitialCheckpoint:
          decisionKind !== "adjudication" &&
          !currentDecision &&
          activeRound.assistance_policy === "reveal_after_first_pass" &&
          !currentFeedback,
        ...(activeReviewSeconds !== undefined ? { activeReviewSeconds } : {}),
        ...(evidenceMarkingSeconds !== undefined ? { evidenceMarkingSeconds } : {}),
        ...(Object.keys(errorTags).length > 0 ? { errorTags } : {}),
        rationale,
        ...(decisionKind !== "adjudication" && currentFeedback && feedbackDisposition
          ? {
              feedbackDecision: {
                exposureId: currentFeedback.exposure.id,
                decision: feedbackDisposition,
              },
            }
          : {}),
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
    const decisionIds = isAdjudicating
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
      isAdjudicating
        ? decisionIds.length === 0
        : decisionIds.length !== work.roundItems.length
    ) {
      setError(
        isAdjudicating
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
        activeRound.project_id,
        activeRound.id,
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
      const closed = await transitionRound(activeRound.project_id, activeRound.id, "closed");
      if (!isCurrentContext(expectedContext, expectedGen)) return;
      const nextStatus = closed?.status ?? "closed";
      setClosedRoundOverride({
        identity: roundIdentity,
        status: nextStatus,
        closed_at: closed?.closed_at ?? activeRound.closed_at,
      });
      if (canManage && nextStatus === "closed") {
        setDecisionKind("adjudication");
      }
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
      const labelSet = await publishRoundLabelSet(activeRound.project_id, activeRound.id, {
        name: `${activeRound.name} finalized labels`,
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
    activeRound.status === "open" &&
    activeRound.feedback_available &&
    activeRound.assistance_policy !== "blind" &&
    decisionKind !== "adjudication" &&
    (activeRound.assistance_policy !== "reveal_after_first_pass" || Boolean(currentDecision));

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

  function requestDecisionKindChange(
    nextKind: AnnotationDecision["decision_kind"],
  ): void {
    if (nextKind === decisionKind) return;
    if (isDirty) {
      setPendingDiscard({ kind: "decisionKind", nextKind });
      return;
    }
    setDecisionKind(nextKind);
  }

  function requestUseSuggestion(suggestionValue: string): void {
    if (!canWriteDecision || !currentRoundItem) return;
    if (
      syncedEditorKey === currentEditorKey &&
      editorText !== savedEditorText &&
      editorText !== suggestionValue
    ) {
      setPendingDiscard({ kind: "useSuggestion", suggestionValue });
      return;
    }
    setSyncedEditorKey(currentEditorKey);
    setEditorText(suggestionValue);
    if (decisionKind !== "adjudication") {
      setFeedbackDisposition("accepted");
    }
    setFieldError(null);
  }

  function confirmDiscard(): void {
    if (!pendingDiscard) return;
    const next = pendingDiscard;
    setPendingDiscard(null);
    setFieldError(null);
    if (next.kind === "useSuggestion") {
      setSyncedEditorKey(currentEditorKey);
      setEditorText(next.suggestionValue);
      if (decisionKind !== "adjudication") {
        setFeedbackDisposition("accepted");
      }
      return;
    }
    setEditorText(savedEditorText);
    setRationale(savedRationale);
    setFeedbackDisposition("");
    setSelectedErrorTypes(savedErrorTypes);
    setSelectedAttribution(savedAttribution);
    if (next.kind === "close") {
      onClose();
    } else if (next.kind === "item") {
      setItemIndex(next.nextIndex);
    } else if (next.kind === "decisionKind") {
      setDecisionKind(next.nextKind);
    } else {
      setPendingAction(next.action);
    }
  }

  return (
    <section className="platform-workbench" aria-labelledby="round-workbench-title">
      <header>
        <div>
          <span>Round {activeRound.sequence}</span>
          <h2 id="round-workbench-title">{activeRound.name}</h2>
        </div>
        <div className="platform-workbench-header-actions">
          <PlatformStatus value={activeRound.status} />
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
            {activeRound.status === "open" ? (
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
              {canManage && (activeRound.status === "closed" || decisionKind === "adjudication") ? (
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
                    disabled={busy || (activeRound.status !== "open" && !canAdjudicateClosedRound)}
                    onChange={(event) =>
                      requestDecisionKindChange(
                        event.target.value as AnnotationDecision["decision_kind"],
                      )
                    }
                  >
                    <option value="annotation" disabled={activeRound.status === "closed" || isUnassignedManager}>Annotation</option>
                    <option value="adjudication">Adjudication</option>
                    <option value="correction" disabled={activeRound.status === "closed" || isUnassignedManager}>Correction</option>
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
                    onClick={() =>
                      requestUseSuggestion(
                        editorValue(task, currentFeedback.candidate.output),
                      )
                    }
                  >
                    <Check size={16} aria-hidden="true" />
                    Use suggestion
                  </button>
                  {decisionKind !== "adjudication" ? (
                    <>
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
                      {activeRound.assistance_policy !== "blind" &&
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
                    </>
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
                (isAdjudicating
                  ? ownAdjudications.length === 0
                  : activeRound.status === "open" && ownLatest.size !== work.roundItems.length)
              }
            >
              <Send size={17} aria-hidden="true" />
              Finalize submission
            </button>
          </footer>

          {canManage ? (
            <div className="platform-workbench-manager">
              {activeRound.status === "open" ? (
                <button type="button" onClick={() => requestRoundAction("close")} disabled={busy}>
                  Close round
                </button>
              ) : null}
              {activeRound.status === "closed" ? (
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
