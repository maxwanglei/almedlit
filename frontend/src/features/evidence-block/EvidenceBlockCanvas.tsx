import ConfirmDialog from "@/components/ConfirmDialog";
import { NativeInput, NativeSelect } from "@/components/NativeField";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import {
  createAnnotation,
  deleteAnnotation,
  getAnnotation,
  getDocumentStructure,
  getEvidenceReviewCoverage,
  listEvidenceTargets,
  listEvidenceCommands,
  listInferencePredictions,
  listInferenceRuns,
  markEvidenceReviewed,
  mergeEvidenceBlocks,
  reopenEvidenceReview,
  redoEvidenceCommand,
  reviewInferencePrediction,
  splitEvidenceBlock,
  updateAnnotation,
  undoEvidenceCommand,
} from "@/api/client";
import {
  isAnnotationVisibleToAnnotator,
  isHumanAnnotationOwnedBy,
  isMutableAssignment,
  personalAssignmentStatusLabel,
  preferredAssignment,
} from "@/lib/annotationWorkspacePolicy";
import { formatCount, formatStatus } from "@/platform/components";
import type {
  Annotation,
  Document,
  DocumentStructureParagraph,
  DocumentStructureRead,
  DocumentStructureSection,
  DocumentStructureSentence,
  EvidenceBlockTaskSettingsV1,
  EvidenceCandidatePrediction,
  EvidenceCommandSummary,
  EvidenceMergeRequest,
  InferenceRunSummary,
  PredictionReviewAction,
  EvidenceReviewCoverage,
  EvidenceTarget,
  ProjectTask,
  TaskAssignment,
} from "@/types/api";

import {
  contractRangeEnd,
  contractRangeStart,
  expandRangeEnd,
  expandRangeStart,
  rangeContainsOrdinal,
  rangesAreAdjacent,
  rangesOverlap,
} from "./evidenceBlockSelection";
import { hasEffectiveCapability, useAccess } from "@/navigation/AccessContext";
import { nextRedoCommand, nextUndoCommand } from "./evidenceCommandHistory";
import { useEvidenceBlockStore } from "./evidenceBlockStore";
import EvidencePredictionPanel from "./EvidencePredictionPanel";

interface EvidenceBlockCanvasProps {
  projectId: number;
  document: Document;
  task: ProjectTask;
  assignments: TaskAssignment[];
  selectedAssignmentId?: number | null;
  annotations: Annotation[];
  annotatorId: string;
  allowAssignmentlessEditing?: boolean;
  busy: boolean;
  setBusy: (busy: boolean) => void;
  setError: (message: string | null) => void;
  onAnnotationsChanged: (upserted: Annotation[], removedIds?: number[]) => void;
  onRefreshAnnotations: () => Promise<void>;
  onActiveAssignmentChange?: (assignment: TaskAssignment | null) => void;
  onSaveStatusChange?: (status: "idle" | "saving" | "saved" | "error") => void;
  onDirtyChange?: (dirty: boolean) => void;
}

interface TargetOption {
  target: EvidenceTarget;
  versionId: number;
  versionNumber: number;
  text: string;
  guidance: string | null;
  inclusionGuidance: string | null;
  exclusionGuidance: string | null;
}

const PREDICTION_PAGE_SIZE = 100;

const DEFAULT_SETTINGS: EvidenceBlockTaskSettingsV1 = {
  schema_version: "1",
  active_target_ids: [],
  sentence_boundaries: true,
  multi_paragraph_allowed: true,
  cross_section_allowed: false,
  same_target_overlap_allowed: false,
  adjacency_allowed: true,
  soft_token_warning: 3072,
  model_context_tokens: 4096,
  window_overlap_tokens: 512,
  review_scope: "document",
  keyboard_shortcuts: {
    create: "e",
    expand_start: "shift+arrowup",
    expand_end: "shift+arrowdown",
    contract_start: "alt+arrowup",
    contract_end: "alt+arrowdown",
    merge: "m",
    split: "s",
    delete: "delete",
    mark_reviewed: "r",
    cancel: "escape",
  },
};

function asSettings(task: ProjectTask): EvidenceBlockTaskSettingsV1 {
  const configured = task.settings as Partial<EvidenceBlockTaskSettingsV1>;
  return {
    ...DEFAULT_SETTINGS,
    ...configured,
    keyboard_shortcuts: {
      ...DEFAULT_SETTINGS.keyboard_shortcuts,
      ...(configured.keyboard_shortcuts ?? {}),
    },
  };
}

function eventShortcut(event: {
  ctrlKey: boolean;
  metaKey: boolean;
  altKey: boolean;
  shiftKey: boolean;
  key: string;
}): string {
  const modifiers = [
    event.ctrlKey ? "ctrl" : null,
    event.metaKey ? "meta" : null,
    event.altKey ? "alt" : null,
    event.shiftKey ? "shift" : null,
  ].filter((item): item is string => item !== null);
  return [...modifiers, event.key.toLowerCase()].join("+");
}

const SAFE_HEX_COLOR = /^#(?:[0-9a-f]{3,4}|[0-9a-f]{6}|[0-9a-f]{8})$/i;
const SAFE_NAMED_COLOR = /^[a-z]{3,32}$/i;
const SAFE_RGB_COLOR =
  /^rgba?\([ ]*\d{1,3}(?:\.\d+)?%?[ ]*(?:,[ ]*\d{1,3}(?:\.\d+)?%?[ ]*,[ ]*\d{1,3}(?:\.\d+)?%?(?:[ ]*,[ ]*(?:0(?:\.\d+)?|1(?:\.0+)?|\.\d+|\d{1,3}(?:\.\d+)?%))?|[ ]+\d{1,3}(?:\.\d+)?%?[ ]+\d{1,3}(?:\.\d+)?%?(?:[ ]*\/[ ]*(?:0(?:\.\d+)?|1(?:\.0+)?|\.\d+|\d{1,3}(?:\.\d+)?%))?)[ ]*\)$/i;
const SAFE_HSL_COLOR =
  /^hsla?\([ ]*-?\d{1,3}(?:\.\d+)?(?:deg|rad|grad|turn)?[ ]*(?:,[ ]*\d{1,3}(?:\.\d+)?%[ ]*,[ ]*\d{1,3}(?:\.\d+)?%(?:[ ]*,[ ]*(?:0(?:\.\d+)?|1(?:\.0+)?|\.\d+|\d{1,3}(?:\.\d+)?%))?|[ ]+\d{1,3}(?:\.\d+)?%[ ]+\d{1,3}(?:\.\d+)?%(?:[ ]*\/[ ]*(?:0(?:\.\d+)?|1(?:\.0+)?|\.\d+|\d{1,3}(?:\.\d+)?%))?)[ ]*\)$/i;
const SAFE_VAR_COLOR = /^var\(--[a-z0-9_-]+\)$/i;

function safeLabelColor(color: string | null | undefined): string | undefined {
  if (!color) return undefined;
  const trimmed = color.trim();
  if (!trimmed || /[\r\n\t]/.test(trimmed)) return undefined;
  if (
    SAFE_HEX_COLOR.test(trimmed) ||
    SAFE_NAMED_COLOR.test(trimmed) ||
    SAFE_RGB_COLOR.test(trimmed) ||
    SAFE_HSL_COLOR.test(trimmed) ||
    SAFE_VAR_COLOR.test(trimmed)
  ) {
    return trimmed;
  }
  return undefined;
}

function mergeStructurePages(pages: DocumentStructureRead[]): DocumentStructureRead {
  const first = pages[0];
  const byId = <T extends { id: number }>(items: T[][]): T[] =>
    Array.from(new Map(items.flat().map((item) => [item.id, item])).values());
  const sentences = byId(pages.map((page) => page.sentences)).sort(
    (left, right) => left.ordinal - right.ordinal,
  );
  return {
    ...first,
    range: {
      start_ordinal: 0,
      end_ordinal: sentences.length,
      total_sentences: first.range.total_sentences,
      has_more: false,
    },
    sections: byId(pages.map((page) => page.sections)).sort(
      (left, right) => left.ordinal - right.ordinal,
    ),
    paragraphs: byId(pages.map((page) => page.paragraphs)).sort(
      (left, right) => left.ordinal - right.ordinal,
    ),
    sentences,
  };
}

async function loadCompleteStructure(
  documentId: number,
  versionId: number,
  isCancelled: () => boolean = () => false,
): Promise<DocumentStructureRead | null> {
  const pages: DocumentStructureRead[] = [];
  let start = 0;
  let hasMore = true;
  while (hasMore) {
    if (isCancelled()) {
      return null;
    }
    const page = await getDocumentStructure(documentId, {
      versionId,
      sentenceStart: start,
      sentenceLimit: 500,
    });
    if (isCancelled()) {
      return null;
    }
    pages.push(page);
    hasMore = page.range.has_more;
    if (!hasMore) {
      break;
    }
    const next = page.range.end_ordinal;
    if (next <= start) {
      throw new Error("The structure API returned a non-advancing sentence range.");
    }
    start = next;
  }
  return mergeStructurePages(pages);
}

function targetOptions(
  targets: EvidenceTarget[],
  assignments: TaskAssignment[],
  settings: EvidenceBlockTaskSettingsV1,
): TargetOption[] {
  const assignedVersionIds = new Set(
    assignments
      .map((assignment) => assignment.target_version_id)
      .filter((value): value is number => value !== null && value !== undefined),
  );
  const activeTargetIds = new Set(settings.active_target_ids);
  const options: TargetOption[] = [];

  targets.forEach((target) => {
    target.versions.forEach((version) => {
      const assigned = assignedVersionIds.has(version.id);
      const active =
        assignedVersionIds.size === 0 &&
        target.is_active &&
        target.active_version_id === version.id &&
        (activeTargetIds.size === 0 || activeTargetIds.has(target.id));
      if (assigned || active) {
        options.push({
          target,
          versionId: version.id,
          versionNumber: version.version_number,
          text: version.text,
          guidance: version.guidance,
          inclusionGuidance: version.inclusion_guidance,
          exclusionGuidance: version.exclusion_guidance,
        });
      }
    });
  });
  return options.sort((left, right) =>
    left.target.name.localeCompare(right.target.name) || left.versionNumber - right.versionNumber,
  );
}

function preferredTargetVersionId(
  options: TargetOption[],
  assignments: TaskAssignment[],
  currentTargetVersionId: number | null,
): number | null {
  const availableVersionIds = new Set(options.map((option) => option.versionId));
  const currentIsMutable = assignments.some(
    (assignment) =>
      assignment.target_version_id === currentTargetVersionId && isMutableAssignment(assignment),
  );
  if (
    currentTargetVersionId !== null &&
    availableVersionIds.has(currentTargetVersionId) &&
    currentIsMutable
  ) {
    return currentTargetVersionId;
  }

  const mutableTargetVersionId = assignments.find(
    (assignment) =>
      assignment.target_version_id !== null &&
      assignment.target_version_id !== undefined &&
      availableVersionIds.has(assignment.target_version_id) &&
      isMutableAssignment(assignment),
  )?.target_version_id;
  if (mutableTargetVersionId !== null && mutableTargetVersionId !== undefined) {
    return mutableTargetVersionId;
  }

  if (currentTargetVersionId !== null && availableVersionIds.has(currentTargetVersionId)) {
    return currentTargetVersionId;
  }
  return options[0]?.versionId ?? null;
}

function sameLabelSet(left: string[], right: string[]): boolean {
  if (left.length !== right.length) return false;
  const leftSorted = [...left].sort();
  const rightSorted = [...right].sort();
  return leftSorted.every((item, index) => item === rightSorted[index]);
}

function annotationRange(annotation: Annotation): { startOrdinal: number; endOrdinal: number } | null {
  const block = annotation.evidence_block;
  return block?.start_sentence_ordinal === undefined || block.end_sentence_ordinal === undefined
    ? null
    : { startOrdinal: block.start_sentence_ordinal, endOrdinal: block.end_sentence_ordinal };
}

function sentenceStateClass(
  sentence: DocumentStructureSentence,
  selection: { startOrdinal: number; endOrdinal: number } | null,
  blocks: Annotation[],
  predictions: EvidenceCandidatePrediction[],
  coverage: EvidenceReviewCoverage | null,
): string {
  const classes = ["eb-sentence"];
  if (selection && rangeContainsOrdinal(selection, sentence.ordinal)) {
    classes.push("selected");
  }
  const containing = blocks.filter((annotation) => {
    const range = annotationRange(annotation);
    return range ? rangeContainsOrdinal(range, sentence.ordinal) : false;
  });
  if (containing.some((annotation) => annotation.status === "gold")) {
    classes.push("gold");
  }
  if (containing.some((annotation) => annotation.source === "model")) {
    classes.push("prediction");
  }
  if (containing.some((annotation) => annotation.source === "human")) {
    classes.push("human");
  }
  const containingPredictions = predictions.filter(
    (prediction) =>
      prediction.start_sentence_ordinal <= sentence.ordinal &&
      prediction.end_sentence_ordinal >= sentence.ordinal,
  );
  if (containingPredictions.length > 0) {
    classes.push("prediction");
  }
  if (containingPredictions.some((prediction) => prediction.review_status === "pending")) {
    classes.push("prediction-pending");
  } else if (containingPredictions.length > 0) {
    classes.push("prediction-reviewed");
  }
  const reviewed = coverage?.intervals.some((interval) =>
    rangeContainsOrdinal(
      { startOrdinal: interval.start_sentence_ordinal, endOrdinal: interval.end_sentence_ordinal },
      sentence.ordinal,
    ),
  );
  classes.push(reviewed ? "reviewed" : "unreviewed");
  return classes.join(" ");
}

export default function EvidenceBlockCanvas({
  projectId,
  document,
  task,
  assignments,
  selectedAssignmentId,
  annotations,
  annotatorId,
  allowAssignmentlessEditing = false,
  busy,
  setBusy,
  setError,
  onAnnotationsChanged,
  onRefreshAnnotations,
  onActiveAssignmentChange,
  onSaveStatusChange,
  onDirtyChange,
}: EvidenceBlockCanvasProps): React.ReactElement {
  const access = useAccess();
  const inferenceEnabled = access.ready && hasEffectiveCapability(access, "inference");
  const settings = useMemo(() => asSettings(task), [task]);
  const [targets, setTargets] = useState<EvidenceTarget[]>([]);
  const [targetVersionId, setSelectedTargetVersionId] = useState<number | null>(null);
  const [structure, setStructure] = useState<DocumentStructureRead | null>(null);
  const [coverage, setCoverage] = useState<EvidenceReviewCoverage | null>(null);
  const [note, setNote] = useState("");
  const [labels, setLabels] = useState<string[]>([]);
  const [labelsEditedForMerge, setLabelsEditedForMerge] = useState(false);
  const [noteEditedForMerge, setNoteEditedForMerge] = useState(false);
  const [selectionIntent, setSelectionIntent] = useState<"block" | "review">("block");
  const [checkedBlockIds, setCheckedBlockIds] = useState<number[]>([]);
  const checkedBlockIdsKey = checkedBlockIds.join(",");

  useEffect(() => {
    setLabelsEditedForMerge(false);
    setNoteEditedForMerge(false);
  }, [checkedBlockIdsKey]);
  const [dragging, setDragging] = useState(false);
  const [inferenceRuns, setInferenceRuns] = useState<InferenceRunSummary[]>([]);
  const [inferenceRunsError, setInferenceRunsError] = useState<string | null>(null);
  const [selectedInferenceRunId, setSelectedInferenceRunId] = useState<number | null>(null);
  const [predictions, setPredictions] = useState<EvidenceCandidatePrediction[]>([]);
  const [selectedPredictionId, setSelectedPredictionId] = useState<number | null>(null);
  const [predictionLoading, setPredictionLoading] = useState(false);
  const [predictionMessage, setPredictionMessage] = useState<string | null>(null);
  const [commands, setCommands] = useState<EvidenceCommandSummary[]>([]);
  const [commandLoading, setCommandLoading] = useState(false);
  const [mutating, setMutating] = useState(false);
  const [pendingDiscardAction, setPendingDiscardAction] = useState<(() => void) | null>(null);
  const loadGeneration = useRef(0);
  const predictionLoadGeneration = useRef(0);
  const commandLoadGeneration = useRef(0);
  const mountedRef = useRef(true);
  const inFlightMutationRef = useRef(false);
  const loadingStructureRef = useRef(false);
  const scopeVersionRef = useRef(0);
  const mutationIdRef = useRef(0);
  const setBusyRef = useRef(setBusy);
  setBusyRef.current = setBusy;
  const onSaveStatusChangeRef = useRef(onSaveStatusChange);
  onSaveStatusChangeRef.current = onSaveStatusChange;
  const onDirtyChangeRef = useRef(onDirtyChange);
  onDirtyChangeRef.current = onDirtyChange;
  const syncBusy = useCallback((): void => {
    setBusyRef.current(inFlightMutationRef.current || loadingStructureRef.current);
  }, []);
  const isBusy = busy || mutating;

  const selection = useEvidenceBlockStore((state) => state.selection);
  const selectedAnnotationId = useEvidenceBlockStore((state) => state.selectedAnnotationId);
  const setScope = useEvidenceBlockStore((state) => state.setScope);
  const startSelection = useEvidenceBlockStore((state) => state.startSelection);
  const extendSelection = useEvidenceBlockStore((state) => state.extendSelection);
  const setSelection = useEvidenceBlockStore((state) => state.setSelection);
  const clearSelection = useEvidenceBlockStore((state) => state.clearSelection);
  const selectAnnotation = useEvidenceBlockStore((state) => state.selectAnnotation);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      loadGeneration.current += 1;
      predictionLoadGeneration.current += 1;
      commandLoadGeneration.current += 1;
      scopeVersionRef.current += 1;
      mutationIdRef.current += 1;
      const hadInFlightMutation = inFlightMutationRef.current;
      const hadActivity = hadInFlightMutation || loadingStructureRef.current;
      inFlightMutationRef.current = false;
      loadingStructureRef.current = false;
      if (hadActivity) {
        syncBusy();
      }
      if (hadInFlightMutation) {
        onSaveStatusChangeRef.current?.("idle");
      }
      onDirtyChangeRef.current?.(false);
      setScope(null);
      clearSelection();
      selectAnnotation(null);
    };
  }, [clearSelection, selectAnnotation, setScope, syncBusy]);

  const documentAssignments = useMemo(
    () =>
      assignments.filter(
        (assignment) =>
          assignment.document_id === document.id &&
          assignment.task_id === task.id &&
          assignment.annotator_id === annotatorId,
      ),
    [annotatorId, assignments, document.id, task.id],
  );
  const requestedAssignment = useMemo(
    () => documentAssignments.find((assignment) => assignment.id === selectedAssignmentId) ?? null,
    [documentAssignments, selectedAssignmentId],
  );
  const selectedTargetVersionId = targetVersionId;
  const options = useMemo(
    () => targetOptions(targets, documentAssignments, settings),
    [documentAssignments, settings, targets],
  );
  const selectedTargetOption = useMemo(
    () => options.find((option) => option.versionId === selectedTargetVersionId) ?? null,
    [options, selectedTargetVersionId],
  );

  useEffect(() => {
    let active = true;
    void listEvidenceTargets(projectId)
      .then((items) => {
        if (active && mountedRef.current) {
          setTargets(items);
        }
      })
      .catch((error: unknown) => {
        if (active && mountedRef.current) {
          setError(error instanceof Error ? error.message : "Unable to load evidence targets.");
        }
      });
    return () => {
      active = false;
    };
  }, [projectId, setError]);

  useEffect(() => {
    let active = true;
    setInferenceRunsError(null);
    setInferenceRuns([]);
    if (!inferenceEnabled) return;
    void listInferenceRuns(projectId)
      .then((items) => {
        if (active && mountedRef.current) {
          setInferenceRuns(items);
        }
      })
      .catch((error: unknown) => {
        if (active && mountedRef.current) {
          setInferenceRuns([]);
          setInferenceRunsError(
            error instanceof Error ? error.message : "Unable to discover inference runs.",
          );
        }
      });
    return () => {
      active = false;
    };
  }, [inferenceEnabled, projectId]);

  useEffect(() => {
    setSelectedTargetVersionId((current) =>
      requestedAssignment?.target_version_id ?? preferredTargetVersionId(options, documentAssignments, current),
    );
  }, [documentAssignments, options, requestedAssignment?.id, requestedAssignment?.target_version_id]);

  const selectedAssignment = useMemo(
    () => {
      if (requestedAssignment?.target_version_id === selectedTargetVersionId) return requestedAssignment;
      const targetAssignments = documentAssignments.filter(
        (assignment) => assignment.target_version_id === selectedTargetVersionId,
      );
      return (
        preferredAssignment(targetAssignments) ??
        preferredAssignment(
          documentAssignments.filter((assignment) => assignment.target_version_id == null),
        )
      );
    },
    [documentAssignments, requestedAssignment, selectedTargetVersionId],
  );
  useEffect(() => {
    if (requestedAssignment && requestedAssignment.target_version_id !== selectedTargetVersionId) return;
    if ((selectedAssignment?.id ?? null) === (selectedAssignmentId ?? null)) return;
    onActiveAssignmentChange?.(selectedAssignment);
  }, [onActiveAssignmentChange, requestedAssignment, selectedAssignment, selectedAssignmentId, selectedTargetVersionId]);
  const structureVersionId =
    selectedAssignment?.structure_version_id ?? document.active_structure_version_id;
  const assignmentEditable = selectedAssignment
    ? isMutableAssignment(selectedAssignment)
    : allowAssignmentlessEditing && documentAssignments.length === 0;

  useEffect(() => {
    scopeVersionRef.current += 1;
    mutationIdRef.current += 1;
    if (inFlightMutationRef.current) {
      inFlightMutationRef.current = false;
      setMutating(false);
      syncBusy();
      onSaveStatusChangeRef.current?.("idle");
    }
    setNote("");
    setLabels([]);
    setLabelsEditedForMerge(false);
    setNoteEditedForMerge(false);
    setCheckedBlockIds([]);
    setSelectedPredictionId(null);
    setSelectionIntent("block");
    setPendingDiscardAction(null);
    setDragging(false);
  }, [document.id, selectedTargetVersionId, structureVersionId, syncBusy]);

  const compatibleInferenceRuns = useMemo(
    () =>
      (inferenceEnabled ? inferenceRuns : []).filter((run) =>
        run.project_id !== projectId || selectedTargetVersionId === null
          ? false
          : run.target_version_ids.includes(selectedTargetVersionId),
      ),
    [inferenceEnabled, inferenceRuns, projectId, selectedTargetVersionId],
  );

  useEffect(() => {
    if (compatibleInferenceRuns.length === 0) {
      setSelectedInferenceRunId(null);
      setPredictions([]);
      setSelectedPredictionId(null);
      return;
    }
    if (!compatibleInferenceRuns.some((run) => run.id === selectedInferenceRunId)) {
      const completed = compatibleInferenceRuns.find((run) => run.status === "succeeded");
      setSelectedInferenceRunId((completed ?? compatibleInferenceRuns[0]).id);
      setSelectedPredictionId(null);
    }
  }, [compatibleInferenceRuns, selectedInferenceRunId]);

  const refreshPredictions = useCallback(async (): Promise<void> => {
    if (!mountedRef.current) return;
    const generation = ++predictionLoadGeneration.current;
    setPredictions([]);
    setPredictionMessage(null);
    if (
      selectedInferenceRunId === null ||
      selectedTargetVersionId === null ||
      structureVersionId === null ||
      !compatibleInferenceRuns.some((run) => run.id === selectedInferenceRunId)
    ) {
      setPredictionLoading(false);
      return;
    }
    setPredictionLoading(true);
    try {
      const items = new Map<number, EvidenceCandidatePrediction>();
      let offset = 0;
      while (mountedRef.current && generation === predictionLoadGeneration.current) {
        const page = await listInferencePredictions(selectedInferenceRunId, {
          documentId: document.id,
          targetVersionId: selectedTargetVersionId,
          limit: PREDICTION_PAGE_SIZE,
          offset,
        });
        if (!mountedRef.current || generation !== predictionLoadGeneration.current) return;
        const previousSize = items.size;
        page.forEach((prediction) => items.set(prediction.id, prediction));
        if (page.length > 0 && items.size === previousSize) {
          throw new Error("Prediction loading did not advance. Please refresh to try again.");
        }
        // Advance by the API page size before filtering out other structures.
        offset += page.length;
        if (page.length < PREDICTION_PAGE_SIZE) {
          setPredictions(
            Array.from(items.values()).filter(
              (prediction) => prediction.structure_version_id === structureVersionId,
            ),
          );
          break;
        }
      }
    } catch (error) {
      if (mountedRef.current && generation === predictionLoadGeneration.current) {
        setPredictions([]);
        setPredictionMessage(
          error instanceof Error ? error.message : "Unable to load prediction candidates.",
        );
      }
    } finally {
      if (mountedRef.current && generation === predictionLoadGeneration.current) {
        setPredictionLoading(false);
      }
    }
  }, [
    compatibleInferenceRuns,
    document.id,
    selectedInferenceRunId,
    selectedTargetVersionId,
    structureVersionId,
  ]);

  const refreshCommands = useCallback(async (): Promise<void> => {
    if (!mountedRef.current) return;
    if (selectedTargetVersionId === null || structureVersionId === null) {
      commandLoadGeneration.current += 1;
      setCommands([]);
      setCommandLoading(false);
      return;
    }
    const generation = ++commandLoadGeneration.current;
    setCommandLoading(true);
    try {
      const items = await listEvidenceCommands(projectId, {
        mineOnly: true,
        documentId: document.id,
        targetVersionId: selectedTargetVersionId,
        structureVersionId,
        guidelineVersionId: selectedAssignment?.guideline_version_id,
      });
      if (mountedRef.current && generation === commandLoadGeneration.current) {
        setCommands(items);
      }
    } catch (error) {
      if (mountedRef.current && generation === commandLoadGeneration.current) {
        setCommands([]);
        setError(error instanceof Error ? error.message : "Unable to load evidence command history.");
      }
    } finally {
      if (mountedRef.current && generation === commandLoadGeneration.current) {
        setCommandLoading(false);
      }
    }
  }, [
    document.id,
    projectId,
    selectedAssignment?.guideline_version_id,
    selectedTargetVersionId,
    setError,
    structureVersionId,
  ]);

  useEffect(() => {
    void refreshPredictions();
    return () => {
      predictionLoadGeneration.current += 1;
    };
  }, [refreshPredictions]);

  useEffect(() => {
    setCommands([]);
    void refreshCommands();
    return () => {
      commandLoadGeneration.current += 1;
    };
  }, [refreshCommands, structureVersionId]);

  useEffect(() => {
    const generation = ++loadGeneration.current;
    if (selectedTargetVersionId === null || structureVersionId === null) {
      if (loadingStructureRef.current) {
        loadingStructureRef.current = false;
        syncBusy();
      }
      setStructure(null);
      setCoverage(null);
      setScope(null);
      clearSelection();
      selectAnnotation(null);
      return;
    }

    const controller = new AbortController();
    const isCancelled = (): boolean =>
      controller.signal.aborted ||
      !mountedRef.current ||
      generation !== loadGeneration.current;

    setScope({
      documentId: document.id,
      targetVersionId: selectedTargetVersionId,
      structureVersionId,
    });
    loadingStructureRef.current = true;
    syncBusy();
    setError(null);
    Promise.all([
      loadCompleteStructure(document.id, structureVersionId, isCancelled),
      getEvidenceReviewCoverage(
        projectId,
        document.id,
        selectedTargetVersionId,
        structureVersionId,
        selectedAssignment?.guideline_version_id,
      ).then(
        (value) => ({ ok: true as const, value }),
        (reason: unknown) => ({ ok: false as const, reason }),
      ),
    ])
      .then(([nextStructure, coverageResult]) => {
        if (isCancelled() || nextStructure === null) {
          return;
        }
        setStructure(nextStructure);
        if (coverageResult.ok) {
          setCoverage(coverageResult.value);
        } else {
          setCoverage(null);
          setError(
            coverageResult.reason instanceof Error
              ? coverageResult.reason.message
              : "Unable to load review coverage.",
          );
        }
      })
      .catch((error: unknown) => {
        if (!isCancelled()) {
          setError(error instanceof Error ? error.message : "Unable to load document structure.");
        }
      })
      .finally(() => {
        if (!isCancelled()) {
          loadingStructureRef.current = false;
          syncBusy();
        }
      });

    return () => {
      controller.abort();
      loadGeneration.current += 1;
      if (loadingStructureRef.current) {
        loadingStructureRef.current = false;
        syncBusy();
      }
    };
  }, [
    clearSelection,
    document.id,
    projectId,
    selectAnnotation,
    selectedAssignment?.guideline_version_id,
    selectedTargetVersionId,
    setError,
    setScope,
    structureVersionId,
    syncBusy,
  ]);

  useEffect(() => {
    const stopDragging = (): void => setDragging(false);
    window.addEventListener("pointerup", stopDragging);
    window.addEventListener("pointercancel", stopDragging);
    return () => {
      window.removeEventListener("pointerup", stopDragging);
      window.removeEventListener("pointercancel", stopDragging);
    };
  }, []);

  const targetBlocks = useMemo(
    () =>
      annotations.filter(
        (annotation) =>
          annotation.annotation_type === "evidence_block" &&
          isAnnotationVisibleToAnnotator(annotation, annotatorId) &&
          annotation.evidence_block?.target_version_id === selectedTargetVersionId &&
          annotation.evidence_block?.structure_version_id === structureVersionId &&
          (selectedAssignment === null ||
            annotation.guideline_version_id === selectedAssignment.guideline_version_id),
      ),
    [annotations, annotatorId, selectedAssignment, selectedTargetVersionId, structureVersionId],
  );

  const sentenceByOrdinal = useMemo(
    () => new Map((structure?.sentences ?? []).map((sentence) => [sentence.ordinal, sentence])),
    [structure],
  );
  const selectedStartSentence = selection ? sentenceByOrdinal.get(selection.startOrdinal) : undefined;
  const selectedEndSentence = selection ? sentenceByOrdinal.get(selection.endOrdinal) : undefined;
  const selectedBlock = targetBlocks.find((annotation) => annotation.id === selectedAnnotationId) ?? null;
  const selectedBlockEditable = Boolean(
    selectedBlock &&
      isHumanAnnotationOwnedBy(selectedBlock, annotatorId) &&
      selectedBlock.status !== "gold" &&
      !selectedBlock.evidence_block?.locked,
  );
  const boundsDirty = Boolean(
    selectedBlock &&
      selectedBlockEditable &&
      selection &&
      (selection.startOrdinal !== selectedBlock.evidence_block?.start_sentence_ordinal ||
        selection.endOrdinal !== selectedBlock.evidence_block?.end_sentence_ordinal),
  );
  const metadataDirty = Boolean(
    selectedBlock &&
      selectedBlockEditable &&
      (note !== (selectedBlock.evidence_block?.note ?? "") ||
        !sameLabelSet(labels, selectedBlock.evidence_block?.labels ?? [])),
  );
  const blockEditDirty = boundsDirty || metadataDirty;
  const editorReadOnly = !assignmentEditable || Boolean(selectedBlock && !selectedBlockEditable);

  useEffect(() => {
    onDirtyChangeRef.current?.(blockEditDirty);
  }, [blockEditDirty]);

  useEffect(() => {
    if (!blockEditDirty) {
      setPendingDiscardAction(null);
    }
  }, [blockEditDirty]);

  useEffect(() => {
    if (!blockEditDirty) return;
    const handleBeforeUnload = (event: BeforeUnloadEvent): void => {
      event.preventDefault();
      event.returnValue = "";
    };
    window.addEventListener("beforeunload", handleBeforeUnload);
    return () => window.removeEventListener("beforeunload", handleBeforeUnload);
  }, [blockEditDirty]);

  const resetSelectionAndEditor = useCallback(
    (options?: { clearChecked?: boolean }): void => {
      clearSelection();
      selectAnnotation(null);
      setSelectedPredictionId(null);
      setNote("");
      setLabels([]);
      setLabelsEditedForMerge(false);
      setNoteEditedForMerge(false);
      setPendingDiscardAction(null);
      if (options?.clearChecked) {
        setCheckedBlockIds([]);
      }
    },
    [clearSelection, selectAnnotation],
  );

  const syncEditorToAnnotation = useCallback(
    (annotation: Annotation | null | undefined): void => {
      const block = annotation?.evidence_block;
      if (!annotation || !block) {
        resetSelectionAndEditor();
        return;
      }
      setSelectionIntent("block");
      setSelectedPredictionId(null);
      selectAnnotation(annotation.id);
      setSelection(
        block.start_sentence_id,
        block.end_sentence_id,
        block.start_sentence_ordinal ?? 0,
        block.end_sentence_ordinal ?? 0,
      );
      setLabels(block.labels ?? []);
      setNote(block.note ?? "");
      setLabelsEditedForMerge(false);
      setNoteEditedForMerge(false);
      setPendingDiscardAction(null);
    },
    [resetSelectionAndEditor, selectAnnotation, setSelection],
  );

  const cancelEditState = useCallback((): void => {
    resetSelectionAndEditor({ clearChecked: true });
  }, [resetSelectionAndEditor]);

  const prevTargetBlockIdsRef = useRef<Set<number>>(new Set());
  useEffect(() => {
    const currentIds = new Set(targetBlocks.map((annotation) => annotation.id));
    const checkableIds = new Set(
      targetBlocks
        .filter(
          (annotation) =>
            !annotation.evidence_block?.locked && annotation.status !== "gold",
        )
        .map((annotation) => annotation.id),
    );
    setCheckedBlockIds((current) => {
      if (current.length === 0) return current;
      const next = current.filter((id) => checkableIds.has(id));
      return next.length === current.length ? current : next;
    });
    if (
      selectedAnnotationId !== null &&
      prevTargetBlockIdsRef.current.has(selectedAnnotationId) &&
      !currentIds.has(selectedAnnotationId)
    ) {
      resetSelectionAndEditor();
    }
    prevTargetBlockIdsRef.current = currentIds;
  }, [resetSelectionAndEditor, selectedAnnotationId, targetBlocks]);

  const guardDirtyBlockSwitch = useCallback(
    (nextAction: () => void): void => {
      if (!blockEditDirty) {
        nextAction();
        return;
      }
      setPendingDiscardAction(() => nextAction);
    },
    [blockEditDirty],
  );
  const selectedSentences = useMemo(
    () =>
      selection
        ? (structure?.sentences ?? []).filter((sentence) =>
            rangeContainsOrdinal(selection, sentence.ordinal),
          )
        : [],
    [selection, structure],
  );
  const selectedParagraphCount = useMemo(
    () => new Set(selectedSentences.map((sentence) => sentence.paragraph_id)).size,
    [selectedSentences],
  );
  const selectedSectionCount = useMemo(
    () => new Set(selectedSentences.map((sentence) => sentence.section_id)).size,
    [selectedSentences],
  );
  const estimatedTokenCount = useMemo(() => {
    const selectedText = selectedSentences.map((sentence) => sentence.text).join(" ");
    return selectedText ? Math.max(1, Math.ceil(selectedText.length / 4)) : 0;
  }, [selectedSentences]);

  const mutate = useCallback(
    async (operation: (isCurrent: () => boolean) => Promise<void>): Promise<void> => {
      if (
        !mountedRef.current ||
        inFlightMutationRef.current ||
        busy ||
        mutating ||
        selectedTargetVersionId === null ||
        structureVersionId === null
      ) {
        return;
      }
      if (!assignmentEditable) {
        setError(
          allowAssignmentlessEditing
            ? "This task is read-only because it has already been submitted."
            : "This assignment is read-only because it has already been submitted or closed.",
        );
        return;
      }
      const myScopeVersion = scopeVersionRef.current;
      const myMutationId = ++mutationIdRef.current;
      const isCurrent = (): boolean =>
        mountedRef.current &&
        scopeVersionRef.current === myScopeVersion &&
        mutationIdRef.current === myMutationId;

      inFlightMutationRef.current = true;
      setMutating(true);
      syncBusy();
      onSaveStatusChangeRef.current?.("saving");
      setError(null);
      try {
        await operation(isCurrent);
        if (!isCurrent()) return;
        await refreshCommands();
        if (!isCurrent()) return;
        onSaveStatusChangeRef.current?.("saved");
      } catch (error) {
        if (!isCurrent()) return;
        onSaveStatusChangeRef.current?.("error");
        setError(error instanceof Error ? error.message : "Evidence block operation failed.");
      } finally {
        if (mutationIdRef.current === myMutationId) {
          inFlightMutationRef.current = false;
          if (mountedRef.current) {
            setMutating(false);
          }
          syncBusy();
        }
      }
    },
    [
      allowAssignmentlessEditing,
      assignmentEditable,
      busy,
      mutating,
      refreshCommands,
      selectedTargetVersionId,
      setError,
      structureVersionId,
      syncBusy,
    ],
  );

  const commandToUndo = useMemo(
    () => nextUndoCommand(commands),
    [commands],
  );
  const commandToRedo = useMemo(
    () => nextRedoCommand(commands),
    [commands],
  );

  const executeHistoryCommand = useCallback(
    (action: "undo" | "redo"): void => {
      const command = action === "undo" ? commandToUndo : commandToRedo;
      if (isBusy || commandLoading || !assignmentEditable || !command || selectedTargetVersionId === null || structureVersionId === null) {
        return;
      }
      guardDirtyBlockSwitch(() => {
        void mutate(async (isCurrent) => {
          if (action === "undo") {
            await undoEvidenceCommand(command.command_group_key);
          } else {
            await redoEvidenceCommand(command.command_group_key);
          }
          if (!isCurrent()) return;
          await onRefreshAnnotations();
          if (!isCurrent()) return;
          try {
            const nextCoverage = await getEvidenceReviewCoverage(
              projectId,
              document.id,
              selectedTargetVersionId,
              structureVersionId,
              selectedAssignment?.guideline_version_id,
            );
            if (!isCurrent()) return;
            setCoverage(nextCoverage);
          } catch (caught: unknown) {
            if (!isCurrent()) return;
            setCoverage(null);
            setError(
              caught instanceof Error
                ? caught.message
                : "Unable to load review coverage.",
            );
          }
          resetSelectionAndEditor({ clearChecked: true });
        });
      });
    },
    [
      assignmentEditable,
      commandLoading,
      commandToRedo,
      commandToUndo,
      document.id,
      guardDirtyBlockSwitch,
      isBusy,
      mutate,
      onRefreshAnnotations,
      projectId,
      resetSelectionAndEditor,
      selectedAssignment?.guideline_version_id,
      selectedTargetVersionId,
      setError,
      structureVersionId,
    ],
  );

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent): void => {
      if (
        isBusy ||
        commandLoading ||
        window.document.querySelector('[role="dialog"][aria-modal="true"], [role="alertdialog"][aria-modal="true"], dialog[open]')
      ) return;
      const target = event.target as HTMLElement | null;
      if (
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target instanceof HTMLSelectElement ||
        target?.isContentEditable
      ) {
        return;
      }
      if (eventShortcut(event) === settings.keyboard_shortcuts.cancel) {
        guardDirtyBlockSwitch(() => cancelEditState());
        return;
      }
      const undoShortcut =
        (event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z" && !event.shiftKey;
      const redoShortcut =
        ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z" && event.shiftKey) ||
        ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "y");
      if (undoShortcut || redoShortcut) {
        event.preventDefault();
        executeHistoryCommand(redoShortcut ? "redo" : "undo");
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [cancelEditState, commandLoading, executeHistoryCommand, guardDirtyBlockSwitch, isBusy, settings.keyboard_shortcuts.cancel]);

  function adjustSelection(
    action: "expand-start" | "expand-end" | "contract-start" | "contract-end",
  ): void {
    if (!selection || !structure || structure.sentences.length === 0) {
      return;
    }
    const maximumOrdinal = structure.sentences[structure.sentences.length - 1].ordinal;
    const current = {
      startOrdinal: selection.startOrdinal,
      endOrdinal: selection.endOrdinal,
    };
    const next =
      action === "expand-start"
        ? expandRangeStart(current, 0)
        : action === "expand-end"
          ? expandRangeEnd(current, maximumOrdinal)
          : action === "contract-start"
            ? contractRangeStart(current)
            : contractRangeEnd(current);
    const start = sentenceByOrdinal.get(next.startOrdinal);
    const end = sentenceByOrdinal.get(next.endOrdinal);
    if (start && end) {
      setSelection(start.id, end.id, start.ordinal, end.ordinal);
    }
  }

  function validateSelection(
    excludeSelectedAnnotation = false,
  ): [DocumentStructureSentence, DocumentStructureSentence] | null {
    if (selectionIntent !== "block") {
      setError("Switch to Block selection before editing evidence blocks.");
      return null;
    }
    if (!selectedStartSentence || !selectedEndSentence || selectedTargetVersionId === null) {
      setError("Select one or more complete sentences first.");
      return null;
    }
    if (
      !settings.multi_paragraph_allowed &&
      selectedStartSentence.paragraph_id !== selectedEndSentence.paragraph_id
    ) {
      setError("Evidence blocks cannot cross paragraph boundaries for this task.");
      return null;
    }
    if (
      !settings.cross_section_allowed &&
      selectedStartSentence.section_id !== selectedEndSentence.section_id
    ) {
      setError("Evidence blocks cannot cross section boundaries for this task.");
      return null;
    }
    const candidate = {
      startOrdinal: selectedStartSentence.ordinal,
      endOrdinal: selectedEndSentence.ordinal,
    };
    if (
      !settings.same_target_overlap_allowed &&
      targetBlocks.some((annotation) => {
        if (
          (excludeSelectedAnnotation && annotation.id === selectedAnnotationId) ||
          annotation.source !== "human"
        ) {
          return false;
        }
        const existing = annotationRange(annotation);
        return existing ? rangesOverlap(candidate, existing) : false;
      })
    ) {
      setError("This range overlaps another block for the same target.");
      return null;
    }
    if (
      !settings.adjacency_allowed &&
      targetBlocks.some((annotation) => {
        if (
          (excludeSelectedAnnotation && annotation.id === selectedAnnotationId) ||
          annotation.source !== "human" ||
          annotation.status === "gold"
        ) {
          return false;
        }
        const existing = annotationRange(annotation);
        return existing ? rangesAreAdjacent(candidate, existing) : false;
      })
    ) {
      setError("Adjacent evidence blocks are disabled for this task.");
      return null;
    }
    return [selectedStartSentence, selectedEndSentence];
  }

  function payloadFor(start: DocumentStructureSentence, end: DocumentStructureSentence) {
    return {
      structure_version_id: structureVersionId!,
      target_version_id: selectedTargetVersionId!,
      start_sentence_id: start.id,
      end_sentence_id: end.id,
      labels,
      note: note.trim() || null,
      boundary_policy: "sentence" as const,
    };
  }

  async function createBlock(): Promise<void> {
    if (selectedBlock) {
      setError("Cancel the current block edit before creating a new evidence block.");
      return;
    }
    const boundaries = validateSelection();
    if (!boundaries) {
      return;
    }
    await mutate(async (isCurrent) => {
      const created = await createAnnotation({
        project_id: projectId,
        document_id: document.id,
        annotation_type: "evidence_block",
        label: "evidence_block",
        annotator_id: annotatorId,
        guideline_version_id: selectedAssignment?.guideline_version_id ?? null,
        evidence_block: payloadFor(...boundaries),
      });
      if (!isCurrent()) return;
      onAnnotationsChanged([created]);
      resetSelectionAndEditor();
    });
  }

  async function updateBlockBounds(): Promise<void> {
    const boundaries = validateSelection(true);
    const targetBlock = selectedBlock;
    if (!targetBlock || !boundaries) {
      return;
    }
    await mutate(async (isCurrent) => {
      const updated = await updateAnnotation(targetBlock.id, {
        expected_revision: targetBlock.evidence_block?.revision,
        evidence_block: payloadFor(...boundaries),
      });
      if (!isCurrent()) return;
      onAnnotationsChanged([updated]);
      resetSelectionAndEditor();
    });
  }

  async function removeBlock(): Promise<void> {
    const targetBlock = selectedBlock;
    if (!targetBlock || !selectedBlockEditable) return;
    await mutate(async (isCurrent) => {
      await deleteAnnotation(targetBlock.id, targetBlock.evidence_block?.revision);
      if (!isCurrent()) return;
      onAnnotationsChanged([], [targetBlock.id]);
      setCheckedBlockIds((current) => current.filter((id) => id !== targetBlock.id));
      resetSelectionAndEditor();
    });
  }

  async function mergeCheckedBlocks(): Promise<void> {
    const selected = targetBlocks.filter((block) => checkedBlockIds.includes(block.id));
    if (selected.length < 2) {
      setError("Choose at least two adjacent evidence blocks to merge.");
      return;
    }
    const firstLabels = selected[0].evidence_block?.labels ?? [];
    const firstNote = (selected[0].evidence_block?.note ?? "").trim();
    const labelsDiffer = selected
      .slice(1)
      .some((block) => !sameLabelSet(firstLabels, block.evidence_block?.labels ?? []));
    const notesDiffer = selected
      .slice(1)
      .some((block) => (block.evidence_block?.note ?? "").trim() !== firstNote);
    if ((labelsDiffer && !labelsEditedForMerge) || (notesDiffer && !noteEditedForMerge)) {
      setError(
        "These blocks have different labels or notes. Set the ones to keep, then merge again.",
      );
      return;
    }
    const payload: EvidenceMergeRequest = {
      annotation_ids: selected.map((block) => block.id),
      expected_revisions: Object.fromEntries(
        selected.map((block) => [block.id, block.evidence_block?.revision ?? 1]),
      ),
      ...(labelsEditedForMerge ? { labels } : {}),
      ...(noteEditedForMerge ? { note: note.trim() || null } : {}),
    };
    await mutate(async (isCurrent) => {
      const merged = await mergeEvidenceBlocks(payload);
      if (!isCurrent()) return;
      onAnnotationsChanged([merged], selected.map((block) => block.id));
      setCheckedBlockIds([]);
      syncEditorToAnnotation(merged);
    });
  }

  async function splitSelectedBlock(): Promise<void> {
    const targetBlock = selectedBlock;
    const splitSentence = selectedStartSentence;
    if (!targetBlock || !splitSentence) {
      setError("Select a sentence inside a block as the start of its second half.");
      return;
    }
    await mutate(async (isCurrent) => {
      const split = await splitEvidenceBlock(targetBlock.id, {
        expected_revision: targetBlock.evidence_block?.revision ?? 1,
        split_before_sentence_id: splitSentence.id,
      });
      if (!isCurrent()) return;
      onAnnotationsChanged(split, [targetBlock.id]);
      setCheckedBlockIds((current) => current.filter((id) => id !== targetBlock.id));
      syncEditorToAnnotation(split[0] ?? null);
    });
  }

  async function reviewPrediction(
    prediction: EvidenceCandidatePrediction,
    action: PredictionReviewAction,
  ): Promise<void> {
    let replacement: [DocumentStructureSentence, DocumentStructureSentence] | null = null;
    if (action === "modify") {
      replacement = validateSelection();
      if (!replacement) {
        return;
      }
    }
    await mutate(async (isCurrent) => {
      const review = await reviewInferencePrediction(prediction.id, {
        action,
        start_sentence_id: replacement?.[0].id,
        end_sentence_id: replacement?.[1].id,
        labels: action === "modify" ? labels : [],
        note: action === "modify" ? note.trim() || null : null,
        metadata_: { reviewed_in: "evidence_block_canvas" },
      });
      if (!isCurrent()) return;
      if (review.resulting_annotation_id !== null) {
        const annotation = await getAnnotation(review.resulting_annotation_id);
        if (!isCurrent()) return;
        onAnnotationsChanged([annotation]);
        await refreshPredictions();
        if (!isCurrent()) return;
        syncEditorToAnnotation(annotation);
      } else {
        await refreshPredictions();
        if (!isCurrent()) return;
        resetSelectionAndEditor();
      }
    });
  }

  async function changeCoverage(action: "mark" | "reopen"): Promise<void> {
    if (!selectedStartSentence || !selectedEndSentence || selectedTargetVersionId === null || structureVersionId === null) {
      setError("Select a sentence range first.");
      return;
    }
    if (selectionIntent !== "review") {
      setError("Switch to Review region before changing reviewed coverage.");
      return;
    }
    const startSentenceId = selectedStartSentence.id;
    const endSentenceId = selectedEndSentence.id;
    await mutate(async (isCurrent) => {
      const payload = {
        target_version_id: selectedTargetVersionId,
        structure_version_id: structureVersionId,
        guideline_version_id: selectedAssignment?.guideline_version_id ?? null,
        start_sentence_id: startSentenceId,
        end_sentence_id: endSentenceId,
      };
      const next =
        action === "mark"
          ? await markEvidenceReviewed(projectId, document.id, payload)
          : await reopenEvidenceReview(projectId, document.id, payload);
      if (!isCurrent()) return;
      setCoverage(next);
      clearSelection();
    });
  }

  function chooseSentence(event: React.PointerEvent, sentence: DocumentStructureSentence): void {
    if (event.button !== 0) {
      return;
    }
    event.preventDefault();
    if (event.shiftKey && selection) {
      setSelection(
        selection.anchorSentenceId,
        sentence.id,
        selection.anchorOrdinal,
        sentence.ordinal,
      );
    } else {
      startSelection(sentence.id, sentence.ordinal);
    }
    setDragging(true);
  }

  function choosePrediction(prediction: EvidenceCandidatePrediction): void {
    guardDirtyBlockSwitch(() => {
      resetSelectionAndEditor();
      setSelectionIntent("block");
      setSelectedPredictionId(prediction.id);
      setSelection(
        prediction.start_sentence_id,
        prediction.end_sentence_id,
        prediction.start_sentence_ordinal,
        prediction.end_sentence_ordinal,
      );
    });
  }

  function changeSelectionIntent(intent: "block" | "review"): void {
    if (intent === selectionIntent) return;
    const apply = (): void => {
      setSelectionIntent(intent);
      if (intent === "review") {
        selectAnnotation(null);
        setLabels([]);
        setNote("");
        setLabelsEditedForMerge(false);
        setNoteEditedForMerge(false);
      }
    };
    if (intent === "review") {
      guardDirtyBlockSwitch(apply);
      return;
    }
    apply();
  }

  function handleWorkbenchShortcut(event: React.KeyboardEvent<HTMLDivElement>): void {
    if (
      window.document.querySelector('[role="dialog"][aria-modal="true"], [role="alertdialog"][aria-modal="true"], dialog[open]')
    ) {
      return;
    }
    const target = event.target as HTMLElement;
    if (
      target instanceof HTMLInputElement ||
      target instanceof HTMLTextAreaElement ||
      target instanceof HTMLSelectElement ||
      target.isContentEditable ||
      isBusy
    ) {
      return;
    }
    const shortcut = eventShortcut(event);
    const shortcuts = settings.keyboard_shortcuts;
    if (shortcut === shortcuts.cancel) {
      event.preventDefault();
      event.stopPropagation();
      guardDirtyBlockSwitch(() => cancelEditState());
      return;
    }
    const action = Object.entries(shortcuts).find(([, value]) => value === shortcut)?.[0];
    if (!action) {
      return;
    }
    event.preventDefault();
    event.stopPropagation();
    if (action === "create") {
      void createBlock();
    } else if (action === "expand_start") {
      adjustSelection("expand-start");
    } else if (action === "expand_end") {
      adjustSelection("expand-end");
    } else if (action === "contract_start") {
      adjustSelection("contract-start");
    } else if (action === "contract_end") {
      adjustSelection("contract-end");
    } else if (action === "merge") {
      void mergeCheckedBlocks();
    } else if (action === "split") {
      void splitSelectedBlock();
    } else if (action === "delete" && selectedBlockEditable) {
      void removeBlock();
    } else if (action === "mark_reviewed") {
      if (selectionIntent === "review") {
        void changeCoverage("mark");
      } else {
        setError("Switch to Review region before marking coverage.");
      }
    }
  }

  const paragraphsBySection = useMemo(() => {
    const grouped = new Map<number | null, DocumentStructureParagraph[]>();
    (structure?.paragraphs ?? []).forEach((paragraph) => {
      const items = grouped.get(paragraph.section_id) ?? [];
      items.push(paragraph);
      grouped.set(paragraph.section_id, items);
    });
    return grouped;
  }, [structure]);
  const sentencesByParagraph = useMemo(() => {
    const grouped = new Map<number, DocumentStructureSentence[]>();
    (structure?.sentences ?? []).forEach((sentence) => {
      const items = grouped.get(sentence.paragraph_id) ?? [];
      items.push(sentence);
      grouped.set(sentence.paragraph_id, items);
    });
    return grouped;
  }, [structure]);
  const renderedSections: Array<DocumentStructureSection | null> = structure
    ? structure.sections.length > 0
      ? structure.sections
      : [null]
    : [];

  return (
    <div className="eb-workbench" onKeyDown={handleWorkbenchShortcut}>
      <header className="eb-toolbar">
        <label>
          <span>Evidence target</span>
          <NativeSelect
            value={selectedTargetVersionId ?? ""}
            onChange={(event) => {
              const nextTargetVersionId = Number(event.target.value);
              guardDirtyBlockSwitch(() => {
                setSelectedTargetVersionId(nextTargetVersionId);
                if (selectedAssignmentId !== undefined) {
                  onActiveAssignmentChange?.(
                    preferredAssignment(documentAssignments.filter(
                      (assignment) => assignment.target_version_id === nextTargetVersionId,
                    )) ?? preferredAssignment(documentAssignments.filter(
                      (assignment) => assignment.target_version_id == null,
                    )),
                  );
                }
              });
            }}
            disabled={isBusy || options.length === 0}
          >
            {options.length === 0 ? (
              <option value="">
                {allowAssignmentlessEditing ? "No targets configured" : "No assigned targets"}
              </option>
            ) : null}
            {options.map((option) => (
              <option key={option.versionId} value={option.versionId}>
                {option.target.name} (v{option.versionNumber})
              </option>
            ))}
          </NativeSelect>
        </label>
        <div className="eb-target-copy">
          <span className="eb-target-text">
            {selectedTargetOption?.text ??
              (allowAssignmentlessEditing
                ? "Configure and activate an evidence target in the project's Tasks → Evidence setup section before annotation."
                : "A manager must assign and activate a target before annotation.")}
          </span>
          {selectedTargetOption?.guidance ||
          selectedTargetOption?.inclusionGuidance ||
          selectedTargetOption?.exclusionGuidance ? (
            <details>
              <summary>Target guidance</summary>
              {selectedTargetOption.guidance ? <p>{selectedTargetOption.guidance}</p> : null}
              {selectedTargetOption.inclusionGuidance ? (
                <p><strong>Include:</strong> {selectedTargetOption.inclusionGuidance}</p>
              ) : null}
              {selectedTargetOption.exclusionGuidance ? (
                <p><strong>Exclude:</strong> {selectedTargetOption.exclusionGuidance}</p>
              ) : null}
            </details>
          ) : null}
        </div>
        <label className="eb-run-select">
          <span>Prediction run</span>
          <NativeSelect
            value={selectedInferenceRunId ?? ""}
            onChange={(event) => {
              setSelectedInferenceRunId(event.target.value ? Number(event.target.value) : null);
              setSelectedPredictionId(null);
            }}
            disabled={predictionLoading || compatibleInferenceRuns.length === 0}
          >
            {compatibleInferenceRuns.length === 0 ? (
              <option value="">No compatible runs</option>
            ) : null}
            {compatibleInferenceRuns.map((run) => (
              <option key={run.id} value={run.id}>
                #{run.id} · {run.name} · {run.status}
              </option>
            ))}
          </NativeSelect>
        </label>
        <div className="eb-history" aria-label="Evidence command history">
          <button
            type="button"
            onClick={() => void executeHistoryCommand("undo")}
            disabled={!assignmentEditable || isBusy || commandLoading || commandToUndo === null}
            title={commandToUndo ? `Undo ${commandToUndo.operation}` : "Nothing to undo"}
          >
            Undo
          </button>
          <button
            type="button"
            onClick={() => void executeHistoryCommand("redo")}
            disabled={!assignmentEditable || isBusy || commandLoading || commandToRedo === null}
            title={commandToRedo ? `Redo ${commandToRedo.operation}` : "Nothing to redo"}
          >
            Redo
          </button>
        </div>
      </header>

      <div className="eb-actions">
        {!assignmentEditable ? (
          <span className="eb-read-only" role="status">
            {allowAssignmentlessEditing
              ? `${selectedAssignment ? personalAssignmentStatusLabel(selectedAssignment.status) : "Submitted"} task · read-only`
              : `${selectedAssignment ? personalAssignmentStatusLabel(selectedAssignment.status) : "Closed"} task · read-only`}
          </span>
        ) : null}
        {inferenceEnabled && (inferenceRunsError || predictionMessage) ? (
          <span className="eb-prediction-message" role="status">
            {inferenceRunsError ?? predictionMessage}
          </span>
        ) : null}
        <div className="eb-selection-intent" role="group" aria-label="Selection purpose">
          <button
            type="button"
            aria-pressed={selectionIntent === "block"}
            onClick={() => changeSelectionIntent("block")}
          >
            Block selection
          </button>
          <button
            type="button"
            aria-pressed={selectionIntent === "review"}
            onClick={() => changeSelectionIntent("review")}
          >
            Review region
          </button>
        </div>
        <button
          className="primary"
          type="button"
          onClick={() => void createBlock()}
          disabled={
            !assignmentEditable ||
            isBusy ||
            !selection ||
            selectionIntent !== "block" ||
            selectedBlock !== null
          }
          title={settings.keyboard_shortcuts.create}
        >
          Create block
        </button>
        <button
          type="button"
          onClick={() => adjustSelection("expand-start")}
          disabled={isBusy || !selection || selection.startOrdinal === 0}
          title={settings.keyboard_shortcuts.expand_start}
        >
          Expand start
        </button>
        <button
          type="button"
          onClick={() => adjustSelection("expand-end")}
          disabled={
            isBusy ||
            !selection ||
            !structure ||
            selection.endOrdinal === structure.sentences[structure.sentences.length - 1]?.ordinal
          }
          title={settings.keyboard_shortcuts.expand_end}
        >
          Expand end
        </button>
        <button
          type="button"
          onClick={() => adjustSelection("contract-start")}
          disabled={isBusy || !selection || selection.startOrdinal === selection.endOrdinal}
          title={settings.keyboard_shortcuts.contract_start}
        >
          Contract start
        </button>
        <button
          type="button"
          onClick={() => adjustSelection("contract-end")}
          disabled={isBusy || !selection || selection.startOrdinal === selection.endOrdinal}
          title={settings.keyboard_shortcuts.contract_end}
        >
          Contract end
        </button>
        <button type="button" onClick={() => void updateBlockBounds()} disabled={!assignmentEditable || isBusy || !selection || selectionIntent !== "block" || !selectedBlockEditable}>
          {metadataDirty && !boundsDirty ? "Save changes" : "Apply bounds"}
        </button>
        <button
          type="button"
          onClick={() => void splitSelectedBlock()}
          disabled={!assignmentEditable || isBusy || !selection || selectionIntent !== "block" || !selectedBlockEditable}
          title={settings.keyboard_shortcuts.split}
        >
          Split before selection
        </button>
        <button
          type="button"
          onClick={() => void mergeCheckedBlocks()}
          disabled={!assignmentEditable || isBusy || checkedBlockIds.length < 2}
          title={settings.keyboard_shortcuts.merge}
        >
          Merge checked
        </button>
        <button
          type="button"
          onClick={() => void changeCoverage("mark")}
          disabled={!assignmentEditable || isBusy || !selection || selectionIntent !== "review"}
          title={settings.keyboard_shortcuts.mark_reviewed}
        >
          Mark reviewed
        </button>
        <button
          type="button"
          onClick={() => void changeCoverage("reopen")}
          disabled={!assignmentEditable || isBusy || !selection || selectionIntent !== "review"}
        >
          Reopen
        </button>
        <button
          className="danger"
          type="button"
          onClick={() => void removeBlock()}
          disabled={!assignmentEditable || isBusy || !selectedBlockEditable}
          title={settings.keyboard_shortcuts.delete}
        >
          Delete
        </button>
        <button
          type="button"
          onClick={() => {
            guardDirtyBlockSwitch(() => {
              resetSelectionAndEditor();
            });
          }}
          disabled={!selection && !selectedBlock}
        >
          Cancel edit
        </button>
        <label className="eb-note">
          <span>Note</span>
          <NativeInput
            value={note}
            onChange={(event) => {
              setNote(event.target.value);
              setNoteEditedForMerge(true);
            }}
            disabled={editorReadOnly}
          />
        </label>
        {task.labels.length > 0 ? (
          <fieldset className="eb-labels" disabled={editorReadOnly || isBusy}>
            <legend>Evidence labels</legend>
            {task.labels.map((label) => {
              const active = labels.includes(label.name);
              return (
                <button
                  key={label.name}
                  type="button"
                  aria-pressed={active}
                  title={label.description ?? undefined}
                  onClick={() => {
                    setLabels((current) =>
                      active
                        ? current.filter((item) => item !== label.name)
                        : [...current, label.name],
                    );
                    setLabelsEditedForMerge(true);
                  }}
                >
                  <i style={{ backgroundColor: safeLabelColor(label.color) }} />
                  {label.name}
                </button>
              );
            })}
          </fieldset>
        ) : null}
        {selection ? (
          <div className="eb-selection-summary" role="status">
            <strong>
              Sentences {selection.startOrdinal + 1}–{selection.endOrdinal + 1}
            </strong>
            <span>
              {selectedParagraphCount} paragraph{selectedParagraphCount === 1 ? "" : "s"} · approximately{" "}
              {estimatedTokenCount} tokens
            </span>
            {!settings.multi_paragraph_allowed && selectedParagraphCount > 1 ? (
              <small className="warning">This task does not allow cross-paragraph blocks.</small>
            ) : null}
            {selectedSectionCount > 1 ? (
              <small className="warning">
                {settings.cross_section_allowed
                  ? "This block crosses a section boundary; confirm the context before saving."
                  : "This task does not allow cross-section blocks."}
              </small>
            ) : null}
            {estimatedTokenCount > settings.soft_token_warning ? (
              <small className="warning">
                This selection exceeds the {settings.soft_token_warning.toLocaleString()}-token soft warning.
              </small>
            ) : null}
          </div>
        ) : null}
      </div>

      <div className="eb-layout">
        <section className="eb-document" aria-label="Structure-aware evidence annotation canvas">
          {!structure ? <p className="aw-empty">Loading sentence structure...</p> : null}
          {renderedSections.map((section, sectionIndex) => {
            const paragraphs = paragraphsBySection.get(section?.id ?? null) ??
              (section === null ? structure?.paragraphs ?? [] : []);
            return (
              <section className="eb-section" key={section?.id ?? `unknown-${sectionIndex}`}>
                <header>
                  <span>{section?.path.join(" / ") || "Unknown section"}</span>
                  {section?.title ? <h2>{section.title}</h2> : null}
                </header>
                {paragraphs.map((paragraph) => (
                  <div
                    className="eb-paragraph"
                    key={paragraph.id}
                    data-paragraph-id={paragraph.id}
                    onDoubleClick={() => {
                      const sentences = sentencesByParagraph.get(paragraph.id) ?? [];
                      const first = sentences[0];
                      const last = sentences[sentences.length - 1];
                      if (first && last) {
                        setSelection(first.id, last.id, first.ordinal, last.ordinal);
                      }
                    }}
                  >
                    <button
                      className="eb-gutter"
                      type="button"
                      aria-label={`Select paragraph ${paragraph.ordinal + 1}`}
                      onClick={() => {
                        const sentences = sentencesByParagraph.get(paragraph.id) ?? [];
                        const first = sentences[0];
                        const last = sentences[sentences.length - 1];
                        if (first && last) {
                          setSelection(first.id, last.id, first.ordinal, last.ordinal);
                        }
                      }}
                    >
                      P{paragraph.ordinal + 1}
                    </button>
                    <div>
                      {(sentencesByParagraph.get(paragraph.id) ?? []).map((sentence) => {
                        const stateClass = sentenceStateClass(
                          sentence,
                          selection,
                          targetBlocks,
                          predictions,
                          coverage,
                        );
                        const accessibleStates = [
                          stateClass.includes(" gold") ? "gold evidence" : null,
                          stateClass.includes(" human") ? "human evidence" : null,
                          stateClass.includes(" prediction") ? "model prediction" : null,
                          stateClass.includes(" reviewed") ? "reviewed" : "unreviewed",
                          stateClass.includes(" selected") ? "selected" : null,
                        ].filter((value): value is string => value !== null);
                        return (
                          <button
                            className={stateClass}
                            aria-label={`Sentence ${sentence.ordinal + 1}, ${accessibleStates.join(", ")}: ${sentence.text}`}
                            key={sentence.id}
                            type="button"
                            data-sentence-id={sentence.id}
                            data-sentence-ordinal={sentence.ordinal}
                            aria-pressed={Boolean(
                              selection && rangeContainsOrdinal(selection, sentence.ordinal)
                            )}
                            onPointerDown={(event) => chooseSentence(event, sentence)}
                            onClick={(event) => {
                              if (event.detail === 0) {
                                if (event.shiftKey && selection) {
                                  setSelection(
                                    selection.anchorSentenceId,
                                    sentence.id,
                                    selection.anchorOrdinal,
                                    sentence.ordinal,
                                  );
                                } else {
                                  startSelection(sentence.id, sentence.ordinal);
                                }
                              }
                            }}
                            onPointerEnter={() => {
                              if (dragging) {
                                extendSelection(sentence.id, sentence.ordinal);
                              }
                            }}
                          >
                            <span className="eb-sentence-number">{sentence.ordinal + 1}</span>
                            <span>{sentence.text}</span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </section>
            );
          })}
        </section>

        <aside className="eb-block-list" aria-label="Evidence blocks and model predictions">
          <header>
            <strong>{formatCount(targetBlocks.length, "block")}</strong>
            <span>{coverage?.fully_reviewed ? "Fully reviewed" : "Review incomplete"}</span>
          </header>
          {targetBlocks.length === 0 ? <p className="aw-empty">No blocks for this target.</p> : null}
          {targetBlocks.map((annotation) => {
            const block = annotation.evidence_block!;
            const active = annotation.id === selectedAnnotationId;
            return (
              <article className={`eb-block-card ${active ? "active" : ""} ${annotation.status}`} key={annotation.id}>
                <label>
                  <NativeInput
                    type="checkbox"
                    checked={checkedBlockIds.includes(annotation.id)}
                    disabled={
                      !assignmentEditable || Boolean(block.locked || annotation.status === "gold")
                    }
                    onChange={(event) => {
                      setCheckedBlockIds((current) =>
                        event.target.checked
                          ? [...current, annotation.id]
                          : current.filter((id) => id !== annotation.id),
                      );
                      setLabelsEditedForMerge(false);
                      setNoteEditedForMerge(false);
                    }}
                  />
                  merge
                </label>
                <button
                  type="button"
                  onClick={() => {
                    const selectBlock = (): void => {
                      setSelectionIntent("block");
                      selectAnnotation(annotation.id);
                      setSelection(
                        block.start_sentence_id,
                        block.end_sentence_id,
                        block.start_sentence_ordinal ?? 0,
                        block.end_sentence_ordinal ?? 0,
                      );
                      setLabels(block.labels);
                      setNote(block.note ?? "");
                      setLabelsEditedForMerge(false);
                      setNoteEditedForMerge(false);
                    };
                    if (annotation.id === selectedAnnotationId) {
                      selectBlock();
                      return;
                    }
                    guardDirtyBlockSwitch(selectBlock);
                  }}
                >
                  <strong>
                    Sentences {(block.start_sentence_ordinal ?? 0) + 1}–{(block.end_sentence_ordinal ?? 0) + 1}
                  </strong>
                  <span>{annotation.status === "draft" ? "In progress" : formatStatus(annotation.status)} · {formatStatus(annotation.source)} · revision {block.revision ?? 1}</span>
                  {block.note ? <small>{block.note}</small> : null}
                </button>
              </article>
            );
          })}
          <EvidencePredictionPanel
            predictions={predictions}
            loading={predictionLoading}
            busy={isBusy}
            selectionAvailable={selection !== null}
            selectedPredictionId={selectedPredictionId}
            onSelect={choosePrediction}
            onReview={reviewPrediction}
            onRefresh={refreshPredictions}
          />
          <div className="eb-legend" aria-label="Evidence state legend">
            <span className="human">Human block</span>
            <span className="gold">Gold block</span>
            <span className="prediction">Prediction</span>
            <span className="reviewed">Reviewed</span>
            <span className="unreviewed">Unreviewed</span>
          </div>
        </aside>
      </div>
      <ConfirmDialog
        open={pendingDiscardAction !== null}
        title="Discard unsaved block changes?"
        description="Switching away from this evidence block will discard your unsaved label, note, or boundary edits."
        confirmLabel="Discard changes"
        destructive
        onCancel={() => setPendingDiscardAction(null)}
        onConfirm={() => {
          const action = pendingDiscardAction;
          setPendingDiscardAction(null);
          action?.();
        }}
      />
    </div>
  );
}
