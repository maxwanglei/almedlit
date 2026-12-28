import LoadingState from "@/components/LoadingState";
import { NativeInput, NativeSelect } from "@/components/NativeField";
import { formatTaskKind } from "@/lib/taskPresentation";
import { Banner, Button } from "@/ui";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import {
  createRoundFromSelectionSet,
  createSelectionRun,
  evaluateProjectCertificates,
  getAcquisitionDescriptors,
  listSelectionRuns,
  materializeSelectionRun,
  transitionRound,
} from "./api";
import {
  formatCount,
  formatStatus,
  PlatformEmpty,
  PlatformPageHeader,
  PlatformSection,
  PlatformStats,
  PlatformStatus,
} from "./components";
import type {
  AcquisitionDescriptors,
  AnnotationRound,
  AssistancePolicy,
  CertificateEvaluation,
  OperatingModeDescriptor,
  PlatformProjectData,
  PluginDescriptor,
  PluginParameterProperty,
  SelectionRun,
  SelectionSet,
  SplitMap,
} from "./types";

export interface LearningScreenProps {
  projectId: number;
  data: PlatformProjectData;
  currentUserId: number | null;
  canManageRounds: boolean;
  onOpenRound: (roundId: number) => void;
  onRefresh: () => Promise<void>;
}

const RESERVED_TOP_LEVEL_PARAMS = new Set([
  "limit",
  "batch_size",
  "unit_mode",
  "sampling_law",
  "epsilon_floor",
  "stratum_field",
  "budget_mode",
  "max_expert_minutes",
  "signal_producers",
]);

function humanizeParamName(key: string): string {
  const words = key.trim().replace(/[_-]+/g, " ").split(/\s+/).filter(Boolean);
  if (!words.length) return key;
  return words
    .map((word, index) =>
      index === 0 ? word.charAt(0).toUpperCase() + word.slice(1) : word,
    )
    .join(" ");
}

function formatFixedPercent(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

function resolvePropertyPrimaryType(prop: PluginParameterProperty): string {
  if (Array.isArray(prop.type)) {
    return prop.type.find((item) => item !== "null") ?? "string";
  }
  return prop.type ?? "string";
}

function computePoolGovernanceCounts(splitMap: SplitMap | undefined): {
  workingCount: number;
  checkCount: number;
  reserveCount: number;
  gateConsumed: number;
  gateMax: number | null;
  reserveUnsealed: boolean;
} {
  if (!splitMap) {
    return {
      workingCount: 0,
      checkCount: 0,
      reserveCount: 0,
      gateConsumed: 0,
      gateMax: null,
      reserveUnsealed: false,
    };
  }
  const counts: Record<string, number> = { ...(splitMap.split_counts ?? {}) };
  if (Object.keys(counts).length === 0 && splitMap.assignments) {
    for (const splitName of Object.values(splitMap.assignments)) {
      counts[splitName] = (counts[splitName] ?? 0) + 1;
    }
  }
  const policy = splitMap.pool_policy ?? {};
  const workingSplits =
    policy.working_splits && policy.working_splits.length > 0
      ? policy.working_splits
      : ["working", "pool"];
  const checkSplits =
    policy.check_splits && policy.check_splits.length > 0
      ? policy.check_splits
      : ["check"];
  const reserveSplits =
    policy.reserve_splits && policy.reserve_splits.length > 0
      ? policy.reserve_splits
      : ["reserve"];

  const sumSplits = (names: string[]): number =>
    names.reduce((sum, name) => sum + (counts[name] ?? 0), 0);

  return {
    workingCount: sumSplits(workingSplits),
    checkCount: sumSplits(checkSplits),
    reserveCount: sumSplits(reserveSplits),
    gateConsumed: policy.check_gate_uses_consumed ?? 0,
    gateMax:
      policy.max_check_gate_uses === undefined ? null : policy.max_check_gate_uses,
    reserveUnsealed: Boolean(policy.reserve_unsealed),
  };
}

export default function LearningScreen({
  projectId,
  data,
  currentUserId,
  canManageRounds,
  onOpenRound,
  onRefresh,
}: LearningScreenProps): React.ReactElement {
  const [descriptors, setDescriptors] = useState<AcquisitionDescriptors | null>(null);
  const [selectionRuns, setSelectionRuns] = useState<SelectionRun[]>([]);
  const [selectionRunsAvailable, setSelectionRunsAvailable] = useState(false);
  const [loadingDescriptors, setLoadingDescriptors] = useState(true);
  const [descriptorError, setDescriptorError] = useState<string | null>(null);

  const [operatingMode, setOperatingMode] = useState("rapid_exploration");
  const [datasetVersionId, setDatasetVersionId] = useState<number>(0);
  const [taskVersionId, setTaskVersionId] = useState<number>(0);
  const [splitMapId, setSplitMapId] = useState<number | null>(null);
  const [feedbackSetVersionId, setFeedbackSetVersionId] = useState<number | null>(null);
  const [selectedProducers, setSelectedProducers] = useState<string[]>([]);
  const [utilityStrategy, setUtilityStrategy] = useState("uncertainty");
  const [dynamicParams, setDynamicParams] = useState<Record<string, string>>({});
  const [unitMode, setUnitMode] = useState<"item" | "group">("item");
  const [stratumField, setStratumField] = useState("");
  const [samplingLaw, setSamplingLaw] = useState("deterministic_top_k");
  const [epsilonFloor, setEpsilonFloor] = useState("");
  const [budgetMode, setBudgetMode] = useState<"count" | "expert_minutes">("count");
  const [selectionLimit, setSelectionLimit] = useState("25");
  const [expertMinutesBudget, setExpertMinutesBudget] = useState("30");
  const [assistancePolicy, setAssistancePolicy] =
    useState<AssistancePolicy>("immediate_suggestions");

  const [launchingSelection, setLaunchingSelection] = useState(false);
  const [selectionError, setSelectionError] = useState<string | null>(null);
  const [materializedResult, setMaterializedResult] = useState<{
    run: SelectionRun;
    selectionSet: SelectionSet;
    assistancePolicy: AssistancePolicy;
  } | null>(null);
  const [openingRound, setOpeningRound] = useState(false);

  const [certRoundId, setCertRoundId] = useState<number | null>(null);
  const [certRoundsTouched, setCertRoundsTouched] = useState(false);
  const [certSplitMapId, setCertSplitMapId] = useState<number | null>(null);
  const [certSplitMapTouched, setCertSplitMapTouched] = useState(false);
  const [certEstimator, setCertEstimator] = useState<"hajek" | "horvitz_thompson">("hajek");
  const [certUnitMode, setCertUnitMode] = useState<"item" | "group">("item");
  const [targetErrorCeiling, setTargetErrorCeiling] = useState("");
  const [maxExpertHours, setMaxExpertHours] = useState("");
  const [maxRepeatErrorRate, setMaxRepeatErrorRate] = useState("");
  const [flipPlateauThreshold, setFlipPlateauThreshold] = useState("");
  const [priorFeedbackSetId, setPriorFeedbackSetId] = useState<number | null>(null);
  const [currentFeedbackSetId, setCurrentFeedbackSetId] = useState<number | null>(null);
  const [evaluatingCert, setEvaluatingCert] = useState(false);
  const [certError, setCertError] = useState<string | null>(null);
  const [certificateResult, setCertificateResult] =
    useState<CertificateEvaluation | null>(null);

  const mountedRef = useRef(true);
  const projectRef = useRef(projectId);
  projectRef.current = projectId;
  const userRef = useRef(currentUserId);
  userRef.current = currentUserId;
  const canManageRoundsRef = useRef(canManageRounds);
  canManageRoundsRef.current = canManageRounds;
  const prevSelectionRunsContextRef = useRef({
    projectId,
    currentUserId,
    canManageRounds,
  });
  const contextGenerationRef = useRef(0);
  const requestIdRef = useRef(0);
  const runsRequestIdRef = useRef(0);
  const certRequestIdRef = useRef(0);
  const localMaterializedRunsRef = useRef<Map<number, SelectionRun>>(new Map());
  const createdRoundsBySelectionSetRef = useRef<
    Map<number, Pick<AnnotationRound, "id" | "status">>
  >(new Map());
  const roundRequestKeysRef = useRef<Map<number, string>>(new Map());
  const roundAttemptSeqRef = useRef(0);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      contextGenerationRef.current += 1;
      requestIdRef.current += 1;
      runsRequestIdRef.current += 1;
      certRequestIdRef.current += 1;
    };
  }, []);

  const isCurrentContext = useCallback(
    (
      expectedProjectId: number,
      expectedUserId: number | null,
      expectedGen: number,
    ): boolean =>
      mountedRef.current &&
      projectRef.current === expectedProjectId &&
      userRef.current === expectedUserId &&
      contextGenerationRef.current === expectedGen,
    [],
  );

  // Scope project collections strictly to the active projectId so stale parent data cannot leak
  const projectDatasets = useMemo(
    () => data.datasets.filter((item) => item.project_id === projectId),
    [data.datasets, projectId],
  );
  const sourceDatasetVersions = useMemo(
    () =>
      data.datasetVersions
        .filter(
          (version) =>
            version.project_id === projectId &&
            version.provenance?.ingestion !== "training_preparation_v1",
        )
        .sort((left, right) => right.id - left.id),
    [data.datasetVersions, projectId],
  );
  const projectTaskDefinitions = useMemo(
    () => data.taskDefinitions.filter((item) => item.project_id === projectId),
    [data.taskDefinitions, projectId],
  );
  const sortedTaskVersions = useMemo(
    () =>
      data.taskVersions
        .filter((version) => version.project_id === projectId)
        .sort((left, right) => right.id - left.id),
    [data.taskVersions, projectId],
  );
  const projectSplitMaps = useMemo(
    () => data.splitMaps.filter((item) => item.project_id === projectId),
    [data.splitMaps, projectId],
  );
  const projectFeedbackRuns = useMemo(
    () => data.feedbackRuns.filter((item) => item.project_id === projectId),
    [data.feedbackRuns, projectId],
  );
  const projectFeedbackSets = useMemo(
    () => data.feedbackSets.filter((item) => item.project_id === projectId),
    [data.feedbackSets, projectId],
  );
  const projectCycles = useMemo(
    () => data.cycles.filter((item) => item.project_id === projectId),
    [data.cycles, projectId],
  );
  const projectRounds = useMemo(
    () => data.rounds.filter((item) => item.project_id === projectId),
    [data.rounds, projectId],
  );
  // A certificate describes one finished round; open and draft rounds are not offered.
  const closedProjectRounds = useMemo(
    () => projectRounds.filter((item) => item.status === "closed"),
    [projectRounds],
  );

  const mergeSelectionRuns = useCallback(
    (expectedProjectId: number, serverRuns: SelectionRun[]): SelectionRun[] => {
      const scopedServerRuns = serverRuns.filter(
        (run) => run.project_id === expectedProjectId,
      );
      const serverIds = new Set(scopedServerRuns.map((run) => run.id));
      const localExtras: SelectionRun[] = [];
      for (const localRun of localMaterializedRunsRef.current.values()) {
        if (localRun.project_id === expectedProjectId && !serverIds.has(localRun.id)) {
          localExtras.push(localRun);
        }
      }
      return [...localExtras, ...scopedServerRuns];
    },
    [],
  );

  const refreshSelectionRuns = useCallback(
    async (
      expectedProjectId: number,
      expectedUserId: number | null,
      expectedGen: number,
    ): Promise<void> => {
      if (!canManageRoundsRef.current) {
        runsRequestIdRef.current += 1;
        if (isCurrentContext(expectedProjectId, expectedUserId, expectedGen)) {
          setSelectionRuns([]);
          setSelectionRunsAvailable(false);
        }
        return;
      }
      const runsReqId = ++runsRequestIdRef.current;
      try {
        const loadedRuns = await listSelectionRuns(expectedProjectId);
        if (
          runsReqId !== runsRequestIdRef.current ||
          !isCurrentContext(expectedProjectId, expectedUserId, expectedGen) ||
          !canManageRoundsRef.current
        ) {
          return;
        }
        setSelectionRuns(mergeSelectionRuns(expectedProjectId, loadedRuns));
        setSelectionRunsAvailable(true);
      } catch {
        if (
          runsReqId !== runsRequestIdRef.current ||
          !isCurrentContext(expectedProjectId, expectedUserId, expectedGen)
        ) {
          return;
        }
        setSelectionRuns([]);
        setSelectionRunsAvailable(false);
      }
    },
    [isCurrentContext, mergeSelectionRuns],
  );

  const loadDescriptorsAndRuns = useCallback(async (): Promise<void> => {
    const expectedProjectId = projectId;
    const expectedUserId = currentUserId;
    const expectedGen = contextGenerationRef.current;
    const reqId = ++requestIdRef.current;
    const runsReqId = ++runsRequestIdRef.current;
    const shouldFetchRuns = canManageRoundsRef.current;
    setLoadingDescriptors(true);
    setDescriptorError(null);
    try {
      const [loadedDescriptors, runsOutcome] = await Promise.all([
        getAcquisitionDescriptors(),
        shouldFetchRuns
          ? listSelectionRuns(expectedProjectId).then(
              (runs) => ({ available: true as const, runs }),
              () => ({ available: false as const, runs: [] as SelectionRun[] }),
            )
          : Promise.resolve({ available: false as const, runs: [] as SelectionRun[] }),
      ]);
      if (
        reqId !== requestIdRef.current ||
        !isCurrentContext(expectedProjectId, expectedUserId, expectedGen)
      ) {
        return;
      }
      setDescriptors(loadedDescriptors);
      if (runsReqId === runsRequestIdRef.current) {
        if (runsOutcome.available && canManageRoundsRef.current) {
          setSelectionRuns(mergeSelectionRuns(expectedProjectId, runsOutcome.runs));
          setSelectionRunsAvailable(true);
        } else {
          setSelectionRuns([]);
          setSelectionRunsAvailable(false);
        }
      }
      const firstMode = loadedDescriptors.operating_modes[0];
      if (firstMode) {
        const defaultMode =
          loadedDescriptors.operating_modes.find((m) => m.key === "rapid_exploration") ??
          firstMode;
        setOperatingMode(defaultMode.key);
        setSamplingLaw(defaultMode.default_sampling_law);
        setEpsilonFloor(
          defaultMode.default_epsilon_floor !== null
            ? String(defaultMode.default_epsilon_floor)
            : "",
        );
        setAssistancePolicy(defaultMode.default_assistance_policy);
      }
      if (loadedDescriptors.acquisition_utilities.length > 0) {
        const defaultUtil =
          loadedDescriptors.acquisition_utilities.find((u) => u.key === "uncertainty") ??
          loadedDescriptors.acquisition_utilities[0];
        setUtilityStrategy(defaultUtil.key);
      }
    } catch (caught) {
      if (
        reqId !== requestIdRef.current ||
        !isCurrentContext(expectedProjectId, expectedUserId, expectedGen)
      ) {
        return;
      }
      setDescriptorError(
        caught instanceof Error
          ? caught.message
          : "Unable to load acquisition descriptors.",
      );
    } finally {
      if (
        reqId === requestIdRef.current &&
        isCurrentContext(expectedProjectId, expectedUserId, expectedGen)
      ) {
        setLoadingDescriptors(false);
      }
    }
  }, [currentUserId, isCurrentContext, mergeSelectionRuns, projectId]);

  useEffect(() => {
    const prev = prevSelectionRunsContextRef.current;
    prevSelectionRunsContextRef.current = { projectId, currentUserId, canManageRounds };
    if (prev.projectId !== projectId || prev.currentUserId !== currentUserId) {
      return;
    }
    if (!prev.canManageRounds && canManageRounds) {
      void refreshSelectionRuns(projectId, currentUserId, contextGenerationRef.current);
    } else if (prev.canManageRounds && !canManageRounds) {
      runsRequestIdRef.current += 1;
      setSelectionRuns([]);
      setSelectionRunsAvailable(false);
    }
  }, [canManageRounds, currentUserId, projectId, refreshSelectionRuns]);

  const prevRoundsCountRef = useRef({
    projectId,
    currentUserId,
    count: projectRounds.length,
  });

  useEffect(() => {
    const prev = prevRoundsCountRef.current;
    prevRoundsCountRef.current = {
      projectId,
      currentUserId,
      count: projectRounds.length,
    };
    if (
      prev.projectId === projectId &&
      prev.currentUserId === currentUserId &&
      prev.count !== projectRounds.length &&
      canManageRounds
    ) {
      void refreshSelectionRuns(projectId, currentUserId, contextGenerationRef.current);
    }
  }, [canManageRounds, currentUserId, projectId, projectRounds.length, refreshSelectionRuns]);

  useEffect(() => {
    localMaterializedRunsRef.current.clear();
    createdRoundsBySelectionSetRef.current.clear();
    roundRequestKeysRef.current.clear();
    runsRequestIdRef.current += 1;
    certRequestIdRef.current += 1;
    setSelectionRuns([]);
    setSelectionRunsAvailable(false);
    setDatasetVersionId(0);
    setTaskVersionId(0);
    setSplitMapId(null);
    setFeedbackSetVersionId(null);
    setSelectedProducers([]);
    setDynamicParams({});
    setLaunchingSelection(false);
    setOpeningRound(false);
    setEvaluatingCert(false);
    setMaterializedResult(null);
    setCertificateResult(null);
    setSelectionError(null);
    setCertError(null);
    setPriorFeedbackSetId(null);
    setCurrentFeedbackSetId(null);
    setCertRoundId(null);
    setCertRoundsTouched(false);
    setCertSplitMapId(null);
    setCertSplitMapTouched(false);
    void loadDescriptorsAndRuns();
    return () => {
      contextGenerationRef.current += 1;
      requestIdRef.current += 1;
      runsRequestIdRef.current += 1;
      certRequestIdRef.current += 1;
    };
  }, [loadDescriptorsAndRuns]);

  useEffect(() => {
    certRequestIdRef.current += 1;
    setCertificateResult(null);
    setCertError(null);
    setEvaluatingCert(false);
  }, [
    certRoundId,
    certSplitMapId,
    certEstimator,
    certUnitMode,
    targetErrorCeiling,
    maxExpertHours,
    maxRepeatErrorRate,
    flipPlateauThreshold,
    priorFeedbackSetId,
    currentFeedbackSetId,
  ]);

  useEffect(() => {
    if (
      sourceDatasetVersions.length > 0 &&
      !sourceDatasetVersions.some((v) => v.id === datasetVersionId)
    ) {
      setDatasetVersionId(sourceDatasetVersions[0].id);
    } else if (sourceDatasetVersions.length === 0 && datasetVersionId !== 0) {
      setDatasetVersionId(0);
    }
  }, [datasetVersionId, sourceDatasetVersions]);

  useEffect(() => {
    if (
      sortedTaskVersions.length > 0 &&
      !sortedTaskVersions.some((v) => v.id === taskVersionId)
    ) {
      setTaskVersionId(sortedTaskVersions[0].id);
    } else if (sortedTaskVersions.length === 0 && taskVersionId !== 0) {
      setTaskVersionId(0);
    }
  }, [sortedTaskVersions, taskVersionId]);

  const matchingSplitMaps = useMemo(
    () =>
      projectSplitMaps.filter(
        (item) => !datasetVersionId || item.dataset_version_id === datasetVersionId,
      ),
    [datasetVersionId, projectSplitMaps],
  );

  useEffect(() => {
    if (
      matchingSplitMaps.length > 0 &&
      (splitMapId === null || !matchingSplitMaps.some((item) => item.id === splitMapId))
    ) {
      setSplitMapId(matchingSplitMaps[0].id);
    } else if (matchingSplitMaps.length === 0 && splitMapId !== null) {
      setSplitMapId(null);
    }
  }, [matchingSplitMaps, splitMapId]);

  const matchingFeedbackSets = useMemo(() => {
    const runById = new Map(projectFeedbackRuns.map((run) => [run.id, run]));
    const cycleById = new Map(projectCycles.map((cycle) => [cycle.id, cycle]));
    return projectFeedbackSets.filter((item) => {
      if (datasetVersionId && item.dataset_version_id !== datasetVersionId) return false;
      if (taskVersionId && item.task_version_id !== taskVersionId) return false;
      if (item.candidate_count <= 0) return false;
      const run = runById.get(item.feedback_run_id);
      if (
        !run ||
        run.status !== "completed" ||
        run.output_feedback_set_version_id !== item.id ||
        run.dataset_version_id !== item.dataset_version_id ||
        run.task_version_id !== item.task_version_id
      ) {
        return false;
      }
      if (run.cycle_id !== null) {
        const cycle = cycleById.get(run.cycle_id);
        if (
          !cycle ||
          cycle.status === "cancelled" ||
          cycle.source_dataset_version_id !== item.dataset_version_id ||
          cycle.task_version_id !== item.task_version_id ||
          (cycle.operating_mode && cycle.operating_mode !== operatingMode)
        ) {
          return false;
        }
      }
      return true;
    });
  }, [
    datasetVersionId,
    operatingMode,
    projectCycles,
    projectFeedbackRuns,
    projectFeedbackSets,
    taskVersionId,
  ]);

  useEffect(() => {
    if (
      feedbackSetVersionId !== null &&
      !matchingFeedbackSets.some((item) => item.id === feedbackSetVersionId)
    ) {
      setFeedbackSetVersionId(null);
    }
  }, [feedbackSetVersionId, matchingFeedbackSets]);

  useEffect(() => {
    if (
      priorFeedbackSetId !== null &&
      !projectFeedbackSets.some((item) => item.id === priorFeedbackSetId)
    ) {
      setPriorFeedbackSetId(null);
    }
    if (
      currentFeedbackSetId !== null &&
      !projectFeedbackSets.some((item) => item.id === currentFeedbackSetId)
    ) {
      setCurrentFeedbackSetId(null);
    }
  }, [currentFeedbackSetId, priorFeedbackSetId, projectFeedbackSets]);

  const selectedCertRound = useMemo(
    () => closedProjectRounds.find((round) => round.id === certRoundId) ?? null,
    [certRoundId, closedProjectRounds],
  );

  const certSplitMaps = useMemo(
    () =>
      selectedCertRound
        ? projectSplitMaps.filter(
            (item) => item.dataset_version_id === selectedCertRound.dataset_version_id,
          )
        : [],
    [projectSplitMaps, selectedCertRound],
  );

  useEffect(() => {
    if (
      certSplitMapId !== null &&
      !certSplitMaps.some((item) => item.id === certSplitMapId)
    ) {
      setCertSplitMapId(certSplitMaps[0]?.id ?? null);
      return;
    }
    if (!certSplitMapTouched && certSplitMapId === null && certSplitMaps.length > 0) {
      setCertSplitMapId(certSplitMaps[0].id);
    }
  }, [certSplitMapId, certSplitMapTouched, certSplitMaps]);

  useEffect(() => {
    if (certRoundId !== null && !closedProjectRounds.some((round) => round.id === certRoundId)) {
      setCertRoundId(null);
      return;
    }
    if (!certRoundsTouched && certRoundId === null && closedProjectRounds.length > 0) {
      const protocolRounds = closedProjectRounds.filter(
        (round) => round.selection_set_version_id !== null,
      );
      const preferred = protocolRounds.length > 0 ? protocolRounds : closedProjectRounds;
      setCertRoundId(preferred[preferred.length - 1].id);
    }
  }, [certRoundId, certRoundsTouched, closedProjectRounds]);

  const selectedMode: OperatingModeDescriptor | undefined = useMemo(
    () => descriptors?.operating_modes.find((mode) => mode.key === operatingMode),
    [descriptors?.operating_modes, operatingMode],
  );

  const selectedTask = useMemo(
    () => sortedTaskVersions.find((task) => task.id === taskVersionId),
    [sortedTaskVersions, taskVersionId],
  );

  const compatibleUtilities = useMemo(() => {
    const all = descriptors?.acquisition_utilities ?? [];
    if (!selectedTask) return all;
    return all.filter(
      (util) =>
        util.compatible_task_kinds.length === 0 ||
        util.compatible_task_kinds.includes(selectedTask.task_kind),
    );
  }, [descriptors?.acquisition_utilities, selectedTask]);

  const selectedUtility: PluginDescriptor | undefined = useMemo(
    () =>
      compatibleUtilities.find((util) => util.key === utilityStrategy) ??
      compatibleUtilities[0],
    [compatibleUtilities, utilityStrategy],
  );

  useEffect(() => {
    if (selectedUtility?.supports_group_units === false && unitMode === "group") {
      setUnitMode("item");
    }
  }, [selectedUtility, unitMode]);

  const compatibleProducers = useMemo(() => {
    const all = descriptors?.signal_producers ?? [];
    if (!selectedTask) return all;
    return all.filter(
      (prod) =>
        prod.compatible_task_kinds.length === 0 ||
        prod.compatible_task_kinds.includes(selectedTask.task_kind),
    );
  }, [descriptors?.signal_producers, selectedTask]);

  useEffect(() => {
    const allowed = new Set(compatibleProducers.map((prod) => prod.key));
    setSelectedProducers((current) => {
      const filtered = current.filter((key) => allowed.has(key));
      return filtered.length === current.length ? current : filtered;
    });
  }, [compatibleProducers]);

  const dynamicSchemaEntries = useMemo(() => {
    const merged = new Map<string, PluginParameterProperty>();
    const utilityProps = selectedUtility?.parameter_schema?.properties;
    if (utilityProps && typeof utilityProps === "object") {
      for (const [key, prop] of Object.entries(utilityProps)) {
        if (!RESERVED_TOP_LEVEL_PARAMS.has(key)) {
          merged.set(key, prop);
        }
      }
    }
    for (const producer of compatibleProducers) {
      if (!selectedProducers.includes(producer.key)) continue;
      const producerProps = producer.parameter_schema?.properties;
      if (!producerProps || typeof producerProps !== "object") continue;
      for (const [key, prop] of Object.entries(producerProps)) {
        if (!RESERVED_TOP_LEVEL_PARAMS.has(key) && !merged.has(key)) {
          merged.set(key, prop);
        }
      }
    }
    return Array.from(merged.entries());
  }, [compatibleProducers, selectedProducers, selectedUtility]);

  const selectedSplitMap = useMemo(
    () =>
      matchingSplitMaps.find((item) => item.id === splitMapId) ??
      projectSplitMaps[0],
    [matchingSplitMaps, projectSplitMaps, splitMapId],
  );

  const poolCounts = useMemo(
    () => computePoolGovernanceCounts(selectedSplitMap),
    [selectedSplitMap],
  );

  function selectOperatingMode(mode: OperatingModeDescriptor): void {
    setOperatingMode(mode.key);
    setSamplingLaw(mode.default_sampling_law);
    setEpsilonFloor(
      mode.default_epsilon_floor !== null ? String(mode.default_epsilon_floor) : "",
    );
    setAssistancePolicy(mode.default_assistance_policy);
  }

  function buildSelectionParameters(): Record<string, unknown> {
    const effectiveUnitMode =
      selectedUtility?.supports_group_units === false ? "item" : unitMode;
    const params: Record<string, unknown> = {
      unit_mode: effectiveUnitMode,
      sampling_law: samplingLaw,
      budget_mode: budgetMode,
    };
    if (budgetMode === "count") {
      const limitNum = Number(selectionLimit);
      if (!Number.isInteger(limitNum) || limitNum <= 0) {
        throw new Error("Enter a positive whole number for the selection limit.");
      }
      params.limit = limitNum;
    } else {
      const minutesNum = Number(expertMinutesBudget);
      if (!Number.isFinite(minutesNum) || minutesNum <= 0) {
        throw new Error("Enter a positive number of expert minutes.");
      }
      params.max_expert_minutes = minutesNum;
    }
    if (epsilonFloor.trim()) {
      const eps = Number(epsilonFloor);
      if (!Number.isFinite(eps) || eps <= 0 || eps > 1) {
        throw new Error("Epsilon floor must be a number in (0, 1].");
      }
      params.epsilon_floor = eps;
    }
    if (stratumField.trim()) {
      params.stratum_field = stratumField.trim();
    }
    const activeProducers = selectedProducers.filter((key) =>
      compatibleProducers.some((prod) => prod.key === key),
    );
    if (activeProducers.length > 0) {
      params.signal_producers = activeProducers;
    }
    for (const [paramKey, propSchema] of dynamicSchemaEntries) {
      const rawVal = dynamicParams[paramKey];
      if (rawVal === undefined || rawVal.trim() === "") continue;
      const primaryType = resolvePropertyPrimaryType(propSchema);
      if (primaryType === "integer") {
        const parsed = Number(rawVal);
        if (!Number.isInteger(parsed)) {
          throw new Error(`Parameter ${humanizeParamName(paramKey)} must be an integer.`);
        }
        params[paramKey] = parsed;
      } else if (primaryType === "number") {
        const parsed = Number(rawVal);
        if (!Number.isFinite(parsed)) {
          throw new Error(`Parameter ${humanizeParamName(paramKey)} must be a valid number.`);
        }
        params[paramKey] = parsed;
      } else if (primaryType === "boolean") {
        params[paramKey] = rawVal === "true";
      } else if (primaryType === "array") {
        const trimmed = rawVal.trim();
        const itemType =
          typeof propSchema.items?.type === "string" ? propSchema.items.type : null;
        if (trimmed.startsWith("[")) {
          const parsed = JSON.parse(trimmed) as unknown;
          if (!Array.isArray(parsed)) {
            throw new Error(`Parameter ${humanizeParamName(paramKey)} must be an array.`);
          }
          params[paramKey] = parsed;
        } else {
          const tokens = trimmed
            .split(",")
            .map((item) => item.trim())
            .filter(Boolean);
          if (
            itemType === "integer" ||
            (itemType === null &&
              paramKey.endsWith("_ids") &&
              tokens.every((token) => /^\d+$/.test(token)))
          ) {
            params[paramKey] = tokens.map((token) => Number(token));
          } else if (itemType === "number") {
            params[paramKey] = tokens.map((token) => {
              const num = Number(token);
              if (!Number.isFinite(num)) {
                throw new Error(
                  `Parameter ${humanizeParamName(paramKey)} must contain numbers.`,
                );
              }
              return num;
            });
          } else {
            params[paramKey] = tokens;
          }
        }
      } else {
        params[paramKey] = rawVal.trim();
      }
    }
    return params;
  }

  async function handleMaterializeSelection(): Promise<void> {
    if (!datasetVersionId || !taskVersionId || !selectedUtility || launchingSelection) {
      return;
    }
    if (splitMapId === null) {
      setSelectionError("Select a governed split map before materializing a selection.");
      return;
    }
    setSelectionError(null);
    let parameters: Record<string, unknown>;
    try {
      parameters = buildSelectionParameters();
    } catch (caught) {
      setSelectionError(
        caught instanceof Error ? caught.message : "Invalid selection parameters.",
      );
      return;
    }

    const expectedProjectId = projectId;
    const expectedUserId = currentUserId;
    const expectedGen = contextGenerationRef.current;
    const capturedAssistancePolicy: AssistancePolicy = selectedMode?.lock_assistance_policy
      ? selectedMode.default_assistance_policy
      : assistancePolicy;
    const selectedFeedbackSet =
      feedbackSetVersionId !== null
        ? matchingFeedbackSets.find((item) => item.id === feedbackSetVersionId)
        : undefined;
    const selectedFeedbackRun = selectedFeedbackSet
      ? projectFeedbackRuns.find((run) => run.id === selectedFeedbackSet.feedback_run_id)
      : undefined;
    setLaunchingSelection(true);
    try {
      const createdRun = await createSelectionRun({
        project_id: expectedProjectId,
        dataset_version_id: datasetVersionId,
        task_version_id: taskVersionId,
        cycle_id: selectedFeedbackRun?.cycle_id ?? undefined,
        split_map_id: splitMapId,
        feedback_set_version_id: selectedFeedbackSet?.id ?? null,
        operating_mode: operatingMode,
        strategy: selectedUtility.key,
        parameters,
        eligibility_filter: {},
      });
      if (!isCurrentContext(expectedProjectId, expectedUserId, expectedGen)) return;
      const materialized = await materializeSelectionRun(
        expectedProjectId,
        createdRun.id,
      );
      if (!isCurrentContext(expectedProjectId, expectedUserId, expectedGen)) return;
      const completedRun: SelectionRun = { ...createdRun, status: "completed" };
      localMaterializedRunsRef.current.set(completedRun.id, completedRun);
      setMaterializedResult({
        run: createdRun,
        selectionSet: materialized,
        assistancePolicy: capturedAssistancePolicy,
      });
      if (canManageRoundsRef.current) {
        setSelectionRuns((prev) =>
          mergeSelectionRuns(expectedProjectId, [
            completedRun,
            ...prev.filter((item) => item.id !== completedRun.id),
          ]),
        );
      }
      await onRefresh();
      if (
        isCurrentContext(expectedProjectId, expectedUserId, expectedGen) &&
        canManageRoundsRef.current
      ) {
        void refreshSelectionRuns(expectedProjectId, expectedUserId, expectedGen);
      }
    } catch (caught) {
      if (!isCurrentContext(expectedProjectId, expectedUserId, expectedGen)) return;
      setSelectionError(
        caught instanceof Error
          ? caught.message
          : "Could not materialize selection run.",
      );
    } finally {
      if (isCurrentContext(expectedProjectId, expectedUserId, expectedGen)) {
        setLaunchingSelection(false);
      }
    }
  }

  async function handleOpenRoundFromSelection(): Promise<void> {
    if (!materializedResult || openingRound) return;
    const expectedProjectId = projectId;
    const expectedUserId = currentUserId;
    const expectedGen = contextGenerationRef.current;
    setOpeningRound(true);
    setSelectionError(null);
    try {
      const { run, selectionSet, assistancePolicy: capturedPolicy } = materializedResult;
      const runMode = descriptors?.operating_modes.find(
        (mode) => mode.key === run.operating_mode,
      );
      const modePolicy = runMode?.lock_assistance_policy
        ? runMode.default_assistance_policy
        : capturedPolicy;
      const effectivePolicy: AssistancePolicy =
        run.feedback_set_version_id == null ? "blind" : modePolicy;

      const findReusableRound = (): Pick<AnnotationRound, "id" | "status"> | null => {
        const remembered = createdRoundsBySelectionSetRef.current.get(selectionSet.id);
        if (remembered) {
          const serverMatch = projectRounds.find((item) => item.id === remembered.id);
          if (serverMatch) {
            if (serverMatch.status !== "cancelled") {
              return serverMatch;
            }
            createdRoundsBySelectionSetRef.current.delete(selectionSet.id);
            roundRequestKeysRef.current.delete(selectionSet.id);
          } else if (remembered.status !== "cancelled") {
            return remembered;
          }
        }
        const serverMatches = projectRounds.filter(
          (item) =>
            item.selection_set_version_id === selectionSet.id &&
            item.status !== "cancelled",
        );
        if (serverMatches.length === 0) return null;
        return (
          serverMatches.find((item) => item.status === "open") ??
          serverMatches.find((item) => item.status === "draft") ??
          serverMatches[serverMatches.length - 1]
        );
      };

      let targetRound = findReusableRound();
      if (targetRound) {
        if (targetRound.status === "draft") {
          targetRound = await transitionRound(expectedProjectId, targetRound.id, "open");
          if (!isCurrentContext(expectedProjectId, expectedUserId, expectedGen)) return;
          createdRoundsBySelectionSetRef.current.set(selectionSet.id, targetRound);
        }
      } else {
        let requestKey = roundRequestKeysRef.current.get(selectionSet.id);
        if (!requestKey) {
          const attemptSuffix =
            roundAttemptSeqRef.current === 0 ? "" : `-${roundAttemptSeqRef.current}`;
          roundAttemptSeqRef.current += 1;
          requestKey = `selection-set-${expectedProjectId}-${selectionSet.id}${attemptSuffix}`;
          roundRequestKeysRef.current.set(selectionSet.id, requestKey);
        }
        targetRound = await createRoundFromSelectionSet(expectedProjectId, {
          name: `${formatStatus(run.operating_mode ?? operatingMode)} — ${formatStatus(run.strategy)} v${selectionSet.version_number}`,
          datasetVersionId: run.dataset_version_id,
          taskVersionId: run.task_version_id,
          selectionSetVersionId: selectionSet.id,
          cycleId: run.cycle_id ?? null,
          feedbackSetVersionId: run.feedback_set_version_id ?? null,
          assistancePolicy: effectivePolicy,
          annotatorUserIds: [],
          openToAllAnnotators: true,
          requestKey,
          onCreated: (created) => {
            if (isCurrentContext(expectedProjectId, expectedUserId, expectedGen)) {
              createdRoundsBySelectionSetRef.current.set(selectionSet.id, created);
            }
          },
        });
        if (!isCurrentContext(expectedProjectId, expectedUserId, expectedGen)) return;
        createdRoundsBySelectionSetRef.current.set(selectionSet.id, targetRound);
      }

      await onRefresh();
      if (!isCurrentContext(expectedProjectId, expectedUserId, expectedGen)) return;
      onOpenRound(targetRound.id);
    } catch (caught) {
      if (!isCurrentContext(expectedProjectId, expectedUserId, expectedGen)) return;
      setSelectionError(
        caught instanceof Error
          ? caught.message
          : "Could not open annotation round from selection.",
      );
    } finally {
      if (isCurrentContext(expectedProjectId, expectedUserId, expectedGen)) {
        setOpeningRound(false);
      }
    }
  }

  async function handleEvaluateCertificates(): Promise<void> {
    if (evaluatingCert) return;
    const effectiveRoundId =
      certRoundId !== null && closedProjectRounds.some((round) => round.id === certRoundId)
        ? certRoundId
        : null;
    if (effectiveRoundId === null) {
      setCertificateResult(null);
      setCertError("Select a closed annotation round to evaluate certificates.");
      return;
    }
    const validFeedbackIds = new Set(projectFeedbackSets.map((fs) => fs.id));
    const effectivePriorFb =
      priorFeedbackSetId !== null && validFeedbackIds.has(priorFeedbackSetId)
        ? priorFeedbackSetId
        : null;
    const effectiveCurrentFb =
      currentFeedbackSetId !== null && validFeedbackIds.has(currentFeedbackSetId)
        ? currentFeedbackSetId
        : null;
    const validSplitIds = new Set(certSplitMaps.map((sm) => sm.id));
    const effectiveSplitMapId =
      certSplitMapId !== null && validSplitIds.has(certSplitMapId)
        ? certSplitMapId
        : null;

    const expectedProjectId = projectId;
    const expectedUserId = currentUserId;
    const expectedGen = contextGenerationRef.current;
    const certReqId = ++certRequestIdRef.current;
    setCertError(null);
    setEvaluatingCert(true);
    try {
      const result = await evaluateProjectCertificates(expectedProjectId, {
        round_ids: [effectiveRoundId],
        split_map_id: effectiveSplitMapId,
        unit_mode: certUnitMode,
        estimator: certEstimator,
        confidence_level: 0.95,
        target_error_ceiling: targetErrorCeiling.trim()
          ? Number(targetErrorCeiling)
          : null,
        prior_feedback_set_version_id: effectivePriorFb,
        current_feedback_set_version_id: effectiveCurrentFb,
        max_expert_hours: maxExpertHours.trim() ? Number(maxExpertHours) : null,
        max_repeat_error_rate: maxRepeatErrorRate.trim()
          ? Number(maxRepeatErrorRate)
          : null,
        flip_rate_plateau_threshold: flipPlateauThreshold.trim()
          ? Number(flipPlateauThreshold)
          : null,
      });
      if (
        certReqId !== certRequestIdRef.current ||
        !isCurrentContext(expectedProjectId, expectedUserId, expectedGen)
      ) {
        return;
      }
      setCertificateResult(result);
    } catch (caught) {
      if (
        certReqId !== certRequestIdRef.current ||
        !isCurrentContext(expectedProjectId, expectedUserId, expectedGen)
      ) {
        return;
      }
      setCertificateResult(null);
      setCertError(
        caught instanceof Error
          ? caught.message
          : "Certificate evaluation could not be completed.",
      );
    } finally {
      if (
        certReqId === certRequestIdRef.current &&
        isCurrentContext(expectedProjectId, expectedUserId, expectedGen)
      ) {
        setEvaluatingCert(false);
      }
    }
  }

  if (loadingDescriptors && !descriptors) {
    return <LoadingState label="Loading active learning descriptors…" />;
  }

  if (descriptorError && !descriptors) {
    return (
      <div className="platform-page">
        <PlatformPageHeader
          title="Active learning"
          description="Descriptor-driven acquisition, 3-pool holdout governance, and design-based error certificates."
        />
        <Banner
          status="error"
          title="Acquisition descriptors could not be loaded"
          description={descriptorError}
          endContent={
            <Button
              label="Retry"
              variant="secondary"
              onClick={() => void loadDescriptorsAndRuns()}
            />
          }
        />
      </div>
    );
  }

  return (
    <div className="platform-page">
      <PlatformPageHeader
        title="Active learning"
        description="Descriptor-driven acquisition, 3-pool holdout governance, and honest design-based error certificates."
      />

      {descriptorError ? (
        <Banner
          status="error"
          title="Acquisition descriptors could not be refreshed"
          description={descriptorError}
          endContent={
            <Button
              label="Retry"
              variant="secondary"
              onClick={() => void loadDescriptorsAndRuns()}
            />
          }
        />
      ) : null}

      {/* Section 1: Operating Mode Switcher */}
      <PlatformSection
        title="Operating mode"
        description="Select the protocol governing propensity floors, annotator assistance, and holdout isolation."
      >
        <div className="platform-roadmap-grid" role="group" aria-label="Operating modes">
          {(descriptors?.operating_modes ?? []).map((mode) => {
            const active = operatingMode === mode.key;
            return (
              <button
                key={mode.key}
                type="button"
                aria-pressed={active}
                className="ae-clickable-card platform-roadmap-card"
                onClick={() => selectOperatingMode(mode)}
              >
                <header>
                  <div>
                    <h3>{mode.label}</h3>
                    <PlatformStatus
                      value={mode.require_positive_propensity ? "ready" : "draft"}
                    />
                  </div>
                </header>
                <p>{mode.description}</p>
                <dl className="platform-policy-grid">
                  <div>
                    <dt>Default sampling law</dt>
                    <dd>{formatStatus(mode.default_sampling_law)}</dd>
                  </div>
                  <div>
                    <dt>Assistance policy</dt>
                    <dd>
                      {formatStatus(mode.default_assistance_policy)}
                      {mode.lock_assistance_policy ? " (locked)" : ""}
                    </dd>
                  </div>
                  <div>
                    <dt>Propensity guarantee</dt>
                    <dd>
                      {mode.require_positive_propensity
                        ? `Positive propensity (ε ≥ ${mode.default_epsilon_floor ?? 0.01})`
                        : "Heuristic / uncertified"}
                    </dd>
                  </div>
                </dl>
              </button>
            );
          })}
        </div>
      </PlatformSection>

      {/* Section 2: Descriptor-Driven Acquisition & Round Launcher */}
      <PlatformSection
        title="Descriptor-driven acquisition & round launcher"
        description="Rank and sample eligible pool units using plugin descriptors, then materialize an immutable selection set."
      >
        {selectionError ? (
          <Banner status="error" title="Selection failed" description={selectionError} />
        ) : null}

        {sourceDatasetVersions.length === 0 || sortedTaskVersions.length === 0 ? (
          <PlatformEmpty
            title="Source dataset and task version required"
            detail="Create at least one source dataset version and task version before running active-learning acquisition."
          />
        ) : (
          <div className="platform-settings-form platform-learning-form">
            <div className="platform-form-grid">
              <label>
                <span>Dataset version</span>
                <NativeSelect
                  aria-label="Dataset version"
                  value={datasetVersionId}
                  onChange={(event) => setDatasetVersionId(Number(event.target.value))}
                >
                  {sourceDatasetVersions.map((version) => {
                    const ds = projectDatasets.find((d) => d.id === version.dataset_id);
                    return (
                      <option key={version.id} value={version.id}>
                        {ds?.name ?? `Dataset ${version.dataset_id}`} · v
                        {version.version_number} ({formatCount(version.item_count, "item")})
                      </option>
                    );
                  })}
                </NativeSelect>
              </label>

              <label>
                <span>Task version</span>
                <NativeSelect
                  aria-label="Task version"
                  value={taskVersionId}
                  onChange={(event) => setTaskVersionId(Number(event.target.value))}
                >
                  {sortedTaskVersions.map((version) => {
                    const def = projectTaskDefinitions.find(
                      (item) => item.id === version.task_definition_id,
                    );
                    return (
                      <option key={version.id} value={version.id}>
                        {def?.name ?? `Task ${version.task_definition_id}`} ·{" "}
                        {formatTaskKind(version.task_kind, version.annotation_ui?.preset)} · v
                        {version.version_number}
                      </option>
                    );
                  })}
                </NativeSelect>
              </label>

              <label>
                <span>Split map</span>
                <NativeSelect
                  aria-label="Split map"
                  value={splitMapId ?? ""}
                  onChange={(event) =>
                    setSplitMapId(event.target.value ? Number(event.target.value) : null)
                  }
                >
                  {matchingSplitMaps.length === 0 ? (
                    <option value="">No governed split map available</option>
                  ) : null}
                  {matchingSplitMaps.map((sm) => (
                    <option key={sm.id} value={sm.id}>
                      {sm.name} ({sm.strategy})
                    </option>
                  ))}
                </NativeSelect>
              </label>

              <label>
                <span>Feedback set (optional)</span>
                <NativeSelect
                  aria-label="Feedback set"
                  value={feedbackSetVersionId ?? ""}
                  onChange={(event) =>
                    setFeedbackSetVersionId(
                      event.target.value ? Number(event.target.value) : null,
                    )
                  }
                >
                  <option value="">None</option>
                  {matchingFeedbackSets.map((fs) => (
                    <option key={fs.id} value={fs.id}>
                      Feedback set v{fs.version_number} (
                      {formatCount(fs.candidate_count, "candidate")})
                    </option>
                  ))}
                </NativeSelect>
              </label>
            </div>

            {compatibleProducers.length > 0 ? (
              <fieldset className="platform-module-options">
                <legend>Signal producers (optional)</legend>
                {compatibleProducers.map((producer) => (
                  <label key={producer.key}>
                    <NativeInput
                      type="checkbox"
                      checked={selectedProducers.includes(producer.key)}
                      onChange={(event) =>
                        setSelectedProducers((current) =>
                          event.target.checked
                            ? [...current, producer.key]
                            : current.filter((item) => item !== producer.key),
                        )
                      }
                    />
                    <span>
                      <strong>{producer.label}</strong>
                      <small>{producer.description}</small>
                    </span>
                  </label>
                ))}
              </fieldset>
            ) : null}

            <div className="platform-form-grid">
              <label>
                <span>Utility strategy</span>
                <NativeSelect
                  aria-label="Utility strategy"
                  value={selectedUtility?.key ?? ""}
                  onChange={(event) => {
                    const nextKey = event.target.value;
                    setUtilityStrategy(nextKey);
                    const activeProducerParamKeys = new Set<string>();
                    for (const prod of compatibleProducers) {
                      if (!selectedProducers.includes(prod.key)) continue;
                      const prodProps = prod.parameter_schema?.properties;
                      if (prodProps && typeof prodProps === "object") {
                        for (const k of Object.keys(prodProps)) {
                          activeProducerParamKeys.add(k);
                        }
                      }
                    }
                    setDynamicParams((prev) =>
                      Object.fromEntries(
                        Object.entries(prev).filter(([k]) => activeProducerParamKeys.has(k)),
                      ),
                    );
                    const nextUtil = compatibleUtilities.find((u) => u.key === nextKey);
                    if (nextUtil?.supports_group_units === false) {
                      setUnitMode("item");
                    }
                  }}
                >
                  {compatibleUtilities.map((util) => (
                    <option key={util.key} value={util.key}>
                      {util.label}
                    </option>
                  ))}
                </NativeSelect>
              </label>

              <label>
                <span>Unit mode</span>
                <NativeSelect
                  aria-label="Unit mode"
                  value={selectedUtility?.supports_group_units === false ? "item" : unitMode}
                  onChange={(event) =>
                    setUnitMode(event.target.value as "item" | "group")
                  }
                >
                  <option value="item">Item</option>
                  <option
                    value="group"
                    disabled={selectedUtility?.supports_group_units === false}
                  >
                    Group / document
                  </option>
                </NativeSelect>
              </label>

              <label>
                <span>Stratum field</span>
                <NativeInput
                  aria-label="Stratum field"
                  placeholder="Optional payload field (e.g. journal)"
                  value={stratumField}
                  onChange={(event) => setStratumField(event.target.value)}
                />
              </label>

              <label>
                <span>Sampling law</span>
                <NativeSelect
                  aria-label="Sampling law"
                  value={samplingLaw}
                  onChange={(event) => setSamplingLaw(event.target.value)}
                >
                  {(descriptors?.sampling_laws ?? []).map((law) => (
                    <option
                      key={law.key}
                      value={law.key}
                      disabled={
                        Boolean(selectedMode?.require_positive_propensity) &&
                        !law.certified_propensity
                      }
                    >
                      {law.label}
                      {law.certified_propensity ? " (certified IPW)" : ""}
                    </option>
                  ))}
                </NativeSelect>
              </label>

              <label>
                <span>Epsilon floor</span>
                <NativeInput
                  type="number"
                  step="0.01"
                  min="0"
                  max="1"
                  aria-label="Epsilon floor"
                  placeholder="e.g. 0.05"
                  value={epsilonFloor}
                  onChange={(event) => setEpsilonFloor(event.target.value)}
                />
              </label>

              <label>
                <span>Budget mode</span>
                <NativeSelect
                  aria-label="Budget mode"
                  value={budgetMode}
                  onChange={(event) =>
                    setBudgetMode(event.target.value as "count" | "expert_minutes")
                  }
                >
                  <option value="count">Unit count</option>
                  <option value="expert_minutes">Expert minutes</option>
                </NativeSelect>
              </label>

              {budgetMode === "count" ? (
                <label>
                  <span>Selection limit</span>
                  <NativeInput
                    type="number"
                    min="1"
                    step="1"
                    aria-label="Selection limit"
                    value={selectionLimit}
                    onChange={(event) => setSelectionLimit(event.target.value)}
                  />
                </label>
              ) : (
                <label>
                  <span>Expert minutes budget</span>
                  <NativeInput
                    type="number"
                    min="0.5"
                    step="0.5"
                    aria-label="Expert minutes budget"
                    value={expertMinutesBudget}
                    onChange={(event) => setExpertMinutesBudget(event.target.value)}
                  />
                </label>
              )}
            </div>

            {dynamicSchemaEntries.length > 0 ? (
              <div className="platform-form-grid" role="group" aria-label="Strategy parameters">
                {dynamicSchemaEntries.map(([paramKey, propSchema]) => {
                  const label = propSchema.title?.trim() || humanizeParamName(paramKey);
                  const val = dynamicParams[paramKey] ?? "";
                  const primaryType = resolvePropertyPrimaryType(propSchema);

                  if (propSchema.enum && propSchema.enum.length > 0) {
                    return (
                      <label key={paramKey}>
                        <span>{label}</span>
                        <NativeSelect
                          aria-label={label}
                          value={val}
                          onChange={(event) =>
                            setDynamicParams((prev) => ({
                              ...prev,
                              [paramKey]: event.target.value,
                            }))
                          }
                        >
                          <option value="">Default</option>
                          {propSchema.enum.map((opt) => (
                            <option key={opt} value={opt}>
                              {opt}
                            </option>
                          ))}
                        </NativeSelect>
                      </label>
                    );
                  }

                  if (primaryType === "boolean") {
                    return (
                      <label key={paramKey}>
                        <span>{label}</span>
                        <NativeSelect
                          aria-label={label}
                          value={val}
                          onChange={(event) =>
                            setDynamicParams((prev) => ({
                              ...prev,
                              [paramKey]: event.target.value,
                            }))
                          }
                        >
                          <option value="">Default</option>
                          <option value="true">Enabled</option>
                          <option value="false">Disabled</option>
                        </NativeSelect>
                      </label>
                    );
                  }

                  return (
                    <label key={paramKey}>
                      <span>{label}</span>
                      <NativeInput
                        aria-label={label}
                        type={
                          primaryType === "number" || primaryType === "integer"
                            ? "number"
                            : "text"
                        }
                        step={
                          primaryType === "integer"
                            ? "1"
                            : primaryType === "number"
                              ? "any"
                              : undefined
                        }
                        placeholder={
                          primaryType === "array" ? "Comma-separated values" : "Optional"
                        }
                        value={val}
                        onChange={(event) =>
                          setDynamicParams((prev) => ({
                            ...prev,
                            [paramKey]: event.target.value,
                          }))
                        }
                      />
                    </label>
                  );
                })}
              </div>
            ) : null}

            <div className="platform-settings-actions">
              <Button
                label={
                  launchingSelection ? "Materializing…" : "Materialize selection"
                }
                variant="primary"
                isDisabled={launchingSelection || !selectedUtility || splitMapId === null}
                isLoading={launchingSelection}
                onClick={() => void handleMaterializeSelection()}
              />
            </div>

            {materializedResult ? (
              <Banner
                status="success"
                title={`Selection set v${materializedResult.selectionSet.version_number} materialized`}
                description={`Selected ${formatCount(materializedResult.selectionSet.item_count, "item")} via ${formatStatus(materializedResult.run.strategy)} (${formatStatus(materializedResult.run.operating_mode ?? operatingMode)}).`}
                endContent={
                  canManageRounds ? (
                    <Button
                      label={
                        openingRound
                          ? "Opening round…"
                          : "Open annotation round from selection"
                      }
                      variant="secondary"
                      isDisabled={openingRound}
                      isLoading={openingRound}
                      onClick={() => void handleOpenRoundFromSelection()}
                    />
                  ) : undefined
                }
              />
            ) : null}
          </div>
        )}
      </PlatformSection>

      {/* Section 3: 3-Pool Governance & Learning Summary */}
      <PlatformSection
        title="3-pool governance & learning summary"
        description="Working pool units are eligible for acquisition, check set gates guard against adaptive overfitting, and reserve items stay sealed."
      >
        <PlatformStats
          items={[
            {
              label: "Working pool",
              value: poolCounts.workingCount,
              detail: selectedSplitMap
                ? `Split map: ${selectedSplitMap.name}`
                : "No split map selected",
            },
            {
              label: "Check set",
              value: poolCounts.checkCount,
              detail: `Gate uses: ${poolCounts.gateConsumed} / ${poolCounts.gateMax ?? "∞"}`,
            },
            {
              label: "Reserve",
              value: poolCounts.reserveCount,
              detail: poolCounts.reserveUnsealed ? "Unsealed" : "Sealed final holdout",
            },
            {
              label: "Selection runs",
              value: selectionRunsAvailable ? selectionRuns.length : "—",
              detail: formatCount(
                projectRounds.filter((r) => r.selection_set_version_id !== null).length,
                "protocol round",
              ),
            },
          ]}
        />

        {projectCycles.length > 0 ? (
          <div
            className="platform-table-scroll platform-table-scroll--summary"
            role="region"
            aria-label="Learning cycles"
            tabIndex={0}
          >
            <table className="platform-table platform-table--summary">
              <thead>
                <tr>
                  <th scope="col">Cycle</th>
                  <th scope="col">Mode</th>
                  <th scope="col">Stage</th>
                  <th scope="col">Status</th>
                </tr>
              </thead>
              <tbody>
                {projectCycles.map((cycle) => (
                  <tr key={cycle.id}>
                    <td data-label="Cycle" data-priority="identity">
                      <strong>{cycle.name}</strong>
                      <span>Sequence #{cycle.sequence}</span>
                    </td>
                    <td data-label="Mode">
                      {formatStatus(cycle.operating_mode ?? "rapid_exploration")}
                    </td>
                    <td data-label="Stage">{formatStatus(cycle.current_stage)}</td>
                    <td data-label="Status">
                      <PlatformStatus value={cycle.status} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : null}
      </PlatformSection>

      {/* Section 4: Honest Error Certificate & Blast-Radius Monitor */}
      <PlatformSection
        title="Honest error certificate & blast-radius monitor"
        description="Compute design-based IPW Empirical-Bernstein error bounds, post-repair blast-radius review reuse, and stopping readiness."
      >
        {certError ? (
          <Banner
            status="error"
            title="Certificate evaluation failed"
            description={certError}
          />
        ) : null}

        {closedProjectRounds.length === 0 ? (
          <PlatformEmpty
            title="No closed annotation rounds to certify"
            detail="Close a positive-propensity annotation round, with every sampled item submitted, before evaluating error certificates."
          />
        ) : (
          <div className="platform-settings-form platform-learning-form">
            <fieldset
              className="platform-module-options"
              role="radiogroup"
              aria-label="Evaluated annotation round"
            >
              <legend>Evaluated annotation round</legend>
              {closedProjectRounds.map((round) => (
                <label key={round.id}>
                  <NativeInput
                    type="radio"
                    name="cert-evaluated-round"
                    checked={certRoundId === round.id}
                    onChange={() => {
                      setCertRoundsTouched(true);
                      setCertRoundId(round.id);
                    }}
                  />
                  <span>
                    <strong>
                      Round {round.sequence}: {round.name}
                    </strong>
                    <small>{formatStatus(round.status)}</small>
                  </span>
                </label>
              ))}
            </fieldset>

            <div className="platform-form-grid">
              <label>
                <span>Certificate split map</span>
                <NativeSelect
                  aria-label="Certificate split map"
                  value={certSplitMapId ?? ""}
                  onChange={(event) => {
                    setCertSplitMapTouched(true);
                    setCertSplitMapId(
                      event.target.value ? Number(event.target.value) : null,
                    );
                  }}
                >
                  <option value="">No split map filter</option>
                  {certSplitMaps.map((sm) => (
                    <option key={sm.id} value={sm.id}>
                      {sm.name} ({sm.strategy})
                    </option>
                  ))}
                </NativeSelect>
              </label>

              <label>
                <span>IPW estimator</span>
                <NativeSelect
                  aria-label="IPW estimator"
                  value={certEstimator}
                  onChange={(event) =>
                    setCertEstimator(
                      event.target.value as "hajek" | "horvitz_thompson",
                    )
                  }
                >
                  <option value="hajek">Hajek</option>
                  <option value="horvitz_thompson">Horvitz-Thompson</option>
                </NativeSelect>
              </label>

              <label>
                <span>Certificate unit mode</span>
                <NativeSelect
                  aria-label="Certificate unit mode"
                  value={certUnitMode}
                  onChange={(event) =>
                    setCertUnitMode(event.target.value as "item" | "group")
                  }
                >
                  <option value="item">Item</option>
                  <option value="group">Group / document</option>
                </NativeSelect>
              </label>

              <label>
                <span>Target error ceiling</span>
                <NativeInput
                  type="number"
                  step="0.01"
                  min="0"
                  max="1"
                  aria-label="Target error ceiling"
                  placeholder="e.g. 0.05"
                  value={targetErrorCeiling}
                  onChange={(event) => setTargetErrorCeiling(event.target.value)}
                />
              </label>

              <label>
                <span>Max expert hours</span>
                <NativeInput
                  type="number"
                  step="0.25"
                  min="0.1"
                  aria-label="Max expert hours"
                  placeholder="Optional budget cap"
                  value={maxExpertHours}
                  onChange={(event) => setMaxExpertHours(event.target.value)}
                />
              </label>

              <label>
                <span>Max repeat-error rate</span>
                <NativeInput
                  type="number"
                  step="0.01"
                  min="0"
                  max="1"
                  aria-label="Max repeat-error rate"
                  placeholder="e.g. 0.02"
                  value={maxRepeatErrorRate}
                  onChange={(event) => setMaxRepeatErrorRate(event.target.value)}
                />
              </label>

              <label>
                <span>Flip-rate plateau threshold</span>
                <NativeInput
                  type="number"
                  step="0.01"
                  min="0"
                  max="1"
                  aria-label="Flip-rate plateau threshold"
                  placeholder="e.g. 0.03"
                  value={flipPlateauThreshold}
                  onChange={(event) => setFlipPlateauThreshold(event.target.value)}
                />
              </label>

              <label>
                <span>Prior feedback set</span>
                <NativeSelect
                  aria-label="Prior feedback set"
                  value={priorFeedbackSetId ?? ""}
                  onChange={(event) =>
                    setPriorFeedbackSetId(
                      event.target.value ? Number(event.target.value) : null,
                    )
                  }
                >
                  <option value="">None</option>
                  {projectFeedbackSets.map((fs) => (
                    <option key={fs.id} value={fs.id}>
                      Feedback set v{fs.version_number}
                    </option>
                  ))}
                </NativeSelect>
              </label>

              <label>
                <span>Current feedback set</span>
                <NativeSelect
                  aria-label="Current feedback set"
                  value={currentFeedbackSetId ?? ""}
                  onChange={(event) =>
                    setCurrentFeedbackSetId(
                      event.target.value ? Number(event.target.value) : null,
                    )
                  }
                >
                  <option value="">None</option>
                  {projectFeedbackSets.map((fs) => (
                    <option key={fs.id} value={fs.id}>
                      Feedback set v{fs.version_number}
                    </option>
                  ))}
                </NativeSelect>
              </label>
            </div>

            <div className="platform-settings-actions">
              <Button
                label={
                  evaluatingCert ? "Evaluating…" : "Evaluate certificates"
                }
                variant="primary"
                isDisabled={evaluatingCert}
                isLoading={evaluatingCert}
                onClick={() => void handleEvaluateCertificates()}
              />
            </div>

            {certificateResult ? (
              <div
                className="platform-certificate-results"
                role="region"
                aria-label="Certificate evaluation results"
              >
                <PlatformStats
                  items={[
                    {
                      label: "Weighted error rate",
                      value: formatFixedPercent(
                        certificateResult.ipw_error_certificate.point_estimate,
                      ),
                      detail: `${formatStatus(certificateResult.ipw_error_certificate.estimator)} · n=${certificateResult.ipw_error_certificate.reviewed_unit_count} (ESS ${certificateResult.ipw_error_certificate.effective_sample_size.toFixed(1)})`,
                    },
                    {
                      label: "95% upper confidence bound",
                      value: formatFixedPercent(
                        certificateResult.ipw_error_certificate.upper_bound,
                      ),
                      detail:
                        certificateResult.ipw_error_certificate.target_ceiling !== null
                          ? `Target ceiling: ${formatFixedPercent(certificateResult.ipw_error_certificate.target_ceiling)}`
                          : "No target ceiling configured",
                    },
                    {
                      label: "Repeat-error rate",
                      value: formatFixedPercent(
                        certificateResult.ipw_error_certificate.repeat_error_rate,
                      ),
                      detail: `${certificateResult.ipw_error_certificate.total_expert_hours.toFixed(2)} expert hours`,
                    },
                    {
                      label: "Stopping readiness",
                      value: certificateResult.stopping_criteria.should_stop
                        ? "Ready to stop"
                        : "Continue learning",
                      detail: certificateResult.stopping_criteria.stop_reason
                        ? formatStatus(certificateResult.stopping_criteria.stop_reason)
                        : "Thresholds not yet satisfied",
                    },
                  ]}
                />

                {certificateResult.blast_radius_certificate ? (
                  <article
                    className="platform-roadmap-card"
                    aria-label="Blast-radius reuse summary"
                  >
                    <header>
                      <div>
                        <h3>Blast-radius partition &amp; review reuse</h3>
                        <PlatformStatus
                          value={
                            certificateResult.blast_radius_certificate.certified
                              ? "ready"
                              : "review"
                          }
                        />
                      </div>
                    </header>
                    <dl className="platform-policy-grid">
                      <div>
                        <dt>Unchanged |U|</dt>
                        <dd>
                          {certificateResult.blast_radius_certificate.unchanged_count} (
                          {formatFixedPercent(
                            certificateResult.blast_radius_certificate.unchanged_fraction,
                          )}
                          )
                        </dd>
                      </div>
                      <div>
                        <dt>Changed |Delta|</dt>
                        <dd>
                          {certificateResult.blast_radius_certificate.changed_count} (
                          {formatFixedPercent(
                            certificateResult.blast_radius_certificate.changed_fraction,
                          )}
                          )
                        </dd>
                      </div>
                      <div>
                        <dt>Estimated labels saved</dt>
                        <dd>
                          {
                            certificateResult.blast_radius_certificate
                              .estimated_labels_saved
                          }{" "}
                          ({certificateResult.blast_radius_certificate.reused_unchanged_review_count}{" "}
                          reused in U)
                        </dd>
                      </div>
                      <div>
                        <dt>Combined stratified UCB</dt>
                        <dd>
                          {formatFixedPercent(
                            certificateResult.blast_radius_certificate.upper_bound,
                          )}
                        </dd>
                      </div>
                    </dl>
                  </article>
                ) : null}

                {certificateResult.stopping_criteria.badges.length > 0 ? (
                  <div
                    className="platform-roadmap-grid"
                    role="group"
                    aria-label="Stopping criteria badges"
                  >
                    {certificateResult.stopping_criteria.badges.map((badge) => (
                      <article key={badge.criterion} className="platform-roadmap-card">
                        <header>
                          <div>
                            <h3>{badge.label}</h3>
                            <PlatformStatus
                              value={
                                badge.met
                                  ? "ready"
                                  : badge.configured
                                    ? "pending"
                                    : "draft"
                              }
                            />
                          </div>
                        </header>
                        <p>
                          Status: <strong>{formatStatus(badge.status)}</strong>
                          {badge.observed !== null
                            ? ` · Observed ${
                                badge.criterion === "max_expert_hours"
                                  ? `${badge.observed.toFixed(2)}h`
                                  : formatFixedPercent(badge.observed)
                              }`
                            : ""}
                          {badge.threshold !== null
                            ? ` / Threshold ${
                                badge.criterion === "max_expert_hours"
                                  ? `${badge.threshold.toFixed(2)}h`
                                  : formatFixedPercent(badge.threshold)
                              }`
                            : ""}
                        </p>
                      </article>
                    ))}
                  </div>
                ) : null}
              </div>
            ) : null}
          </div>
        )}
      </PlatformSection>
    </div>
  );
}
