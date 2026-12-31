import { lazy, Suspense, useState, useEffect, useCallback, useRef, useMemo } from "react";
import { EDITOR_RUN_EVENT } from "@/codemirror/runKeymap";
import { sessionScope, useCompareStore } from "@/stores/compareStore";
import EditorToolbar, { type EditorMode, type SourceViewMode } from "./EditorToolbar";
import EditableTitle from "@/components/common/EditableTitle";
import ResizablePanel from "@/components/common/ResizablePanel";
import SessionNotesField from "./SessionNotesField";
import ValidationBanner from "./ValidationBanner";
import RemovedOptionsBanner from "./RemovedOptionsBanner";
import StrategyEditor from "./StrategyEditor";
import RawJsonEditor from "./RawJsonEditor";
import PtsSourceEditor from "./PtsSourceEditor";
import RunHistoryStrip from "./RunHistoryStrip";
import RunRerunDiff from "./RunRerunDiff";
import RunProgressBar from "./RunProgressBar";
import RunLogConsole from "./RunLogConsole";
import SweepCreator from "./SweepCreator";
import RealTestAuditPanel from "./RealTestAuditPanel";
import RtsToolbar from "./RtsToolbar";
import RtsSourceEditor from "./RtsSourceEditor";
import RtsDiskBar from "./RtsDiskBar";
import { useRtsFile } from "./useRtsFile";
import ScriptHistoryDialog from "@/components/history/ScriptHistoryDialog";
import TradeDialog from "@/components/live/TradeDialog";
import { liveTradingEnabled } from "@/constants/featureFlags";
import OptimizeCreator, { type OptimizeRunMode } from "@/components/optimize/OptimizeCreator";
import ExpressionReference from "./ExpressionReference";
import ProbeResults from "./ProbeResults";
import { EmptyState } from "@/components/common/Loading";
import { getSession, updateSession, updateSessionSource, regenerateSessionSource, validateSession, type ValidationResult } from "@/api/sessions";
import { startRun, listRuns, getRun, cancelRun, probeSession, exportSessionCode, type RunRecordOptions, type RunStartOptions } from "@/api/runs";
import { downloadTextFile } from "@/utils/download";
import { getRunCached, invalidateRun, invalidateSessionRunCache, type RunNotesSaved } from "@/stores/runCache";
import { useResultsViewStore } from "@/stores/resultsViewStore";
import { useRunProgress } from "@/hooks/useRunProgress";
import { comboFromEvent, useKeyboardShortcuts } from "@/hooks/useKeyboardShortcuts";
import { useShortcutStore } from "@/stores/shortcutStore";
import { useSettingsStore } from "@/stores/settingsStore";
import type { PortfolioConfig, StrategyConfig } from "@/types/portfolio";
import { defaultPortfolioConfig } from "@/types/portfolio";
import { hasCurve, type RunSummary, type RunResult, type ProbeResult, type RtsRunKind } from "@/types/run";
import type { Session, SessionDiagnostic, SessionSourceSyncStatus, SessionSourceUpdate } from "@/types/session";
import { applyPresetEngineOptions } from "@/constants/dataPresets";
import { structuralEqual } from "@/utils/structuralEqual";
import { insertIntoFocusedEditor } from "@/codemirror/focusedEditor";
import { getRunSource } from "@/api/runHistory";
import { restoreVersion, useRunHistoryStore } from "@/stores/runHistoryStore";
import type { RunSource } from "@/types/runHistory";
import ConfirmDialog from "@/components/common/ConfirmDialog";
import { useSessionStore } from "@/stores/sessionStore";
import { openDefaultDataSetting } from "@/api/settings";
import type { RtsCheckResult } from "@/types/rts";
import { UNTITLED_SCRIPT } from "@/constants/words";
import { runHint } from "@/utils/runKeys";
import { RecordContext, type RecordKey } from "@/components/results/RecordBox";
import { takeRunOnOpen } from "@/utils/starterScript";

// Results owns the Plotly-heavy analysis surface. Loading it only when a session
// is rendered keeps the 6 MB Plotly vendor chunk out of the application shell's
// initial preload graph while preserving the existing session/results contract.
const ResultsPanel = lazy(() => import("@/components/results/ResultsPanel"));
const RtsTablesView = lazy(() => import("@/components/results/RtsTablesView"));
const RunHeader = lazy(() => import("@/components/results/RunHeader"));

interface Props {
  sessionId: string;
  name: string;
}

/** Editor and results stand side by side from here on: a 1050 px window less its 56 px side bar. */
const SIDE_BY_SIDE_PX = 994;

// X24: per-session persistence key for the editor "focus" (maximize results)
// toggle. Scoped to sessionStorage so it survives tab switches/reloads within a
// browser session but doesn't leak across sessions or browser restarts.
const editorFocusKey = (sessionId: string) => `photondesk:editor-focus:${sessionId}`;

const RUN_ON_SAVE_KEY = "photondesk:rts-run-on-save";

function readRunOnSave(): boolean {
  try {
    return window.localStorage.getItem(RUN_ON_SAVE_KEY) === "1";
  } catch {
    return false;
  }
}

function readEditorFocus(sessionId: string): boolean {
  try {
    return window.sessionStorage.getItem(editorFocusKey(sessionId)) === "1";
  } catch {
    return false;
  }
}

// X16: the most recent COMPLETED run preceding `currentRunId` in the (ascending
// run_number) run list — the run to diff a fresh rerun against. Returns null
// when the current run isn't found or there's no prior completed run.
function previousCompletedRunId(runs: RunSummary[], currentRunId: string): string | null {
  const idx = runs.findIndex((r) => r.id === currentRunId);
  if (idx <= 0) return null;
  for (let i = idx - 1; i >= 0; i--) {
    if (hasCurve(runs[i])) return runs[i].id;
  }
  return null;
}

export default function SessionTab({ sessionId, name: _name }: Props) {
  const [mode, setMode] = useState<EditorMode>("source");
  // X1: pick the initial editor mode from the session's authoring origin once
  // it loads. Config-defined (new/template) sessions open guided by default;
  // PTS-imported (source-defined) sessions preserve the Source editor. A
  // persisted "source-first" pro preference flips config-defined sessions to
  // Source. Only applied once so a reload/agent edit can't override the user's
  // manual toggle.
  const modeInitializedRef = useRef(false);
  const [config, setConfig] = useState<PortfolioConfig>(defaultPortfolioConfig());
  const [lastRunConfig, setLastRunConfig] = useState<PortfolioConfig | null>(null);
  const configRef = useRef(config);
  configRef.current = config;
  const [configLoading, setConfigLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [runningId, setRunningId] = useState<string | null>(null);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [activeRunResult, setActiveRunResult] = useState<RunResult | null>(null);
  // The selection a late fetch must still match before it may show its result.
  const activeRunIdRef = useRef(activeRunId);
  activeRunIdRef.current = activeRunId;
  // The last finished result, shown (dimmed) while a newer run is in progress.
  const lastFinishedRef = useRef<RunResult | null>(null);
  if (activeRunResult && activeRunResult.status !== "running" && activeRunResult.status !== "pending" && activeRunResult.status !== "queued") {
    lastFinishedRef.current = activeRunResult;
  }
  const inProgress = !!activeRunResult && ["running", "pending", "queued"].includes(activeRunResult.status);
  const showingPrevious = inProgress && lastFinishedRef.current !== null && lastFinishedRef.current.id !== activeRunResult?.id;
  const resultsRun = showingPrevious ? lastFinishedRef.current : activeRunResult;
  const [referenceVisible, setReferenceVisible] = useState(false);
  const [sweepVisible, setSweepVisible] = useState(false);
  const [optimizeVisible, setOptimizeVisible] = useState(false);
  const [optimizeRequest, setOptimizeRequest] = useState<{ signal: number; runMode?: OptimizeRunMode }>({ signal: 0 });
  // X24: "focus" mode collapses the editor zone so results get full height.
  // Initialized from (and persisted to) per-session sessionStorage.
  const [editorFocus, setEditorFocus] = useState<boolean>(() => readEditorFocus(sessionId));
  const [probing, setProbing] = useState(false);
  const [probeResult, setProbeResult] = useState<ProbeResult | null>(null);
  const probeInFlightRef = useRef(false);
  // L13: in-flight guard for the "Export Code" action.
  const [exportingCode, setExportingCode] = useState(false);
  const progress = useRunProgress(runningId, sessionId);
  const [logsExpanded, setLogsExpanded] = useState(false);
  const displayLogs = useMemo(() => {
    const live = progress.logs ?? [];
    if (live.length > 0) return live;
    return activeRunResult?.logs ?? [];
  }, [progress.logs, activeRunResult]);
  const warnCount = useMemo(
    () => displayLogs.filter((e) => e.level === "warning" || e.level === "error").length,
    [displayLogs],
  );
  // L10: surface log truncation. Live runs report it via the WS hook; for a
  // historical run the backend caps its persisted log at 500, so a full 500-line
  // buffer means earlier lines were dropped.
  const logsTruncated = useMemo(
    () =>
      (progress.logs?.length ?? 0) > 0
        ? !!progress.logsTruncated
        : (activeRunResult?.logs?.length ?? 0) >= 500,
    [progress.logs, progress.logsTruncated, activeRunResult],
  );
  useEffect(() => {
    setLogsExpanded(false);
  }, [runningId]);
  useEffect(() => {
    if (progress.error) setLogsExpanded(true);
  }, [progress.error]);
  // Warnings only show as a count beside "Show Logs"; the log opens on demand
  // (or by itself when the run fails, above).
  const saveTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const guidedIdleTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const sourceSaveTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const runInFlightRef = useRef(false);
  // What was typed and the server does not have yet; null when it has everything.
  const unsavedSource = useRef<SessionSourceUpdate | null>(null);
  const sourceSaveOnItsWay = useRef<Promise<void>>(Promise.resolve());
  const guidedSaveVersionRef = useRef(0);

  const [resultsViewReset, setResultsViewReset] = useState(0);
  const rootRef = useRef<HTMLDivElement>(null);
  // C jumps to the Runs workbench, the Robustness button to its tab: a new object opens it.
  const [openTab, setOpenTab] = useState<{ view: "runs" | "robustness" | "signal" }>();
  // A past run's script shown read-only in the editor ("reopen a past version").
  const [viewing, setViewing] = useState<RunSource | null>(null);
  const [confirmRestore, setConfirmRestore] = useState(false);
  // One-line status under the toolbar (restored a version, nothing changed, …).
  const [notice, setNotice] = useState<string | null>(null);
  // "Nothing changed": the run request answered with this earlier run.
  const [reused, setReused] = useState<{ runNumber: number; kind?: RtsRunKind } | null>(null);
  // RTS: the live check says the script names no data and no default data is set.
  const [rtsNoSource, setRtsNoSource] = useState(false);
  const rtsNoSourceRef = useRef(rtsNoSource);
  rtsNoSourceRef.current = rtsNoSource;
  const handleRtsCheck = useCallback((result: RtsCheckResult) => {
    setRtsNoSource(result.diagnostics.some((d) => d.code === "data.no_source"));
  }, []);

  // X16: inline diff-on-rerun. When a new run finishes and a prior completed run
  // exists, surface the config/metric delta inline (the previous run is the most
  // recent completed run before the new one). `id` bumps per rerun so the banner
  // remounts. Cleared on dismiss, run selection, or a new run.
  const [rerunDiff, setRerunDiff] = useState<{ id: number; currentRunId: string; previousRunId: string } | null>(null);
  const rerunDiffSeqRef = useRef(0);

  // A UI-triggered run notifies other native PhotonDesk views on completion.
  const uiDispatchedRunIdRef = useRef<string | null>(null);

  const [sessionName, setSessionName] = useState(_name);
  const sessionNameRef = useRef(sessionName);
  sessionNameRef.current = sessionName;
  const [notes, setNotes] = useState("");
  const [validationResult, setValidationResult] = useState<ValidationResult | null>(null);

  // Source authoring state
  const [sourceFormat, setSourceFormat] = useState<SourceViewMode>("pts");
  const [sourceText, setSourceText] = useState("");
  const sourceFormatRef = useRef(sourceFormat);
  sourceFormatRef.current = sourceFormat;
  // Authored RTS: the script runs as written through Test/Optimize/Scan.
  const isRts = sourceFormat === "rts";
  const [originPath, setOriginPath] = useState<string | null>(null);
  const [originSha, setOriginSha] = useState<string | null>(null);
  const [sourceDiagnostics, setSourceDiagnostics] = useState<SessionDiagnostic[]>([]);
  const [sourceSyncStatus, setSourceSyncStatus] = useState<SessionSourceSyncStatus>("synced");
  const [sourceSaveState, setSourceSaveState] = useState<"idle" | "saving">("idle");
  const [guidedSaveState, setGuidedSaveState] = useState<"idle" | "saving" | "saved">("idle");
  const [formatSwitchBlocked, setFormatSwitchBlocked] = useState(false);
  // RTS: run a Test each time the file is saved (remembered per browser).
  const [runOnSave, setRunOnSaveState] = useState(readRunOnSave);
  // What the next RTS Test also records; off by default (each makes it slower).
  const [recordOptions, setRecordOptions] = useState<RunRecordOptions>({});
  const setRunOnSave = useCallback((on: boolean) => {
    setRunOnSaveState(on);
    try {
      window.localStorage.setItem(RUN_ON_SAVE_KEY, on ? "1" : "0");
    } catch {
      // Storage unavailable: the switch still works for this page.
    }
  }, []);

  // X24: keep the editor-focus state in sync with the active session and
  // persist toggles. Re-reads on sessionId change (defensive — the tab usually
  // remounts) so the toggle is always scoped to the right session.
  useEffect(() => {
    setEditorFocus(readEditorFocus(sessionId));
  }, [sessionId]);

  // Fold the editor away (results first) or show it. The choice is remembered
  // per portfolio for the browser session.
  const setEditorFolded = useCallback((folded: boolean) => {
    setEditorFocus(folded);
    try {
      if (folded) window.sessionStorage.setItem(editorFocusKey(sessionId), "1");
      else window.sessionStorage.removeItem(editorFocusKey(sessionId));
    } catch {
      // sessionStorage unavailable (private mode / quota) — toggle still works
      // for the current view; persistence is best-effort.
    }
  }, [sessionId]);

  // Too narrow for both, one of them shows: what was picked last, else the results once there are some.
  const [narrow, setNarrow] = useState(false);
  const [narrowPick, setNarrowPick] = useState<"editor" | "results" | null>(null);
  useEffect(() => {
    const root = rootRef.current;
    if (!root || typeof ResizeObserver === "undefined") return;
    // A tab behind another one has no width and keeps its layout.
    const observer = new ResizeObserver(() => { if (root.clientWidth > 0) setNarrow(root.clientWidth < SIDE_BY_SIDE_PX); });
    observer.observe(root);
    return () => observer.disconnect();
  }, []);
  const showResults = !narrow || (narrowPick ?? (resultsRun ? "results" : "editor")) === "results";
  const showEditor = narrow ? !showResults : !editorFocus;
  const showEditorNow = useCallback(() => {
    setEditorFolded(false);
    setNarrowPick("editor");
  }, [setEditorFolded]);
  const handleToggleEditorFocus = () => {
    if (narrow) setNarrowPick(showEditor ? "results" : "editor");
    else setEditorFolded(showEditor);
  };

  const buildConfigFromSession = useCallback((session: Awaited<ReturnType<typeof getSession>>): PortfolioConfig => {
    const base = defaultPortfolioConfig();
    const persistedConfig = (session.portfolio_config ?? {}) as Partial<PortfolioConfig>;
    return {
      ...base,
      ...persistedConfig,
      data_source: session.data_source ?? persistedConfig.data_source ?? base.data_source,
      start_date: session.start_date ?? persistedConfig.start_date ?? base.start_date,
      end_date: session.end_date ?? persistedConfig.end_date ?? base.end_date,
      engine_options: (session.engine_options as Record<string, unknown> | null)
        ?? persistedConfig.engine_options
        ?? base.engine_options,
    };
  }, []);

  const toSessionUpdate = useCallback(
    (newConfig: PortfolioConfig) => ({
      // An emptied date is taken out (null), not left as it was.
      portfolio_config: {
        ...newConfig, start_date: newConfig.start_date || undefined, end_date: newConfig.end_date || undefined,
      } as unknown as Record<string, unknown>,
      data_source: newConfig.data_source || null,
      start_date: newConfig.start_date || null,
      end_date: newConfig.end_date || null,
      engine_options: (newConfig.engine_options as Record<string, unknown>) || null,
    }),
    [],
  );

  // Put a loaded session's config and source into the editor state.
  const applySession = useCallback((session: Awaited<ReturnType<typeof getSession>>) => {
    const loaded = buildConfigFromSession(session);
    setConfig(loaded);
    if (session.notes !== undefined) setNotes(session.notes);
    if (session.source_text != null) setSourceText(session.source_text);
    if (session.source_format) setSourceFormat(session.source_format as SourceViewMode);
    setOriginPath(session.origin_path ?? null);
    setOriginSha(session.origin_file?.sha256 ?? null);
    setSourceSyncStatus(session.source_sync_status ?? "synced");
    setSourceDiagnostics(session.source_diagnostics ?? []);
    return loaded;
  }, [buildConfigFromSession]);

  // Load session config from backend
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const session = await getSession(sessionId);
        if (cancelled) return;
        const loaded = applySession(session);
        if (!modeInitializedRef.current) {
          modeInitializedRef.current = true;
          const sourceFirst = useSettingsStore.getState().sourceFirst;
          const initialMode: EditorMode =
            session.source_origin === "source" || sourceFirst ? "source" : "guided";
          setMode(initialMode);
        }
        if (session.run_count > 0) setLastRunConfig(structuredClone(loaded));
        setConfigLoading(false);
      } catch {
        if (!cancelled) setConfigLoading(false);
      }
    })();
    return () => { cancelled = true; };
  }, [applySession, sessionId]);

  // Load run history on mount
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const runList = await listRuns(sessionId);
        if (cancelled) return;
        setRuns(runList);
        // A linked run (G5) or a run selected while the list loaded wins over the latest.
        const wanted = useResultsViewStore.getState().takePendingRun(sessionId) ?? activeRunIdRef.current;
        const finished = [...runList].reverse().filter((r) => r.status === "completed");
        // A part run alone, a sweep and an optimization leave newer runs than the script's own.
        const latest = runList.find((r) => r.id === wanted) ?? finished.find((r) => !r.sweep_id && !r.optimization_id) ?? finished[0];
        if (latest) {
          setActiveRunId(latest.id);
          activeRunIdRef.current = latest.id;
          const result = await getRunCached(sessionId, latest.id);
          if (!cancelled && activeRunIdRef.current === latest.id) setActiveRunResult(result);
        }
      } catch { /* ignore */ }
    })();
    return () => { cancelled = true; };
  }, [sessionId]);

  useEffect(() => {
    if (!runningId || !progress.done) return;
    let cancelled = false;
    void (async () => {
      try {
        // A new run just finished for this session — drop stale cache entries,
        // then fetch (and cache) the fresh terminal result.
        invalidateSessionRunCache(sessionId);
        const [result, runList] = await Promise.all([
          getRunCached(sessionId, runningId),
          listRuns(sessionId),
        ]);
        if (cancelled) return;
        setRuns(runList);
        setActiveRunId(runningId);
        setActiveRunResult(result);
        if (result.status === "completed" && !result.kind) {
          // Edit-run loop: the Runs workbench lists the new run next to the
          // last N versions, the baseline kept (it shows what changed). As for
          // an RTS script, the results stay on Overview and the editor stays
          // as the user left it.
          const { loopRuns } = useSettingsStore.getState();
          const recent = runList
            .filter((r) => r.status === "completed")
            .sort((a, b) => b.run_number - a.run_number)
            .slice(0, loopRuns + 1)
            .map((r) => ({ sessionId, runId: r.id }));
          useCompareStore.getState().landRun(sessionScope(sessionId), recent);
          setLastRunConfig(structuredClone(configRef.current));
        }
        // FF2: notify cross-tab listeners (e.g. a Recent Runs panel) that a run
        // finished. This tab's own listener skips the just-reconciled run.
        uiDispatchedRunIdRef.current = runningId;
        window.dispatchEvent(
          new CustomEvent("photondesk:run-completed", {
            detail: { sessionId, runId: runningId },
          }),
        );
      } catch {
        if (cancelled) return;
        try {
          const runList = await listRuns(sessionId);
          if (!cancelled) setRuns(runList);
        } catch { /* ignore */ }
      } finally {
        if (!cancelled) setRunningId(null);
      }
    })();
    return () => { cancelled = true; };
  }, [progress.done, runningId, sessionId]);

  // The editor's text is replaced by another one: what was typed before is not sent over it.
  const dropUnsavedSource = useCallback(() => {
    if (sourceSaveTimer.current) clearTimeout(sourceSaveTimer.current);
    sourceSaveTimer.current = null;
    unsavedSource.current = null;
    setSourceSaveState("idle");
  }, []);

  // Debounced guided-mode save
  const saveConfig = useCallback(
    (newConfig: PortfolioConfig) => {
      // This edit is the later one: a script whose save failed is not sent over it.
      if (!sourceSaveTimer.current) unsavedSource.current = null;
      if (saveTimer.current) clearTimeout(saveTimer.current);
      // Capture the version so stale save responses cannot clobber newer edits.
      const version = ++guidedSaveVersionRef.current;
      saveTimer.current = setTimeout(() => {
        saveTimer.current = null;
        setGuidedSaveState("saving");
        updateSession(sessionId, toSessionUpdate(newConfig))
          .then((updated) => {
            if (version !== guidedSaveVersionRef.current) return;
            if (updated.source_text != null) setSourceText(updated.source_text);
            if (updated.source_sync_status) setSourceSyncStatus(updated.source_sync_status as SessionSourceSyncStatus);
            setSourceDiagnostics(updated.source_diagnostics ?? []);
            setGuidedSaveState("saved");
            if (guidedIdleTimerRef.current) clearTimeout(guidedIdleTimerRef.current);
            guidedIdleTimerRef.current = setTimeout(() => {
              guidedIdleTimerRef.current = null;
              setGuidedSaveState("idle");
            }, 2000);
          })
          .catch(() => {
            if (version === guidedSaveVersionRef.current) setGuidedSaveState("idle");
          });
      }, 1000);
    },
    [sessionId, toSessionUpdate],
  );

  // Send what was typed, if the server does not have it yet, and take over what it makes of it.
  const sendSource = useCallback(
    async (options?: { keepalive: boolean }) => {
      if (sourceSaveTimer.current) clearTimeout(sourceSaveTimer.current);
      sourceSaveTimer.current = null;
      const typed = unsavedSource.current;
      if (!typed) return;
      try {
        const updated = await updateSessionSource(sessionId, typed, options);
        // Typed on, restored or loaded from the file meanwhile: this answer is old.
        if (unsavedSource.current !== typed) return;
        unsavedSource.current = null;
        setSourceSyncStatus(updated.source_sync_status as SessionSourceSyncStatus);
        setSourceDiagnostics(updated.source_diagnostics ?? []);
        if (updated.source_sync_status === "synced" && updated.portfolio_config) {
          configRef.current = buildConfigFromSession(updated);
          setConfig(configRef.current);
          if (updated.name) setSessionName(updated.name);
        }
      } finally {
        if (!unsavedSource.current || unsavedSource.current === typed) setSourceSaveState("idle");
      }
    },
    [buildConfigFromSession, sessionId],
  );

  // Debounced source save
  const saveSource = useCallback(
    (text: string, fmt: SourceViewMode) => {
      if (sourceSaveTimer.current) clearTimeout(sourceSaveTimer.current);
      unsavedSource.current = { source_text: text, source_format: fmt };
      setSourceSaveState("saving");
      sourceSaveTimer.current = setTimeout(() => {
        sourceSaveOnItsWay.current = sendSource().catch(() => {});
      }, 1000);
    },
    [sendSource],
  );

  // Save what was typed, also when its save is on its way or has failed; resolves to the config that then stands.
  const saveSourceNow = useCallback(
    async (): Promise<PortfolioConfig> => {
      const sent = sourceSaveOnItsWay.current.then(() => sendSource());
      sourceSaveOnItsWay.current = sent.catch(() => {});
      await sent;
      return configRef.current;
    },
    [sendSource],
  );

  // The tab closes, the layout is built anew or the page goes: what waits for its save is sent on the way out.
  useEffect(() => {
    const sendUnsaved = (options?: { keepalive: boolean }) => {
      sendSource(options).catch(() => {});
      if (!saveTimer.current) return;
      clearTimeout(saveTimer.current);
      saveTimer.current = null;
      updateSession(sessionId, toSessionUpdate(configRef.current), options).catch(() => {});
    };
    const leavePage = () => sendUnsaved({ keepalive: true });
    window.addEventListener("pagehide", leavePage);
    return () => {
      window.removeEventListener("pagehide", leavePage);
      if (guidedIdleTimerRef.current) clearTimeout(guidedIdleTimerRef.current);
      sendUnsaved();
    };
  }, [sendSource, sessionId, toSessionUpdate]);

  // An RTS script opened from a file: save it back, see outside edits.
  const handleFileLoaded = useCallback((session: Session) => {
    dropUnsavedSource();
    setSourceText(session.source_text ?? "");
  }, [dropUnsavedSource]);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [tradeOpen, setTradeOpen] = useState(false);
  const closeTrade = useCallback(() => setTradeOpen(false), []);
  const rtsFile = useRtsFile({
    sessionId,
    enabled: isRts && !!originPath,
    text: sourceText,
    initialSha: originSha,
    onLoaded: handleFileLoaded,
  });

  const saveConfigNow = useCallback(
    async (newConfig: PortfolioConfig) => {
      if (saveTimer.current) {
        clearTimeout(saveTimer.current);
        saveTimer.current = null;
      }
      // Invalidate any in-flight debounced guided save so it can't clobber this one.
      ++guidedSaveVersionRef.current;
      const updated = await updateSession(sessionId, toSessionUpdate(newConfig));
      const built = buildConfigFromSession(updated);
      setConfig(built);
      if (updated.source_text != null) setSourceText(updated.source_text);
      if (updated.source_sync_status) setSourceSyncStatus(updated.source_sync_status as SessionSourceSyncStatus);
      setSourceDiagnostics(updated.source_diagnostics ?? []);
      return built;
    },
    [buildConfigFromSession, sessionId, toSessionUpdate],
  );

  const handleConfigChange = useCallback(
    (change: (config: PortfolioConfig) => PortfolioConfig) => {
      const newConfig = change(configRef.current);
      setConfig(newConfig);
      if (newConfig.name && newConfig.name !== sessionNameRef.current) {
        setSessionName(newConfig.name);
      }
      if (!unsavedSource.current) return saveConfig(newConfig);
      // A script typed just before is saved first, and the change is made to what it says.
      void saveSourceNow().catch(() => {}).then(() => {
        configRef.current = change(configRef.current);
        setConfig(configRef.current);
        saveConfig(configRef.current);
      });
    },
    [saveConfig, saveSourceNow],
  );

  const handleStrategiesChange = useCallback(
    (strategies: StrategyConfig[]) => {
      handleConfigChange((config) => ({ ...config, strategies }));
    },
    [handleConfigChange],
  );

  const handleFieldChange = useCallback(
    (field: string, value: string | number) => {
      const fieldMap: Record<string, string> = {
        dataSource: "data_source",
        startDate: "start_date",
        endDate: "end_date",
        initialCapital: "initial_capital",
        benchmarkSource: "benchmark_source",
      };
      const key = fieldMap[field] ?? field;
      handleConfigChange((config) => ({ ...config, [key]: value }));
    },
    [handleConfigChange],
  );

  const handleEngineOptionChange = useCallback(
    (key: string, value: unknown) => {
      handleConfigChange((config) => {
        const newOptions = { ...config.engine_options, [key]: value };
        if (value === undefined || value === "" || value === null) delete newOptions[key];
        return { ...config, engine_options: newOptions };
      });
    },
    [handleConfigChange],
  );

  // RTS engine options belong to the authored script session. Persist only
  // that field so a selector change cannot round-trip guided defaults into an
  // imported script or trigger generated-source rewriting.
  const handleRtsEngineOptionChange = useCallback(
    (key: string, value: unknown) => {
      const newOptions = { ...config.engine_options, [key]: value };
      if (value === undefined || value === "" || value === null) delete newOptions[key];
      setConfig({ ...config, engine_options: newOptions });
      updateSession(sessionId, { engine_options: newOptions }).catch(() => {});
    },
    [config, sessionId],
  );

  // Apply a data source plus any preset-owned engine_options (e.g. a flexdata
  // universe) in one config update. `opts` is the resolved preset's engine
  // options (`{}` clears universe selection for plain files/paths).
  const handleDataSourceChange = useCallback(
    (dataSource: string, opts?: Record<string, unknown>) => {
      handleConfigChange((config) => {
        const next = applyPresetEngineOptions(
          config.engine_options as Record<string, unknown> | undefined,
          { dataSource, engineOptions: opts ?? {} },
        );
        return { ...config, data_source: dataSource, engine_options: next };
      });
    },
    [handleConfigChange],
  );

  const handleSourceTextChange = useCallback(
    (text: string) => {
      setSourceText(text);
      saveSource(text, sourceFormat);
    },
    [saveSource, sourceFormat],
  );

  const handleSourceFormatChange = useCallback(
    async (fmt: SourceViewMode) => {
      if (sourceSyncStatus === "invalid") {
        setFormatSwitchBlocked(true);
        return;
      }
      setFormatSwitchBlocked(false);
      // Flush any pending save before switching format
      try {
        await saveSourceNow();
      } catch {
        setValidationResult({
          valid: false,
          errors: [{ message: "Failed to save the latest source changes. Try again before switching formats." }],
          warnings: [],
        });
        return;
      }
      if (fmt === "json" && sourceFormatRef.current === "pts") {
        const jsonText = JSON.stringify(configRef.current, null, 2);
        setSourceText(jsonText);
        setSourceFormat("json");
        // Save immediately (not debounced) so config is up-to-date for a potential switch back
        updateSessionSource(sessionId, { source_text: jsonText, source_format: "json" }).catch(() => {});
      } else if (fmt === "pts" && sourceFormatRef.current === "json") {
        setSourceFormat("pts");
        try {
          const updated = await regenerateSessionSource(sessionId);
          if (updated.source_text != null) setSourceText(updated.source_text);
          setSourceSyncStatus((updated.source_sync_status ?? "synced") as SessionSourceSyncStatus);
          setSourceDiagnostics(updated.source_diagnostics ?? []);
        } catch { /* keep current text */ }
      }
    },
    [saveSourceNow, sessionId, sourceSyncStatus],
  );

  // Structural (not JSON.stringify) dirty check: re-spreading the config or a
  // source<->config round-trip can re-order object keys, which makes a string
  // comparison report a false "changed". structuralEqual ignores key order so
  // the revert affordance only shows on a real edit (X16).
  const configChangedSinceLastRun =
    lastRunConfig != null && !structuralEqual(config, lastRunConfig);

  const handleRevertToLastRun = useCallback(() => {
    if (!lastRunConfig) return;
    const restored = structuredClone(lastRunConfig);
    setConfig(restored);
    saveConfig(restored);
  }, [lastRunConfig, saveConfig]);

  const handleRevert = useCallback(() => {
    dropUnsavedSource();
    setFormatSwitchBlocked(false);
    setSourceSyncStatus("synced");
    setSourceDiagnostics([]);
    // Regenerate PTS from the last valid config
    regenerateSessionSource(sessionId)
      .then((updated) => {
        if (updated.source_text != null) setSourceText(updated.source_text);
        setSourceFormat((updated.source_format ?? "pts") as SourceViewMode);
        setSourceSyncStatus((updated.source_sync_status ?? "synced") as SessionSourceSyncStatus);
        setSourceDiagnostics(updated.source_diagnostics ?? []);
      })
      .catch(() => {
        // Fallback: produce JSON if PTS regeneration fails
        const text = JSON.stringify(config, null, 2);
        setSourceText(text);
        setSourceFormat("json");
        updateSessionSource(sessionId, { source_text: text, source_format: "json" }).catch(() => {});
      });
  }, [config, dropUnsavedSource, sessionId]);

  // Start a run of the saved session and follow it; `kind` picks an RTS operation.
  const submitRun = useCallback(async (
    persistedConfig: PortfolioConfig | null, kind?: RtsRunKind, options?: RunStartOptions, rerun = false,
  ) => {
    // Clear any prior rerun diff; the completion effect repopulates it.
    setRerunDiff(null);
    setRunning(true);
    try {
      const recordAndOptions = kind && sourceFormatRef.current === "rts"
        ? { ...(options ?? {}), engine_options: config.engine_options }
        : options;
      const runOptions = rerun ? { ...(recordAndOptions ?? {}), rerun: true } : recordAndOptions;
      const result = kind
        ? await (runOptions ? startRun(sessionId, kind, runOptions) : startRun(sessionId, kind))
        : await (runOptions ? startRun(sessionId, undefined, runOptions) : startRun(sessionId));
      if (result.reused) {
        // Nothing changed (script, settings and data): show that run at once.
        setReused({ runNumber: result.run_number, kind });
        setActiveRunId(result.id);
        activeRunIdRef.current = result.id;
        setActiveRunResult(result);
        return;
      }
      if (result.repeats_run_number) {
        setNotice(`Nothing changed since run #${result.repeats_run_number}: this run repeats it.`);
      }
      setRunningId(result.id);
      setActiveRunId(result.id);
      setActiveRunResult(result);
      if (persistedConfig && result.status === "completed") {
        setLastRunConfig(structuredClone(persistedConfig));
      }
      const runList = await listRuns(sessionId);
      setRuns(runList);
      if (result.status === "completed" || result.status === "failed") setRunningId(null);
    } catch {
      setRunningId(null);
    } finally {
      runInFlightRef.current = false;
      setRunning(false);
    }
  }, [sessionId, config.engine_options]);

  // Authored RTS: save the text, then run it as a Test, Optimize or Scan.
  const handleRtsRun = useCallback(async (kind: RtsRunKind, rerun = false, opening?: RunStartOptions) => {
    if (runInFlightRef.current || runningId) return;
    // No data source at all: the toolbar points at Settings, Default data.
    if (rtsNoSourceRef.current) return;
    runInFlightRef.current = true;
    setNarrowPick("results");
    setViewing(null);
    setNotice(null);
    setReused(null);
    try {
      await saveSourceNow();
    } catch {
      runInFlightRef.current = false;
      setValidationResult({
        valid: false,
        errors: [{ message: "Failed to save the latest script changes before running. Try again." }],
        warnings: [],
      });
      return;
    }
    // Only a Test has results to break down; the options are off unless ticked.
    const asked = Object.values(recordOptions).some(Boolean);
    await submitRun(null, kind, kind === "rts_test" && (asked || opening) ? { ...recordOptions, ...opening } : undefined, rerun);
  }, [runningId, saveSourceNow, submitRun, recordOptions]);

  // First start: the starter script runs once by itself, the same as pressing Run.
  useEffect(() => {
    if (!configLoading && takeRunOnOpen(sessionId)) void handleRtsRun("rts_test");
  }, [configLoading, sessionId, handleRtsRun]);

  const rtsFileSave = rtsFile.save;
  const handleSaveScript = useCallback(async (options?: { force?: boolean; convertToUtf8?: boolean }) => {
    if (sourceFormatRef.current !== "rts") return;
    if (!originPath) {
      await saveSourceNow().catch(() => {});
      return;
    }
    const written = await rtsFileSave(options);
    if (written && runOnSave) void handleRtsRun("rts_test");
  }, [handleRtsRun, originPath, rtsFileSave, runOnSave, saveSourceNow]);

  // "Trade" put something in the script right: the file gets it (its history keeps the version before) and is tested.
  const [fixedText, setFixedText] = useState<string | null>(null);
  const handleFix = useCallback((text: string) => {
    handleSourceTextChange(text);
    setFixedText(text);
  }, [handleSourceTextChange]);
  useEffect(() => {
    if (fixedText === null || sourceText !== fixedText) return;
    setFixedText(null);
    void rtsFileSave().then((written) => { if (written) void handleRtsRun("rts_test"); });
  }, [fixedText, handleRtsRun, rtsFileSave, sourceText]);

  /** The file is what trades: what was typed since goes into it first. */
  const openTrade = async () => {
    if (rtsFile.saveState === "saved" || await rtsFileSave()) setTradeOpen(true);
  };

  const handleRun = useCallback(async (options?: { rerun?: boolean }) => {
    // Called from click handlers too (with the event): only an explicit rerun counts.
    const rerun = options?.rerun === true;
    // The Run key runs an RTS script as a Test.
    if (sourceFormatRef.current === "rts") return handleRtsRun("rts_test", rerun);
    if (runInFlightRef.current || runningId) return;
    // No data source: Run waits for one (the picker is highlighted).
    if (!configRef.current.data_source?.trim()) return;
    runInFlightRef.current = true;
    setNarrowPick("results");
    // A run always runs the current version, not a past one being viewed.
    setViewing(null);
    setNotice(null);
    setReused(null);
    // Flush any pending debounced saves (source or guided) before running
    let persistedConfig: PortfolioConfig;
    try {
      const flushedConfig = await saveSourceNow();
      persistedConfig = await saveConfigNow(flushedConfig);
    } catch {
      runInFlightRef.current = false;
      setValidationResult({
        valid: false,
        errors: [{ message: "Failed to save the latest portfolio changes before running. Try again." }],
        warnings: [],
      });
      return;
    }
    try {
      const validation = await validateSession(sessionId);
      if (!validation.valid) {
        setValidationResult(validation);
        runInFlightRef.current = false;
        return;
      }
      if (validation.warnings.length > 0) setValidationResult(validation);
    } catch {
      runInFlightRef.current = false;
      setValidationResult({
        valid: false,
        errors: [{ message: "Could not validate the saved portfolio. Try again before running." }],
        warnings: [],
      });
      return;
    }
    await submitRun(persistedConfig, undefined, undefined, rerun);
  }, [handleRtsRun, runningId, saveConfigNow, saveSourceNow, sessionId, submitRun]);

  const handleRunAgain = useCallback(() => {
    const kind = reused?.kind;
    setReused(null);
    if (kind) void handleRtsRun(kind, true);
    else void handleRun({ rerun: true });
  }, [handleRtsRun, handleRun, reused]);

  const handleCancelRun = useCallback(async () => {
    if (!runningId) return;
    try {
      // Best-effort: the backend flips the run to 'cancelled' and emits a WS
      // 'cancelled' event (which useRunProgress turns into done+cancelled). The
      // in-flight engine call may keep running until the next boundary.
      await cancelRun(sessionId, runningId);
    } catch {
      // Already terminal / gone — the progress effect will reconcile.
    }
  }, [runningId, sessionId]);

  // X25: one-click probe — count entry-signal matches before a full backtest.
  // Flush pending debounced saves first so we probe exactly what would run.
  const handleProbe = useCallback(async () => {
    if (probeInFlightRef.current || running || runningId) return;
    probeInFlightRef.current = true;
    setProbing(true);
    try {
      try {
        const flushed = await saveSourceNow();
        await saveConfigNow(flushed);
      } catch {
        setProbeResult({
          data_source: "",
          max_dates: 0,
          strategies: [],
          error: "Failed to save the latest changes before probing. Try again.",
        });
        return;
      }
      try {
        const result = await probeSession(sessionId);
        setProbeResult(result);
      } catch {
        setProbeResult({
          data_source: "",
          max_dates: 0,
          strategies: [],
          error: "Probe failed. Check the data source and try again.",
        });
      }
    } finally {
      probeInFlightRef.current = false;
      setProbing(false);
    }
  }, [running, runningId, saveConfigNow, saveSourceNow, sessionId]);

  // L13: export the session's effective config as a runnable standalone .py.
  // Flush pending debounced saves first so the exported script matches what a
  // Run would execute, then download the generated file.
  const handleExportCode = useCallback(async () => {
    if (exportingCode) return;
    setExportingCode(true);
    try {
      try {
        const flushed = await saveSourceNow();
        await saveConfigNow(flushed);
      } catch {
        setValidationResult({
          valid: false,
          errors: [{ message: "Failed to save the latest portfolio changes before exporting. Your edits remain in the editor." }],
          warnings: [],
        });
        return;
      }
      const { filename, code } = await exportSessionCode(sessionId);
      downloadTextFile(filename, code, "text/x-python;charset=utf-8;");
    } catch {
      setValidationResult({
        valid: false,
        errors: [{ message: "Could not export the current portfolio. Your edits remain in the editor." }],
        warnings: [],
      });
    } finally {
      setExportingCode(false);
    }
  }, [exportingCode, saveConfigNow, saveSourceNow, sessionId]);

  const runKeys = useShortcutStore((s) => s.getKeys("run"));
  const paletteKeys = useShortcutStore((s) => s.getKeys("palette"));
  const toggleEditorKeys = useShortcutStore((s) => s.getKeys("toggleEditor"));
  const compareKeys = useShortcutStore((s) => s.getKeys("compare"));
  const handleJumpToCompare = useCallback(() => {
    setNarrowPick("results");
    setOpenTab({ view: "runs" });
  }, []);
  const sessionShortcuts = useMemo(
    () => ({
      [runKeys]: handleRun,
      ...(isRts ? { "ctrl+s": () => { void handleSaveScript(); } } : {}),
      // Only the tab on screen is mounted, so this folds that tab's editor.
      ...(toggleEditorKeys ? { [toggleEditorKeys]: handleToggleEditorFocus } : {}),
      ...(compareKeys ? { [compareKeys]: handleJumpToCompare } : {}),
    }),
    [runKeys, handleRun, isRts, handleSaveScript, toggleEditorKeys, narrow, showEditor, setEditorFolded, compareKeys, handleJumpToCompare], // eslint-disable-line react-hooks/exhaustive-deps
  );
  useKeyboardShortcuts(sessionShortcuts);

  const handleOpenPalette = useCallback(() => {
    window.dispatchEvent(new CustomEvent("photondesk:open-palette"));
  }, []);

  // B8: Ctrl+Shift+Enter inside a guided expression field bubbles up here.
  useEffect(() => {
    const root = rootRef.current;
    if (!root) return;
    const handleEditorRun = () => { void handleRun(); };
    root.addEventListener(EDITOR_RUN_EVENT, handleEditorRun);
    return () => root.removeEventListener(EDITOR_RUN_EVENT, handleEditorRun);
  }, [handleRun]);

  useEffect(() => {
    const handleExternalRun = (event: Event) => {
      const detail = (event as CustomEvent<{ sessionId?: string }>).detail;
      if (detail?.sessionId !== sessionId) return;
      void handleRun();
    };
    window.addEventListener("photondesk:run-session", handleExternalRun as EventListener);
    return () => { window.removeEventListener("photondesk:run-session", handleExternalRun as EventListener); };
  }, [handleRun, sessionId]);

  useEffect(() => {
    const handler = (e: Event) => {
      // A dataset picked on the Data page goes to the session in front only.
      if (useSessionStore.getState().activeSessionId !== sessionId) return;
      if (sourceFormatRef.current === "rts") return; // a script names its own data
      const ds = (e as CustomEvent<{ dataSource?: string }>).detail?.dataSource;
      if (ds) handleFieldChange("dataSource", ds);
    };
    window.addEventListener("photondesk:set-data-source", handler as EventListener);
    return () => window.removeEventListener("photondesk:set-data-source", handler as EventListener);
  }, [handleFieldChange, sessionId]);

  // Listen for agent-triggered run completions scoped to this session.
  useEffect(() => {
    const handler = (e: Event) => {
      const detail = (e as CustomEvent<{ sessionId?: string; runId?: string }>).detail;
      if (detail?.sessionId !== sessionId || !detail.runId) return;
      const runId = detail.runId;
      // FF2: skip the run this tab dispatched from its own UI completion loop —
      // that loop already reconciled local state, so re-fetching here is
      // redundant. (Agent-triggered runs are not recorded, so they still apply.)
      if (uiDispatchedRunIdRef.current === runId) {
        uiDispatchedRunIdRef.current = null;
        return;
      }
      void (async () => {
        try {
          // Agent-triggered completion: a new run finished — invalidate stale
          // cache, then fetch (and cache) the fresh result.
          invalidateSessionRunCache(sessionId);
          const [runList, result] = await Promise.all([
            listRuns(sessionId),
            getRunCached(sessionId, runId),
          ]);
          setRuns(runList);
          setActiveRunId(runId);
          setActiveRunResult(result);
          setResultsViewReset((v) => v + 1);
          if (result.status === "completed") {
            const prevId = previousCompletedRunId(runList, runId);
            setRerunDiff(prevId ? { id: ++rerunDiffSeqRef.current, currentRunId: runId, previousRunId: prevId } : null);
          }
        } catch { /* ignore */ }
      })();
    };
    window.addEventListener("photondesk:run-completed", handler as EventListener);
    return () => window.removeEventListener("photondesk:run-completed", handler as EventListener);
  }, [sessionId]);

  const handleSelectRun = useCallback(
    async (runId: string) => {
      setActiveRunId(runId);
      activeRunIdRef.current = runId;
      // Selecting a run other than the rerun-diff's subject dismisses the inline
      // diff (it's only meaningful pinned to the run that just finished).
      setRerunDiff((prev) => (prev && prev.currentRunId === runId ? prev : null));
      try {
        // Re-selecting a previously opened run is served from the runId-keyed
        // cache (no second network fetch).
        const result = await getRunCached(sessionId, runId);
        // A later selection wins even when this fetch finishes after it.
        if (activeRunIdRef.current === runId) setActiveRunResult(result);
      } catch { /* ignore */ }
    },
    [sessionId],
  );

  // Open-at-run: a scoped select-run event (from Recent Runs / Sweep results
  // via AppShell) selects a SPECIFIC run in this session once the tab mounts.
  useEffect(() => {
    const handler = (e: Event) => {
      const detail = (e as CustomEvent<{ sessionId?: string; runId?: string }>).detail;
      if (detail?.sessionId !== sessionId || !detail.runId) return;
      void handleSelectRun(detail.runId);
    };
    window.addEventListener("photondesk:select-run", handler as EventListener);
    return () => window.removeEventListener("photondesk:select-run", handler as EventListener);
  }, [sessionId, handleSelectRun]);

  // A run note saved in the run header: the open run and the history strip follow.
  useEffect(() => {
    const handler = (e: Event) => {
      const { runId, notes } = (e as CustomEvent<RunNotesSaved>).detail;
      if (lastFinishedRef.current?.id === runId) lastFinishedRef.current = { ...lastFinishedRef.current, notes };
      setActiveRunResult((prev) => (prev?.id === runId ? { ...prev, notes } : prev));
      setRuns((prev) => prev.map((r) => (r.id === runId ? { ...r, notes } : r)));
    };
    window.addEventListener("photondesk:run-notes", handler);
    return () => window.removeEventListener("photondesk:run-notes", handler);
  }, []);

  // Reveal the Research/Optimize launcher when the scoped new-optimization event
  // targets this session (sidebar action / command palette). OptimizeCreator's
  // own listener then auto-expands its body.
  useEffect(() => {
    const handler = (e: Event) => {
      const detail = (e as CustomEvent<{ sessionId?: string; runMode?: OptimizeRunMode }>).detail;
      if (detail?.sessionId !== sessionId) return;
      setOptimizeVisible(true);
      setOptimizeRequest((r) => ({ signal: r.signal + 1, runMode: detail.runMode }));
    };
    window.addEventListener("photondesk:new-optimization", handler as EventListener);
    return () => window.removeEventListener("photondesk:new-optimization", handler as EventListener);
  }, [sessionId]);

  // Reopen a past version: show a run's script read-only in the editor.
  const viewRequest = useRunHistoryStore((s) => s.viewRequest);
  useEffect(() => {
    if (!viewRequest || viewRequest.sessionId !== sessionId) return;
    const request = useRunHistoryStore.getState().takeViewRequest(sessionId);
    if (!request) return;
    // Taking the request re-runs this effect, so the load is not tied to it.
    getRunSource(request.runId)
      .then((source) => {
        setViewing(source);
        showEditorNow();
        setNotice(null);
      })
      .catch(() => setNotice("Could not load that run's script."));
  }, [viewRequest, sessionId, showEditorNow]);

  // A past version was restored (here or from another view): reload the
  // portfolio. Pending debounced saves are dropped so they cannot overwrite it.
  useEffect(() => {
    const handler = (e: Event) => {
      const detail = (e as CustomEvent<{ sessionId?: string; runId?: string }>).detail;
      if (detail?.sessionId !== sessionId) return;
      for (const timer of [saveTimer, guidedIdleTimerRef]) {
        if (timer.current) clearTimeout(timer.current);
        timer.current = null;
      }
      ++guidedSaveVersionRef.current;
      dropUnsavedSource();
      setGuidedSaveState("idle");
      setValidationResult(null);
      setViewing(null);
      void getSession(sessionId)
        .then((session) => {
          applySession(session);
          const restored = runs.find((r) => r.id === detail.runId);
          setNotice(`Restored the version of run #${restored?.run_number ?? "?"}. Run it to compare.`);
        })
        .catch(() => setNotice("Restored; reload the portfolio to see it."));
    };
    window.addEventListener("photondesk:session-restored", handler as EventListener);
    return () => window.removeEventListener("photondesk:session-restored", handler as EventListener);
  }, [sessionId, applySession, dropUnsavedSource, runs]);

  const handleRestoreViewed = useCallback(async () => {
    setConfirmRestore(false);
    if (!viewing) return;
    try {
      await restoreVersion({ sessionId, runId: viewing.run_id });
    } catch {
      setNotice("Could not restore that version.");
    }
  }, [sessionId, viewing]);

  const latestCompletedRunId = useMemo(
    () => [...runs].reverse().find((r) => r.status === "completed")?.id ?? null,
    [runs],
  );

  // The shown RTS run's own script: when it differs from the editor text, a bar
  // says so and can show that version read-only.
  const shownRunId = isRts && resultsRun?.status === "completed" ? resultsRun.id : null;
  const [shownRunSource, setShownRunSource] = useState<RunSource | null>(null);
  useEffect(() => {
    setShownRunSource(null);
    if (!shownRunId) return;
    let live = true;
    getRunSource(shownRunId).then((source) => { if (live) setShownRunSource(source); }).catch(() => {});
    return () => { live = false; };
  }, [shownRunId]);
  const runUsedOtherVersion = !viewing && !!shownRunSource && shownRunSource.run_id === shownRunId
    && shownRunSource.source_kind !== "generated" && shownRunSource.source_text != null
    && shownRunSource.source_text.replace(/\r\n/g, "\n") !== sourceText.replace(/\r\n/g, "\n");

  const handleDeleteRun = useCallback(
    async (runId: string) => {
      invalidateRun(runId);
      setRuns((prev) => prev.filter((r) => r.id !== runId));
      if (activeRunId === runId) {
        setActiveRunId(null);
        setActiveRunResult(null);
      }
    },
    [activeRunId],
  );

  const handleRename = useCallback(
    async (newName: string) => {
      const name = newName.trim() || UNTITLED_SCRIPT;
      setSessionName(name);
      if (sourceFormatRef.current === "rts") {
        await updateSession(sessionId, { name }).catch(() => {});
        return;
      }
      const newConfig = { ...config, name };
      setConfig(newConfig);
      await updateSession(sessionId, {
        name,
        portfolio_config: newConfig as unknown as Record<string, unknown>,
      }).catch(() => {});
    },
    [config, sessionId],
  );

  const handleNotesChange = useCallback(
    (newNotes: string) => {
      setNotes(newNotes);
      updateSession(sessionId, { notes: newNotes }).catch(() => {});
    },
    [sessionId],
  );

  const effectiveSyncStatus =
    sourceSaveState === "saving" ? "saving" : sourceSyncStatus;
  const needsDataSource = !isRts && !configLoading && !config.data_source?.trim();
  const runDisabled = sourceSyncStatus === "invalid" || needsDataSource;

  const handleModeChange = useCallback(
    (newMode: EditorMode) => {
      setFormatSwitchBlocked(false);
      // Flush pending saves from the mode we're leaving
      if (newMode === "source") {
        // Leaving guided → flush guided config save
        if (saveTimer.current) {
          clearTimeout(saveTimer.current);
          saveTimer.current = null;
          void saveConfigNow(configRef.current);
        }
      } else {
        // Leaving source → flush source save
        void saveSourceNow().catch(() => {
          setValidationResult({
            valid: false,
            errors: [{ message: "Failed to save the latest source changes." }],
            warnings: [],
          });
        });
      }
      setMode(newMode);
    },
    [saveConfigNow, saveSourceNow],
  );

  // X1: guided/source toggle on the command/keyboard surface. AppShell focuses
  // the target session then dispatches this scoped event; we flip the mode.
  useEffect(() => {
    const handler = (e: Event) => {
      const detail = (e as CustomEvent<{ sessionId?: string }>).detail;
      if (detail?.sessionId !== sessionId) return;
      handleModeChange(mode === "guided" ? "source" : "guided");
    };
    window.addEventListener("photondesk:toggle-editor-mode", handler as EventListener);
    return () => window.removeEventListener("photondesk:toggle-editor-mode", handler as EventListener);
  }, [sessionId, mode, handleModeChange]);

  // The tick boxes beside the views of a Test (P&L breakdown, refused entries, best and worst point).
  const record = useMemo(() => isRts ? {
    on: { ...recordOptions, track_excursions: !!config.engine_options.track_excursions },
    set: (key: RecordKey, on: boolean) => {
      if (key === "track_excursions") handleRtsEngineOptionChange(key, on || undefined);
      else setRecordOptions((options) => ({ ...options, [key]: on }));
    },
    openDays: (reason: string, again: boolean) => { void handleRtsRun("rts_test", false, { open_holdout: reason, ...(again ? { reopen: true } : {}) }); },
    showFollow: (name: string) => { void handleRtsRun("rts_test", false, { follow: name }); },
    refresh: () => { listRuns(sessionId).then(setRuns).catch(() => {}); },
  } : null, [isRts, recordOptions, config.engine_options, handleRtsEngineOptionChange, handleRtsRun, sessionId]);

  // The reports start from a Test: the one shown, else the newest (only a Test has trades to count).
  const testRunId = resultsRun?.kind === "rts_test" && resultsRun.status === "completed" ? resultsRun.id
    : [...runs].reverse().find((r) => r.status === "completed" && r.trades != null)?.id;
  const openReport = async (view: "robustness" | "signal") => {
    if (!testRunId) return;
    setNarrowPick("results");
    if (testRunId !== resultsRun?.id) await handleSelectRun(testRunId);
    setOpenTab({ view });
  };

  // About the portfolio, in the Details of whichever run is shown.
  const details = (
    <>
      <RunHistoryStrip runs={runs} activeRunId={activeRunId} onSelectRun={handleSelectRun} />
      <div className="flex flex-wrap items-center gap-x-3">
        <SessionNotesField label="Portfolio notes" notes={notes} onChange={handleNotesChange} />
        {displayLogs.length > 0 && (
          <button type="button" onClick={() => setLogsExpanded((v) => !v)} className="text-slate-400 hover:text-slate-200 cursor-pointer">
            {logsExpanded ? "Hide Logs" : "Show Logs"}
          </button>
        )}
      </div>
      {/* X16: what the last rerun changed against the run before it */}
      {rerunDiff && (
        <div className="max-h-[30vh] overflow-y-auto">
          <RunRerunDiff
            key={rerunDiff.id}
            sessionId={sessionId}
            currentRunId={rerunDiff.currentRunId}
            previousRunId={rerunDiff.previousRunId}
            onClose={() => setRerunDiff(null)}
          />
        </div>
      )}
    </>
  );
  const title = (
    <EditableTitle
      value={sessionName}
      onSave={handleRename}
      placeholder={UNTITLED_SCRIPT}
      className="max-w-[240px] truncate text-sm font-semibold text-slate-200"
    />
  );
  const toggleLabel = narrow ? (showEditor ? "Show results" : "Show editor") : showEditor ? "Hide editor" : "Show editor";

  return (
    <div
      ref={rootRef}
      className="h-full flex flex-col bg-slate-950"
      onKeyDown={(e) => {
        // The Run key also works from the guided form fields (global shortcuts
        // skip inputs), so an edit is one keystroke from its result.
        const tag = (e.target as HTMLElement).tagName;
        if ((tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") && runKeys && comboFromEvent(e) === runKeys) {
          e.preventDefault();
          void handleRun();
          return;
        }
        // Ctrl+S saves the script now (never the browser's "Save page" box).
        // The RTS editor handles it itself and marks the event handled.
        if ((e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && e.key.toLowerCase() === "s" && !e.defaultPrevented) {
          e.preventDefault();
          if (sourceFormatRef.current === "rts") {
            void handleSaveScript();
          } else {
            void saveSourceNow()
              .then((flushed) => (saveTimer.current ? saveConfigNow(configRef.current) : flushed))
              .catch(() => setNotice("Could not save the script. Try again."));
          }
        }
      }}
    >
      {!isRts && <div className="px-3 pt-1">{title}</div>}
      <RemovedOptionsBanner sessionId={sessionId} config={config} onSave={saveConfigNow} />
      {validationResult && (
        <ValidationBanner
          errors={validationResult.errors}
          warnings={validationResult.warnings}
          onDismiss={() => setValidationResult(null)}
          onRevert={sourceSyncStatus === "invalid" ? handleRevert : undefined}
        />
      )}
      {isRts ? (
        <RtsToolbar
          originPath={originPath}
          saving={sourceSaveState === "saving"}
          running={running || !!runningId}
          onRun={(kind) => { void handleRtsRun(kind); }}
          title={title}
          onReport={testRunId ? (view) => { void openReport(view); } : null}
          // An included file can hold the section too.
          hasScan={/^\s*(Scan|Include)\s*:/im.test(sourceText)}
          hasSignal={/^\s*(SetupScore|EntrySetup|Include)\s*:/im.test(sourceText)}
          onToggleFocus={handleToggleEditorFocus}
          toggleLabel={toggleLabel}
          {...(originPath ? {
            fileSaveState: rtsFile.saveState,
            fileSaveError: rtsFile.saveError,
            encoding: rtsFile.encoding,
            onSave: () => { void handleSaveScript(); },
            runOnSave,
            onRunOnSaveChange: setRunOnSave,
            onHistory: () => setHistoryOpen(true),
          } : {})}
          engineOptions={config.engine_options}
          onEngineOptionChange={handleRtsEngineOptionChange}
          needsData={rtsNoSource}
          onSetData={openDefaultDataSetting}
          onTrade={originPath && liveTradingEnabled() ? () => { void openTrade(); } : undefined}
          tradeWaits={runs.some((r) => r.status === "completed") ? null : "Test the script first"}
        />
      ) : (
      <EditorToolbar
        mode={mode}
        onModeChange={handleModeChange}
        sourceFormat={sourceFormat}
        onSourceFormatChange={handleSourceFormatChange}
        sourceSyncStatus={
          mode === "source"
            ? effectiveSyncStatus
            : guidedSaveState === "saving"
              ? "saving"
              : guidedSaveState === "saved"
                ? "saved"
                : undefined
        }
        dataSource={config.data_source}
        startDate={config.start_date}
        endDate={config.end_date}
        benchmarkSource={config.benchmark_source ?? ""}
        initialCapital={config.initial_capital}
        engineOptions={config.engine_options}
        hasPythonStrategy={config.strategies.some((s) => s.strategy_type === "python")}
        onFieldChange={handleFieldChange}
        onEngineOptionChange={handleEngineOptionChange}
        onDataSourceChange={handleDataSourceChange}
        onRun={handleRun}
        onProbe={() => { void handleProbe(); }}
        probing={probing}
        onExportCode={() => { void handleExportCode(); }}
        exportingCode={exportingCode}
        onRevertToLastRun={
          mode === "guided" && configChangedSinceLastRun ? handleRevertToLastRun : undefined
        }
        running={running || !!runningId}
        runDisabled={runDisabled}
        needsDataSource={needsDataSource}
        onToggleReference={() => setReferenceVisible((v) => !v)}
        referenceVisible={referenceVisible}
        onToggleSweep={() => setSweepVisible((v) => !v)}
        sweepVisible={sweepVisible}
        onToggleOptimize={() => setOptimizeVisible((v) => !v)}
        optimizeVisible={optimizeVisible}
        onToggleFocus={handleToggleEditorFocus}
        toggleLabel={toggleLabel}
      />
      )}

      {isRts && originPath && tradeOpen && (
        <TradeDialog sessionId={sessionId} path={originPath} onClose={closeTrade} onFix={handleFix} onTest={() => { void handleRtsRun("rts_test"); }} />
      )}
      {isRts && originPath && (
        <ScriptHistoryDialog
          sessionId={sessionId}
          open={historyOpen}
          dirty={rtsFile.saveState === "unsaved"}
          onClose={() => setHistoryOpen(false)}
          onRestored={rtsFile.loadTheirs}
          onOpenRun={(runId) => { setHistoryOpen(false); void handleSelectRun(runId); }}
        />
      )}

      {isRts && originPath && (rtsFile.fileState === "changed" || rtsFile.fileState === "missing") && (
        <RtsDiskBar
          missing={rtsFile.fileState === "missing"}
          onKeepMine={() => { void handleSaveScript({ force: true }); }}
          onLoadTheirs={() => { void rtsFile.loadTheirs(); }}
          onCompare={rtsFile.compare}
        />
      )}

      {notice && (
        <div role="status" className="flex items-center gap-2 px-3 py-1 border-b border-slate-800 bg-slate-900/60 text-mini text-slate-300">
          <span className="flex-1">{notice}</span>
          <button type="button" onClick={() => setNotice(null)} aria-label="Dismiss" className="text-slate-500 hover:text-slate-300 cursor-pointer">×</button>
        </div>
      )}

      {reused && (
        <div role="status" data-testid="run-reused" className="flex items-center gap-2 px-3 py-1 border-b border-slate-800 bg-slate-900/60 text-mini text-slate-300">
          <span className="flex-1">
            Nothing changed since run #{reused.runNumber} (script, settings and data): showing it.
          </span>
          <button
            type="button"
            onClick={handleRunAgain}
            disabled={running || !!runningId}
            className="rounded border border-slate-600 px-2 py-0.5 text-slate-200 hover:bg-slate-800 cursor-pointer disabled:opacity-50"
          >
            Run again anyway
          </button>
          <button type="button" onClick={() => setReused(null)} aria-label="Dismiss" className="text-slate-500 hover:text-slate-300 cursor-pointer">×</button>
        </div>
      )}

      {runUsedOtherVersion && shownRunSource && (
        <div role="status" data-testid="run-used-other-version" className="flex flex-wrap items-center gap-2 px-3 py-1 border-b border-sky-900 bg-sky-950/40 text-mini text-sky-200">
          <span className="flex-1">Run #{shownRunSource.run_number} used a different version of this script than the editor shows.</span>
          <button type="button" onClick={() => { setViewing(shownRunSource); showEditorNow(); }} className="rounded border border-sky-700 px-2 py-0.5 hover:bg-sky-900/60 cursor-pointer">
            Show that version
          </button>
        </div>
      )}

      {viewing && (
        <div role="status" data-testid="viewing-version" className="flex flex-wrap items-center gap-2 px-3 py-1 border-b border-sky-900 bg-sky-950/40 text-mini text-sky-200">
          <span className="font-medium">
            Viewing the script of run #{viewing.run_number}{viewing.label ? ` · ${viewing.label}` : ""} (read-only)
          </span>
          {viewing.source_kind === "generated" && (
            <span className="text-sky-300/70" title="The editor text did not match the run's settings, or the run predates kept scripts.">written from the run's settings</span>
          )}
          <span className="flex-1" />
          <button type="button" onClick={() => setConfirmRestore(true)} className="rounded border border-sky-700 px-2 py-0.5 hover:bg-sky-900/60 cursor-pointer">
            Restore this version
          </button>
          {latestCompletedRunId && latestCompletedRunId !== viewing.run_id && (
            <button
              type="button"
              onClick={() => useRunHistoryStore.getState().openDiff(viewing.run_id, latestCompletedRunId)}
              className="rounded border border-sky-700 px-2 py-0.5 hover:bg-sky-900/60 cursor-pointer"
            >
              What changed since
            </button>
          )}
          <button type="button" onClick={() => setViewing(null)} className="rounded border border-slate-700 px-2 py-0.5 text-slate-300 hover:bg-slate-800 cursor-pointer">
            Back to current
          </button>
        </div>
      )}

      {/* X25: one-click signal-probe results (dismissible banner) */}
      {probeResult && (
        <ProbeResults result={probeResult} onClose={() => setProbeResult(null)} />
      )}

      {/* Format switch blocked message */}
      {formatSwitchBlocked && (
        <div className="px-3 py-1.5 bg-amber-900/30 border-b border-amber-800 text-mini text-amber-300">
          Fix the current draft or revert before switching formats.
        </div>
      )}

      {/* Run progress */}
      <RunProgressBar
        {...progress}
        logs={displayLogs}
        logsExpanded={logsExpanded}
        onToggleLogs={() => setLogsExpanded((v) => !v)}
        warnCount={warnCount}
        onCancel={runningId ? () => { void handleCancelRun(); } : undefined}
      />
      {logsExpanded && <RunLogConsole logs={displayLogs} truncated={logsTruncated} />}

      {/* Sweep creator (on-demand) */}
      {sweepVisible && (
        <div className="px-3 border-t border-slate-800">
          <SweepCreator
            sessionId={sessionId}
            config={config as unknown as Record<string, unknown>}
            initiallyExpanded
          />
        </div>
      )}

      {/* Research/Optimize launcher (on-demand). Kept mounted while visible so
          its scoped photondesk:new-optimization listener can auto-expand it. */}
      {optimizeVisible && (
        <div className="px-3 border-t border-slate-800">
          <OptimizeCreator
            sessionId={sessionId}
            config={config as unknown as Record<string, unknown>}
            initiallyExpanded
            openSignal={optimizeRequest.signal}
            requestedRunMode={optimizeRequest.runMode}
          />
        </div>
      )}

      {/* The editor on the left, the results on the right; one of them when there is no room for both. */}
      <div className="flex-1 min-h-0 flex">
        <ResizablePanel storageKey="photondesk:editor-width" defaultPercent={34} mode={!showEditor ? "hidden" : narrow ? "full" : "side"} label="Editor width">
          <div className="h-full flex flex-col">
            <div className="flex-1 min-h-0 overflow-hidden">
              {configLoading ? (
                <div className="h-full flex items-center justify-center text-tiny text-slate-500">
                  Loading session...
                </div>
              ) : viewing ? (
                viewing.source_format === "rts" ? (
                  <RtsSourceEditor key={`view-${viewing.run_id}`} value={viewing.source_text ?? ""} onChange={() => {}} readOnly />
                ) : viewing.source_format === "json" ? (
                  <RawJsonEditor key={`view-${viewing.run_id}`} value={viewing.source_text ?? ""} onChange={() => {}} readOnly />
                ) : (
                  <PtsSourceEditor key={`view-${viewing.run_id}`} value={viewing.source_text ?? ""} onChange={() => {}} diagnostics={[]} readOnly />
                )
              ) : isRts ? (
                <RtsSourceEditor
                  key="rts"
                  sessionId={sessionId}
                  value={sourceText}
                  onChange={handleSourceTextChange}
                  originPath={originPath}
                  onRun={handleRun}
                  onSave={() => { void handleSaveScript(); }}
                  onCheckResult={handleRtsCheck}
                  onOpenPalette={handleOpenPalette}
                  runKeys={runKeys}
                  paletteKeys={paletteKeys}
                />
              ) : mode === "guided" ? (
                <StrategyEditor
                  strategies={config.strategies}
                  onChange={handleStrategiesChange}
                  portfolioConfig={config}
                />
              ) : sourceFormat === "pts" ? (
                <PtsSourceEditor
                  value={sourceText}
                  onChange={handleSourceTextChange}
                  diagnostics={sourceDiagnostics}
                  onRun={handleRun}
                  onOpenPalette={handleOpenPalette}
                  runKeys={runKeys}
                  paletteKeys={paletteKeys}
                />
              ) : (
                <RawJsonEditor
                  value={sourceText}
                  onChange={handleSourceTextChange}
                  diagnostics={sourceDiagnostics}
                  onRun={handleRun}
                  onOpenPalette={handleOpenPalette}
                  runKeys={runKeys}
                  paletteKeys={paletteKeys}
                />
              )}
            </div>
            {mode === "source" && !isRts && (
              <details className="border-b border-slate-800 bg-slate-950 px-3 py-2">
                <summary className="cursor-pointer select-none text-tiny font-medium text-slate-300">
                  RealTest Audit
                </summary>
                <div className="mt-2 max-h-[75vh] overflow-y-auto">
                  <RealTestAuditPanel />
                </div>
              </details>
            )}

            {/* Revert button when source is invalid (only show if no validation banner already visible) */}
            {sourceSyncStatus === "invalid" && !validationResult && (
              <div className="px-3 py-1.5 bg-amber-950/50 border-b border-amber-800 flex items-center gap-2">
                <span className="text-mini text-amber-300">Source has errors — run is blocked.</span>
                <button
                  onClick={handleRevert}
                  className="px-2 py-0.5 text-mini font-medium rounded bg-amber-700 text-white hover:bg-amber-600 cursor-pointer"
                >
                  Revert to Last Runnable
                </button>
              </div>
            )}

            {/* Expression reference (X3: click-to-insert into the focused editor) */}
            <ExpressionReference
              visible={referenceVisible}
              onInsert={(text) => insertIntoFocusedEditor(text)}
            />
          </div>
        </ResizablePanel>
        {/* While a run is in progress the last finished results stay readable
            (dimmed) instead of being replaced by a spinner. */}
        <div className={showResults ? "flex-1 min-w-0 flex flex-col" : "hidden"}>
          <RecordContext.Provider value={record}>
            {resultsRun ? (
              <Suspense
                fallback={(
                  <div className="h-full flex items-center justify-center text-tiny text-slate-500">
                    Loading results…
                  </div>
                )}
              >
                {showingPrevious && (
                  <div role="status" className="flex-shrink-0 px-3 py-1 border-b border-slate-800 bg-indigo-950/40 text-mini text-indigo-200">
                    Run #{activeRunResult?.run_number} in progress · showing run #{resultsRun.run_number} until it finishes
                  </div>
                )}
                <div className={`flex-1 min-h-0 transition-opacity ${showingPrevious ? "opacity-60" : ""}`}>
                  {resultsRun.rts && resultsRun.kind !== "rts_test" ? (
                    <div className="h-full flex flex-col">
                      <RunHeader run={resultsRun} sessionName={sessionName} details={details} warnings={warnCount} />
                      <RtsTablesView run={resultsRun} />
                    </div>
                  ) : (
                  <ResultsPanel run={resultsRun} sessionId={sessionId} sessionName={sessionName} allRuns={runs} onDeleteRun={handleDeleteRun} viewResetSignal={resultsViewReset} openTab={openTab} details={details} warnings={warnCount} onProbe={() => { void handleProbe(); }} probing={probing} engineOptions={config.engine_options} />
                  )}
                </div>
              </Suspense>
            ) : (
              <>
                <div className="border-b border-slate-800 px-3 py-1 text-mini">{details}</div>
                <EmptyState
                  title="No results yet"
                  description={runHint(isRts)}
                />
              </>
            )}
          </RecordContext.Provider>
        </div>
      </div>
      <ConfirmDialog
        open={!!rtsFile.needsUtf8}
        title="Save as UTF-8?"
        message={`This file is Windows-1252 (ANSI), which cannot store ${(rtsFile.needsUtf8 ?? []).join(" ")}. Save the file as UTF-8? RealTest and PhotonTest both read UTF-8.`}
        confirmLabel="Save as UTF-8"
        onConfirm={() => { void handleSaveScript({ convertToUtf8: true }); }}
        onCancel={rtsFile.cancelUtf8}
      />
      <ConfirmDialog
        open={confirmRestore}
        title={`Restore run #${viewing?.run_number ?? ""}?`}
        message="The portfolio's script and settings become the ones this run used. Edits that were never run are replaced."
        confirmLabel="Restore"
        onConfirm={() => void handleRestoreViewed()}
        onCancel={() => setConfirmRestore(false)}
      />
    </div>
  );
}
