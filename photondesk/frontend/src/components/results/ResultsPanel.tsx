import { useEffect, useMemo, useRef, useState } from "react";
import OverviewTab from "./OverviewTab";
import RunHeader from "./RunHeader";
import RunIdentity from "./RunIdentity";
import RunsCompareTab from "./RunsCompareTab";
import TradesTab from "./TradesTab";
import StrategiesTab from "./StrategiesTab";
import MonthlyTab from "./MonthlyTab";
import PeriodBar from "./PeriodBar";
import BenchmarkPicker from "./BenchmarkPicker";
import PeriodsTab from "./PeriodsTab";
import RollingTab from "./RollingTab";
import CorrelationTab from "./CorrelationTab";
import SymbolsTab from "./SymbolsTab";
import ExposureTab from "./ExposureTab";
import AnalysisTab from "./AnalysisTab";
import JournalTab from "./JournalTab";
import RebalanceTab from "./RebalanceTab";
import RunGuidance from "./RunGuidance";
import RobustnessTab from "./robustness/RobustnessTab";
import AloneTab from "./alone/AloneTab";
import BreakdownTab from "./BreakdownTab";
import { PORTFOLIO_VIEW, viewFromUrl, viewToUrl, type BreakdownView } from "@/utils/pnlBreakdown";
import TabBar, { tabId, tabPanelId } from "@/components/common/TabBar";
import { Spinner, EmptyState } from "@/components/common/Loading";
import type { RunResult, RunSummary } from "@/types/run";
import { downloadCsv } from "@/utils/csv";
import { downloadXlsx } from "@/utils/xlsx";
import { loadMetricRegistry, metricMeta } from "@/utils/metricRegistry";
import { normalizeDisplayMetrics } from "@/utils/metricFormat";
import { downloadReport, printReport } from "@/utils/report";
import { downloadTextFile } from "@/utils/download";
import { runHint } from "@/utils/runKeys";
import MenuButton from "@/components/common/MenuButton";
import ShareDialog from "./ShareDialog";
import { exportRunCode } from "@/api/runs";
import { getRunCached } from "@/stores/runCache";
import { useShownRun } from "@/hooks/useShownRun";
import { useRunHistoryStore } from "@/stores/runHistoryStore";
import { baselineRunId, useResultsViewStore } from "@/stores/resultsViewStore";
import { RESULTS_VIEW_EVENT } from "@/stores/agentFollowStore";
import { writeUrlView } from "@/utils/urlView";
import { ALL_PERIOD, periodFromUrl, periodToUrl, resolveWindow, type ResultPeriod } from "@/utils/resultPeriod";

// The RealTest reconciliation viewer is its own tool now (command palette), not a run tab.
const TABS = [
  "Overview", "Runs", "Trades", "Symbols", "Strategies", "Breakdown", "Periods", "Monthly", "Rolling", "Correlation", "Exposure",
  "Rebalance", "Analysis", "Journal", "Robustness", "Alone",
] as const;
type ResultTab = (typeof TABS)[number];

/** Tabs about the RTS script itself (sweeps of its numbers, its parts alone). */
const RTS_TABS: ReadonlySet<ResultTab> = new Set(["Robustness", "Alone"]);
/** "Alone" is a short id (links, element ids); the tab reads in full. */
const tabLabel = (t: ResultTab) => (t === "Alone" ? <span className="whitespace-nowrap">Alone and missed</span> : t);

/** The tabs of a run: script tabs only for an RTS script, Rebalance only when the run has target positions. */
function visibleTabs(scriptTabs: boolean, hasTarget: boolean): ResultTab[] {
  return TABS.filter((t) => (scriptTabs || !RTS_TABS.has(t)) && (hasTarget || t !== "Rebalance"));
}

/** Tabs that show the results period (G3); the others show the whole run or are not about one run. */
const PERIOD_TABS: ReadonlySet<ResultTab> = new Set(["Overview", "Trades", "Symbols", "Strategies", "Breakdown", "Periods", "Monthly", "Rolling", "Correlation", "Exposure"]);

/** Tabs that compare with the benchmark picked after the run. */
const BENCHMARK_TABS: ReadonlySet<ResultTab> = new Set(["Overview", "Monthly"]);

/** Old links name tabs that were merged (G4): Charts became Monthly and Rolling. */
const TAB_ALIASES: Record<string, ResultTab> = { charts: "Monthly" };

/** A tab named in a link ("trades") as the tab bar's own name ("Trades"). */
function tabFromUrl(value: string | null): ResultTab | null {
  const v = value?.toLowerCase() ?? "";
  return TABS.find((t) => t.toLowerCase() === v) ?? TAB_ALIASES[v] ?? null;
}

interface Props {
  run: RunResult | null;
  sessionId?: string;
  /** Portfolio name, for run labels in the Runs workbench. */
  sessionName?: string;
  allRuns?: RunSummary[];
  onDeleteRun?: (runId: string) => void;
  /** When this value changes, the panel resets to the Overview tab. */
  viewResetSignal?: number;
  /** When this value changes (the C key), the panel opens the Runs workbench with the newest run focused. */
  compareSignal?: number;
  /** X25: one-click signal probe (passed through to RunGuidance). */
  onProbe?: () => void;
  probing?: boolean;
  engineOptions?: Record<string, unknown>;
}

export default function ResultsPanel({ run, sessionId, sessionName, allRuns, onDeleteRun, viewResetSignal, compareSignal, onProbe, probing, engineOptions }: Props) {
  const [activeTab, setActiveTab] = useState<ResultTab>("Overview");
  const [strategyFilter, setStrategyFilter] = useState("");
  // X13: single-strategy StrategiesTab pivots to a per-symbol breakdown; a row
  // click pre-fills the Trades-tab symbol filter (and switches to that tab).
  const [symbolFilter, setSymbolFilter] = useState("");
  // X14: click-to-open — an Overview equity-curve marker click opens that trade
  // (original index into run.trades) in the Trades tab.
  const [openTradeIndex, setOpenTradeIndex] = useState<number | null>(null);
  // G2: the run the stat cards compare with: the pinned baseline, else the
  // previous completed run (X9). The baseline is drawn on the equity chart.
  const [compareRun, setCompareRun] = useState<RunResult | null>(null);
  const [pinError, setPinError] = useState<string | null>(null);
  // L13: in-flight guard for the "Export Code" action.
  const [exportingCode, setExportingCode] = useState(false);
  const [sharing, setSharing] = useState(false);
  // G3: one period for every tab; kept when switching runs (a range outside a
  // run's dates shows that whole run).
  const [period, setPeriod] = useState<ResultPeriod>(ALL_PERIOD);
  // G4: the Breakdown view (Portfolio → Long / Short / StatsGroup → Strategy).
  const [breakdownView, setBreakdownView] = useState<BreakdownView>(PORTFOLIO_VIEW);

  // The run whose tab a link or an agent named: a run-completed reset to
  // Overview arriving later must not undo that choice.
  const namedTabRunRef = useRef<string | null>(null);
  useEffect(() => {
    if (viewResetSignal === undefined) return;
    if (run && namedTabRunRef.current === run.id) return;
    setActiveTab("Overview");
    setOpenTradeIndex(null);
  }, [viewResetSignal]); // eslint-disable-line react-hooks/exhaustive-deps

  // The newest completed run's row is focused when the C key opens the workbench.
  const [focusSignal, setFocusSignal] = useState(0);
  useEffect(() => {
    if (!compareSignal) return;
    setActiveTab("Runs");
    setFocusSignal((v) => v + 1);
  }, [compareSignal]);
  const newestRunId = useMemo(
    () => [...(allRuns ?? [])].filter((r) => r.status === "completed").sort((a, b) => b.run_number - a.run_number)[0]?.id ?? null,
    [allRuns],
  );

  // X9: the completed run immediately preceding the active one (highest
  // run_number < active). Failed/cancelled/running runs are skipped — only
  // completed runs have a comparable metric set.
  const prevRunId = useMemo(() => {
    if (!sessionId || !allRuns || run?.run_number === undefined) return null;
    const earlier = allRuns
      .filter((r) => r.status === "completed" && r.run_number < run.run_number)
      .sort((a, b) => b.run_number - a.run_number);
    return earlier[0]?.id ?? null;
  }, [sessionId, allRuns, run?.run_number]);
  const pinnedId = useResultsViewStore((s) => baselineRunId(s, sessionId, allRuns));
  const isBaseline = !!run && pinnedId === run.id;
  // Viewing the baseline itself compares with nothing.
  const compareId = isBaseline ? null : pinnedId ?? prevRunId;

  // Served from runCache (completed results are immutable).
  useEffect(() => {
    if (!sessionId || !compareId) {
      setCompareRun(null);
      return;
    }
    let cancelled = false;
    setCompareRun(null);
    void (async () => {
      try {
        const loaded = await getRunCached(sessionId, compareId);
        if (!cancelled) setCompareRun(loaded);
      } catch {
        if (!cancelled) setCompareRun(null);
      }
    })();
    return () => { cancelled = true; };
  }, [sessionId, compareId]);

  const baseline = useMemo(
    () => (compareRun && compareRun.id === compareId ? { run: compareRun, pinned: compareId === pinnedId } : null),
    [compareRun, compareId, pinnedId],
  );

  const handlePin = (pin: boolean) => {
    if (!run || !sessionId) return;
    setPinError(null);
    useResultsViewStore.getState().setBaseline(sessionId, pin ? run.id : null).catch(() => setPinError(pin ? "Could not pin this run as the baseline." : "Could not unpin the baseline."));
  };

  // G5: a link's tab and period apply once its run is on screen (also when an agent asks again, 5.2).
  useEffect(() => {
    if (!run) return;
    const apply = () => {
      const linked = useResultsViewStore.getState().takePendingView(run.id);
      if (!linked) return;
      const tab = tabFromUrl(linked.tab);
      if (tab) {
        setActiveTab(tab);
        namedTabRunRef.current = run.id;
      }
      if (linked.period) setPeriod(periodFromUrl(linked.period));
      if (linked.view) setBreakdownView(viewFromUrl(linked.view));
    };
    apply();
    window.addEventListener(RESULTS_VIEW_EVENT, apply);
    return () => window.removeEventListener(RESULTS_VIEW_EVENT, apply);
  }, [run?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const initialCapital = run?.metrics?.["Initial Capital"];
  const win = useMemo(
    () => resolveWindow(period, run?.equity_series, initialCapital),
    [period, run?.equity_series, initialCapital],
  );
  const handleRange = (range: [string, string] | null) =>
    setPeriod(range ? { kind: "custom", start: range[0], end: range[1] } : ALL_PERIOD);

  // Authored RTS runs have no portfolio config: no Probe or Export Code.
  const isRts = !!run?.kind?.startsWith("rts_");
  const scriptTabs = isRts && !!sessionId;
  const tabs = visibleTabs(scriptTabs, !!run?.target);
  const tab: ResultTab = tabs.includes(activeTab) ? activeTab : "Overview";

  const { shown, benchmarkMetrics, picker } = useShownRun(run, win, BENCHMARK_TABS.has(tab));

  // G5: the address bar names the run, tab and baseline of the results on
  // screen. Only a visible panel writes it (portfolio tabs stay mounted).
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [onScreen, setOnScreen] = useState(true);
  useEffect(() => {
    const node = rootRef.current;
    if (!node || typeof IntersectionObserver === "undefined") return;
    const observer = new IntersectionObserver((entries) => setOnScreen(entries.some((e) => e.isIntersecting)));
    observer.observe(node);
    return () => observer.disconnect();
  }, [run?.status]);
  const viewRunId = run?.status === "completed" ? run.id : null;
  useEffect(() => {
    if (!viewRunId || !onScreen || !run) return;
    writeUrlView({
      session: run.session_id, run: viewRunId, tab: activeTab.toLowerCase(), baseline: pinnedId,
      period: win ? periodToUrl(win.period) : null,
      view: viewToUrl(breakdownView),
    });
  }, [viewRunId, activeTab, pinnedId, onScreen, win, breakdownView]); // eslint-disable-line react-hooks/exhaustive-deps

  const handleSelectStrategy = (name: string) => {
    setStrategyFilter(name);
    setSymbolFilter("");
    setOpenTradeIndex(null);
    setActiveTab("Trades");
  };

  // A Symbols-tab row click filters Trades to that symbol (clearing any
  // strategy filter so the symbol filter applies cleanly).
  const handleSelectSymbol = (symbol: string) => {
    setSymbolFilter(symbol);
    setStrategyFilter("");
    setOpenTradeIndex(null);
    setActiveTab("Trades");
  };

  // X14: a trade-marker click on the Overview equity curve opens that exact trade
  // in the Trades tab. Clear the strategy/symbol filters here so the addressed
  // trade is reachable, and hand its original index to TradesTab.
  const handleOpenTrade = (tradeIndex: number) => {
    setStrategyFilter("");
    setSymbolFilter("");
    setOpenTradeIndex(tradeIndex);
    setActiveTab("Trades");
  };

  const handleOpenOptimize = () => {
    if (!run) return;
    if (run.optimization_id) {
      window.dispatchEvent(new CustomEvent("photondesk:open-optimize", {
        detail: { sessionId: run.session_id, optimizationId: run.optimization_id },
      }));
      return;
    }
    window.dispatchEvent(new CustomEvent("photondesk:new-optimization", {
      detail: { sessionId: run.session_id },
    }));
  };

  const handleExportReport = () => {
    if (!run) return;
    void downloadReport(run, sessionName ?? `Portfolio ${run.session_id.slice(0, 6)}`);
  };

  const handlePrintReport = () => {
    if (!run) return;
    void printReport(run, sessionName ?? `Portfolio ${run.session_id.slice(0, 6)}`);
  };

  const handleExportMetrics = () => {
    if (!run?.metrics) return;
    const headers = ["Metric", "Value"];
    const display = normalizeDisplayMetrics(run.metrics);
    const rows = Object.entries(display).map(([k, v]) => [
      k,
      typeof v === "number" ? String(v) : String(v ?? ""),
    ]);
    downloadCsv(`metrics-run-${run.run_number}.csv`, headers, rows);
  };

  // All engine metrics in registry order, with the values Overview shows
  // (legacy MAR/Calmar rescaled by normalizeDisplayMetrics).
  const handleExportMetricsXlsx = async () => {
    if (!run?.metrics) return;
    const registry = await loadMetricRegistry();
    const metrics = run.metrics;
    const display = normalizeDisplayMetrics(metrics);
    const known = registry.metrics.map((m) => m.key).filter((k) => k in metrics);
    const extra = Object.keys(metrics).filter((k) => !registry.byKey.has(k)).sort();
    const rows = [...known, ...extra].map((key) => {
      const meta = metricMeta(registry, key);
      const value = display[key] ?? null;
      return [meta.group, meta.label, key, value, value === null ? "—" : meta.format(value)];
    });
    downloadXlsx(`metrics-run-${run.run_number}.xlsx`, [{
      name: "Metrics",
      columns: [{ header: "Group" }, { header: "Metric" }, { header: "Key" }, { header: "Value" }, { header: "Shown as" }],
      rows,
    }]);
  };

  // L13: export this run's frozen config as a runnable standalone .py script and
  // trigger a download. Uses the run's session/run id so the export reproduces
  // exactly what this historical run executed.
  const handleExportCode = async () => {
    if (!run || exportingCode) return;
    setExportingCode(true);
    try {
      const { filename, code } = await exportRunCode(run.session_id, run.id);
      downloadTextFile(filename, code, "text/x-python;charset=utf-8;");
    } catch {
      // Best-effort: a failed export shouldn't break the results view.
    } finally {
      setExportingCode(false);
    }
  };

  if (!run || !shown) {
    return <EmptyState title="No results yet" description={runHint()} />;
  }

  if (run.status === "running" || run.status === "pending") {
    return (
      <div className="h-full flex items-center justify-center">
        <Spinner label="Running backtest..." />
      </div>
    );
  }

  if (run.status === "failed") {
    return (
      <RunGuidance
        kind="failed"
        logs={run.logs}
        errorMessage={run.error_message}
        onProbe={isRts ? undefined : onProbe}
        probing={probing}
        rtsRunId={isRts ? run.id : undefined}
      />
    );
  }

  if (run.status === "cancelled" || run.status === "orphaned") {
    return (
      <div className="h-full flex items-center justify-center p-6 text-center" role="status">
        <div>
          <div className="text-slate-300 font-medium">
            {run.status === "cancelled" ? "Run cancelled" : "Run interrupted by restart"}
          </div>
          <div className="mt-1 text-tiny text-slate-500">
            Partial outputs were not published as a completed financial result.
          </div>
        </div>
      </div>
    );
  }

  // Only flag the "0 trades" case for a genuinely completed run — a cancelled
  // run also has no trades but isn't a strategy/expression problem.
  const targetFillCount = run.target?.metrics?.fill_count ?? run.target?.fills?.length ?? 0;
  const targetEpisodeCount = run.target?.trade_episodes?.length ?? 0;
  const hasTargetActivity = targetFillCount > 0 || targetEpisodeCount > 0;
  // A target book has no entry condition, so the 0-trades guidance never fits
  // it. Runs saved before target fills reached the result have no record.
  const config = run.portfolio_config as
    { strategies?: { position_mode?: string }[]; optimization_result_kind?: string } | null | undefined;
  const strategies = config?.strategies;
  const isTargetBook = Array.isArray(strategies) && strategies.some((s) => s?.position_mode === "target");
  const targetNotRecorded = run.status === "completed" && isTargetBook && !run.target;
  const noTrades = run.status === "completed"
    && (!run.trades || run.trades.length === 0)
    && !hasTargetActivity
    && !isTargetBook
    // An optimizer trial keeps its numbers only, so its missing trades say nothing.
    && config?.optimization_result_kind !== "config_only";

  return (
    <div className="h-full flex flex-col" ref={rootRef}>
      {sharing && (
        <ShareDialog sessionId={run.session_id} runId={run.id} canShareScript={isRts} onClose={() => setSharing(false)} />
      )}
      <RunHeader
        run={run}
        sessionName={sessionName}
        baseline={baseline}
        isBaseline={isBaseline}
        onPin={() => handlePin(true)}
        onUnpin={() => handlePin(false)}
        pinError={pinError}
      />
      <RunIdentity run={run} />
      {/* Tab bar */}
      <div className="flex items-center gap-0 border-b border-slate-800 bg-slate-950 flex-shrink-0">
        <TabBar tabs={tabs} label={tabLabel} value={tab} onChange={setActiveTab} ariaLabel="Run results" idPrefix={`results-${run.id}`} className="flex-1" />
        {/* Script and Export keep their room; the tabs scroll when they do not fit. */}
        <div className="flex flex-shrink-0 items-center gap-2 whitespace-nowrap pl-2 pr-2" data-testid="results-export-buttons">
          <button
            type="button"
            onClick={() => useRunHistoryStore.getState().viewSource({ sessionId: run.session_id, runId: run.id }, sessionName)}
            className="text-mini text-slate-500 hover:text-slate-300 cursor-pointer"
            title="Show the script this run used, in the editor"
          >
            Script
          </button>
          {run.status === "completed" && run.equity_series && (
            <button
              type="button"
              onClick={() => setSharing(true)}
              className="text-mini px-2 py-0.5 rounded bg-indigo-500/20 text-indigo-200 hover:bg-indigo-500/30 cursor-pointer"
              title="Share this run by link: shows what goes out before anything is uploaded"
              data-testid="results-share"
            >
              Share
            </button>
          )}
          <MenuButton
            label="Export"
            title="Export this run"
            testId="results-export-menu"
            className="text-mini text-slate-500 hover:text-slate-300 cursor-pointer"
            items={[
              { label: "HTML report", title: "Export HTML report", onSelect: handleExportReport },
              { label: "PDF (print)", title: "Print / Save as PDF", onSelect: handlePrintReport },
              ...(run.metrics ? [
                { label: "Metrics CSV", title: "Export metrics CSV", onSelect: handleExportMetrics },
                { label: "Metrics XLSX", title: "Export all metrics as an Excel workbook", onSelect: () => void handleExportMetricsXlsx() },
              ] : []),
              ...(!isRts ? [{
                label: exportingCode ? "Exporting..." : "Python code",
                title: "Export a runnable standalone Python script reproducing this run",
                disabled: exportingCode,
                onSelect: () => void handleExportCode(),
              }] : []),
            ]}
          />
        </div>
      </div>
      {PERIOD_TABS.has(tab) && run.equity_series && (
        <PeriodBar period={win?.period ?? period} window={win} dates={run.equity_series.dates} onChange={setPeriod}>
          {picker && <BenchmarkPicker {...picker} />}
        </PeriodBar>
      )}
      {/* 0-trades guidance: the run completed but the entry condition never
          matched, so the result tables are empty. Surface actionable guidance
          (incl. any engine warnings) without hiding the charts/tabs. */}
      {noTrades && (
        <div className="flex-shrink-0 border-b border-slate-800">
          <RunGuidance
            kind="empty"
            logs={run.logs}
            entrySignalMatches={run.entry_signal_matches}
            onProbe={isRts ? undefined : onProbe}
            probing={probing}
            rtsRunId={isRts ? run.id : undefined}
          />
        </div>
      )}
      {run.status === "completed" && hasTargetActivity && (
        <div
          className="flex-shrink-0 border-b border-slate-800 px-4 py-2 text-center text-tiny text-slate-400"
          role="status"
        >
          Target activity: {targetFillCount} fills · {targetEpisodeCount} position {targetEpisodeCount === 1 ? "episode" : "episodes"}; {run.trades?.length ?? 0} closed trades.
        </div>
      )}
      {targetNotRecorded && (
        <div
          className="flex-shrink-0 border-b border-slate-800 px-4 py-2 text-center text-tiny text-slate-400"
          role="status"
        >
          Target-position run saved without its fills; run it again to see fills and position episodes.
        </div>
      )}
      {/* Tab content */}
      <div
        className="flex-1 min-h-0"
        role="tabpanel"
        id={tabPanelId(`results-${run.id}`)}
        aria-labelledby={tabId(`results-${run.id}`, tab)}
      >
        {tab === "Overview" && (
          <OverviewTab
            run={shown}
            benchmarkMetrics={benchmarkMetrics}
            baseline={baseline}
            onOpenTrade={handleOpenTrade}
            onSelectSymbol={handleSelectSymbol}
            onOpenAnalysis={() => setActiveTab("Analysis")}
            onOpenOptimize={handleOpenOptimize}
            onOpenSweeps={scriptTabs ? () => setActiveTab("Robustness") : undefined}
            window={win}
            onRangeChange={handleRange}
          />
        )}
        {tab === "Runs" && sessionId && allRuns && (
          <RunsCompareTab sessionId={sessionId} sessionName={sessionName} runs={allRuns} onDeleteRun={onDeleteRun} focusRunId={newestRunId} focusSignal={focusSignal} />
        )}
        {tab === "Trades" && (
          <TradesTab
            trades={run.trades}
            sessionId={run.session_id}
            runId={run.id}
            equityDates={run.equity_series?.dates}
            sessionLabels={run.equity_series?.session_labels}
            strategyFilter={strategyFilter}
            symbolFilter={symbolFilter}
            openTradeIndex={openTradeIndex}
            window={win}
          />
        )}
        {tab === "Symbols" && (
          <SymbolsTab trades={run.trades} window={win} onSelectSymbol={handleSelectSymbol} />
        )}
        {tab === "Rebalance" && <RebalanceTab target={run.target} />}
        {tab === "Strategies" && (
          <StrategiesTab
            run={run}
            onSelectStrategy={handleSelectStrategy}
            window={win}
          />
        )}
        {tab === "Breakdown" && <BreakdownTab run={run} window={win} view={breakdownView} onViewChange={setBreakdownView} />}
        {tab === "Periods" && <PeriodsTab run={run} period={win?.period ?? period} onPick={setPeriod} />}
        {tab === "Monthly" && <MonthlyTab equitySeries={shown.equity_series} trades={run.trades} window={win} />}
        {tab === "Rolling" && <RollingTab equitySeries={run.equity_series} trades={run.trades} window={win} />}
        {tab === "Correlation" && <CorrelationTab run={run} window={win} />}
        {tab === "Exposure" && <ExposureTab key={run.id} run={run} window={win} />}
        {tab === "Analysis" && (
          <AnalysisTab run={run} />
        )}
        {tab === "Robustness" && sessionId && (
          <RobustnessTab run={run} sessionId={sessionId} engineOptions={engineOptions} runIsVariant={!!allRuns?.find((r) => r.id === run.id)?.sweep_id} />
        )}
        {tab === "Alone" && sessionId && <AloneTab run={run} sessionId={sessionId} engineOptions={engineOptions} />}
        {tab === "Journal" && (
          <JournalTab
            sessionId={run.session_id}
            runId={run.id}
          />
        )}
      </div>
    </div>
  );
}
