// frontend/src/components/results/OverviewTab.tsx
import { useEffect, useMemo, useState } from "react";
import { CandlestickChart, TrendingDown } from "lucide-react";
import { ScriptResults, StatsHistory } from "./RtsTablesView";
import AfterTax from "./AfterTax";
import EquityCurve from "./EquityCurve";
import { ExposureLine } from "./ExposureChart";
import MonthlyHeatmap from "./MonthlyHeatmap";
import SymbolBars from "./SymbolBars";
import TradeReturns from "./TradeReturns";
import FullStatsTable from "./FullStatsTable";
import DrawdownStatsTable from "./DrawdownStatsTable";
import RunReceipt from "./RunReceipt";
import ExecutionAssumptionPanel from "./ExecutionAssumptionPanel";
import RobustnessCard from "./RobustnessCard";
import { getExtendedMetrics } from "@/api/runs";
import { extendedMetricsToDisplay } from "@/utils/metricFormat";
import { runMetricStates, type BaselineRef } from "@/utils/runBaseline";
import { useFalls } from "@/hooks/useFalls";
import { useWindowMetrics } from "@/stores/periodStats";
import { primaryCurveKey, type ResultWindow } from "@/utils/resultPeriod";
import { earned } from "@/utils/returns";
import type { BenchmarkMetrics, ExtendedMetrics, MetricStates, RunResult } from "@/types/run";

interface Props {
  run: RunResult;
  /** The pinned baseline is drawn on the equity chart. */
  baseline?: BaselineRef | null;
  /** X14: click-to-open — a trade-marker click on the equity curve bubbles the
   *  trade's index here so the parent can open it (e.g. in the Trades tab). */
  onOpenTrade?: (tradeIndex: number) => void;
  /** A symbol bar opens that symbol's trades. */
  onSelectSymbol?: (symbol: string) => void;
  /** Exposure over time (a view of Periods). */
  onOpenExposure?: () => void;
  onOpenAnalysis?: () => void;
  onOpenOptimize?: () => void;
  /** An RTS script's sweeps (the Robustness tab), linked from the robustness card. */
  onOpenSweeps?: () => void;
  /** G3: the results period; the charts and tables show only its bars. */
  window?: ResultWindow | null;
  /** G3: a drag on the equity chart picks a range (null: the whole run). */
  onRangeChange?: (range: [string, string] | null) => void;
  /** The numbers of the benchmark picked for the shown period (null: none to
   *  show). Undefined: nothing was picked, the run's saved benchmark is used. */
  benchmarkMetrics?: BenchmarkMetrics | null;
}

/** The deepest falls that are shaded on the chart; the table lists more. */
const CHART_FALLS = 3;

const COLUMN = "flex min-w-0 flex-col gap-3";
/** One chart of a column; a chart with nothing to show leaves no empty box. */
const CARD = "min-w-0 rounded border border-slate-800 bg-slate-900/40 empty:hidden [&>section]:border-b-0";

const toggleClass = (on: boolean) =>
  `flex items-center gap-1 px-2 py-0.5 rounded text-mini cursor-pointer transition-colors ${
    on
      ? "bg-indigo-500/30 text-indigo-300 border border-indigo-500/50"
      : "bg-slate-800 text-slate-500 hover:text-slate-300 border border-slate-700"
  }`;

export default function OverviewTab({ run, baseline, onOpenTrade, onSelectSymbol, onOpenExposure, onOpenAnalysis, onOpenOptimize, onOpenSweeps, window: win, onRangeChange, benchmarkMetrics }: Props) {
  const [showFalls, setShowFalls] = useState(true);
  const [showTrades, setShowTrades] = useState(false);
  const hasTrades = run.trades && run.trades.length > 0;

  // X7: fetch the previously orphaned extended metrics (recovery factor, W/L
  // streaks) from /runs/{id}/extended-metrics and surface them alongside the
  // engine metrics. Only computed for a terminal/completed run; a failed fetch
  // simply leaves the base metrics untouched (no NaN, no broken table).
  const [extended, setExtended] = useState<ExtendedMetrics | null>(null);
  useEffect(() => {
    if (run.status !== "completed") {
      setExtended(null);
      return;
    }
    let cancelled = false;
    setExtended(null);
    void (async () => {
      try {
        const ext = await getExtendedMetrics(run.session_id, run.id);
        if (!cancelled) setExtended(ext);
      } catch {
        if (!cancelled) setExtended(null);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [run.status, run.session_id, run.id]);

  // Merge the mapped orphaned metrics into the run's metrics so the full stats
  // table renders them through the central registry.
  // extendedMetricsToDisplay only adds the genuinely orphaned keys, so engine
  // values (Sharpe, CAGR, Sortino, …) are never clobbered.
  const displayMetrics = useMemo(() => {
    if (!run.metrics) return run.metrics;
    const mapped = extendedMetricsToDisplay(extended);
    if (Object.keys(mapped).length === 0) return run.metrics;
    return { ...run.metrics, ...mapped };
  }, [run.metrics, extended]);

  const storedStates = useMemo((): MetricStates => runMetricStates(run), [run]);
  // G3: a part of the run shows the engine metrics recomputed for its bars.
  const request = win?.request ?? null;
  const stored = useMemo(() => ({ metrics: displayMetrics, metricStates: storedStates }), [displayMetrics, storedStates]);
  const period = useWindowMetrics(run.id, request, stored);
  const { stats: drawdownStats, falls, pick: pickFall } = useFalls(run.equity_series, win, onRangeChange);
  const chartFalls = useMemo(() => falls.slice(0, CHART_FALLS).filter((f) => !f.whole), [falls]);

  // Only a pinned baseline is drawn: the previous run alone would clutter every chart.
  const baselineCurve = useMemo(() => {
    if (!baseline?.pinned) return null;
    const series = baseline.run.equity_series;
    const key = series && primaryCurveKey(series.curves);
    if (!series || !key) return null;
    return {
      name: `Baseline #${baseline.run.run_number}`,
      dates: series.dates,
      values: series.curves[key],
      earned: earned(series, key),
    };
  }, [baseline]);

  const taxed = run.rts?.after_tax;
  const afterTaxLine = useMemo(() => taxed && { name: "After tax", dates: taxed.dates, values: taxed.equity, earned: taxed }, [taxed]);

  return (
    <div className="h-full overflow-y-auto">
      <ScriptResults run={run} />
      {/* Robustness checks only when some were computed. */}
      <RobustnessCard run={run} onOpenAnalysis={onOpenAnalysis} onOpenOptimize={onOpenOptimize} onOpenSweeps={onOpenSweeps} />
      {!run.equity_series ? (
        <div className="px-3 py-4 text-tiny text-slate-500" data-testid="no-equity">This run was saved without its equity curve, so there are no charts.</div>
      ) : (
      <>
      {run.rts?.follow && (
        <div className="px-3 pt-1 text-mini text-slate-300" role="note" data-testid="follow-lines">
          {run.rts.follow.lines.map((line) => <div key={line}>{line}</div>)}
        </div>
      )}
      <div className="relative" data-enlarge-root>
        <div className="absolute top-1 right-2 z-10 flex gap-1">
          {chartFalls.length > 0 && (
            <button
              onClick={() => setShowFalls((v) => !v)}
              aria-label="Toggle worst falls"
              aria-pressed={showFalls}
              title="Shade the worst falls on the charts, from peak to recovery. Click a shaded fall to see only its dates."
              className={toggleClass(showFalls)}
            >
              <TrendingDown size={11} aria-hidden="true" />
              Falls
            </button>
          )}
          {hasTrades && (
            <button
              onClick={() => setShowTrades((v) => !v)}
              aria-label="Toggle trade markers"
              aria-pressed={showTrades}
              title="Toggle trade markers on the equity curve"
              className={toggleClass(showTrades)}
            >
              <CandlestickChart size={11} aria-hidden="true" />
              Trades
            </button>
          )}
        </div>
        <EquityCurve
          script={run.session_id}
          equitySeries={run.equity_series}
          trades={run.trades ?? undefined}
          showTrades={showTrades}
          onSelectTrade={onOpenTrade}
          baseline={baselineCurve}
          afterTax={afterTaxLine}
          window={win}
          onRangeChange={onRangeChange}
          falls={showFalls ? chartFalls : undefined}
          onPickFall={pickFall}
          unseenFrom={run.rts?.follow?.unseen}
          simulatedUntil={run.rts?.data_used?.simulated?.until}
        />
      </div>
      {taxed && !request && <AfterTax taxed={taxed} simulatedUntil={run.rts?.data_used?.simulated?.until} />}
      <ExposureLine run={run} window={win} onOpen={onOpenExposure} />
      {/* Two columns when a column fits the whole monthly table; the editor can sit beside them.
          Each column stacks on its own: many years of months leave no hole beside them. */}
      <div className="@container px-3 py-2">
        <div className="grid grid-cols-1 items-start gap-3 @[84rem]:grid-cols-2" data-testid="overview-charts">
          <div className={COLUMN}>
            <div className={CARD}><MonthlyHeatmap equitySeries={run.equity_series} window={win} /></div>
            <div className={CARD}><TradeReturns trades={run.trades} window={win} /></div>
          </div>
          <div className={COLUMN}>
            <div className={CARD}><SymbolBars trades={run.trades} window={win} onSelectSymbol={onSelectSymbol} currency={run.rts?.currency} /></div>
          </div>
        </div>
      </div>
      </>
      )}
      <div className="border-t border-slate-800 pt-1">
        {!period.loading && !period.error && (
          <FullStatsTable
            metrics={period.metrics}
            metricStates={period.metricStates}
            // The saved benchmark's metrics are kept for the whole run only.
            benchmarkMetrics={benchmarkMetrics !== undefined ? benchmarkMetrics : request ? null : run.benchmark_metrics}
          />
        )}
      </div>
      {run.equity_series && (
        <div className="border-t border-slate-800 pt-1">
          <DrawdownStatsTable stats={drawdownStats} onPick={pickFall} />
        </div>
      )}
      <ExecutionAssumptionPanel run={run} />
      <StatsHistory run={run} />
      {run.receipt && <RunReceipt receipt={run.receipt} />}
    </div>
  );
}
