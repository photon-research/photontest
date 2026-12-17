// frontend/src/components/results/OverviewTab.tsx
import { useEffect, useMemo, useState } from "react";
import { CandlestickChart } from "lucide-react";
import StatCards from "./StatCards";
import EquityCurve from "./EquityCurve";
import FullStatsTable from "./FullStatsTable";
import DrawdownStatsTable from "./DrawdownStatsTable";
import RunReceipt from "./RunReceipt";
import ExecutionAssumptionPanel from "./ExecutionAssumptionPanel";
import RobustnessCard from "./RobustnessCard";
import { getExtendedMetrics } from "@/api/runs";
import { extendedMetricsToDisplay } from "@/utils/metricFormat";
import { baselineCaption, baselineTitle, runMetricStates, type BaselineRef } from "@/utils/runBaseline";
import { primaryCurve } from "@/utils/normalize";
import { useWindowMetrics } from "@/stores/periodStats";
import type { ResultWindow } from "@/utils/resultPeriod";
import type { EquitySeries, ExtendedMetrics, MetricStates, RunResult } from "@/types/run";

interface Props {
  run: RunResult;
  /** G2: the run the stat cards compare with (pinned baseline, else the previous run). */
  baseline?: BaselineRef | null;
  /** X14: click-to-open — a trade-marker click on the equity curve bubbles the
   *  trade's index here so the parent can open it (e.g. in the Trades tab). */
  onOpenTrade?: (tradeIndex: number) => void;
  onOpenAnalysis?: () => void;
  onOpenOptimize?: () => void;
  /** An RTS script's sweeps (the Robustness tab), linked from the robustness card. */
  onOpenSweeps?: () => void;
  /** G3: the results period; the cards, charts and tables show only its bars. */
  window?: ResultWindow | null;
  /** G3: a drag on the equity chart picks a range (null: the whole run). */
  onRangeChange?: (range: [string, string] | null) => void;
}

/** The bars of a window, with the bar before it (its opening value) when there is one. */
function windowSeries(series: EquitySeries | null, win: ResultWindow | null | undefined): EquitySeries | null {
  if (!series || !win || win.full) return series;
  const from = Math.max(win.i0 - 1, 0);
  const curves = Object.fromEntries(Object.entries(series.curves).map(([k, v]) => [k, v.slice(from, win.i1 + 1)]));
  return { ...series, dates: series.dates.slice(from, win.i1 + 1), curves, drawdowns: undefined };
}

export default function OverviewTab({ run, baseline, onOpenTrade, onOpenAnalysis, onOpenOptimize, onOpenSweeps, window: win, onRangeChange }: Props) {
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

  // Merge the mapped orphaned metrics into the run's metrics so both the KPI
  // strip and the full stats table render them through the central registry.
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
  const baselineStored = useMemo(
    () => ({ metrics: baseline?.run.metrics ?? null, metricStates: baseline ? runMetricStates(baseline.run) : {} }),
    [baseline],
  );
  const basePeriod = useWindowMetrics(baseline?.run.id, request, baselineStored);
  const metricStates = period.metricStates;

  const cardsBaseline = useMemo(
    () => baseline && !basePeriod.loading
      ? {
          metrics: basePeriod.metrics,
          metricStates: basePeriod.metricStates,
          funding: request ? null : baseline.run.rts?.funding ?? null,
          caption: baselineCaption(baseline),
          title: baselineTitle(baseline),
        }
      : null,
    [baseline, basePeriod, request],
  );
  const shownSeries = useMemo(() => windowSeries(run.equity_series, win), [run.equity_series, win]);

  // Only a pinned baseline is drawn: the previous run alone would clutter every chart.
  const baselineCurve = useMemo(() => {
    if (!baseline?.pinned) return null;
    const series = baseline.run.equity_series;
    const values = series ? primaryCurve(series) : [];
    if (!series || values.length === 0) return null;
    return {
      name: `Baseline #${baseline.run.run_number}`,
      dates: series.dates,
      values,
    };
  }, [baseline]);

  return (
    <div className="h-full overflow-y-auto">
      {period.error ? (
        <div className="px-3 py-2 text-tiny text-red-400" role="alert">Could not compute the period statistics: {period.error}</div>
      ) : period.loading ? (
        <div className="px-3 py-3 text-tiny text-slate-500" data-testid="period-stats-loading">Computing statistics for {win?.label}…</div>
      ) : (
        <StatCards
          metrics={period.metrics}
          metricStates={metricStates}
          // Funding is totalled for the whole run only.
          funding={request ? undefined : run.rts?.funding}
          baseline={cardsBaseline}
        />
      )}
      {/* The key numbers come first; robustness checks only when some were computed. */}
      <RobustnessCard run={run} onOpenAnalysis={onOpenAnalysis} onOpenOptimize={onOpenOptimize} onOpenSweeps={onOpenSweeps} />
      <div className="relative">
        {hasTrades && (
          <button
            onClick={() => setShowTrades((v) => !v)}
            aria-label="Toggle trade markers"
            title="Toggle trade markers on the equity curve"
            className={`absolute top-1 right-2 z-10 flex items-center gap-1 px-2 py-0.5 rounded text-mini cursor-pointer transition-colors ${
              showTrades
                ? "bg-indigo-500/30 text-indigo-300 border border-indigo-500/50"
                : "bg-slate-800 text-slate-500 hover:text-slate-300 border border-slate-700"
            }`}
          >
            <CandlestickChart size={11} aria-hidden="true" />
            Trades
          </button>
        )}
        <EquityCurve
          equitySeries={run.equity_series}
          trades={run.trades ?? undefined}
          showTrades={showTrades}
          onSelectTrade={onOpenTrade}
          baseline={baselineCurve}
          window={win}
          onRangeChange={onRangeChange}
        />
      </div>
      <div className="border-t border-slate-800 pt-1">
        {!period.loading && !period.error && (
          <FullStatsTable
            metrics={period.metrics}
            metricStates={metricStates}
            // The benchmark's metrics are kept for the whole run only.
            benchmarkMetrics={request ? null : run.benchmark_metrics}
          />
        )}
      </div>
      <div className="border-t border-slate-800 pt-1">
        <DrawdownStatsTable equitySeries={shownSeries} />
      </div>
      <ExecutionAssumptionPanel run={run} />
      {run.receipt && <RunReceipt receipt={run.receipt} />}
    </div>
  );
}
