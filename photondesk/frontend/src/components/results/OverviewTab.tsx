// frontend/src/components/results/OverviewTab.tsx
import { useEffect, useMemo, useState } from "react";
import { CandlestickChart, TrendingDown } from "lucide-react";
import StatCards from "./StatCards";
import EquityCurve from "./EquityCurve";
import ExposureChart from "./ExposureChart";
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
import { baselineCaption, baselineTitle, runMetricStates, type BaselineRef } from "@/utils/runBaseline";
import { computeDrawdownStats, primaryCurve } from "@/utils/normalize";
import { useWindowMetrics } from "@/stores/periodStats";
import { day, type ResultWindow } from "@/utils/resultPeriod";
import type { BenchmarkMetrics, EquitySeries, ExtendedMetrics, MetricStates, RunResult } from "@/types/run";

interface Props {
  run: RunResult;
  /** G2: the run the stat cards compare with (pinned baseline, else the previous run). */
  baseline?: BaselineRef | null;
  /** X14: click-to-open — a trade-marker click on the equity curve bubbles the
   *  trade's index here so the parent can open it (e.g. in the Trades tab). */
  onOpenTrade?: (tradeIndex: number) => void;
  /** A symbol bar opens that symbol's trades. */
  onSelectSymbol?: (symbol: string) => void;
  onOpenAnalysis?: () => void;
  onOpenOptimize?: () => void;
  /** An RTS script's sweeps (the Robustness tab), linked from the robustness card. */
  onOpenSweeps?: () => void;
  /** G3: the results period; the cards, charts and tables show only its bars. */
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

/** The bars of a window, with the bar before it (its opening value) when there is one. */
function windowSeries(series: EquitySeries | null, win: ResultWindow | null | undefined): EquitySeries | null {
  if (!series || !win || win.full) return series;
  const from = Math.max(win.i0 - 1, 0);
  const curves = Object.fromEntries(Object.entries(series.curves).map(([k, v]) => [k, v.slice(from, win.i1 + 1)]));
  return { ...series, dates: series.dates.slice(from, win.i1 + 1), curves, drawdowns: undefined };
}

export default function OverviewTab({ run, baseline, onOpenTrade, onSelectSymbol, onOpenAnalysis, onOpenOptimize, onOpenSweeps, window: win, onRangeChange, benchmarkMetrics }: Props) {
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
  const drawdownStats = useMemo(
    () => (shownSeries ? computeDrawdownStats(shownSeries.dates, primaryCurve(shownSeries), undefined, win?.opening) : null),
    [shownSeries, win],
  );
  // The same falls as dates inside the shown period: a fall from the bar before
  // the period starts at the period's first bar.
  const falls = useMemo(() => {
    if (!shownSeries || !drawdownStats) return [];
    const { dates } = shownSeries;
    const first = win && !win.full && win.i0 > 0 ? 1 : 0;
    const last = dates.length - 1;
    return drawdownStats.episodes.map((ep, i) => {
      const from = Math.max(ep.peakIdx, first);
      const to = ep.recoveryIdx ?? last;
      return { number: i + 1, start: dates[from], end: dates[to], whole: from === first && to === last };
    });
  }, [shownSeries, drawdownStats, win]);
  const chartFalls = useMemo(() => falls.slice(0, CHART_FALLS).filter((f) => !f.whole), [falls]);
  const pickFall = useMemo(
    () => onRangeChange && falls.some((f) => !f.whole) ? (number: number) => {
      const fall = falls[number - 1];
      if (fall && !fall.whole) onRangeChange([day(fall.start), day(fall.end)]);
    } : undefined,
    [falls, onRangeChange],
  );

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
          benchmarkMetrics={benchmarkMetrics}
        />
      )}
      {/* The key numbers come first; robustness checks only when some were computed. */}
      <RobustnessCard run={run} onOpenAnalysis={onOpenAnalysis} onOpenOptimize={onOpenOptimize} onOpenSweeps={onOpenSweeps} />
      {!run.equity_series ? (
        <div className="px-3 py-4 text-tiny text-slate-500" data-testid="no-equity">This run was saved without its equity curve, so there are no charts.</div>
      ) : (
      <>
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
          equitySeries={run.equity_series}
          trades={run.trades ?? undefined}
          showTrades={showTrades}
          onSelectTrade={onOpenTrade}
          baseline={baselineCurve}
          window={win}
          onRangeChange={onRangeChange}
          falls={showFalls ? chartFalls : undefined}
          onPickFall={pickFall}
        />
      </div>
      {/* Two columns when a column fits the whole monthly table; the editor can sit beside them.
          Each column stacks on its own: many years of months leave no hole beside them. */}
      <div className="@container px-3 py-2">
        <div className="grid grid-cols-1 items-start gap-3 @[84rem]:grid-cols-2" data-testid="overview-charts">
          <div className={COLUMN}>
            <div className={CARD}><MonthlyHeatmap equitySeries={run.equity_series} window={win} /></div>
            <div className={CARD}><TradeReturns trades={run.trades} window={win} /></div>
          </div>
          <div className={COLUMN}>
            <div className={CARD}><ExposureChart key={run.id} run={run} window={win} /></div>
            <div className={CARD}><SymbolBars trades={run.trades} window={win} onSelectSymbol={onSelectSymbol} /></div>
          </div>
        </div>
      </div>
      </>
      )}
      <div className="border-t border-slate-800 pt-1">
        {!period.loading && !period.error && (
          <FullStatsTable
            metrics={period.metrics}
            metricStates={metricStates}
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
      {run.receipt && <RunReceipt receipt={run.receipt} />}
    </div>
  );
}
