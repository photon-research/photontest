// The key numbers of a run in one strip: each value, its change against the baseline run, and the benchmark's
// value below. Names, rounding and descriptions come from the metric registry, so they read as everywhere else.

import { useMemo } from "react";
import MetricHelp from "@/components/common/MetricHelp";
import OldResult from "./OldResult";
import { BENCHMARK_METRIC_KEYS, benchmarkComparison, benchmarkName, finiteOrNull } from "@/utils/benchmarkStats";
import { metricDelta, money, normalizeDisplayMetrics } from "@/utils/metricFormat";
import { FALLBACK_REGISTRY, metricMeta, useMetricRegistry } from "@/utils/metricRegistry";
import { primaryCurve } from "@/utils/normalize";
import { baselineCaption, baselineTitle, runMetricStates, type BaselineRef } from "@/utils/runBaseline";
import type { ResultWindow } from "@/utils/resultPeriod";
import { useWindowMetrics } from "@/stores/periodStats";
import type { BenchmarkMetrics, MetricState, MetricStates, RunResult } from "@/types/run";

/** The strip's numbers in order; the full table of statistics leaves them out. */
export const KEY_NUMBERS = ["CAGR", "MaxDD", "Sharpe", "ProfitFactor", "Trades", "PctWins", "Final Equity"] as const;

export interface StatCardsBaseline {
  metrics: Record<string, number> | null;
  metricStates?: MetricStates | null;
  /** "vs 12h ago" or "vs <label>". */
  caption: string;
  /** Tooltip: which run, and why. */
  title?: string;
}

interface Props {
  metrics: Record<string, number> | null;
  metricStates?: MetricStates | null;
  /** The run each number's change is measured against. */
  baseline?: StatCardsBaseline | null;
  /** The benchmark for the same period. */
  benchmarkMetrics?: BenchmarkMetrics | null;
  /** The percentages are of the allocation of the run's only strategy, not of the account. */
  ofAllocation?: boolean;
}

const BENCH_KEYS = new Set<string>(BENCHMARK_METRIC_KEYS);

function shown(value: number | undefined, state: MetricState | undefined, format: (v: number) => string): string {
  if (state?.status === "positive_infinity") return "∞";
  return state?.status === "unavailable" || value === undefined ? "—" : format(value);
}

export default function StatCards({ metrics, metricStates, baseline, benchmarkMetrics, ofAllocation }: Props) {
  const registry = useMetricRegistry();
  if (!metrics) return <div className="px-3 py-2 text-tiny text-slate-500">This run saved no numbers</div>;
  // One normalization for the run and its baseline, so a change compares the values shown.
  const display = normalizeDisplayMetrics(metrics);
  const baseDisplay = normalizeDisplayMetrics(baseline?.metrics);
  const benchmark = benchmarkComparison(benchmarkMetrics);
  const benchName = benchmark && (benchmarkName(benchmark.label) || "Benchmark");
  const start = display["Initial Capital"];

  return (
    // The last number takes the free place of a narrow page's second row.
    <div className="grid grid-cols-4 gap-px overflow-hidden rounded border border-slate-800 bg-slate-800 @xl:grid-cols-7" data-testid="stat-cards">
      {KEY_NUMBERS.map((key) => {
        const meta = registry.byKey.get(key) ?? metricMeta(FALLBACK_REGISTRY, key);
        const value = display[key];
        const state = metricStates?.[key];
        const text = shown(value, state, meta.format);

        let delta: { text: string; className: string } | null = null;
        if (baseline?.metrics) {
          const was = baseDisplay[key];
          const wasState = baseline.metricStates?.[key];
          if (state?.status === "positive_infinity" || wasState?.status === "positive_infinity") {
            // No arithmetic with ∞: name the baseline's value instead.
            const wasText = shown(was, wasState, meta.format);
            if (wasText !== text) delta = { text: `was ${wasText}`, className: "text-slate-500" };
          } else if (!state && !wasState && value !== undefined) {
            const change = metricDelta(key, value, was);
            // Green means better for this number, whatever its sign.
            if (change && meta.format(Math.abs(change.diff)) !== meta.format(0)) delta = { text: change.text, className: change.improved === null ? "text-slate-500" : change.improved ? "text-positive" : "text-negative" };
          }
        }

        const bench = benchmark && BENCH_KEYS.has(key) ? finiteOrNull(benchmark.stats[key as keyof typeof benchmark.stats]) : undefined;
        const tip = meta.description ? `${meta.label}: ${meta.description}` : meta.label;
        return (
          <div key={key} data-kpi={key} title={tip} aria-label={tip} className="min-w-0 bg-slate-900 px-2.5 py-1 last:col-span-2 @xl:last:col-span-1">
            <MetricHelp label={meta.label} description={meta.description} className="block truncate text-mini text-slate-400" />
            <div className="flex flex-wrap items-baseline gap-x-1.5">
              <span className={`text-reg font-semibold tabular-nums ${key === "CAGR" && value && /[1-9]/.test(text) ? (value > 0 ? "text-positive" : "text-negative") : "text-slate-100"}`}>{text}</span>
              {delta && (
                <span data-kpi-delta title={`Change ${baseline?.caption ?? ""}${baseline?.title ? `. ${baseline.title}` : ""}`} className={`text-micro tabular-nums ${delta.className}`}>
                  {delta.text}
                </span>
              )}
            </div>
            {benchmark && bench !== undefined && (
              <div data-kpi-benchmark className="truncate text-micro text-slate-500">
                {benchName} {bench === null ? "—" : meta.format(bench)}
              </div>
            )}
            {ofAllocation && (key === "CAGR" || key === "MaxDD") && <div data-kpi-of className="truncate text-micro text-slate-400">of its allocation</div>}
            {key === "Final Equity" && start !== undefined && <div className="truncate text-micro text-slate-500">from {money(start)}</div>}
          </div>
        );
      })}
    </div>
  );
}

/** The prices PhotonTest makes up itself: the first script's, `quickstart --offline` and the demo data of a portfolio. */
const MADE_UP = /(^demo_etf|^demo_intraday|(^|[\\/])(demo_data[\\/]demo_daily\.csv|quickstart_made_up\.parquet))$/;

/** The strip of a run for the chosen period, with the baseline's numbers for the same dates. */
export function KeyStrip({ run, baseline, window: win, benchmarkMetrics }: {
  run: RunResult; baseline?: BaselineRef | null; window?: ResultWindow | null; benchmarkMetrics?: BenchmarkMetrics | null;
}) {
  const request = win?.request ?? null;
  const stored = useMemo(() => ({ metrics: run.metrics, metricStates: runMetricStates(run) }), [run]);
  const period = useWindowMetrics(run.id, request, stored);
  const baselineStored = useMemo(
    () => ({ metrics: baseline?.run.metrics ?? null, metricStates: baseline ? runMetricStates(baseline.run) : {} }),
    [baseline],
  );
  // An older run did not save its last balance; its curve has it.
  const metrics = useMemo(() => {
    const series = run.equity_series;
    const curve = series ? primaryCurve(series) : [];
    const last = curve[win?.i1 ?? curve.length - 1];
    return !period.metrics || "Final Equity" in period.metrics || typeof last !== "number" ? period.metrics : { ...period.metrics, "Final Equity": last };
  }, [period.metrics, run.equity_series, win]);
  const base = useWindowMetrics(baseline?.run.id, request, baselineStored);
  return (
    <div className="@container flex-shrink-0 px-3 py-1.5">
      {run.rts?.currency && <div className="pb-1 text-mini text-slate-300" data-testid="account-currency">The account counts in {run.rts.currency}.</div>}
      {period.error ? (
        <div className="text-tiny text-negative" role="alert">Could not compute the numbers of this period: {period.error}</div>
      ) : period.loading ? (
        <div className="text-tiny text-slate-500" data-testid="period-stats-loading">Computing the numbers of {win?.label}…</div>
      ) : (
        <StatCards
          metrics={metrics}
          metricStates={period.metricStates}
          ofAllocation={run.equity_series?.of_allocation}
          baseline={baseline && !base.loading ? { metrics: base.metrics, metricStates: base.metricStates, caption: baselineCaption(baseline), title: baselineTitle(baseline) } : null}
          // The saved benchmark's numbers are kept for the whole run only.
          benchmarkMetrics={benchmarkMetrics !== undefined ? benchmarkMetrics : request ? null : run.benchmark_metrics}
        />
      )}
      {MADE_UP.test(String(run.rts?.data_used?.source ?? run.portfolio_config?.data_source ?? "")) && (
        <div className="pt-1 text-mini text-warning" role="note">
          Made-up prices, also where it says SPY: these numbers say nothing about real markets.
        </div>
      )}
      <OldResult key={run.id} run={run} />
    </div>
  );
}
