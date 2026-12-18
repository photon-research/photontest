// The run as Overview and Monthly show it when a benchmark was picked after the
// run. Every other tab, the exports and the share dialog keep the run itself.

import { benchmarkName, isBenchmark } from "@/utils/benchmarkStats";
import type { RunBenchmark, RunResult } from "@/types/run";

/** Measured against the saved benchmark, so they go when another one shows. */
const RELATIVE_KEYS = new Set(["InformationRatio", "Alpha", "Beta", "TreynorRatio"]);

function without<T>(record: Record<string, T>, drop: (key: string) => boolean): Record<string, T> {
  return Object.fromEntries(Object.entries(record).filter(([key]) => !drop(key)));
}

/** Name of the benchmark saved with the run ("" when it has no name of its own), or null without one. */
export function savedBenchmark(run: RunResult): string | null {
  const label = Object.keys(run.equity_series?.curves ?? {}).find(isBenchmark) ?? run.benchmark_metrics?.benchmark_label;
  return label === undefined ? null : benchmarkName(label);
}

/**
 * `run` with its saved benchmark replaced by `picked` (the whole-run answer;
 * null while it loads or when there is none). `symbol` is the choice: undefined
 * gives back the very same run.
 */
export function shownRun(run: RunResult, symbol: string | null | undefined, picked: RunBenchmark | null): RunResult {
  if (symbol === undefined) return run;
  const equity = symbol === null ? null : picked?.equity ?? null;
  if (savedBenchmark(run) === null && !equity) return run;
  const series = run.equity_series;
  const states = run.rts?.metric_states;
  return {
    ...run,
    benchmark_metrics: null,
    metrics: run.metrics && without(run.metrics, (key) => RELATIVE_KEYS.has(key)),
    ...(run.rts && states ? { rts: { ...run.rts, metric_states: without(states, (key) => RELATIVE_KEYS.has(key)) } } : {}),
    equity_series: series && {
      ...series,
      curves: {
        ...without(series.curves, isBenchmark),
        // The charts skip a benchmark's null bars, as they do for a saved one.
        ...(equity && picked ? { [picked.benchmark_metrics.benchmark_label]: equity as number[] } : {}),
      },
      ...(series.drawdowns ? { drawdowns: without(series.drawdowns, isBenchmark) } : {}),
    },
  };
}
