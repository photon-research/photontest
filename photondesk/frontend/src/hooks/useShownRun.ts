// The run as the results page shows it, with the benchmark picked after the
// run: its curve comes from the whole-run answer, its numbers from the shown
// period's own. One hook for the wide and the phone page.

import { useMemo } from "react";
import { useBenchmarkStore, useRunBenchmark, type BenchmarkAnswer } from "@/stores/benchmarkStore";
import type { BenchmarkMetrics, RunResult } from "@/types/run";
import type { ResultWindow } from "@/utils/resultPeriod";
import { savedBenchmark, shownRun } from "@/utils/shownRun";

export interface ShownRun {
  /** The run with the picked benchmark; the very same run when none was picked. */
  shown: RunResult | null;
  /** The picked benchmark's numbers for the period (null: none to show).
   *  Undefined: nothing was picked, the run's saved benchmark is used. */
  benchmarkMetrics: BenchmarkMetrics | null | undefined;
  /** What BenchmarkPicker needs; null where the run is not compared. */
  picker: { saved: string | null; state: BenchmarkAnswer } | null;
}

/** `on`: the page shown compares with the benchmark (nothing is asked for otherwise). */
export function useShownRun(run: RunResult | null, win: ResultWindow | null, on: boolean): ShownRun {
  const symbol = useBenchmarkStore((s) => s.symbol);
  const runId = on && run?.status === "completed" && run.equity_series ? run.id : null;
  const request = win?.request ?? null;
  const whole = useRunBenchmark(runId, symbol, null);
  const period = useRunBenchmark(request ? runId : null, symbol, request);
  const benchmark = request ? period : whole;
  const shown = useMemo(() => run && shownRun(run, symbol, whole.answer), [run, symbol, whole.answer]);
  return {
    shown,
    benchmarkMetrics: symbol === undefined ? undefined : benchmark.answer?.benchmark_metrics ?? null,
    picker: run && runId ? { saved: savedBenchmark(run), state: { ...benchmark, error: benchmark.error ?? whole.error } } : null,
  };
}
