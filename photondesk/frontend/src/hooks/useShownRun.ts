// The run as the results page shows it, with its benchmark: the one chosen for the script, else the one saved with
// the run, else SPY when the run's own data file holds it. The curve comes from the whole-run answer, the numbers
// from the shown period's own. One hook for the wide and the phone page.

import { useMemo } from "react";
import { useBenchmarkStore, useRunBenchmark, type BenchmarkAnswer } from "@/stores/benchmarkStore";
import type { BenchmarkMetrics, RunResult } from "@/types/run";
import type { ResultWindow } from "@/utils/resultPeriod";
import { savedBenchmark, shownRun } from "@/utils/shownRun";

const BY_ITSELF = "SPY";

export interface ShownRun {
  /** The run with the shown benchmark; the very same run when only its saved one shows. */
  shown: RunResult | null;
  /** That benchmark's numbers for the period (null: none to show).
   *  Undefined: the run's saved benchmark is used. */
  benchmarkMetrics: BenchmarkMetrics | null | undefined;
  /** What BenchmarkPicker needs; null for a run without a curve to compare. */
  picker: { sessionId: string; symbol: string | null | undefined; saved: string | null; state: BenchmarkAnswer; since: string | null } | null;
}

export function useShownRun(run: RunResult | null, win: ResultWindow | null): ShownRun {
  const chosen = useBenchmarkStore((s) => (run ? s.choices[run.session_id] : undefined));
  const runId = run?.status === "completed" && run.equity_series ? run.id : null;
  const saved = useMemo(() => (run ? savedBenchmark(run) : null), [run]);
  const byItself = chosen === undefined && saved === null;
  const request = win?.request ?? null;
  const whole = useRunBenchmark(runId, byItself ? BY_ITSELF : chosen, null, byItself);
  // Nobody asked for it, so data without it say nothing.
  const symbol = byItself ? (whole.answer?.equity ? BY_ITSELF : undefined) : chosen;
  const period = useRunBenchmark(request ? runId : null, symbol, request, byItself);
  const benchmark = request ? period : whole;
  const entered = run?.equity_series?.realtest_accounting?.realtest_first_entry_date?.slice(0, 10) ?? "";
  const shown = useMemo(() => run && shownRun(run, symbol, whole.answer), [run, symbol, whole.answer]);
  return {
    shown,
    benchmarkMetrics: symbol === undefined ? undefined : benchmark.answer?.benchmark_metrics ?? null,
    picker: run && runId ? {
      sessionId: run.session_id, symbol, saved, state: { ...benchmark, error: benchmark.error ?? whole.error },
      since: win && entered > win.start ? entered : null,
    } : null,
  };
}
