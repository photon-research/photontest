import type { ScriptJobDetail, ScriptJobRow, ScriptNumber, ScriptSweepAnalysis } from "@/types/scriptSweep";

export const NUMBERS: ScriptNumber[] = [
  { name: "data.fast@10:17", value: 10, file: "/s/book.rts", line: 10, col: 17, end_line: 10, end_col: 19 },
  { name: "data.slow@11:17", value: 40, file: "/s/book.rts", line: 11, col: 17, end_line: 11, end_col: 19 },
  { name: "settings.accountsize@8:18", value: 100000, file: "/s/book.rts", line: 8, col: 18, end_line: 8, end_col: 24 },
];

const equity = (k: number) => ({ dates: ["2024-01-02", "2024-01-03", "2024-01-04"], values: [100000, 100000 + 500 * k, 100000 + 1000 * k] });

export const VARIANTS: ScriptJobRow[] = [
  { variant_id: "1", numbers: { "data.fast@10:17": 9, "data.slow@11:17": 40 }, status: "completed", run_id: "rv1",
    metrics: { NetProfit: 5000, CAGR: 0.12, MaxDD: 10, Sharpe: 1.1, MAR: 1.2, Trades: 40 }, equity: equity(1) },
  { variant_id: "2", numbers: { "data.fast@10:17": 10, "data.slow@11:17": 40 }, status: "completed", run_id: "rv2",
    metrics: { NetProfit: 8000, CAGR: 0.18, MaxDD: 12, Sharpe: 1.4, MAR: 1.5, Trades: 42 }, equity: equity(2) },
  { variant_id: "3", numbers: { "data.fast@10:17": 11, "data.slow@11:17": 44 }, status: "completed", run_id: "rv3",
    metrics: { NetProfit: -2000, CAGR: -0.04, MaxDD: 25, Sharpe: -0.2, MAR: -0.16, Trades: 38 }, equity: equity(-1) },
  { variant_id: "4", numbers: { "data.fast@10:17": 12, "data.slow@11:17": 36 }, status: "failed", error: "rt_ma requires a literal integer >= 1" },
];

export const ANALYSIS: ScriptSweepAnalysis = {
  variants: VARIANTS,
  n_trials: 17,
  registry_key: "k",
  seed: 1,
  equity_fan: {
    dates: ["2024-01-02", "2024-01-03", "2024-01-04"],
    percentiles: { "5": [1, 2, 3], "25": [2, 3, 4], "50": [3, 4, 5], "75": [4, 5, 6], "95": [5, 6, 7] },
  },
  number_curves: {
    "data.fast@10:17": [
      { value: 9, variant_id: "1", metrics: VARIANTS[0].metrics! },
      { value: 10, variant_id: "2", metrics: VARIANTS[1].metrics! },
    ],
    "data.slow@11:17": [],
  },
  grid: [],
};

export function sweepDetail(over: Partial<ScriptJobDetail["sweep"]> = {}, analysis: ScriptSweepAnalysis | null = ANALYSIS): ScriptJobDetail {
  return {
    sweep: {
      id: "sw1", session_id: "s1", status: "completed", total_runs: 4, completed_runs: 3, failed_runs: 1, best_run_id: "rv2",
      created_at: "2026-11-14T05:00:00Z", updated_at: "2026-11-14T05:01:00Z",
      sweep_spec: { kind: "script", numbers: ["data.fast@10:17", "data.slow@11:17"], mode: "random", pct: 10, n: 4, seed: 1,
        written: { "data.fast@10:17": 10, "data.slow@11:17": 40 } },
      ...over,
    },
    runs: [],
    analysis,
  };
}
