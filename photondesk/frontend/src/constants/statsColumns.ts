// frontend/src/constants/statsColumns.ts
//
// Single shared column set for the compare StatsTables (CompareTab,
// RunsCompareTab). Formatting comes from the central metricFormat registry so
// values stay consistent with KpiCards / FullStatsTable / the HTML report;
// only the compact column labels and higher/lower direction live here.

import { formatMetric, num1, money, pctFromFraction } from "@/utils/metricFormat";

export interface StatsColumn {
  key: string;
  label: string;
  format: (value: number) => string;
  higherIsBetter: boolean;
}

// ===========================================================================
// L11 — per-strategy / per-symbol breakdown columns (StrategiesTab).
//
// These rows come from `computeStrategyStats` (trade-derived stats), not a run's
// `metrics` dict, so their column KEYS are the StrategyStatsRow field names. But
// the FORMATTING is folded onto the same `metricFormat` registry/primitives used
// everywhere else, so the breakdown matches KpiCards / FullStatsTable / the
// compare grid instead of hand-rolling per-column `toFixed` lambdas:
//
//   trades       → registry `Trades` (int)            higher-is-better
//   winRate(0-100)→ registry `PctWins` win-rate %      higher-is-better
//   totalPnl     → registry `NetProfit` money, $-pref  higher-is-better
//   avgPnlPct    → shared `pctFromFraction` (decimal→%) higher-is-better
//   profitFactor → registry `ProfitFactor` ratio, ∞    higher-is-better
//   avgBarsHeld  → shared `num1` (one-decimal count)   lower-is-better
//
// The two trade-only stats (Avg P&L %, Avg Bars) have no run-metric registry
// key, so they compose the shared formatter PRIMITIVES rather than a key. The
// $-prefix and ∞-guard are breakdown-table affordances layered over the shared
// formatters (not a second formatting source).
// ===========================================================================

/** Stat field keys (StrategyStatsRow) that drive the breakdown columns. */
export const STRATEGY_STAT_KEYS = [
  "trades",
  "winRate",
  "totalPnl",
  "avgPnlPct",
  "profitFactor",
  "avgBarsHeld",
] as const;

export const STRATEGY_STATS_COLUMNS: StatsColumn[] = [
  { key: "trades", label: "Trades", format: (v) => formatMetric("Trades", v), higherIsBetter: true },
  // winRate is stored 0-100; PctWins expects a fraction, so scale back to 0-1.
  { key: "winRate", label: "Win %", format: (v) => formatMetric("PctWins", v / 100), higherIsBetter: true },
  { key: "totalPnl", label: "Total P&L", format: (v) => `$${money(v)}`, higherIsBetter: true },
  { key: "avgPnlPct", label: "Avg P&L %", format: pctFromFraction, higherIsBetter: true },
  {
    key: "profitFactor",
    label: "PF",
    format: (v) => (v === Infinity ? "∞" : formatMetric("ProfitFactor", v)),
    higherIsBetter: true,
  },
  { key: "avgBarsHeld", label: "Avg Bars", format: num1, higherIsBetter: false },
];
