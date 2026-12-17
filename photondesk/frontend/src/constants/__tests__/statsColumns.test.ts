// frontend/src/constants/__tests__/statsColumns.test.ts
//
// L11 — StrategiesTab folded onto the shared metricFormat registry.
//
// `STRATEGY_STATS_COLUMNS` is the single shared column set for the per-strategy
// / per-symbol breakdown table (StrategiesTab + SymbolBreakdown). Every column's
// formatter, label and polarity is derived from the central `metricFormat`
// registry so the breakdown stays consistent with KpiCards / FullStatsTable /
// the compare grid — no hand-rolled per-column lambdas.
//
// The contract here is the DISPLAY contract (so the refactor stays
// behaviour-preserving) plus the structural guarantee that formatting flows
// through the registry.

import { describe, it, expect } from "vitest";

import {
  STRATEGY_STATS_COLUMNS,
  STRATEGY_STAT_KEYS,
} from "../statsColumns";
import { formatMetric } from "@/utils/metricFormat";

function col(key: string) {
  const c = STRATEGY_STATS_COLUMNS.find((c) => c.key === key);
  if (!c) throw new Error(`no strategy column for ${key}`);
  return c;
}

describe("STRATEGY_STATS_COLUMNS (L11) — registry-backed breakdown columns", () => {
  it("exposes the per-strategy stat columns in order", () => {
    expect(STRATEGY_STATS_COLUMNS.map((c) => c.key)).toEqual(STRATEGY_STAT_KEYS);
    expect(STRATEGY_STAT_KEYS).toEqual([
      "trades",
      "winRate",
      "totalPnl",
      "avgPnlPct",
      "profitFactor",
      "avgBarsHeld",
    ]);
  });

  it("Trades column formats via the registry int formatter (whole number)", () => {
    expect(col("trades").format(2)).toBe(formatMetric("Trades", 2));
    expect(col("trades").format(2)).toBe("2");
    expect(col("trades").higherIsBetter).toBe(true);
  });

  it("Win % column formats via the registry win-rate formatter", () => {
    // winRate is stored 0-100; it is displayed via PctWins (one decimal + %).
    expect(col("winRate").format(50)).toBe("50.0%");
    expect(col("winRate").format(40.625)).toBe(formatMetric("PctWins", 0.40625));
    expect(col("winRate").label).toBe("Win %");
    expect(col("winRate").higherIsBetter).toBe(true);
  });

  it("Total P&L column formats via the registry money formatter, prefixed $", () => {
    // Uses the shared `money` formatter (thousands separators) so it matches
    // Net Profit / Final Equity, with a $ affordance for the breakdown table.
    expect(col("totalPnl").format(1000)).toBe(`$${formatMetric("NetProfit", 1000)}`);
    expect(col("totalPnl").format(1000)).toBe("$1,000");
    expect(col("totalPnl").higherIsBetter).toBe(true);
  });

  it("Avg P&L % column formats a per-trade fraction as a percent", () => {
    // avgPnlPct is a decimal fraction (0.10 = 10%).
    expect(col("avgPnlPct").format(0.1)).toBe("10.00%");
    expect(col("avgPnlPct").format(-0.025)).toBe("-2.50%");
    expect(col("avgPnlPct").label).toBe("Avg P&L %");
    expect(col("avgPnlPct").higherIsBetter).toBe(true);
  });

  it("Profit Factor column formats via the registry ratio formatter, ∞-guarded", () => {
    expect(col("profitFactor").format(1.33)).toBe(formatMetric("ProfitFactor", 1.33));
    expect(col("profitFactor").format(1.33)).toBe("1.33");
    // No losses → Infinity must render as the ∞ glyph, not "Infinity".
    expect(col("profitFactor").format(Infinity)).toBe("∞");
    expect(col("profitFactor").higherIsBetter).toBe(true);
  });

  it("Avg Bars column formats bars held with one decimal, lower-is-better", () => {
    expect(col("avgBarsHeld").format(6)).toBe("6.0");
    expect(col("avgBarsHeld").label).toBe("Avg Bars");
    expect(col("avgBarsHeld").higherIsBetter).toBe(false);
  });
});
