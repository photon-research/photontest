// frontend/src/__tests__/golden-contract.test.ts
//
// Golden-run CONTRACT test (R-0/F1). The companion to the backend drift
// detector (backend/tests/test_golden_run.py): it loads the SAME committed
// snapshot of a real demo_etf multi-strategy run and feeds it through the
// frontend's display path — metricFormat / TradeRecord / computeStrategyStats —
// to prove no `NaN` / `undefined` renders for fields the UI shows.
//
// This is the test that cures "real-engine output ≠ frontend fixtures": the
// fixture IS real engine output, not a hand-written shape.
//
// IMPORTANT — known-red contract gaps (do NOT delete; un-skip when the named
// task lands):
//   • pnl_pct      → DONE (N4): run_manager._normalize_trades derives pnl_pct as
//                    a decimal fraction; the snapshot trades now carry it.
//   • Calmar / MAR → the engine computes both as decimal-CAGR ÷ percent-DD, so
//                    they are ~100× too small. A central normalizeDisplayMetrics
//                    must derive them. Un-skip in F1b/N5.
// Skipping (not asserting a wrong value) keeps the suite green while these
// assertions stand as the executable spec that drives N4/N5/F1b.

import { describe, it, expect } from "vitest";

import {
  formatMetric,
  METRIC_META,
  normalizeDisplayMetrics,
} from "@/utils/metricFormat";
import { notRecorded } from "@/utils/metricRegistry";
import { computeStrategyStats } from "@/utils/strategyStats";
import type { TradeRecord } from "@/types/run";

// The single source of truth — the same snapshot the backend drift test pins.
import golden from "../../../backend/tests/golden/demo_run_shape.json";

// A demo run records no best and worst points: those two have no value, and the pages leave their rows out.
const missing = Object.entries(golden.metrics).filter(([key, value]) => notRecorded(key, value)).map(([key]) => key);
const metrics = Object.fromEntries(Object.entries(golden.metrics).filter(([key]) => !missing.includes(key))) as Record<string, number>;
const trades = golden.trades as unknown as TradeRecord[];

const isClean = (s: string) =>
  !s.includes("NaN") && !s.includes("undefined") && !s.includes("Infinity");

describe("golden contract — metrics render cleanly", () => {
  it("every snapshot metric formats without NaN/undefined", () => {
    expect(missing).toEqual(["MAE", "MFE"]);
    for (const [key, value] of Object.entries(metrics)) {
      const out = formatMetric(key, value);
      expect(out, `formatMetric(${key}, ${value}) => "${out}"`).toBeTypeOf(
        "string",
      );
      expect(isClean(out), `formatMetric(${key}, ${value}) => "${out}"`).toBe(
        true,
      );
    }
  });

  it("the UI's headline metric keys are present and finite", () => {
    // Fields surfaced by KpiCards / FullStatsTable that work TODAY.
    for (const key of [
      "CAGR",
      "MaxDD",
      "Sharpe",
      "Sortino",
      "PctWins",
      "ProfitFactor",
      "Trades",
      "NetProfit",
      "TotalReturnPct",
      "Volatility",
    ]) {
      expect(metrics[key], `metrics.${key} present`).toBeDefined();
      expect(Number.isFinite(metrics[key]), `metrics.${key} finite`).toBe(true);
      expect(isClean(formatMetric(key, metrics[key]))).toBe(true);
    }
  });

  it("the cagr/max_dd RunListItem-style fields format cleanly", () => {
    expect(isClean(formatMetric("CAGR", metrics.CAGR))).toBe(true);
    expect(isClean(formatMetric("MaxDD", metrics.MaxDD))).toBe(true);
  });

  // F1b: normalizeDisplayMetrics derives Calmar & MAR as CAGR*100 / abs(MaxDD).
  // The raw engine values are ~100× too small (decimal CAGR ÷ percent DD), so
  // we assert the CORRECTED magnitude on the normalized object, not the raw.
  it("Calmar & MAR are derived to the correct magnitude (F1b)", () => {
    const expectedCalmar = (metrics.CAGR * 100) / Math.abs(metrics.MaxDD);
    // The golden may be a gain or a loss; this assertion checks scale, not sign.
    expect(Math.abs(expectedCalmar)).toBeGreaterThan(0.1);

    const norm = normalizeDisplayMetrics(metrics);
    expect(norm.Calmar).toBeCloseTo(expectedCalmar, 4);
    expect(norm.MAR).toBeCloseTo(expectedCalmar, 4);

    // The raw engine values were ~100× too small; the normalizer corrects them.
    expect(isClean(formatMetric("Calmar", norm.Calmar))).toBe(true);
    expect(isClean(formatMetric("MAR", norm.MAR))).toBe(true);
  });
});

describe("golden contract — trades render cleanly", () => {
  it("snapshot trades carry a strategy_name (multi-strategy breakdown)", () => {
    const names = new Set(trades.map((t) => t.strategy_name));
    expect(names.has(undefined)).toBe(false);
    expect(names.size).toBeGreaterThanOrEqual(2);
    expect([...names].sort()).toEqual(golden.strategy_names);
  });

  it("computeStrategyStats produces finite rows for real trades", () => {
    const rows = computeStrategyStats(trades);
    expect(rows.length).toBeGreaterThanOrEqual(2);
    for (const row of rows) {
      expect(row.name, "row.name defined").toBeTruthy();
      expect(Number.isFinite(row.trades)).toBe(true);
      expect(Number.isFinite(row.winRate), `${row.name} winRate`).toBe(true);
      expect(Number.isFinite(row.totalPnl), `${row.name} totalPnl`).toBe(true);
      expect(Number.isFinite(row.avgBarsHeld), `${row.name} avgBarsHeld`).toBe(
        true,
      );
      // profitFactor may legitimately be Infinity (no losing trades); allow it.
      expect(Number.isNaN(row.profitFactor), `${row.name} profitFactor !NaN`).toBe(
        false,
      );
      // win_rate (the UI field) is a real percentage, not NaN.
      expect(row.winRate).toBeGreaterThanOrEqual(0);
      expect(row.winRate).toBeLessThanOrEqual(100);
    }
  });

  // N4: run_manager._normalize_trades now populates pnl_pct as a DECIMAL
  // FRACTION (pnl / (abs(shares) * entry_price)), so the snapshot trades carry
  // a finite pnl_pct and TradesTab renders a real % instead of "NaN%" (bug #2).
  it("per-trade pnl_pct is a finite decimal fraction (N4)", () => {
    for (const t of trades) {
      expect(t.pnl_pct, "pnl_pct present").toBeDefined();
      expect(Number.isFinite(t.pnl_pct), `pnl_pct finite for ${t.symbol}`).toBe(
        true,
      );
      // TradesTab multiplies by 100, so a sane per-trade return is |pct| < 5.
      expect(Math.abs(t.pnl_pct)).toBeLessThan(5);
      // And the rendered % must not be NaN.
      const rendered = `${(t.pnl_pct * 100).toFixed(2)}%`;
      expect(isClean(rendered)).toBe(true);
    }
  });
});

describe("golden contract — registry covers the engine's metric keys", () => {
  it("most snapshot metric keys have explicit METRIC_META (rest fall back)", () => {
    // Not every engine metric needs a registry entry (formatMetric falls back
    // to a 2-decimal number), but the headline ones must be registered so units
    // are right. This guards against silently dropping a known metric's meta.
    const headline = [
      "CAGR",
      "MaxDD",
      "Sharpe",
      "Sortino",
      "Calmar",
      "MAR",
      "PctWins",
      "ProfitFactor",
      "Trades",
      "NetProfit",
      "Volatility",
    ];
    for (const key of headline) {
      expect(METRIC_META[key], `METRIC_META[${key}] registered`).toBeDefined();
    }
  });
});
