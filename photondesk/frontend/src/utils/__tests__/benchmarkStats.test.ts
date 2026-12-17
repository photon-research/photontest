import { describe, expect, it } from "vitest";
import { benchmarkComparison } from "../benchmarkStats";
import type { BenchmarkMetrics } from "@/types/run";

const PAYLOAD: BenchmarkMetrics = {
  status: "available",
  benchmark_id: "fixture:SPY",
  benchmark_label: "Benchmark: SPY",
  periods_per_year: 365,
  return_basis: "adjusted_price_return",
  alignment_basis: "common_completed_reporting_sessions",
  interval: { start: "2025-01-01", end: "2025-12-31", observations: 365 },
  benchmark: {
    TotalReturnPct: 20,
    CAGR: 0.18,
    MaxDD: 7.5,
    Volatility: 16.25,
    Sharpe: 1.1,
  },
};

describe("benchmarkComparison", () => {
  it("passes through backend-owned values and label", () => {
    const comparison = benchmarkComparison(PAYLOAD);

    expect(comparison).toEqual({
      label: "Benchmark: SPY",
      strategyStats: {},
      stats: PAYLOAD.benchmark,
    });
  });

  it("returns null when the backend marks comparison unavailable", () => {
    expect(
      benchmarkComparison({
        ...PAYLOAD,
        status: "unavailable",
        diagnostic: "missing intraday session metadata",
      }),
    ).toBeNull();
  });

  it("returns null without a canonical payload", () => {
    expect(benchmarkComparison(null)).toBeNull();
  });
});
