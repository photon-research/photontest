import { describe, expect, it } from "vitest";
import { benchmarkComparison, benchmarkName, benchmarkVerdict } from "../benchmarkStats";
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

describe("benchmarkVerdict", () => {
  const meta = (polarity: "higher" | "lower" | "neutral") => ({ polarity, format: (v: number) => v.toFixed(1) });

  it("follows the metric's good direction", () => {
    expect(benchmarkVerdict(2, 1, meta("higher"))).toBe("better");
    expect(benchmarkVerdict(2, 1, meta("lower"))).toBe("worse");
    expect(benchmarkVerdict(1, 2, meta("lower"))).toBe("better");
    expect(benchmarkVerdict(2, 1, meta("neutral"))).toBeNull();
  });

  it("is the same when both read the same, and nothing without two numbers", () => {
    expect(benchmarkVerdict(1.01, 1.02, meta("higher"))).toBe("same");
    for (const missing of [null, undefined, NaN, Infinity]) {
      expect(benchmarkVerdict(1, missing, meta("higher"))).toBeNull();
      expect(benchmarkVerdict(missing, 1, meta("higher"))).toBeNull();
    }
  });
});

it("names a benchmark from its label", () => {
  expect(["Benchmark: SPY", "Benchmark (SPY)", "benchmark: ^GSPC", "Benchmark"].map(benchmarkName)).toEqual(["SPY", "SPY", "^GSPC", ""]);
});
