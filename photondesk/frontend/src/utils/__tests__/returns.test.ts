import { describe, it, expect } from "vitest";
import {
  dailyReturns,
  barsPerYear,
  monthlyReturns,
  yearlyReturns,
  rollingMean,
  rollingStdDev,
  rollingSharpe,
  returnBins,
} from "../returns";

describe("dailyReturns", () => {
  it("computes percentage changes from equity values", () => {
    const equity = [100, 102, 101, 105];
    const result = dailyReturns(equity);
    expect(result).toHaveLength(3);
    expect(result[0]).toBeCloseTo(0.02, 6);
    expect(result[1]).toBeCloseTo(-0.0098, 4);
    expect(result[2]).toBeCloseTo(0.0396, 4);
  });

  it("returns empty array for single value", () => {
    expect(dailyReturns([100])).toEqual([]);
  });

  it("returns empty array for empty input", () => {
    expect(dailyReturns([])).toEqual([]);
  });
});

describe("barsPerYear", () => {
  it("uses persisted intraday timing and preserves the daily default", () => {
    expect(barsPerYear({ is_intraday: true, bars_per_session: 7, trading_days_per_year: 252 })).toBe(1764);
    expect(barsPerYear({ is_intraday: false, trading_days_per_year: 250 })).toBe(250);
    expect(barsPerYear({})).toBe(252);
  });
});

describe("monthlyReturns", () => {
  it("aggregates daily returns into year-month buckets", () => {
    const dates = [
      "2020-01-02",
      "2020-01-03",
      "2020-01-31",
      "2020-02-03",
      "2020-02-28",
    ];
    const equity = [100, 102, 105, 103, 110];
    const result = monthlyReturns(dates, equity);
    // Jan: 105/100 - 1 = 0.05, Feb: 110/105 - 1 ≈ 0.04762
    expect(result).toHaveLength(2);
    expect(result[0].year).toBe(2020);
    expect(result[0].month).toBe(1);
    expect(result[0].ret).toBeCloseTo(0.05, 4);
    expect(result[1].year).toBe(2020);
    expect(result[1].month).toBe(2);
    expect(result[1].ret).toBeCloseTo(0.04762, 4);
  });

  it("buckets 23:00 UTC bars into their UTC month", () => {
    const dates = ["2025-01-31T23:00:00Z", "2025-02-01T23:00:00Z", "2025-02-28T23:00:00Z"];
    const result = monthlyReturns(dates, [100, 110, 121]);
    expect(result.map(({ year, month }) => [year, month])).toEqual([[2025, 1], [2025, 2]]);
    expect(result.map(({ ret }) => ret)).toEqual([0, expect.closeTo(0.21)]);
  });

  it("returns empty array for insufficient data", () => {
    expect(monthlyReturns([], [])).toEqual([]);
    expect(monthlyReturns(["2020-01-02"], [100])).toEqual([]);
  });
});

describe("yearlyReturns", () => {
  it("compounds the monthly returns within each calendar year (X18)", () => {
    const monthly = [
      { year: 2020, month: 1, ret: 0.05 },
      { year: 2020, month: 2, ret: 0.1 },
      { year: 2021, month: 1, ret: -0.2 },
    ];
    const result = yearlyReturns(monthly);
    expect(result).toHaveLength(2);
    expect(result[0].year).toBe(2020);
    // (1.05 * 1.10) - 1 = 0.155
    expect(result[0].ret).toBeCloseTo(0.155, 6);
    expect(result[1].year).toBe(2021);
    expect(result[1].ret).toBeCloseTo(-0.2, 6);
  });

  it("returns the totals ordered by year", () => {
    const monthly = [
      { year: 2022, month: 1, ret: 0.01 },
      { year: 2020, month: 1, ret: 0.02 },
      { year: 2021, month: 1, ret: 0.03 },
    ];
    expect(yearlyReturns(monthly).map((y) => y.year)).toEqual([2020, 2021, 2022]);
  });

  it("returns empty for no monthly data", () => {
    expect(yearlyReturns([])).toEqual([]);
  });
});

describe("rollingMean", () => {
  it("computes rolling mean with given window", () => {
    const vals = [1, 2, 3, 4, 5];
    const result = rollingMean(vals, 3);
    expect(result).toHaveLength(5);
    expect(result[0]).toBeNull();
    expect(result[1]).toBeNull();
    expect(result[2]).toBeCloseTo(2, 6);
    expect(result[3]).toBeCloseTo(3, 6);
    expect(result[4]).toBeCloseTo(4, 6);
  });
});

describe("rollingSharpe", () => {
  it("computes annualized rolling Sharpe", () => {
    // Constant returns → Sharpe = mean/std * sqrt(252) → very high
    const returns = Array(50).fill(0.001);
    const result = rollingSharpe(returns, 20);
    // First 19 elements are null
    expect(result.slice(0, 19).every((v) => v === null)).toBe(true);
    // Element 19+ should be a very high number (constant returns)
    expect(result[19]).not.toBeNull();
    // With constant positive returns, std → 0, Sharpe → Infinity, cap it
    // Our implementation should handle zero-std gracefully
  });
});

describe("returnBins", () => {
  it("buckets returns into histogram bins", () => {
    const rets = [-0.03, -0.01, 0.0, 0.01, 0.02, 0.03, 0.05];
    const bins = returnBins(rets, 5);
    expect(bins.length).toBe(5);
    bins.forEach((b) => {
      expect(b).toHaveProperty("label");
      expect(b).toHaveProperty("count");
      expect(b.count).toBeGreaterThanOrEqual(0);
    });
    const total = bins.reduce((s, b) => s + b.count, 0);
    expect(total).toBe(rets.length);
  });

  it("keeps distinct numeric bins for tiny daily returns (B7)", () => {
    const rets = Array.from({ length: 1000 }, (_, i) => Math.sin(i) * 0.0008 + 0.0003);
    rets.push(0.2); // one outlier must not squash the rest into two bars
    const bins = returnBins(rets, 40);
    expect(bins.length).toBe(40);
    expect(new Set(bins.map((b) => b.center)).size).toBe(40);
    expect(new Set(bins.map((b) => b.label)).size).toBe(40);
    expect(bins.filter((b) => b.count > 0).length).toBeGreaterThan(10);
    expect(bins.reduce((s, b) => s + b.count, 0)).toBe(rets.length);
  });
});
