import { describe, it, expect } from "vitest";
import { correlationMatrix, sharedReturns } from "../strategyStats";
import type { EquitySeries } from "@/types/run";

describe("correlationMatrix", () => {
  const A = [0.01, 0.02, -0.01];
  const B = [-0.01, -0.02, 0.01];

  it("has a unit diagonal and is symmetric", () => {
    const { names, matrix } = correlationMatrix({ A, B });
    expect(names).toEqual(["A", "B"]);
    expect(matrix[0][0]).toBeCloseTo(1, 4);
    expect(matrix[1][1]).toBeCloseTo(1, 4);
    expect(matrix[0][1]).toBeCloseTo(matrix[1][0], 4);
  });

  it("returns -1 for return series that are exact negatives", () => {
    const { matrix } = correlationMatrix({ A, B });
    expect(matrix[0][1]).toBeCloseTo(-1, 4);
  });

  it("returns +1 for a positively-correlated pair", () => {
    // C's returns are 2x A's returns -> perfectly positively correlated.
    const C = [0.02, 0.04, -0.02];
    const { matrix } = correlationMatrix({ A, C });
    expect(matrix[0][1]).toBeCloseTo(1, 4);
  });

  it("guards zero-variance (constant) curves by returning 0", () => {
    const flat = [0, 0, null];
    const { matrix } = correlationMatrix({ A, flat });
    expect(matrix[0][1]).toBe(0);
    expect(matrix[1][0]).toBe(0);
  });
});

describe("sharedReturns", () => {
  const series = (dates: string[], equity: number[], more: Partial<EquitySeries> = {}): EquitySeries => ({ dates, curves: { Combined: equity }, ...more });
  const week = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"];

  it("starts when every run has traded, and a day one run lacks belongs to the next shared one", () => {
    const { days, returns } = sharedReturns([
      { label: "Late", series: series(week, [100, 100, 110, 121, 121, 133.1]) }, // first moves on the 3rd
      { label: "No Friday", series: series(week.filter((d) => d !== "2024-01-05"), [100, 90, 99, 108.9, 217.8]) },
    ]);
    expect(days).toEqual(["2024-01-04", "2024-01-08"]);
    expect(Object.keys(returns)).toEqual(["Late", "No Friday"]);
    expect(returns.Late.map((r) => +r!.toFixed(6))).toEqual([0.1, 0.1]);
    expect(returns["No Friday"].map((r) => +r!.toFixed(6))).toEqual([0.1, 1]);
  });

  it("takes a script's own first trade, the days of the statistics, and an intraday run by its days", () => {
    const bars = week.flatMap((d) => [`${d} 10:00:00`, `${d} 16:00:00`]);
    const { days, returns } = sharedReturns([
      { label: "Script", series: series(week, [100, 101, 102, 103, 104, 105], { realtest_accounting: { realtest_first_entry_date: "2024-01-02 00:00:00" } }), end: "2024-01-05" },
      { label: "Hourly", series: series(bars, bars.map((_, i) => 100 + i)), end: "2024-01-05" },
    ]);
    expect(days).toEqual(["2024-01-03", "2024-01-04", "2024-01-05"]);
    expect(returns.Hourly[0]).toBeCloseTo(105 / 103 - 1, 9);
    expect(returns.Script[0]).toBeCloseTo(102 / 101 - 1, 9);
  });

  it("shares no day with a run that never trades", () => {
    expect(sharedReturns([{ label: "A", series: series(week, [1, 2, 3, 4, 5, 6]) }, { label: "Never", series: series(week, week.map(() => 100)) }]).days).toEqual([]);
  });
});
