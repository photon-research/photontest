import { describe, it, expect } from "vitest";
import {
  yearlyReturns,
  returnBins,
  fullYears,
  earned,
  falls,
  growth,
  monthlyReturns,
  steps,
} from "../returns";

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

describe("monthlyReturns of prices", () => {
  it("leaves out months with a missing bar or no value before them", () => {
    const dates = ["2020-01-10", "2020-01-31", "2020-02-14", "2020-02-28", "2020-03-31", "2020-04-30"];
    const months = (values: (number | null)[]) => monthlyReturns(dates, { returns: steps(values), added: false }, 0, 5).map((m) => m.month);
    expect(months([10, 10, 10, 10, 10, 10])).toEqual([1, 2, 3, 4]);
    // The hole in mid February costs that month only; March starts from its end.
    expect(months([10, 10, null, 10, 10, 10])).toEqual([1, 3, 4]);
    expect(months([null, 10, 10, 10, 10, 10])).toEqual([2, 3, 4]);
    expect(months([10, 10, 10, null, 10, 10])).toEqual([1, 4]);
  });
});

describe("fullYears", () => {
  it("wants bars by 5 January and from 28 December", () => {
    const dates = ["2019-01-06", "2019-12-31", "2020-01-05", "2020-12-28", "2021-01-04", "2021-12-27"];
    expect([...fullYears(dates, 0, 5)]).toEqual([2020]);
    expect([...fullYears(dates, 3, 5)]).toEqual([]);
  });
});

describe("monthlyReturns", () => {
  const dates = ["2024-01-02", "2024-01-03", "2024-02-01", "2024-03-01"];

  it("compounds or adds a month's bars", () => {
    expect(monthlyReturns(dates, { returns: [0.1, 0.1, 0, 0], added: false }, 0, 1)).toEqual([{ year: 2024, month: 1, ret: expect.closeTo(0.21, 9) }]);
    expect(monthlyReturns(dates, { returns: [0.1, 0.1, 0, 0], added: true }, 0, 1)).toEqual([{ year: 2024, month: 1, ret: expect.closeTo(0.2, 9) }]);
  });

  it("leaves out the months without an available return", () => {
    expect(monthlyReturns(dates, { returns: [0.1, 0.1, null, null], added: false }, 0, 3).map((m) => m.month)).toEqual([1]);
  });
});

describe("growth and falls", () => {
  const near = (values: number[]) => values.map((v) => expect.closeTo(v, 9));

  it("grow and fall from the 100 before the first bar", () => {
    const line = { returns: [0.1, -0.5, 0.2], added: false };
    expect(growth(line)).toEqual(near([110, 55, 66]));
    expect(falls(growth(line))).toEqual(near([0, -50, -40]));
    expect(growth(line, 1, 2)).toEqual(near([50, 60]));
    expect(falls(growth(line, 1, 2))).toEqual(near([-50, -40]));
  });

  it("add up, on the starting money, for a run that does not compound", () => {
    const line = { returns: [1, -0.5, 0.2], added: true };
    expect(growth(line)).toEqual(near([200, 150, 170]));
    expect(falls(growth(line), true)).toEqual(near([0, -50, -30]));
  });

  it("leave a gap where a return is not available", () => {
    expect(growth({ returns: [0.1, null, null], added: false })).toEqual([expect.closeTo(110, 9), null, null]);
    expect(falls([110, null])).toEqual([0, null]);
  });

  it("read the backend's returns, and only a price line from its values", () => {
    const series = { dates: ["d1", "d2"], curves: { Combined: [100, 300], "Benchmark: SPY": [50, 55] }, returns: { Combined: [0, 0.1] }, added: ["Combined"] };
    expect(earned(series, "Combined")).toEqual({ returns: [0, 0.1], added: true });
    expect(earned(series, "Benchmark: SPY")).toEqual({ returns: [0, expect.closeTo(0.1, 9)], added: false });
    expect(steps([null, 50, null, 55])).toEqual([null, 0, null, expect.closeTo(0.1, 9)]);
  });
});
