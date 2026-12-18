import { describe, it, expect } from "vitest";
import { normalizeToBase, alignAndNormalize, computeDrawdownStats, primaryCurve } from "../normalize";
import type { EquitySeries } from "@/types/run";

describe("normalizeToBase", () => {
  it("normalizes equity values to start at base", () => {
    const values = [200, 210, 190, 220];
    const result = normalizeToBase(values, 100);
    expect(result[0]).toBe(100);
    expect(result[1]).toBeCloseTo(105, 2);
    expect(result[2]).toBeCloseTo(95, 2);
    expect(result[3]).toBeCloseTo(110, 2);
  });

  it("handles single value", () => {
    expect(normalizeToBase([500], 100)).toEqual([100]);
  });

  it("returns empty for empty input", () => {
    expect(normalizeToBase([], 100)).toEqual([]);
  });
});

describe("alignAndNormalize", () => {
  it("normalizes multiple experiments to base 100", () => {
    const experiments = [
      {
        label: "Exp A",
        equitySeries: {
          dates: ["2020-01-02", "2020-01-03", "2020-01-06"],
          curves: { Combined: [100000, 102000, 101000] },
        } as EquitySeries,
      },
      {
        label: "Exp B",
        equitySeries: {
          dates: ["2020-01-02", "2020-01-03", "2020-01-06"],
          curves: { Combined: [50000, 52000, 54000] },
        } as EquitySeries,
      },
    ];
    const result = alignAndNormalize(experiments);
    expect(result).toHaveLength(2);
    expect(result[0].label).toBe("Exp A");
    expect(result[0].values[0]).toBe(100);
    expect(result[1].values[0]).toBe(100);
    expect(result[1].values[2]).toBeGreaterThan(result[0].values[2]);
  });

  it("uses Combined or Portfolio or first curve", () => {
    const experiments = [
      {
        label: "Test",
        equitySeries: {
          dates: ["2020-01-02"],
          curves: { MyStrategy: [1000] },
        } as EquitySeries,
      },
    ];
    const result = alignAndNormalize(experiments);
    expect(result[0].values).toEqual([100]);
  });

  it("returns empty for no experiments", () => {
    expect(alignAndNormalize([])).toEqual([]);
  });
});

describe("computeDrawdownStats", () => {
  // A single clean drawdown episode that fully recovers:
  //   peak 100 @ idx0 → trough 80 @ idx2 → recovers to 100 @ idx4
  const dates = ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05", "2020-01-06"];
  const values = [100, 90, 80, 90, 100, 110];

  it("returns an empty summary for an empty / single-point series", () => {
    const empty = computeDrawdownStats([], []);
    expect(empty.episodes).toEqual([]);
    expect(empty.maxDrawdownPct).toBe(0);
    expect(empty.timeInDrawdownBars).toBe(0);
    const single = computeDrawdownStats(["2020-01-01"], [100]);
    expect(single.episodes).toEqual([]);
    expect(single.maxDrawdownPct).toBe(0);
  });

  it("counts a loss on the first bar from the opening money", () => {
    const stats = computeDrawdownStats(dates.slice(0, 3), [90, 100, 105], 5, 100);
    expect(stats.episodes).toHaveLength(1);
    expect(stats.episodes[0]).toMatchObject({ peakIdx: 0, troughIdx: 0, recoveryIdx: 1 });
    expect(stats.maxDrawdownPct).toBeCloseTo(-10, 9);
    // One bar is enough when the opening money is known.
    expect(computeDrawdownStats(dates.slice(0, 1), [90], 5, 100).episodes).toMatchObject([{ troughIdx: 0, recovered: false }]);
    // Without an opening value the first bar is the first peak.
    expect(computeDrawdownStats(dates.slice(0, 3), [90, 100, 105]).episodes).toEqual([]);
  });

  it("computes the worst-drawdown depth as a negative percent", () => {
    const stats = computeDrawdownStats(dates, values);
    // peak 100 → trough 80 = -20%
    expect(stats.maxDrawdownPct).toBeCloseTo(-20, 6);
  });

  it("identifies the worst episode peak / trough / recovery indices and dates", () => {
    const stats = computeDrawdownStats(dates, values);
    expect(stats.episodes.length).toBeGreaterThan(0);
    const worst = stats.episodes[0];
    expect(worst.peakIdx).toBe(0);
    expect(worst.troughIdx).toBe(2);
    expect(worst.recoveryIdx).toBe(4);
    expect(worst.peakDate).toBe("2020-01-01");
    expect(worst.troughDate).toBe("2020-01-03");
    expect(worst.recoveryDate).toBe("2020-01-05");
    expect(worst.recovered).toBe(true);
    expect(worst.depthPct).toBeCloseTo(-20, 6);
    // peak→recovery span (inclusive of the peak bar) = 4 bars elapsed.
    expect(worst.lengthBars).toBe(4);
    // peak→trough.
    expect(worst.troughBars).toBe(2);
    // trough→recovery.
    expect(worst.recoveryBars).toBe(2);
  });

  it("counts only the underwater bars as time-in-drawdown", () => {
    const stats = computeDrawdownStats(dates, values);
    // idx 1..3 are below the running peak of 100 → 3 bars underwater.
    expect(stats.timeInDrawdownBars).toBe(3);
    expect(stats.timeInDrawdownPct).toBeCloseTo((3 / 6) * 100, 6);
  });

  it("reports the longest drawdown and the longest time-to-recovery", () => {
    const stats = computeDrawdownStats(dates, values);
    expect(stats.longestDrawdownBars).toBe(4);
    expect(stats.maxTimeToRecoveryBars).toBe(4);
  });

  it("marks an unrecovered trailing drawdown and excludes it from time-to-recovery", () => {
    // recovers once, then a second drawdown that never recovers by series end.
    const d = ["d0", "d1", "d2", "d3", "d4", "d5"];
    const v = [100, 80, 100, 120, 90, 60];
    const stats = computeDrawdownStats(d, v);
    const unrecovered = stats.episodes.find((e) => !e.recovered);
    expect(unrecovered).toBeTruthy();
    expect(unrecovered!.peakIdx).toBe(3);
    expect(unrecovered!.recoveryIdx).toBeNull();
    expect(unrecovered!.recoveryDate).toBeNull();
    // worst depth is the trailing 120→60 = -50%.
    expect(stats.maxDrawdownPct).toBeCloseTo(-50, 6);
    // the unrecovered episode does not contribute to time-to-recovery.
    // the recovered episode (100→80→100) had peak→recovery span of 2 bars.
    expect(stats.maxTimeToRecoveryBars).toBe(2);
  });

  it("orders episodes worst-first and limits to topN", () => {
    const d = ["d0", "d1", "d2", "d3", "d4", "d5", "d6"];
    //        peak  -5%   rec   peak  -20%  rec   peak
    const v = [100, 95, 100, 100, 80, 100, 100];
    const stats = computeDrawdownStats(d, v, 1);
    expect(stats.episodes).toHaveLength(1);
    expect(stats.episodes[0].depthPct).toBeCloseTo(-20, 6);
  });

  it("returns a zero summary for a monotonically rising curve", () => {
    const d = ["d0", "d1", "d2"];
    const stats = computeDrawdownStats(d, [100, 110, 120]);
    expect(stats.episodes).toEqual([]);
    expect(stats.maxDrawdownPct).toBe(0);
    expect(stats.timeInDrawdownBars).toBe(0);
    expect(stats.longestDrawdownBars).toBe(0);
    expect(stats.maxTimeToRecoveryBars).toBe(0);
  });
});

describe("primaryCurve", () => {
  it("never takes a benchmark for the run's own curve", () => {
    expect(primaryCurve({ dates: ["d"], curves: { "Benchmark: SPY": [1], Momentum: [2] } })).toEqual([2]);
    expect(primaryCurve({ dates: [], curves: {} })).toEqual([]);
  });
});
