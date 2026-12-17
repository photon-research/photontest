import { describe, it, expect } from "vitest";
import { buildSensitivity } from "../sweepSensitivity";
import type { SweepRunResult } from "@/types/sweep";

function run(params: Record<string, number | string>, metrics: Record<string, number> | null): SweepRunResult {
  return { run_id: Math.random().toString(36).slice(2), run_number: 1, status: "completed", params, metrics, duration_ms: 100 };
}

describe("buildSensitivity", () => {
  it("returns kind 'none' when no parameters were swept", () => {
    const result = buildSensitivity([run({}, { Sharpe: 1 })], [], "Sharpe");
    expect(result.kind).toBe("none");
  });

  it("returns kind 'none' for 3+ swept parameters (no 3-D viz)", () => {
    const paths = ["a", "b", "c"];
    const runs = [run({ a: 1, b: 1, c: 1 }, { Sharpe: 1 })];
    expect(buildSensitivity(runs, paths, "Sharpe").kind).toBe("none");
  });

  it("builds a 1-D line for a single swept parameter, sorted by numeric param value", () => {
    const path = "strategies.0.max_positions";
    const runs = [
      run({ [path]: 10 }, { Sharpe: 1.2 }),
      run({ [path]: 3 }, { Sharpe: 1.5 }),
      run({ [path]: 5 }, { Sharpe: 1.8 }),
    ];
    const result = buildSensitivity(runs, [path], "Sharpe");
    expect(result.kind).toBe("line");
    if (result.kind !== "line") throw new Error("expected line");
    expect(result.paramLabel).toBe("max_positions");
    expect(result.metric).toBe("Sharpe");
    // x sorted ascending by param value; y is the objective metric
    expect(result.x).toEqual([3, 5, 10]);
    expect(result.y).toEqual([1.5, 1.8, 1.2]);
  });

  it("drops 1-D points whose objective metric is missing/non-finite", () => {
    const path = "p";
    const runs = [
      run({ [path]: 1 }, { Sharpe: 1.0 }),
      run({ [path]: 2 }, null),
      run({ [path]: 3 }, { Sharpe: NaN }),
      run({ [path]: 4 }, { Sharpe: 2.0 }),
    ];
    const result = buildSensitivity(runs, [path], "Sharpe");
    if (result.kind !== "line") throw new Error("expected line");
    expect(result.x).toEqual([1, 4]);
    expect(result.y).toEqual([1.0, 2.0]);
  });

  it("returns 'none' for a 1-D sweep when no run carries the objective metric", () => {
    const path = "p";
    const runs = [run({ [path]: 1 }, { CAGR: 0.1 }), run({ [path]: 2 }, { CAGR: 0.2 })];
    expect(buildSensitivity(runs, [path], "Sharpe").kind).toBe("none");
  });

  it("builds a 2-D heatmap for two swept parameters with a z-matrix", () => {
    const pa = "strategies.0.fast";
    const pb = "strategies.0.slow";
    const runs = [
      run({ [pa]: 10, [pb]: 30 }, { Sharpe: 1.1 }),
      run({ [pa]: 20, [pb]: 30 }, { Sharpe: 1.4 }),
      run({ [pa]: 10, [pb]: 50 }, { Sharpe: 0.9 }),
      run({ [pa]: 20, [pb]: 50 }, { Sharpe: 1.7 }),
    ];
    const result = buildSensitivity(runs, [pa, pb], "Sharpe");
    expect(result.kind).toBe("heatmap");
    if (result.kind !== "heatmap") throw new Error("expected heatmap");
    // First path -> x axis, second path -> y axis (both sorted ascending)
    expect(result.xLabel).toBe("fast");
    expect(result.yLabel).toBe("slow");
    expect(result.x).toEqual([10, 20]);
    expect(result.y).toEqual([30, 50]);
    // z is row-major over y (rows) then x (cols)
    expect(result.z).toEqual([
      [1.1, 1.4], // y=30: x=10, x=20
      [0.9, 1.7], // y=50
    ]);
  });

  it("leaves missing 2-D cells as null in the z-matrix", () => {
    const pa = "a";
    const pb = "b";
    const runs = [
      run({ [pa]: 1, [pb]: 1 }, { Sharpe: 1.0 }),
      run({ [pa]: 2, [pb]: 2 }, { Sharpe: 2.0 }),
    ];
    const result = buildSensitivity(runs, [pa, pb], "Sharpe");
    if (result.kind !== "heatmap") throw new Error("expected heatmap");
    expect(result.z).toEqual([
      [1.0, null],
      [null, 2.0],
    ]);
  });

  it("sorts string param values lexicographically and keeps them as labels", () => {
    const path = "p";
    const runs = [
      run({ [path]: "c" }, { Sharpe: 1 }),
      run({ [path]: "a" }, { Sharpe: 2 }),
      run({ [path]: "b" }, { Sharpe: 3 }),
    ];
    const result = buildSensitivity(runs, [path], "Sharpe");
    if (result.kind !== "line") throw new Error("expected line");
    expect(result.x).toEqual(["a", "b", "c"]);
    expect(result.y).toEqual([2, 3, 1]);
  });
});
