import { describe, it, expect } from "vitest";
import { snapshotFigure } from "../runSnapshot";
import type { RunResult } from "@/types/run";

describe("snapshotFigure", () => {
  it("draws the account curve, strategy curves and drawdown on one dark page", () => {
    const run = {
      equity_series: {
        dates: ["2024-01-01", "2024-01-02", "2024-01-03"],
        curves: { Combined: [100, 110, 99], "Strategy: A [alloc]": [50, 55, 50], Benchmark: [100, 101, 102] },
      },
    } as unknown as RunResult;
    const { traces, layout } = snapshotFigure(run, "dark", "T");
    expect(traces.map((t) => t.name)).toEqual(["Combined", "A", "Drawdown %"]);
    const dd = traces[2].y as number[];
    expect(dd[2]).toBeCloseTo(-10);
    expect(layout.paper_bgcolor).toBe("#020617");
    expect(layout.width).toBe(1200);
  });
});
