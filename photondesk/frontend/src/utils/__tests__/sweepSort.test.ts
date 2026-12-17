import { describe, it, expect } from "vitest";
import { sortSweepRuns } from "@/utils/sweepSort";
import type { SweepRunResult } from "@/types/sweep";

function run(id: string, metrics: Record<string, number> | null): SweepRunResult {
  return {
    run_id: id,
    run_number: 1,
    status: "completed",
    params: {},
    metrics,
    duration_ms: 1,
  };
}

describe("sortSweepRuns", () => {
  it("sorts descending by the chosen metric (best first)", () => {
    const runs = [
      run("a", { Sharpe: 1.0 }),
      run("c", { Sharpe: 2.5 }),
      run("b", { Sharpe: 1.8 }),
    ];
    const sorted = sortSweepRuns(runs, "Sharpe", false);
    expect(sorted.map((r) => r.run_id)).toEqual(["c", "b", "a"]);
  });

  it("sorts ascending by the chosen metric (lowest first)", () => {
    const runs = [
      run("a", { MaxDD: 30 }),
      run("b", { MaxDD: 10 }),
      run("c", { MaxDD: 20 }),
    ];
    const sorted = sortSweepRuns(runs, "MaxDD", true);
    expect(sorted.map((r) => r.run_id)).toEqual(["b", "c", "a"]);
  });

  // Consistency with the recent-runs server sort (NULLS LAST): runs missing the
  // sort metric sink to the bottom in BOTH directions, so the "first" run for a
  // given metric is the same notion in the sweep table and the recent table.
  it("sinks runs missing the sort metric to the bottom (descending)", () => {
    const runs = [
      run("missing", null),
      run("a", { Sharpe: 1.0 }),
      run("b", { Sharpe: 2.0 }),
    ];
    const sorted = sortSweepRuns(runs, "Sharpe", false);
    expect(sorted.map((r) => r.run_id)).toEqual(["b", "a", "missing"]);
  });

  it("sinks runs missing the sort metric to the bottom (ascending)", () => {
    const runs = [
      run("missing", { CAGR: 0.1 }), // lacks Sharpe
      run("a", { Sharpe: 1.0 }),
      run("b", { Sharpe: 2.0 }),
    ];
    const sorted = sortSweepRuns(runs, "Sharpe", true);
    expect(sorted.map((r) => r.run_id)).toEqual(["a", "b", "missing"]);
  });
});
