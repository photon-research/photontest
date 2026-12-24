import { describe, it, expect, beforeAll, afterAll } from "vitest";
import { render, screen, within } from "@testing-library/react";
import "@testing-library/jest-dom/vitest";

import ExperimentLeaderboard from "@/components/optimize/ExperimentLeaderboard";
import type { OptimizeTrialSummary } from "@/types/optimize";
import { gradientBg } from "@/utils/gradient";

let restoreOffsetHeight: PropertyDescriptor | undefined;
beforeAll(() => {
  restoreOffsetHeight = Object.getOwnPropertyDescriptor(HTMLElement.prototype, "offsetHeight");
  Object.defineProperty(HTMLElement.prototype, "offsetHeight", {
    configurable: true,
    get() { return this.getAttribute("role") === "grid" ? 500 : 24; },
  });
});
afterAll(() => {
  if (restoreOffsetHeight) {
    Object.defineProperty(HTMLElement.prototype, "offsetHeight", restoreOffsetHeight);
  } else {
    delete (HTMLElement.prototype as unknown as Record<string, unknown>).offsetHeight;
  }
});

// Three trials with distinct objective scores. The "best" depends on the
// objective DIRECTION: max → 2.0 on top, min → 0.5 on top.
const TRIALS: OptimizeTrialSummary[] = [
  { trial_id: 0, config: { "engine.max_positions": 5 }, objective: 1.0, status: "ok", metrics: { sharpe: { is: 1.0, oos: 0.8 } } },
  { trial_id: 1, config: { "engine.max_positions": 10 }, objective: 2.0, status: "ok", metrics: { sharpe: { is: 2.0, oos: 1.5 } } },
  { trial_id: 2, config: { "engine.max_positions": 15 }, objective: 0.5, status: "ok", metrics: { sharpe: { is: 0.5, oos: 0.4 } } },
];

function firstDataRowObjective(): string {
  const table = screen.getByTestId("experiment-leaderboard");
  const bodyRows = within(table).getAllByRole("row").slice(2); // skip 2 header rows
  const cells = within(bodyRows[0]).getAllByRole("cell");
  // columns: # | <param> | Objective | sharpe IS | sharpe OOS
  return cells[2].textContent ?? "";
}

describe("ExperimentLeaderboard objective direction (P2.8)", () => {
  it("defaults to HIGHEST objective on top when direction is max (default)", () => {
    render(<ExperimentLeaderboard trials={TRIALS} />);
    expect(firstDataRowObjective()).toBe("2.000");
  });

  it("defaults to LOWEST objective on top when direction is min", () => {
    render(<ExperimentLeaderboard trials={TRIALS} direction="min" />);
    expect(firstDataRowObjective()).toBe("0.500");
  });

  it("keeps a 5,000-trial optimization to a bounded DOM window", () => {
    const trials: OptimizeTrialSummary[] = Array.from({ length: 5_000 }, (_, trial_id) => ({
      trial_id,
      config: { "engine.max_positions": trial_id + 1 },
      objective: trial_id,
      status: "ok",
      metrics: { sharpe: { is: trial_id / 100, oos: trial_id / 200 } },
    }));
    render(<ExperimentLeaderboard trials={trials} />);
    const table = screen.getByTestId("experiment-leaderboard");
    const rows = within(table).getAllByRole("row");
    expect(rows.length).toBeGreaterThan(2);
    expect(rows.length).toBeLessThan(200);
  });
});

describe("ExperimentLeaderboard table look", () => {
  const ENGINE_TRIALS: OptimizeTrialSummary[] = [
    { trial_id: 0, config: { fast: 5 }, objective: 1.0, status: "ok", metrics: { MaxDD: { full: 12, is: 10, oos: null } } },
    { trial_id: 1, config: { fast: 10 }, objective: 2.0, status: "ok", metrics: { MaxDD: { full: 20, is: 15, oos: 25 } } },
  ];

  it("labels and formats engine metrics from the registry and shows a dash when missing", () => {
    render(<ExperimentLeaderboard trials={ENGINE_TRIALS} />);
    expect(screen.getByRole("columnheader", { name: /^Worst fall OOS/ })).toBeTruthy();
    expect(screen.getByText("20.0%")).toBeTruthy();
    expect(screen.getAllByText("—")).toHaveLength(1);
  });

  it("shades the objective by its direction and metrics by registry polarity", () => {
    render(<ExperimentLeaderboard trials={ENGINE_TRIALS} />);
    // max objective: 2.000 is best (green); MaxDD lower is better: 12.00% best.
    expect(screen.getByText("2.000").getAttribute("style")).toContain(gradientBg(1));
    expect(screen.getByText("1.000").getAttribute("style")).toContain(gradientBg(0));
    expect(screen.getByText("12.0%").getAttribute("style")).toContain(gradientBg(1));
    expect(screen.getByText("20.0%").getAttribute("style")).toContain(gradientBg(0));
  });
});
