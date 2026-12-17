import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import WFOStabilityPanel from "../WFOStabilityPanel";
import type { WfoStability } from "@/types/analysis";

const STABILITY: WfoStability = {
  parameter_drift: {
    "strategies.0.fast": [
      { window_index: 0, value: 5 },
      { window_index: 1, value: 7.5 },
    ],
  },
  winner_churn: { changes: 1, comparisons: 2, rate: 0.5 },
  wfe_distribution: { per_window: [], median: 0.8, q1: 0.6, q3: 1.0, iqr: 0.4 },
  window_status_counts: { completed: 2 },
};

describe("WFOStabilityPanel", () => {
  it("lists each parameter's chosen value by window in a sortable table", () => {
    render(<WFOStabilityPanel stability={STABILITY} />);
    const grid = screen.getByRole("grid", { name: "Parameter drift" });
    expect(grid.textContent).toContain("strategies.0.fast");
    expect(grid.textContent).toContain("0: 5 → 1: 7.50");
    expect(screen.getByText("50.0%")).toBeTruthy();
  });

  it("hides the drift table when no parameter drifted", () => {
    render(<WFOStabilityPanel stability={{ ...STABILITY, parameter_drift: {} }} />);
    expect(screen.queryByRole("grid")).toBeNull();
  });
});
