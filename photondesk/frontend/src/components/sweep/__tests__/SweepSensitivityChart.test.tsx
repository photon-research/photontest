import { describe, it, expect, vi } from "vitest";
import { render, screen } from "@testing-library/react";

// Mock Plotly — it needs real DOM APIs unavailable in happy-dom.
vi.mock("react-plotly.js/factory", () => ({
  default: () => {
    return function MockPlot(props: { data: unknown[] }) {
      return <div data-testid="plotly-chart" data-traces={JSON.stringify(props.data)} />;
    };
  },
}));
vi.mock("plotly.js-basic-dist-min", () => ({ default: {} }));

import SweepSensitivityChart from "../SweepSensitivityChart";
import type { SweepRunResult } from "@/types/sweep";

function run(params: Record<string, number | string>, metrics: Record<string, number> | null): SweepRunResult {
  return { run_id: Math.random().toString(36).slice(2), run_number: 1, status: "completed", params, metrics, duration_ms: 100 };
}

describe("SweepSensitivityChart", () => {
  it("renders a line chart for a single swept parameter", () => {
    const path = "strategies.0.max_positions";
    const runs = [
      run({ [path]: 3 }, { Sharpe: 1.5 }),
      run({ [path]: 5 }, { Sharpe: 1.8 }),
      run({ [path]: 10 }, { Sharpe: 1.2 }),
    ];
    render(<SweepSensitivityChart runs={runs} paramPaths={[path]} metric="Sharpe" />);
    const chart = screen.getByTestId("plotly-chart");
    const traces = JSON.parse(chart.getAttribute("data-traces")!);
    expect(traces[0].type).toBe("scatter");
    expect(traces[0].y).toEqual([1.5, 1.8, 1.2]);
  });

  it("renders a heatmap for two swept parameters", () => {
    const pa = "a";
    const pb = "b";
    const runs = [
      run({ [pa]: 1, [pb]: 1 }, { Sharpe: 1.0 }),
      run({ [pa]: 2, [pb]: 1 }, { Sharpe: 1.4 }),
      run({ [pa]: 1, [pb]: 2 }, { Sharpe: 0.9 }),
      run({ [pa]: 2, [pb]: 2 }, { Sharpe: 1.7 }),
    ];
    render(<SweepSensitivityChart runs={runs} paramPaths={[pa, pb]} metric="Sharpe" />);
    const chart = screen.getByTestId("plotly-chart");
    const traces = JSON.parse(chart.getAttribute("data-traces")!);
    expect(traces[0].type).toBe("heatmap");
    expect(traces[0].z).toEqual([
      [1.0, 1.4],
      [0.9, 1.7],
    ]);
  });

  it("renders a fallback message (no chart) for 3+ swept parameters", () => {
    const runs = [run({ a: 1, b: 1, c: 1 }, { Sharpe: 1 })];
    render(<SweepSensitivityChart runs={runs} paramPaths={["a", "b", "c"]} metric="Sharpe" />);
    expect(screen.queryByTestId("plotly-chart")).toBeNull();
    expect(screen.getByText(/sensitivity view/i)).toBeTruthy();
  });

  it("shows the objective metric label in the heading", () => {
    const path = "p";
    const runs = [run({ [path]: 1 }, { Sharpe: 1 }), run({ [path]: 2 }, { Sharpe: 2 })];
    render(<SweepSensitivityChart runs={runs} paramPaths={[path]} metric="Sharpe" />);
    expect(screen.getByText(/Sharpe/)).toBeTruthy();
  });
});
