import { describe, it, expect, vi } from "vitest";
import { render, screen } from "@testing-library/react";

vi.mock("react-plotly.js/factory", () => ({
  default: () => {
    return function MockPlot(props: { data: unknown[]; layout?: { shapes?: unknown[] } }) {
      return (
        <div
          data-testid="plotly-chart"
          data-traces={JSON.stringify(props.data)}
          data-shapes={JSON.stringify(props.layout?.shapes ?? [])}
        />
      );
    };
  },
}));
vi.mock("plotly.js-basic-dist-min", () => ({ default: {} }));

import WFEquityChart from "../WFEquityChart";

describe("WFEquityChart", () => {
  it("renders two equity curves (WF and full sample)", () => {
    render(
      <WFEquityChart
        oosEquity={{ dates: ["2020-01-02", "2020-01-03"], values: [100000, 101000] }}
        fullSampleEquity={{ dates: ["2020-01-02", "2020-01-03"], values: [100000, 100500] }}
        windows={[]}
      />
    );
    const chart = screen.getByTestId("plotly-chart");
    const traces = JSON.parse(chart.getAttribute("data-traces") || "[]");
    expect(traces.length).toBeGreaterThanOrEqual(2);
  });

  it("renders nothing when data is null", () => {
    render(<WFEquityChart oosEquity={null} fullSampleEquity={null} windows={[]} />);
    expect(screen.getByText(/No rolling OOS data/)).toBeTruthy();
  });

  it("renders the OOS curve and window shading when only OOS equity is present", () => {
    render(
      <WFEquityChart
        oosEquity={{ dates: ["2020-01-02", "2020-01-03"], values: [100000, 101000] }}
        fullSampleEquity={null}
        windows={[
          {
            window_number: 1,
            is_start: "2019-01-02",
            is_end: "2019-12-31",
            oos_start: "2020-01-02",
            oos_end: "2020-01-03",
            oos_return: 0.01,
            oos_sharpe: 1.2,
            oos_max_dd: -0.02,
            oos_trades: 5,
            profitable: true,
          },
        ]}
      />
    );
    expect(screen.queryByText(/No rolling OOS data/)).toBeNull();
    const chart = screen.getByTestId("plotly-chart");
    const traces = JSON.parse(chart.getAttribute("data-traces") || "[]") as { name: string }[];
    expect(traces.some((t) => t.name === "Rolling OOS")).toBe(true);
    expect(traces.some((t) => t.name === "Full Sample")).toBe(false);
    const shapes = JSON.parse(chart.getAttribute("data-shapes") || "[]");
    expect(shapes.length).toBe(1);
  });
});
