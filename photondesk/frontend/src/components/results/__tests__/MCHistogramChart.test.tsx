import { describe, it, expect, vi } from "vitest";
import { render, screen } from "@testing-library/react";

vi.mock("react-plotly.js/factory", () => ({
  default: () => {
    return function MockPlot(props: { data: unknown[] }) {
      return <div data-testid="plotly-histogram" data-traces={JSON.stringify(props.data)} />;
    };
  },
}));
vi.mock("plotly.js-basic-dist-min", () => ({ default: {} }));

import MCHistogramChart from "../MCHistogramChart";

const MOCK_VALUES = Array.from({ length: 100 }, (_, i) => 0.5 + (i / 100) * 2);

describe("MCHistogramChart", () => {
  it("renders a histogram chart", () => {
    render(
      <MCHistogramChart
        values={MOCK_VALUES}
        originalValue={1.15}
        originalPercentile={72}
        metricName="Sharpe"
        format={(v) => v.toFixed(2)}
      />
    );
    expect(screen.getByTestId("plotly-chart")).toBeTruthy();
  });

  it("includes a histogram trace and a vertical line trace", () => {
    render(
      <MCHistogramChart
        values={MOCK_VALUES}
        originalValue={1.15}
        originalPercentile={72}
        metricName="Sharpe"
        format={(v) => v.toFixed(2)}
      />
    );
    const chart = screen.getByTestId("plotly-chart");
    const traces = JSON.parse(chart.getAttribute("data-traces") || "[]");
    expect(traces.length).toBeGreaterThanOrEqual(2);
    const histTrace = traces.find((t: { type?: string }) => t.type === "histogram");
    expect(histTrace).toBeTruthy();
  });

  it("displays metric name", () => {
    render(
      <MCHistogramChart
        values={MOCK_VALUES}
        originalValue={1.15}
        originalPercentile={72}
        metricName="Sharpe"
        format={(v) => v.toFixed(2)}
      />
    );
    expect(screen.getByText("Sharpe")).toBeTruthy();
  });

  it("displays percentile rank", () => {
    render(
      <MCHistogramChart
        values={MOCK_VALUES}
        originalValue={1.15}
        originalPercentile={72}
        metricName="Sharpe"
        format={(v) => v.toFixed(2)}
      />
    );
    expect(screen.getByText(/72/)).toBeTruthy();
  });

  it("renders nothing when values empty", () => {
    render(
      <MCHistogramChart
        values={[]}
        originalValue={0}
        originalPercentile={0}
        metricName="Sharpe"
        format={(v) => v.toFixed(2)}
      />
    );
    expect(screen.queryByTestId("plotly-chart")).toBeNull();
  });
});
