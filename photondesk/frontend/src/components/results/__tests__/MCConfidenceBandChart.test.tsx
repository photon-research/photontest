import { describe, it, expect, vi } from "vitest";
import { render, screen } from "@testing-library/react";

vi.mock("react-plotly.js/factory", () => ({
  default: () => {
    return function MockPlot(props: { data: unknown[] }) {
      return <div data-testid="plotly-chart" data-traces={JSON.stringify(props.data)} />;
    };
  },
}));
vi.mock("plotly.js-basic-dist-min", () => ({ default: {} }));

import MCConfidenceBandChart from "../MCConfidenceBandChart";
import type { PercentileCurves } from "@/types/analysis";

const MOCK_CURVES: PercentileCurves = {
  p5:  [100000, 99000, 98000],
  p25: [100000, 100000, 100500],
  p50: [100000, 101000, 102000],
  p75: [100000, 102000, 103500],
  p95: [100000, 103000, 106000],
};
const ORIGINAL = [100000, 101500, 103000];

describe("MCConfidenceBandChart", () => {
  it("renders a plotly chart", () => {
    render(
      <MCConfidenceBandChart
        percentileCurves={MOCK_CURVES}
        originalCurve={ORIGINAL}
        xLabel="Trade #"
      />
    );
    expect(screen.getByTestId("plotly-chart")).toBeTruthy();
  });

  it("creates traces for p5, p25, p50, p75, p95, and original", () => {
    render(
      <MCConfidenceBandChart
        percentileCurves={MOCK_CURVES}
        originalCurve={ORIGINAL}
        xLabel="Trade #"
      />
    );
    const chart = screen.getByTestId("plotly-chart");
    const traces = JSON.parse(chart.getAttribute("data-traces") || "[]");
    // Should have: p5, p25 (fill), p50, p75 (fill), p95, original = at least 6 traces
    expect(traces.length).toBeGreaterThanOrEqual(6);
  });

  it("original curve trace uses dashed line", () => {
    render(
      <MCConfidenceBandChart
        percentileCurves={MOCK_CURVES}
        originalCurve={ORIGINAL}
        xLabel="Trade #"
      />
    );
    const chart = screen.getByTestId("plotly-chart");
    const traces = JSON.parse(chart.getAttribute("data-traces") || "[]");
    const originalTrace = traces.find((t: { name?: string }) => t.name === "Original");
    expect(originalTrace).toBeTruthy();
    expect(originalTrace.line.dash).toBe("dash");
  });

  it("renders nothing message when percentile curves are null", () => {
    render(
      <MCConfidenceBandChart
        percentileCurves={null}
        originalCurve={null}
        xLabel="Trade #"
      />
    );
    expect(screen.getByText(/No simulation data/)).toBeTruthy();
  });
});
