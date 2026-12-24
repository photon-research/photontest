import { describe, it, expect, vi } from "vitest";
import { cleanup, render, screen, fireEvent } from "@testing-library/react";
import AnalysisPanel, { axisFormat, pointSizes, type AnalysisItem } from "../AnalysisPanel";
import { DEFAULT_SIDE_PANEL, type SidePanelState } from "@/stores/compareStore";
import { resolveRegistry } from "@/utils/metricRegistry";
import type { MetricUnit } from "@/types/compare";

const REGISTRY = resolveRegistry({
  groups: ["Return", "Risk", "Trade"],
  metrics: ([
    ["CAGR", "CAGR", "Return", "fraction", "higher"],
    ["Volatility", "Volatility", "Risk", "pct", "lower"],
    ["Sharpe", "Sharpe", "Risk", "ratio", "higher"],
    ["Expectancy", "Expectancy", "Trade", "pct", "higher"],
  ] as [string, string, string, MetricUnit, "higher" | "lower"][]).map(([key, label, group, unit, dir], order) => ({
    key, label, group, unit, good_direction: dir, description: "", order,
  })),
});

const items: AnalysisItem[] = [
  { key: "a", label: "Rotation A", color: "#111111", focused: false, metrics: { CAGR: 0.12, Volatility: 9.5, Sharpe: 1.3, Expectancy: 0.6 } },
  { key: "b", label: "Rotation B", color: "#222222", focused: true, metrics: { CAGR: 0.05, Volatility: 4.0, Sharpe: 1.1, Expectancy: -0.2 } },
  { key: "c", label: "Mean Rev C", color: "#333333", focused: false, metrics: { CAGR: null, Volatility: 3.0, Sharpe: null, Expectancy: 0.1 } },
];

function renderPanel(state: Partial<SidePanelState> = {}) {
  const onChange = vi.fn();
  const onFocusItem = vi.fn();
  render(
    <AnalysisPanel
      state={{ ...DEFAULT_SIDE_PANEL, ...state }}
      onChange={onChange}
      registry={REGISTRY}
      items={items}
      periodSeries={[
        { key: "a", label: "Rotation A", color: "#111111", focused: false, periods: ["2020", "2021"], values: [5, -2] },
        { key: "b", label: "Rotation B", color: "#222222", focused: false, periods: ["2020", "2021"], values: [3, 1] },
      ]}
      freq="Y"
      onFreqChange={vi.fn()}
      onFocusItem={onFocusItem}
      chartRef={{ current: null }}
      noun="strategies"
    />,
  );
  const chart = screen.getByTestId("plotly-chart");
  return {
    onChange,
    onFocusItem,
    chart,
    traces: JSON.parse(chart.getAttribute("data-traces")!) as Record<string, unknown>[],
    layout: JSON.parse(chart.getAttribute("data-layout")!) as Record<string, Record<string, unknown>>,
  };
}

describe("AnalysisPanel", () => {
  it("period returns: one bar series per item in its colour", () => {
    const { traces } = renderPanel({ kind: "periods" });
    expect(traces).toHaveLength(2);
    expect(traces.map((t) => (t.marker as { color: string }).color)).toEqual(["#111111", "#222222"]);
    expect(traces[0].y).toEqual([5, -2]);
  });

  it("metric bars: one bar per row in the row colour, percent axis for a fraction metric", () => {
    const { traces, layout } = renderPanel({ kind: "metric", metric: "CAGR" });
    expect(traces).toHaveLength(1);
    expect(traces[0].x).toEqual(["Rotation A", "Rotation B"]); // missing values are left out
    expect(traces[0].y).toEqual([0.12, 0.05]);
    expect((traces[0].marker as { color: string[] }).color).toEqual(["#111111", "#222222"]);
    expect(layout.yaxis.tickformat).toBe(".1%");
  });

  it("scatter defaults to Volatility × CAGR sized by Expectancy, with a legend and full tooltips", () => {
    const { traces, layout } = renderPanel({ kind: "scatter" });
    expect(traces.map((t) => t.name)).toEqual(["Rotation A", "Rotation B"]);
    expect(layout.showlegend as unknown).toBe(true);
    const [a, b] = traces as { x: number[]; y: number[]; marker: { size: number; symbol: string; color: string }; hovertemplate: string; customdata: string[][] }[];
    expect([a.x[0], a.y[0]]).toEqual([9.5, 0.12]);
    expect(a.marker.color).toBe("#111111");
    expect(a.marker.size).toBeGreaterThan(b.marker.size);
    expect(b.marker.symbol).toBe("circle-open"); // negative expectancy
    expect(a.hovertemplate).toContain("Volatility");
    expect(a.hovertemplate).toContain("CAGR");
    expect(a.hovertemplate).toContain("Expectancy");
    expect(a.customdata[0].slice(1)).toEqual(["9.50%", "12.0%", "0.60%"]);
    expect(layout.xaxis.ticksuffix).toBe("%");
    expect(layout.yaxis.tickformat).toBe(".1%");
  });

  it("period labels are capped so they cannot collide; the scatter legend sits below the axis title", () => {
    const periods = renderPanel({ kind: "periods" }).layout;
    expect(periods.xaxis.tickangle).toBe(0);
    expect(periods.xaxis.nticks).toBeGreaterThan(0);
    cleanup();
    const scatter = renderPanel({ kind: "scatter" }).layout;
    expect(scatter.legend.yref).toBe("container");
    expect(scatter.legend.yanchor).toBe("bottom");
    expect(scatter.xaxis.automargin).toBe(true);
  });

  it("clicking a point focuses that row", () => {
    const { chart, onFocusItem } = renderPanel({ kind: "scatter" });
    chart.setAttribute("data-click-event", JSON.stringify({ points: [{ customdata: ["b", "4.00%", "5.00%", "-0.20%"] }] }));
    fireEvent.click(chart);
    expect(onFocusItem).toHaveBeenCalledWith("b");
  });

  it("switches chart type and closes", () => {
    const { onChange } = renderPanel();
    fireEvent.click(screen.getByRole("radio", { name: "Scatter" }));
    expect(onChange).toHaveBeenCalledWith({ kind: "scatter" });
    fireEvent.click(screen.getByRole("button", { name: "Close chart panel" }));
    expect(onChange).toHaveBeenCalledWith({ open: false });
  });

  it("changes a scatter axis metric", () => {
    const { onChange } = renderPanel({ kind: "scatter" });
    fireEvent.change(screen.getByLabelText("Scatter X metric"), { target: { value: "Sharpe" } });
    expect(onChange).toHaveBeenCalledWith({ x: "Sharpe" });
  });
});

describe("axis and size helpers", () => {
  it("formats axes by stored unit", () => {
    const meta = (unit?: MetricUnit) => ({ key: "k", label: "k", group: "", polarity: "neutral" as const, description: "", format: String, fileLabel: "k", fileFormat: String, unit });
    expect(axisFormat(meta("fraction"))).toEqual({ tickformat: ".1%" });
    expect(axisFormat(meta("pct")).ticksuffix).toBe("%");
    expect(axisFormat(meta("ratio")).tickformat).toBe(".2~f");
    expect(axisFormat(meta()).tickformat).toBe(".2~f");
  });

  it("sizes points by |value| with a floor for missing values", () => {
    const [big, small, missing] = pointSizes([4, -1, null]);
    expect(big).toBeGreaterThan(small);
    expect(missing).toBeLessThan(small);
  });
});
