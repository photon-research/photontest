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

describe("Correlation of runs", () => {
  const wave = (shift: number, noise = 0) => Array.from({ length: 30 }, (_, i) => Math.sin(i + shift) / 100 + (i % 2 ? noise : -noise));
  const days = Array.from({ length: 30 }, (_, i) => `2024-01-${String(i + 1).padStart(2, "0")}`);
  const show = (returns: Record<string, number[]>, count = 30) => render(
    <AnalysisPanel state={{ ...DEFAULT_SIDE_PANEL, kind: "correlation" }} onChange={vi.fn()} registry={REGISTRY} items={items} periodSeries={[]} freq="Y"
      onFreqChange={vi.fn()} onFocusItem={vi.fn()} chartRef={{ current: null }} noun="runs" correlation={{ days: days.slice(0, count), returns }} />,
  );

  it("shows the runs in their order, the days behind it, and names the closest pair above 0.7", () => {
    show({ "Trend #12": wave(0), "Bonds #7": wave(1.6), "Trend #15": wave(0, 0.002) });
    expect(screen.getAllByRole("columnheader").map((h) => h.textContent)).toEqual(["Correlation", "Trend #12", "Bonds #7", "Trend #15"]);
    expect(screen.getByText(/^Trend #12 and Trend #15 are nearly the same bet: 0\.9\d\.$/)).toBeTruthy();
    expect(screen.getByText(/^Daily returns on the 30 days that all 3 runs trade, 2024-01-01 to 2024-01-30\./)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Export chart" }));
    expect(screen.getAllByRole("menuitem").map((m) => m.textContent)).toEqual(["Save data CSV"]); // a table is no picture
  });

  it("names no pair when none is alike, and says when there is too little to compare", () => {
    const { unmount } = show({ A: wave(0), B: wave(1.6) });
    expect(screen.getByRole("table")).toBeTruthy();
    expect(screen.queryByText(/nearly the same bet/)).toBeNull();
    unmount();
    const few = show({ A: wave(0).slice(0, 12), B: wave(1).slice(0, 12) }, 12);
    expect(screen.getByText("Too few days to compare: both runs trade on 12 of them in this period.")).toBeTruthy();
    few.unmount();
    show({ A: wave(0) });
    expect(screen.getByText("Select a second run to see how alike they are.")).toBeTruthy();
  });
});

describe("AnalysisPanel", () => {
  it("strategies have no Correlation here: a choice made for runs shows their period returns", () => {
    const { traces } = renderPanel({ kind: "correlation" });
    expect(traces).toHaveLength(2);
    expect(screen.queryByRole("radio", { name: "Correlation" })).toBeNull();
  });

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
