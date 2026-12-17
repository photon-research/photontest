import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent, act } from "@testing-library/react";

// The mock keeps each chart's props so a test can fire Plotly events.
const { plots } = vi.hoisted(() => ({ plots: [] as Record<string, unknown>[] }));
vi.mock("@/plotly", () => ({
  Plot: function MockPlot(props: Record<string, unknown>) {
    plots.push(props);
    return <div data-testid="plotly-chart" data-traces={JSON.stringify(props.data)} data-layout={JSON.stringify(props.layout)} />;
  },
  Plotly: { Plots: { resize: vi.fn() } },
}));

import EquityCurve from "../EquityCurve";
import { resolveWindow } from "@/utils/resultPeriod";

const SERIES = {
  dates: ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"],
  curves: { Combined: [100000, 102000, 99000, 105000], Benchmark: [50, 51, 52, 50] },
};
const charts = () => screen.getAllByTestId("plotly-chart");
const traces = (i: number) => JSON.parse(charts()[i].getAttribute("data-traces") || "[]");
type PlotProps = { layout: { yaxis?: { title?: { text?: string } } }; onRelayout: (e: unknown) => void; onHover: (e: unknown) => void };
/** The latest props of the equity chart (0) or the drawdown chart (1). */
const lastProps = (i: number): PlotProps => {
  const isDd = (p: PlotProps) => p.layout?.yaxis?.title?.text === "Drawdown %";
  return [...(plots as PlotProps[])].reverse().find((p) => (i === 1) === isDd(p))!;
};

describe("EquityCurve with a results period", () => {
  it("draws only the period's bars, rebased to 100 at the opening value", () => {
    const win = resolveWindow({ kind: "custom", start: "2020-01-06", end: "2020-01-07" }, SERIES, 100000)!;
    render(<EquityCurve equitySeries={SERIES} window={win} />);
    const eq = traces(0);
    expect(eq[0].x).toEqual(["2020-01-06", "2020-01-07"]);
    expect(eq[0].y[0]).toBeCloseTo((99000 / 102000) * 100, 9);
    expect(eq[0].y[1]).toBeCloseTo((105000 / 102000) * 100, 9);
    expect(eq[1].y[0]).toBeCloseTo((52 / 51) * 100, 9);
    // Drawdown from the opening peak (102000).
    expect(traces(1)[0].y[0]).toBeCloseTo((99000 / 102000 - 1) * 100, 9);
    expect(JSON.parse(charts()[0].getAttribute("data-layout")!).yaxis.title.text).toBe("Growth of 100 from 2020-01-06");
  });

  it("keeps money values for the whole run, the first drawdown peak at the initial capital", () => {
    const win = resolveWindow({ kind: "all" }, SERIES, 101000)!;
    render(<EquityCurve equitySeries={SERIES} window={win} />);
    expect(traces(0)[0].y).toEqual(SERIES.curves.Combined);
    expect(traces(1)[0].y[0]).toBeCloseTo((100000 / 101000 - 1) * 100, 9);
  });

  it("reports a drag as a date range and a double-click as the whole run", () => {
    const onRangeChange = vi.fn();
    render(<EquityCurve equitySeries={SERIES} onRangeChange={onRangeChange} />);
    act(() => lastProps(0).onRelayout({ "xaxis.range[0]": "2020-01-03 06:00:00", "xaxis.range[1]": "2020-01-06 18:00" }));
    expect(onRangeChange).toHaveBeenLastCalledWith(["2020-01-03", "2020-01-06"]);
    act(() => lastProps(1).onRelayout({ "xaxis.autorange": true }));
    expect(onRangeChange).toHaveBeenLastCalledWith(null);
    act(() => lastProps(0).onRelayout({ "yaxis.range[0]": 1 }));
    expect(onRangeChange).toHaveBeenCalledTimes(2);
  });

  it("switches the equity axis to log and names the hovered bar in the readout", () => {
    render(<EquityCurve equitySeries={SERIES} />);
    const readout = screen.getByTestId("chart-readout");
    expect(readout.querySelector("[data-readout='date']")!.textContent).toBe("2020-01-07");
    fireEvent.click(screen.getByRole("radio", { name: "Log" }));
    expect(JSON.parse(charts()[0].getAttribute("data-layout")!).yaxis.type).toBe("log");
    act(() => lastProps(1).onHover({ points: [{ x: "2020-01-06" }] }));
    expect(readout.querySelector("[data-readout='date']")!.textContent).toBe("2020-01-06");
    // The other chart (equity) shows a cursor line at that date; the hovered one does not.
    expect(JSON.parse(charts()[0].getAttribute("data-layout")!).shapes[0].x0).toBe("2020-01-06");
    expect(JSON.parse(charts()[1].getAttribute("data-layout")!).shapes).toBeUndefined();
    expect(readout.querySelector("[data-readout='equity']")!.textContent).toBe((99000).toLocaleString());
    expect(readout.querySelector("[data-readout='drawdown']")!.textContent).toBe(`${((99000 / 102000 - 1) * 100).toFixed(2)}%`);
  });

  it("forgets the hovered bar when the period changes", () => {
    const view = render(<EquityCurve equitySeries={SERIES} />);
    act(() => lastProps(0).onHover({ points: [{ x: "2020-01-03" }] }));
    expect(JSON.parse(charts()[1].getAttribute("data-layout")!).shapes[0].x0).toBe("2020-01-03");
    const win = resolveWindow({ kind: "custom", start: "2020-01-06", end: "2020-01-07" }, SERIES, 100000)!;
    view.rerender(<EquityCurve equitySeries={SERIES} window={win} />);
    expect(screen.getByTestId("chart-readout").querySelector("[data-readout='date']")!.textContent).toBe("2020-01-07");
    expect(JSON.parse(charts()[1].getAttribute("data-layout")!).shapes).toBeUndefined();
  });
});
