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
type PlotProps = { layout: { yaxis?: { title?: { text?: string } } }; onRelayout: (e: unknown) => void; onHover: (e: unknown) => void; onClick: (e: unknown) => void };
/** The latest props of the equity chart (0) or the drawdown chart (1). */
const lastProps = (i: number): PlotProps => {
  const isDd = (p: PlotProps) => p.layout?.yaxis?.title?.text === "Drawdown %";
  return [...(plots as PlotProps[])].reverse().find((p) => (i === 1) === isDd(p))!;
};

describe("EquityCurve with a results period", () => {
  it("draws only the period's bars, rebased to 100 at the opening value", () => {
    const win = resolveWindow({ kind: "custom", start: "2020-01-06", end: "2020-01-07" }, SERIES)!;
    render(<EquityCurve script="s1" equitySeries={SERIES} window={win} />);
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
    // The backend counts the first bar from the 101,000 before it.
    const series = { ...SERIES, returns: { Combined: SERIES.curves.Combined.map((v, i, all) => v / (i ? all[i - 1] : 101000) - 1) } };
    const win = resolveWindow({ kind: "all" }, series)!;
    render(<EquityCurve script="s1" equitySeries={series} window={win} />);
    expect(traces(0)[0].y).toEqual(SERIES.curves.Combined);
    expect(traces(1)[0].y[0]).toBeCloseTo((100000 / 101000 - 1) * 100, 9);
  });

  it("measures a strategy's fall on the money it sizes from and keeps its dollars", () => {
    const A = "Strategy: A [alloc]";
    const B = "Strategy: B [alloc]";
    const series = {
      dates: SERIES.dates,
      curves: { Combined: SERIES.curves.Combined, [A]: [50000, 40000, 45000, 30000], [B]: [50000, 50000, 50000, 50000] },
      returns: { [A]: [0, -0.1, 95 / 90 - 1, 80 / 95 - 1], [B]: [0, 0, 0, 0] },
      strategy_percent: { [A]: { percent_base: "account" as const }, [B]: { percent_base: "account" as const } },
    };
    const { rerender } = render(<EquityCurve script="s1" equitySeries={series} />);
    expect(traces(0)[1].y).toEqual(series.curves[A]);
    expect(traces(1)[1].y[1]).toBeCloseTo(-10, 9);
    expect(screen.getByTestId("drawdown-base").textContent).toContain("percentages are of the account");
    // A part of the run is growth of 100, so it follows the same base.
    rerender(<EquityCurve script="s1" equitySeries={series} window={resolveWindow({ kind: "custom", start: "2020-01-06", end: "2020-01-07" }, series)!} />);
    expect(traces(0)[1].y[1]).toBeCloseTo((80000 / 90000) * 100, 9);
    // An older run keeps its numbers and says so.
    rerender(<EquityCurve script="s1" equitySeries={{ dates: series.dates, curves: series.curves }} />);
    expect(traces(1)[1].y[1]).toBeCloseTo(-20, 9);
    expect(screen.getByTestId("drawdown-base").textContent).toBe("Older run: strategy percentages were measured the earlier way");
  });

  it("reports a drag as a date range and a double-click as the whole run", () => {
    const onRangeChange = vi.fn();
    render(<EquityCurve script="s1" equitySeries={SERIES} onRangeChange={onRangeChange} />);
    act(() => lastProps(0).onRelayout({ "xaxis.range[0]": "2020-01-03 06:00:00", "xaxis.range[1]": "2020-01-06 18:00" }));
    expect(onRangeChange).toHaveBeenLastCalledWith(["2020-01-03", "2020-01-06"]);
    act(() => lastProps(1).onRelayout({ "xaxis.autorange": true }));
    expect(onRangeChange).toHaveBeenLastCalledWith(null);
    act(() => lastProps(0).onRelayout({ "yaxis.range[0]": 1 }));
    expect(onRangeChange).toHaveBeenCalledTimes(2);
  });

  it("switches the equity axis to log and names the hovered bar in the readout", () => {
    render(<EquityCurve script="s1" equitySeries={SERIES} />);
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
    const view = render(<EquityCurve script="s1" equitySeries={SERIES} />);
    act(() => lastProps(0).onHover({ points: [{ x: "2020-01-03" }] }));
    expect(JSON.parse(charts()[1].getAttribute("data-layout")!).shapes[0].x0).toBe("2020-01-03");
    const win = resolveWindow({ kind: "custom", start: "2020-01-06", end: "2020-01-07" }, SERIES)!;
    view.rerender(<EquityCurve script="s1" equitySeries={SERIES} window={win} />);
    expect(screen.getByTestId("chart-readout").querySelector("[data-readout='date']")!.textContent).toBe("2020-01-07");
    expect(JSON.parse(charts()[1].getAttribute("data-layout")!).shapes).toBeUndefined();
  });
});

describe("EquityCurve worst falls", () => {
  const FALLS = [{ number: 1, start: "2020-01-03", end: "2020-01-07" }];
  const shapes = (i: number) => JSON.parse(charts()[i].getAttribute("data-layout")!).shapes;

  it("draws a line at the first unseen day of a frozen script, when the period has it", () => {
    const { rerender } = render(<EquityCurve script="s1" equitySeries={SERIES} unseenFrom="2020-01-04" />);
    expect(shapes(0)).toHaveLength(1);
    expect(shapes(0)[0]).toMatchObject({ type: "line", x0: "2020-01-06", x1: "2020-01-06", label: { text: "unseen from here" } });
    rerender(<EquityCurve script="s1" equitySeries={SERIES} unseenFrom="2030-01-01" />);
    expect(shapes(0)).toBeUndefined();
  });

  it("shades simulated history on both charts, in the days that are shown", () => {
    const { rerender } = render(<EquityCurve script="s1" equitySeries={SERIES} simulatedUntil="2020-01-04" />);
    for (const i of [0, 1]) expect(shapes(i)[0]).toMatchObject({ type: "rect", x0: SERIES.dates[0], x1: "2020-01-03", label: { text: "simulated history" } });
    rerender(<EquityCurve script="s1" equitySeries={SERIES} simulatedUntil="2019-01-01" />);
    expect(shapes(0)).toBeUndefined();
  });

  it("shades the falls on both charts and keeps the cursor line next to them", () => {
    render(<EquityCurve script="s1" equitySeries={SERIES} falls={FALLS} />);
    for (const i of [0, 1]) {
      expect(shapes(i)).toHaveLength(1);
      expect(shapes(i)[0]).toMatchObject({ type: "rect", x0: "2020-01-03", x1: "2020-01-07", label: { text: "1" } });
    }
    act(() => lastProps(1).onHover({ points: [{ x: "2020-01-06" }] }));
    expect(shapes(0).map((s: { type: string }) => s.type)).toEqual(["rect", "line"]);
    expect(shapes(1).map((s: { type: string }) => s.type)).toEqual(["rect"]);
  });

  it("picks the fall under a click, and opens a trade outside one", () => {
    const onPickFall = vi.fn();
    const onSelectTrade = vi.fn();
    render(<EquityCurve script="s1" equitySeries={SERIES} falls={FALLS} onPickFall={onPickFall} onSelectTrade={onSelectTrade} />);
    act(() => lastProps(0).onClick({ points: [{ x: "2020-01-02" }] }));
    act(() => lastProps(0).onClick({ points: [{ x: "2020-01-02" }, { x: "2020-01-02", customdata: 4 }] }));
    // The second click of a double-click (back to the whole run).
    act(() => lastProps(0).onClick({ points: [{ x: "2020-01-06" }], event: { detail: 2 } }));
    expect(onPickFall).not.toHaveBeenCalled();
    expect(onSelectTrade).toHaveBeenCalledExactlyOnceWith(4);
    act(() => lastProps(1).onClick({ points: [{ x: "2020-01-03" }], event: { detail: 1 } }));
    expect(onPickFall).toHaveBeenCalledExactlyOnceWith(1);
  });

  it("inside a fall opens a trade only from its marker, not from its whole date", () => {
    const onPickFall = vi.fn();
    const onSelectTrade = vi.fn();
    render(<EquityCurve script="s1" equitySeries={SERIES} falls={FALLS} onPickFall={onPickFall} onSelectTrade={onSelectTrade} />);
    const target = { getBoundingClientRect: () => ({ top: 100, left: 50 }) };
    const xaxis = { d2p: () => 300 };
    const yaxis = { d2p: (v: number) => v };
    const points = [{ x: "2020-01-03" }, { x: "2020-01-03", y: 40, customdata: 4, xaxis, yaxis }, { x: "2020-01-03", y: 200, customdata: 7, xaxis, yaxis }];
    const click = (clientX: number, clientY: number) =>
      act(() => lastProps(0).onClick({ points, event: { detail: 1, clientX, clientY, target } }));
    click(350, 110);
    click(365, 300);
    expect(onPickFall.mock.calls).toEqual([[1], [1]]);
    expect(onSelectTrade).not.toHaveBeenCalled();
    click(353, 296);
    expect(onSelectTrade).toHaveBeenCalledExactlyOnceWith(7);
    expect(onPickFall).toHaveBeenCalledTimes(2);
  });

  it("a marker takes no tap from a fall where trades do not open (the phone)", () => {
    const onPickFall = vi.fn();
    render(<EquityCurve script="s1" equitySeries={SERIES} falls={FALLS} onPickFall={onPickFall} />);
    const target = { getBoundingClientRect: () => ({ top: 100, left: 50 }) };
    const marker = { x: "2020-01-03", y: 40, customdata: 4, xaxis: { d2p: () => 300 }, yaxis: { d2p: (v: number) => v } };
    act(() => lastProps(0).onClick({ points: [marker], event: { detail: 1, clientX: 350, clientY: 140, target } }));
    expect(onPickFall).toHaveBeenCalledExactlyOnceWith(1);
  });

  it("finds an intraday fall by the minutes Plotly reports", () => {
    const onPickFall = vi.fn();
    const dates = ["2020-01-02T10:00:00+00:00", "2020-01-02T11:00:00+00:00", "2020-01-02T12:00:00+00:00", "2020-01-03T00:00:00+00:00"];
    render(
      <EquityCurve script="s1"
        equitySeries={{ dates, curves: { Combined: [3, 2, 3, 4] } }}
        falls={[{ number: 2, start: dates[0], end: dates[2] }]}
        onPickFall={onPickFall}
      />,
    );
    for (const x of ["2020-01-02 10:00", "2020-01-02 12:00", "2020-01-03"]) act(() => lastProps(0).onClick({ points: [{ x }] }));
    expect(onPickFall).toHaveBeenCalledTimes(2);
  });
});

describe("EquityCurve missing benchmark values", () => {
  const series = {
    dates: SERIES.dates,
    curves: { Combined: [100000, 102000, 99000, 105000], "Benchmark: SPY": [null, null, 99000, 94050] as unknown as number[] },
  };

  it("leaves them out instead of drawing 0", () => {
    render(<EquityCurve script="s1" equitySeries={series} />);
    expect(traces(0)[1].y).toEqual([null, null, 99000, 94050]);
    expect(traces(1)[1].y.slice(0, 3)).toEqual([null, null, 0]);
    expect(traces(1)[1].y[3]).toBeCloseTo(-5, 9);
    // A break in the line, not a bridge over the hole.
    expect(traces(0)[1].connectgaps).toBeUndefined();
  });

  it("starts a line without an opening value level with the run", () => {
    const win = resolveWindow({ kind: "custom", start: "2020-01-03", end: "2020-01-07" }, series)!;
    render(<EquityCurve script="s1" equitySeries={series} window={win} />);
    const [own, bench] = traces(0);
    expect(bench.y[0]).toBeNull();
    expect(bench.y[1]).toBeCloseTo(own.y[1], 9);
    expect(bench.y[2]).toBeCloseTo(own.y[1] * 0.95, 9);
  });
});

describe("EquityCurve benchmark bought inside the period", () => {
  it("starts at 100, not at the profit the run already had", () => {
    const series = {
      dates: SERIES.dates,
      curves: { Combined: [100000, 100000, 110000, 121000], "Benchmark: SPY": [null, null, 100000, 105000] as unknown as number[] },
    };
    const win = resolveWindow({ kind: "custom", start: SERIES.dates[1], end: SERIES.dates[3] }, series)!;
    render(<EquityCurve script="s1" equitySeries={series} window={win} />);
    const y = traces(0)[1].y;
    expect(y[0]).toBeNull();
    expect(y[1]).toBeCloseTo(100, 9);
    expect(y[2]).toBeCloseTo(105, 9);
  });
});

describe("EquityCurve legend", () => {
  it("names every curve above the chart and hides one in both panes", () => {
    render(<EquityCurve script="s1" equitySeries={SERIES} baseline={{ name: "Baseline #7", dates: SERIES.dates, values: [1, 2, 3, 4], earned: { returns: [0, 1, 0.5, 0.3], added: false } }} />);
    const row = screen.getByRole("group", { name: "Curves shown" });
    expect([...row.querySelectorAll("button")].map((b) => b.textContent)).toEqual(["Account", "Benchmark", "Baseline #7"]);
    expect(JSON.parse(charts()[0].getAttribute("data-layout")!).showlegend).toBe(false);
    const visible = (i: number) => Object.fromEntries(traces(i).map((t: { name: string; visible: boolean }) => [t.name, t.visible]));
    const button = screen.getByRole("button", { name: "Benchmark" });
    fireEvent.click(button);
    expect(button.getAttribute("aria-pressed")).toBe("false");
    expect(visible(0)).toEqual({ "Baseline #7": true, Account: true, Benchmark: false });
    expect(visible(1)).toEqual({ Account: true, Benchmark: false });
    fireEvent.click(button);
    expect(visible(1)).toEqual({ Account: true, Benchmark: true });
  });
});
