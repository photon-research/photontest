import { describe, it, expect, vi } from "vitest";
import { render, screen } from "@testing-library/react";

// Mock Plotly — it needs real DOM APIs unavailable in happy-dom
vi.mock("react-plotly.js/factory", () => ({
  default: () => {
    return function MockPlot(props: { data: unknown[] }) {
      return <div data-testid="plotly-chart" data-traces={JSON.stringify(props.data)} />;
    };
  },
}));
vi.mock("plotly.js-basic-dist-min", () => ({ default: {} }));

import MonthlyTab, { exitReasonRows } from "../MonthlyTab";
import type { EquitySeries, TradeRecord } from "@/types/run";
import { resolveWindow } from "@/utils/resultPeriod";

// Daily data over `days` calendar days with a deterministic wiggle.
function makeSeries(days: number): EquitySeries {
  const dates: string[] = [];
  const values: number[] = [];
  let equity = 100000;
  for (let i = 0; i < days; i++) {
    const d = new Date(Date.UTC(2020, 0, 2 + i));
    dates.push(d.toISOString().slice(0, 10));
    equity *= 1 + Math.sin(i / 7) * 0.004 + 0.0003;
    values.push(equity);
  }
  return { dates, curves: { Combined: values } };
}

const traces = (i: number) => JSON.parse(screen.getAllByTestId("plotly-chart")[i].getAttribute("data-traces") || "[]");

const trade = (exit: number, pnl: number, kind?: string): TradeRecord => ({
  symbol: "SPY", side: "long", entry_date: exit - 1, exit_date: exit, entry_date_idx: exit - 1, exit_date_idx: exit,
  entry_price: 100, exit_price: 101, pnl, pnl_pct: pnl / 1000, bars_held: 1, ...(kind ? { exit_kind: kind } : {}),
} as TradeRecord);

describe("MonthlyTab", () => {
  it("shows the heatmap, exit reasons and the return distribution", () => {
    render(<MonthlyTab equitySeries={makeSeries(400)} trades={[trade(5, 10, "market")]} />);
    expect(screen.getByText("Monthly Returns")).toBeTruthy();
    expect(screen.getByText("Exit reasons")).toBeTruthy();
    expect(screen.getByText("Return Distribution")).toBeTruthy();
    expect(traces(0)[0].type).toBe("heatmap");
  });

  it("renders empty state when no equity data", () => {
    render(<MonthlyTab equitySeries={null} />);
    expect(screen.getByText(/No chart data/)).toBeTruthy();
  });

  // X18: the monthly heatmap carries a per-year total ("Year") column.
  it("appends a Year column that compounds the year's months", () => {
    render(<MonthlyTab equitySeries={makeSeries(730)} />);
    const trace = traces(0)[0];
    expect(trace.x[trace.x.length - 1]).toBe("Year");
    expect(trace.x).toHaveLength(13);
    for (const row of trace.z as (number | null)[][]) {
      const months = row.slice(0, 12).filter((v): v is number => v !== null);
      const compounded = months.reduce((g, r) => g * (1 + r), 1) - 1;
      expect(row[12]).toBeCloseTo(compounded, 12);
    }
  });

  it("shows only the period's months, measured from the equity before it", () => {
    const series = makeSeries(730);
    const win = resolveWindow({ kind: "custom", start: "2021-03-01", end: "2021-06-30" }, series)!;
    render(<MonthlyTab equitySeries={series} window={win} />);
    const trace = traces(0)[0];
    expect(trace.y).toEqual(["2021"]);
    const row = trace.z[0] as (number | null)[];
    expect(row.slice(0, 2)).toEqual([null, null]);
    expect(row.slice(6, 12).every((v: number | null) => v === null)).toBe(true);
    const curve = series.curves.Combined;
    // The months compound to the period's return from its opening value.
    expect(row[12]).toBeCloseTo(curve[win.i1] / win.opening - 1, 12);
  });

  it("counts exit reasons of the trades that close in the period", () => {
    const series = makeSeries(100);
    const trades = [trade(5, 10, "market"), trade(50, -5, "stop"), trade(60, 7, "stop"), trade(99, 1, "eod"), trade(70, 2)];
    expect(exitReasonRows(trades)).toEqual([
      { reason: "Stop", trades: 2, pnl: 2, wins: 1 },
      { reason: "Exit rule", trades: 1, pnl: 10, wins: 1 },
      { reason: "End of data", trades: 1, pnl: 1, wins: 1 },
      { reason: "Not recorded", trades: 1, pnl: 2, wins: 1 },
    ]);
    const win = resolveWindow({ kind: "custom", start: series.dates[40], end: series.dates[65] }, series)!;
    render(<MonthlyTab equitySeries={series} trades={trades} window={win} />);
    const bars = traces(1)[0];
    expect(bars.y).toEqual(["Stop"]);
    expect(bars.x).toEqual([2]);
  });
});
