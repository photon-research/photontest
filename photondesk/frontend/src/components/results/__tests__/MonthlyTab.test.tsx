import { describe, it, expect, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";

// Mock Plotly — it needs real DOM APIs unavailable in happy-dom
vi.mock("react-plotly.js/factory", () => ({
  default: () => {
    return function MockPlot(props: { data: unknown[] }) {
      return <div data-testid="plotly-chart" data-traces={JSON.stringify(props.data)} />;
    };
  },
}));
vi.mock("plotly.js-basic-dist-min", () => ({ default: {} }));
vi.mock("@/utils/csv", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/utils/csv")>()),
  downloadCsv: vi.fn(),
}));

import { downloadCsv } from "@/utils/csv";
import MonthlyTab, { exitReasonRows } from "../MonthlyTab";
import MonthlyHeatmap from "../MonthlyHeatmap";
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

  it("leaves the table to another page with heatmap={false}", () => {
    const series = makeSeries(400);
    const { unmount } = render(<MonthlyTab equitySeries={series} trades={[trade(5, 10, "market")]} heatmap={false} />);
    expect(screen.queryByText("Monthly Returns")).toBeNull();
    expect(screen.getByText("Exit reasons")).toBeTruthy();
    expect(screen.getByText("Return Distribution")).toBeTruthy();
    unmount();
    render(<MonthlyHeatmap equitySeries={series} window={null} />);
    expect(screen.getAllByTestId("plotly-chart")).toHaveLength(1);
    expect(traces(0)[0].type).toBe("heatmap");
    // Narrow pages scroll the table sideways with a finger, at a readable size.
    expect(traces(0)[0].textfont.size).toBe(10);
    expect(document.querySelector(".overflow-x-auto > [data-chart-box]")).toBeTruthy();
    // The table grows with its title and switch.
    fireEvent.click(screen.getByRole("button", { name: "Enlarge chart" }));
    expect(document.querySelector("[data-enlarged]")!.textContent).toContain("Monthly Returns");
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
    // The last row is the average of the years.
    for (const row of (trace.z as (number | null)[][]).slice(0, -1)) {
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
    expect(trace.y).toEqual(["2021", "Average"]);
    const row = trace.z[0] as (number | null)[];
    expect(row.slice(0, 2)).toEqual([null, null]);
    expect(row.slice(6, 12).every((v: number | null) => v === null)).toBe(true);
    const curve = series.curves.Combined;
    // The months compound to the period's return from its opening value.
    expect(row[12]).toBeCloseTo(curve[win.i1] / win.opening - 1, 12);
  });

  it("leaves trades that are not in the account out of the exit reasons", () => {
    const trades = [trade(5, 10, "market"), { ...trade(6, 99, "market"), is_tracker: true }];
    render(<MonthlyTab equitySeries={makeSeries(400)} trades={trades} heatmap={false} />);
    expect(traces(0)[0].x).toEqual([1]);
    expect(traces(0)[0].text[0]).toContain("1 trades · P&L +10");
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

describe("MonthlyTab averages and benchmark", () => {
  // One bar at each month's end from Dec 2019 (the opening value) to Mar 2021,
  // plus the first bar of 2020 and 2021, so only 2020 is a full year.
  const dates = [
    "2019-12-31", "2020-01-02", "2020-01-31", "2020-02-28", "2020-03-31", "2020-04-30", "2020-05-29", "2020-06-30", "2020-07-31",
    "2020-08-31", "2020-09-30", "2020-10-30", "2020-11-30", "2020-12-31", "2021-01-04", "2021-01-29", "2021-02-26", "2021-03-31",
  ];
  // January 10%, February -5%, later months flat; January 2021 20%, February 5%, March flat.
  const own = [100, 100, 110, 104.5, ...Array(10).fill(104.5), 104.5, 125.4, 131.67, 131.67];
  // SPY: January 4%, flat, January 2021 10%; no price in February 2021.
  const spy = [50, 50, 52, ...Array(11).fill(52), 52, 57.2, null, 57.2];
  const withSpy = (values: (number | null)[]) => ({ dates, curves: { Combined: own, "Benchmark: SPY": values as number[] } }) as EquitySeries;
  const series = withSpy(spy);
  const win = resolveWindow({ kind: "custom", start: "2020-01-01", end: "2021-03-31" }, series)!;
  const heat = () => traces(0)[0];
  const near = (value: number | null, expected: number) => expect(value).toBeCloseTo(expected, 10);

  it("averages each month over the years, and Year over full years only", () => {
    render(<MonthlyTab equitySeries={series} window={win} />);
    const { z, y, text, zmin, zmax } = heat();
    expect(y).toEqual(["2020", "2021", "Average"]);
    near(z[2][0], 0.15);
    near(z[2][1], 0);
    near(z[2][3], 0);
    near(z[0][12], 0.045);
    near(z[1][12], 0.26);
    near(z[2][12], 0.045);
    // Bold marks the best and the worst month, not a year or an average.
    const bold = text.flatMap((row: string[], r: number) => row.flatMap((t, c) => (t.startsWith("<b>") ? [[r, c, t]] : [])));
    expect(bold).toEqual([[0, 1, "<b>-5.00%</b>"], [1, 0, "<b>20.00%</b>"]]);
    // The colours follow the largest month (20%), not the largest year (26%).
    near(zmax, 0.2);
    near(zmin, -0.2);
    // The benchmark's year sits next to the strategy's; a year it lacks in full stays empty.
    expect(heat().x.slice(-2)).toEqual(["Year", "SPY"]);
    near(z[0][13], 0.04);
    expect(z[1][13]).toBeNull();
  });

  it("shows the benchmark and the difference, without months or years the benchmark does not have in full", () => {
    render(<MonthlyTab equitySeries={series} window={win} />);
    fireEvent.click(screen.getByRole("radio", { name: "SPY" }));
    let { z } = heat();
    near(z[0][0], 0.04);
    near(z[1][0], 0.1);
    // February 2021 has no price, and March has none to start from.
    expect([z[1][1], z[1][2], z[1][12]]).toEqual([null, null, null]);
    near(z[0][12], 0.04);

    fireEvent.click(screen.getByRole("radio", { name: "Difference" }));
    ({ z } = heat());
    near(z[0][0], 0.06);
    near(z[1][0], 0.1);
    expect([z[1][1], z[1][2], z[1][12]]).toEqual([null, null, null]);
    near(z[2][0], 0.08);
    near(z[2][1], -0.05);
    near(z[0][12], 0.005);
    near(z[2][12], 0.005);
    expect(heat().text[0][0]).toBe("+6.00");

    fireEvent.click(screen.getAllByRole("button", { name: "Export chart" })[0]);
    fireEvent.click(screen.getByRole("menuitem", { name: "Save data CSV" }));
    const [filename, headers, rows] = vi.mocked(downloadCsv).mock.calls[0];
    expect(filename).toBe("monthly-returns-difference.csv");
    expect(headers).toHaveLength(14);
    expect(rows.map((r) => r[0])).toEqual(["2020", "2021", "Average"]);
    expect(Number(rows[2][1])).toBeCloseTo(0.08, 10);
    expect(rows[1][2]).toBe("");
  });

  it("starts a benchmark bought during the run in the month after, unless it has the run's first bar", () => {
    const all = resolveWindow({ kind: "all" }, series)!;
    // Bought on the last bar of March 2020.
    const { unmount } = render(<MonthlyTab equitySeries={withSpy([null, null, null, null, ...spy.slice(4, 14), 52, 57.2, 57.2, 57.2])} window={all} />);
    fireEvent.click(screen.getByRole("radio", { name: "SPY" }));
    const [, first] = heat().z;
    expect(first.slice(0, 4)).toEqual([null, null, null, 0]);
    expect(first[12]).toBeNull();
    unmount();
    // The run's first bar is the opening value.
    render(<MonthlyTab equitySeries={series} window={all} />);
    fireEvent.click(screen.getByRole("radio", { name: "SPY" }));
    expect(heat().z[0][11]).toBe(0);
    near(heat().z[1][0], 0.04);
  });

  it("leaves the wait before a script's first trade out of the averages", () => {
    const script = (first: string) => ({ ...series, realtest_accounting: { realtest_first_entry_date: first } }) as unknown as EquitySeries;
    const { rerender } = render(<MonthlyTab equitySeries={script("2020-02-28 00:00:00")} window={win} />);
    // The months before and of the first trade stay on screen; the averages start in March 2020.
    near(heat().z[0][0], 0.1);
    near(heat().z[2][0], 0.2);
    near(heat().z[2][1], 0.05);
    near(heat().z[2][2], 0);
    expect(heat().z[2][12]).toBeNull();
    expect(screen.getByText(/Averages start in 2020-03/)).toBeTruthy();
    // A period that starts in that month has the same part of it, not a full one.
    const inside = resolveWindow({ kind: "custom", start: "2020-02-28", end: "2021-03-31" }, series)!;
    rerender(<MonthlyTab equitySeries={script("2020-02-28 00:00:00")} window={inside} />);
    near(heat().z[2][1], 0.05);
    expect(screen.getByText(/Averages start in 2020-03/)).toBeTruthy();
    // Already trading when the period starts: nothing is left out.
    rerender(<MonthlyTab equitySeries={script("2019-12-31")} window={win} />);
    near(heat().z[2][0], 0.15);
    expect(screen.queryByText(/Averages start in/)).toBeNull();
  });

  it("has no switch without a benchmark, and no Difference with deposits", () => {
    const profits = own.map((v, i) => (i ? v - own[i - 1] : 0));
    const withProfits = (realtest_period_profit: number[]) =>
      ({ ...series, realtest_accounting: { realtest_start_equity: 100, realtest_period_profit } }) as EquitySeries;
    const { rerender } = render(<MonthlyTab equitySeries={{ dates, curves: { Combined: own } }} window={win} />);
    expect(screen.queryByRole("radiogroup")).toBeNull();
    rerender(<MonthlyTab equitySeries={withProfits(profits)} window={win} />);
    expect(screen.getByRole("radio", { name: "Difference" })).toBeTruthy();
    rerender(<MonthlyTab equitySeries={withProfits(profits.map((p, i) => (i === 3 ? p - 20 : p)))} window={win} />);
    expect(screen.queryByRole("radio", { name: "Difference" })).toBeNull();
    expect(screen.getByRole("radio", { name: "SPY" })).toBeTruthy();
    expect(screen.getByText(/deposits or withdrawals/)).toBeTruthy();
  });
});
