import { describe, it, expect } from "vitest";
import { render, screen, fireEvent, within } from "@testing-library/react";
import CorrelationTab from "../CorrelationTab";
import { resolveWindow } from "@/utils/resultPeriod";
import type { RunResult } from "@/types/run";

const dates = Array.from({ length: 400 }, (_, i) => new Date(Date.UTC(2020, 0, 1 + i)).toISOString().slice(0, 10));
const wave = (f: (i: number) => number) => dates.map((_, i) => 1000 * (1 + 0.0002 * i) + f(i));
const RUN = {
  id: "r1", session_id: "s1", run_number: 1, status: "completed", error_message: null, metrics: {},
  equity_series: {
    dates,
    curves: {
      Combined: wave(() => 0),
      "Strategy: A [alloc]": wave((i) => 10 * Math.sin(i)),
      "Strategy: B [alloc]": wave((i) => 10 * Math.sin(i) + 2 * Math.cos(i * 1.7)),
      "Strategy: C [alloc]": wave((i) => -10 * Math.sin(i)),
    },
  },
  trades: [], duration_ms: 1, created_at: "", logs: [],
} as unknown as RunResult;

describe("CorrelationTab", () => {
  it("ranks every pair and shows a clicked pair's rolling correlation", () => {
    render(<CorrelationTab run={RUN} />);
    const bars = JSON.parse(within(screen.getByTestId("correlation-ranked")).getByTestId("plotly-chart").getAttribute("data-traces")!)[0];
    expect(bars.y).toEqual(["A · B", "B · C", "A · C"]);
    expect(bars.x[0]).toBeGreaterThan(0.8);
    expect(bars.x[2]).toBeLessThan(-0.99);
    // The map shows the same numbers as the bars.
    expect(screen.getByLabelText(/^A vs C: /).getAttribute("aria-label")).toContain(bars.x[2].toFixed(2));
    expect(screen.queryByTestId("pair-rolling-correlation")).toBeNull();
    fireEvent.click(screen.getByText("A · C -1.00"));
    const rolling = JSON.parse(within(screen.getByTestId("pair-rolling-correlation")).getByTestId("plotly-chart").getAttribute("data-traces")!);
    expect(rolling.map((t: { name: string }) => t.name)).toEqual(["3 months", "6 months", "12 months"]);
    expect(rolling[0].y.at(-1)).toBeCloseTo(-1, 3);
    // A map cell click picks its pair too.
    fireEvent.click(document.querySelector("[data-pair='B|C']")!);
    expect(screen.getByText(/Rolling correlation: B · C/)).toBeTruthy();
  });

  it("drops a picked pair that the next run does not have", () => {
    const view = render(<CorrelationTab run={RUN} />);
    fireEvent.click(screen.getByText("A · C -1.00"));
    expect(screen.getByTestId("pair-rolling-correlation")).toBeTruthy();
    const curves = { ...RUN.equity_series!.curves };
    delete curves["Strategy: C [alloc]"];
    view.rerender(<CorrelationTab run={{ ...RUN, id: "r2", equity_series: { dates, curves } }} />);
    expect(screen.queryByTestId("pair-rolling-correlation")).toBeNull();
    expect(screen.getByText("Pick a pair to see its rolling correlation.")).toBeTruthy();
  });

  it("correlates the period's daily returns only", () => {
    const win = resolveWindow({ kind: "custom", start: "2020-03-01", end: "2020-03-31" }, RUN.equity_series)!;
    render(<CorrelationTab run={RUN} window={win} />);
    expect(screen.getByText(/2020-03-01 → 2020-03-31/)).toBeTruthy();
  });

  it("needs two strategies", () => {
    render(<CorrelationTab run={{ ...RUN, equity_series: { dates, curves: { Combined: wave(() => 0) } } }} />);
    expect(screen.getByText(/needs at least two strategies/)).toBeTruthy();
  });
});
