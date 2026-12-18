import { describe, it, expect, vi } from "vitest";
import { act, render, screen, waitFor, within } from "@testing-library/react";

const { getRunExposure } = vi.hoisted(() => ({ getRunExposure: vi.fn() }));
vi.mock("@/api/compare", () => ({ getRunExposure, getRunPeriods: vi.fn(), getStrategyExposure: vi.fn() }));

import ExposureTab from "../ExposureTab";
import ExposureChart, { exposureLines } from "../ExposureChart";
import { resolveWindow } from "@/utils/resultPeriod";
import type { RunResult } from "@/types/run";

const dates = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"];
const RUN = {
  id: "r1", session_id: "s1", run_number: 1, status: "completed", error_message: null, metrics: {},
  equity_series: { dates, curves: { Combined: [1, 1, 1, 1] }, exposure: { Combined: [0, 0.8, 1.2, 0.5], Combined_net: [0, 0.8, -0.4, 0.1] } },
  trades: [], duration_ms: 1, created_at: "", logs: [],
} as unknown as RunResult;

describe("ExposureTab", () => {
  it("splits gross into long and short from the net exposure", () => {
    const lines = exposureLines(dates, RUN.equity_series!.exposure, 0, 3)!;
    expect(lines.gross).toEqual([0, 80, 120, 50]);
    expect(lines.long).toEqual([0, 80, 40, 30]);
    expect(lines.short!.map((v) => Math.round(v * 1e9) / 1e9)).toEqual([0, 0, 80, 20]);
    // long + short = gross on every bar.
    lines.gross.forEach((g, i) => expect(lines.long![i] + lines.short![i]).toBeCloseTo(g, 12));
  });

  it("averages the period's bars (the mean the Exposure card shows)", () => {
    const win = resolveWindow({ kind: "custom", start: "2024-01-02", end: "2024-01-03" }, RUN.equity_series)!;
    render(<ExposureTab run={RUN} window={win} />);
    const summary = screen.getByTestId("exposure-summary");
    expect(within(summary).getByText("100.00%")).toBeTruthy(); // (80 + 120) / 2
    const chart = JSON.parse(within(screen.getByTestId("exposure-chart")).getByTestId("plotly-chart").getAttribute("data-traces")!);
    expect(chart.map((t: { name: string }) => t.name)).toEqual(["Gross", "Long", "Short"]);
    expect(chart[0].x).toEqual(["2024-01-02", "2024-01-03"]);
  });

  it("falls back to gross exposure for runs that did not keep it", async () => {
    getRunExposure.mockResolvedValue({ run_id: "r2", dates, exposure: [10, 20, 30, 40] });
    render(<ExposureTab run={{ ...RUN, id: "r2", equity_series: { dates, curves: { Combined: [1, 1, 1, 1] } } }} />);
    await waitFor(() => expect(screen.getByTestId("exposure-summary")).toBeTruthy());
    expect(screen.getByText("25.00%")).toBeTruthy();
    expect(screen.getByText(/did not keep long and short apart/)).toBeTruthy();
  });

  it("does not keep another run's exposure on screen", async () => {
    const old = (id: string) => ({ ...RUN, id, equity_series: { dates, curves: { Combined: [1, 1, 1, 1] } } }) as unknown as RunResult;
    let fail: (e: Error) => void = () => {};
    getRunExposure.mockImplementation((id: string) =>
      id === "a" ? Promise.resolve({ run_id: "a", dates, exposure: [10, 20, 30, 40] }) : new Promise((_, reject) => { fail = reject; }));
    const { rerender } = render(<ExposureTab run={old("a")} />);
    await waitFor(() => expect(screen.getByText("25.00%")).toBeTruthy());
    rerender(<ExposureTab run={old("b")} />);
    expect(screen.queryByTestId("exposure-chart")).toBeNull();
    expect(screen.getByText("Loading exposure…")).toBeTruthy();
    await act(async () => fail(new Error("gone")));
    expect(screen.getByText("Could not load exposure: gone")).toBeTruthy();
  });

  it("draws the chart alone unless the summary is asked for", () => {
    render(<ExposureChart run={RUN} />);
    expect(screen.getByTestId("exposure-chart")).toBeTruthy();
    expect(screen.queryByTestId("exposure-summary")).toBeNull();
  });

  it("finds the largest value of a year of minute bars", () => {
    const n = 300_000;
    const days = Array.from({ length: n }, (_, i) => new Date(Date.UTC(2024, 0, 1, 0, i)).toISOString());
    const gross = Array.from({ length: n }, (_, i) => (i === 7 ? 1.5 : 0.5));
    render(<ExposureChart summary run={{ ...RUN, equity_series: { dates: days, curves: { Combined: gross }, exposure: { Combined: gross } } } as unknown as RunResult} />);
    expect(within(screen.getByTestId("exposure-summary")).getByText("150.00%")).toBeTruthy();
  });
});
