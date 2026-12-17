import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor, within } from "@testing-library/react";

const { postStats } = vi.hoisted(() => ({ postStats: vi.fn() }));
vi.mock("@/api/compare", () => ({ postStats, getMetricRegistry: vi.fn().mockRejectedValue(new Error("offline")) }));

import PeriodsTab from "../PeriodsTab";
import { clearPeriodStats } from "@/stores/periodStats";
import type { RunResult } from "@/types/run";

const dates = Array.from({ length: 1200 }, (_, i) => new Date(Date.UTC(2021, 0, 1 + i)).toISOString().slice(0, 10));
const RUN = {
  id: "r1", session_id: "s1", run_number: 1, status: "completed", error_message: null,
  metrics: { CAGR: 0.1, Sharpe: 1.1, TotalReturnPct: 30, Trades: 40 },
  equity_series: { dates, curves: { Combined: dates.map((_, i) => 100 + i) } },
  trades: [], duration_ms: 1, created_at: "", logs: [],
} as unknown as RunResult;

const row = (period: string, start: string, end: string, sharpe: number) => ({
  run_id: "r1", session_id: "s1", period, start, end, bars: 10, changed: [], metrics: { Sharpe: sharpe, Trades: 3 }, metric_states: {},
});

describe("PeriodsTab", () => {
  beforeEach(() => {
    clearPeriodStats();
    postStats.mockReset();
    postStats.mockImplementation((body: { period: string; start?: string; end?: string }) => Promise.resolve({
      period: body.period,
      split_date: null,
      rows: body.period === "year"
        ? [row("2021", "2021-01-01", "2021-12-31", 0.5), row("2022", "2022-01-01", "2022-12-31", 0.6), row("2023", "2023-01-01", "2023-12-31", 0.7), row("2024", "2024-01-01", "2024-04-14", 0.8)]
        : [row("Custom", body.start!, body.end!, body.start === "2023-04-15" ? 1.9 : 2.9)],
    }));
  });

  it("lists All, the presets the run is long enough for, and folded calendar years", async () => {
    const onPick = vi.fn();
    render(<PeriodsTab run={RUN} period={{ kind: "all" }} onPick={onPick} />);
    const table = screen.getByRole("table", { name: "Statistics by period" });
    await waitFor(() => expect(within(table).getByText("1Y")).toBeTruthy());
    // The run is about 3.3 years long, so 3Y is offered too.
    expect(within(table).getByText("3Y")).toBeTruthy();
    expect(postStats).toHaveBeenCalledWith({ run_ids: ["r1"], period: "custom", start: "2021-04-15", end: "2024-04-14" });
    expect(postStats).toHaveBeenCalledWith({ run_ids: ["r1"], period: "custom", start: "2023-04-15", end: "2024-04-14" });
    const one = table.querySelector("[data-period-row='1y']")!;
    expect(one.querySelector("[data-metric='Sharpe']")!.textContent).toBe("1.90");
    expect(table.querySelector("[data-period-row='all'] [data-metric='Sharpe']")!.textContent).toBe("1.10");
    expect(table.querySelector("[data-period-row='2022']")).toBeNull();
    fireEvent.click(screen.getByTestId("periods-years-toggle"));
    await waitFor(() => expect(table.querySelector("[data-period-row='2022']")).toBeTruthy());
    expect(table.querySelector("[data-period-row='2024']")!.textContent).toContain("(part)");
    fireEvent.click(table.querySelector("[data-period-row='2022']")!);
    expect(onPick).toHaveBeenCalledWith({ kind: "custom", start: "2022-01-01", end: "2022-12-31" });
    fireEvent.click(one);
    expect(onPick).toHaveBeenLastCalledWith({ kind: "1y" });
  });

  it("marks the row of the current period", async () => {
    render(<PeriodsTab run={RUN} period={{ kind: "ytd" }} onPick={vi.fn()} />);
    await waitFor(() => expect(document.querySelector("[data-period-row='ytd']")).toBeTruthy());
    expect(document.querySelector("[data-period-row='ytd']")!.getAttribute("aria-selected")).toBe("true");
    expect(document.querySelector("[data-period-row='all']")!.getAttribute("aria-selected")).toBe("false");
  });
});
