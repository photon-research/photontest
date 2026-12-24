import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent, waitFor, within } from "@testing-library/react";

const { getPnlAttribution } = vi.hoisted(() => ({ getPnlAttribution: vi.fn() }));
vi.mock("@/api/compare", () => ({ getPnlAttribution, getRunPeriods: vi.fn(), getRunExposure: vi.fn(), getStrategyExposure: vi.fn() }));

import { RecordContext } from "../RecordBox";
import BreakdownTab from "../BreakdownTab";
import { PORTFOLIO_VIEW, breakdownRows, viewFromUrl, viewToUrl } from "@/utils/pnlBreakdown";
import { resolveWindow } from "@/utils/resultPeriod";
import type { PnlAttribution } from "@/types/compare";
import type { RunResult } from "@/types/run";

const dates = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"];
const cum = (v: number[], prior = 1000) => v.reduce<number[]>((out, x) => [...out, (out.at(-1) ?? 0) + x / prior], []);
const long = [10, -4, 6, 2];
const short = [-2, 3, 0, -1];
const residual = [0.5, 0.5, 0.25, 0.25];
const portfolio = long.map((v, i) => v + short[i] + residual[i]);
const A: PnlAttribution = {
  dates,
  portfolio_pnl: portfolio,
  by_side: { long, short },
  by_strategy: { Trend: long, Dip: short },
  by_stats_group: { Core: long },
  account_residual: residual,
  contributions: {
    portfolio: cum(portfolio), account_residual: cum(residual),
    by_side: { long: cum(long), short: cum(short) },
    by_strategy: { Trend: cum(long), Dip: cum(short) },
    by_stats_group: { Core: cum(long) },
  },
};
const RUN = {
  id: "r1", session_id: "s1", run_number: 1, status: "completed", error_message: null, metrics: {},
  equity_series: { dates, curves: { Combined: [1000, 1008, 1008, 1014] } }, trades: [], duration_ms: 1, created_at: "", logs: [],
} as unknown as RunResult;

const cell = (key: string, col: string) => document.querySelector(`[data-view-row='${key}'] [data-col='${col}']`)!.textContent;

describe("BreakdownTab", () => {
  it("lists every view with the residual, shows the parts add up, and picks a view", async () => {
    getPnlAttribution.mockResolvedValue({ run_id: "r1", pnl_attribution: A, refused_entries: null });
    const onViewChange = vi.fn();
    render(<BreakdownTab run={RUN} view={PORTFOLIO_VIEW} onViewChange={onViewChange} />);
    await waitFor(() => expect(screen.getByTestId("breakdown-tab")).toBeTruthy());
    expect(cell("portfolio:", "pnl")).toBe("+15.50");
    expect(cell("side:long", "pnl")).toBe("+14.00");
    expect(cell("residual:", "pnl")).toBe("+1.50");
    expect(cell("group:Core", "contribution")).toBe("+1.40%");
    expect(screen.getByTestId("breakdown-checks").textContent).toContain("Long + Short + residual = +15.50 (equals the portfolio)");
    expect(screen.getByText(/Arithmetic daily P&L \/ prior equity, cumulated/)).toBeTruthy();
    // The portfolio chart shows its parts.
    const lines = JSON.parse(within(screen.getByTestId("breakdown-chart")).getByTestId("plotly-chart").getAttribute("data-traces")!);
    expect(lines.map((t: { name: string }) => t.name)).toEqual(["Account", "Long", "Short", "Account residual"]);
    fireEvent.click(within(screen.getByTestId("view-picker")).getByRole("button", { name: "Trend" }));
    expect(onViewChange).toHaveBeenCalledWith({ level: "strategy", name: "Trend" });
  });

  it("follows the results period", async () => {
    getPnlAttribution.mockResolvedValue({ run_id: "r2", pnl_attribution: A, refused_entries: 3 });
    const win = resolveWindow({ kind: "custom", start: "2024-01-03", end: "2024-01-04" }, RUN.equity_series)!;
    render(<BreakdownTab run={{ ...RUN, id: "r2" }} window={win} view={{ level: "side", name: "short" }} onViewChange={vi.fn()} />);
    await waitFor(() => expect(screen.getByTestId("breakdown-tab")).toBeTruthy());
    expect(cell("side:long", "pnl")).toBe("+8.00");
    expect(cell("side:long", "contribution")).toBe("+0.80%");
    const lines = JSON.parse(within(screen.getByTestId("breakdown-chart")).getByTestId("plotly-chart").getAttribute("data-traces")!);
    expect(lines.map((t: { name: string }) => t.name)).toEqual(["Account", "Short"]);
    expect(lines[1].x).toEqual(["2024-01-03", "2024-01-04"]);
    expect(lines[1].y[1]).toBeCloseTo(-0.1, 9);
  });

  it("says how to record the breakdown when the run did not", async () => {
    getPnlAttribution.mockResolvedValue({ run_id: "r3", pnl_attribution: null, refused_entries: null });
    const set = vi.fn();
    const tab = <BreakdownTab run={{ ...RUN, id: "r3" }} view={PORTFOLIO_VIEW} onViewChange={vi.fn()} />;
    const { rerender } = render(<RecordContext.Provider value={{ on: { include_pnl_attribution: true }, set }}>{tab}</RecordContext.Provider>);
    await waitFor(() => expect(screen.getByTestId("breakdown-off").textContent).toMatch(/Tick the box and press Test.*slower/));
    fireEvent.click(screen.getByLabelText("P&L breakdown on the next Test"));
    expect(set).toHaveBeenCalledWith("include_pnl_attribution", false);
    // A portfolio that is no script has nothing to tick.
    rerender(<RecordContext.Provider value={null}>{tab}</RecordContext.Provider>);
    expect(screen.getByTestId("breakdown-off").textContent).toBe("This run did not record the P&L of its parts.");
  });

  it("round-trips views through a link and sums rows over a range", () => {
    for (const v of [PORTFOLIO_VIEW, { level: "side", name: "long" }, { level: "group", name: "Core" }, { level: "strategy", name: "A:B" }] as const) {
      expect(viewFromUrl(viewToUrl(v))).toEqual(v);
    }
    const rows = breakdownRows(A, [1, 2]);
    const total = rows.find((r) => r.view.level === "portfolio")!;
    const parts = rows.filter((r) => r.view.level === "strategy" || r.view.level === "residual").reduce((s, r) => s + r.pnl, 0);
    expect(parts).toBeCloseTo(total.pnl, 12);
  });
});
