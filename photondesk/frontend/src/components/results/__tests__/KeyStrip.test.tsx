import { beforeEach, describe, expect, it, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";

const { postStats } = vi.hoisted(() => ({ postStats: vi.fn() }));
vi.mock("@/api/compare", () => ({ postStats, getMetricRegistry: vi.fn().mockRejectedValue(new Error("offline")) }));
import { KeyStrip } from "../StatCards";
import { clearPeriodStats } from "@/stores/periodStats";
import { resolveWindow } from "@/utils/resultPeriod";
import type { RunResult } from "@/types/run";

const RUN: RunResult = {
  id: "r1", session_id: "s1", run_number: 1, status: "completed", error_message: null, duration_ms: 1, created_at: "t", logs: [], trades: [],
  metrics: { Sharpe: 1.42, "Initial Capital": 100000 },
  equity_series: { dates: ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"], curves: { Combined: [100000, 101000, 99000, 103000] } },
  benchmark_metrics: { status: "available", benchmark_id: "QQQ", benchmark_label: "Benchmark: QQQ", benchmark: { Sharpe: 0.7 } },
};
const BASE: RunResult = { ...RUN, id: "r0", metrics: { Sharpe: 1.2 } };
const PART = resolveWindow({ kind: "custom", start: "2020-01-06", end: "2020-01-07" }, RUN.equity_series)!;
const cell = (key: string) => document.querySelector(`[data-kpi='${key}']`)?.textContent;

describe("KeyStrip", () => {
  beforeEach(() => {
    clearPeriodStats();
    postStats.mockReset().mockImplementation(async (body: { run_ids: string[] }) => ({ period: "custom", split_date: null, rows: [{
      run_id: body.run_ids[0], metrics: { Sharpe: body.run_ids[0] === "r1" ? 2.5 : 2, Trades: null }, metric_states: { ProfitFactor: { status: "positive_infinity" } } }] }));
  });

  it("shows the whole run from what was saved, against the baseline and the saved benchmark", () => {
    render(<KeyStrip run={RUN} baseline={{ run: BASE, pinned: true }} window={resolveWindow({ kind: "all" }, RUN.equity_series)} />);
    expect(cell("Sharpe")).toBe("Sharpe1.42+0.22QQQ 0.70");
    expect(document.querySelector("[data-kpi-delta]")?.getAttribute("title")).toContain("pinned baseline");
    expect(postStats).not.toHaveBeenCalled();
  });

  it("names the money of a script with Currency once above the numbers, also for a part of the run", () => {
    const { rerender } = render(<KeyStrip run={RUN} window={resolveWindow({ kind: "all" }, RUN.equity_series)} />);
    expect(screen.queryByTestId("account-currency")).toBeNull();
    const euros: RunResult = { ...RUN, rts: { kind: "rts_test", tables: {}, files: [], warnings: [], currency: "EUR" } };
    for (const window of [resolveWindow({ kind: "all" }, RUN.equity_series), PART]) {
      rerender(<KeyStrip run={euros} window={window} />);
      expect(screen.getByTestId("account-currency").textContent).toBe("The account counts in EUR.");
    }
  });

  it("follows the period for the run and its baseline, without the whole run's benchmark", async () => {
    render(<KeyStrip run={RUN} baseline={{ run: BASE, pinned: true }} window={PART} />);
    expect(screen.getByTestId("period-stats-loading")).toBeTruthy();
    await waitFor(() => expect(cell("Sharpe")).toBe("Sharpe2.50+0.50"));
    expect(cell("ProfitFactor")).toContain("∞");
    expect(postStats.mock.calls.map(([body]) => body)).toEqual(["r1", "r0"].map((id) => ({ run_ids: [id], period: "custom", start: "2020-01-06", end: "2020-01-07" })));
  });

  it("takes the account of a run that did not save it from its curve", () => {
    render(<KeyStrip run={RUN} window={resolveWindow({ kind: "all" }, RUN.equity_series)} />);
    expect(cell("Final Equity")).toBe("Account103,000from 100,000");
  });

  it.each([
    ["the first script's prices", { rts: { data_used: { source: "/home/me/PhotonTest/scripts/demo_data/demo_daily.csv" } } }, true],
    ["the same on Windows", { rts: { data_used: { source: "C:\\PhotonTest\\scripts\\demo_data\\demo_daily.csv" } } }, true],
    ["the demo data of a portfolio", { portfolio_config: { data_source: "demo_etf" } }, true],
    ["prices of one's own", { rts: { data_used: { source: "/data/daily.csv" } }, portfolio_config: { data_source: "daily.csv" } }, false],
  ])("made-up prices are named beside the numbers: %s", (_, data, said) => {
    render(<KeyStrip run={{ ...RUN, ...data } as unknown as RunResult} />);
    expect(screen.queryByText(/^Made-up prices/) !== null).toBe(said);
  });

  it("says when the numbers of a period could not be computed", async () => {
    postStats.mockRejectedValue(new Error("offline"));
    render(<KeyStrip run={RUN} window={PART} />);
    expect((await screen.findByRole("alert")).textContent).toBe("Could not compute the numbers of this period: offline");
  });

  it("a script's own metric states count, and an older run without numbers says so", () => {
    const { rerender } = render(<KeyStrip run={{ ...RUN, rts: { kind: "rts_test", tables: {}, files: [], warnings: [], metric_states: { ProfitFactor: { status: "positive_infinity" } } } }} />);
    expect(cell("ProfitFactor")).toContain("∞");
    rerender(<KeyStrip run={{ ...RUN, metrics: null }} />);
    expect(screen.getByText("This run saved no numbers")).toBeTruthy();
  });
});
