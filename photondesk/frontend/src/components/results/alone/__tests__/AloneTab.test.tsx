import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor, within } from "@testing-library/react";
import type { RunResult } from "@/types/run";
import type { AloneAnalysis, ScriptJobDetail } from "@/types/scriptSweep";
import type { SweepStatus } from "@/types/sweep";

const api = vi.hoisted(() => ({
  listScriptNumbers: vi.fn(),
  listSessionSweeps: vi.fn(),
  getScriptJob: vi.fn(),
  startScriptSweep: vi.fn(),
  startAloneRuns: vi.fn(),
}));
vi.mock("@/api/scriptSweeps", () => api);
vi.mock("@/api/ws", () => ({ openProgressSocket: () => () => {} }));
vi.mock("@/api/compare", () => ({
  getRefusedEntries: vi.fn(async (runId: string) => ({ run_id: runId, total: null, offset: 0, rows: [] })),
}));

import AloneTab from "../AloneTab";
import { useScriptJobStore } from "@/stores/scriptJobStore";

const trade = (strategy: string, symbol: string, entry: string, pnl: number) =>
  ({ strategy, strategy_name: strategy, symbol, side: "long", entry_date: entry, exit_date: entry, entry_price: 1, exit_price: 1, pnl, pnl_pct: 0, bars_held: 1 });

const RUN = { id: "r1", session_id: "s1", run_number: 3, status: "completed", kind: "rts_test", metrics: {},
  trades: [trade("Trend", "AAA", "2024-01-02", 100), trade("Dip", "BBB", "2024-01-03", -30)] } as unknown as RunResult;

// As the server answers: units come without their trades, the book's own run included.
const ANALYSIS: AloneAnalysis = {
  units: [
    { variant_id: "portfolio", numbers: {}, status: "completed", unit: { kind: "portfolio", name: "Portfolio" }, metrics: { NetProfit: 70, Trades: 2 } },
    { variant_id: "1", numbers: {}, status: "completed", unit: { kind: "strategy", name: "Trend" },
      metrics: { NetProfit: 250, CAGR: 0.05, MaxDD: 4, Sharpe: 0.9, Trades: 3 }, in_book: { trades: 1, net_profit: 100 } },
    { variant_id: "2", numbers: {}, status: "completed", unit: { kind: "strategy", name: "Idle" }, metrics: { NetProfit: 0, Trades: 0 }, in_book: { trades: 0, net_profit: 0 } },
    { variant_id: "3", numbers: {}, status: "failed", unit: { kind: "statsgroup", name: "Broken" }, error: "Unknown strategy X" },
  ],
  missed_trades: [
    { ...trade("Trend", "CCC", "2024-01-05T00:00:00", 90), unit: { kind: "strategy", name: "Trend" }, reason: "max_same_symbol", reason_code: 7, cap_owner: "Combined" },
    { ...trade("Trend", "DDD", "2024-01-06T00:00:00", 60), unit: { kind: "strategy", name: "Trend" }, reason: "earlier trades differed", reason_code: null, cap_owner: null },
  ],
};

const detail = (analysis: AloneAnalysis | null, status: SweepStatus = "completed"): ScriptJobDetail => ({
  sweep: { id: "a1", session_id: "s1", status, total_runs: 3, completed_runs: 2, failed_runs: 1, best_run_id: null,
    created_at: "2026-11-14T05:00:00Z", updated_at: "2026-11-14T05:00:00Z", sweep_spec: { kind: "alone", mode: "list", portfolio_run_id: "r1" } },
  runs: [], analysis,
});

const summary = { id: "a1", session_id: "s1", status: "completed", total_runs: 3, completed_runs: 2, failed_runs: 1, created_at: "2026-11-14T05:00:00Z", updated_at: "2026-11-14T05:00:00Z", kind: "alone" };

beforeEach(() => {
  useScriptJobStore.setState({ numbers: {}, numbersError: {}, jobs: {}, details: {}, progress: {} });
});

describe("AloneTab", () => {
  it("starts alone runs against the open run", async () => {
    api.listSessionSweeps.mockResolvedValueOnce([]);
    render(<AloneTab run={RUN} sessionId="s1" engineOptions={{ core: "rust" }} />);
    api.startAloneRuns.mockResolvedValue({ id: "a1" });
    api.listSessionSweeps.mockResolvedValue([{ ...summary, status: "running" }]);
    api.getScriptJob.mockResolvedValue(detail(null, "running"));
    fireEvent.click(screen.getByTestId("alone-start"));
    await waitFor(() => expect(api.startAloneRuns).toHaveBeenCalledWith("s1", "r1", { core: "rust" }));
    await screen.findByTestId("job-progress");
  });

  it("shows each part alone next to the book, 'does nothing alone', failures, and missed trades by reason", async () => {
    api.listSessionSweeps.mockResolvedValue([summary]);
    api.getScriptJob.mockResolvedValue(detail(ANALYSIS));
    render(<AloneTab run={RUN} sessionId="s1" />);
    const parts = await screen.findByRole("grid", { name: "Each part alone and in the book" });
    const trend = within(parts).getByText("Trend").closest("tr") as HTMLElement;
    // Alone: 3 trades, 250; in the book: 1 trade, 100; 2 missed.
    expect(within(trend).getByText("250")).toBeTruthy();
    expect(within(trend).getByText("100")).toBeTruthy();
    expect(within(trend).getByText("2")).toBeTruthy();
    expect(within(trend).queryByText("does nothing alone")).toBeNull();
    expect(within(parts).getByText("does nothing alone")).toBeTruthy();
    expect(within(parts).getByText("failed: Unknown strategy X")).toBeTruthy();

    expect(screen.getByText("Missed trades: 2")).toBeTruthy();
    const missed = screen.getByRole("grid", { name: "Missed trades" });
    expect(within(missed).getByText("max_same_symbol")).toBeTruthy();
    expect(within(missed).getByText("Combined")).toBeTruthy();
    expect(within(missed).getAllByText("2024-01-05")).toHaveLength(2);
    fireEvent.click(screen.getByRole("button", { name: /^max_same_symbol/ }));
    expect(within(missed).queryByText("earlier trades differed")).toBeNull();
    expect(within(missed).getByText("CCC")).toBeTruthy();
  });

  it("shows the start error from the server", async () => {
    api.listSessionSweeps.mockResolvedValue([]);
    api.startAloneRuns.mockRejectedValue(new Error("Portfolio run must be completed and use the current script"));
    render(<AloneTab run={RUN} sessionId="s1" />);
    fireEvent.click(screen.getByTestId("alone-start"));
    expect((await screen.findByRole("alert")).textContent).toContain("current script");
  });
});
