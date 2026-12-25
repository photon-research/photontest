import { describe, it, expect, vi, beforeEach } from "vitest";
import { act, render, screen, fireEvent, waitFor, within } from "@testing-library/react";

const { postStats, getRunPeriods, getStrategyExposure, getRunCached } = vi.hoisted(() => ({
  postStats: vi.fn(),
  getRunPeriods: vi.fn(),
  getStrategyExposure: vi.fn(),
  getRunCached: vi.fn(),
}));

vi.mock("@/api/compare", () => ({
  postStats,
  getRunPeriods,
  getStrategyExposure,
  getRunExposure: vi.fn(),
  patchRunLabel: vi.fn(),
  getMetricRegistry: vi.fn().mockRejectedValue(new Error("offline")),
}));
vi.mock("@/stores/runCache", () => ({ getRunCached }));
vi.mock("@/components/strategies/StrategyEquityChart", () => ({
  default: (p: { series: { key: string; label: string; color: string; focused: boolean }[]; mode: string }) => (
    <div
      data-testid="strategy-chart"
      data-mode={p.mode}
      data-series={p.series.map((s) => s.label).join(",")}
      data-colors={p.series.map((s) => s.color).join(",")}
      data-focused={p.series.filter((s) => s.focused).map((s) => s.label).join(",")}
    />
  ),
}));
vi.mock("@/components/compare/AnalysisPanel", () => ({
  default: (p: { items: { label: string }[] }) => <div data-testid="analysis" data-items={p.items.map((i) => i.label).join(",")} />,
  ShowPanelButton: () => null,
}));
vi.mock("../TradesTab", () => ({
  default: (p: { strategyFilter?: string }) => <div data-testid="trades-tab" data-filter={p.strategyFilter} />,
}));

import StrategiesTab from "../StrategiesTab";
import { useCompareStore, DEFAULT_SIDE_PANEL } from "@/stores/compareStore";
import { SERIES_PALETTE } from "@/constants/seriesPalette";
import type { RunResult, TradeRecord } from "@/types/run";

const DATES = ["2020-01-02", "2020-01-03", "2021-01-04"];

function makeRun(id: string, overrides: Partial<RunResult> = {}): RunResult {
  return {
    id,
    session_id: "s1",
    run_number: 4,
    status: "completed",
    error_message: null,
    metrics: { NetProfit: 3000 },
    equity_series: {
      dates: DATES,
      curves: {
        Combined: [100000, 101000, 103000],
        "Strategy: Alpha [alloc]": [50000, 51000, 52000],
        "Strategy: Beta [alloc]": [50000, 50000, 51000],
      },
    },
    trades: [
      { symbol: "SPY", strategy_name: "Alpha", pnl: 1000 } as TradeRecord,
      { symbol: "IWM", strategy_name: "Beta", pnl: 500 } as TradeRecord,
    ],
    duration_ms: 1,
    created_at: "2026-10-06",
    logs: [],
    ...overrides,
  };
}

const row = (strategy: string | null, netProfit: number, extra: Record<string, unknown> = {}) => ({
  run_id: "r1",
  session_id: "s1",
  period: "Full",
  start: "2020-01-02",
  end: "2021-01-04",
  bars: 3,
  changed: [],
  strategy,
  is_portfolio: strategy === null,
  source: strategy === null ? "window" : "engine",
  metrics: { NetProfit: netProfit, Sharpe: 1.234, ProfitFactor: strategy === "Beta" ? null : 2.5 },
  metric_states: strategy === "Beta" ? { ProfitFactor: { status: "positive_infinity" } } : {},
  contribution: strategy === null ? 100 : strategy === "Alpha" ? 66.7 : 33.3,
  corr_to_book: strategy === null ? 1 : 0.9,
  ...extra,
});

function setup(run: RunResult = makeRun("r1"), saved = true, props: Record<string, unknown> = {}, more: ReturnType<typeof row>[] = []) {
  useCompareStore.setState({
    period: "full",
    periodFreq: "Y",
    strategyColumns: ["NetProfit", "Sharpe", "ProfitFactor"],
    strategyEquityMode: "stacked",
    strategyColors: { [run.session_id]: { Beta: 0 } },
    sidePanel: DEFAULT_SIDE_PANEL,
    scopes: {},
  });
  getRunCached.mockResolvedValue(run);
  getRunPeriods.mockResolvedValue({
    run_id: run.id,
    freq: "Y",
    periods: ["2020", "2021"],
    curves: { Combined: [1, 2], "Strategy: Alpha [alloc]": [2, 1.96], "Strategy: Beta [alloc]": [0, 2] },
    primary: "Combined",
  });
  getStrategyExposure.mockResolvedValue({ run_id: run.id, dates: DATES, series: {} });
  postStats.mockImplementation((body: { period: string }) => {
    const period = { full: "Full", is: "IS", oos: "OOS" }[body.period] ?? body.period;
    return Promise.resolve({
      period: body.period,
      split_date: null,
      strategies_saved: { [run.id]: saved },
      rows: (saved
        ? [row(null, 3000), row("Alpha", 2000), row("Beta", 1000), ...more]
        : [row(null, 3000, { run_id: run.id, contribution: null, corr_to_book: null })]
      ).map((r) => ({ ...r, period, source: period === "Full" ? r.source : "window" })),
    });
  });
  return render(<StrategiesTab run={run} {...props} />);
}

const grid = () => screen.getByRole("grid", { name: "Strategy statistics" });

describe("StrategiesTab (strategy drill-down)", () => {
  beforeEach(() => vi.clearAllMocks());

  it("asks the backend for engine strategy stats and shows them unchanged", async () => {
    setup();
    await waitFor(() => expect(within(grid()).getByText("Alpha")).toBeTruthy());
    expect(postStats).toHaveBeenCalledWith(expect.objectContaining({ run_ids: ["r1"], period: "full", scope: "strategies" }));
    const alpha = within(grid()).getByText("Alpha").closest("tr")!;
    expect(alpha.textContent).toContain("1.23"); // engine Sharpe, formatted only
    expect(alpha.textContent).toContain("66.7%");
    // ∞ comes from the engine's metric state, not a browser derivation.
    const beta = within(grid()).getByText("Beta").closest("tr")!;
    expect(beta.textContent).toContain("∞");
  });

  it("pins the bold portfolio row below the strategies", async () => {
    setup();
    await waitFor(() => expect(within(grid()).getByText("Account")).toBeTruthy());
    const rows = within(grid()).getAllByRole("row");
    const last = rows[rows.length - 1];
    expect(last.getAttribute("data-footer-row")).toBe("true");
    expect(last.textContent).toContain("Account");
  });

  it("shows leftover cash once: a money line with its share, above the portfolio row", async () => {
    setup(makeRun("r1"), true, {}, [row(null, -500, {
      is_portfolio: false, metrics: { NetProfit: -500 }, contribution: -16.7, corr_to_book: null,
    })]);
    await waitFor(() => expect(within(grid()).getByText("Cash outside strategies")).toBeTruthy());
    const rows = within(grid()).getAllByRole("row");
    const cash = rows[rows.length - 2];
    expect([...cash.querySelectorAll("td")].map((c) => c.textContent)).toEqual(
      ["Cash outside strategies", expect.stringContaining("500"), "—", "—", "-16.7%", "—"]);
    expect(screen.queryByTestId("strategy-pill-Cash outside strategies")).toBeNull();
    expect(screen.getByTestId("strategy-chart").getAttribute("data-series")).toBe("Alpha,Beta");
    fireEvent.click(cash);
    expect(screen.queryByTestId("strategy-detail")).toBeNull();
  });

  it("marks a tracker and leaves it out of what the strategies add to the account", async () => {
    const run = makeRun("r1");
    run.equity_series!.curves["Strategy: Part [alloc]"] = [100000, 150000, 200000];
    setup(run, true, {}, [row("Part", 100000, { is_tracker: true, contribution: null })]);
    const part = (await waitFor(() => within(grid()).getByText("Part (tracker)"))).closest("tr")!;
    expect([...part.querySelectorAll("td")].map((c) => c.textContent)).toEqual(
      ["Part (tracker)", expect.stringContaining("100"), "1.23", "2.50", "—", "0.90"]);
    await waitFor(() => expect(screen.getByTestId("strategy-chart").getAttribute("data-series")).toBe("Alpha,Beta"));
    act(() => useCompareStore.setState({ strategyEquityMode: "normalized" }));
    expect(screen.getByTestId("strategy-chart").getAttribute("data-series")).toBe("Alpha,Beta,Part (tracker)");
  });

  it("keeps each strategy's colour by name in the table and the chart", async () => {
    setup();
    await waitFor(() => expect(screen.getByTestId("strategy-chart").getAttribute("data-series")).toBe("Alpha,Beta"));
    const colors = screen.getByTestId("strategy-chart").getAttribute("data-colors")!.split(",");
    // Beta already owned slot 0; Alpha gets the next free slot.
    expect(colors).toEqual([SERIES_PALETTE[1], SERIES_PALETTE[0]]);
    expect(useCompareStore.getState().strategyColors).toEqual({ s1: { Beta: 0, Alpha: 1 } });
  });

  it("row click shows the strategy's stats and its trades, and highlights its curve", async () => {
    setup();
    await waitFor(() => expect(within(grid()).getByText("Alpha")).toBeTruthy());
    fireEvent.click(within(grid()).getByText("Alpha").closest("tr")!);
    const detail = await screen.findByTestId("strategy-detail");
    expect(detail.getAttribute("data-strategy")).toBe("Alpha");
    expect(within(detail).getByText("engine values saved with the run", { exact: false })).toBeTruthy();
    await waitFor(() => expect(screen.getByTestId("strategy-chart").getAttribute("data-focused")).toBe("Alpha"));
    fireEvent.click(within(detail).getByRole("radio", { name: "Trades" }));
    expect(screen.getByTestId("trades-tab").getAttribute("data-filter")).toBe("Alpha");
  });

  it("keeps the clicked strategy when the period changes", async () => {
    setup();
    await waitFor(() => expect(within(grid()).getByText("Alpha")).toBeTruthy());
    fireEvent.click(within(grid()).getByText("Alpha").closest("tr")!);
    await screen.findByTestId("strategy-detail");
    fireEvent.click(screen.getByRole("radio", { name: "OOS" }));
    await waitFor(() => expect(postStats).toHaveBeenLastCalledWith(expect.objectContaining({ period: "oos" })));
    await waitFor(() =>
      expect(screen.getByTestId("strategy-detail").textContent).toContain("engine metrics recomputed for this window"),
    );
    expect(screen.getByTestId("strategy-detail").getAttribute("data-strategy")).toBe("Alpha");
  });

  it("double-click opens the Trades tab filtered to the strategy", async () => {
    const onSelectStrategy = vi.fn();
    setup(makeRun("r1"), true, { onSelectStrategy });
    await waitFor(() => expect(within(grid()).getByText("Beta")).toBeTruthy());
    fireEvent.doubleClick(within(grid()).getByText("Beta").closest("tr")!);
    expect(onSelectStrategy).toHaveBeenCalledWith("Beta");
  });

  it("a strategy pill hides that curve from the charts", async () => {
    setup();
    await waitFor(() => expect(screen.getByTestId("strategy-chart").getAttribute("data-series")).toBe("Alpha,Beta"));
    fireEvent.click(screen.getByTestId("strategy-pill-Alpha"));
    expect(screen.getByTestId("strategy-chart").getAttribute("data-series")).toBe("Beta");
  });

  it("explains old runs without saved strategy stats and still charts their curves", async () => {
    setup(makeRun("old"), false);
    expect(await screen.findByTestId("strategies-not-saved")).toBeTruthy();
    expect(within(grid()).queryByText("Alpha")).toBeNull();
    expect(screen.getByTestId("strategy-chart").getAttribute("data-series")).toBe("Alpha,Beta");
  });

  it("says what the percentages are of, and marks an older run", async () => {
    const run = makeRun("based");
    const base = { percent_base: "account" as const };
    run.equity_series!.strategy_percent = { "Strategy: Alpha [alloc]": base, "Strategy: Beta [alloc]": base };
    const { unmount } = setup(run);
    expect((await screen.findByTestId("percent-base")).textContent).toBe("Strategy percentages are of the account");
    unmount();
    setup(makeRun("older"));
    expect((await screen.findByTestId("percent-base")).textContent).toBe("Older run: strategy percentages were measured the earlier way");
  });

  it("shows a year × strategy return table from the period returns", async () => {
    setup();
    const table = await screen.findByRole("grid", { name: "Year by strategy returns" });
    await waitFor(() => expect(within(table).getByText("2021")).toBeTruthy());
    const r2021 = within(table).getByText("2021").closest("tr")!;
    expect(r2021.textContent).toContain("1.96%");
    expect(r2021.textContent).toContain("2.00%");
  });

  it("follows the results period: stats for its dates, curves and years cut to it", async () => {
    const { resolveWindow } = await import("@/utils/resultPeriod");
    const run = makeRun("r1");
    const win = resolveWindow({ kind: "custom", start: "2021-01-01", end: "2021-12-31" }, run.equity_series)!;
    setup(run, true, { window: win });
    await waitFor(() => expect(postStats).toHaveBeenCalledWith(expect.objectContaining({
      run_ids: ["r1"], period: "custom", start: "2021-01-04", end: "2021-01-04", scope: "strategies",
    })));
    expect(screen.getByTestId("strategies-follow-period").textContent).toContain("2021-01-04 → 2021-01-04");
    expect(screen.queryByRole("radio", { name: "OOS" })).toBeNull();
    const table = await screen.findByRole("grid", { name: "Year by strategy returns" });
    await waitFor(() => expect(within(table).getByText("2021")).toBeTruthy());
    expect(within(table).queryByText("2020")).toBeNull();
  });

  it("leaves correlation and the per-symbol table to their own tabs", async () => {
    setup();
    await waitFor(() => expect(within(grid()).getByText("Alpha")).toBeTruthy());
    expect(screen.queryByTestId("correlation-matrix")).toBeNull();
    expect(screen.queryByRole("grid", { name: "Per-symbol statistics" })).toBeNull();
  });

  it("shows an empty state when the run has no strategy data", () => {
    setup(makeRun("none", { equity_series: null, trades: [] }));
    expect(screen.getByText("No strategy data")).toBeTruthy();
  });
});
