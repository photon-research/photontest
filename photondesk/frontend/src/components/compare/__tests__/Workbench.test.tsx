import { describe, it, expect, vi, beforeEach } from "vitest";
import { act, render, screen, fireEvent, waitFor, within } from "@testing-library/react";

const { postStats, getRunPeriods, getRunExposure, getStrategyExposure, patchRunLabel, getRunCached } = vi.hoisted(() => ({
  postStats: vi.fn(),
  getRunPeriods: vi.fn(),
  getRunExposure: vi.fn(),
  getStrategyExposure: vi.fn(),
  patchRunLabel: vi.fn(),
  getRunCached: vi.fn(),
}));

vi.mock("@/api/compare", () => ({
  postStats,
  getRunPeriods,
  getRunExposure,
  getStrategyExposure,
  patchRunLabel,
  getMetricRegistry: vi.fn().mockRejectedValue(new Error("offline")),
}));
vi.mock("@/stores/runCache", () => ({ getRunCached }));
vi.mock("../WorkbenchCharts", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../WorkbenchCharts")>();
  return {
    ...actual,
    EquityChart: (p: { runs: { runId: string }[]; benchmarks: { label: string; earned: { returns: number[] } }[]; mode: string; shade: { from: string; to: string | null; label: string } | null; extraTools?: React.ReactNode }) => (
      <div data-testid="equity" data-mode={p.mode} data-runs={p.runs.map((r) => r.runId).join(",")} data-benchmarks={p.benchmarks.map((b) => `${b.label}=${b.earned.returns.map((r) => r.toFixed(2)).join("/")}`).join("|")} data-oos={p.shade?.from ?? ""} data-shade-label={p.shade?.label ?? ""} data-shade-to={p.shade?.to ?? ""}>
        {p.extraTools}
      </div>
    ),
  };
});
vi.mock("../AnalysisPanel", () => ({
  default: (p: { items: { key: string; label: string }[]; periodSeries: unknown[]; onFocusItem: (k: string) => void; onChange: (patch: object) => void; correlation?: { returns: object } }) => (
    <div data-testid="analysis" data-correlation={Object.keys(p.correlation?.returns ?? {}).join(",")} data-items={p.items.map((i) => i.label).join(",")} data-periods={p.periodSeries.length}>
      <button type="button" onClick={() => p.onFocusItem(p.items[1].key)}>focus second</button>
      <button type="button" onClick={() => p.onChange({ open: false })}>close panel</button>
    </div>
  ),
  ShowPanelButton: ({ onClick }: { onClick: () => void }) => <button type="button" onClick={onClick}>Panel ▸</button>,
}));
vi.mock("@/components/strategies/StrategyEquityChart", () => ({
  default: (p: { series: { label: string; color: string }[] }) => (
    <div data-testid="strategy-chart" data-series={p.series.map((s) => s.label).join("|")} data-colors={p.series.map((s) => s.color).join(",")} />
  ),
}));

import { useResultsViewStore } from "@/stores/resultsViewStore";
import Workbench from "../Workbench";
import { DEFAULT_SIDE_PANEL, useCompareStore } from "@/stores/compareStore";
import { SERIES_PALETTE } from "@/constants/seriesPalette";
import { useRunHistoryStore } from "@/stores/runHistoryStore";

const result = (id: string, runNumber: number, sessionId = "s1") => ({
  id,
  session_id: sessionId,
  run_number: runNumber,
  status: "completed",
  label: null,
  metrics: {},
  equity_series: {
    dates: ["2020-01-01", "2023-12-31"],
    curves: { Combined: [100, 150], "Strategy: Alpha [alloc]": [50, 80], "Strategy: Beta [alloc]": [50, 70] },
  },
});

const statsRow = (runId: string, period: string, netProfit: number, pf: number | null, changed: unknown[] = []) => ({
  run_id: runId,
  session_id: "s1",
  period,
  start: "2020-01-01",
  end: "2023-12-31",
  bars: 1000,
  metrics: { NetProfit: netProfit, ProfitFactor: pf, MaxDD: 2.5, Sharpe: 1.5 },
  metric_states: pf === null ? { ProfitFactor: { status: "positive_infinity" } } : {},
  changed,
});

const strategyRow = (runId: string, strategy: string | null, netProfit: number) => ({
  run_id: runId,
  session_id: "s1",
  period: "Full",
  start: "2020-01-01",
  end: "2023-12-31",
  bars: 1000,
  changed: [],
  strategy,
  is_portfolio: strategy === null,
  source: "engine",
  metrics: { NetProfit: netProfit, Sharpe: 1 },
  metric_states: {},
  contribution: null,
  corr_to_book: null,
});

const strategyStats = () => ({
  period: "full",
  split_date: null,
  strategies_saved: { r1: true, r2: true },
  rows: [
    strategyRow("r1", null, 3000), strategyRow("r1", "Alpha", 2000), strategyRow("r1", "Beta", 1000),
    strategyRow("r2", null, 2500), strategyRow("r2", "Alpha", 1500), strategyRow("r2", "Beta", 1000),
  ],
});

// Run r1 alone has an SPY benchmark; both runs have a QQQ benchmark with different values.
const BENCHMARK_CURVES: Record<string, Record<string, number[]>> = {
  r1: { "Benchmark: SPY": [1, 2], "Benchmark: QQQ": [10, 11] },
  r2: { "Benchmark: QQQ": [20, 21] },
};

const withBenchmarks = (r: ReturnType<typeof result>) => ({
  ...r,
  equity_series: { ...r.equity_series, curves: { ...r.equity_series.curves, ...BENCHMARK_CURVES[r.id] } },
});

function setup(r2Session = "s2", scope = "g", benchmarks = false) {
  useCompareStore.setState({
    scopes: { [scope]: { runs: [{ sessionId: "s1", runId: "r1" }, { sessionId: r2Session, runId: "r2" }], baselineRunId: null, hidden: [], splitDate: null } },
    columns: ["NetProfit", "ProfitFactor", "MaxDD"],
    period: "full",
    valueMode: "values",
    equityMode: "cumulative",
    periodFreq: "Y",
    runColors: { r1: 0, r2: 1 },
    rowMode: "runs",
    sidePanel: DEFAULT_SIDE_PANEL,
    strategyColumns: ["NetProfit", "Sharpe"],
    strategyColors: {},
    pinnedMetric: null,
  });
  getRunCached.mockImplementation((_s: string, id: string) => {
    const r = id === "r1" ? result("r1", 7) : result("r2", 3, r2Session);
    return Promise.resolve(benchmarks ? withBenchmarks(r) : r);
  });
  getRunPeriods.mockImplementation((id: string) => Promise.resolve({ run_id: id, freq: "Y", periods: ["2020"], curves: { Combined: [5] }, primary: "Combined" }));
  getRunExposure.mockResolvedValue({ run_id: "r1", dates: [], exposure: [] });
  postStats.mockImplementation((body: { period: string; baseline_run_id: string | null; scope?: string }) =>
    body.scope === "strategies" ? Promise.resolve(strategyStats()) : Promise.resolve({
      period: body.period,
      split_date: null,
      rows: [
        statsRow("r1", "Full", 72061, null),
        statsRow("r2", "Full", 61341, 1.62, body.baseline_run_id ? [{ key: "strategies[A].entry", from: "ma_40", to: "ma_30" }] : []),
      ],
    }),
  );
  return render(
    <Workbench scope={scope} sessionName={(id) => (id === "s1" ? "Multi-ETF" : "Momentum")} />,
  );
}

describe("Workbench", () => {
  beforeEach(() => vi.clearAllMocks());

  it("shows one row per run with the chosen columns, ∞ for infinite PF", async () => {
    setup();
    await waitFor(() => expect(screen.getByText("72,061")).toBeTruthy());
    const grid = screen.getByRole("grid", { name: "Run comparison statistics" });
    expect(within(grid).getAllByRole("row")).toHaveLength(3);
    expect(within(grid).getByText("∞")).toBeTruthy();
    expect(within(grid).getByText("Multi-ETF")).toBeTruthy();
    expect(within(grid).getByText("Momentum")).toBeTruthy();
    expect(postStats).toHaveBeenCalledWith(expect.objectContaining({ run_ids: ["r1", "r2"], period: "full" }));
  });

  it("leaves out a ticked run without a curve and says so", async () => {
    setup();
    getRunCached.mockImplementation((_s: string, id: string) => Promise.resolve(
      id === "r1" ? result("r1", 7) : { ...result("r2", 3), kind: "rts_optimize", equity_series: null }));
    act(() => useCompareStore.getState().setRuns("g", [{ sessionId: "s1", runId: "r2" }, { sessionId: "s1", runId: "r1" }]));
    expect(await screen.findByText("Left out, no curve: #3 Optimize")).toBeTruthy();
    await waitFor(() => expect(postStats).toHaveBeenLastCalledWith(expect.objectContaining({ run_ids: ["r1"] })));
  });

  it("compares the shown runs in the order they were ticked, each under its own name", async () => {
    setup();
    act(() => useCompareStore.getState().setSidePanel({ kind: "correlation" }));
    const alike = () => screen.getByTestId("analysis").getAttribute("data-correlation");
    await waitFor(() => expect(alike()).toBe("Multi-ETF #7,Momentum #3"));
    act(() => useCompareStore.getState().toggleHidden("g", "r1"));
    expect(alike()).toBe("Momentum #3");
  });

  it("B sets the baseline: the Changed column and Δ view use it", async () => {
    setup("s1");
    await waitFor(() => expect(screen.getByText("72,061")).toBeTruthy());
    const grid = screen.getByRole("grid", { name: "Run comparison statistics" });
    fireEvent.keyDown(grid, { key: "ArrowDown" });
    fireEvent.keyDown(grid, { key: "b" });
    await waitFor(() => expect(postStats).toHaveBeenLastCalledWith(expect.objectContaining({ baseline_run_id: "r1" })));
    await waitFor(() => expect(within(grid).getByText("A.entry ma_30")).toBeTruthy());
    fireEvent.click(screen.getByRole("radio", { name: "Δ vs base" }));
    await waitFor(() => expect(within(grid).getByText("-10,720")).toBeTruthy());
  });

  it("in a portfolio's Runs tab, B pins that portfolio's baseline through the one baseline action", async () => {
    const pin = vi.spyOn(useResultsViewStore.getState(), "setBaseline").mockResolvedValue();
    setup("s1", "session:s1");
    await waitFor(() => expect(screen.getByText("72,061")).toBeTruthy());
    const grid = screen.getByRole("grid", { name: "Run comparison statistics" });
    fireEvent.keyDown(grid, { key: "ArrowDown" });
    fireEvent.keyDown(grid, { key: "b" });
    expect(pin).toHaveBeenCalledWith("s1", "r1");
    pin.mockRestore();
  });

  it("the Changed cell opens the script diff from the baseline to that run", async () => {
    useRunHistoryStore.setState({ diff: null });
    setup("s1");
    await waitFor(() => expect(screen.getByText("72,061")).toBeTruthy());
    const grid = screen.getByRole("grid", { name: "Run comparison statistics" });
    fireEvent.keyDown(grid, { key: "ArrowDown" });
    fireEvent.keyDown(grid, { key: "b" });
    const link = await screen.findByRole("button", { name: "What changed in run 3 since the baseline" });
    expect(link.textContent).toContain("A.entry ma_30");
    fireEvent.click(link);
    expect(useRunHistoryStore.getState().diff).toEqual({ a: "r1", b: "r2" });
  });

  it("a baseline from another portfolio marks the change as other portfolio", async () => {
    setup("s2");
    await waitFor(() => expect(screen.getByText("72,061")).toBeTruthy());
    const grid = screen.getByRole("grid", { name: "Run comparison statistics" });
    fireEvent.keyDown(grid, { key: "ArrowDown" });
    fireEvent.keyDown(grid, { key: "b" });
    await waitFor(() => expect(within(grid).getByText("other portfolio")).toBeTruthy());
  });

  it("IS/OOS asks the engine for split statistics and shades the OOS window", async () => {
    setup();
    await waitFor(() => expect(screen.getByText("72,061")).toBeTruthy());
    fireEvent.click(screen.getByRole("radio", { name: "OOS" }));
    await waitFor(() =>
      expect(postStats).toHaveBeenLastCalledWith(expect.objectContaining({ period: "oos", split_date: expect.stringMatching(/^2022-/) })),
    );
    expect(screen.getByTestId("equity").getAttribute("data-oos")).toMatch(/^2022-/);
    expect(screen.getByTestId("equity").getAttribute("data-shade-label")).toBe("OOS");
  });

  it("Space hides a run and its benchmarks from the charts, Right cycles the chart type", async () => {
    setup("s2", "g", true);
    await waitFor(() => expect(screen.getByTestId("equity").getAttribute("data-runs")).toBe("r1,r2"));
    expect(screen.getByTestId("equity").getAttribute("data-benchmarks")).toBe("Benchmark: SPY=0.00/1.00|Benchmark: QQQ=0.00/0.10");
    await waitFor(() => expect(screen.getByText("72,061")).toBeTruthy());
    const grid = screen.getByRole("grid", { name: "Run comparison statistics" });
    fireEvent.keyDown(grid, { key: "ArrowDown" });
    fireEvent.keyDown(grid, { key: " " });
    await waitFor(() => expect(screen.getByTestId("equity").getAttribute("data-runs")).toBe("r2"));
    // The hidden run's own benchmark goes; a shared name takes the visible run's values.
    expect(screen.getByTestId("equity").getAttribute("data-benchmarks")).toBe("Benchmark: QQQ=0.00/0.05");
    fireEvent.keyDown(grid, { key: "ArrowRight" });
    expect(screen.getByTestId("equity").getAttribute("data-mode")).toBe("log");
  });

  it("Copy puts a tab-separated table with headers on the clipboard", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
    setup();
    await waitFor(() => expect(screen.getByText("72,061")).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Copy" }));
    await waitFor(() => expect(writeText).toHaveBeenCalled());
    const [header, first] = (writeText.mock.calls[0][0] as string).split("\n");
    expect(header.split("\t")).toEqual(["Run", "Changed", "Dates", "Net Profit", "ProfitFactor", "MaxDD"]);
    expect(first.split("\t")[0]).toBe("Multi-ETF #7");
    expect(first.split("\t")[4]).toBe("∞");
  });

  it("F2 renames a run through the API", async () => {
    patchRunLabel.mockResolvedValue({ id: "r1", label: "ma 30/50", notes: "" });
    setup();
    await waitFor(() => expect(screen.getByText("72,061")).toBeTruthy());
    const grid = screen.getByRole("grid", { name: "Run comparison statistics" });
    fireEvent.keyDown(grid, { key: "ArrowDown" });
    fireEvent.keyDown(grid, { key: "F2" });
    const input = screen.getByRole("textbox", { name: "Run label" });
    fireEvent.change(input, { target: { value: "ma 30/50" } });
    fireEvent.keyDown(input, { key: "Enter" });
    await waitFor(() => expect(patchRunLabel).toHaveBeenCalledWith("r1", { label: "ma 30/50" }));
    expect(within(grid).getByText(/ma 30\/50/)).toBeTruthy();
  });

  it("the side panel gets one item per run, focuses a row on click, and closes to a full-width equity chart", async () => {
    setup();
    await waitFor(() => expect(screen.getByTestId("analysis").getAttribute("data-items")).toBe("Multi-ETF #7,Momentum #3"));
    fireEvent.click(screen.getByRole("button", { name: "focus second" }));
    const grid = screen.getByRole("grid", { name: "Run comparison statistics" });
    await waitFor(() => expect(within(grid).getAllByRole("row")[2].getAttribute("aria-selected")).toBe("true"));
    fireEvent.click(screen.getByRole("button", { name: "close panel" }));
    expect(screen.queryByTestId("analysis")).toBeNull();
    expect(useCompareStore.getState().sidePanel.open).toBe(false);
    fireEvent.click(screen.getByRole("button", { name: "Panel ▸" }));
    expect(screen.getByTestId("analysis")).toBeTruthy();
  });

  it("Strategies rows compare each strategy across the selected runs", async () => {
    setup();
    await waitFor(() => expect(screen.getByText("72,061")).toBeTruthy());
    fireEvent.click(screen.getByRole("radio", { name: "Strategies" }));
    await waitFor(() =>
      expect(postStats).toHaveBeenLastCalledWith(expect.objectContaining({ run_ids: ["r1", "r2"], scope: "strategies" })),
    );
    const grid = await screen.findByRole("grid", { name: "Strategy statistics" });
    await waitFor(() => expect(within(grid).getAllByText("Alpha")).toHaveLength(2));
    expect(within(grid).getByRole("columnheader", { name: /Run/ })).toBeTruthy();
    // One strategy across runs: the rows and curves take each run's colour.
    fireEvent.change(screen.getByLabelText("Strategy filter"), { target: { value: "Alpha" } });
    await waitFor(() => expect(within(grid).queryByText("Beta")).toBeNull());
    const chart = screen.getByTestId("strategy-chart");
    expect(chart.getAttribute("data-series")).toBe("Alpha · Multi-ETF #7|Alpha · Momentum #3");
    expect(chart.getAttribute("data-colors")).toBe(`${SERIES_PALETTE[0]},${SERIES_PALETTE[1]}`);
  });

  it("Custom period asks the engine for that window (default start = split date)", async () => {
    setup();
    await screen.findByText("72,061");
    fireEvent.click(screen.getByRole("radio", { name: "Custom" }));
    await waitFor(() => expect(postStats).toHaveBeenLastCalledWith(expect.objectContaining({ period: "custom", start: expect.any(String), end: null })));
    fireEvent.change(screen.getByLabelText("Custom period start"), { target: { value: "2021-01-01" } });
    fireEvent.change(screen.getByLabelText("Custom period end"), { target: { value: "2022-06-30" } });
    await waitFor(() => expect(postStats).toHaveBeenLastCalledWith(expect.objectContaining({ period: "custom", start: "2021-01-01", end: "2022-06-30" })));
    const equity = screen.getByTestId("equity");
    expect(equity.getAttribute("data-oos")).toBe("2021-01-01");
    expect(equity.getAttribute("data-shade-to")).toBe("2022-06-30");
    expect(equity.getAttribute("data-shade-label")).toBe("Custom");
  });

  it("pins a metric as the first metric column and the panel metric", async () => {
    setup();
    await screen.findByText("72,061");
    fireEvent.click(screen.getByRole("button", { name: /^Pin Worst fall/ }));
    const state = useCompareStore.getState();
    expect(state.pinnedMetric).toBe("MaxDD");
    expect(state.sidePanel.metric).toBe("MaxDD");
    expect(state.sidePanel.kind).toBe("metric");
    const headers = screen.getAllByRole("columnheader").map((h) => h.textContent ?? "");
    expect(headers[3]).toBe("Worst fall");
    // Choosing another panel metric releases the pin.
    useCompareStore.getState().setSidePanel({ metric: "Sharpe" });
    expect(useCompareStore.getState().pinnedMetric).toBe(null);
  });

  it("focuses the requested run's row", async () => {
    useCompareStore.setState({ pinnedMetric: null });
    const view = setup();
    await screen.findByText("72,061");
    view.rerender(<Workbench scope="g" sessionName={() => "X"} focusRunId="r2" focusSignal={1} />);
    await waitFor(() => expect(document.querySelector('[data-row-key="r2:Full"]')?.getAttribute("aria-selected")).toBe("true"));
  });
});

