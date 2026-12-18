import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";

const { getExtendedMetrics, getExecutionPreview } = vi.hoisted(() => ({
  getExtendedMetrics: vi.fn(),
  getExecutionPreview: vi.fn(),
}));
const { listAnalysisJobs, getMonteCarlo, getWalkForward, listOptimizations } = vi.hoisted(() => ({
  listAnalysisJobs: vi.fn(),
  getMonteCarlo: vi.fn(),
  getWalkForward: vi.fn(),
  listOptimizations: vi.fn(),
}));

vi.mock("@/api/runs", () => ({
  getExtendedMetrics,
  getExecutionPreview,
}));
vi.mock("@/api/analysis", () => ({
  listAnalysisJobs,
  getMonteCarlo,
  getWalkForward,
}));
vi.mock("@/api/optimize", () => ({ listOptimizations }));
const { postStats } = vi.hoisted(() => ({ postStats: vi.fn() }));
vi.mock("@/api/compare", () => ({ postStats, getMetricRegistry: vi.fn().mockRejectedValue(new Error("offline")) }));

vi.mock("../StatCards", () => ({
  default: (props: { metrics: unknown; baseline?: unknown; metricStates?: unknown; funding?: unknown; benchmarkMetrics?: unknown }) => (
    <div
      data-testid="kpi-cards"
      data-metrics={JSON.stringify(props.metrics)}
      data-baseline={JSON.stringify(props.baseline ?? null)}
      data-metric-states={JSON.stringify(props.metricStates ?? null)}
      data-funding={JSON.stringify(props.funding ?? null)}
      data-benchmark={JSON.stringify(props.benchmarkMetrics)}
    />
  ),
}));

vi.mock("../EquityCurve", () => ({
  default: (props: {
    showTrades?: boolean;
    equitySeries: unknown;
    onSelectTrade?: (i: number) => void;
    baseline?: unknown;
    falls?: { number: number }[];
    onPickFall?: (number: number) => void;
  }) => (
    <div
      data-testid="equity-curve"
      data-baseline={JSON.stringify(props.baseline ?? null)}
      data-series={JSON.stringify(props.equitySeries)}
      data-show-trades={String(!!props.showTrades)}
      data-has-select={String(!!props.onSelectTrade)}
      data-falls={JSON.stringify(props.falls ?? null)}
      onClick={() => props.onSelectTrade?.(2)}
    >
      {props.falls?.map((f) => <button key={f.number} onClick={(e) => { e.stopPropagation(); props.onPickFall?.(f.number); }}>{`fall ${f.number}`}</button>)}
    </div>
  ),
}));

vi.mock("../DrawdownStatsTable", () => ({
  default: (props: { stats: unknown; onPick?: (number: number) => void }) => (
    <div
      data-testid="drawdown-stats-table"
      data-stats={JSON.stringify(props.stats)}
      onClick={() => props.onPick?.(1)}
    />
  ),
}));

const chart = vi.hoisted(() => (name: string) => ({
  default: (props: { run?: { id: string }; window?: { start: string } | null; onSelectSymbol?: (s: string) => void }) => (
    <div data-testid={name} data-run={props.run?.id} data-start={props.window?.start} onClick={() => props.onSelectSymbol?.("AAPL")} />
  ),
}));
vi.mock("../ExposureChart", () => chart("exposure-chart"));
vi.mock("../MonthlyHeatmap", () => chart("monthly-heatmap"));
vi.mock("../SymbolBars", () => chart("symbol-bars"));
vi.mock("../TradeReturns", () => chart("trade-returns"));

import OverviewTab from "../OverviewTab";
import { resolveWindow } from "@/utils/resultPeriod";
import { clearPeriodStats } from "@/stores/periodStats";
import type { RunResult } from "@/types/run";

const RUN: RunResult = {
  id: "r1",
  session_id: "s1",
  run_number: 1,
  status: "completed",
  error_message: null,
  metrics: { Sharpe: 1.42, CAGR: 0.12 },
  equity_series: {
    dates: ["2020-01-02"],
    curves: { Combined: [100000] },
    drawdowns: { Combined: [0] },
  },
  trades: [],
  duration_ms: 1500,
  created_at: "2026-01-01T00:00:00Z",
  logs: [],
};

const RUN_WITH_TRADES: RunResult = {
  ...RUN,
  trades: [
    {
      symbol: "AAPL",
      side: "long",
      entry_date: "2020-01-02",
      exit_date: "2020-01-15",
      entry_price: 150,
      exit_price: 160,
      pnl: 10,
      pnl_pct: 0.067,
      bars_held: 10,
    },
  ],
};

const EXTENDED = {
  recovery_factor: 2.34,
  max_consecutive_wins: 7,
  max_consecutive_losses: 4,
};

describe("OverviewTab", () => {
  beforeEach(() => {
    getExtendedMetrics.mockReset();
    // Default: no extended metrics available (e.g. endpoint not reached yet).
    getExtendedMetrics.mockRejectedValue(new Error("not loaded"));
    getExecutionPreview.mockRejectedValue(new Error("not loaded"));
    getExecutionPreview.mockRejectedValue(new Error("not loaded"));
    listAnalysisJobs.mockReset();
    getMonteCarlo.mockReset();
    getWalkForward.mockReset();
    listOptimizations.mockReset();
    listAnalysisJobs.mockResolvedValue([]);
    listOptimizations.mockResolvedValue([]);
  });

  it("renders KpiCards with metrics", () => {
    render(<OverviewTab run={RUN} />);
    expect(screen.getByTestId("kpi-cards")).toBeTruthy();
  });

  it("renders EquityCurve with equity series", () => {
    render(<OverviewTab run={RUN} />);
    expect(screen.getByTestId("equity-curve")).toBeTruthy();
  });

  it("renders the full per-run stats table below the KPI cards", () => {
    render(<OverviewTab run={RUN} />);
    expect(screen.getByTestId("full-stats-table")).toBeTruthy();
    // CAGR comes from the registry (Return group), formatted ×100.
    expect(screen.getByText("CAGR")).toBeTruthy();
    expect(screen.getByText("12.00%")).toBeTruthy();
  });

  // X8: quantified drawdown / underwater stats below the full stats table.
  it("renders the drawdown stats table fed by the run's equity series", () => {
    render(<OverviewTab run={{ ...RUN, equity_series: { dates: ["2020-01-02", "2020-01-03"], curves: { Combined: [100000, 90000] } } }} />);
    const stats = JSON.parse(screen.getByTestId("drawdown-stats-table").getAttribute("data-stats") || "null");
    expect(stats.totalBars).toBe(2);
    expect(stats.episodes[0].depthPct).toBeCloseTo(-10, 9);
  });

  it("passes correct metrics to KpiCards", () => {
    render(<OverviewTab run={RUN} />);
    const kpi = screen.getByTestId("kpi-cards");
    const metrics = JSON.parse(kpi.getAttribute("data-metrics") || "null");
    expect(metrics.Sharpe).toBe(1.42);
  });

  it("passes persisted metric states from the run receipt to result views", () => {
    const run = {
      ...RUN,
      receipt: {
        result: {
          metric_states: { ProfitFactor: { status: "positive_infinity" } },
        },
      },
    };
    render(<OverviewTab run={run} />);
    const states = JSON.parse(
      screen.getByTestId("kpi-cards").getAttribute("data-metric-states") || "null",
    );
    expect(states.ProfitFactor.status).toBe("positive_infinity");
    expect(screen.getByText("∞")).toBeTruthy();
  });

  // G2: the cards compare with the baseline run; only a pinned one is drawn.
  it("forwards the baseline run to the cards and draws only a pinned baseline", () => {
    const before: RunResult = {
      ...RUN,
      id: "r0",
      run_number: 7,
      metrics: { Sharpe: 1.2 },
      equity_series: { dates: ["2020-01-02"], curves: { Combined: [99000] } },
      rts: { kind: "rts_test", tables: {}, files: [], warnings: [], funding: -5, metric_states: { ProfitFactor: { status: "positive_infinity" } } },
    };
    const { rerender } = render(<OverviewTab run={RUN} baseline={{ run: before, pinned: false }} />);
    const cards = () => JSON.parse(screen.getByTestId("kpi-cards").getAttribute("data-baseline") || "null");
    const curve = () => JSON.parse(screen.getByTestId("equity-curve").getAttribute("data-baseline") || "null");
    expect(cards().metrics.Sharpe).toBe(1.2);
    expect(cards().funding).toBe(-5);
    expect(cards().metricStates.ProfitFactor.status).toBe("positive_infinity");
    expect(cards().title).toContain("previous run");
    expect(curve()).toBeNull();
    rerender(<OverviewTab run={RUN} baseline={{ run: before, pinned: true }} />);
    expect(cards().title).toContain("pinned baseline");
    expect(curve()).toEqual({ name: "Baseline #7", dates: ["2020-01-02"], values: [99000] });
  });

  it("passes the RTS funding total and the RTS metric states to the cards", () => {
    render(
      <OverviewTab
        run={{ ...RUN, rts: { kind: "rts_test", tables: {}, files: [], warnings: [], funding: -12.5, metric_states: { ProfitFactor: { status: "positive_infinity" } } } }}
      />,
    );
    const cards = screen.getByTestId("kpi-cards");
    expect(JSON.parse(cards.getAttribute("data-funding") || "null")).toBe(-12.5);
    expect(JSON.parse(cards.getAttribute("data-metric-states") || "null").ProfitFactor.status).toBe("positive_infinity");
  });

  // X14: a click on an equity-curve trade marker bubbles the trade index up via
  // onOpenTrade so the parent can open it in the Trades tab.
  it("forwards equity-curve marker clicks to onOpenTrade (X14)", () => {
    const onOpenTrade = vi.fn();
    render(<OverviewTab run={RUN_WITH_TRADES} onOpenTrade={onOpenTrade} />);
    const equityCurve = screen.getByTestId("equity-curve");
    expect(equityCurve.getAttribute("data-has-select")).toBe("true");
    fireEvent.click(equityCurve);
    expect(onOpenTrade).toHaveBeenCalledWith(2);
  });

  // --- Trade toggle tests ---

  it("shows trade toggle button when trades exist", () => {
    render(<OverviewTab run={RUN_WITH_TRADES} />);
    expect(screen.getByText(/Trades/)).toBeTruthy();
  });

  it("does not show trade toggle button when trades array is empty", () => {
    render(<OverviewTab run={RUN} />);
    expect(screen.queryByText(/Trades/)).toBeNull();
  });

  it("does not show trade toggle button when trades is null", () => {
    render(<OverviewTab run={{ ...RUN, trades: null }} />);
    expect(screen.queryByText(/Trades/)).toBeNull();
  });

  it("toggles showTrades on EquityCurve when clicking trade button", () => {
    render(<OverviewTab run={RUN_WITH_TRADES} />);
    const equityCurve = screen.getByTestId("equity-curve");

    // Initially showTrades is false
    expect(equityCurve.getAttribute("data-show-trades")).toBe("false");

    // Click toggle to enable
    fireEvent.click(screen.getByText(/Trades/));
    expect(equityCurve.getAttribute("data-show-trades")).toBe("true");

    // Click again to disable
    fireEvent.click(screen.getByText(/Trades/));
    expect(equityCurve.getAttribute("data-show-trades")).toBe("false");
  });

  describe("Robustness summary (P3.2)", () => {
    it("is hidden when nothing is computed, without repeated result fetches (G3)", async () => {
      render(<OverviewTab run={RUN} />);

      await waitFor(() => expect(listOptimizations).toHaveBeenCalledTimes(1));
      await waitFor(() => expect(listAnalysisJobs).toHaveBeenCalledTimes(1));
      expect(screen.queryByTestId("robustness-card")).toBeNull();
      expect(getMonteCarlo).not.toHaveBeenCalled();
      expect(getWalkForward).not.toHaveBeenCalled();
    });

    it("sits below the key numbers and links an RTS script's sweeps (G3)", async () => {
      listAnalysisJobs.mockResolvedValue([
        { job_id: "mc1", type: "monte_carlo", status: "completed", progress: 100, created_at: "2026-01-02" },
      ]);
      getMonteCarlo.mockResolvedValue({
        job_id: "mc1", run_id: "r1", status: "completed", method: "block_bootstrap",
        n_simulations: 500, duration_ms: 20, progress: 100,
        percentile_curves: null, original_curve: null, metric_distributions: null, summary_stats: null,
        original_rank: { final_return: { value: 0.12, percentile: 82 } },
        risk_of_ruin: {},
      });
      const onOpenSweeps = vi.fn();
      render(<OverviewTab run={{ ...RUN, kind: "rts_test" }} onOpenSweeps={onOpenSweeps} />);

      const card = await screen.findByTestId("robustness-card");
      const cards = screen.getByTestId("kpi-cards");
      expect(cards.compareDocumentPosition(card) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
      // An authored RTS run has no portfolio config: no walk-forward or Optimize action.
      expect(screen.getAllByText("Not computed")).toHaveLength(2);
      expect(screen.queryByRole("button", { name: /run walk-forward/i })).toBeNull();
      expect(screen.queryByRole("button", { name: /open optimize/i })).toBeNull();
      fireEvent.click(screen.getByTestId("robustness-open-sweeps"));
      expect(onOpenSweeps).toHaveBeenCalled();
    });

    it("renders an existing Monte Carlo final-return percentile and risk of ruin", async () => {
      listAnalysisJobs.mockResolvedValue([
        { job_id: "mc1", type: "monte_carlo", status: "completed", progress: 100, created_at: "2026-01-02" },
      ]);
      getMonteCarlo.mockResolvedValue({
        job_id: "mc1", run_id: "r1", status: "completed", method: "block_bootstrap",
        n_simulations: 500, duration_ms: 20, progress: 100,
        percentile_curves: null, original_curve: null, metric_distributions: null, summary_stats: null,
        original_rank: { final_return: { value: 0.12, percentile: 82 } },
        risk_of_ruin: { "0.25": 0.12, "0.5": 0.01 },
      });

      render(<OverviewTab run={RUN} />);

      expect(await screen.findByText("82nd percentile")).toBeTruthy();
      expect(screen.getByText(/25% DD: 12.0%/)).toBeTruthy();
      expect(screen.getByText(/50% DD: 1.0%/)).toBeTruthy();
      expect(getMonteCarlo).toHaveBeenCalledTimes(1);
    });

    it("renders an unknown optimization verdict in amber", async () => {
      listOptimizations.mockResolvedValue([{
        id: "o1", session_id: "s1", status: "completed", spec: {}, total_trials: 2,
        completed_trials: 2, failed_trials: 0, best_run_id: "r1", trial_summaries: [],
        overfit: { verdict: "needs_review", scope: "oos" },
      }]);

      render(<OverviewTab run={{ ...RUN, optimization_id: "o1" }} />);

      const verdict = await screen.findByTestId("robustness-overfit-verdict");
      expect(verdict.textContent).toBe("needs_review");
      expect(verdict.className).toContain("amber");
    });

    it("does not borrow WFO efficiency from another run in the session", async () => {
      listOptimizations.mockResolvedValue([{
        id: "other-run-wfo", session_id: "s1", status: "completed",
        spec: { method: "wfo" }, total_trials: 2, completed_trials: 2,
        failed_trials: 0, best_run_id: "r-other", trial_summaries: [],
        wfo: { wfe_mean: 0.73 },
      }]);

      render(<OverviewTab run={RUN} />);

      await waitFor(() => expect(listOptimizations).toHaveBeenCalledTimes(1));
      expect(screen.queryByTestId("robustness-card")).toBeNull();
      expect(screen.queryByText(/WFO mean/)).toBeNull();
    });
  });

  // X7: surface the previously orphaned extended metrics (recovery factor,
  // W/L streaks) from /runs/{id}/extended-metrics in the full stats table.
  describe("orphaned extended metrics (X7)", () => {
    it("fetches extended metrics for the active run", async () => {
      getExtendedMetrics.mockResolvedValue(EXTENDED);
      render(<OverviewTab run={RUN} />);
      await waitFor(() =>
        expect(getExtendedMetrics).toHaveBeenCalledWith("s1", "r1"),
      );
    });

    it("renders recovery factor and W/L streaks in the stats table", async () => {
      getExtendedMetrics.mockResolvedValue(EXTENDED);
      render(<OverviewTab run={RUN} />);
      expect(await screen.findByText("Recovery Factor")).toBeTruthy();
      expect(screen.getByText("2.34")).toBeTruthy();
      expect(screen.getByText("Max Consec. Wins")).toBeTruthy();
      expect(screen.getByText("7")).toBeTruthy();
      expect(screen.getByText("Max Consec. Losses")).toBeTruthy();
      expect(screen.getByText("4")).toBeTruthy();
    });

    it("merges extended metrics into the KpiCards metrics (recovery factor)", async () => {
      getExtendedMetrics.mockResolvedValue(EXTENDED);
      render(<OverviewTab run={RUN} />);
      await waitFor(() => {
        const kpi = screen.getByTestId("kpi-cards");
        const metrics = JSON.parse(kpi.getAttribute("data-metrics") || "null");
        expect(metrics.RecoveryFactor).toBe(2.34);
        // The engine-provided metrics are still present and not clobbered.
        expect(metrics.Sharpe).toBe(1.42);
      });
    });

    it("still renders the engine metrics when extended metrics fail to load", async () => {
      // Default beforeEach rejects — the table must still show base metrics.
      render(<OverviewTab run={RUN} />);
      expect(await screen.findByText("CAGR")).toBeTruthy();
      expect(screen.queryByText("Recovery Factor")).toBeNull();
    });

    it("does not fetch extended metrics for a non-completed run", () => {
      render(<OverviewTab run={{ ...RUN, status: "running" }} />);
      expect(getExtendedMetrics).not.toHaveBeenCalled();
    });
  });

  describe("worst falls", () => {
    const day = (i: number) => `2020-01-${String(i + 1).padStart(2, "0")}`;
    // Falls of 5%, 20%, 10% and 2%, then one of 30% that never recovers.
    const VALUES = [100, 95, 100, 80, 100, 90, 101, 98.98, 102, 71.4, 80];
    const FALLING: RunResult = { ...RUN, equity_series: { dates: VALUES.map((_, i) => day(i)), curves: { Combined: VALUES } } };
    const falls = () => JSON.parse(screen.getByTestId("equity-curve").getAttribute("data-falls")!);
    const brief = () => falls().map((f: { number: number; start: string; end: string }) => [f.number, f.start, f.end]);

    it("gives the chart the three deepest, peak to recovery or the last bar, and can switch them off", () => {
      const onRangeChange = vi.fn();
      render(<OverviewTab run={FALLING} onRangeChange={onRangeChange} />);
      expect(brief()).toEqual([[1, day(8), day(10)], [2, day(2), day(4)], [3, day(4), day(6)]]);
      const stats = JSON.parse(screen.getByTestId("drawdown-stats-table").getAttribute("data-stats")!);
      expect(stats.episodes).toHaveLength(5);
      fireEvent.click(screen.getByText("fall 2"));
      expect(onRangeChange).toHaveBeenLastCalledWith([day(2), day(4)]);
      fireEvent.click(screen.getByTestId("drawdown-stats-table"));
      expect(onRangeChange).toHaveBeenLastCalledWith([day(8), day(10)]);
      fireEvent.click(screen.getByRole("button", { name: "Toggle worst falls" }));
      expect(falls()).toBeNull();
    });

    it("never goes outside the shown period and does not shade a fall that fills it", async () => {
      postStats.mockResolvedValue({ period: "custom", split_date: null, rows: [{ run_id: "r1", metrics: { Sharpe: 1 }, metric_states: {} }] });
      const onRangeChange = vi.fn();
      const at = (a: number, b: number) =>
        resolveWindow({ kind: "custom", start: day(a), end: day(b) }, FALLING.equity_series)!;
      // The 20% fall starts on the bar before this period.
      const { rerender } = render(<OverviewTab run={FALLING} window={at(3, 7)} onRangeChange={onRangeChange} />);
      expect(brief()[0]).toEqual([1, day(3), day(4)]);
      fireEvent.click(screen.getByTestId("drawdown-stats-table"));
      expect(onRangeChange).toHaveBeenCalledExactlyOnceWith([day(3), day(4)]);
      rerender(<OverviewTab run={FALLING} window={at(2, 4)} onRangeChange={onRangeChange} />);
      expect(falls()).toEqual([]);
      expect(screen.queryByRole("button", { name: "Toggle worst falls" })).toBeNull();
      fireEvent.click(screen.getByTestId("drawdown-stats-table"));
      expect(onRangeChange).toHaveBeenCalledTimes(1);
      await waitFor(() => expect(screen.getByTestId("kpi-cards")).toBeTruthy());
    });
  });

  it("hands a picked benchmark's numbers on, and keeps today's rule when nothing was picked", () => {
    const numbers = (id: string, cagr: number) => ({
      status: "available" as const, benchmark_id: id, benchmark_label: `Benchmark: ${id}`, benchmark: { CAGR: cagr },
    });
    const run = { ...RUN, benchmark_metrics: numbers("QQQ", 0.07) };
    const cards = () => screen.getByTestId("kpi-cards").getAttribute("data-benchmark");
    const { rerender } = render(<OverviewTab run={run} />);
    expect(cards()).toBeNull();
    expect(screen.getByText("7.00%")).toBeTruthy();
    rerender(<OverviewTab run={run} benchmarkMetrics={numbers("SPY", 0.05)} />);
    expect(JSON.parse(cards()!).benchmark_id).toBe("SPY");
    expect(screen.getByText("5.00%")).toBeTruthy();
    rerender(<OverviewTab run={run} benchmarkMetrics={null} />);
    expect(cards()).toBe("null");
    expect(screen.queryByText("7.00%")).toBeNull();
  });

  // G3: a part of the run shows the engine metrics recomputed for its bars.
  describe("results period", () => {
    const LONG: RunResult = {
      ...RUN,
      metrics: { Sharpe: 1.42, CAGR: 0.12, "Initial Capital": 100000 },
      rts: { kind: "rts_test", tables: {}, files: [], warnings: [], funding: -12.5 },
      equity_series: {
        dates: ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"],
        curves: { Combined: [100000, 101000, 99000, 103000] },
      },
    };
    const statsRow = (run_id: string, sharpe: number) => ({
      run_id, session_id: "s1", period: "Custom", start: "2020-01-06", end: "2020-01-07", bars: 2, changed: [],
      metrics: { Sharpe: sharpe, CAGR: 0.5, Trades: null }, metric_states: { ProfitFactor: { status: "positive_infinity" } },
    });

    beforeEach(() => {
      clearPeriodStats();
      postStats.mockReset();
      postStats.mockImplementation((body: { run_ids: string[] }) =>
        Promise.resolve({ period: "custom", split_date: null, rows: [statsRow(body.run_ids[0], body.run_ids[0] === "r1" ? 2.5 : 0.7)] }));
    });

    it("asks for the window's stats and shows them on the cards and the stats table", async () => {
      const win = resolveWindow({ kind: "custom", start: "2020-01-06", end: "2020-01-07" }, LONG.equity_series, 100000)!;
      render(<OverviewTab run={LONG} window={win} />);
      await waitFor(() => expect(screen.getByTestId("kpi-cards")).toBeTruthy());
      expect(postStats).toHaveBeenCalledWith({ run_ids: ["r1"], period: "custom", start: "2020-01-06", end: "2020-01-07" });
      const cards = screen.getByTestId("kpi-cards");
      expect(JSON.parse(cards.getAttribute("data-metrics")!)).toEqual({ Sharpe: 2.5, CAGR: 0.5 });
      expect(JSON.parse(cards.getAttribute("data-metric-states")!)).toEqual({ ProfitFactor: { status: "positive_infinity" } });
      // Funding is a whole-run total: no card in a part of the run.
      expect(cards.getAttribute("data-funding")).toBe("null");
      expect(screen.getByText("50.00%")).toBeTruthy();
      // The drawdown table gets the window's bars with the bar before them.
      const dd = JSON.parse(screen.getByTestId("drawdown-stats-table").getAttribute("data-stats")!);
      expect(dd.totalBars).toBe(3);
      expect(dd.episodes[0].peakDate).toBe("2020-01-03");
    });

    it("compares with the baseline's same window", async () => {
      const win = resolveWindow({ kind: "custom", start: "2020-01-06", end: "2020-01-07" }, LONG.equity_series, 100000)!;
      const base = { run: { ...LONG, id: "r0", run_number: 0 }, pinned: true };
      render(<OverviewTab run={LONG} window={win} baseline={base} />);
      await waitFor(() => expect(JSON.parse(screen.getByTestId("kpi-cards").getAttribute("data-baseline")!)?.metrics).toEqual({ Sharpe: 0.7, CAGR: 0.5 }));
      expect(postStats).toHaveBeenCalledWith({ run_ids: ["r0"], period: "custom", start: "2020-01-06", end: "2020-01-07" });
    });

    it("puts the main charts on the page, all for the shown period", () => {
      const win = resolveWindow({ kind: "custom", start: "2020-01-06", end: "2020-01-07" }, LONG.equity_series, 100000)!;
      const onSelectSymbol = vi.fn();
      render(<OverviewTab run={LONG} window={win} onSelectSymbol={onSelectSymbol} />);
      const charts = [...screen.getByTestId("overview-charts").querySelectorAll("[data-testid]")];
      expect(charts.map((c) => c.getAttribute("data-testid"))).toEqual(["monthly-heatmap", "trade-returns", "exposure-chart", "symbol-bars"]);
      expect(charts.map((c) => c.getAttribute("data-start"))).toEqual(Array(4).fill("2020-01-06"));
      expect(charts[2].getAttribute("data-run")).toBe("r1");
      fireEvent.click(charts[3]);
      expect(onSelectSymbol).toHaveBeenCalledWith("AAPL");
    });

    it("says why a run without an equity curve has no charts, and keeps its numbers", () => {
      render(<OverviewTab run={{ ...LONG, equity_series: null }} window={null} />);
      expect(screen.getByTestId("no-equity").textContent).toContain("without its equity curve");
      expect(screen.queryByTestId("equity-curve")).toBeNull();
      expect(screen.queryByTestId("overview-charts")).toBeNull();
      // No table that says the equity never fell.
      expect(screen.queryByTestId("drawdown-stats-table")).toBeNull();
      expect(JSON.parse(screen.getByTestId("kpi-cards").getAttribute("data-metrics")!).Sharpe).toBe(1.42);
    });

    it("uses the saved metrics for the whole run", () => {
      const win = resolveWindow({ kind: "all" }, LONG.equity_series, 100000)!;
      render(<OverviewTab run={LONG} window={win} />);
      expect(postStats).not.toHaveBeenCalled();
      expect(JSON.parse(screen.getByTestId("kpi-cards").getAttribute("data-funding")!)).toBe(-12.5);
    });
  });
});
