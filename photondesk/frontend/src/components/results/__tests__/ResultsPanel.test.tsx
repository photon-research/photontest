import { beforeEach, describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent, waitFor, act, within } from "@testing-library/react";

vi.mock("@/utils/csv", () => ({
  downloadCsv: vi.fn(),
}));

const downloadXlsxMock = vi.fn();
vi.mock("@/utils/xlsx", () => ({
  downloadXlsx: (...args: unknown[]) => downloadXlsxMock(...args),
}));

const downloadTextFileMock = vi.fn();
vi.mock("@/utils/download", () => ({
  downloadTextFile: (...args: unknown[]) => downloadTextFileMock(...args),
}));

const exportRunCodeMock = vi.fn();
vi.mock("@/api/runs", () => ({
  exportRunCode: (...args: unknown[]) => exportRunCodeMock(...args),
  runFileUrl: vi.fn(),
}));

const getRunCachedMock = vi.fn();
vi.mock("@/stores/runCache", () => ({
  getRunCached: (...args: unknown[]) => getRunCachedMock(...args),
}));

// By itself the page asks for SPY; most tests have no prices.
const getRunBenchmarkMock = vi.fn(async (..._args: never[]): Promise<unknown> => ({ equity: null, benchmark_metrics: { status: "unavailable" } }));
vi.mock("@/api/compare", async (original) => ({
  ...(await original<typeof import("@/api/compare")>()),
  getRunBenchmark: (...args: never[]) => getRunBenchmarkMock(...args),
}));

const overviewProps = vi.fn();
const monthlyProps = vi.fn();
vi.mock("../OverviewTab", () => ({
  default: (props: {
    baseline?: { run: { id: string; metrics: unknown }; pinned: boolean } | null;
    onOpenTrade?: (i: number) => void;
    window?: { label: string; i0: number; i1: number } | null;
    onRangeChange?: (r: [string, string] | null) => void;
    onSelectSymbol?: (symbol: string) => void;
  }) => overviewProps(props) ?? (
    <div
      data-testid="overview-tab"
      data-prev-metrics={JSON.stringify(props.baseline?.run.metrics ?? null)}
      data-baseline-id={props.baseline?.run.id ?? ""}
      data-baseline-pinned={String(!!props.baseline?.pinned)}
      data-window={props.window ? `${props.window.label}:${props.window.i0}-${props.window.i1}` : ""}
    >
      <button data-testid="open-trade-btn" onClick={() => props.onOpenTrade?.(2)}>open trade 2</button>
      <button data-testid="drag-range-btn" onClick={() => props.onRangeChange?.(["2020-01-03", "2020-01-06"])}>drag</button>
      <button data-testid="reset-range-btn" onClick={() => props.onRangeChange?.(null)}>reset</button>
      <button data-testid="overview-symbol-btn" onClick={() => props.onSelectSymbol?.("IWM")}>IWM</button>
    </div>
  ),
}));
vi.mock("../TradesTab", () => ({
  default: (props: {
    sessionId?: string;
    runId?: string;
    strategyFilter?: string;
    symbolFilter?: string;
    openTradeIndex?: number | null;
    window?: { label: string } | null;
  }) => (
    <div
      data-testid="trades-tab"
      data-window={props.window?.label ?? ""}
      data-session-id={props.sessionId}
      data-run-id={props.runId}
      data-strategy-filter={props.strategyFilter ?? ""}
      data-symbol-filter={props.symbolFilter ?? ""}
      data-open-trade-index={props.openTradeIndex ?? ""}
    />
  ),
}));
vi.mock("../StrategiesTab", () => ({
  default: (props: { onSelectStrategy?: (n: string) => void }) => (
    <div data-testid="strategies-tab">
      <button data-testid="select-strategy-btn" onClick={() => props.onSelectStrategy?.("Beta")}>
        select Beta
      </button>
    </div>
  ),
}));
vi.mock("../SymbolsTab", () => ({
  default: (props: { onSelectSymbol?: (s: string) => void }) => (
    <div data-testid="symbols-tab">
      <button data-testid="select-symbol-btn" onClick={() => props.onSelectSymbol?.("QQQ")}>
        select QQQ
      </button>
    </div>
  ),
}));
vi.mock("../HonestyLine", () => ({ default: () => <div data-testid="honesty-line" /> }));
vi.mock("../report/SignalPage", () => ({ default: () => <div data-testid="signal-page" /> }));
vi.mock("@/hooks/useScriptReport", () => ({ useScriptReport: () => ({ job: null, error: null, active: false, start: vi.fn(), cancel: vi.fn() }) }));
vi.mock("../robustness/RobustnessTab", () => ({
  default: (p: { sessionId: string; runIsVariant?: boolean }) => <div data-testid="robustness-tab" data-session={p.sessionId} data-variant={String(!!p.runIsVariant)} />,
}));
vi.mock("../alone/AloneTab", () => ({
  default: (p: { sessionId: string }) => <div data-testid="alone-tab" data-session={p.sessionId} />,
}));
vi.mock("../MonthlyHeatmap", () => ({ default: (p: object) => monthlyProps(p) ?? <div data-testid="monthly-table" /> }));
vi.mock("../ReturnSpread", () => ({ default: () => <div data-testid="return-spread" /> }));
vi.mock("../PeriodsTab", () => ({
  default: (p: { onPick: (period: { kind: string }) => void }) => (
    <div data-testid="periods-tab"><button data-testid="pick-1y" onClick={() => p.onPick({ kind: "1y" })}>1Y</button></div>
  ),
}));
vi.mock("../RollingTab", () => ({ default: () => <div data-testid="rolling-tab" /> }));
vi.mock("../CorrelationTab", () => ({ default: () => <div data-testid="correlation-tab" /> }));
vi.mock("../BreakdownTab", () => ({ default: () => <div data-testid="breakdown-tab" /> }));
vi.mock("../RebalanceTab", () => ({ default: () => <div data-testid="rebalance-tab" /> }));
vi.mock("../alone/RefusedEntries", () => ({ default: () => <div data-testid="refused-entries" /> }));
vi.mock("../ExposureChart", () => ({
  default: () => <div data-testid="exposure-tab" />,
}));
vi.mock("../AnalysisTab", () => ({
  default: (p: { section: string }) => <div data-testid="analysis-tab" data-section={p.section} />,
}));
vi.mock("../JournalTab", () => ({
  default: () => <div data-testid="journal-tab" />,
}));

vi.mock("../RunsCompareTab", () => ({
  default: (p: { focusRunId?: string | null; focusSignal?: number }) => (
    <div data-testid="runs-compare-tab" data-focus={p.focusRunId ?? ""} data-signal={String(p.focusSignal ?? 0)} />
  ),
}));

import ResultsPanel from "../ResultsPanel";
import { StatsHistory } from "../RtsTablesView";
import { clearBenchmarks, useBenchmarkStore } from "@/stores/benchmarkStore";
import { useResultsViewStore } from "@/stores/resultsViewStore";
import { RESULTS_VIEW_EVENT } from "@/stores/agentFollowStore";
import type { RunResult } from "@/types/run";

const COMPLETED_RUN: RunResult = {
  id: "r001",
  session_id: "s001",
  run_number: 1,
  status: "completed",
  error_message: null,
  metrics: { Sharpe: 1.42, CAGR: 0.12 },
  equity_series: {
    dates: ["2020-01-02"],
    curves: { Combined: [100000] },
  },
  trades: [],
  duration_ms: 1500,
  created_at: "2026-01-01T00:00:00Z",
  logs: [],
};

const FAILED_RUN: RunResult = {
  ...COMPLETED_RUN,
  status: "failed",
  error_message: "Something broke",
  metrics: null,
  equity_series: null,
  trades: null,
};

// happy-dom has the observer but never calls it: these panels are on screen.
vi.stubGlobal("IntersectionObserver", undefined);

describe("ResultsPanel", () => {
  it("shows placeholder when run is null", () => {
    render(<ResultsPanel run={null} />);
    expect(screen.getByText(/No results yet/)).toBeTruthy();
  });

  it("shows loading state for running status", () => {
    render(<ResultsPanel run={{ ...COMPLETED_RUN, status: "running", metrics: null }} />);
    expect(screen.getByText(/Running/)).toBeTruthy();
  });

  it("running state uses an accessible spinner", () => {
    render(<ResultsPanel run={{ ...COMPLETED_RUN, status: "running", metrics: null }} />);
    const status = screen.getByRole("status", { name: "Running backtest..." });
    expect(status.querySelector(".animate-spin")).toBeTruthy();
  });

  it("renders the null-run placeholder as an empty state", () => {
    render(<ResultsPanel run={null} />);
    expect(screen.getByTestId("empty-state")).toBeTruthy();
  });

  it("shows error message for failed run", () => {
    render(<ResultsPanel run={FAILED_RUN} />);
    expect(screen.getByText(/Something broke/)).toBeTruthy();
  });

  it("shows an actionable hint alongside the error for a failed run", () => {
    render(<ResultsPanel run={FAILED_RUN} />);
    // Beyond the raw error, give the user something to do next.
    expect(screen.getByText(/check/i)).toBeTruthy();
  });

  it("shows 0-trades guidance for a completed run that produced no trades", () => {
    render(<ResultsPanel run={COMPLETED_RUN} />);
    // COMPLETED_RUN has trades: [] — surface actionable guidance.
    expect(screen.getByText(/0 trades/i)).toBeTruthy();
    expect(screen.getAllByText(/entry condition/i).length).toBeGreaterThan(0);
  });

  it("says what a very large run was saved without", () => {
    render(<ResultsPanel run={{ ...COMPLETED_RUN, equity_series: { ...COMPLETED_RUN.equity_series!, note: "Left out: the trades." } }} />);
    expect(screen.getByRole("note").textContent).toBe("Left out: the trades.");
  });

  it("surfaces engine warnings in the 0-trades guidance", () => {
    render(
      <ResultsPanel
        run={{
          ...COMPLETED_RUN,
          logs: [
            {
              ts: 1,
              type: "log",
              level: "warning",
              message: "Entry signal matched 0 of 504 bars",
            },
          ],
        }}
      />,
    );
    expect(screen.getByText(/Entry signal matched 0 of 504 bars/)).toBeTruthy();
  });

  it("says nothing about entries for an optimizer trial: its trades were not saved", () => {
    render(<ResultsPanel run={{ ...COMPLETED_RUN, metrics: { Trades: 12 }, equity_series: null, portfolio_config: { optimization_result_kind: "config_only" } }} />);
    expect(screen.queryByText(/0 trades/i)).toBeNull();
    expect(screen.queryByTestId("period-bar")).toBeNull();
    expect(screen.getByTestId("overview-tab")).toBeTruthy();
  });

  it("does not show 0-trades guidance when the run has trades", () => {
    render(
      <ResultsPanel
        run={{
          ...COMPLETED_RUN,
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
        }}
      />,
    );
    expect(screen.queryByText(/0 trades/i)).toBeNull();
  });

  it("shows target activity without mislabeling it as closed trades", () => {
    render(
      <ResultsPanel
        run={{
          ...COMPLETED_RUN,
          metrics: { Trades: 0 },
          target: {
            schema_version: "photontest.target-result.v1",
            decisions: [],
            adjustments: [],
            orders: [],
            fills: [{}, {}],
            trade_episodes: [{}],
            metrics: { fill_count: 2 },
          },
        }}
      />,
    );

    expect(screen.getByText(/Target activity: 2 fills · 1 position episode/i)).toBeTruthy();
    expect(screen.getByText(/0 closed trades/i)).toBeTruthy();
    expect(screen.queryByText(/entry condition never matched/i)).toBeNull();
  });

  it("never shows the 0-trades guidance for a target book saved without its fills", () => {
    render(
      <ResultsPanel
        run={{
          ...COMPLETED_RUN,
          trades: [],
          metrics: { Trades: 0 },
          target: null,
          portfolio_config: { strategies: [{ name: "Allocator", position_mode: "target" }] },
        }}
      />,
    );

    expect(screen.queryByText(/Completed with 0 trades/i)).toBeNull();
    expect(screen.getByText(/saved without its fills; run it again/i)).toBeTruthy();
  });

  const tabNames = (list: string) => within(screen.getByRole("tablist", { name: list })).getAllByRole("tab").map((t) => t.textContent);
  const openFold = (id: string) => { const fold = screen.getByTestId(id) as HTMLDetailsElement; fold.open = true; fireEvent(fold, new Event("toggle")); };
  const openTab = (...names: string[]) => names.forEach((name) => fireEvent.click(screen.getByRole("tab", { name })));

  it("has six tabs for every run, and each tab the views the run has", () => {
    const { unmount } = render(<ResultsPanel run={COMPLETED_RUN} sessionId="s1" allRuns={[]} />);
    const six = ["Overview", "Trades", "Strategies", "Periods", "Robustness", "Runs"];
    expect(tabNames("Run results")).toEqual(six);
    openTab("Strategies");
    expect(tabNames("Strategies views")).toEqual(["All", "By symbol", "Breakdown", "Correlation"]);
    openTab("Robustness");
    expect(screen.queryByRole("tablist", { name: "Robustness views" })).toBeNull();
    expect(screen.getByText(/These questions read scripts, and this is a portfolio/)).toBeTruthy();
    expect(screen.queryByTestId("fold-sweep")).toBeNull();
    expect(screen.getByTestId("fold-walkforward")).toBeTruthy();
    // One view alone needs no second row.
    openTab("Trades");
    expect(screen.queryByRole("tablist", { name: "Trades views" })).toBeNull();
    unmount();
    render(<ResultsPanel run={{ ...COMPLETED_RUN, kind: "rts_test", target: { fills: [], trade_episodes: [] } } as unknown as RunResult} sessionId="s1" allRuns={[]} />);
    expect(tabNames("Run results")).toEqual(six);
    openTab("Strategies");
    expect(tabNames("Strategies views")).toEqual(["All", "By symbol", "Breakdown", "Correlation", "Weights", "Alone"]);
    // A weights book opens on its weights.
    expect(screen.getByTestId("rebalance-tab")).toBeTruthy();
    openTab("Robustness");
    expect(tabNames("Robustness views")).toEqual(["This result", "Signal"]);
    openTab("Trades");
    expect(tabNames("Trades views")).toEqual(["Closed trades", "Refused entries"]);
  });

  it("opens Strategies by symbol for one strategy, on the table for several, and comes back to the view it was left on", () => {
    const { unmount } = render(<ResultsPanel run={COMPLETED_RUN} />);
    openTab("Strategies");
    expect(screen.getByTestId("symbols-tab")).toBeTruthy();
    openTab("Correlation", "Trades", "Strategies");
    expect(screen.getByTestId("correlation-tab")).toBeTruthy();
    unmount();
    render(<ResultsPanel run={{ ...COMPLETED_RUN, equity_series: { dates: ["2020-01-02"], curves: { Combined: [2], "Strategy: A [alloc]": [1], "Strategy: B [alloc]": [1] } } }} />);
    openTab("Strategies");
    expect(screen.getByTestId("strategies-tab")).toBeTruthy();
  });

  it("puts every export under one Export menu", () => {
    render(<ResultsPanel run={COMPLETED_RUN} />);
    expect(screen.queryByTitle("Export metrics CSV")).toBeNull();
    fireEvent.click(screen.getByTestId("results-export-menu"));
    expect(screen.getAllByRole("menuitem").map((m) => m.textContent)).toEqual([
      "HTML report", "PDF (print)", "Metrics CSV", "Metrics XLSX", "Python code",
    ]);
  });
  it("has a Share button for a finished run", () => {
    render(<ResultsPanel run={COMPLETED_RUN} />);
    expect(screen.getByTestId("results-share").textContent).toBe("Share");
    expect(screen.queryByTestId("share-dialog")).toBeNull();
  });

  it("shows OverviewTab by default", () => {
    render(<ResultsPanel run={COMPLETED_RUN} />);
    expect(screen.getByTestId("overview-tab")).toBeTruthy();
  });

  it("switches to TradesTab on click", () => {
    render(<ResultsPanel run={COMPLETED_RUN} />);
    fireEvent.click(screen.getByRole("tab", { name: "Trades" }));
    expect(screen.getByTestId("trades-tab")).toBeTruthy();
  });

  it("shows Metrics CSV button for completed run", () => {
    render(<ResultsPanel run={COMPLETED_RUN} />);
    fireEvent.click(screen.getByTestId("results-export-menu"));
    expect(screen.getByTitle("Export metrics CSV")).toBeTruthy();
  });

  // L13: Export Code action fetches a runnable .py for the run and downloads it.
  it("exports runnable code for the run and triggers a download", async () => {
    exportRunCodeMock.mockResolvedValue({ filename: "Alpha.py", code: "# code\n" });
    downloadTextFileMock.mockClear();
    render(<ResultsPanel run={COMPLETED_RUN} />);
    fireEvent.click(screen.getByTestId("results-export-menu"));
    fireEvent.click(screen.getByRole("menuitem", { name: /python code/i }));
    await waitFor(() => {
      expect(exportRunCodeMock).toHaveBeenCalledWith("s001", "r001");
    });
    await waitFor(() => {
      expect(downloadTextFileMock).toHaveBeenCalledWith(
        "Alpha.py",
        "# code\n",
        expect.stringContaining("python"),
      );
    });
  });

  it("an RTS run has no Export Code and its refusal shows verbatim with the run id under Details", () => {
    const rts = { ...COMPLETED_RUN, kind: "rts_test" as const };
    const { unmount } = render(<ResultsPanel run={rts} onProbe={() => {}} />);
    fireEvent.click(screen.getByTestId("results-export-menu"));
    expect(screen.queryByRole("menuitem", { name: /python code/i })).toBeNull();
    expect(screen.queryByRole("button", { name: /count entry signals/i })).toBeNull();
    unmount();
    const message = "RTS Orders: OrdersFile /data/x.rts would overwrite its source";
    render(<ResultsPanel run={{ ...FAILED_RUN, kind: "rts_orders", error_message: message }} onProbe={() => {}} />);
    expect(screen.getByText(message)).toBeTruthy();
    expect(screen.getByText("run_id=r001")).toBeTruthy();
    expect(screen.queryByRole("button", { name: /probe/i })).toBeNull();
  });

  it("opens a run of a sweep that was saved without warnings and tables", () => {
    const run = { ...COMPLETED_RUN, kind: "rts_test", rts: { kind: "rts_test", files: [], data_used: { source: "bars.csv", origin: "script" } } } as unknown as RunResult;
    render(<ResultsPanel run={run} />);
    expect(screen.getByTestId("honesty-line")).toBeTruthy();
    const { container } = render(<StatsHistory run={run} />);
    expect(container.textContent).toBe("");
  });

  it("keeps the core and its fallback reason, and what the page adds, under Details", () => {
    const rts = {
      ...COMPLETED_RUN,
      kind: "rts_test" as const,
      rts: { kind: "rts_test" as const, tables: {}, files: [], warnings: [], core_path: "python", core_fallback: { requested: "rust", reason: "unsupported input" } },
    };
    const { rerender } = render(<ResultsPanel run={rts} details={<p>the runs</p>} />);
    expect(screen.queryByTestId("rts-core-result")).toBeNull();
    fireEvent.click(screen.getByTestId("run-details-toggle"));
    expect(screen.getByText("the runs")).toBeTruthy();
    expect(screen.getByTestId("rts-core-result").textContent).toContain("Core: python");
    expect(screen.getByTestId("rts-core-result").textContent).toContain("Fallback: unsupported input");
    // A failed run keeps the way to the other runs.
    rerender(<ResultsPanel run={{ ...rts, status: "failed", metrics: null, error_message: "no data" }} details={<p>the runs</p>} />);
    expect(screen.getByText("the runs")).toBeTruthy();
    localStorage.clear();
  });

  it("a script's sweep gets its portfolio and says whether the run is a variant", () => {
    render(<ResultsPanel run={{ ...COMPLETED_RUN, kind: "rts_test" }} sessionId="s1" allRuns={[]} />);
    openTab("Robustness");
    expect(screen.queryByTestId("robustness-tab")).toBeNull();
    openFold("fold-sweep");
    expect(screen.getByTestId("robustness-tab").getAttribute("data-session")).toBe(COMPLETED_RUN.session_id);
    expect(screen.getByTestId("robustness-tab").getAttribute("data-variant")).toBe("false");
  });

  it("strategy row selection switches to Trades and applies the strategy filter", () => {
    render(<ResultsPanel run={COMPLETED_RUN} />);
    openTab("Strategies", "All");
    fireEvent.click(screen.getByTestId("select-strategy-btn"));
    // Now on the Trades tab, with the filter pre-set to "Beta".
    const tradesTab = screen.getByTestId("trades-tab");
    expect(tradesTab).toBeTruthy();
    expect(tradesTab.getAttribute("data-strategy-filter")).toBe("Beta");
    // The symbol filter is cleared so the strategy filter applies cleanly.
    expect(tradesTab.getAttribute("data-symbol-filter")).toBe("");
  });

  // A Symbols-tab row click switches to Trades and pre-fills the symbol filter.
  it("symbol row selection switches to Trades and applies the symbol filter", () => {
    render(<ResultsPanel run={COMPLETED_RUN} />);
    openTab("Strategies", "By symbol");
    fireEvent.click(screen.getByTestId("select-symbol-btn"));
    const tradesTab = screen.getByTestId("trades-tab");
    expect(tradesTab).toBeTruthy();
    expect(tradesTab.getAttribute("data-symbol-filter")).toBe("QQQ");
    // And clears any strategy filter so the symbol filter applies cleanly.
    expect(tradesTab.getAttribute("data-strategy-filter")).toBe("");
  });

  it("a symbol bar on Overview opens its trades, as a Symbols row does", () => {
    render(<ResultsPanel run={COMPLETED_RUN} />);
    fireEvent.click(screen.getByTestId("overview-symbol-btn"));
    expect(screen.getByTestId("trades-tab").getAttribute("data-symbol-filter")).toBe("IWM");
  });

  // X14: clicking a trade marker on the Overview equity curve opens that trade
  // in the Trades tab (switch tab + thread the original trade index through).
  it("equity-curve marker click opens the trade in the Trades tab (X14)", () => {
    const RUN_WITH_TRADES: RunResult = {
      ...COMPLETED_RUN,
      trades: [
        { symbol: "AAPL", side: "long", entry_date: "2020-01-02", exit_date: "2020-01-15",
          entry_price: 150, exit_price: 160, pnl: 10, pnl_pct: 0.067, bars_held: 10 },
      ],
    };
    render(<ResultsPanel run={RUN_WITH_TRADES} />);
    // Overview is the default tab; click its trade-marker callback (index 2).
    fireEvent.click(screen.getByTestId("open-trade-btn"));
    const tradesTab = screen.getByTestId("trades-tab");
    expect(tradesTab).toBeTruthy();
    expect(tradesTab.getAttribute("data-open-trade-index")).toBe("2");
    // Filters are cleared so the addressed trade is reachable.
    expect(tradesTab.getAttribute("data-strategy-filter")).toBe("");
    expect(tradesTab.getAttribute("data-symbol-filter")).toBe("");
  });

  // X9: ResultsPanel sources the previous completed run's metrics for KPI deltas.
  describe("run-to-run delta wiring (X9)", () => {
    const RUN_3: RunResult = { ...COMPLETED_RUN, id: "r003", run_number: 3 };
    const ALL_RUNS = [
      { id: "r001", session_id: "s001", run_number: 1, status: "completed", sharpe: 1.0, error_message: null, created_at: "", duration_ms: 100, warning_count: 0 },
      { id: "r002", session_id: "s001", run_number: 2, status: "failed", sharpe: null, error_message: "boom", created_at: "", duration_ms: 100, warning_count: 0 },
      { id: "r003", session_id: "s001", run_number: 3, status: "completed", sharpe: 1.4, error_message: null, created_at: "", duration_ms: 100, warning_count: 0 },
    ] as const;

    it("fetches the previous COMPLETED run and forwards its metrics to OverviewTab", async () => {
      getRunCachedMock.mockResolvedValue({ ...COMPLETED_RUN, id: "r001", metrics: { Sharpe: 1.0 } });
      render(<ResultsPanel run={RUN_3} sessionId="s001" allRuns={[...ALL_RUNS]} />);
      await waitFor(() => {
        const prev = JSON.parse(screen.getByTestId("overview-tab").getAttribute("data-prev-metrics") || "null");
        expect(prev?.Sharpe).toBe(1.0);
      });
      // It must skip the FAILED r002 and pick the prior COMPLETED r001.
      expect(getRunCachedMock).toHaveBeenCalledWith("s001", "r001");
    });

    it("compares a Test with the last Test, not with an Optimize or Orders between them", async () => {
      getRunCachedMock.mockClear();
      const runs = [ALL_RUNS[0], { ...ALL_RUNS[0], id: "r002", run_number: 2, kind: "rts_optimize" as const, sharpe: null }, ALL_RUNS[2]];
      render(<ResultsPanel run={RUN_3} sessionId="s001" allRuns={runs} />);
      await waitFor(() => expect(getRunCachedMock).toHaveBeenCalledWith("s001", "r001"));
      expect(getRunCachedMock).not.toHaveBeenCalledWith("s001", "r002");
    });

    it("forwards null prevMetrics when there is no earlier completed run", async () => {
      getRunCachedMock.mockClear();
      const firstRun: RunResult = { ...COMPLETED_RUN, id: "r001", run_number: 1 };
      render(<ResultsPanel run={firstRun} sessionId="s001" allRuns={[ALL_RUNS[0]]} />);
      await waitFor(() => {
        expect(screen.getByTestId("overview-tab")).toBeTruthy();
      });
      const prev = JSON.parse(screen.getByTestId("overview-tab").getAttribute("data-prev-metrics") || "null");
      expect(prev).toBeNull();
      expect(getRunCachedMock).not.toHaveBeenCalled();
    });

    // G2: a pinned baseline (the run tag) replaces the previous run.
    it("compares with the pinned baseline instead of the previous run", async () => {
      getRunCachedMock.mockReset();
      getRunCachedMock.mockImplementation(async (_s: string, id: string) => ({ ...COMPLETED_RUN, id, metrics: { Sharpe: id === "r001" ? 0.5 : 9 } }));
      const runs = [
        { ...ALL_RUNS[0], tags: ["baseline"] },
        { ...ALL_RUNS[2], id: "r002", run_number: 2, status: "completed" as const },
        ALL_RUNS[2],
      ];
      render(<ResultsPanel run={RUN_3} sessionId="s001" allRuns={runs} />);
      await waitFor(() => expect(screen.getByTestId("overview-tab").getAttribute("data-baseline-id")).toBe("r001"));
      expect(screen.getByTestId("overview-tab").getAttribute("data-baseline-pinned")).toBe("true");
      expect(getRunCachedMock).not.toHaveBeenCalledWith("s001", "r002");
    });

    it("shows the baseline itself without a comparison", async () => {
      getRunCachedMock.mockReset();
      const runs = [{ ...ALL_RUNS[0] }, { ...ALL_RUNS[2], tags: ["baseline"] }];
      render(<ResultsPanel run={RUN_3} sessionId="s001" allRuns={runs} />);
      expect(screen.getByTestId("run-header-baseline").textContent).toBe("Baseline");
      expect(screen.getByTestId("overview-tab").getAttribute("data-baseline-id")).toBe("");
      expect(getRunCachedMock).not.toHaveBeenCalled();
    });
  });

  // G5: the address bar holds the run, tab and baseline; a link's tab applies.
  describe("link state (G5)", () => {
    it("writes the run and tab to the address bar and applies a linked tab once", async () => {
      useResultsViewStore.setState({ pending: { sessionId: "s001", runId: "r001", tab: "trades" } });
      render(<ResultsPanel run={COMPLETED_RUN} sessionId="s001" allRuns={[]} />);
      await waitFor(() => expect(screen.getByTestId("trades-tab")).toBeTruthy());
      expect(useResultsViewStore.getState().pending).toBeNull();
      const params = new URLSearchParams(window.location.search);
      expect(params.get("session")).toBe("s001");
      expect(params.get("run")).toBe("r001");
      expect(params.get("tab")).toBe("trades");
      openTab("Strategies", "Correlation");
      await waitFor(() => expect(new URLSearchParams(window.location.search).get("tab")).toBe("correlation"));
    });

    it("an agent's tab for the shown run survives the later run-completed reset to Overview", async () => {
      const { rerender } = render(<ResultsPanel run={COMPLETED_RUN} sessionId="s001" allRuns={[]} viewResetSignal={0} />);
      act(() => {
        useResultsViewStore.setState({ pending: { sessionId: "s001", runId: "r001", tab: "trades" } });
        window.dispatchEvent(new CustomEvent(RESULTS_VIEW_EVENT));
      });
      await waitFor(() => expect(screen.getByTestId("trades-tab")).toBeTruthy());
      rerender(<ResultsPanel run={COMPLETED_RUN} sessionId="s001" allRuns={[]} viewResetSignal={1} />);
      expect(screen.getByTestId("trades-tab")).toBeTruthy();
      // A different run landing still opens on Overview.
      rerender(<ResultsPanel run={{ ...COMPLETED_RUN, id: "r002", run_number: 2 }} sessionId="s001" allRuns={[]} viewResetSignal={2} />);
      await waitFor(() => expect(screen.getByTestId("overview-tab")).toBeTruthy());
    });

    it("a panel behind another tab never writes its run over the address", async () => {
      let tell: (entries: { isIntersecting: boolean }[]) => void = () => {};
      vi.stubGlobal("IntersectionObserver", class { constructor(cb: typeof tell) { tell = cb; } observe() {} disconnect() {} });
      window.history.replaceState(null, "", "/?session=other&run=r9&tab=trades");
      render(<ResultsPanel run={COMPLETED_RUN} sessionId="s001" allRuns={[]} />);
      await act(async () => {});
      expect(new URLSearchParams(window.location.search).get("run")).toBe("r9");
      act(() => tell([{ isIntersecting: true }]));
      expect(new URLSearchParams(window.location.search).get("run")).toBe("r001");
      vi.stubGlobal("IntersectionObserver", undefined);
    });

    // Every name a link, an agent or a bookmark ever used for a tab.
    it.each([
      ["runs", "Runs", "runs-compare-tab"], ["symbols", "Strategies", "symbols-tab"], ["strategies", "Strategies", "strategies-tab"],
      ["breakdown", "Strategies", "breakdown-tab"], ["correlation", "Strategies", "correlation-tab"], ["rebalance", "Strategies", "rebalance-tab"],
      ["alone", "Strategies", "alone-tab"], ["periods", "Periods", "periods-tab"], ["monthly", "Periods", "monthly-table"],
      ["charts", "Periods", "monthly-table"], ["rolling", "Periods", "rolling-tab"], ["exposure", "Periods", "exposure-tab"],
      ["analysis", "Robustness", "robustness-page"], ["Robustness", "Robustness", "robustness-page"], ["sweep", "Robustness", "robustness-tab"],
      ["signal", "Robustness", "signal-page"], ["journal", "Runs", "journal-tab"],
    ])("a link to %s opens its place in %s, with its dates", async (link, tab, shows) => {
      useResultsViewStore.setState({ pending: { sessionId: "s001", runId: "r001", tab: link, period: "2020-02-01..2020-02-29" } });
      const dates = Array.from({ length: 90 }, (_, i) => new Date(Date.UTC(2020, 0, 1 + i)).toISOString().slice(0, 10));
      const run = { ...COMPLETED_RUN, kind: "rts_test", target: { fills: [], trade_episodes: [] }, equity_series: { dates, curves: { Combined: dates.map((_, i) => 1000 + i) } } } as unknown as RunResult;
      render(<ResultsPanel run={run} sessionId="s001" allRuns={[]} />);
      await waitFor(() => expect(screen.getByTestId(shows)).toBeTruthy());
      expect(within(screen.getByRole("tablist", { name: "Run results" })).getByRole("tab", { selected: true }).textContent).toBe(tab);
      expect(screen.getByTestId("period-span").textContent).toBe("2020-02-01 → 2020-02-29");
    });

    it("a view the run does not have shows the first one of its tab", async () => {
      useResultsViewStore.setState({ pending: { sessionId: "s001", runId: "r001", tab: "refused" } });
      render(<ResultsPanel run={COMPLETED_RUN} sessionId="s001" allRuns={[]} />);
      await waitFor(() => expect(screen.getByTestId("trades-tab")).toBeTruthy());
    });
  });

  // G3: one period for every tab, in the address bar.
  describe("results period (G3)", () => {
    const LONG_RUN: RunResult = {
      ...COMPLETED_RUN,
      equity_series: {
        dates: Array.from({ length: 900 }, (_, i) => new Date(Date.UTC(2020, 0, 1 + i)).toISOString().slice(0, 10)),
        curves: { Combined: Array.from({ length: 900 }, (_, i) => 100000 + i) },
      },
    };

    it("chips, a drag and a reset set the period that every tab gets, and the link holds it", async () => {
      render(<ResultsPanel run={LONG_RUN} sessionId="s001" allRuns={[]} />);
      const overview = () => screen.getByTestId("overview-tab").getAttribute("data-window");
      expect(overview()).toBe("All:0-899");
      expect(screen.getByRole("radio", { name: "3Y" }).hasAttribute("disabled")).toBe(true);
      fireEvent.click(screen.getByRole("radio", { name: "1Y" }));
      // The last bar is 2022-06-18: the last year starts on 2021-06-19 (bar 535).
      expect(overview()).toBe("1Y:535-899");
      await waitFor(() => expect(new URLSearchParams(window.location.search).get("period")).toBe("1y"));
      fireEvent.click(screen.getByTestId("drag-range-btn"));
      expect(overview()).toBe("2020-01-03 → 2020-01-06:2-5");
      expect(screen.getByTestId("period-custom").textContent).toContain("2020-01-03 → 2020-01-06");
      await waitFor(() => expect(new URLSearchParams(window.location.search).get("period")).toBe("2020-01-03..2020-01-06"));
      fireEvent.click(screen.getByRole("tab", { name: "Trades" }));
      expect(screen.getByTestId("trades-tab").getAttribute("data-window")).toBe("2020-01-03 → 2020-01-06");
      fireEvent.click(screen.getByRole("tab", { name: "Overview" }));
      fireEvent.click(screen.getByTestId("reset-range-btn"));
      expect(overview()).toBe("All:0-899");
      await waitFor(() => expect(new URLSearchParams(window.location.search).get("period")).toBeNull());
    });

    it("applies a linked period, and a Periods row click sets the period", async () => {
      useResultsViewStore.setState({ pending: { sessionId: "s001", runId: "r001", tab: "periods", period: "2020-02-01..2020-02-29" } });
      render(<ResultsPanel run={LONG_RUN} sessionId="s001" allRuns={[]} />);
      await waitFor(() => expect(screen.getByTestId("periods-tab")).toBeTruthy());
      expect(screen.getByTestId("period-span").textContent).toBe("2020-02-01 → 2020-02-29");
      fireEvent.click(screen.getByTestId("pick-1y"));
      expect(screen.getByRole("radio", { name: "1Y" }).getAttribute("aria-checked")).toBe("true");
    });

    it("shows the key numbers and the period on every tab, and says when a tab shows the whole run", () => {
      render(<ResultsPanel run={LONG_RUN} />);
      openTab("Runs", "Journal");
      expect(screen.getByTestId("period-bar")).toBeTruthy();
      expect(document.querySelector("[data-kpi='Sharpe']")).toBeTruthy();
      expect(screen.queryByRole("note")).toBeNull();
      fireEvent.click(screen.getByRole("radio", { name: "1Y" }));
      expect(screen.getByRole("note").textContent).toContain("This view shows the whole run.");
      fireEvent.click(screen.getByRole("tab", { name: "Trades" }));
      expect(screen.queryByRole("note")).toBeNull();
    });
  });

  describe("benchmark picked after the run", () => {
    const DATES = ["2023-01-03", "2023-06-01", "2024-01-02", "2024-06-03"];
    const BENCH_RUN: RunResult = {
      ...COMPLETED_RUN,
      metrics: { Sharpe: 1.42, InformationRatio: 0.5 },
      benchmark_metrics: { status: "available", benchmark_id: "QQQ", benchmark_label: "Benchmark: QQQ", benchmark: { CAGR: 0.2 } },
      equity_series: { dates: DATES, curves: { Combined: [100, 110, 120, 130], "Benchmark: QQQ": [100, 101, 102, 103] } },
    };
    const answer = (symbol: string, request: object | null) => ({
      run_id: "r001", symbol, source: "the run's data file", equity: request ? null : [100, 104, null, 108],
      benchmark_metrics: { status: "available", benchmark_id: symbol, benchmark_label: `Benchmark: ${symbol}`, benchmark: { CAGR: request ? 0.07 : 0.08 } },
    });
    const overview = () => overviewProps.mock.lastCall![0];
    const curves = () => Object.keys(overview().run.equity_series.curves);
    const picker = () => screen.getByRole("combobox", { name: "Benchmark" });
    const pick = (value: string) => fireEvent.change(picker(), { target: { value } });

    beforeEach(() => {
      clearBenchmarks();
      useBenchmarkStore.setState({ choices: {} });
      getRunBenchmarkMock.mockReset();
      getRunBenchmarkMock.mockImplementation(async (_run: string, symbol: string, request: object | null) => answer(symbol, request));
    });

    it("gives the tabs the run itself when nothing was chosen", () => {
      render(<ResultsPanel run={BENCH_RUN} />);
      expect(overview().run).toBe(BENCH_RUN);
      expect(overview().benchmarkMetrics).toBeUndefined();
      openTab("Periods");
      expect(monthlyProps.mock.lastCall![0].equitySeries).toBe(BENCH_RUN.equity_series);
      expect(getRunBenchmarkMock).not.toHaveBeenCalled();
    });

    it("shows SPY by itself when the run's own data hold it, and asks for nothing else", async () => {
      const run = { ...BENCH_RUN, id: "r009", benchmark_metrics: null, equity_series: { ...BENCH_RUN.equity_series!, curves: { Combined: [100, 102, 101, 105] } } };
      render(<ResultsPanel run={run} />);
      expect(overview().run).toBe(run);
      await waitFor(() => expect(curves()).toEqual(["Combined", "Benchmark: SPY"]));
      expect(overview().benchmarkMetrics.benchmark.CAGR).toBe(0.08);
      expect((picker() as HTMLSelectElement).value).toBe("SPY");
      expect(getRunBenchmarkMock.mock.calls).toEqual([["r009", "SPY", null, true]]);
      pick("none");
      expect(curves()).toEqual(["Combined"]);
    });

    it("says from which day the run and the benchmark count when the first trade comes later", async () => {
      const said = () => screen.getByTestId("benchmark-status").textContent;
      const run = (first: string) => ({ ...BENCH_RUN, benchmark_metrics: null, equity_series: { ...BENCH_RUN.equity_series!, curves: { Combined: [100, 102, 101, 105] }, realtest_accounting: { realtest_first_entry_date: first } } }) as RunResult;
      const dates = BENCH_RUN.equity_series!.dates;
      const view = render(<ResultsPanel run={{ ...run(`${dates[2]}T00:00:00`), id: "r011" }} />);
      await waitFor(() => expect(said()).toBe(`both since ${dates[2]}`));
      pick("none");
      expect(said()).toBe("");
      view.unmount();
      useBenchmarkStore.setState({ choices: {} });
      render(<ResultsPanel run={{ ...run(dates[0]), id: "r012" }} />);
      await waitFor(() => expect(curves()).toContain("Benchmark: SPY"));
      expect(said()).toBe("");
    });

    it("says nothing about SPY when the data do not hold it", async () => {
      getRunBenchmarkMock.mockImplementation(async (_run: string, symbol: string) => ({
        ...answer(symbol, null), equity: null, benchmark_metrics: { status: "unavailable", diagnostic: "SPY was not found." },
      }));
      const run = { ...BENCH_RUN, id: "r010", benchmark_metrics: null, equity_series: { ...BENCH_RUN.equity_series!, curves: { Combined: [100, 102, 101, 105] } } };
      render(<ResultsPanel run={run} />);
      await waitFor(() => expect(getRunBenchmarkMock).toHaveBeenCalled());
      await act(async () => {});
      expect((picker() as HTMLSelectElement).value).toBe("none");
      expect(screen.queryByText(/SPY was not found/)).toBeNull();
      expect(overview().benchmarkMetrics).toBeUndefined();
    });

    it("takes the old benchmark away at once, then shows the picked curve and numbers", async () => {
      render(<ResultsPanel run={BENCH_RUN} />);
      pick("SPY");
      expect(curves()).toEqual(["Combined"]);
      expect(overview().benchmarkMetrics).toBeNull();
      expect(overview().run.metrics).toEqual({ Sharpe: 1.42 });
      await waitFor(() => expect(curves()).toEqual(["Combined", "Benchmark: SPY"]));
      expect(overview().benchmarkMetrics.benchmark.CAGR).toBe(0.08);
      pick("none");
      expect(curves()).toEqual(["Combined"]);
      expect(overview().benchmarkMetrics).toBeNull();
    });

    it("a period takes its numbers from its own request and the curve from the whole run", async () => {
      render(<ResultsPanel run={BENCH_RUN} />);
      pick("SPY");
      await waitFor(() => expect(overview().benchmarkMetrics?.benchmark.CAGR).toBe(0.08));
      fireEvent.click(screen.getByRole("radio", { name: "YTD" }));
      // The whole run's numbers never stand in for the period's.
      expect(overview().benchmarkMetrics).toBeNull();
      await waitFor(() => expect(overview().benchmarkMetrics?.benchmark.CAGR).toBe(0.07));
      expect(getRunBenchmarkMock).toHaveBeenLastCalledWith("r001", "SPY", { start: "2024-01-01", end: "2024-06-03" }, false);
      expect(overview().run.equity_series.curves["Benchmark: SPY"]).toEqual([100, 104, null, 108]);
    });

    it("is picked from every tab and drawn on Overview and Periods; exports keep the saved run", async () => {
      const { downloadCsv } = await import("@/utils/csv");
      useBenchmarkStore.setState({ choices: { [BENCH_RUN.session_id]: "SPY" } });
      render(<ResultsPanel run={BENCH_RUN} />);
      await waitFor(() => expect(curves()).toContain("Benchmark: SPY"));
      fireEvent.click(screen.getByTestId("results-export-menu"));
      fireEvent.click(screen.getByTitle("Export metrics CSV"));
      expect((vi.mocked(downloadCsv).mock.calls.at(-1)?.[2] as string[][]).map((r) => r[0])).toContain("InformationRatio");
      openTab("Periods");
      expect(screen.getByTestId("benchmark-picker")).toBeTruthy();
      await waitFor(() => expect(Object.keys(monthlyProps.mock.lastCall![0].equitySeries.curves)).toContain("Benchmark: SPY"));
    });
  });

  it("the C key signal opens the Runs workbench with the newest completed run focused", () => {
    const runs = [
      { id: "r001", run_number: 1, status: "completed" },
      { id: "r002", run_number: 2, status: "completed" },
      { id: "r003", run_number: 3, status: "failed" },
    ] as unknown as import("@/types/run").RunSummary[];
    const view = render(<ResultsPanel run={COMPLETED_RUN} sessionId="s001" allRuns={runs} />);
    expect(screen.queryByTestId("runs-compare-tab")).toBeNull();
    view.rerender(<ResultsPanel run={COMPLETED_RUN} sessionId="s001" allRuns={runs} openTab={{ view: "runs" }} />);
    const tab = screen.getByTestId("runs-compare-tab");
    expect(tab.getAttribute("data-focus")).toBe("r002");
    expect(tab.getAttribute("data-signal")).toBe("1");
  });

  it("Metrics XLSX shows a legacy run's MAR and Calmar as Overview does", async () => {
    // Saved before the 2026-08 engine fix: MAR = ROR / |MaxDD|, 100x too small.
    const legacy: RunResult = {
      ...COMPLETED_RUN,
      metrics: { ROR: 0.0544, MaxDD: 10.7, MAR: 0.0544 / 10.7, Calmar: 0.0018 },
    };
    downloadXlsxMock.mockClear();
    render(<ResultsPanel run={legacy} sessionId="s001" />);
    fireEvent.click(screen.getByTestId("results-export-menu"));
    fireEvent.click(screen.getByText("Metrics XLSX"));
    await waitFor(() => expect(downloadXlsxMock).toHaveBeenCalled());
    const rows = downloadXlsxMock.mock.calls[0][1][0].rows as unknown[][];
    const byKey = new Map(rows.map((r) => [r[2], r]));
    expect(byKey.get("MAR")?.[3]).toBeCloseTo(0.0544 / 0.107, 9);
    expect(byKey.get("MAR")?.[4]).toBe("0.51");
    expect(byKey.get("Calmar")?.[4]).toBe("0.51");
  });

  it("exports normalized legacy metrics to CSV", async () => {
    const { downloadCsv } = await import("@/utils/csv");
    const legacy: RunResult = {
      ...COMPLETED_RUN,
      metrics: { ROR: 0.0544, MaxDD: 10.7, MAR: 0.0544 / 10.7, Calmar: 0.0018 },
    };
    render(<ResultsPanel run={legacy} sessionId="s001" />);
    fireEvent.click(screen.getByTestId("results-export-menu"));
    fireEvent.click(screen.getByTitle("Export metrics CSV"));
    const rows = vi.mocked(downloadCsv).mock.calls.at(-1)?.[2] as string[][];
    const byKey = new Map(rows.map((row) => [row[0], row[1]]));
    expect(Number(byKey.get("MAR"))).toBeCloseTo(0.0544 / 0.107, 9);
    expect(Number(byKey.get("Calmar"))).toBeCloseTo(0.0544 / 0.107, 9);
  });
});
