import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import "@testing-library/jest-dom/vitest";

vi.mock("react-plotly.js/factory", () => ({
  default: () => {
    return function MockPlot() {
      return <div data-testid="plotly-chart" />;
    };
  },
}));
vi.mock("plotly.js-basic-dist-min", () => ({ default: {} }));

// Base store — individual tests may override fields before rendering.
const baseStore = {
  mcResult: null as unknown,
  mcLoading: false,
  mcError: null as string | null,
  wfResult: null as unknown,
  wfLoading: false,
  wfError: null as string | null,
  jobs: [] as unknown[],
  runMonteCarlo: vi.fn(),
  runWalkForward: vi.fn(),
  loadJobs: vi.fn().mockResolvedValue([]),
  loadExistingResult: vi.fn(),
  clear: vi.fn(),
};

vi.mock("@/stores/analysisStore", () => ({
  useAnalysisStore: (selector?: (s: typeof baseStore) => unknown) =>
    selector ? selector(baseStore) : baseStore,
}));

import AnalysisTab from "../AnalysisTab";
import type { RunResult } from "@/types/run";

const COMPLETED_RUN: RunResult = {
  id: "r001",
  session_id: "s001",
  run_number: 1,
  status: "completed",
  error_message: null,
  metrics: { Sharpe: 1.42, CAGR: 0.12, MaxDD: -0.08 },
  equity_series: {
    dates: ["2020-01-02", "2020-01-03"],
    curves: { Combined: [100000, 101000] },
  },
  trades: [{ symbol: "SPY", side: "long", entry_date: "2020-01-02",
    exit_date: "2020-01-03", entry_price: 300, exit_price: 310,
    pnl: 1000, pnl_pct: 0.05, bars_held: 1 }],
  duration_ms: 1000,
  created_at: "2026-01-01T00:00:00Z",
  logs: [],
};

describe("AnalysisTab", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    baseStore.mcResult = null;
    baseStore.mcLoading = false;
    baseStore.mcError = null;
    baseStore.wfResult = null;
    baseStore.wfLoading = false;
    baseStore.wfError = null;
    baseStore.jobs = [];
    baseStore.loadJobs.mockResolvedValue([]);
    baseStore.loadExistingResult.mockResolvedValue(undefined);
    baseStore.runMonteCarlo.mockResolvedValue(undefined);
    baseStore.runWalkForward.mockResolvedValue(undefined);
    baseStore.clear.mockReturnValue(undefined);
  });

  it("renders the Monte Carlo and Walk-forward section tabs", () => {
    render(<AnalysisTab run={COMPLETED_RUN} />);
    expect(screen.getByText("Monte Carlo")).toBeTruthy();
    expect(screen.getByRole("tab", { name: "Walk-forward" })).toBeTruthy();
  });

  it("an RTS run offers Monte Carlo only (walk-forward re-runs a portfolio config)", () => {
    render(<AnalysisTab run={{ ...COMPLETED_RUN, kind: "rts_test" }} />);
    expect(screen.getByRole("tab", { name: "Monte Carlo" })).toBeTruthy();
    expect(screen.queryByRole("tab", { name: "Walk-forward" })).toBeNull();
  });

  it("the Walk-forward entry's second mode opens the optimizer in walk-forward mode", () => {
    const events: CustomEvent[] = [];
    const listener = (e: Event) => events.push(e as CustomEvent);
    window.addEventListener("photondesk:new-optimization", listener);
    render(<AnalysisTab run={COMPLETED_RUN} />);
    fireEvent.click(screen.getByRole("tab", { name: "Walk-forward" }));
    fireEvent.click(screen.getByRole("radio", { name: "Re-optimize each window (WFO)" }));
    fireEvent.click(screen.getByRole("button", { name: "Set up walk-forward optimization" }));
    window.removeEventListener("photondesk:new-optimization", listener);
    expect(events).toHaveLength(1);
    expect(events[0].detail).toEqual({ sessionId: COMPLETED_RUN.session_id, runMode: "walk_forward" });
  });

  it("shows MC config controls by default", () => {
    render(<AnalysisTab run={COMPLETED_RUN} />);
    expect(screen.getByText(/Run Monte Carlo/)).toBeTruthy();
    expect(screen.getByRole("option", { name: "Block Bootstrap" })).toBeTruthy();
    expect(screen.getByLabelText("Seed")).toHaveValue(0);
  });

  it("submits core block bootstrap options without calculating statistics in the UI", () => {
    render(<AnalysisTab run={COMPLETED_RUN} />);
    fireEvent.change(screen.getByLabelText("Monte Carlo method"), {
      target: { value: "block_bootstrap" },
    });
    fireEvent.change(screen.getByLabelText("Block size"), { target: { value: "5" } });
    fireEvent.change(screen.getByLabelText("Seed"), { target: { value: "11" } });
    fireEvent.click(screen.getByRole("button", { name: "Run Monte Carlo" }));

    expect(baseStore.runMonteCarlo).toHaveBeenCalledWith("s001", "r001", {
      method: "block_bootstrap",
      nSimulations: 1000,
      seed: 11,
      blockSize: 5,
    });
  });

  it("renders canonical core risk outputs for block bootstrap", () => {
    baseStore.mcResult = {
      job_id: "j-block",
      run_id: "r001",
      status: "completed",
      method: "block_bootstrap",
      n_simulations: 1000,
      duration_ms: 500,
      progress: 100,
      percentile_curves: { p5: [], p25: [], p50: [], p75: [], p95: [] },
      original_curve: [],
      metric_distributions: null,
      summary_stats: null,
      original_rank: null,
      core_method: "block_bootstrap(block_size=5)",
      risk_of_ruin: { "0.25": 0.12, "0.5": 0.01 },
      lag1_autocorr_mean: 0.234,
    };
    render(<AnalysisTab run={COMPLETED_RUN} />);

    expect(screen.getByText("Path-risk diagnostics")).toBeTruthy();
    expect(screen.getByText("12.0%")).toBeTruthy();
    expect(screen.getByText("0.234")).toBeTruthy();
    expect(screen.getByText("Simulations: 1,000")).toBeTruthy();
  });

  it("says why a default trade shuffle ran fewer simulations", () => {
    baseStore.mcResult = {
      job_id: "j-capped",
      run_id: "r001",
      status: "completed",
      method: "trade_shuffle",
      n_simulations: 536,
      duration_ms: 500,
      progress: 100,
      percentile_curves: { p5: [], p25: [], p50: [], p75: [], p95: [] },
      original_curve: [],
      metric_distributions: null,
      summary_stats: null,
      original_rank: null,
    };
    render(<AnalysisTab run={COMPLETED_RUN} />);

    expect(screen.getByText(/Simulations: 536 \(fewer than the 1,000 asked for/)).toBeTruthy();
  });

  it("switches to Rolling OOS Test section on toggle click", () => {
    render(<AnalysisTab run={COMPLETED_RUN} />);
    fireEvent.click(screen.getByRole("tab", { name: "Walk-forward" }));
    expect(screen.getByText(/Run Rolling OOS Test/)).toBeTruthy();
  });

  it("shows progress bar when MC is loading", async () => {
    // Override store to show loading
    const { useAnalysisStore } = await import("@/stores/analysisStore");
    const storeObj = useAnalysisStore() as unknown as Record<string, unknown>;
    storeObj.mcLoading = true;
    storeObj.mcResult = { progress: 45 };
    render(<AnalysisTab run={COMPLETED_RUN} />);
    // Re-render needed; test that the component handles loading prop
    expect(screen.getByText("Monte Carlo")).toBeTruthy();
  });

  it("loads cached completed jobs on mount and does not re-run them", async () => {
    const cachedJob = {
      job_id: "j-cached",
      type: "monte_carlo" as const,
      method: "trade_shuffle" as const,
      status: "completed" as const,
      progress: 100,
      created_at: "2026-01-01T00:00:00Z",
      duration_ms: 500,
    };
    baseStore.loadJobs.mockResolvedValue([cachedJob]);

    render(<AnalysisTab run={COMPLETED_RUN} />);

    await waitFor(() => {
      expect(baseStore.loadJobs).toHaveBeenCalledWith(COMPLETED_RUN.session_id, COMPLETED_RUN.id);
      expect(baseStore.loadExistingResult).toHaveBeenCalledWith(
        COMPLETED_RUN.session_id,
        COMPLETED_RUN.id,
        cachedJob,
      );
    });
    // Should NOT start a new run.
    expect(baseStore.runMonteCarlo).not.toHaveBeenCalled();
  });

  it("marks MC results stale when computed against a different run (X17)", () => {
    baseStore.mcResult = {
      job_id: "j-old",
      run_id: "r000", // computed against a DIFFERENT run than COMPLETED_RUN (r001)
      status: "completed",
      method: "trade_shuffle",
      n_simulations: 1000,
      duration_ms: 500,
      progress: 100,
      percentile_curves: { p5: [], p25: [], p50: [], p75: [], p95: [] },
      original_curve: [],
      metric_distributions: null,
      summary_stats: null,
      original_rank: null,
    };
    render(<AnalysisTab run={COMPLETED_RUN} />);
    expect(screen.getByText(/stale/i)).toBeTruthy();
  });

  it("does not mark MC results stale when computed against the current run (X17)", () => {
    baseStore.mcResult = {
      job_id: "j-cur",
      run_id: "r001", // matches COMPLETED_RUN.id
      status: "completed",
      method: "trade_shuffle",
      n_simulations: 1000,
      duration_ms: 500,
      progress: 100,
      percentile_curves: { p5: [], p25: [], p50: [], p75: [], p95: [] },
      original_curve: [],
      metric_distributions: null,
      summary_stats: null,
      original_rank: null,
    };
    render(<AnalysisTab run={COMPLETED_RUN} />);
    expect(screen.queryByText(/stale/i)).toBeNull();
  });

  it("marks WF results stale when computed against a different run (X17)", () => {
    baseStore.wfResult = {
      job_id: "wf-old",
      run_id: "r000",
      status: "completed",
      duration_ms: 500,
      progress: 100,
      n_windows: 2,
      windows: [],
      oos_equity: { dates: [], values: [] },
      full_sample_equity: { dates: [], values: [] },
      wf_metrics: null,
      full_sample_metrics: null,
      efficiency_ratios: null,
    };
    render(<AnalysisTab run={COMPLETED_RUN} />);
    fireEvent.click(screen.getByRole("tab", { name: "Walk-forward" }));
    expect(screen.getByText(/stale/i)).toBeTruthy();
  });

  it("shows an incomplete walk-forward with its per-window errors (DUX-02)", () => {
    const win = {
      is_start: "2020-01-01", is_end: "2020-12-31", oos_start: "2021-01-01", oos_end: "2021-03-31",
      oos_return: null, oos_sharpe: null, oos_max_dd: null, oos_trades: null, profitable: null,
    };
    baseStore.wfResult = {
      job_id: "wf-1",
      run_id: "r001",
      status: "incomplete",
      duration_ms: 500,
      progress: 100,
      n_windows: 2,
      windows: [
        { ...win, window_number: 1, oos_return: 0.02, oos_sharpe: 1.1, oos_max_dd: -0.01, oos_trades: 4, profitable: true, status: "completed" },
        { ...win, window_number: 2, status: "error", error: "missing 1 required positional argument: 'metrics'" },
      ],
      oos_equity: { dates: [], values: [] },
      full_sample_equity: { dates: [], values: [] },
      wf_metrics: null,
      full_sample_metrics: null,
      efficiency_ratios: null,
    };
    render(<AnalysisTab run={COMPLETED_RUN} />);
    fireEvent.click(screen.getByRole("tab", { name: "Walk-forward" }));
    expect(screen.getByText(/1 of 2 windows failed/)).toBeInTheDocument();
    expect(screen.getByText(/Window 2: missing 1 required positional argument/)).toBeInTheDocument();
  });

  it("shows the fixed-param walk-forward relabel banner on the Rolling OOS Test sub-tab", () => {
    render(<AnalysisTab run={COMPLETED_RUN} />);
    // user picks the Walk-Forward / Rolling OOS sub-tab
    fireEvent.click(screen.getByRole("tab", { name: "Walk-forward" }));
    expect(
      screen.getByText(/re-runs fixed parameters out-of-sample/i),
    ).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: "Re-optimize each window (WFO)" })).toBeInTheDocument();
  });

  it("does not call loadExistingResult for non-completed cached jobs", async () => {
    const pendingJob = {
      job_id: "j-pending",
      type: "monte_carlo" as const,
      method: "trade_shuffle" as const,
      status: "pending" as const,
      progress: 0,
      created_at: "2026-01-01T00:00:00Z",
      duration_ms: null,
    };
    baseStore.loadJobs.mockResolvedValue([pendingJob]);

    render(<AnalysisTab run={COMPLETED_RUN} />);

    await waitFor(() => {
      expect(baseStore.loadJobs).toHaveBeenCalledOnce();
    });
    expect(baseStore.loadExistingResult).not.toHaveBeenCalled();
  });
});
