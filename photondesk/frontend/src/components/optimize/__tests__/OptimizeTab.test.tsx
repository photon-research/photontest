import { describe, it, expect, beforeEach, vi } from "vitest";
import { render, screen, within, fireEvent, waitFor } from "@testing-library/react";
import "@testing-library/jest-dom/vitest";

// Plotly is mocked per-file (no global setup); the sensitivity heatmap pulls it
// in, so stub the factory + dist so happy-dom never tries to render WebGL.
vi.mock("react-plotly.js/factory", () => ({
  default: () => {
    return function MockPlot(props: { data: unknown[] }) {
      return <div data-testid="plotly-chart" data-traces={JSON.stringify(props.data)} />;
    };
  },
}));
vi.mock("plotly.js-basic-dist-min", () => ({ default: {} }));

// Drive the WS progress hook directly so a trial_completed event can be injected
// without a real socket. Each test sets the next event via setProgressEvent().
let progressEvent: unknown = null;
const setProgressEvent = (e: unknown) => { progressEvent = e; };
vi.mock("@/hooks/useOptimizeProgress", () => ({
  useOptimizeProgress: () => progressEvent,
}));

import { OptimizeTab } from "@/components/optimize/OptimizeTab";
import { useOptimizeStore } from "@/stores/optimizeStore";

describe("OptimizeTab", () => {
  beforeEach(() => {
    useOptimizeStore.setState({ active: {}, details: {} });
    setProgressEvent(null);
  });

  it("renders the overfit gate verdict and PAIRED IS/OOS leaderboard columns", () => {
    useOptimizeStore.setState({
      active: {}, details: { o1: {
        id: "o1", status: "completed", best_run_id: "r1",
        overfit: { dsr: 0.92, pbo: 0.07, verdict: "robust", reality_check_p: null, spa_p: null },
        trial_summaries: [{ trial_id: 0, config: { "engine.max_positions": 10 }, objective: 1.3,
          status: "ok", metrics: { sharpe: { is: 1.3, oos: 0.95 } } }],
      } as any },
    });
    render(<OptimizeTab sessionId="s1" optimizationId="o1" />);
    expect(screen.getByText(/robust/i)).toBeInTheDocument();
    expect(screen.getByText(/DSR/i)).toBeInTheDocument();
    expect(screen.getByText(/PBO/i)).toBeInTheDocument();
    // §5.1: the trials leaderboard shows IS and OOS columns grouped by metric (not OOS-only)
    expect(screen.getByRole("columnheader", { name: /sharpe.*is/i })).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: /sharpe.*oos/i })).toBeInTheDocument();
    expect(screen.getByText("1.30")).toBeInTheDocument();   // IS value
    expect(screen.getByText("0.95")).toBeInTheDocument();   // OOS value
  });

  it("renders the Walk-Forward panel from OptimizationOut.wfo (P1.18)", () => {
    useOptimizeStore.setState({
      active: {}, details: { o2: {
        id: "o2", status: "completed", best_run_id: null, overfit: null,
        trial_summaries: [],
        // Backend true-WFO serialization carried on OptimizationOut.wfo.
        wfo: {
          n_windows: 1, anchored: false, wfe_mean: 0.8,
          interpretation: "independent_window_diagnostic",
          aggregate_status: "hypothetical_independent_window_index",
          aggregate_reason: null,
          windows: [{
            window_number: 1, status: "ok",
            best_config: { "engine.max_positions": 10 }, is_objective: 1.0,
            is_date_range: ["2020-01-02", "2020-12-31"],
            oos_date_range: ["2021-01-04", "2021-03-31"],
            oos_return: 0.032,
            metrics: {
              Sharpe: { is: 1.42, oos: 1.15 },
              MaxDD: { is: -0.038, oos: -0.045 },
              TotalTrades: { is: 30, oos: 12 },
              ROR: { is: 0.051, oos: 0.12 },
            },
            wfe: 0.81,
          }],
          oos_equity: { dates: ["2021-01-04", "2021-03-31"], values: [100, 103.2] },
          param_history: [{ "engine.max_positions": 10 }],
          stability: {
            parameter_drift: {
              "engine.max_positions": [
                { window_index: 1, value: 10 },
                { window_index: 2, value: 15 },
              ],
            },
            winner_churn: { changes: 1, comparisons: 2, rate: 0.5 },
            wfe_distribution: {
              per_window: [
                { window_index: 1, wfe: 0.72 },
                { window_index: 2, wfe: 0.88 },
              ],
              median: 0.8, q1: 0.72, q3: 0.88, iqr: 0.16,
            },
            window_status_counts: { ok: 2, empty_oos: 1 },
          },
        },
      } as any },
    });
    render(<OptimizeTab sessionId="s1" optimizationId="o2" />);
    // The WFO panel mounts and renders the per-window winning config + IS/OOS columns.
    expect(screen.getByText(/Walk-Forward/i)).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: /return is.*ann/i })).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: /return oos.*ann/i })).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: /sharpe.*oos/i })).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: /best config/i })).toBeInTheDocument();
    expect(screen.getByText(/max_positions\s*=\s*10/i)).toBeInTheDocument();
    // IS Sharpe pulled out of the grouped metrics block.
    expect(screen.getByText("1.42")).toBeInTheDocument();
    // OOS Sharpe pulled out of the grouped metrics block.
    expect(screen.getByText("1.15")).toBeInTheDocument();
    expect(screen.getByText("+12.0%")).toBeInTheDocument();
    expect(screen.queryByText("+3.2%")).toBeNull();
    // P3.1: compact stability diagnostics are rendered from the persisted payload.
    expect(screen.getByTestId("wfo-stability-panel")).toBeInTheDocument();
    expect(screen.getByText("50.0%")).toBeInTheDocument();
    expect(screen.getByText(/Median 0.80.*IQR 0.16/)).toBeInTheDocument();
    expect(screen.getByText("engine.max_positions")).toBeInTheDocument();
    expect(screen.getByText("1: 10 → 2: 15")).toBeInTheDocument();
    expect(screen.getByText(/Independent-window diagnostic/i)).toBeInTheDocument();
    expect(screen.getByText(/hypothetical independent-window index/i)).toBeInTheDocument();
    const chartTraces = screen.getAllByTestId("plotly-chart").flatMap((chart) =>
      JSON.parse(chart.getAttribute("data-traces") ?? "[]") as Array<{ name?: string }>
    );
    expect(chartTraces.some((trace) => trace.name === "Hypothetical independent-window index")).toBe(true);
  });

  it("explains why an overlapping WFO has no aggregate curve", () => {
    useOptimizeStore.setState({
      active: {}, details: { o3: {
        id: "o3", status: "completed", best_run_id: null, overfit: null,
        trial_summaries: [],
        wfo: {
          n_windows: 2, anchored: false, wfe_mean: 0.6,
          interpretation: "independent_window_diagnostic",
          aggregate_status: "unavailable_overlapping_windows",
          aggregate_reason: "OOS windows overlap; no combined investment history is available.",
          windows: [], param_history: [], oos_equity: null,
        },
      } as any },
    });

    render(<OptimizeTab sessionId="s1" optimizationId="o3" />);

    expect(screen.getByText(/Independent-window diagnostic/i)).toBeInTheDocument();
    expect(screen.getByText(/OOS windows overlap/i)).toBeInTheDocument();
    expect(screen.queryByText(/No rolling OOS data/i)).not.toBeInTheDocument();
  });

  it("picks the LOWEST-objective trial as best when spec.direction is min (P2.8)", () => {
    // Two trials: objective 2.0 (config=10) vs 0.5 (config=15). With direction="min"
    // the chosen (highlighted) sensitivity point must be the 0.5 trial (config=15),
    // and the leaderboard must default-sort the 0.5 trial to the top.
    useOptimizeStore.setState({
      active: {}, details: { o4: {
        id: "o4", status: "completed", best_run_id: "r1", overfit: null,
        spec: { direction: "min", objective: "max_dd_oos" },
        trial_summaries: [
          { trial_id: 0, config: { "engine.max_positions": 10 }, objective: 2.0, status: "ok", metrics: { sharpe: { is: 2.0, oos: 1.5 } } },
          { trial_id: 1, config: { "engine.max_positions": 15 }, objective: 0.5, status: "ok", metrics: { sharpe: { is: 0.5, oos: 0.4 } } },
        ],
      } as any },
    });
    render(<OptimizeTab sessionId="s1" optimizationId="o4" />);
    // The sensitivity chart marks the chosen point. The mocked Plot serializes its
    // traces; the chosen-star trace carries x=[<best config value>]. Min → config 15.
    const chart = screen.getByTestId("plotly-chart");
    const traces = JSON.parse(chart.getAttribute("data-traces") ?? "[]") as Array<{ x?: unknown[] }>;
    const chosen = traces[traces.length - 1];
    expect(chosen.x).toEqual([15]);
    // Leaderboard default sort: lowest objective on top.
    const table = screen.getByTestId("experiment-leaderboard");
    const bodyRows = within(table).getAllByRole("row").slice(2);
    const firstCells = within(bodyRows[0]).getAllByRole("cell");
    // columns: # | max_positions | Objective | sharpe IS | sharpe OOS
    expect(firstCells[2].textContent).toBe("0.500");
  });

  it("scores the robustness badge with min objective direction", () => {
    useOptimizeStore.setState({
      active: {}, details: { o5: {
        id: "o5", status: "completed", best_run_id: "r1", overfit: null,
        spec: { direction: "min", objective: "max_drawdown" },
        trial_summaries: [
          { trial_id: 0, config: { "engine.max_positions": 10 }, objective: 100, status: "ok", metrics: {} },
          { trial_id: 1, config: { "engine.max_positions": 15 }, objective: 110, status: "ok", metrics: {} },
          { trial_id: 2, config: { "engine.max_positions": 20 }, objective: 500, status: "ok", metrics: {} },
        ],
      } as any },
    });

    render(<OptimizeTab sessionId="s1" optimizationId="o5" />);

    expect(screen.getByTestId("robustness-badge")).toHaveTextContent(/fragile/i);
  });

  it("emits spec.direction (max default; min for a minimize objective) from the config rail (R1.7)", async () => {
    const createOptimization = vi.fn().mockResolvedValue({ id: "o9", status: "pending" });
    useOptimizeStore.setState({ active: {}, details: {}, createOptimization } as any);
    render(<OptimizeTab sessionId="s1" optimizationId="o9" />);

    // Define a valid param so Start is enabled.
    fireEvent.change(screen.getByLabelText(/parameter path/i), { target: { value: "engine.max_positions" } });
    fireEvent.change(screen.getByLabelText(/parameter values/i), { target: { value: "5, 10, 15" } });

    // Default (sharpe) -> direction "max".
    fireEvent.click(screen.getByText(/start optimization/i));
    await waitFor(() => expect(createOptimization).toHaveBeenCalledTimes(1));
    const maxSpec = createOptimization.mock.calls[0][1] as { direction?: string };
    expect(maxSpec.direction).toBe("max");

    // Selecting a minimize-style objective -> direction "min".
    fireEvent.change(screen.getByLabelText(/objective/i), { target: { value: "max_drawdown" } });
    fireEvent.click(screen.getByText(/start optimization/i));
    await waitFor(() => expect(createOptimization).toHaveBeenCalledTimes(2));
    const minSpec = createOptimization.mock.calls[1][1] as { objective?: string; direction?: string };
    expect(minSpec.objective).toBe("max_drawdown");
    expect(minSpec.direction).toBe("min");
  });

  it("advances the live trials counter when a trial_completed event carries completed_trials (P2.7)", () => {
    // A running optimization with no persisted detail yet: the counter must advance off 0/N as
    // streamed trial_completed events arrive carrying the running completed_trials count.
    useOptimizeStore.setState({
      active: { s1: {
        id: "o3", status: "running", total_trials: 5, completed_trials: 0, failed_trials: 0,
        trial_summaries: [], overfit: null, best_run_id: null,
      } as any },
      details: {},
    });
    setProgressEvent({
      type: "trial_completed", optimization_id: "o3", run_id: "r1", trial_id: 2,
      completed_trials: 3,
    });
    render(<OptimizeTab sessionId="s1" optimizationId="o3" />);
    // Counter advances past 0/5 to 3/5 from the streamed event (not stuck at 0).
    expect(screen.getByText(/3\/5 trials/i)).toBeInTheDocument();
    expect(screen.queryByText(/0\/5 trials/i)).not.toBeInTheDocument();
  });

  it("advances the trials counter when cached optimization detail exists", async () => {
    useOptimizeStore.setState({
      active: { s1: {
        id: "o3", status: "running", total_trials: 5, completed_trials: 0, failed_trials: 0,
        trial_summaries: [], overfit: null, best_run_id: null,
      } as any },
      details: { o3: {
        id: "o3", status: "running", total_trials: 5, completed_trials: 0, failed_trials: 0,
        trial_summaries: [], overfit: null, best_run_id: null,
      } as any },
    });
    setProgressEvent({
      type: "trial_completed", optimization_id: "o3", run_id: "r1", trial_id: 1,
      completed_trials: 1,
    });

    render(<OptimizeTab sessionId="s1" optimizationId="o3" />);

    await waitFor(() => expect(screen.getByText(/1\/5 trials/i)).toBeInTheDocument());
    expect(screen.queryByText(/0\/5 trials/i)).not.toBeInTheDocument();
  });

  it("offers resume only for interrupted deterministic optimization", async () => {
    const resume = vi.fn().mockResolvedValue(undefined);
    useOptimizeStore.setState({
      active: {},
      details: { o7: {
        id: "o7", status: "interrupted", spec: { method: "grid" },
        total_trials: 3, completed_trials: 1, failed_trials: 0,
        trial_summaries: [], overfit: null, best_run_id: null,
      } as any },
      resume,
    } as any);
    render(<OptimizeTab sessionId="s1" optimizationId="o7" />);
    fireEvent.click(screen.getByRole("button", { name: /resume optimization/i }));
    await waitFor(() => expect(resume).toHaveBeenCalledWith("s1", "o7"));
  });
});
