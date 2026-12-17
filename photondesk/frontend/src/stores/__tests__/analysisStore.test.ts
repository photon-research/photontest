import { describe, it, expect, vi, beforeEach } from "vitest";

vi.mock("@/api/analysis", () => ({
  startMonteCarlo: vi.fn(),
  getMonteCarlo: vi.fn(),
  startWalkForward: vi.fn(),
  getWalkForward: vi.fn(),
  listAnalysisJobs: vi.fn(),
}));

import { useAnalysisStore } from "../analysisStore";
import * as api from "@/api/analysis";

const mockedApi = vi.mocked(api);

describe("analysisStore", () => {
  beforeEach(() => {
    useAnalysisStore.getState().clear();
    vi.clearAllMocks();
  });

  it("has correct initial state", () => {
    const state = useAnalysisStore.getState();
    expect(state.mcResult).toBeNull();
    expect(state.mcLoading).toBe(false);
    expect(state.mcError).toBeNull();
    expect(state.wfResult).toBeNull();
    expect(state.wfLoading).toBe(false);
    expect(state.wfError).toBeNull();
    expect(state.jobs).toEqual([]);
  });

  it("runMonteCarlo sets loading and calls API", async () => {
    mockedApi.startMonteCarlo.mockResolvedValue({ job_id: "j1", status: "completed" });
    mockedApi.getMonteCarlo.mockResolvedValue({
      job_id: "j1",
      status: "completed",
      method: "trade_shuffle",
      n_simulations: 100,
      duration_ms: 500,
      progress: 100,
      percentile_curves: null,
      original_curve: null,
      metric_distributions: null,
      summary_stats: null,
      original_rank: null,
    });

    const config = { method: "trade_shuffle" as const, nSimulations: 100, seed: 7 };
    await useAnalysisStore.getState().runMonteCarlo("s1", "r1", config);

    expect(mockedApi.startMonteCarlo).toHaveBeenCalledWith("s1", "r1", config);
    const state = useAnalysisStore.getState();
    expect(state.mcLoading).toBe(false);
    expect(state.mcResult).not.toBeNull();
    expect(state.mcResult?.status).toBe("completed");
  });

  it("runMonteCarlo handles errors", async () => {
    mockedApi.startMonteCarlo.mockRejectedValue(
      new Error('400: {"detail":"Monte Carlo request exceeds the resource budget"}'),
    );

    await useAnalysisStore.getState().runMonteCarlo("s1", "r1", {
      method: "trade_shuffle",
      nSimulations: 100,
      seed: 0,
    });

    const state = useAnalysisStore.getState();
    expect(state.mcLoading).toBe(false);
    expect(state.mcError).toBe("Monte Carlo request exceeds the resource budget");
  });

  it("runMonteCarlo keeps plain network errors readable", async () => {
    mockedApi.startMonteCarlo.mockRejectedValue(new Error("Network error"));

    await useAnalysisStore.getState().runMonteCarlo("s1", "r1", {
      method: "trade_shuffle",
      nSimulations: 100,
      seed: 0,
    });

    expect(useAnalysisStore.getState().mcError).toBe("Network error");
  });

  it("clear resets all state", () => {
    useAnalysisStore.setState({
      mcLoading: true,
      mcError: "err",
      wfLoading: true,
    });
    useAnalysisStore.getState().clear();
    const state = useAnalysisStore.getState();
    expect(state.mcLoading).toBe(false);
    expect(state.mcError).toBeNull();
    expect(state.wfLoading).toBe(false);
  });

  it("loadJobs fetches and stores jobs list", async () => {
    mockedApi.listAnalysisJobs.mockResolvedValue([
      { job_id: "j1", type: "monte_carlo", method: "trade_shuffle", status: "completed", progress: 100, created_at: "", duration_ms: 100 },
    ]);

    await useAnalysisStore.getState().loadJobs("s1", "r1");
    expect(useAnalysisStore.getState().jobs).toHaveLength(1);
  });
});
