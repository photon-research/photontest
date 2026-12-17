import { create } from "zustand";
import {
  startMonteCarlo,
  getMonteCarlo,
  startWalkForward,
  getWalkForward,
  listAnalysisJobs,
} from "@/api/analysis";
import type {
  MonteCarloResult,
  WalkForwardResult,
  AnalysisJob,
  MonteCarloRunConfig,
} from "@/types/analysis";

interface AnalysisState {
  mcResult: MonteCarloResult | null;
  mcLoading: boolean;
  mcError: string | null;

  wfResult: WalkForwardResult | null;
  wfLoading: boolean;
  wfError: string | null;

  jobs: AnalysisJob[];

  runMonteCarlo: (
    sessionId: string,
    runId: string,
    config: MonteCarloRunConfig,
  ) => Promise<void>;
  runWalkForward: (
    sessionId: string,
    runId: string,
    isBars: number,
    oosBars: number,
    step?: number,
  ) => Promise<void>;
  loadJobs: (sessionId: string, runId: string) => Promise<AnalysisJob[]>;
  loadExistingResult: (
    sessionId: string,
    runId: string,
    job: AnalysisJob,
  ) => Promise<void>;
  clear: () => void;
}

const POLL_INTERVAL_MS = 500;

function errorMessage(error: unknown): string {
  const message = error instanceof Error ? error.message : String(error);
  const body = message.replace(/^\d+:\s*/, "");
  try {
    const parsed = JSON.parse(body) as { detail?: unknown };
    if (typeof parsed.detail === "string") return parsed.detail;
  } catch {
    // Network and non-JSON errors already have readable messages.
  }
  return message;
}

async function pollUntilDone<T extends { status: string }>(
  fetcher: () => Promise<T>,
  onUpdate: (result: T) => void,
): Promise<T> {
  let result = await fetcher();
  onUpdate(result);
  while (result.status === "running" || result.status === "pending") {
    await new Promise((r) => setTimeout(r, POLL_INTERVAL_MS));
    result = await fetcher();
    onUpdate(result);
  }
  return result;
}

export const useAnalysisStore = create<AnalysisState>()((set) => ({
  mcResult: null,
  mcLoading: false,
  mcError: null,
  wfResult: null,
  wfLoading: false,
  wfError: null,
  jobs: [],

  runMonteCarlo: async (sessionId, runId, config) => {
    set({ mcLoading: true, mcError: null, mcResult: null });
    try {
      const { job_id } = await startMonteCarlo(sessionId, runId, config);
      const final = await pollUntilDone(
        () => getMonteCarlo(sessionId, runId, job_id),
        (result) => set({ mcResult: result }),
      );
      if (final.status === "failed") {
        const msg = (final as Record<string, unknown>).error_message as string | undefined;
        set({ mcError: msg || "Monte Carlo simulation failed" });
      }
    } catch (e) {
      set({ mcError: errorMessage(e) });
    } finally {
      set({ mcLoading: false });
    }
  },

  runWalkForward: async (sessionId, runId, isBars, oosBars, step?) => {
    set({ wfLoading: true, wfError: null, wfResult: null });
    try {
      const { job_id } = await startWalkForward(sessionId, runId, isBars, oosBars, step);
      const final = await pollUntilDone(
        () => getWalkForward(sessionId, runId, job_id),
        (result) => set({ wfResult: result }),
      );
      if (final.status === "failed") {
        const msg = (final as Record<string, unknown>).error_message as string | undefined;
        set({ wfError: msg || "Walk-forward analysis failed" });
      }
    } catch (e) {
      set({ wfError: e instanceof Error ? e.message : String(e) });
    } finally {
      set({ wfLoading: false });
    }
  },

  loadJobs: async (sessionId, runId) => {
    try {
      const jobs = await listAnalysisJobs(sessionId, runId);
      set({ jobs });
      return jobs;
    } catch {
      set({ jobs: [] });
      return [];
    }
  },

  loadExistingResult: async (sessionId, runId, job) => {
    if (job.type === "monte_carlo") {
      set({ mcLoading: true });
      try {
        const result = await getMonteCarlo(sessionId, runId, job.job_id);
        set({ mcResult: result, mcLoading: false });
      } catch (e) {
        set({ mcError: errorMessage(e), mcLoading: false });
      }
    } else {
      set({ wfLoading: true });
      try {
        const result = await getWalkForward(sessionId, runId, job.job_id);
        set({ wfResult: result, wfLoading: false });
      } catch (e) {
        set({ wfError: e instanceof Error ? e.message : String(e), wfLoading: false });
      }
    }
  },

  clear: () =>
    set({
      mcResult: null,
      mcLoading: false,
      mcError: null,
      wfResult: null,
      wfLoading: false,
      wfError: null,
      jobs: [],
    }),
}));
