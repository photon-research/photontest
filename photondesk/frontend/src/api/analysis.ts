import { apiGet, apiPost } from "./client";
import type {
  MonteCarloResult,
  WalkForwardResult,
  AnalysisJob,
  MonteCarloRunConfig,
} from "@/types/analysis";

export async function startMonteCarlo(
  sessionId: string,
  runId: string,
  config: MonteCarloRunConfig,
): Promise<{ job_id: string; status: string }> {
  return apiPost(`/sessions/${sessionId}/runs/${runId}/monte-carlo`, {
    method: config.method,
    n_simulations: config.nSimulations,
    seed: config.seed,
    ...(config.blockSize === undefined ? {} : { block_size: config.blockSize }),
  });
}

export async function getMonteCarlo(
  sessionId: string,
  runId: string,
  jobId: string,
): Promise<MonteCarloResult> {
  return apiGet(`/sessions/${sessionId}/runs/${runId}/monte-carlo/${jobId}`);
}

export async function startWalkForward(
  sessionId: string,
  runId: string,
  inSampleBars: number,
  oosBars: number,
  stepBars?: number,
): Promise<{ job_id: string; status: string; n_windows: number }> {
  return apiPost(`/sessions/${sessionId}/runs/${runId}/walk-forward`, {
    in_sample_bars: inSampleBars,
    oos_bars: oosBars,
    step_bars: stepBars,
  });
}

export async function getWalkForward(
  sessionId: string,
  runId: string,
  jobId: string,
): Promise<WalkForwardResult> {
  return apiGet(`/sessions/${sessionId}/runs/${runId}/walk-forward/${jobId}`);
}

export async function listAnalysisJobs(
  sessionId: string,
  runId: string,
): Promise<AnalysisJob[]> {
  return apiGet(`/sessions/${sessionId}/runs/${runId}/analysis-jobs`);
}
