import { apiGet, apiPost } from "./client";
import type { SweepOut, SweepSummary } from "@/types/sweep";
import type { ScriptJobDetail, ScriptNumber, ScriptSweepRequest } from "@/types/scriptSweep";

export async function listScriptNumbers(sessionId: string): Promise<ScriptNumber[]> {
  return (await apiGet<{ numbers: ScriptNumber[] }>(`/sessions/${sessionId}/script-numbers`)).numbers;
}

export async function startScriptSweep(sessionId: string, request: ScriptSweepRequest): Promise<SweepOut> {
  return apiPost<SweepOut>(`/sessions/${sessionId}/script-sweeps`, request);
}

export async function startAloneRuns(sessionId: string, portfolioRunId: string | null, engineOptions?: Record<string, unknown>): Promise<SweepOut> {
  return apiPost<SweepOut>(`/sessions/${sessionId}/alone-runs`, {
    ...(portfolioRunId ? { portfolio_run_id: portfolioRunId } : {}),
    ...(engineOptions ? { engine_options: engineOptions } : {}),
  });
}

export async function getScriptJob(sessionId: string, sweepId: string): Promise<ScriptJobDetail> {
  return apiGet<ScriptJobDetail>(`/sessions/${sessionId}/script-sweeps/${sweepId}`);
}

/** The session's sweeps, newest first; script jobs carry their kind. */
export async function listSessionSweeps(sessionId: string): Promise<SweepSummary[]> {
  return apiGet<SweepSummary[]>(`/sessions/${sessionId}/sweeps`);
}
