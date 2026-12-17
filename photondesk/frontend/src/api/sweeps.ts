import { apiGet, apiPost } from "./client";
import type { SweepSpec, SweepOut, SweepSummary, SweepDetail } from "@/types/sweep";

export async function createSweep(sessionId: string, spec: SweepSpec): Promise<SweepOut> {
  return apiPost<SweepOut>(`/sessions/${sessionId}/sweeps`, { sweep_spec: spec });
}

export async function getSweepDetail(sessionId: string, sweepId: string): Promise<SweepDetail> {
  return apiGet<SweepDetail>(`/sessions/${sessionId}/sweeps/${sweepId}`);
}

export async function cancelSweep(sessionId: string, sweepId: string): Promise<SweepOut> {
  const resp = await fetch(`/api/sessions/${sessionId}/sweeps/${sweepId}`, { method: "DELETE" });
  if (!resp.ok) throw new Error(`${resp.status}: ${await resp.text()}`);
  return resp.json();
}

export async function listSweeps(sessionId: string): Promise<SweepSummary[]> {
  return apiGet<SweepSummary[]>(`/sessions/${sessionId}/sweeps`);
}
