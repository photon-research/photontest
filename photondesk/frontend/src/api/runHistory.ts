import { apiDelete, apiGet, apiPost, apiPut } from "./client";
import type { Session } from "@/types/session";
import type { ComparisonState, RunSource, RunSourceDiff, SavedComparison } from "@/types/runHistory";

export async function getRunSource(runId: string): Promise<RunSource> {
  return apiGet<RunSource>(`/runs/${runId}/source`);
}

/** Script and config changes from run a to run b. */
export async function getRunSourceDiff(runA: string, runB: string): Promise<RunSourceDiff> {
  return apiGet<RunSourceDiff>(`/runs/${runA}/source-diff/${runB}`);
}

/** Make the run's script and config the portfolio's current version. */
export async function restoreRunVersion(runId: string): Promise<Session> {
  return apiPost<Session>(`/runs/${runId}/restore`);
}

export async function listComparisons(sessionId?: string): Promise<SavedComparison[]> {
  return apiGet<SavedComparison[]>(`/comparisons${sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : ""}`);
}

export async function createComparison(body: {
  name: string;
  session_id?: string | null;
  state: ComparisonState;
}): Promise<SavedComparison> {
  return apiPost<SavedComparison>("/comparisons", body);
}

export async function updateComparison(
  id: string,
  body: { name?: string; state?: ComparisonState },
): Promise<SavedComparison> {
  return apiPut<SavedComparison>(`/comparisons/${id}`, body);
}

export async function deleteComparison(id: string): Promise<void> {
  return apiDelete(`/comparisons/${id}`);
}
