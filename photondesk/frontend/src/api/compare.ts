import { apiGet, apiPatch, apiPost } from "./client";
import type {
  MetricRegistry,
  PeriodFreq,
  RefusedEntriesPage,
  RunExposure,
  RunPeriods,
  RunPnlAttribution,
  StatsPeriod,
  StatsResponse,
  StatsScope,
  StrategyExposure,
} from "@/types/compare";
import type { RunBenchmark } from "@/types/run";

export async function getMetricRegistry(): Promise<MetricRegistry> {
  return apiGet<MetricRegistry>("/metrics/registry");
}

export async function postStats(body: {
  run_ids: string[];
  period: StatsPeriod;
  split_date?: string | null;
  /** Custom period window (inclusive dates); used when period is "custom". */
  start?: string | null;
  end?: string | null;
  baseline_run_id?: string | null;
  scope?: StatsScope;
}): Promise<StatsResponse> {
  return apiPost<StatsResponse>("/stats", body);
}

export async function getRunPeriods(runId: string, freq: PeriodFreq): Promise<RunPeriods> {
  return apiGet<RunPeriods>(`/runs/${runId}/periods?freq=${freq}`);
}

export async function getRunExposure(runId: string): Promise<RunExposure> {
  return apiGet<RunExposure>(`/runs/${runId}/exposure`);
}

/** Buy and hold of `symbol` over the run; with a window, its numbers for those days only. */
export async function getRunBenchmark(
  runId: string,
  symbol: string,
  request: { start: string; end: string } | null,
  /** Only prices of the run's own data file count. */
  ownData = false,
): Promise<RunBenchmark> {
  const query = new URLSearchParams({ symbol, ...request, ...(ownData ? { own_data: "true" } : {}) });
  return apiGet<RunBenchmark>(`/runs/${runId}/benchmark?${query}`);
}

export async function getPnlAttribution(runId: string): Promise<RunPnlAttribution> {
  return apiGet<RunPnlAttribution>(`/runs/${runId}/pnl-attribution`);
}

export async function getRefusedEntries(runId: string, offset: number, limit: number): Promise<RefusedEntriesPage> {
  return apiGet<RefusedEntriesPage>(`/runs/${runId}/refused-entries?offset=${offset}&limit=${limit}`);
}

export async function getStrategyExposure(runId: string): Promise<StrategyExposure> {
  return apiGet<StrategyExposure>(`/runs/${runId}/strategy-exposure`);
}

export async function patchRunLabel(
  runId: string,
  update: { label?: string; notes?: string },
): Promise<{ id: string; label: string | null; notes: string }> {
  return apiPatch(`/runs/${runId}`, update);
}
