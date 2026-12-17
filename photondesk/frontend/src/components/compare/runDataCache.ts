// Per-run chart data is immutable once a run completes: fetch it once per page.
// Shared by the comparison workbench and the strategy drill-down.

import { getPnlAttribution, getRefusedEntries, getRunExposure, getRunPeriods, getStrategyExposure } from "@/api/compare";
import type { PeriodFreq, RefusedEntriesPage, RunExposure, RunPeriods, RunPnlAttribution, StrategyExposure } from "@/types/compare";

const cache = new Map<string, Promise<unknown>>();

function once<T>(key: string, load: () => Promise<T>): Promise<T> {
  let p = cache.get(key) as Promise<T> | undefined;
  if (!p) {
    p = load();
    p.catch(() => cache.delete(key));
    cache.set(key, p);
  }
  return p;
}

export const cachedPeriods = (runId: string, freq: PeriodFreq): Promise<RunPeriods> =>
  once(`periods:${runId}:${freq}`, () => getRunPeriods(runId, freq));

export const cachedExposure = (runId: string): Promise<RunExposure> =>
  once(`exposure:${runId}`, () => getRunExposure(runId));

export const cachedStrategyExposure = (runId: string): Promise<StrategyExposure> =>
  once(`strategy-exposure:${runId}`, () => getStrategyExposure(runId));

export const cachedPnlAttribution = (runId: string): Promise<RunPnlAttribution> =>
  once(`pnl-attribution:${runId}`, () => getPnlAttribution(runId));

export const cachedRefusedEntries = (runId: string, offset: number, limit: number): Promise<RefusedEntriesPage> =>
  once(`refused:${runId}:${offset}:${limit}`, () => getRefusedEntries(runId, offset, limit));

/** Settle every promise; failed loads are left out. */
export async function loadAll<T>(promises: Promise<T>[]): Promise<T[]> {
  const settled = await Promise.all(promises.map((p) => p.then((v) => v, () => null)));
  return settled.filter((v): v is Awaited<T> => v !== null) as T[];
}
