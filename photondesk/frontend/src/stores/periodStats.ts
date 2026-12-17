// Engine statistics for a date window of a run (G3), from POST /api/stats.
// Completed results are immutable, so each (run, window) is fetched once per page.

import { useEffect, useState } from "react";
import { postStats } from "@/api/compare";
import type { StatsRow } from "@/types/compare";
import type { MetricStates } from "@/types/run";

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

/** One run's statistics for `[start, end]` (inclusive days). */
export function windowStats(runId: string, start: string, end: string): Promise<StatsRow | null> {
  return once(`window:${runId}:${start}:${end}`, async () => {
    const res = await postStats({ run_ids: [runId], period: "custom", start, end });
    return res.rows[0] ?? null;
  });
}

/** One run's statistics for each calendar year. */
export function yearStats(runId: string): Promise<StatsRow[]> {
  return once(`years:${runId}`, async () => (await postStats({ run_ids: [runId], period: "year" })).rows);
}

/** Test hook: forget every fetched window. */
export function clearPeriodStats(): void {
  cache.clear();
}

export interface WindowMetrics {
  metrics: Record<string, number> | null;
  metricStates: MetricStates;
  loading: boolean;
  error: string | null;
}

/** A stats row as the cards read it: missing values left out. */
export function rowMetrics(row: StatsRow | null): { metrics: Record<string, number> | null; metricStates: MetricStates } {
  if (!row?.metrics) return { metrics: null, metricStates: (row?.metric_states ?? {}) as MetricStates };
  const metrics: Record<string, number> = {};
  for (const [k, v] of Object.entries(row.metrics)) if (typeof v === "number") metrics[k] = v;
  return { metrics, metricStates: row.metric_states as MetricStates };
}

/**
 * The metrics of `runId` for a window: `stored` for the whole run (request
 * null), else the window recomputed by the backend.
 */
export function useWindowMetrics(
  runId: string | null | undefined,
  request: { start: string; end: string } | null,
  stored: { metrics: Record<string, number> | null; metricStates: MetricStates },
): WindowMetrics {
  const key = runId && request ? `${runId}:${request.start}:${request.end}` : null;
  const [state, setState] = useState<{ key: string | null; value: WindowMetrics }>({
    key: null,
    value: { metrics: null, metricStates: {}, loading: false, error: null },
  });
  useEffect(() => {
    if (!key || !runId || !request) return;
    let cancelled = false;
    setState({ key, value: { metrics: null, metricStates: {}, loading: true, error: null } });
    windowStats(runId, request.start, request.end).then(
      (row) => { if (!cancelled) setState({ key, value: { ...rowMetrics(row), loading: false, error: null } }); },
      (e: unknown) => {
        if (!cancelled) {
          setState({ key, value: { metrics: null, metricStates: {}, loading: false, error: e instanceof Error ? e.message : String(e) } });
        }
      },
    );
    return () => { cancelled = true; };
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!key) return { ...stored, loading: false, error: null };
  if (state.key !== key) return { metrics: null, metricStates: {}, loading: true, error: null };
  return state.value;
}
