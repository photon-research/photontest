// Small helpers shared by the run header, the stat cards and the equity chart.

import type { MetricStates, RunResult } from "@/types/run";
import { metricStatesFromReceipt } from "@/utils/metricFormat";
import { relativeTime } from "@/utils/relativeTime";

/** The run a result is compared with: the pinned baseline, or else the previous run. */
export interface BaselineRef {
  run: RunResult;
  pinned: boolean;
}

/** Engine metric states: from the receipt, or from an RTS Test's own record. */
export function runMetricStates(run: RunResult): MetricStates {
  return { ...(run.rts?.metric_states ?? {}), ...metricStatesFromReceipt(run.receipt) };
}

/** "vs 12h ago", or "vs <label>" when the baseline run has one. */
export function baselineCaption(baseline: BaselineRef, now?: number): string {
  const label = baseline.run.label?.trim();
  return `vs ${label || relativeTime(baseline.run.created_at, now)}`;
}

/** Long form for tooltips: which run, and why it is the comparison. */
export function baselineTitle(baseline: BaselineRef): string {
  const why = baseline.pinned ? "the pinned baseline" : "the previous run (no baseline pinned)";
  return `Compared with run #${baseline.run.run_number}, ${why}, started ${new Date(baseline.run.created_at).toLocaleString()}`;
}
