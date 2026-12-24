import type { EquitySeries } from "@/types/run";
import { primaryCurveKey } from "@/utils/resultPeriod";
import { depth } from "@/utils/returns";

/**
 * Extract x-axis range from a Plotly relayout event.
 * Returns [start, end] on zoom, null on explicit reset (double-click),
 * or undefined if the event is unrelated to x-axis (y-axis adjust, etc).
 */
export function extractRelayoutRange(
  event: Record<string, unknown>,
): [string, string] | null | undefined {
  if (event["xaxis.autorange"]) return null;
  const s = event["xaxis.range[0]"] ?? (event["xaxis.range"] as string[] | undefined)?.[0];
  const e = event["xaxis.range[1]"] ?? (event["xaxis.range"] as string[] | undefined)?.[1];
  if (s != null && e != null) return [String(s).slice(0, 10), String(e).slice(0, 10)];
  return undefined; // not an x-axis event — don't change viewRange
}

// ---- quantified drawdown / underwater stats (X8) -------------------------

/** One peak-to-recovery underwater episode of an equity curve. */
export interface DrawdownEpisode {
  /** Depth of the trough below the prior peak, as a negative percent. */
  depthPct: number;
  peakIdx: number;
  troughIdx: number;
  /** Index where equity first regained the prior peak, or null if never recovered. */
  recoveryIdx: number | null;
  peakDate: string;
  troughDate: string;
  recoveryDate: string | null;
  /** Whether the curve climbed back to the prior peak before the series ended. */
  recovered: boolean;
  /** Bars from peak to recovery (or to series end if unrecovered). */
  lengthBars: number;
  /** Bars from peak to trough (time spent falling). */
  troughBars: number;
  /** Bars from trough to recovery (or to series end if unrecovered). */
  recoveryBars: number;
}

/** Aggregate underwater statistics for a single equity curve. */
export interface DrawdownStats {
  /** Worst peak-to-trough decline over the whole series, as a negative percent. */
  maxDrawdownPct: number;
  /** Longest single underwater span (peak→recovery, or peak→end if unrecovered), in bars. */
  longestDrawdownBars: number;
  /** Longest peak→recovery span among episodes that actually recovered, in bars. */
  maxTimeToRecoveryBars: number;
  /** Number of bars spent below the running peak. */
  timeInDrawdownBars: number;
  /** Share of bars spent underwater, as a percent. */
  timeInDrawdownPct: number;
  /** Total number of bars in the series. */
  totalBars: number;
  /** Worst episodes, ordered worst-first (deepest), limited to topN. */
  episodes: DrawdownEpisode[];
}

const EMPTY_DRAWDOWN_STATS: DrawdownStats = {
  maxDrawdownPct: 0,
  longestDrawdownBars: 0,
  maxTimeToRecoveryBars: 0,
  timeInDrawdownBars: 0,
  timeInDrawdownPct: 0,
  totalBars: 0,
  episodes: [],
};

/**
 * Quantify the underwater profile of a `growth` of 100 (utils/returns): every peak-to-recovery
 * drawdown episode plus aggregate summary stats (worst depth, longest drawdown,
 * longest time-to-recovery, total time-in-drawdown). Pure + framework-free so
 * it can be unit-tested and reused by any surface.
 *
 * An episode opens whenever equity falls below the running peak and closes when
 * equity regains that peak; a trailing episode that never recovers by the end of
 * the series is reported with `recovered: false` / `recoveryIdx: null` and does
 * NOT contribute to `maxTimeToRecoveryBars` (its recovery time is unknown).
 *
 * The 100 is the money before the first bar: a loss on that bar is a fall too.
 *
 * Spans are measured in bars (index deltas), peak-inclusive — e.g. a peak at
 * idx 0 that recovers at idx 4 has `lengthBars: 4`.
 */
export function computeDrawdownStats(
  dates: string[],
  values: (number | null)[],
  added = false,
  topN = 5,
): DrawdownStats {
  if (values.length === 0) return EMPTY_DRAWDOWN_STATS;

  const episodes: DrawdownEpisode[] = [];
  let peak = 100;
  let peakIdx = 0;
  let troughIdx = 0;
  let inDrawdown = false;
  let timeInDrawdownBars = 0;

  const closeEpisode = (recoveryIdx: number | null, endIdx: number): void => {
    const recovered = recoveryIdx !== null;
    const depthPct = depth(values[troughIdx]!, peak, added);
    const lastIdx = recovered ? (recoveryIdx as number) : endIdx;
    episodes.push({
      depthPct,
      peakIdx,
      troughIdx,
      recoveryIdx,
      peakDate: dates[peakIdx] ?? "",
      troughDate: dates[troughIdx] ?? "",
      recoveryDate: recovered ? (dates[recoveryIdx as number] ?? "") : null,
      recovered,
      lengthBars: lastIdx - peakIdx,
      troughBars: troughIdx - peakIdx,
      recoveryBars: lastIdx - troughIdx,
    });
  };

  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (v === null) continue;
    if (v >= peak) {
      // New high (or back to the prior peak). If we were underwater, this bar
      // recovers the open episode; either way the running peak advances.
      if (inDrawdown) {
        closeEpisode(i, values.length - 1);
        inDrawdown = false;
      }
      peak = v;
      peakIdx = i;
    } else {
      // Below the running peak → underwater.
      timeInDrawdownBars++;
      if (!inDrawdown) {
        inDrawdown = true;
        troughIdx = i;
      } else if (v < values[troughIdx]!) {
        troughIdx = i;
      }
    }
  }
  // A drawdown still open at the end of the series never recovered.
  if (inDrawdown) closeEpisode(null, values.length - 1);

  const maxDrawdownPct = episodes.reduce((m, e) => Math.min(m, e.depthPct), 0);
  const longestDrawdownBars = episodes.reduce((m, e) => Math.max(m, e.lengthBars), 0);
  const maxTimeToRecoveryBars = episodes.reduce(
    (m, e) => (e.recovered ? Math.max(m, e.lengthBars) : m),
    0,
  );

  const sorted = [...episodes].sort((a, b) => a.depthPct - b.depthPct).slice(0, topN);

  return {
    maxDrawdownPct,
    longestDrawdownBars,
    maxTimeToRecoveryBars,
    timeInDrawdownBars,
    timeInDrawdownPct: (timeInDrawdownBars / values.length) * 100,
    totalBars: values.length,
    episodes: sorted,
  };
}

/** Pick the primary (Combined/Portfolio, else the first own) equity curve from a series. */
export function primaryCurve(es: EquitySeries): number[] {
  const key = primaryCurveKey(es.curves);
  return key === null ? [] : (es.curves[key] as number[]);
}

