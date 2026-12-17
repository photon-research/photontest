import type { EquitySeries } from "@/types/run";

export interface NormalizedCurve {
  label: string;
  dates: string[];
  values: number[];
  isBenchmark?: boolean;
}

export function normalizeToBase(values: number[], base: number = 100): number[] {
  if (values.length === 0) return [];
  const factor = base / values[0];
  return values.map((v) => v * factor);
}

/** Find the index of the first date >= startDate. */
function findDateIndex(dates: string[], startDate: string): number {
  for (let i = 0; i < dates.length; i++) {
    if (dates[i] >= startDate) return i;
  }
  return -1;
}

/** Re-normalize a curve so that value at startDate = base (100). */
export function rebaseAtDate(
  dates: string[],
  values: number[],
  startDate: string,
  base = 100,
): number[] {
  const idx = findDateIndex(dates, startDate);
  if (idx < 0 || !values[idx]) return values;
  const factor = base / values[idx];
  return values.map((v) => v * factor);
}

/** Compute drawdown % from an equity series (negative values = drawdown). */
export function computeDrawdownFromEquity(values: number[], startIdx = 0): number[] {
  const result = new Array<number>(values.length).fill(0);
  let peak = values[startIdx] ?? 0;
  for (let i = startIdx; i < values.length; i++) {
    peak = Math.max(peak, values[i]);
    result[i] = peak > 0 ? ((values[i] - peak) / peak) * 100 : 0;
  }
  return result;
}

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
 * Quantify the underwater profile of an equity curve: every peak-to-recovery
 * drawdown episode plus aggregate summary stats (worst depth, longest drawdown,
 * longest time-to-recovery, total time-in-drawdown). Pure + framework-free so
 * it can be unit-tested and reused by any surface.
 *
 * An episode opens whenever equity falls below the running peak and closes when
 * equity regains that peak; a trailing episode that never recovers by the end of
 * the series is reported with `recovered: false` / `recoveryIdx: null` and does
 * NOT contribute to `maxTimeToRecoveryBars` (its recovery time is unknown).
 *
 * Spans are measured in bars (index deltas), peak-inclusive — e.g. a peak at
 * idx 0 that recovers at idx 4 has `lengthBars: 4`.
 */
export function computeDrawdownStats(
  dates: string[],
  values: number[],
  topN = 5,
): DrawdownStats {
  if (values.length < 2) return { ...EMPTY_DRAWDOWN_STATS, totalBars: values.length };

  const episodes: DrawdownEpisode[] = [];
  let peak = values[0];
  let peakIdx = 0;
  let troughIdx = 0;
  let inDrawdown = false;
  let timeInDrawdownBars = 0;

  const closeEpisode = (recoveryIdx: number | null, endIdx: number): void => {
    const recovered = recoveryIdx !== null;
    const trough = values[troughIdx];
    const depthPct = peak > 0 ? ((trough - peak) / peak) * 100 : 0;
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

  for (let i = 1; i < values.length; i++) {
    const v = values[i];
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
      } else if (v < values[troughIdx]) {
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

/** Pick the primary (Combined/Portfolio, else first) equity curve from a series. */
export function primaryCurve(es: EquitySeries): number[] {
  return pickPrimary(es);
}

function pickPrimary(es: EquitySeries): number[] {
  const entries = Object.entries(es.curves);
  const combined = entries.find(([k]) => k === "Combined" || k === "Portfolio");
  return combined?.[1] || entries[0]?.[1] || [];
}

export interface ExperimentInput {
  label: string;
  equitySeries: EquitySeries;
}

export function alignAndNormalize(experiments: ExperimentInput[]): NormalizedCurve[] {
  const result: NormalizedCurve[] = experiments.map((exp) => {
    const raw = pickPrimary(exp.equitySeries);
    return {
      label: exp.label,
      dates: exp.equitySeries.dates,
      values: normalizeToBase(raw, 100),
    };
  });
  // Add benchmark curves (deduplicated by ticker)
  const seenBenchmarks = new Set<string>();
  for (const exp of experiments) {
    for (const [name, values] of Object.entries(exp.equitySeries.curves)) {
      if (!name.toLowerCase().startsWith("benchmark")) continue;
      if (seenBenchmarks.has(name)) continue;
      seenBenchmarks.add(name);
      result.push({
        label: name,
        dates: exp.equitySeries.dates,
        values: normalizeToBase(values, 100),
        isBenchmark: true,
      });
    }
  }
  return result;
}

