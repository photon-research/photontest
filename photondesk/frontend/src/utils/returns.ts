import type { EquitySeries } from "@/types/run";

/** What a curve earned bar by bar (null: not available), and whether those returns add up instead of compounding. */
export interface Earned {
  returns: (number | null)[];
  added: boolean;
}

/** A curve's returns as the backend measures them. A benchmark has only its prices. */
export function earned(series: EquitySeries, key: string): Earned {
  return { returns: series.returns?.[key] ?? steps(series.curves[key]), added: !!series.added?.includes(key) };
}

/** Each value over the last one before it; the first is 0. Null where the value is missing. */
export function steps(values: readonly (number | null)[], added = false): (number | null)[] {
  let last: number | null = null;
  return values.map((value) => {
    const before = last;
    if (value === null) return null;
    last = value;
    return before === null ? 0 : added ? (value - before) / 100 : before ? value / before - 1 : 0;
  });
}

/** Growth of 100 over the bars `[i0, i1]`, from the money before the first of them. Null where the return is. */
export function growth({ returns, added }: Earned, i0 = 0, i1 = returns.length - 1, start = 100): (number | null)[] {
  let value = start;
  return returns.slice(i0, i1 + 1).map((r) => (r === null ? null : (value = added ? value + r * 100 : value * (1 + r))));
}

/** How far `value` is below `peak`, in percent; of the starting 100 when returns add up. */
export const depth = (value: number, peak: number, added: boolean) => (added ? value - peak : peak > 0 ? (value / peak - 1) * 100 : 0);

/** Percent below the highest value so far of a growth of 100, the 100 included. */
export function falls(grown: readonly (number | null)[], added = false): (number | null)[] {
  let peak = 100;
  return grown.map((value) => (value === null ? null : depth(value, (peak = Math.max(peak, value)), added)));
}

import { fixed } from "@/utils/metricFormat";

export interface MonthlyReturn {
  year: number;
  month: number;
  ret: number;
}

export interface YearlyReturn {
  year: number;
  ret: number;
}

export interface HistogramBin {
  label: string;
  /** Bin centre in percent. */
  center: number;
  /** Bin width in percent. */
  width: number;
  count: number;
}

/**
 * Compound monthly returns into a per-year total (X18). The yearly total is the
 * geometric chain of that year's monthly returns — `Π(1 + r) - 1` — so it lines
 * up with the monthly heatmap row it summarizes. A script that does not compound
 * adds its months up (`added`). Output is ordered by year.
 */
export function yearlyReturns(monthly: MonthlyReturn[], added = false): YearlyReturn[] {
  if (monthly.length === 0) return [];
  const byYear = new Map<number, number>();
  for (const m of monthly) {
    const growth = byYear.get(m.year) ?? 1;
    byYear.set(m.year, added ? growth + m.ret : growth * (1 + m.ret));
  }
  return [...byYear.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([year, growth]) => ({ year, ret: growth - 1 }));
}

/** Decimals that keep the edges of bins this wide (in percent) apart. */
export const binDigits = (width: number) => Math.min(4, Math.max(1, Math.ceil(-Math.log10(width)) + 1));

/** Returns closer together than this (a fraction) are one return with rounding noise. */
const SAME_RETURN = 1e-9;

/**
 * Bucket returns into equal-width histogram bins over the central 99% of the
 * data (outliers are counted in the end bins). Bins carry numeric centres in
 * percent so the chart uses a numeric axis: string labels such as "0.0%"
 * collided for small daily returns and Plotly merged them into two bars (B7).
 */
export function returnBins(returns: number[], numBins: number = 30): HistogramBin[] {
  const finite = returns.filter((r) => Number.isFinite(r));
  if (finite.length === 0) return [];
  const sorted = [...finite].sort((a, b) => a - b);
  const quantile = (q: number) => sorted[Math.min(sorted.length - 1, Math.max(0, Math.round(q * (sorted.length - 1))))];
  let min = quantile(0.005);
  let max = quantile(0.995);
  if (max - min < SAME_RETURN) {
    min = sorted[0];
    max = sorted[sorted.length - 1];
  }
  if (max - min < SAME_RETURN) {
    // Half a bin aside, so the one return lies inside a bar and not on an edge.
    const half = 0.0005 / numBins;
    min -= 0.0005 + half;
    max += 0.0005 - half;
  }
  const width = (max - min) / numBins;
  const counts = new Array(numBins).fill(0);
  for (const r of finite) {
    const idx = Math.min(numBins - 1, Math.max(0, Math.floor((r - min) / width)));
    counts[idx]++;
  }
  const digits = binDigits(width * 100);
  return counts.map((count, i) => {
    const lo = (min + i * width) * 100;
    const hi = lo + width * 100;
    return {
      label: `${fixed(lo, digits)}% to ${fixed(hi, digits)}%`,
      center: lo + (width * 100) / 2,
      width: width * 100,
      count,
    };
  });
}

/** Monthly returns of the bars `[i0, i1]` from bar returns; a month with a missing one, or none on the bar before it, is left out. */
export function monthlyReturns(dates: string[], { returns, added }: Earned, i0: number, i1: number): MonthlyReturn[] {
  const months = new Map<string, number | null>();
  for (let i = i0; i <= i1; i += 1) {
    const month = dates[i].slice(0, 7);
    const total = months.has(month) ? months.get(month)! : i > 0 && returns[i - 1] === null ? null : 0;
    const ret = returns[i];
    months.set(month, total === null || ret === null ? null : added ? total + ret : (1 + total) * (1 + ret) - 1);
  }
  return [...months].filter(([, ret]) => ret !== null).map(([m, ret]) => ({ year: Number(m.slice(0, 4)), month: Number(m.slice(5, 7)), ret: ret! }));
}

/** The years whose bars in `[i0, i1]` run from the first days of January to the last of December. */
export function fullYears(dates: string[], i0: number, i1: number): Set<number> {
  const first = new Map<string, string>();
  const last = new Map<string, string>();
  for (let i = i0; i <= i1; i += 1) {
    const year = dates[i].slice(0, 4);
    const monthDay = dates[i].slice(5, 10);
    if (!first.has(year)) first.set(year, monthDay);
    last.set(year, monthDay);
  }
  return new Set([...first.keys()].filter((y) => first.get(y)! <= "01-05" && last.get(y)! >= "12-28").map(Number));
}

/**
 * The monthly table: one row per year in `shown`, twelve months and the year's
 * compounded total. The total is null unless every month in `shown` of that
 * year has a return in `monthly`.
 */
export function monthlyGrid(monthly: MonthlyReturn[], shown: MonthlyReturn[] = monthly, added = false): (number | null)[][] {
  const totals = new Map(yearlyReturns(monthly, added).map((y) => [y.year, y.ret]));
  return [...new Set(shown.map((m) => m.year))].sort((a, b) => a - b).map((year) => {
    const cells: (number | null)[] = new Array(12).fill(null);
    for (const m of monthly) if (m.year === year) cells[m.month - 1] = m.ret;
    const whole = shown.every((m) => m.year !== year || cells[m.month - 1] !== null);
    return [...cells, whole ? totals.get(year) ?? null : null];
  });
}

/**
 * The first bar the averages count. A script waits for its first entry, so the
 * months before it are no real 0%: they count from the first full month after it.
 * A benchmark bought at that entry has its first full month there too.
 */
export function averagesFrom(dates: string[], i0: number, firstEntry: string | null | undefined): number {
  if (!firstEntry || firstEntry.slice(0, 10) <= dates[0].slice(0, 10)) return i0;
  const next = dates.findIndex((d) => d.slice(0, 7) > firstEntry.slice(0, 7));
  return next < 0 ? dates.length : Math.max(next, i0);
}

/** The average of each month over the years shown; the Year average counts only `full` rows. */
export function averageRow(grid: (number | null)[][], full: boolean[]): (number | null)[] {
  return Array.from({ length: grid[0]?.length ?? 13 }, (_, c) => {
    const cells = grid.filter((_row, r) => c < 12 || full[r]).map((row) => row[c]).filter((v): v is number => v !== null);
    return cells.length ? cells.reduce((sum, v) => sum + v, 0) / cells.length : null;
  });
}
