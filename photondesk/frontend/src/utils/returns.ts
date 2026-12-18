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

/** Annualization basis persisted with a run's executed timing contract. */
export function barsPerYear(timing: {
  is_intraday?: boolean;
  bars_per_session?: number;
  trading_days_per_year?: number;
}): number {
  const days = timing.trading_days_per_year;
  const barsPerSession = timing.bars_per_session;
  if (timing.is_intraday && Number.isFinite(days) && days! > 0 && Number.isFinite(barsPerSession) && barsPerSession! > 0) {
    return days! * barsPerSession!;
  }
  return Number.isFinite(days) && days! > 0 ? days! : 252;
}

/** Percentage change series from equity values. */
export function dailyReturns(equity: number[]): number[] {
  if (equity.length < 2) return [];
  const rets: number[] = [];
  for (let i = 1; i < equity.length; i++) {
    rets.push(equity[i] / equity[i - 1] - 1);
  }
  return rets;
}

/** Aggregate daily equity into monthly returns. */
export function monthlyReturns(dates: string[], equity: number[]): MonthlyReturn[] {
  if (dates.length < 2 || equity.length < 2) return [];
  const buckets: { year: number; month: number; firstVal: number; lastVal: number }[] = [];
  let current: (typeof buckets)[0] | null = null;

  for (let i = 0; i < dates.length; i++) {
    const d = new Date(dates[i]);
    const y = d.getUTCFullYear();
    const m = d.getUTCMonth() + 1;
    if (!current || current.year !== y || current.month !== m) {
      if (current) buckets.push(current);
      current = { year: y, month: m, firstVal: equity[i], lastVal: equity[i] };
    } else {
      current.lastVal = equity[i];
    }
  }
  if (current) buckets.push(current);

  // Monthly return = lastVal of this month / lastVal of previous month - 1
  // For the first month, use firstVal of that month as the base
  const result: MonthlyReturn[] = [];
  for (let i = 0; i < buckets.length; i++) {
    const base = i === 0 ? buckets[i].firstVal : buckets[i - 1].lastVal;
    if (base === 0) continue;
    result.push({
      year: buckets[i].year,
      month: buckets[i].month,
      ret: buckets[i].lastVal / base - 1,
    });
  }
  return result;
}

/**
 * Compound monthly returns into a per-year total (X18). The yearly total is the
 * geometric chain of that year's monthly returns — `Π(1 + r) - 1` — so it lines
 * up with the monthly heatmap row it summarizes. Output is ordered by year.
 */
export function yearlyReturns(monthly: MonthlyReturn[]): YearlyReturn[] {
  if (monthly.length === 0) return [];
  const byYear = new Map<number, number>();
  for (const m of monthly) {
    const growth = byYear.get(m.year) ?? 1;
    byYear.set(m.year, growth * (1 + m.ret));
  }
  return [...byYear.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([year, growth]) => ({ year, ret: growth - 1 }));
}

/** Rolling mean with leading nulls for incomplete windows. */
export function rollingMean(values: number[], window: number): (number | null)[] {
  const result: (number | null)[] = [];
  for (let i = 0; i < values.length; i++) {
    if (i < window - 1) {
      result.push(null);
    } else {
      let sum = 0;
      for (let j = i - window + 1; j <= i; j++) sum += values[j];
      result.push(sum / window);
    }
  }
  return result;
}

/** Rolling standard deviation with leading nulls. */
export function rollingStdDev(values: number[], window: number): (number | null)[] {
  const means = rollingMean(values, window);
  const result: (number | null)[] = [];
  for (let i = 0; i < values.length; i++) {
    const m = means[i];
    if (m === null) {
      result.push(null);
    } else {
      let sumSq = 0;
      for (let j = i - window + 1; j <= i; j++) {
        sumSq += (values[j] - m) ** 2;
      }
      result.push(Math.sqrt(sumSq / window));
    }
  }
  return result;
}

/** Rolling annualized Sharpe ratio. Returns null for incomplete windows and zero-std. */
export function rollingSharpe(
  returns: number[],
  window: number,
  annFactor: number = Math.sqrt(252),
): (number | null)[] {
  const means = rollingMean(returns, window);
  const stds = rollingStdDev(returns, window);
  return means.map((m, i) => {
    const s = stds[i];
    if (m === null || s === null || s === 0) return null;
    return (m / s) * annFactor;
  });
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
      label: `${lo.toFixed(digits)}% to ${hi.toFixed(digits)}%`,
      center: lo + (width * 100) / 2,
      width: width * 100,
      count,
    };
  });
}

/**
 * Monthly returns of the bars `[i0, i1]` (G3 window): each month's last value
 * over the previous month's last value, the first month measured from
 * `opening` (the equity before the window). Compounding every month gives the
 * window's return, `values[i1] / opening - 1`. A month with a missing value, or
 * without a value before it, is left out.
 */
export function windowMonthlyReturns(
  dates: string[],
  values: readonly (number | null)[],
  i0: number,
  i1: number,
  opening: number | null,
): MonthlyReturn[] {
  const out: MonthlyReturn[] = [];
  let previous = opening;
  let whole = true;
  for (let i = i0; i <= i1; i += 1) {
    const value = values[i];
    if (value === null) whole = false;
    const year = Number(dates[i].slice(0, 4));
    const month = Number(dates[i].slice(5, 7));
    const nextSame = i < i1 && dates[i + 1].slice(0, 7) === dates[i].slice(0, 7);
    if (nextSame) continue;
    if (previous && whole && value !== null) out.push({ year, month, ret: value / previous - 1 });
    previous = value;
    whole = true;
  }
  return out;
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
export function monthlyGrid(monthly: MonthlyReturn[], shown: MonthlyReturn[] = monthly): (number | null)[][] {
  const totals = new Map(yearlyReturns(monthly).map((y) => [y.year, y.ret]));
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

/**
 * Whether a script Test's equity moved by money that was no profit: a deposit or
 * a withdrawal. Its accounting keeps each bar's profit without them, so start
 * equity plus profits falls out of step with the equity curve (beyond rounding).
 */
export function hasCashFlows(
  equity: number[],
  accounting: { realtest_start_equity?: number; realtest_period_profit?: (number | null)[] } | null | undefined,
): boolean {
  const start = accounting?.realtest_start_equity;
  const profits = accounting?.realtest_period_profit;
  if (typeof start !== "number" || !profits || profits.length !== equity.length) return false;
  const tolerance = Math.max(0.01, Math.abs(start) * 1e-7);
  let expected = start;
  return equity.some((value, i) => {
    expected += profits[i] ?? 0;
    return Math.abs(value - expected) > tolerance;
  });
}
