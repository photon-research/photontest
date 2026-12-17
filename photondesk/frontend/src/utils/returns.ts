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
  if (max <= min) {
    min = sorted[0];
    max = sorted[sorted.length - 1];
  }
  if (max <= min) {
    min -= 0.0005;
    max += 0.0005;
  }
  const width = (max - min) / numBins;
  const counts = new Array(numBins).fill(0);
  for (const r of finite) {
    const idx = Math.min(numBins - 1, Math.max(0, Math.floor((r - min) / width)));
    counts[idx]++;
  }
  const digits = Math.min(4, Math.max(1, Math.ceil(-Math.log10(width * 100)) + 1));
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
 * window's return, `values[i1] / opening - 1`.
 */
export function windowMonthlyReturns(
  dates: string[],
  values: number[],
  i0: number,
  i1: number,
  opening: number,
): MonthlyReturn[] {
  const out: MonthlyReturn[] = [];
  let previous = opening;
  for (let i = i0; i <= i1; i += 1) {
    const year = Number(dates[i].slice(0, 4));
    const month = Number(dates[i].slice(5, 7));
    const nextSame = i < i1 && dates[i + 1].slice(0, 7) === dates[i].slice(0, 7);
    if (nextSame) continue;
    if (previous) out.push({ year, month, ret: values[i] / previous - 1 });
    previous = values[i];
  }
  return out;
}
