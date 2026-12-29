// Rolling statistics for the moving windows of Periods and the Correlation view.
//
// Equity statistics work on daily closes (the last bar of each day), as the
// engine's metrics do for intraday runs. A rolling value at day t covers the
// calendar window (t - N months, t]: its opening value is the close of the
// last day on or before t - N months, and a day without a full window before
// it has no value. Definitions follow the engine:
// - Sharpe: mean / standard deviation (n - 1) of daily returns × √(days per year);
// - CAGR: (close_t / opening)^(365.25 / calendar days) - 1, in percent;
// - max drawdown: the deepest fall below the running peak (opening included), in percent;
// - trade expectancy: mean of P&L / capital used (|quantity| × entry price ×
//   point value), in percent; profit factor: gross profit / gross loss (∞
//   without a loss); win rate: trades with P&L > 0 / trades, in percent.

import { day } from "@/utils/resultPeriod";
import { depth, steps } from "@/utils/returns";
import type { TradeRecord } from "@/types/run";

export interface DailyCloses {
  days: string[];
  values: (number | null)[];
}

/** A saved session label (20250104 or "2025-01-04") as YYYY-MM-DD. */
function labelDay(label: number | string): string {
  const s = String(label);
  return /^\d{8}$/.test(s) ? `${s.slice(0, 4)}-${s.slice(4, 6)}-${s.slice(6, 8)}` : day(s);
}

/**
 * The last value of each trading day. Intraday runs group bars by the session
 * labels the engine saved (its daily metrics use the same sessions, so a session
 * that starts the evening before stays one day); without labels, by calendar date.
 */
export function dailyCloses(dates: string[], values: (number | null)[], sessionLabels?: (number | string)[] | null): DailyCloses {
  const labels = sessionLabels && sessionLabels.length === dates.length ? sessionLabels : null;
  const days: string[] = [];
  const out: (number | null)[] = [];
  for (let i = 0; i < dates.length; i += 1) {
    const d = labels ? labelDay(labels[i]) : day(dates[i]);
    if (days.length > 0 && days[days.length - 1] === d) out[out.length - 1] = values[i];
    else {
      days.push(d);
      out.push(values[i]);
    }
  }
  return { days, values: out };
}

/** `d` moved by whole months (the 31st lands on the month's last day). */
export function shiftMonths(d: string, months: number): string {
  const y = Number(d.slice(0, 4));
  const m = Number(d.slice(5, 7)) - 1 + months;
  const year = y + Math.floor(m / 12);
  const month = ((m % 12) + 12) % 12;
  const last = new Date(Date.UTC(year, month + 1, 0)).getUTCDate();
  const dd = Math.min(Number(d.slice(8, 10)), last);
  return `${year}-${String(month + 1).padStart(2, "0")}-${String(dd).padStart(2, "0")}`;
}

/** For each day, the index of its window's opening day, or -1 without a full window. */
export function windowAnchors(days: string[], months: number): number[] {
  const out: number[] = [];
  let a = 0;
  for (let t = 0; t < days.length; t += 1) {
    const cutoff = shiftMonths(days[t], -months);
    if (days[0] > cutoff) {
      out.push(-1);
      continue;
    }
    while (a + 1 < t && days[a + 1] <= cutoff) a += 1;
    out.push(a);
  }
  return out;
}

export interface RollingEquity {
  days: string[];
  sharpe: (number | null)[];
  cagr: (number | null)[];
  maxDD: (number | null)[];
}

/** `closes`: the daily closes of a growth of 100. */
export function rollingEquityStats(closes: DailyCloses, months: number, daysPerYear = 252, added = false): RollingEquity {
  const { days } = closes;
  const values = closes.values.map((v) => v ?? NaN);
  const returns = steps(closes.values, added);
  const anchors = windowAnchors(days, months);
  // Prefix sums of the daily returns (the first is 0).
  const sum = [0];
  const sq = [0];
  for (let i = 1; i < values.length; i += 1) {
    const r = returns[i] ?? 0;
    sum.push(sum[i - 1] + r);
    sq.push(sq[i - 1] + r * r);
  }
  const sharpe: (number | null)[] = [];
  const cagr: (number | null)[] = [];
  const maxDD: (number | null)[] = [];
  for (let t = 0; t < values.length; t += 1) {
    const a = anchors[t];
    if (a < 0 || a >= t) {
      sharpe.push(null);
      cagr.push(null);
      maxDD.push(null);
      continue;
    }
    const n = t - a;
    const mean = (sum[t] - sum[a]) / n;
    const variance = n > 1 ? (sq[t] - sq[a] - n * mean * mean) / (n - 1) : 0;
    const sd = Math.sqrt(Math.max(variance, 0));
    sharpe.push(sd > 1e-12 ? (mean / sd) * Math.sqrt(daysPerYear) : null);
    const span = (Date.parse(days[t]) - Date.parse(days[a])) / 86_400_000;
    cagr.push(!(span > 0) ? null : added ? ((values[t] - values[a]) * 365.25) / span : values[a] > 0 ? (Math.pow(values[t] / values[a], 365.25 / span) - 1) * 100 : null);
    let peak = values[a];
    let worst = 0;
    for (let i = a + 1; i <= t; i += 1) {
      peak = Math.max(peak, values[i]);
      worst = Math.min(worst, depth(values[i], peak, added));
    }
    maxDD.push(worst);
  }
  return { days, sharpe, cagr, maxDD };
}

/** Rolling Pearson correlation of two aligned daily return series (index 0 has no return). */
export function rollingCorrelation(days: string[], left: (number | null)[], right: (number | null)[], months: number): (number | null)[] {
  const [a, b] = [left, right].map((returns) => returns.map((r) => r ?? 0));
  const anchors = windowAnchors(days, months);
  const sA = [0], sB = [0], sAA = [0], sBB = [0], sAB = [0];
  for (let i = 1; i < days.length; i += 1) {
    sA.push(sA[i - 1] + a[i]);
    sB.push(sB[i - 1] + b[i]);
    sAA.push(sAA[i - 1] + a[i] * a[i]);
    sBB.push(sBB[i - 1] + b[i] * b[i]);
    sAB.push(sAB[i - 1] + a[i] * b[i]);
  }
  return days.map((_, t) => {
    const s = anchors[t];
    if (s < 0 || t - s < 3) return null;
    const n = t - s;
    const ma = (sA[t] - sA[s]) / n;
    const mb = (sB[t] - sB[s]) / n;
    const cov = (sAB[t] - sAB[s]) / n - ma * mb;
    const va = (sAA[t] - sAA[s]) / n - ma * ma;
    const vb = (sBB[t] - sBB[s]) / n - mb * mb;
    const den = Math.sqrt(Math.max(va, 0) * Math.max(vb, 0));
    return den > 1e-15 ? Math.max(-1, Math.min(1, cov / den)) : null;
  });
}

/** P&L as a percent of the capital a trade used (the engine's Expectancy unit), or null. */
export function tradePct(t: TradeRecord): number | null {
  const raw = t as unknown as Record<string, unknown>;
  const qty = typeof t.quantity === "number" ? t.quantity : typeof raw.shares === "number" ? Math.abs(raw.shares as number) : null;
  const pv = typeof raw.point_value === "number" && raw.point_value ? (raw.point_value as number) : 1;
  if (qty === null || !Number.isFinite(t.entry_price)) return null;
  const used = typeof raw.entry_value === "number" ? raw.entry_value : Math.abs(qty) * t.entry_price * pv;  // converted: in the account's money
  return used > 0 ? (t.pnl / used) * 100 : null;
}

export interface RollingTrades {
  /** Exit date of the newest trade in each window. */
  x: string[];
  expectancy: (number | null)[];
  profitFactor: (number | null)[];
  winRate: number[];
}

/** Statistics of the last `n` trades, at each trade from the n-th on (trades in exit order). */
export function rollingTradeStats(trades: TradeRecord[], exitDays: string[], n: number): RollingTrades {
  const out: RollingTrades = { x: [], expectancy: [], profitFactor: [], winRate: [] };
  for (let k = n - 1; k < trades.length; k += 1) {
    let pctSum = 0, pctN = 0, gp = 0, gl = 0, wins = 0;
    for (let i = k - n + 1; i <= k; i += 1) {
      const t = trades[i];
      const pct = tradePct(t);
      if (pct !== null) {
        pctSum += pct;
        pctN += 1;
      }
      if (t.pnl > 0) {
        gp += t.pnl;
        wins += 1;
      } else if (t.pnl < 0) gl -= t.pnl;
    }
    out.x.push(exitDays[k]);
    out.expectancy.push(pctN ? pctSum / pctN : null);
    out.profitFactor.push(gl > 0 ? gp / gl : gp > 0 ? Infinity : null);
    out.winRate.push((wins / n) * 100);
  }
  return out;
}

