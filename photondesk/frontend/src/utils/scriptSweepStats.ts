// Pure helpers for the Robustness and Alone views of RTS script jobs.

import type { ScriptJobRow, ScriptMetric, ScriptNumber } from "@/types/scriptSweep";
import type { TradeRecord } from "@/types/run";

/** Linear-interpolated percentile (q in 0..100) of finite values; null when empty. */
export function percentile(values: number[], q: number): number | null {
  const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (sorted.length === 0) return null;
  const pos = ((sorted.length - 1) * q) / 100;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

/** One metric of every completed row, skipping missing values. */
export function metricValues(rows: ScriptJobRow[], metric: ScriptMetric): number[] {
  return rows.flatMap((r) => {
    const v = r.status === "completed" ? r.metrics?.[metric] : null;
    return typeof v === "number" && Number.isFinite(v) ? [v] : [];
  });
}

/** The variant whose numbers all equal the written values, if the sweep ran it. */
export function writtenVariant(rows: ScriptJobRow[], written: Record<string, number> | undefined): ScriptJobRow | null {
  if (!written || Object.keys(written).length === 0) return null;
  return rows.find((r) => r.status === "completed"
    && Object.entries(r.numbers).every(([name, v]) => written[name] !== undefined && Math.abs(v - written[name]) < 1e-9)) ?? null;
}

export interface SweepTiles {
  variants: number;
  completed: number;
  failed: number;
  /** Share of completed variants with a positive net profit (0..1); null when none completed. */
  profitable: number | null;
  cagrMedian: number | null;
  cagrWorst5: number | null;
  /** The deepest drawdown among completed variants (largest magnitude). */
  worstMaxDD: number | null;
}

export function sweepTiles(rows: ScriptJobRow[]): SweepTiles {
  const completed = rows.filter((r) => r.status === "completed");
  const net = metricValues(rows, "NetProfit");
  const cagr = metricValues(rows, "CAGR");
  const dd = metricValues(rows, "MaxDD");
  return {
    variants: rows.length,
    completed: completed.length,
    failed: rows.length - completed.length,
    profitable: net.length ? net.filter((v) => v > 0).length / net.length : null,
    cagrMedian: percentile(cagr, 50),
    cagrWorst5: percentile(cagr, 5),
    worstMaxDD: dd.length ? dd.reduce((a, b) => (Math.abs(b) > Math.abs(a) ? b : a)) : null,
  };
}

/** Whole numbers stay whole in a random sweep: every integer within ±pct of the value (null when too many or none). */
export function integerChoices(value: number, pct: number, limit = 2001): number[] | null {
  if (!Number.isInteger(value)) return null;
  const delta = (Math.abs(value) * pct) / 100;
  const lo = Math.ceil(value - delta);
  const hi = Math.floor(value + delta);
  if (hi < lo || hi - lo + 1 > limit) return null;
  return Array.from({ length: hi - lo + 1 }, (_, i) => lo + i);
}

/** The even steps the backend runs (prepare_sweep, mode "pct"): a whole number gets whole steps, each once. */
export function evenSteps(value: number, pct: number, n: number): number[] {
  const delta = (Math.abs(value) * pct) / 100;
  const steps = n === 1 ? [value] : Array.from({ length: n }, (_, i) => value - delta + (2 * delta * i) / (n - 1));
  return Number.isInteger(value) ? [...new Set(steps.map((v) => Math.floor(v + 0.5)))] : steps;
}

/** Where a value sits on an axis of equal cells, one per sorted tick: between two ticks when it was not tried. */
export function axisPosition(ticks: number[], value: number): number {
  const after = ticks.findIndex((tick) => tick >= value);
  if (after < 0) return ticks.length;
  if (ticks[after] === value) return after;
  return after === 0 ? -1 : after - 1 + (value - ticks[after - 1]) / (ticks[after] - ticks[after - 1]);
}

/** "trendlong.quantity@17:15" → { label: "TrendLong · Quantity", where: "line 17" } with the item as written. */
export function numberLabel(n: Pick<ScriptNumber, "name" | "line">): { label: string; where: string } {
  const at = n.name.lastIndexOf("@");
  const path = at > 0 ? n.name.slice(0, at) : n.name;
  const parts = path.split(".");
  return { label: parts.join(" · "), where: `line ${n.line}` };
}

/** Percent change of a value from the written one (0 when the written value is 0 and they match). */
export function pctFromWritten(value: number, written: number): number {
  if (written === 0) return value === 0 ? 0 : value > 0 ? 100 : -100;
  return ((value - written) / Math.abs(written)) * 100;
}

export interface UnitTradeStats {
  trades: number;
  netProfit: number;
  winRate: number | null;
}

export function tradeStats(trades: Pick<TradeRecord, "pnl">[]): UnitTradeStats {
  const wins = trades.filter((t) => t.pnl > 0).length;
  return {
    trades: trades.length,
    netProfit: trades.reduce((s, t) => s + (Number.isFinite(t.pnl) ? t.pnl : 0), 0),
    winRate: trades.length ? wins / trades.length : null,
  };
}

/** Reasons with their counts, most common first. */
export function reasonCounts(rows: { reason: string }[]): { reason: string; count: number }[] {
  const counts = new Map<string, number>();
  for (const r of rows) counts.set(r.reason, (counts.get(r.reason) ?? 0) + 1);
  return [...counts].map(([reason, count]) => ({ reason, count })).sort((a, b) => b.count - a.count || a.reason.localeCompare(b.reason));
}
