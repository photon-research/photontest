// The numbers behind "Closed-trade P&L by symbol" and "Closed-trade returns".

import type { TradeRecord } from "@/types/run";
import { tradeInWindow, type ResultWindow } from "@/utils/resultPeriod";
import { binDigits, returnBins } from "@/utils/returns";
import type { StrategyStatsRow } from "@/utils/strategyStats";

/** A trade of the real account: tracker trades are diagnostics beside it. */
export function isAccountTrade(t: TradeRecord): boolean {
  return !t.is_tracker && !t.tracker && t.account_participating !== false;
}

/** The account's trades that closed in the period. Each partial exit is its own trade. */
export function accountTrades(trades: TradeRecord[] | null, win: ResultWindow | null): TradeRecord[] {
  return (trades ?? []).filter((t) => isAccountTrade(t) && tradeInWindow(t, win));
}

const TAIL = 10;

/** Symbols by P&L, best first, and the ones to draw: all, or the 10 best and 10 worst. */
export function symbolExtremes<T extends StrategyStatsRow>(rows: T[]): { ranked: T[]; shown: T[] } {
  const ranked = [...rows].sort((a, b) => b.totalPnl - a.totalPnl);
  const shown = ranked.length > 2 * TAIL ? [...ranked.slice(0, TAIL), ...ranked.slice(-TAIL)] : ranked;
  return { ranked, shown };
}

export interface TradeReturnBin {
  label: string;
  /** Percent, as `returnBins` gives them. */
  center: number;
  width: number;
  count: number;
  side: "win" | "loss" | "mixed";
}

export interface TradeReturnStats {
  bins: TradeReturnBin[];
  /** Trades with a saved return; the numbers below are fractions over these. */
  count: number;
  leftOut: number;
  average: number;
  median: number;
  best: number;
  worst: number;
}

export function tradeReturns(trades: TradeRecord[]): TradeReturnStats {
  // Sorted once: the sort inside returnBins then only walks over it.
  const sorted = trades.map((t) => t.pnl_pct).filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  const n = sorted.length;
  const worst = sorted[0];
  const best = sorted[n - 1];
  let next = 0;
  const bins = returnBins(sorted, 40).map(({ label, center, width, count }): TradeReturnBin => {
    // Bins follow the sorted returns, so each one holds the next `count` of them.
    const lowest = sorted[next];
    next += count;
    const highest = sorted[next - 1];
    const edge = width * 1e-6; // an edge on 0 can land a rounding error beside it
    const lo = center - width / 2;
    const hi = center + width / 2;
    // The end bars also count the returns beyond them, so the trades inside must agree with the place.
    const side = lo > -edge && lowest > 0 ? "win" : hi < edge && highest < 0 ? "loss" : "mixed";
    const [from, to] = label.split(" to ");
    const text = (v: number) => `${(v * 100).toFixed(binDigits(width))}%`;
    const below = count > 0 && lowest * 100 < lo - edge;
    const above = count > 0 && highest * 100 > hi + edge;
    return { label: `${below ? text(lowest) : from} to ${above ? text(highest) : to}`, center, width, count, side };
  });
  return {
    bins,
    count: n,
    leftOut: trades.length - n,
    average: sorted.reduce((s, v) => s + v, 0) / n,
    median: (sorted[Math.floor((n - 1) / 2)] + sorted[Math.floor(n / 2)]) / 2,
    best,
    worst,
  };
}
