// The view picker's views (G4): Portfolio → Long / Short / StatsGroup → Strategy,
// read from the engine's P&L breakdown (W4-A `pnl_attribution`). Parts plus the
// account residual equal the portfolio on every bar: strategies + residual, and
// long + short + residual. StatsGroups may overlap and are not a partition.

import type { PnlAttribution } from "@/types/compare";
import { day, type ResultWindow } from "@/utils/resultPeriod";

export type BreakdownLevel = "portfolio" | "side" | "group" | "strategy" | "residual";

export interface BreakdownView {
  level: BreakdownLevel;
  /** "long" / "short", the group or strategy name; empty for Portfolio and the residual. */
  name: string;
}

export const PORTFOLIO_VIEW: BreakdownView = { level: "portfolio", name: "" };

export function viewLabel(v: BreakdownView): string {
  if (v.level === "portfolio") return "Portfolio";
  if (v.level === "residual") return "Account residual";
  if (v.level === "side") return v.name === "long" ? "Long" : v.name === "short" ? "Short" : v.name;
  return v.name;
}

/** The view as a link value: "long", "short", "group:X", "strategy:X"; null for Portfolio. */
export function viewToUrl(v: BreakdownView): string | null {
  if (v.level === "portfolio") return null;
  if (v.level === "side") return v.name;
  if (v.level === "residual") return "residual";
  return `${v.level}:${v.name}`;
}

export function viewFromUrl(value: string | null | undefined): BreakdownView {
  if (!value) return PORTFOLIO_VIEW;
  if (value === "long" || value === "short") return { level: "side", name: value };
  if (value === "residual") return { level: "residual", name: "" };
  const m = /^(group|strategy):(.+)$/.exec(value);
  return m ? { level: m[1] as "group" | "strategy", name: m[2] } : PORTFOLIO_VIEW;
}

export const sameView = (a: BreakdownView, b: BreakdownView) => a.level === b.level && a.name === b.name;

/** Per-bar P&L and cumulated contribution (fraction) of a view; null when the run has no such view. */
export function viewSeries(a: PnlAttribution, v: BreakdownView): { pnl: number[]; contribution: number[] | null } | null {
  const c = a.contributions;
  switch (v.level) {
    case "portfolio": return { pnl: a.portfolio_pnl, contribution: c?.portfolio ?? null };
    case "residual": return { pnl: a.account_residual, contribution: c?.account_residual ?? null };
    case "side": return a.by_side[v.name] ? { pnl: a.by_side[v.name], contribution: c?.by_side[v.name] ?? null } : null;
    case "group": return a.by_stats_group[v.name] ? { pnl: a.by_stats_group[v.name], contribution: c?.by_stats_group[v.name] ?? null } : null;
    case "strategy": return a.by_strategy[v.name] ? { pnl: a.by_strategy[v.name], contribution: c?.by_strategy[v.name] ?? null } : null;
  }
}

/** Every view of the run, in breadcrumb order. */
export function allViews(a: PnlAttribution): BreakdownView[] {
  return [
    PORTFOLIO_VIEW,
    ...Object.keys(a.by_side).map((name) => ({ level: "side" as const, name })),
    ...Object.keys(a.by_stats_group).map((name) => ({ level: "group" as const, name })),
    ...Object.keys(a.by_strategy).map((name) => ({ level: "strategy" as const, name })),
    { level: "residual", name: "" },
  ];
}

/** Bar indices of the breakdown inside the window (by index when it has the run's bars, else by day). */
export function breakdownRange(a: PnlAttribution, runDates: string[], win: ResultWindow): [number, number] | null {
  if (a.dates.length === runDates.length) return [win.i0, win.i1];
  let i0 = 0;
  while (i0 < a.dates.length && day(a.dates[i0]) < win.start) i0 += 1;
  let i1 = a.dates.length - 1;
  while (i1 >= 0 && day(a.dates[i1]) > win.end) i1 -= 1;
  return i0 > i1 ? null : [i0, i1];
}

export interface BreakdownRow {
  view: BreakdownView;
  /** P&L over the window, in money. */
  pnl: number;
  /** Contribution over the window: cumulated daily P&L / prior equity (fraction). */
  contribution: number | null;
}

export function breakdownRows(a: PnlAttribution, range: [number, number]): BreakdownRow[] {
  const [i0, i1] = range;
  return allViews(a).map((view) => {
    const s = viewSeries(a, view)!;
    let pnl = 0;
    for (let i = i0; i <= i1; i += 1) pnl += s.pnl[i];
    const c = s.contribution;
    return { view, pnl, contribution: c ? c[i1] - (i0 > 0 ? c[i0 - 1] : 0) : null };
  });
}
