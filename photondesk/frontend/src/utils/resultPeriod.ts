// One period for every results tab (G3): All, the last 3 years, the last year,
// this year so far, or a custom date range (dragged on the equity chart).
//
// The window rule is the backend's (`services/run_stats.py`), so a tab's own
// numbers and the period statistics from POST /api/stats describe the same bars:
// - bars with start <= day <= end (date part, inclusive);
// - a trade belongs to the window when it exits inside it.

import type { EquitySeries, TradeRecord } from "@/types/run";

export type PresetPeriod = "all" | "3y" | "1y" | "ytd";
export const PRESET_PERIODS: readonly PresetPeriod[] = ["all", "3y", "1y", "ytd"];

export type ResultPeriod =
  | { kind: PresetPeriod }
  | { kind: "custom"; start: string; end: string };

export const ALL_PERIOD: ResultPeriod = { kind: "all" };

const PRESET_LABELS: Record<PresetPeriod, string> = { all: "All", "3y": "3Y", "1y": "1Y", ytd: "YTD" };

export const day = (value: string): string => String(value).slice(0, 10);

function toUtc(d: string): Date {
  return new Date(Date.UTC(Number(d.slice(0, 4)), Number(d.slice(5, 7)) - 1, Number(d.slice(8, 10))));
}

const fmt = (d: Date): string => d.toISOString().slice(0, 10);

/** `d` shifted by whole years (29 Feb lands on 28 Feb) and then by `days`. */
export function shiftDay(d: string, years: number, days = 0): string {
  const y = Number(d.slice(0, 4)) + years;
  const m = Number(d.slice(5, 7)) - 1;
  const lastOfMonth = new Date(Date.UTC(y, m + 1, 0)).getUTCDate();
  const shifted = new Date(Date.UTC(y, m, Math.min(Number(d.slice(8, 10)), lastOfMonth)));
  shifted.setUTCDate(shifted.getUTCDate() + days);
  return fmt(shifted);
}

/** The first day of a preset, from the run's last bar (null for All). */
export function presetStart(kind: PresetPeriod, lastDay: string): string | null {
  if (kind === "3y") return shiftDay(lastDay, -3, 1);
  if (kind === "1y") return shiftDay(lastDay, -1, 1);
  if (kind === "ytd") return `${lastDay.slice(0, 4)}-01-01`;
  return null;
}

/** A preset is offered only when it starts after the run's first bar (else it is All). */
export function presetAvailable(kind: PresetPeriod, dates: string[]): boolean {
  if (kind === "all") return true;
  if (dates.length === 0) return false;
  const start = presetStart(kind, day(dates[dates.length - 1]));
  return start !== null && start > day(dates[0]);
}

/** Inclusive bar index range for `[start, end]`, or null when no bar falls inside. */
export function windowIndices(dates: string[], start: string | null, end: string | null): [number, number] | null {
  let i0 = 0;
  if (start) while (i0 < dates.length && day(dates[i0]) < start) i0 += 1;
  let i1 = dates.length - 1;
  if (end) while (i1 >= 0 && day(dates[i1]) > end) i1 -= 1;
  return i0 > i1 ? null : [i0, i1];
}

/** A period resolved against one run's bars. */
export interface ResultWindow {
  period: ResultPeriod;
  /** Short name: "All", "3Y", "1Y", "YTD" or "2021-01-04 → 2022-06-30". */
  label: string;
  /** First and last bar inside the window (inclusive indices into the dates). */
  i0: number;
  i1: number;
  /** Day of the first and last bar inside the window. */
  start: string;
  end: string;
  /** Whether the window is the whole run (stored metrics apply as they are). */
  full: boolean;
  /** The window for POST /api/stats ("custom"), null for the whole run. */
  request: { start: string; end: string } | null;
}

export function periodLabel(period: ResultPeriod): string {
  return period.kind === "custom" ? `${period.start} → ${period.end}` : PRESET_LABELS[period.kind];
}

/** The account curve the metrics use: "Combined" or "Portfolio", else the first own curve. */
export function primaryCurveKey(curves: Record<string, unknown>): string | null {
  for (const key of ["Combined", "Portfolio"]) if (key in curves) return key;
  const own = Object.keys(curves).find((k) => !/^(benchmark|strategy:)/i.test(k));
  return own ?? Object.keys(curves)[0] ?? null;
}

/**
 * Resolve a period against a run's equity series. A period with no bar inside
 * the run (a link to another run's range) falls back to the whole run.
 */
export function resolveWindow(
  period: ResultPeriod,
  series: EquitySeries | null | undefined,
): ResultWindow | null {
  const dates = series?.dates ?? [];
  const key = series ? primaryCurveKey(series.curves) : null;
  if (dates.length === 0 || key === null) return null;
  const last = day(dates[dates.length - 1]);
  let start: string | null = null;
  let end: string | null = null;
  if (period.kind === "custom") {
    start = period.start;
    end = period.end;
  } else if (period.kind !== "all" && presetAvailable(period.kind, dates)) {
    start = presetStart(period.kind, last);
  }
  const range = start || end ? windowIndices(dates, start, end) : null;
  const [i0, i1] = range ?? [0, dates.length - 1];
  const used: ResultPeriod = range ? period : ALL_PERIOD;
  const full = i0 === 0 && i1 === dates.length - 1;
  return {
    period: used,
    label: periodLabel(used),
    i0,
    i1,
    start: day(dates[i0]),
    end: day(dates[i1]),
    full,
    // Even a range covering every bar is asked for, so its stats come from the
    // same recomputation as any other window.
    request: used.kind === "all" ? null : { start: start ?? day(dates[0]), end: end ?? last },
  };
}

/** Bar index a trade exits on, as the backend reads it (index fields only). */
export function tradeExitIndex(trade: TradeRecord): number | null {
  const t = trade as unknown as Record<string, unknown>;
  for (const key of ["exit_date_idx", "exit_bar_idx", "exit_date"]) {
    const v = t[key];
    if (typeof v === "number" && Number.isFinite(v)) return Math.trunc(v);
  }
  return null;
}

/** A trade belongs to the window when it exits inside it (undated trades always do). */
export function tradeInWindow(trade: TradeRecord, win: ResultWindow | null): boolean {
  if (!win || win.full) return true;
  const idx = tradeExitIndex(trade);
  return idx === null || (idx >= win.i0 && idx <= win.i1);
}

/** The period as a link value: "3y", "1y", "ytd", "2021-01-04..2022-06-30"; null for All. */
export function periodToUrl(period: ResultPeriod): string | null {
  if (period.kind === "all") return null;
  return period.kind === "custom" ? `${period.start}..${period.end}` : period.kind;
}

const DAY = /^\d{4}-\d{2}-\d{2}$/;

export function periodFromUrl(value: string | null | undefined): ResultPeriod {
  const v = value?.trim().toLowerCase();
  if (!v) return ALL_PERIOD;
  if ((PRESET_PERIODS as readonly string[]).includes(v)) return { kind: v as PresetPeriod };
  const [start, end] = v.split("..");
  if (start && end && DAY.test(start) && DAY.test(end) && start <= end) return { kind: "custom", start, end };
  return ALL_PERIOD;
}

export function samePeriod(a: ResultPeriod, b: ResultPeriod): boolean {
  return periodToUrl(a) === periodToUrl(b);
}
