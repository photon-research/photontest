// One period for every results tab (G3): All, the last 3 years, the last year,
// this year so far, or a custom date range (dragged on the equity chart).
//
// The window rule is the backend's (`services/run_stats.py`), so a tab's own
// numbers and the period statistics from POST /api/stats describe the same bars:
// - bars with start <= day <= end (date part, inclusive);
// - the equity before the first bar is the opening value: the previous bar's
//   equity, or the run's initial capital for a window that starts at bar 0;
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

/** Days between two YYYY-MM-DD dates. */
export function daysBetween(a: string, b: string): number {
  return Math.round((toUtc(b).getTime() - toUtc(a).getTime()) / 86_400_000);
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
  /** Equity before the first bar: the previous bar's, or the initial capital. */
  opening: number;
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
  initialCapital?: number | null,
): ResultWindow | null {
  const dates = series?.dates ?? [];
  const key = series ? primaryCurveKey(series.curves) : null;
  if (dates.length === 0 || key === null) return null;
  // Only benchmark curves can miss values; the account curve never does.
  const curve = series!.curves[key] as number[];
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
  const opening = i0 > 0
    ? curve[i0 - 1]
    : typeof initialCapital === "number" && Number.isFinite(initialCapital) && initialCapital > 0
      ? initialCapital
      : curve[0];
  return {
    period: used,
    label: periodLabel(used),
    i0,
    i1,
    start: day(dates[i0]),
    end: day(dates[i1]),
    opening,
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

/**
 * The curve of a window: the bars inside it, rebased so the opening value is
 * 100 when `rebase` is set. The opening value of other curves is their own
 * previous bar (or their first value at bar 0). A missing value stays missing.
 */
export function windowValues(values: readonly (number | null)[], win: ResultWindow, opening?: number | null): (number | null)[] {
  return values.slice(win.i0, win.i1 + 1).map((v) => (v === null ? null : v * (opening ? 100 / opening : 1)));
}

/** Drawdown percent per bar inside the window, the peak starting at the opening
 *  value (at the first value when the opening one is missing). */
export function windowDrawdown(values: readonly (number | null)[], win: ResultWindow, opening: number | null): (number | null)[] {
  const out: (number | null)[] = [];
  let peak = opening;
  for (let i = win.i0; i <= win.i1; i += 1) {
    const value = values[i];
    if (value === null) {
      out.push(null);
      continue;
    }
    peak = peak === null ? value : Math.max(peak, value);
    out.push(peak > 0 ? ((value - peak) / peak) * 100 : 0);
  }
  return out;
}

/** Opening value of any curve for a window (previous bar, else its first value); null when missing. */
export function curveOpening(values: readonly (number | null)[], win: ResultWindow, primary: boolean): number | null {
  if (primary) return win.opening;
  return win.i0 > 0 ? values[win.i0 - 1] : values[0];
}
