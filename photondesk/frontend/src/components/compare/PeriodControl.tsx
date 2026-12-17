// The statistics period of the workbench and the strategy drill-down:
// Full | IS | OOS | Custom | Years, the IS/OOS split date and the custom window.
// One control and one request helper for both views.

import { useCompareStore, getScope } from "@/stores/compareStore";
import type { RunResult } from "@/types/run";
import type { StatsPeriod } from "@/types/compare";
import { Segmented } from "./WorkbenchCharts";

export const PERIODS: StatsPeriod[] = ["full", "is", "oos", "custom", "year"];
export const PERIOD_LABEL: Record<StatsPeriod, string> = {
  full: "Full",
  is: "IS",
  oos: "OOS",
  custom: "Custom",
  year: "Years",
};

/** Default IS/OOS split: 70% of the way through the runs' dates. */
export function defaultSplitDate(results: RunResult[]): string | null {
  const dates = results.flatMap((r) => {
    const d = r.equity_series?.dates ?? [];
    return d.length ? [d[0].slice(0, 10), d[d.length - 1].slice(0, 10)] : [];
  });
  if (dates.length === 0) return null;
  dates.sort();
  const start = Date.parse(dates[0]);
  const end = Date.parse(dates[dates.length - 1]);
  if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) return null;
  return new Date(start + (end - start) * 0.7).toISOString().slice(0, 10);
}

/** The window shaded on the equity charts, labelled "OOS" or "Custom". */
export interface ChartShade {
  from: string;
  /** Null shades to the last date. */
  to: string | null;
  label: string;
}

export interface PeriodWindow {
  /** False while the window cannot be asked for yet (no split date, empty custom window). */
  ready: boolean;
  split_date: string | null;
  start: string | null;
  end: string | null;
  /** Shaded on the equity charts (the OOS part or the custom window). */
  shade: ChartShade | null;
}

/** The /api/stats window parameters for a period. Custom defaults to "from the split date". */
export function periodWindow(
  period: StatsPeriod,
  splitDate: string | null,
  customStart: string | null,
  customEnd: string | null,
): PeriodWindow {
  if (period === "is" || period === "oos") {
    const shade = splitDate ? { from: splitDate, to: null, label: "OOS" } : null;
    return { ready: !!splitDate, split_date: splitDate, start: null, end: null, shade };
  }
  if (period === "custom") {
    const start = customStart ?? (customEnd ? null : splitDate);
    const end = customEnd;
    const ready = !!(start || end) && !(start && end && start > end);
    const shade = ready && start ? { from: start, to: end, label: "Custom" } : null;
    return { ready, split_date: null, start, end, shade };
  }
  return { ready: true, split_date: null, start: null, end: null, shade: null };
}

const dateInput = "rounded border border-slate-700 bg-slate-900 px-1 py-0 text-mini text-slate-200 [color-scheme:dark]";

interface Props {
  scope: string;
  /** The effective split date (the scope's, or the default one). */
  splitDate: string | null;
}

export default function PeriodControl({ scope, splitDate }: Props) {
  const period = useCompareStore((s) => s.period);
  const customStart = useCompareStore((s) => getScope(s, scope).customStart ?? null);
  const customEnd = useCompareStore((s) => getScope(s, scope).customEnd ?? null);
  const store = useCompareStore.getState;
  const win = periodWindow(period, splitDate, customStart, customEnd);
  return (
    <>
      <span className="text-micro uppercase tracking-wider text-slate-500">Period</span>
      <Segmented
        ariaLabel="Statistics period"
        options={PERIODS}
        value={period}
        onChange={(p) => store().setPeriod(p)}
        label={(p) => PERIOD_LABEL[p]}
      />
      {(period === "is" || period === "oos") && (
        <label className="inline-flex items-center gap-1 text-mini text-slate-400">
          split
          <input
            type="date"
            aria-label="IS/OOS split date"
            value={splitDate ?? ""}
            onChange={(e) => store().setSplitDate(scope, e.target.value || null)}
            className={dateInput}
          />
        </label>
      )}
      {period === "custom" && (
        <span className="inline-flex items-center gap-1 text-mini text-slate-400">
          <label className="inline-flex items-center gap-1">
            from
            <input
              type="date"
              aria-label="Custom period start"
              value={win.start ?? ""}
              onChange={(e) => store().setCustomRange(scope, e.target.value || null, customEnd)}
              className={dateInput}
            />
          </label>
          <label className="inline-flex items-center gap-1">
            to
            <input
              type="date"
              aria-label="Custom period end"
              value={customEnd ?? ""}
              onChange={(e) => store().setCustomRange(scope, win.start, e.target.value || null)}
              className={dateInput}
            />
          </label>
          {!win.ready && <span className="text-amber-400">pick a start or end date (start before end)</span>}
        </span>
      )}
    </>
  );
}
