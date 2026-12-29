// G3: the one period control of the results view. Chips for All / 3Y / 1Y / YTD
// and the custom range a drag on the equity chart picked; every tab follows it.

import type { ReactNode } from "react";
import { X } from "lucide-react";
import { day, PRESET_PERIODS, presetAvailable, type PresetPeriod, type ResultPeriod, type ResultWindow } from "@/utils/resultPeriod";

const LABELS: Record<PresetPeriod, string> = { all: "All", "3y": "3Y", "1y": "1Y", ytd: "YTD" };
const TITLES: Record<PresetPeriod, string> = {
  all: "The whole run",
  "3y": "The last 3 years of the run",
  "1y": "The last year of the run",
  ytd: "From 1 January of the run's last year",
};

interface Props {
  period: ResultPeriod;
  /** The period resolved against the run (its first and last bar). */
  window: ResultWindow | null;
  dates: string[];
  /** The first day nobody had seen when the script was frozen. */
  unseenFrom?: string;
  /** The last day on which a symbol of the run is simulated history. */
  simulatedUntil?: string;
  onChange: (period: ResultPeriod) => void;
  /** More controls on the same row. */
  children?: ReactNode;
}

export default function PeriodBar({ period, window: win, dates, unseenFrom, simulatedUntil, onChange, children }: Props) {
  const custom = period.kind === "custom";
  const last = day(dates[dates.length - 1] ?? "");
  const realFrom = simulatedUntil && day(dates[0] ?? "") <= simulatedUntil ? dates.map(day).find((d) => d > simulatedUntil) : undefined;
  return (
    <div className="flex flex-wrap items-center gap-2" data-testid="period-bar">
      <div role="radiogroup" aria-label="Results period" className="inline-flex rounded border border-slate-700 overflow-hidden">
        {PRESET_PERIODS.map((kind) => {
          const available = presetAvailable(kind, dates);
          const active = period.kind === kind;
          return (
            <button
              key={kind}
              type="button"
              role="radio"
              aria-checked={active}
              disabled={!available}
              data-period={kind}
              title={available ? TITLES[kind] : `${TITLES[kind]}: the run is not longer than that`}
              onClick={() => onChange({ kind })}
              className={`px-2 py-0.5 pointer-coarse:min-h-[40px] pointer-coarse:min-w-[40px] text-mini font-medium border-r border-slate-700 last:border-r-0 ${
                active
                  ? "bg-indigo-600 text-white"
                  : available
                    ? "bg-slate-900 text-slate-400 hover:text-slate-200 cursor-pointer"
                    : "bg-slate-900 text-slate-700 cursor-not-allowed"
              }`}
            >
              {LABELS[kind]}
            </button>
          );
        })}
      </div>
      {unseenFrom && last >= unseenFrom && (
        <button type="button" onClick={() => onChange({ kind: "custom", start: unseenFrom, end: last })} title="Only the days nobody had seen when the script was frozen"
          className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-mini font-medium text-slate-400 hover:text-slate-200 cursor-pointer pointer-coarse:min-h-[40px]">
          Unseen
        </button>
      )}
      {realFrom && (
        <button type="button" onClick={() => onChange({ kind: "custom", start: realFrom, end: last })} title="Only the days on which every symbol has real prices"
          className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-mini font-medium text-slate-400 hover:text-slate-200 cursor-pointer pointer-coarse:min-h-[40px]">
          Real prices
        </button>
      )}
      {custom && (
        <span className="inline-flex items-center gap-1 rounded bg-indigo-600/30 border border-indigo-500/50 px-2 py-0.5 text-mini text-indigo-300" data-testid="period-custom">
          {period.start} → {period.end}
          <button type="button" aria-label="Back to the whole run" title="Back to the whole run" onClick={() => onChange({ kind: "all" })} className="inline-flex items-center justify-center pointer-coarse:min-h-[40px] pointer-coarse:min-w-[40px] cursor-pointer text-indigo-300 hover:text-white">
            <X size={11} aria-hidden="true" />
          </button>
        </span>
      )}
      {win && (
        <span className="text-mini text-slate-500 tabular-nums" data-testid="period-span" title={`${win.i1 - win.i0 + 1} bars`}>
          {win.start} → {win.end}
        </span>
      )}
      {children}
    </div>
  );
}
