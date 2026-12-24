// G4 Periods: the engine metrics for All, 3Y, 1Y, YTD and each calendar year
// (folded). The numbers are the ones the stat cards show for the same period:
// the same POST /api/stats windows (whole run: the metrics saved with the run).
// A row click makes that row the results period.

import { useEffect, useMemo, useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import { windowStats, yearStats, rowMetrics } from "@/stores/periodStats";
import { metricMeta, useMetricRegistry } from "@/utils/metricRegistry";
import { normalizeDisplayMetrics } from "@/utils/metricFormat";
import { runMetricStates } from "@/utils/runBaseline";
import {
  day,
  periodLabel,
  presetAvailable,
  presetStart,
  samePeriod,
  type PresetPeriod,
  type ResultPeriod,
} from "@/utils/resultPeriod";
import type { MetricStates, RunResult } from "@/types/run";

const COLUMNS: { key: string; label: string }[] = [
  { key: "TotalReturnPct", label: "Return" },
  { key: "CAGR", label: "Per year" },
  { key: "MaxDD", label: "Worst fall" },
  { key: "Sharpe", label: "Sharpe" },
  { key: "MAR", label: "MAR" },
  { key: "ProfitFactor", label: "Profit factor" },
  { key: "PctWins", label: "Winners" },
  { key: "Expectancy", label: "Expectancy" },
  { key: "Trades", label: "Trades" },
  { key: "AvgExposure", label: "Exposure" },
];

interface Row {
  key: string;
  label: string;
  period: ResultPeriod;
  start: string;
  end: string;
  bars: number;
  metrics: Record<string, number> | null;
  states: MetricStates;
  /** A calendar year the run covers only in part. */
  partial?: boolean;
}

interface Props {
  run: RunResult;
  period: ResultPeriod;
  onPick: (period: ResultPeriod) => void;
}

export default function PeriodsTab({ run, period, onPick }: Props) {
  const registry = useMetricRegistry();
  const dates = useMemo(() => run.equity_series?.dates ?? [], [run.equity_series]);
  const [presets, setPresets] = useState<Row[]>([]);
  const [years, setYears] = useState<Row[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [yearsOpen, setYearsOpen] = useState(period.kind === "custom");

  const first = dates.length ? day(dates[0]) : "";
  const last = dates.length ? day(dates[dates.length - 1]) : "";

  const allRow: Row | null = useMemo(() => dates.length === 0 ? null : {
    key: "all",
    label: "All",
    period: { kind: "all" },
    start: first,
    end: last,
    bars: dates.length,
    metrics: run.metrics ? normalizeDisplayMetrics(run.metrics) : null,
    states: runMetricStates(run),
  }, [run, dates, first, last]);

  useEffect(() => {
    if (dates.length === 0) return;
    let cancelled = false;
    setError(null);
    const kinds = (["3y", "1y", "ytd"] as PresetPeriod[]).filter((k) => presetAvailable(k, dates));
    Promise.all(kinds.map(async (kind): Promise<Row> => {
      const start = presetStart(kind, last)!;
      const row = await windowStats(run.id, start, last);
      const { metrics, metricStates } = rowMetrics(row);
      return {
        key: kind, label: periodLabel({ kind }), period: { kind },
        start: row?.start ?? start, end: row?.end ?? last, bars: row?.bars ?? 0,
        metrics: metrics ? normalizeDisplayMetrics(metrics) : null, states: metricStates,
      };
    })).then((rows) => { if (!cancelled) setPresets(rows); }, (e: unknown) => { if (!cancelled) setError(String(e instanceof Error ? e.message : e)); });
    yearStats(run.id).then((rows) => {
      if (cancelled) return;
      setYears(rows.filter((r) => r.bars > 0).map((r): Row => {
        const { metrics, metricStates } = rowMetrics(r);
        const y = r.period;
        return {
          key: y, label: y, period: { kind: "custom", start: `${y}-01-01`, end: `${y}-12-31` },
          start: r.start ?? "", end: r.end ?? "", bars: r.bars,
          metrics: metrics ? normalizeDisplayMetrics(metrics) : null, states: metricStates,
          // The run starts or ends inside the year (holidays at its edges aside).
          partial: (first.startsWith(y) && first > `${y}-01-10`) || (last.startsWith(y) && last < `${y}-12-20`),
        };
      }));
    }, (e: unknown) => { if (!cancelled) setError(String(e instanceof Error ? e.message : e)); });
    return () => { cancelled = true; };
  }, [run.id, dates, first, last]);

  if (!allRow) {
    return <div className="h-full flex items-center justify-center text-tiny text-slate-500">No equity data</div>;
  }

  const cell = (row: Row, key: string) => {
    if (row.states[key]?.status === "positive_infinity") return "∞";
    const v = row.metrics?.[key];
    return typeof v === "number" && Number.isFinite(v) ? metricMeta(registry, key).format(v) : "—";
  };
  const tone = (row: Row, key: string) => {
    const v = row.metrics?.[key];
    if (typeof v !== "number" || !["TotalReturnPct", "CAGR", "Sharpe", "MAR", "Expectancy"].includes(key)) return "text-slate-200";
    return v > 0 ? "text-positive" : v < 0 ? "text-negative" : "text-slate-200";
  };

  const renderRow = (row: Row, indent = false) => {
    const active = samePeriod(row.period, period);
    return (
      <tr
        key={row.key}
        data-period-row={row.key}
        aria-selected={active}
        onClick={() => onPick(row.period)}
        title={`Show ${row.label} in every tab`}
        className={`border-b border-slate-800/70 cursor-pointer ${active ? "bg-indigo-900/40" : "hover:bg-slate-900/60"}`}
      >
        <td className={`px-2 py-1 text-slate-200 font-medium whitespace-nowrap ${indent ? "pl-7" : ""}`}>
          {row.label}
          {row.partial && <span className="ml-1 text-mini text-slate-500">(part)</span>}
        </td>
        <td className="px-2 py-1 text-slate-500 font-mono whitespace-nowrap">{row.start} → {row.end}</td>
        {COLUMNS.map((c) => (
          <td key={c.key} data-metric={c.key} className={`px-2 py-1 text-right font-mono tabular-nums ${tone(row, c.key)}`}>
            {cell(row, c.key)}
          </td>
        ))}
      </tr>
    );
  };

  return (
    <div className="overflow-x-auto p-3" data-testid="periods-tab">
      <div className="text-mini text-slate-500 mb-2">
        Engine metrics for each period, computed from this run's bars (no rerun). Click a row to show that period in every tab.
      </div>
      {error && <div className="text-tiny text-red-400 mb-2" role="alert">Could not load period statistics: {error}</div>}
      <table className="text-tiny border-collapse min-w-full" aria-label="Statistics by period">
        <thead className="sticky top-0 bg-slate-950">
          <tr className="border-b border-slate-700 text-slate-500">
            <th className="px-2 py-1 text-left font-medium">Period</th>
            <th className="px-2 py-1 text-left font-medium">Dates</th>
            {COLUMNS.map((c) => (
              <th key={c.key} className="px-2 py-1 text-right font-medium" title={metricMeta(registry, c.key).description}>{c.label}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {renderRow(allRow)}
          {presets.map((r) => renderRow(r))}
          <tr className="border-b border-slate-800/70">
            <td colSpan={2 + COLUMNS.length} className="px-2 py-1">
              <button
                type="button"
                aria-expanded={yearsOpen}
                onClick={() => setYearsOpen((v) => !v)}
                className="inline-flex items-center gap-1 text-slate-400 hover:text-slate-200 cursor-pointer"
                data-testid="periods-years-toggle"
              >
                {yearsOpen ? <ChevronDown size={12} aria-hidden="true" /> : <ChevronRight size={12} aria-hidden="true" />}
                Calendar years{years ? ` (${years.length})` : ""}
              </button>
            </td>
          </tr>
          {yearsOpen && (years === null
            ? <tr><td colSpan={2 + COLUMNS.length} className="px-7 py-1 text-slate-500">Loading years…</td></tr>
            : years.map((r) => renderRow(r, true)))}
        </tbody>
      </table>
    </div>
  );
}
