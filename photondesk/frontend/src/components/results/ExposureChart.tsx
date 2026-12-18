// G4 Exposure: long, short and gross exposure over the results period, in
// percent of equity, from the exposure the engine kept per bar (gross and net:
// long = (gross + net) / 2, short = (gross - net) / 2). Runs saved before net
// exposure was kept show gross exposure only, loaded here: give this component
// the run id as its key, so one run's exposure never stays for the next.

import { useEffect, useMemo, useState } from "react";
import LineChart, { type LineSeries } from "./LineChart";
import { cachedExposure } from "@/components/compare/runDataCache";
import { useThemeStore } from "@/stores/themeStore";
import { tokensFor } from "@/constants/tokens";
import { ALL_PERIOD, day, resolveWindow, type ResultWindow } from "@/utils/resultPeriod";
import type { RunExposure } from "@/types/compare";
import type { RunResult } from "@/types/run";

interface Props {
  run: RunResult;
  window?: ResultWindow | null;
  /** Also the averages and the maximum, above the chart. */
  summary?: boolean;
}

export interface ExposureLines {
  dates: string[];
  gross: number[];
  long: number[] | null;
  short: number[] | null;
}

/** Long, short and gross percent of equity for bars `[i0, i1]` of the stored exposure. */
export function exposureLines(
  dates: string[],
  exposure: Record<string, (number | null)[]> | null | undefined,
  i0: number,
  i1: number,
): ExposureLines | null {
  const gross = exposure?.Combined;
  if (!gross || gross.length !== dates.length) return null;
  const net = exposure?.Combined_net;
  const pct = (v: number | null | undefined) => (typeof v === "number" && Number.isFinite(v) ? v * 100 : 0);
  const idx = Array.from({ length: i1 - i0 + 1 }, (_, k) => i0 + k);
  const g = idx.map((i) => pct(gross[i]));
  const n = net && net.length === dates.length ? idx.map((i) => pct(net[i])) : null;
  return {
    dates: idx.map((i) => dates[i]),
    gross: g,
    long: n ? g.map((v, k) => (v + n[k]) / 2) : null,
    short: n ? g.map((v, k) => (v - n[k]) / 2) : null,
  };
}

const mean = (v: number[]) => (v.length ? v.reduce((a, b) => a + b, 0) / v.length : 0);

/** The numbers above the chart. A loop for the maximum: minute bars are too many arguments for Math.max. */
function summaryRows({ gross, long, short }: ExposureLines): [string, string][] {
  return [
    ["Average gross", `${mean(gross).toFixed(2)}%`],
    ["Max gross", `${gross.reduce((a, b) => Math.max(a, b), -Infinity).toFixed(2)}%`],
    ...(long && short
      ? ([["Average long", `${mean(long).toFixed(2)}%`], ["Average short", `${mean(short).toFixed(2)}%`]] as [string, string][])
      : []),
  ];
}

export default function ExposureChart({ run, window: windowProp, summary = false }: Props) {
  const theme = useThemeStore((s) => s.theme);
  const tokens = tokensFor(theme);
  const series = run.equity_series;
  const win = useMemo(() => windowProp ?? resolveWindow(ALL_PERIOD, series), [windowProp, series]);
  const stored = useMemo(
    () => (series && win ? exposureLines(series.dates, series.exposure, win.i0, win.i1) : null),
    [series, win],
  );
  // Older runs: gross exposure as the engine metrics compute it.
  const [fallback, setFallback] = useState<RunExposure | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (stored || !series) return;
    let cancelled = false;
    cachedExposure(run.id).then((e) => { if (!cancelled) setFallback(e); }, (e: unknown) => { if (!cancelled) setError(e instanceof Error ? e.message : String(e)); });
    return () => { cancelled = true; };
  }, [run.id, stored, series]);

  const lines = useMemo((): ExposureLines | null => {
    if (stored) return stored;
    if (!fallback || !win) return null;
    const keep = fallback.dates.map((d, i) => [day(d), i] as const).filter(([d]) => d >= win.start && d <= win.end).map(([, i]) => i);
    return { dates: keep.map((i) => fallback.dates[i]), gross: keep.map((i) => fallback.exposure[i]), long: null, short: null };
  }, [stored, fallback, win]);

  if (!series || !win) {
    return <div className="h-full flex items-center justify-center text-tiny text-slate-500">No equity data</div>;
  }
  if (!lines) {
    return (
      <div className="h-full flex items-center justify-center text-tiny text-slate-500">
        {error ? `Could not load exposure: ${error}` : "Loading exposure…"}
      </div>
    );
  }

  const chart: LineSeries[] = [
    { name: "Gross", x: lines.dates, y: lines.gross, color: tokens.text },
    ...(lines.long ? [{ name: "Long", x: lines.dates, y: lines.long, color: tokens.positive }] : []),
    ...(lines.short ? [{ name: "Short", x: lines.dates, y: lines.short, color: tokens.negative }] : []),
  ];

  return (
    <>
      {summary && (
        <dl className="flex flex-wrap gap-2 px-3 pt-2" data-testid="exposure-summary">
          {summaryRows(lines).map(([label, value]) => (
            <div key={label} className="rounded-md bg-slate-900 border border-slate-800 px-3 py-1.5">
              <dt className="text-mini text-slate-500 uppercase tracking-wider">{label}</dt>
              <dd className="text-sm font-mono text-slate-200" data-exposure={label}>{value}</dd>
            </div>
          ))}
        </dl>
      )}
      <LineChart
        testId="exposure-chart"
        title="Exposure over time"
        note={lines.long ? "Position value in percent of equity at each bar; gross = long + short" : "Gross position value in percent of equity (this run did not keep long and short apart)"}
        filename="exposure"
        series={chart}
        ySuffix="%"
        height={260}
      />
    </>
  );
}
