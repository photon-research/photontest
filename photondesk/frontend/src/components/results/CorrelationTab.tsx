// G4 Correlation (plan 4.4): how the strategies' daily returns move together
// in the results period — the map, every pair ranked, and a clicked pair's
// rolling correlation over 3, 6 and 12 months.

import { useMemo, useState } from "react";
import { fixed } from "@/utils/metricFormat";
import StrategyCorrelationMatrix from "./StrategyCorrelationMatrix";
import LineChart from "./LineChart";
import { strategyReturns } from "./StrategiesTab";
import { Plot } from "@/plotly";
import ChartPanel from "@/components/common/ChartPanel";
import { useThemeStore } from "@/stores/themeStore";
import { useSettingsStore } from "@/stores/settingsStore";
import { buildChartLayout, colorForIndex, tokensFor } from "@/constants/tokens";
import { growth, steps } from "@/utils/returns";
import { correlationMatrix, percentBaseLabel } from "@/utils/strategyStats";
import { dailyCloses, rollingCorrelation } from "@/utils/rolling";
import { ALL_PERIOD, resolveWindow, type ResultWindow } from "@/utils/resultPeriod";
import type { RunResult } from "@/types/run";

const MONTHS = [3, 6, 12] as const;

interface Props {
  run: RunResult;
  window?: ResultWindow | null;
}

export default function CorrelationTab({ run, window: windowProp }: Props) {
  const theme = useThemeStore((s) => s.theme);
  const tokens = tokensFor(theme);
  const colorBlindSafe = useSettingsStore((s) => s.colorBlindSafe);
  const win = useMemo(() => windowProp ?? resolveWindow(ALL_PERIOD, run.equity_series), [windowProp, run.equity_series]);
  const [pair, setPair] = useState<[string, string] | null>(null);

  // Daily returns of every strategy (they share the run's bars).
  const daily = useMemo(() => {
    const dates = run.equity_series?.dates ?? [];
    const own = strategyReturns(run);
    const names = Object.keys(own);
    if (names.length === 0) return null;
    const labels = run.equity_series?.session_labels;
    const closes = names.map((n) => dailyCloses(dates, growth(own[n]), labels));
    return { names, days: closes[0].days, returns: Object.fromEntries(names.map((n, i) => [n, steps(closes[i].values, own[n].added)])) };
  }, [run]);

  const windowReturns = useMemo(() => {
    if (!daily || !win) return {};
    const first = daily.days.findIndex((d) => d >= win.start);
    let last = daily.days.length - 1;
    while (last >= 0 && daily.days[last] > win.end) last -= 1;
    if (first < 0 || last < first) return {};
    return Object.fromEntries(daily.names.map((n) => [n, daily.returns[n].slice(first, last + 1)]));
  }, [daily, win]);

  const ranked = useMemo(() => {
    const { names, matrix } = correlationMatrix(windowReturns);
    const pairs: { a: string; b: string; r: number }[] = [];
    for (let i = 0; i < names.length; i += 1) {
      for (let j = i + 1; j < names.length; j += 1) pairs.push({ a: names[i], b: names[j], r: matrix[i][j] });
    }
    return pairs.sort((x, y) => y.r - x.r);
  }, [windowReturns]);

  // A pair picked on another run may not exist in this one.
  const activePair = pair && daily && pair.every((n) => n in daily.returns) ? pair : null;
  const rolling = useMemo(() => {
    const pair = activePair;
    if (!daily || !pair || !win) return null;
    return MONTHS.map((m, i) => {
      const y = rollingCorrelation(daily.days, daily.returns[pair[0]], daily.returns[pair[1]], m);
      const keep = daily.days.map((d, k) => [d, k] as const).filter(([d]) => d >= win.start && d <= win.end).map(([, k]) => k);
      return { name: `${m} months`, color: colorForIndex(i, colorBlindSafe), x: keep.map((k) => daily.days[k]), y: keep.map((k) => y[k]) };
    });
  }, [daily, activePair?.[0], activePair?.[1], win, colorBlindSafe]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!daily || daily.names.length < 2) {
    return (
      <div className="h-full flex items-center justify-center text-tiny text-slate-500 text-center px-6">
        Correlation needs at least two strategies with their own equity curves in the run.
      </div>
    );
  }

  const label = (p: { a: string; b: string }) => `${p.a} · ${p.b}`;
  const pick = (a: string, b: string) => setPair([a, b]);
  const pairsHeight = Math.max(90, 30 + ranked.length * 22);

  return (
    <div className="h-full overflow-y-auto" data-testid="correlation-tab">
      <div className="px-3 pt-2 text-mini text-slate-500">
        Pearson correlation of the strategies' daily returns in {win?.label === "All" ? "the whole run" : `${win?.start} → ${win?.end}`}. {percentBaseLabel(run.equity_series)}. Click a pair for its rolling correlation.
      </div>
      <section className="px-3 py-2 border-b border-slate-800">
        <div className="text-tiny text-slate-400 font-medium mb-1">Correlation map</div>
        <StrategyCorrelationMatrix returnsByName={windowReturns} onPick={pick} selected={activePair} />
      </section>
      <section className="px-3 py-2 border-b border-slate-800" data-testid="correlation-ranked">
        <div className="text-tiny text-slate-400 font-medium mb-1">Pairs, most to least correlated</div>
        <ChartPanel filename="correlation-pairs" className="" data={() => ({ headers: ["pair", "correlation"], rows: ranked.map((p) => [label(p), p.r]) })}>
          <div data-chart-box style={{ height: pairsHeight, minHeight: pairsHeight }}>
            <Plot
              data={[{
                type: "bar" as const,
                orientation: "h" as const,
                y: ranked.map(label),
                x: ranked.map((p) => p.r),
                customdata: ranked.map((p) => [p.a, p.b]),
                text: ranked.map((p) => fixed(p.r, 2)),
                textposition: "auto" as const,
                hovertemplate: "%{y}: %{x:.2f}<extra></extra>",
                marker: { color: ranked.map((p) => activePair && activePair.includes(p.a) && activePair.includes(p.b) ? tokens.exit : p.r >= 0 ? tokens.accent : tokens.negative) },
              }]}
              layout={buildChartLayout(theme, {
                font: { color: tokens.textMuted, size: 10 },
                margin: { l: 160, r: 10, t: 5, b: 25 },
                xaxis: { range: [-1, 1], zeroline: true, zerolinecolor: tokens.axis },
                yaxis: { autorange: "reversed" as const },
              })}
              config={{ responsive: true, displayModeBar: false }}
              style={{ width: "100%", height: "100%" }}
              onClick={(e: { points?: { customdata?: unknown }[] }) => {
                const cd = e?.points?.[0]?.customdata;
                if (Array.isArray(cd) && cd.length === 2) pick(String(cd[0]), String(cd[1]));
              }}
            />
          </div>
        </ChartPanel>
        <div className="flex flex-wrap gap-1 mt-1">
          {ranked.map((p) => (
            <button
              key={label(p)}
              type="button"
              data-pair-button={label(p)}
              onClick={() => pick(p.a, p.b)}
              className={`rounded border px-1.5 py-0.5 text-mini cursor-pointer ${activePair && activePair.includes(p.a) && activePair.includes(p.b) ? "border-indigo-400 text-indigo-200" : "border-slate-700 text-slate-400 hover:text-slate-200"}`}
            >
              {label(p)} {fixed(p.r, 2)}
            </button>
          ))}
        </div>
      </section>
      {activePair && rolling ? (
        <LineChart
          testId="pair-rolling-correlation"
          title={`Rolling correlation: ${activePair[0]} · ${activePair[1]}`}
          note="Daily returns over the trailing months"
          filename="rolling-correlation"
          series={rolling}
          zeroLine
        />
      ) : (
        <div className="px-3 py-3 text-mini text-slate-500">Pick a pair to see its rolling correlation.</div>
      )}
    </div>
  );
}
