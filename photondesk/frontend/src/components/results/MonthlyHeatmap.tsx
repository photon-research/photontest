// The month-by-month returns of the results period, with each year's compounded
// total and an average row, of the strategy, its benchmark or the difference.
// Returns are measured from the period's opening equity, so the months compound
// to the period's return.

import { useMemo, useState } from "react";
import { fixed } from "@/utils/metricFormat";
import type { PlotData } from "plotly.js";
import { averageRow, averagesFrom, earned, fullYears, monthlyGrid, monthlyReturns, steps } from "@/utils/returns";
import { benchmarkName, isBenchmark } from "@/utils/benchmarkStats";
import type { EquitySeries } from "@/types/run";
import { useThemeStore } from "@/stores/themeStore";
import { buildChartLayout, tokensFor } from "@/constants/tokens";
import { Plot } from "@/plotly";
import ChartPanel from "@/components/common/ChartPanel";
import { Segmented } from "@/components/compare/WorkbenchCharts";
import { gridTable } from "@/utils/chartData";
import { ALL_PERIOD, primaryCurveKey, resolveWindow, type ResultWindow } from "@/utils/resultPeriod";

const MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

type MonthlyView = "strategy" | "benchmark" | "difference";

interface Props {
  equitySeries: EquitySeries | null;
  /** The results period; defaults to the whole run. */
  window?: ResultWindow | null;
}

export default function MonthlyHeatmap({ equitySeries, window: windowProp }: Props) {
  const theme = useThemeStore((s) => s.theme);
  const tokens = tokensFor(theme);
  const win = useMemo(() => windowProp ?? resolveWindow(ALL_PERIOD, equitySeries), [windowProp, equitySeries]);
  const own = useMemo(() => {
    const key = equitySeries ? primaryCurveKey(equitySeries.curves) : null;
    return key && equitySeries ? earned(equitySeries, key) : null;
  }, [equitySeries]);
  const benchmark = useMemo(() => {
    const entry = Object.entries(equitySeries?.curves ?? {}).find(([name]) => isBenchmark(name));
    if (!entry) return null;
    return { label: benchmarkName(entry[0]) || "Benchmark", values: entry[1] as (number | null)[] };
  }, [equitySeries]);
  const firstEntry = equitySeries?.realtest_accounting?.realtest_first_entry_date;
  const added = !!own?.added;
  const cashFlows = !!equitySeries?.cash_flows;
  const [picked, setPicked] = useState<MonthlyView>("strategy");
  const view: MonthlyView = !benchmark || (picked === "difference" && cashFlows) ? "strategy" : picked;

  const heatmapData = useMemo(() => {
    if (!equitySeries || !own || !win) return null;
    const monthly = monthlyReturns(equitySeries.dates, own, win.i0, win.i1);
    if (monthly.length === 0) return null;
    const mine = monthlyGrid(monthly, monthly, added);
    let grid = mine;
    const other = benchmark
      ? monthlyGrid(monthlyReturns(equitySeries.dates, { returns: steps(benchmark.values), added: false }, win.i0, win.i1), monthly)
      : null;
    if (view === "strategy" && other) {
      // The benchmark's year beside the strategy's, so each year reads as a comparison.
      grid = mine.map((row, r) => [...row, other[r][12]]);
    } else if (other) {
      grid = view === "benchmark"
        ? other
        : mine.map((row, r) => row.map((v, c) => {
            const o = other[r][c];
            return v === null || o === null ? null : v - o;
          }));
    }
    const years = [...new Set(monthly.map((m) => m.year))].sort((x, y) => x - y);
    const from = averagesFrom(equitySeries.dates, win.i0, firstEntry);
    const full = fullYears(equitySeries.dates, from, win.i1);
    const since = equitySeries.dates[from]?.slice(0, 7) ?? "9999";
    const counted = grid.map((row, r) => row.map((v, c) => (c < 12 && `${years[r]}-${String(c + 1).padStart(2, "0")}` < since ? null : v)));
    const z = [...grid, averageRow(counted, years.map((y) => full.has(y)))];
    const months = grid.flatMap((row) => row.slice(0, 12)).filter((v): v is number => v !== null);
    const best = Math.max(...months);
    const worst = Math.min(...months);
    const text = z.map((row, r) => row.map((v, c) => {
      if (v === null) return "";
      const label = view === "difference" ? `${v >= 0 ? "+" : ""}${fixed(v * 100, 2)}` : `${fixed(v * 100, 2)}%`;
      const bold = r < grid.length && c < 12 && best > worst && (v === best || v === worst);
      return bold ? `<b>${label}</b>` : label;
    }));
    return {
      z,
      x: [...MONTH_LABELS, "Year", ...(grid[0]?.length > 13 && benchmark ? [benchmark.label] : [])],
      y: [...years.map(String), "Average"],
      text,
      // The months set the colours: a year's total is larger and would wash them out.
      averagesSince: from > win.i0 && from <= win.i1 ? since : null,
      range: months.length ? Math.max(Math.abs(best), Math.abs(worst)) || 1 : 1,
    };
  }, [equitySeries, own, win, view, benchmark, firstEntry, added]);

  if (!heatmapData) return null;
  const heatHeight = Math.max(120, 40 + heatmapData.y.length * 26);

  return (
    <section className="px-3 py-2" data-testid="monthly-heatmap" data-enlarge-root>
      <div className="flex flex-wrap items-center gap-3 mb-1">
        <div className="text-tiny text-slate-400 font-medium">Monthly Returns</div>
        {benchmark && (
          <Segmented
            ariaLabel="Monthly returns of"
            options={cashFlows ? (["strategy", "benchmark"] as const) : (["strategy", "benchmark", "difference"] as const)}
            value={view}
            onChange={setPicked}
            label={(v) => (v === "strategy" ? "Strategy" : v === "benchmark" ? benchmark.label : "Difference")}
          />
        )}
      </div>
      <div className="text-mini text-slate-500 mb-1">
        {view === "difference" && benchmark
          ? `Strategy minus ${benchmark.label}, in percentage points. Only months and years that both have in full count.`
          : `${added ? `Each month's return on ${equitySeries?.of_allocation ? "the strategy's allocation" : "the run's starting money"}; Year adds` : "Each month's return on the equity at the end of the month before; Year compounds"} the period's months${benchmark ? `, next to ${benchmark.label}'s year` : ""}.`}
        {" The average of Year counts full years only."}
        {heatmapData.averagesSince && ` Averages start in ${heatmapData.averagesSince}, the first full month after the first trade.`}
        {" Best and worst month in bold."}
      </div>
      {benchmark && cashFlows && (
        <div className="text-mini text-slate-500 mb-1">No Difference for this run: its equity includes deposits or withdrawals, so its returns do not compare with {benchmark.label}.</div>
      )}
      <ChartPanel filename={view === "strategy" ? "monthly-returns" : `monthly-returns-${view}`} className="" data={() => gridTable("year", heatmapData.x, heatmapData.y, heatmapData.z)}>
        {/* Narrow: the table scrolls sideways, so its numbers stay readable. */}
        <div className="overflow-x-auto" tabIndex={0} aria-label="Monthly returns, scrolls sideways" role="region">
          <div data-chart-box className="min-w-[640px]" style={{ height: heatHeight, minHeight: heatHeight }}>
          <Plot
            data={[{
              type: "heatmap" as const,
              z: heatmapData.z,
              x: heatmapData.x,
              y: heatmapData.y,
              text: heatmapData.text,
              texttemplate: "%{text}",
              textfont: { size: 10 },
              hovertemplate: "%{y} %{x}: %{text}<extra></extra>",
              colorscale: [[0, tokens.negative], [0.5, tokens.surfaceAlt], [1, tokens.positive]],
              zmin: -heatmapData.range,
              zmax: heatmapData.range,
              showscale: false,
            } as unknown as PlotData]}
            layout={buildChartLayout(theme, {
              font: { color: tokens.textMuted, size: 10 },
              margin: { l: 55, r: 10, t: 5, b: 25 },
              yaxis: { autorange: "reversed" as const, type: "category" as const },
            })}
            config={{ responsive: true, displayModeBar: false }}
            style={{ width: "100%", height: "100%" }}
          />
          </div>
        </div>
      </ChartPanel>
    </section>
  );
}
