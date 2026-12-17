// G4 Monthly: month-by-month returns of the results period (with each year's
// compounded total), what closed the period's trades (exit reasons), and the
// distribution of bar returns. Returns are measured from the period's opening
// equity, so the months compound to the period's return.

import { useMemo, useRef } from "react";
import type { PlotData } from "plotly.js";
import { returnBins, windowMonthlyReturns, yearlyReturns } from "@/utils/returns";
import type { EquitySeries, TradeRecord } from "@/types/run";
import { useThemeStore } from "@/stores/themeStore";
import { buildChartLayout, tokensFor } from "@/constants/tokens";
import { usePlotlyResize } from "@/hooks/usePlotlyResize";
import { Plot } from "@/plotly";
import ChartPanel from "@/components/common/ChartPanel";
import { gridTable } from "@/utils/chartData";
import { exitReason } from "@/utils/tradeFields";
import { ALL_PERIOD, primaryCurveKey, resolveWindow, tradeInWindow, type ResultWindow } from "@/utils/resultPeriod";

const MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

export interface ExitReasonRow {
  reason: string;
  trades: number;
  pnl: number;
  wins: number;
}

export function exitReasonRows(trades: TradeRecord[]): ExitReasonRow[] {
  const map = new Map<string, ExitReasonRow>();
  for (const t of trades) {
    const reason = exitReason(t);
    const row = map.get(reason) ?? { reason, trades: 0, pnl: 0, wins: 0 };
    row.trades += 1;
    row.pnl += t.pnl;
    if (t.pnl > 0) row.wins += 1;
    map.set(reason, row);
  }
  return [...map.values()].sort((a, b) => b.trades - a.trades);
}

interface Props {
  equitySeries: EquitySeries | null;
  trades?: TradeRecord[] | null;
  /** The results period; defaults to the whole run. */
  window?: ResultWindow | null;
}

export default function MonthlyTab({ equitySeries, trades, window: windowProp }: Props) {
  const chartContainerRef = useRef<HTMLDivElement>(null);
  usePlotlyResize(chartContainerRef);
  const theme = useThemeStore((s) => s.theme);
  const tokens = tokensFor(theme);
  const win = useMemo(() => windowProp ?? resolveWindow(ALL_PERIOD, equitySeries), [windowProp, equitySeries]);
  const curve = useMemo(() => {
    const key = equitySeries ? primaryCurveKey(equitySeries.curves) : null;
    return key && equitySeries ? equitySeries.curves[key] : null;
  }, [equitySeries]);

  const heatmapData = useMemo(() => {
    if (!equitySeries || !curve || !win) return null;
    const monthly = windowMonthlyReturns(equitySeries.dates, curve, win.i0, win.i1, win.opening);
    if (monthly.length === 0) return null;
    const years = [...new Set(monthly.map((m) => m.year))].sort();
    // X18: compounded totals of the period's months, keyed by year, for the trailing column.
    const yearTotals = new Map(yearlyReturns(monthly).map((y) => [y.year, y.ret]));
    const z: (number | null)[][] = [];
    const textMatrix: string[][] = [];
    for (const year of years) {
      const row: (number | null)[] = [];
      const textRow: string[] = [];
      for (let m = 1; m <= 12; m++) {
        const entry = monthly.find((e) => e.year === year && e.month === m);
        row.push(entry ? entry.ret : null);
        textRow.push(entry ? `${(entry.ret * 100).toFixed(2)}%` : "");
      }
      const total = yearTotals.get(year);
      row.push(total ?? null);
      textRow.push(total !== undefined ? `${(total * 100).toFixed(2)}%` : "");
      z.push(row);
      textMatrix.push(textRow);
    }
    return { z, x: [...MONTH_LABELS, "Year"], y: years.map(String), text: textMatrix };
  }, [equitySeries, curve, win]);

  const reasons = useMemo(
    () => exitReasonRows((trades ?? []).filter((t) => tradeInWindow(t, win))),
    [trades, win],
  );

  // Bar returns inside the period (the first from the opening equity).
  const distData = useMemo(() => {
    if (!curve || !win) return null;
    const rets: number[] = [];
    let previous = win.opening;
    for (let i = win.i0; i <= win.i1; i += 1) {
      if (previous) rets.push(curve[i] / previous - 1);
      previous = curve[i];
    }
    return rets.length ? returnBins(rets, 40) : null;
  }, [curve, win]);

  if (!equitySeries || !curve || !win) {
    return (
      <div className="h-full flex items-center justify-center text-tiny text-slate-500">
        No chart data
      </div>
    );
  }

  const heatHeight = Math.max(120, 40 + (heatmapData?.y.length ?? 0) * 26);

  return (
    <div ref={chartContainerRef} className="h-full overflow-y-auto" data-testid="monthly-tab">
      {heatmapData && (
        <div className="px-3 py-2">
          <div className="text-tiny text-slate-400 font-medium mb-1">Monthly Returns</div>
          <div className="text-mini text-slate-500 mb-1">Each month's return on the equity at the end of the month before; Year compounds the period's months.</div>
          <ChartPanel filename="monthly-returns" className="" data={() => gridTable("year", heatmapData.x, heatmapData.y, heatmapData.z)}>
            <div style={{ height: heatHeight }}>
            <Plot
              data={[{
                type: "heatmap" as const,
                z: heatmapData.z,
                x: heatmapData.x,
                y: heatmapData.y,
                text: heatmapData.text,
                texttemplate: "%{text}",
                hovertemplate: "%{y} %{x}: %{text}<extra></extra>",
                colorscale: [[0, tokens.negative], [0.5, tokens.surfaceAlt], [1, tokens.positive]],
                zmid: 0,
                showscale: false,
              } as unknown as PlotData]}
              layout={buildChartLayout(theme, {
                font: { color: tokens.textMuted, size: 10 },
                margin: { l: 40, r: 10, t: 5, b: 25 },
                yaxis: { autorange: "reversed" as const, type: "category" as const },
              })}
              config={{ responsive: true, displayModeBar: false }}
              style={{ width: "100%", height: "100%" }}
            />
            </div>
          </ChartPanel>
        </div>
      )}

      <div className="px-3 py-2 border-t border-slate-800" data-testid="exit-reasons">
        <div className="text-tiny text-slate-400 font-medium mb-1">Exit reasons</div>
        {reasons.length === 0 ? (
          <div className="text-mini text-slate-500">No trades closed in this period</div>
        ) : (
          <ChartPanel
            filename="exit-reasons"
            className=""
            data={() => ({ headers: ["reason", "trades", "pnl", "win_rate_pct"], rows: reasons.map((r) => [r.reason, r.trades, r.pnl, (r.wins / r.trades) * 100]) })}
          >
            <div style={{ height: Math.max(80, 30 + reasons.length * 28) }}>
            <Plot
              data={[{
                type: "bar" as const,
                orientation: "h" as const,
                y: reasons.map((r) => r.reason),
                x: reasons.map((r) => r.trades),
                text: reasons.map((r) => `${r.trades} trades · P&L ${r.pnl >= 0 ? "+" : ""}${r.pnl.toFixed(0)} · win ${((r.wins / r.trades) * 100).toFixed(0)}%`),
                textposition: "auto" as const,
                hovertemplate: "%{y}: %{text}<extra></extra>",
                marker: { color: reasons.map((r) => (r.pnl >= 0 ? tokens.positive : tokens.negative)) },
              }]}
              layout={buildChartLayout(theme, {
                font: { color: tokens.textMuted, size: 10 },
                margin: { l: 100, r: 10, t: 5, b: 25 },
                xaxis: { title: { text: "trades" } },
                yaxis: { autorange: "reversed" as const },
              })}
              config={{ responsive: true, displayModeBar: false }}
              style={{ width: "100%", height: "100%" }}
            />
            </div>
          </ChartPanel>
        )}
      </div>

      {distData && (
        <div className="px-3 py-2 border-t border-slate-800">
          <div className="text-tiny text-slate-400 font-medium mb-1">Return Distribution</div>
          <ChartPanel
            filename="return-distribution"
            className="h-[180px]"
            data={() => ({ headers: ["bin", "center", "count"], rows: distData.map((b) => [b.label, b.center, b.count]) })}
          >
            <Plot
              data={[{
                type: "bar" as const,
                x: distData.map((b) => b.center),
                y: distData.map((b) => b.count),
                width: distData.map((b) => b.width * 0.95),
                text: distData.map((b) => b.label),
                hovertemplate: "%{text}: %{y} bars<extra></extra>",
                textposition: "none" as const,
                marker: { color: tokens.accent },
              }]}
              layout={buildChartLayout(theme, {
                font: { color: tokens.textMuted, size: 10 },
                margin: { l: 40, r: 10, t: 5, b: 30 },
                xaxis: { showticklabels: true, ticksuffix: "%", zeroline: true, zerolinecolor: tokens.axis },
                yaxis: { title: { text: "bars" } },
              })}
              config={{ responsive: true, displayModeBar: false }}
              style={{ width: "100%", height: "100%" }}
            />
          </ChartPanel>
        </div>
      )}
    </div>
  );
}
