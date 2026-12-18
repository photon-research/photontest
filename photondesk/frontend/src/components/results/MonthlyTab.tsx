// G4 Monthly: the month-by-month returns of the results period (MonthlyHeatmap);
// what closed the period's trades (exit reasons); and the distribution of bar
// returns, measured from the period's opening equity.

import { useMemo, useRef } from "react";
import { returnBins } from "@/utils/returns";
import type { EquitySeries, TradeRecord } from "@/types/run";
import { useThemeStore } from "@/stores/themeStore";
import { buildChartLayout, tokensFor } from "@/constants/tokens";
import { usePlotlyResize } from "@/hooks/usePlotlyResize";
import { Plot } from "@/plotly";
import ChartPanel from "@/components/common/ChartPanel";
import MonthlyHeatmap from "./MonthlyHeatmap";
import { accountTrades } from "@/utils/tradeCharts";
import { exitReason } from "@/utils/tradeFields";
import { ALL_PERIOD, primaryCurveKey, resolveWindow, type ResultWindow } from "@/utils/resultPeriod";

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
  /** False leaves the monthly table out, for a page that already shows it. */
  heatmap?: boolean;
}

export default function MonthlyTab({ equitySeries, trades, window: windowProp, heatmap = true }: Props) {
  const chartContainerRef = useRef<HTMLDivElement>(null);
  usePlotlyResize(chartContainerRef);
  const theme = useThemeStore((s) => s.theme);
  const tokens = tokensFor(theme);
  const win = useMemo(() => windowProp ?? resolveWindow(ALL_PERIOD, equitySeries), [windowProp, equitySeries]);
  const curve = useMemo(() => {
    const key = equitySeries ? primaryCurveKey(equitySeries.curves) : null;
    return key && equitySeries ? (equitySeries.curves[key] as number[]) : null;
  }, [equitySeries]);
  const reasons = useMemo(
    () => exitReasonRows(accountTrades(trades ?? null, win)),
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

  return (
    <div ref={chartContainerRef} className="h-full overflow-y-auto" data-testid="monthly-tab">
      {heatmap && <MonthlyHeatmap equitySeries={equitySeries} window={win} />}

      <div className="px-3 py-2 border-t border-slate-800" data-testid="exit-reasons" data-enlarge-root>
        <div className="text-tiny text-slate-400 font-medium mb-1">Exit reasons</div>
        {reasons.length === 0 ? (
          <div className="text-mini text-slate-500">No trades closed in this period</div>
        ) : (
          <ChartPanel
            filename="exit-reasons"
            className=""
            data={() => ({ headers: ["reason", "trades", "pnl", "win_rate_pct"], rows: reasons.map((r) => [r.reason, r.trades, r.pnl, (r.wins / r.trades) * 100]) })}
          >
            <div data-chart-box style={{ height: Math.max(80, 30 + reasons.length * 28) }}>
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
        <div className="px-3 py-2 border-t border-slate-800" data-enlarge-root>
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
