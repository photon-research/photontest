// Closed-trade returns: how the saved returns of the period's account trades
// are spread, with their average, median, best and worst.

import { useMemo } from "react";
import { Plot } from "@/plotly";
import ChartPanel from "@/components/common/ChartPanel";
import { useThemeStore } from "@/stores/themeStore";
import { buildChartLayout, tokensFor } from "@/constants/tokens";
import { pctFromFraction } from "@/utils/metricFormat";
import type { ResultWindow } from "@/utils/resultPeriod";
import { accountTrades, tradeReturns } from "@/utils/tradeCharts";
import type { TradeRecord } from "@/types/run";

interface Props {
  trades: TradeRecord[] | null;
  window?: ResultWindow | null;
}

export default function TradeReturns({ trades, window: win }: Props) {
  const theme = useThemeStore((s) => s.theme);
  const tokens = tokensFor(theme);
  const stats = useMemo(() => tradeReturns(accountTrades(trades, win ?? null)), [trades, win]);
  const { bins, count, leftOut } = stats;
  if (count + leftOut === 0) return null;
  const colors = { win: tokens.positive, loss: tokens.negative, mixed: tokens.benchmark };
  const summary = [
    `${count} ${count === 1 ? "trade" : "trades"}`,
    ...(count > 0
      ? [
          `average ${pctFromFraction(stats.average)}`,
          `median ${pctFromFraction(stats.median)}`,
          `best ${pctFromFraction(stats.best)}`,
          `worst ${pctFromFraction(stats.worst)}`,
        ]
      : []),
    ...(leftOut > 0 ? [`${leftOut} left out, no return saved`] : []),
  ].join(" · ");
  return (
    <section className="px-3 py-2" data-enlarge-root data-testid="trade-returns">
      <div className="text-tiny text-slate-400 font-medium">Closed-trade returns</div>
      <div className="text-mini text-slate-500 mb-1">
        Saved trade return in percent. Extreme returns are counted in the end bars. A partial exit counts as a trade. Open positions
        are not included; a script Test closes them on its last day unless the script turns that off.
      </div>
      <div className="text-mini text-slate-400 mb-1" data-testid="trade-returns-summary">{summary}</div>
      {count > 0 && (
        <ChartPanel
          filename="trade-returns"
          className=""
          data={() => ({ headers: ["bin", "center_pct", "trades"], rows: bins.map((b) => [b.label, b.center, b.count]) })}
        >
          <div data-chart-box style={{ height: 200 }}>
            <Plot
              data={[{
                type: "bar" as const,
                x: bins.map((b) => b.center),
                y: bins.map((b) => b.count),
                width: bins.map((b) => b.width * 0.95),
                text: bins.map((b) => b.label),
                hovertemplate: "%{text}: %{y} trades<extra></extra>",
                textposition: "none" as const,
                marker: { color: bins.map((b) => colors[b.side]) },
              }]}
              layout={buildChartLayout(theme, {
                font: { color: tokens.textMuted, size: 10 },
                margin: { l: 40, r: 10, t: 5, b: 30 },
                xaxis: { ticksuffix: "%", zeroline: true, zerolinecolor: tokens.axis },
                yaxis: { title: { text: "trades" } },
              })}
              config={{ responsive: true, displayModeBar: false }}
              style={{ width: "100%", height: "100%" }}
            />
          </div>
        </ChartPanel>
      )}
    </section>
  );
}
