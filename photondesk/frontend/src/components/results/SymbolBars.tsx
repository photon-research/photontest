// Closed-trade P&L by symbol: one bar a symbol, best on top. The sum of the
// bars is the total of Strategies, By symbol, not the Net card: funding, interest and open
// positions are outside closed trades.

import { useMemo } from "react";
import { Plot } from "@/plotly";
import ChartPanel from "@/components/common/ChartPanel";
import { useThemeStore } from "@/stores/themeStore";
import { buildChartLayout, tokensFor } from "@/constants/tokens";
import { money } from "@/utils/metricFormat";
import type { ResultWindow } from "@/utils/resultPeriod";
import { computeStrategyStats, type StrategyStatsRow } from "@/utils/strategyStats";
import { accountTrades, symbolExtremes } from "@/utils/tradeCharts";
import type { TradeRecord } from "@/types/run";

interface Props {
  trades: TradeRecord[] | null;
  window?: ResultWindow | null;
  onSelectSymbol?: (symbol: string) => void;
  currency?: string | null;
}

export default function SymbolBars({ trades, window: win, onSelectSymbol, currency }: Props) {
  const rows = useMemo(() => computeStrategyStats(accountTrades(trades, win ?? null), "symbol"), [trades, win]);
  return <SymbolRowBars rows={rows} onSelectSymbol={onSelectSymbol} currency={currency} />;
}

/** The bars of symbol rows that are already worked out (By symbol shares its own). */
export function SymbolRowBars({ rows, onSelectSymbol, currency }: { rows: StrategyStatsRow[]; currency?: string | null; onSelectSymbol?: (symbol: string) => void }) {
  const theme = useThemeStore((s) => s.theme);
  const tokens = tokensFor(theme);
  const { ranked, shown } = useMemo(() => symbolExtremes(rows), [rows]);
  if (rows.length === 0) return null;
  const height = 40 + shown.length * 20;
  return (
    <section className="px-3 py-2" data-enlarge-root data-testid="symbol-bars">
      <div className="text-tiny text-slate-400 font-medium">Closed-trade P&L by symbol</div>
      <div className="text-mini text-slate-500 mb-1">
        Before funding. Open positions are not included.
        {shown.length < ranked.length && ` ${shown.length / 2} best and ${shown.length / 2} worst of ${ranked.length} symbols.`}
      </div>
      <ChartPanel
        filename="pnl-by-symbol"
        className=""
        data={() => ({ headers: ["symbol", "trades", "win_rate_pct", "pnl"], rows: ranked.map((r) => [r.name, r.trades, r.winRate, r.totalPnl]) })}
      >
        <div data-chart-box style={{ height, minHeight: height }}>
          <Plot
            data={[{
              type: "bar" as const,
              orientation: "h" as const,
              y: shown.map((r) => r.name),
              x: shown.map((r) => r.totalPnl),
              customdata: shown.map((r) => r.name),
              text: shown.map((r) => `${currency ? `${currency} ` : "$"}${money(r.totalPnl)} · ${r.trades.toLocaleString()} ${r.trades === 1 ? "trade" : "trades"} · win ${r.winRate.toFixed(0)}%`),
              hovertemplate: "%{text}<extra></extra>",
              textposition: "none" as const,
              marker: { color: shown.map((r) => (r.totalPnl >= 0 ? tokens.positive : tokens.negative)) },
            }]}
            layout={buildChartLayout(theme, {
              font: { color: tokens.textMuted, size: 10 },
              margin: { l: 50, r: 10, t: 5, b: 25 },
              xaxis: { zeroline: true, zerolinecolor: tokens.axis },
              // category: a symbol made of digits is a name, not a number.
              yaxis: { type: "category" as const, autorange: "reversed" as const, automargin: true },
              // The whole line answers the pointer, so a bar too short to see can be read and clicked.
              hovermode: "y" as const,
            })}
            config={{ responsive: true, displayModeBar: false }}
            style={{ width: "100%", height: "100%" }}
            onClick={(e: { points?: { customdata?: unknown }[] }) => {
              const symbol = e.points?.[0]?.customdata;
              if (typeof symbol === "string") onSelectSymbol?.(symbol);
            }}
          />
        </div>
      </ChartPanel>
    </section>
  );
}
