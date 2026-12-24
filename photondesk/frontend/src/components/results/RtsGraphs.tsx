// An RTS Test's authored `Graphs:` series, one chart per series with a line per
// reporting scope (strategy, StatsGroup, Combined), from the stats table run_rts
// builds. The default Equity/Drawdown/Daily series are left to the normal views.

import { useMemo } from "react";
import { Plot } from "@/plotly";
import { buildChartLayout, colorForIndex, tokensFor } from "@/constants/tokens";
import { useThemeStore } from "@/stores/themeStore";
import { useSettingsStore } from "@/stores/settingsStore";
import ChartPanel from "@/components/common/ChartPanel";
import { wideTable } from "@/utils/chartData";
import type { RtsTable } from "@/types/run";

const DEFAULT_GRAPHS = new Set(["Date", "Strategy", "Equity", "Drawdown", "Daily"]);

/** RealTest's M/D/YY report date as YYYY-MM-DD (two-digit years pivot like Python's %y). */
function isoDate(value: unknown): string {
  const match = /^(\d{1,2})\/(\d{1,2})\/(\d{2})$/.exec(String(value));
  if (!match) return String(value);
  const year = Number(match[3]);
  return `${year < 69 ? 2000 + year : 1900 + year}-${match[1].padStart(2, "0")}-${match[2].padStart(2, "0")}`;
}

export default function RtsGraphs({ stats }: { stats: RtsTable }) {
  const theme = useThemeStore((s) => s.theme);
  const colorBlindSafe = useSettingsStore((s) => s.colorBlindSafe);
  const tokens = tokensFor(theme);
  const graphs = useMemo(() => {
    const dateAt = stats.columns.indexOf("Date");
    const scopeAt = stats.columns.indexOf("Strategy");
    const scopes = [...new Set(stats.rows.map((row) => String(row[scopeAt])))];
    return stats.columns.flatMap((name, column) => DEFAULT_GRAPHS.has(name) ? [] : [{
      name,
      series: scopes.map((scope) => {
        const rows = stats.rows.filter((row) => String(row[scopeAt]) === scope);
        return {
          name: scope,
          x: rows.map((row) => isoDate(row[dateAt])),
          y: rows.map((row) => (typeof row[column] === "number" ? (row[column] as number) : null)),
        };
      }),
    }]);
  }, [stats]);
  if (graphs.length === 0) return null;
  return (
    <div className="flex flex-col gap-2 px-3 py-2" data-testid="rts-graphs">
      {graphs.map((graph) => (
        <div key={graph.name} className="h-[180px]">
        <ChartPanel
          title={graph.name}
          filename={`rts-graph-${graph.name}`}
          data={() => wideTable("date", graph.series)}
        >
          <Plot
            data={graph.series.map((s, i) => ({
              x: s.x,
              y: s.y,
              type: "scatter" as const,
              mode: "lines" as const,
              name: s.name === "Combined" ? "Account" : s.name,
              line: { color: colorForIndex(i, colorBlindSafe), width: 1.5 },
            }))}
            layout={buildChartLayout(theme, {
              font: { color: tokens.textMuted, size: 10 },
              margin: { l: 50, r: 10, t: 5, b: 25 },
              showlegend: graph.series.length > 1,
              legend: { x: 0, y: 1, font: { size: 10 } },
            })}
            config={{ responsive: true, displayModeBar: false }}
            style={{ width: "100%", height: "100%" }}
          />
        </ChartPanel>
        </div>
      ))}
    </div>
  );
}
