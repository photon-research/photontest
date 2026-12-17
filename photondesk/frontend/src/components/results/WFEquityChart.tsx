import { useMemo } from "react";
import { Plot } from "@/plotly";
import type { PlotData } from "plotly.js";
import type { WFWindow } from "@/types/analysis";
import { useThemeStore } from "@/stores/themeStore";
import { buildChartLayout, tokensFor } from "@/constants/tokens";
import ChartPanel from "@/components/common/ChartPanel";
import { wideTable } from "@/utils/chartData";

interface Props {
  oosEquity: { dates: string[]; values: number[] } | null;
  fullSampleEquity: { dates: string[]; values: number[] } | null;
  windows: WFWindow[];
  oosLabel?: string;
}

export default function WFEquityChart({
  oosEquity,
  fullSampleEquity,
  windows,
  oosLabel = "Rolling OOS",
}: Props) {
  const theme = useThemeStore((s) => s.theme);
  const tokens = tokensFor(theme);

  const { traces, shapes } = useMemo(() => {
    if (!oosEquity) return { traces: [], shapes: [] };

    const t: Partial<PlotData>[] = [
      {
        x: oosEquity.dates,
        y: oosEquity.values,
        type: "scatter" as const,
        mode: "lines" as const,
        name: oosLabel,
        line: { color: tokens.accent, width: 2 },
      },
    ];

    if (fullSampleEquity) {
      t.push({
        x: fullSampleEquity.dates,
        y: fullSampleEquity.values,
        type: "scatter" as const,
        mode: "lines" as const,
        name: "Full Sample",
        line: { color: tokens.benchmark, width: 1.5, dash: "dash" as const },
      });
    }

    const s = windows.map((w) => ({
      type: "rect" as const,
      xref: "x" as const,
      yref: "paper" as const,
      x0: w.oos_start,
      x1: w.oos_end,
      y0: 0,
      y1: 1,
      fillcolor: w.profitable ? `${tokens.positive}14` : `${tokens.negative}14`,
      line: { width: 0 },
    }));

    return { traces: t, shapes: s };
  }, [oosEquity, fullSampleEquity, windows, oosLabel, tokens]);

  if (!oosEquity) {
    return (
      <div className="flex items-center justify-center py-8 text-tiny text-slate-500">
        No rolling OOS data
      </div>
    );
  }

  return (
    <ChartPanel
      filename="walk-forward-equity"
      className="h-[280px]"
      data={() => wideTable("date", [
        { name: oosLabel, x: oosEquity.dates, y: oosEquity.values },
        ...(fullSampleEquity ? [{ name: "Full Sample", x: fullSampleEquity.dates, y: fullSampleEquity.values }] : []),
      ])}
    >
      <Plot
        data={traces}
        layout={buildChartLayout(theme, {
          font: { color: tokens.textMuted, size: 10 },
          margin: { l: 60, r: 20, t: 10, b: 30 },
          xaxis: { showgrid: true },
          yaxis: { showgrid: true, title: { text: "Equity ($)" } },
          showlegend: true,
          legend: { x: 0, y: 1, font: { size: 10 } },
          shapes,
        })}
        config={{ responsive: true, displayModeBar: false }}
        style={{ width: "100%", height: "100%" }}
      />
    </ChartPanel>
  );
}
