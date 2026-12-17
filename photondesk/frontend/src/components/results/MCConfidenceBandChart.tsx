import { useMemo } from "react";
import { Plot } from "@/plotly";
import type { PercentileCurves } from "@/types/analysis";
import { useThemeStore } from "@/stores/themeStore";
import { buildChartLayout, tokensFor } from "@/constants/tokens";
import ChartPanel from "@/components/common/ChartPanel";
import { wideTable, type XYSeries } from "@/utils/chartData";

interface Props {
  percentileCurves: PercentileCurves | null;
  originalCurve: number[] | null;
  xLabel: string;
}

export default function MCConfidenceBandChart({ percentileCurves, originalCurve, xLabel }: Props) {
  const theme = useThemeStore((s) => s.theme);
  const tokens = tokensFor(theme);

  const traces = useMemo(() => {
    if (!percentileCurves) return [];
    const x = Array.from({ length: percentileCurves.p50.length }, (_, i) => i);
    return [
      // p5 lower bound
      { x, y: percentileCurves.p5, type: "scatter" as const, mode: "lines" as const,
        name: "5-95th %ile", line: { color: "transparent", width: 0 }, showlegend: false },
      // p95 upper bound with fill to p5
      { x, y: percentileCurves.p95, type: "scatter" as const, mode: "lines" as const,
        name: "5-95th %ile", fill: "tonexty" as const,
        fillcolor: "rgba(99,102,241,0.1)", line: { color: "transparent", width: 0 } },
      // p25 lower bound
      { x, y: percentileCurves.p25, type: "scatter" as const, mode: "lines" as const,
        name: "25-75th %ile", line: { color: "transparent", width: 0 }, showlegend: false },
      // p75 upper bound with fill to p25
      { x, y: percentileCurves.p75, type: "scatter" as const, mode: "lines" as const,
        name: "25-75th %ile", fill: "tonexty" as const,
        fillcolor: "rgba(99,102,241,0.25)", line: { color: "transparent", width: 0 } },
      // p50 median
      { x, y: percentileCurves.p50, type: "scatter" as const, mode: "lines" as const,
        name: "Median", line: { color: tokens.accent, width: 2 } },
      // Original
      ...(originalCurve
        ? [{
            x: Array.from({ length: originalCurve.length }, (_, i) => i),
            y: originalCurve,
            type: "scatter" as const,
            mode: "lines" as const,
            name: "Original",
            line: { color: tokens.text, width: 2, dash: "dash" as const },
          }]
        : []),
    ];
  }, [percentileCurves, originalCurve, tokens]);

  if (!percentileCurves) {
    return (
      <div className="flex items-center justify-center py-8 text-tiny text-slate-500">
        No simulation data
      </div>
    );
  }

  return (
    <ChartPanel filename="mc-confidence-bands" className="h-[280px]" data={() => {
      const index = (n: number) => Array.from({ length: n }, (_, i) => i);
      const bands: XYSeries[] = (["p5", "p25", "p50", "p75", "p95"] as const).map((k) => ({
        name: k,
        x: index(percentileCurves[k].length),
        y: percentileCurves[k],
      }));
      if (originalCurve) bands.push({ name: "original", x: index(originalCurve.length), y: originalCurve });
      return wideTable(xLabel, bands);
    }}>
      <Plot
        data={traces}
        layout={buildChartLayout(theme, {
          font: { color: tokens.textMuted, size: 10 },
          margin: { l: 60, r: 20, t: 10, b: 40 },
          xaxis: { showgrid: true, title: { text: xLabel } },
          yaxis: { showgrid: true, title: { text: "Equity ($)" } },
          showlegend: true,
          legend: { x: 0, y: 1, font: { size: 10 } },
        })}
        config={{ responsive: true, displayModeBar: false }}
        style={{ width: "100%", height: "100%" }}
      />
    </ChartPanel>
  );
}
