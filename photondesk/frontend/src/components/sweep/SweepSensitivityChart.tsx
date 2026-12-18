import { useMemo, useRef } from "react";
import type { PlotData } from "plotly.js";
import { useThemeStore } from "@/stores/themeStore";
import { buildChartLayout, tokensFor } from "@/constants/tokens";
import { metricLabel } from "@/utils/metricFormat";
import { buildSensitivity } from "@/utils/sweepSensitivity";
import type { SweepRunResult } from "@/types/sweep";
import { usePlotlyResize } from "@/hooks/usePlotlyResize";
import { Plot } from "@/plotly";
import ChartPanel from "@/components/common/ChartPanel";
import { gridTable, type ChartTable } from "@/utils/chartData";

interface Props {
  runs: SweepRunResult[];
  /** Swept parameter paths, in the order declared in the sweep spec. */
  paramPaths: string[];
  /** The objective metric (the sweep's sort_by) to chart sensitivity against. */
  metric: string;
}

/**
 * Sensitivity view for a sweep: how the objective metric responds to the swept
 * parameter(s). One param -> line; two -> heatmap; otherwise a short note that
 * there is no low-dimensional view (the table still has every combination).
 */
export default function SweepSensitivityChart({ runs, paramPaths, metric }: Props) {
  const chartContainerRef = useRef<HTMLDivElement>(null);
  usePlotlyResize(chartContainerRef);
  const theme = useThemeStore((s) => s.theme);
  const tokens = tokensFor(theme);
  const sens = useMemo(() => buildSensitivity(runs, paramPaths, metric), [runs, paramPaths, metric]);
  const label = metricLabel(metric);

  if (sens.kind === "none") {
    return (
      <div className="px-3 py-2 border-b border-slate-800 text-mini text-slate-500">
        Sensitivity view is available for sweeps over 1 or 2 parameters. See the table below for all combinations.
      </div>
    );
  }

  return (
    <div ref={chartContainerRef} className="px-3 py-2 border-b border-slate-800" data-enlarge-root>
      <div className="text-tiny text-slate-400 font-medium mb-1">
        {label} sensitivity
      </div>
      <ChartPanel
        filename={`sweep-sensitivity-${metric}`}
        className="h-[200px]"
        data={(): ChartTable => sens.kind === "line"
          ? { headers: [sens.paramLabel, label], rows: sens.x.map((x, i) => [x, sens.y[i]]) }
          : gridTable(`${sens.yLabel} \\ ${sens.xLabel}`, sens.x, sens.y, sens.z)}
      >
        {sens.kind === "line" ? (
          <Plot
            data={[{
              type: "scatter" as const,
              mode: "lines+markers" as const,
              x: sens.x,
              y: sens.y,
              line: { color: tokens.accent, width: 1.5 },
              marker: { color: tokens.accent, size: 6 },
              hovertemplate: `${sens.paramLabel}=%{x}<br>${label}=%{y:.4g}<extra></extra>`,
            } as unknown as PlotData]}
            layout={buildChartLayout(theme, {
              font: { color: tokens.textMuted, size: 10 },
              margin: { l: 45, r: 10, t: 5, b: 35 },
              showlegend: false,
              xaxis: { title: { text: sens.paramLabel }, type: "category" as const },
              yaxis: { title: { text: label } },
            })}
            config={{ responsive: true, displayModeBar: false }}
            style={{ width: "100%", height: "100%" }}
          />
        ) : (
          <Plot
            data={[{
              type: "heatmap" as const,
              x: sens.x,
              y: sens.y,
              z: sens.z,
              colorscale: [[0, tokens.negative], [0.5, tokens.surfaceAlt], [1, tokens.positive]],
              hovertemplate: `${sens.xLabel}=%{x}<br>${sens.yLabel}=%{y}<br>${label}=%{z:.4g}<extra></extra>`,
              colorbar: { thickness: 8, tickfont: { color: tokens.textMuted, size: 9 } },
            } as unknown as PlotData]}
            layout={buildChartLayout(theme, {
              font: { color: tokens.textMuted, size: 10 },
              // Top margin keeps the colour bar clear of the corner export button.
              margin: { l: 50, r: 10, t: 22, b: 35 },
              xaxis: { title: { text: sens.xLabel }, type: "category" as const },
              yaxis: { title: { text: sens.yLabel }, type: "category" as const },
            })}
            config={{ responsive: true, displayModeBar: false }}
            style={{ width: "100%", height: "100%" }}
          />
        )}
      </ChartPanel>
    </div>
  );
}
