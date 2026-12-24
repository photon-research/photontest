// A small titled line chart for Exposure, the moving windows and Correlation: several
// named series on one date axis, an optional zero line, data CSV export.

import { Plot } from "@/plotly";
import ChartPanel from "@/components/common/ChartPanel";
import { useThemeStore } from "@/stores/themeStore";
import { buildChartLayout, tokensFor } from "@/constants/tokens";
import { downsampleXY } from "@/utils/downsample";
import { wideTable } from "@/utils/chartData";

export interface LineSeries {
  name: string;
  /** The column name in a saved file, where the screen says it differently. */
  fileName?: string;
  x: string[];
  y: (number | null)[];
  color: string;
}

interface Props {
  title: string;
  /** One line under the title saying what the numbers are. */
  note?: string;
  filename: string;
  series: LineSeries[];
  ySuffix?: string;
  zeroLine?: boolean;
  height?: number;
  testId?: string;
}

export default function LineChart({ title, note, filename, series, ySuffix, zeroLine, height = 170, testId }: Props) {
  const theme = useThemeStore((s) => s.theme);
  const tokens = tokensFor(theme);
  const drawn = series.filter((s) => s.y.some((v) => v !== null));
  const traces = drawn.map((s) => {
    // Gaps (null) stay gaps; only full runs of numbers are thinned.
    const numeric = s.y.every((v) => v !== null);
    const { x, y } = numeric ? downsampleXY(s.x, s.y as number[]) : { x: s.x, y: s.y };
    return {
      type: "scatter" as const,
      mode: "lines" as const,
      name: s.name,
      x,
      y,
      connectgaps: false,
      line: { color: s.color, width: 1.5 },
      hovertemplate: `${s.name}: %{y:.2f}${ySuffix ?? ""}<extra></extra>`,
    };
  });
  return (
    <section className="px-3 py-2 border-b border-slate-800" data-testid={testId} data-enlarge-root>
      <div className="text-tiny text-slate-400 font-medium">{title}</div>
      {note && <div className="text-mini text-slate-500 mb-1">{note}</div>}
      {drawn.length === 0 ? (
        <div className="py-4 text-mini text-slate-500">Not enough history in this period</div>
      ) : (
        <ChartPanel filename={filename} className="" data={() => wideTable("date", series.map((s) => ({ name: s.name, fileName: s.fileName, x: s.x, y: s.y })))}>
          <div data-chart-box style={{ height }}>
            <Plot
              data={traces}
              layout={buildChartLayout(theme, {
                font: { color: tokens.textMuted, size: 10 },
                margin: { l: 45, r: 10, t: 5, b: 25 },
                xaxis: { type: "date" as const, showgrid: true },
                yaxis: { showgrid: true, ticksuffix: ySuffix ?? "", zeroline: !!zeroLine, zerolinecolor: tokens.axis },
                hovermode: "x unified" as const,
                showlegend: true,
                legend: { orientation: "h" as const, x: 0, y: 1.12, font: { size: 10 } },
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
