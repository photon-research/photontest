// Live equity against the backtest rerun over the same bars (daily report and
// paper results), in the shared ChartPanel frame.

import { useMemo } from "react";
import { Plot } from "@/plotly";
import ChartPanel from "@/components/common/ChartPanel";
import { useThemeStore } from "@/stores/themeStore";
import { buildChartLayout, tokensFor } from "@/constants/tokens";

interface Point {
  ts: string;
  live: number | null;
  backtest: number | null;
}

export default function LiveVsBacktestChart({
  points, filename, title, yTitle,
}: { points: Point[]; filename: string; title: string; yTitle: string }) {
  const theme = useThemeStore((s) => s.theme);
  const tokens = tokensFor(theme);
  const traces = useMemo(() => [
    {
      x: points.map((p) => p.ts), y: points.map((p) => p.live), type: "scatter" as const, mode: "lines" as const,
      name: "Live", line: { color: tokens.accent, width: 1.8 },
    },
    {
      x: points.map((p) => p.ts), y: points.map((p) => p.backtest), type: "scatter" as const, mode: "lines" as const,
      name: "Backtest rerun", line: { color: tokens.benchmark, width: 1.4, dash: "dot" as const },
    },
  ], [points, tokens]);

  if (points.length === 0) return <div className="text-mini text-slate-500 py-2">No equity series in the report</div>;

  // The titled panel fills its parent (h-full), so the height is set here.
  return (
    <div className="h-[260px]">
      <ChartPanel
        title={title}
        filename={filename}
        data={() => ({ headers: ["timestamp", "live", "backtest"], rows: points.map((p) => [p.ts, p.live, p.backtest]) })}
      >
        <Plot
          data={traces}
          layout={buildChartLayout(theme, {
            font: { color: tokens.textMuted, size: 10 },
            margin: { l: 60, r: 10, t: 5, b: 25 },
            showlegend: true,
            legend: { orientation: "h", x: 0, y: 1.08 },
            yaxis: { title: { text: yTitle } },
          })}
          config={{ responsive: true, displayModeBar: false }}
          style={{ width: "100%", height: "100%" }}
        />
      </ChartPanel>
    </div>
  );
}
