// Live against the backtest over the same bars (Today and the daily report), in the shared ChartPanel frame.

import { useMemo } from "react";
import { Plot } from "@/plotly";
import ChartPanel from "@/components/common/ChartPanel";
import { useThemeStore } from "@/stores/themeStore";
import { buildChartLayout, tokensFor } from "@/constants/tokens";

interface Point {
  ts: string;
  live: number | null;
  backtest: number | null;
  /** False marks a day that could not be compared. */
  compared?: boolean;
}

export default function LiveVsBacktestChart({
  points, filename, title, yTitle, selected, onPick,
}: {
  points: Point[]; filename: string; title: string; yTitle: string;
  /** The day shown, and what a click on another one does. */
  selected?: string | null; onPick?: (ts: string) => void;
}) {
  const theme = useThemeStore((s) => s.theme);
  const tokens = tokensFor(theme);
  const mode = onPick ? "lines+markers" as const : "lines" as const; // a day is a point to click
  const traces = useMemo(() => {
    const skipped = points.filter((p) => p.compared === false);
    return [
      {
        x: points.map((p) => p.ts), y: points.map((p) => p.live), type: "scatter" as const, mode,
        name: "Live", customdata: points.map((p) => p.ts), marker: { size: 5 }, line: { color: tokens.accent, width: 1.8 },
      },
      {
        x: points.map((p) => p.ts), y: points.map((p) => p.backtest), type: "scatter" as const, mode,
        name: "Backtest", customdata: points.map((p) => p.ts), marker: { size: 4 }, line: { color: tokens.benchmark, width: 1.4, dash: "dot" as const },
      },
      ...(skipped.length > 0 ? [{
        x: skipped.map((p) => p.ts), y: skipped.map((p) => p.live), type: "scatter" as const, mode: "markers" as const,
        name: "Not compared", customdata: skipped.map((p) => p.ts),
        marker: { size: 11, symbol: "x-thin-open", color: tokens.text, line: { width: 2, color: tokens.text } },
      }] : []),
    ];
  }, [points, mode, tokens]);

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
            margin: { l: 60, r: 10, t: 5, b: 35 },
            showlegend: true,
            legend: { orientation: "h", x: 0, y: 1.08 },
            yaxis: { title: { text: yTitle } },
            ...(selected ? { shapes: [{
              type: "line", x0: selected, x1: selected, yref: "paper", y0: 0, y1: 1, line: { color: tokens.axis, width: 1 },
            }] } : {}),
          })}
          onClick={(e: { points?: { customdata?: unknown }[] }) => {
            const ts = e.points?.[0]?.customdata;
            if (typeof ts === "string") onPick?.(ts);
          }}
          config={{ responsive: true, displayModeBar: false }}
          style={{ width: "100%", height: "100%" }}
        />
      </ChartPanel>
    </div>
  );
}
