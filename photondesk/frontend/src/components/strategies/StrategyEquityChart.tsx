// Per-strategy curves for the strategy drill-down, one fixed colour per strategy:
// - Stacked: each strategy's P&L stacked (RealTest "combined as area"), with the
//   book's P&L as a dashed line, so the gap shows unattributed P&L;
// - Normalized: growth of 100 at each strategy's returns;
// - Drawdown and Exposure (percent of the money the strategy sizes from);
// - Small multiples: one normalized panel per strategy.

import { useMemo, useRef } from "react";
import type { PlotData } from "plotly.js";
import { Plot, Plotly } from "@/plotly";
import { buildChartLayout, tokensFor } from "@/constants/tokens";
import { useThemeStore } from "@/stores/themeStore";
import { downsampleXY } from "@/utils/downsample";
import { falls, growth, type Earned } from "@/utils/returns";
import { Panel, Segmented, type ChartHandle } from "@/components/compare/WorkbenchCharts";
import { wideTable, type XYSeries } from "@/utils/chartData";
import type { StrategyEquityMode } from "@/stores/compareStore";
import type { ChartShade } from "@/components/compare/PeriodControl";

type GraphDiv = Parameters<typeof Plotly.downloadImage>[0];

export interface StrategySeries {
  key: string;
  label: string;
  color: string;
  focused: boolean;
  dates: string[];
  equity: number[];
  /** What it earned on the money it sizes from. */
  earned: Earned;
  /** Gross exposure per bar (percent), when loaded. */
  exposure?: { dates: string[]; values: number[] };
}

export interface BookSeries {
  label: string;
  fileLabel?: string;
  dates: string[];
  equity: number[];
}

const MODE_LABEL: Record<StrategyEquityMode, string> = {
  stacked: "Stacked",
  normalized: "Normalized",
  drawdown: "Drawdown",
  exposure: "Exposure",
  multiples: "Small multiples",
};

// Export goes through the panel's menu, so no Plotly modebar.
const PLOT_CONFIG = { responsive: true, displayModeBar: false };

const pnl = (equity: number[]): number[] => (equity.length ? equity.map((v) => v - equity[0]) : []);

export default function StrategyEquityChart({
  series,
  book,
  mode,
  modes,
  onModeChange,
  chartRef,
  extraTools,
  shade = null,
}: {
  series: StrategySeries[];
  /** The portfolio curve(s): a dashed reference line in Stacked mode. */
  book: BookSeries[];
  mode: StrategyEquityMode;
  /** Modes offered (Stacked only makes sense within one run). */
  modes: StrategyEquityMode[];
  onModeChange: (mode: StrategyEquityMode) => void;
  chartRef: React.MutableRefObject<ChartHandle | null>;
  extraTools?: React.ReactNode;
  /** The shaded window (OOS part or custom window), labelled. */
  shade?: ChartShade | null;
}) {
  const theme = useThemeStore((s) => s.theme);
  const tokens = tokensFor(theme);
  const graphRef = useRef<GraphDiv | null>(null);
  chartRef.current = {
    downloadPng: (filename) => {
      if (graphRef.current) void Plotly.downloadImage(graphRef.current, { format: "png", filename, width: 1400, height: 700 });
    },
  };
  const effective = modes.includes(mode) ? mode : modes[0];
  const anyFocused = series.some((s) => s.focused);

  // `series` holds the full-resolution values as drawn (the CSV export).
  const { traces, layout, series: fullSeries } = useMemo(() => {
    const out: Partial<PlotData>[] = [];
    const full: XYSeries[] = [];
    const width = (s: StrategySeries) => (s.focused ? 2.6 : 1.4);
    const dim = (s: StrategySeries) => (anyFocused && !s.focused ? 0.55 : 1);

    if (effective === "multiples") {
      const n = Math.max(1, series.length);
      const cols = n <= 2 ? n : n <= 4 ? 2 : 3;
      const rows = Math.ceil(n / cols);
      const axes: Record<string, unknown> = {};
      const annotations: unknown[] = [];
      const axisStyle = { gridcolor: tokens.grid, linecolor: tokens.axis, zerolinecolor: tokens.axis, tickfont: { color: tokens.textMuted, size: 9 } };
      series.forEach((s, i) => {
        const suffix = i === 0 ? "" : String(i + 1);
        const normalized = growth(s.earned);
        full.push({ name: s.label, x: s.dates, y: normalized });
        const sampled = downsampleXY(s.dates, normalized, 800);
        out.push({
          x: sampled.x,
          y: sampled.y,
          type: "scatter",
          mode: "lines",
          name: s.label,
          xaxis: `x${suffix}`,
          yaxis: `y${suffix}`,
          line: { color: s.color, width: width(s) },
          hovertemplate: `${s.label}: %{y:.1f}<extra></extra>`,
        } as Partial<PlotData>);
        axes[`xaxis${suffix}`] = { ...axisStyle, type: "date", showticklabels: i >= n - cols };
        axes[`yaxis${suffix}`] = { ...axisStyle };
        annotations.push({
          text: s.label,
          xref: `x${suffix} domain`,
          yref: `y${suffix} domain`,
          x: 0.02,
          y: 0.98,
          xanchor: "left",
          yanchor: "top",
          showarrow: false,
          font: { size: 10, color: s.color },
        });
      });
      return {
        traces: out,
        series: full,
        layout: buildChartLayout(theme, {
          margin: { l: 45, r: 10, t: 10, b: 25 },
          showlegend: false,
          grid: { rows, columns: cols, pattern: "independent", xgap: 0.06, ygap: 0.12 },
          annotations,
          ...axes,
        }),
      };
    }

    // Stacked areas need the same x points in every series: thin by one stride.
    const stride = (n: number) => Math.max(1, Math.ceil(n / 3000));
    const thin = <X,>(x: X[], y: (number | null)[]) => {
      const step = stride(x.length);
      if (step === 1) return { x, y };
      const keep = x.map((_, i) => i).filter((i) => i % step === 0 || i === x.length - 1);
      return { x: keep.map((i) => x[i]), y: keep.map((i) => y[i]) };
    };
    for (const s of series) {
      let x = s.dates;
      let y: (number | null)[];
      if (effective === "stacked") y = pnl(s.equity);
      else if (effective === "drawdown") y = falls(growth(s.earned), s.earned.added);
      else if (effective === "exposure") {
        if (!s.exposure) continue;
        x = s.exposure.dates;
        y = s.exposure.values;
      } else y = growth(s.earned);
      full.push({ name: s.label, x, y });
      const sampled = effective === "stacked" ? thin(x, y) : downsampleXY(x, y);
      out.push({
        x: sampled.x,
        y: sampled.y,
        type: "scatter",
        mode: "lines",
        name: s.label,
        line: { color: s.color, width: effective === "stacked" ? 0.8 : width(s) },
        opacity: dim(s),
        ...(effective === "stacked"
          ? { stackgroup: "strategies", fillcolor: `${s.color}${s.focused || !anyFocused ? "b3" : "55"}` }
          : {}),
        hovertemplate: `${s.label}: %{y:,.2f}${effective === "drawdown" || effective === "exposure" ? "%" : ""}<extra></extra>`,
      } as Partial<PlotData>);
    }
    if (effective === "stacked") {
      for (const b of book) {
        const bookPnl = pnl(b.equity);
        full.push({ name: b.label, fileName: b.fileLabel, x: b.dates, y: bookPnl });
        const sampled = thin(b.dates, bookPnl);
        out.push({
          x: sampled.x,
          y: sampled.y,
          type: "scatter",
          mode: "lines",
          name: b.label,
          line: { color: tokens.text, width: 1.4, dash: "dash" },
          hovertemplate: `${b.label}: %{y:,.0f}<extra></extra>`,
        });
      }
    }
    const lastDate = series.reduce((max, s) => (s.dates.length && s.dates[s.dates.length - 1] > max ? s.dates[s.dates.length - 1] : max), "");
    const shown = shade && lastDate > shade.from ? shade : null;
    const yTitle = {
      stacked: "P&L",
      normalized: "Growth of 100",
      drawdown: "Drawdown %",
      exposure: "Gross exposure %",
      multiples: "",
    }[effective];
    return {
      traces: out,
      series: full,
      layout: buildChartLayout(theme, {
        margin: { l: 60, r: 15, t: 10, b: 30 },
        showlegend: true,
        legend: { orientation: "h", x: 0, y: 1.1, font: { size: 10 } },
        hovermode: "x unified",
        xaxis: { type: "date" },
        shapes: shown
          ? [{ type: "rect", xref: "x", yref: "paper", x0: shown.from, x1: shown.to && shown.to < lastDate ? shown.to : lastDate, y0: 0, y1: 1, fillcolor: tokens.accent, opacity: 0.08, line: { width: 0 }, layer: "below" }]
          : [],
        annotations: shown
          ? [{ x: shown.from, y: 1, xref: "x", yref: "paper", text: shown.label, showarrow: false, xanchor: "left", yanchor: "top", font: { size: 10, color: tokens.textMuted } }]
          : [],
        yaxis: {
          title: { text: yTitle, font: { size: 10 } },
          ticksuffix: effective === "drawdown" || effective === "exposure" ? "%" : "",
          tickformat: effective === "stacked" ? ",.0f" : undefined,
        },
      }),
    };
  }, [series, book, effective, theme, tokens, anyFocused, shade]);

  const missingExposure = effective === "exposure" && series.some((s) => !s.exposure);

  return (
    <Panel
      title={effective === "stacked" ? "Contribution by strategy" : "Equity by strategy"}
      filename={`strategies-${effective}`}
      data={() => wideTable("date", fullSeries)}
      tools={(
        <>
          <Segmented ariaLabel="Strategy chart type" options={modes} value={effective} onChange={onModeChange} label={(m) => MODE_LABEL[m]} />
          {extraTools}
        </>
      )}
    >
      {series.length === 0 ? (
        <div className="h-full flex items-center justify-center text-tiny text-slate-500">No strategy curves to show</div>
      ) : (
        <div className="h-full relative" data-testid="strategy-equity" data-mode={effective} data-count={traces.length}>
          {missingExposure && <div className="absolute right-3 top-1 z-10 text-mini text-slate-500">Loading exposure…</div>}
          <Plot
            data={traces as PlotData[]}
            layout={layout}
            config={PLOT_CONFIG}
            style={{ width: "100%", height: "100%" }}
            onInitialized={(_figure, graphDiv) => { graphRef.current = graphDiv as GraphDiv; }}
            onUpdate={(_figure, graphDiv) => { graphRef.current = graphDiv as GraphDiv; }}
          />
        </div>
      )}
    </Panel>
  );
}
