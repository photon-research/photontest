// Workbench charts: equity (cumulative / log / drawdown / exposure); the
// right-hand panel lives in AnalysisPanel. Each run keeps its fixed
// colour; the focused run is drawn thicker; hidden runs are left out.

import { useMemo, useRef, useState } from "react";
import ChartPanel from "@/components/common/ChartPanel";
import { wideTable, type ChartTable, type XYSeries } from "@/utils/chartData";
import type { PlotData } from "plotly.js";
import { Plot, Plotly } from "@/plotly";
import { buildChartLayout, tokensFor } from "@/constants/tokens";
import { useThemeStore } from "@/stores/themeStore";
import { downsampleXY } from "@/utils/downsample";
import { extractRelayoutRange } from "@/utils/normalize";
import { falls, growth, type Earned } from "@/utils/returns";
import type { EquityMode } from "@/stores/compareStore";
import { EQUITY_MODES } from "@/stores/compareStore";
import type { RunExposure } from "@/types/compare";
import type { ChartShade } from "./PeriodControl";

export interface ChartRun {
  runId: string;
  label: string;
  color: string;
  dates: string[];
  earned: Earned;
  focused: boolean;
}

export interface BenchmarkCurve {
  label: string;
  dates: string[];
  earned: Earned;
}

type GraphDiv = Parameters<typeof Plotly.downloadImage>[0];

export interface ChartHandle {
  downloadPng: (filename: string) => void;
}

const MODE_LABEL: Record<EquityMode, string> = {
  cumulative: "Cumulative",
  log: "Log",
  drawdown: "Drawdown",
  exposure: "Exposure",
};

// Export goes through the panel's menu, so no Plotly modebar.
const PLOT_CONFIG = { responsive: true, displayModeBar: false };

export function Segmented<T extends string>({
  options,
  value,
  onChange,
  label,
  ariaLabel,
}: {
  options: readonly T[];
  value: T;
  onChange: (value: T) => void;
  label: (value: T) => string;
  ariaLabel: string;
}) {
  return (
    <div role="radiogroup" aria-label={ariaLabel} className="inline-flex rounded border border-slate-700 overflow-hidden">
      {options.map((option) => (
        <button
          key={option}
          type="button"
          role="radio"
          aria-checked={value === option}
          onClick={() => onChange(option)}
          className={`px-2 py-0.5 text-mini font-medium cursor-pointer border-r border-slate-700 last:border-r-0 ${
            value === option ? "bg-indigo-600 text-white" : "bg-slate-900 text-slate-400 hover:text-slate-200"
          }`}
        >
          {label(option)}
        </button>
      ))}
    </div>
  );
}

/** A titled ChartPanel (bordered, small header, export menu). */
export function Panel({
  title,
  tools,
  filename,
  data,
  children,
}: {
  title: string;
  tools?: React.ReactNode;
  /** Export file name without extension; defaults to the title. */
  filename?: string;
  data?: () => ChartTable;
  children: React.ReactNode;
}) {
  return (
    <ChartPanel
      title={title}
      tools={tools}
      filename={filename ?? title.toLowerCase().replace(/[^a-z0-9]+/g, "-")}
      data={data}
    >
      {children}
    </ChartPanel>
  );
}

function rangeShape(start: string, end: string, color: string) {
  return {
    type: "rect" as const,
    xref: "x" as const,
    yref: "paper" as const,
    x0: start,
    x1: end,
    y0: 0,
    y1: 1,
    fillcolor: color,
    opacity: 0.08,
    line: { width: 0 },
    layer: "below" as const,
  };
}

export function EquityChart({
  runs,
  benchmarks,
  mode,
  onModeChange,
  exposures,
  shade,
  chartRef,
  extraTools,
}: {
  runs: ChartRun[];
  benchmarks: BenchmarkCurve[];
  mode: EquityMode;
  onModeChange: (mode: EquityMode) => void;
  exposures: Map<string, RunExposure>;
  shade: ChartShade | null;
  chartRef: React.MutableRefObject<ChartHandle | null>;
  /** Extra header tools, e.g. the button that reopens a closed side panel. */
  extraTools?: React.ReactNode;
}) {
  const theme = useThemeStore((s) => s.theme);
  const tokens = tokensFor(theme);
  const [viewRange, setViewRange] = useState<[string, string] | null>(null);
  const graphRef = useRef<GraphDiv | null>(null);
  chartRef.current = {
    downloadPng: (filename) => {
      if (graphRef.current) void Plotly.downloadImage(graphRef.current, { format: "png", filename, width: 1400, height: 600 });
    },
  };

  // Full-resolution series as drawn (the CSV export); traces are downsampled.
  const { series, traces } = useMemo(() => {
    const out: Partial<PlotData>[] = [];
    const full: XYSeries[] = [];
    // Growth of 100, or the falls of the shown part, from the first shown bar on.
    const drawn = (dates: string[], line: Earned) => {
      const from = viewRange ? dates.findIndex((d) => d >= viewRange[0]) : -1;
      if (mode === "drawdown") return from < 0 ? falls(growth(line), line.added) : [...Array<number>(from + 1).fill(0), ...falls(growth(line, from + 1), line.added)];
      const grown = growth(line);
      const level = grown[from];
      return level ? grown.map((v) => (v === null ? null : line.added ? v - level + 100 : (v * 100) / level)) : grown;
    };
    for (const run of runs) {
      let x = run.dates;
      let y: (number | null)[];
      if (mode === "exposure") {
        const exposure = exposures.get(run.runId);
        if (!exposure) continue;
        x = exposure.dates;
        y = exposure.exposure;
      } else {
        y = drawn(run.dates, run.earned);
      }
      full.push({ name: run.label, x, y });
      const sampled = downsampleXY(x, y);
      out.push({
        x: sampled.x,
        y: sampled.y,
        type: "scatter",
        mode: "lines",
        name: run.label,
        line: { color: run.color, width: run.focused ? 2.6 : 1.4 },
        opacity: runs.some((r) => r.focused) && !run.focused ? 0.75 : 1,
        hovertemplate: `${run.label}: %{y:.2f}${mode === "cumulative" || mode === "log" ? "" : "%"}<extra></extra>`,
      });
    }
    if (mode !== "exposure") {
      for (const bench of benchmarks) {
        const y = drawn(bench.dates, bench.earned);
        full.push({ name: bench.label, x: bench.dates, y });
        const sampled = downsampleXY(bench.dates, y);
        out.push({
          x: sampled.x,
          y: sampled.y,
          type: "scatter",
          mode: "lines",
          name: bench.label,
          line: { color: tokens.benchmark, width: 1.2, dash: "dash" },
        });
      }
    }
    return { series: full, traces: out };
  }, [runs, benchmarks, mode, exposures, viewRange, tokens.benchmark]);

  const lastDate = useMemo(
    () => runs.reduce((max, r) => (r.dates.length && r.dates[r.dates.length - 1] > max ? r.dates[r.dates.length - 1] : max), ""),
    [runs],
  );

  const layout = useMemo(() => {
    const yTitle = mode === "drawdown" ? "Drawdown %" : mode === "exposure" ? "Gross exposure %" : "Growth of 100";
    const shown = shade && lastDate > shade.from ? shade : null;
    const base = buildChartLayout(theme, {
      margin: { l: 55, r: 15, t: 10, b: 30 },
      showlegend: true,
      legend: { orientation: "h", x: 0, y: 1.08, font: { size: 10 } },
      hovermode: "x unified",
      xaxis: { type: "date", ...(viewRange ? { range: viewRange, autorange: false } : {}) },
      yaxis: { type: mode === "log" ? "log" : "linear", title: { text: yTitle, font: { size: 10 } }, ticksuffix: mode === "drawdown" || mode === "exposure" ? "%" : "" },
      shapes: shown ? [rangeShape(shown.from, shown.to && shown.to < lastDate ? shown.to : lastDate, tokens.accent)] : [],
      annotations: shown
        ? [{ x: shown.from, y: 1, xref: "x", yref: "paper", text: shown.label, showarrow: false, xanchor: "left", yanchor: "top", font: { size: 10, color: tokens.textMuted } }]
        : [],
    });
    return base;
  }, [theme, mode, viewRange, shade, lastDate, tokens.accent, tokens.textMuted]);

  const missingExposure = mode === "exposure" && runs.some((r) => !exposures.has(r.runId));

  return (
    <Panel
      title="Equity"
      filename={`equity-${mode}`}
      data={() => wideTable("date", series)}
      tools={(
        <>
          <Segmented
            ariaLabel="Equity chart type"
            options={EQUITY_MODES}
            value={mode}
            onChange={onModeChange}
            label={(m) => MODE_LABEL[m]}
          />
          {extraTools}
        </>
      )}
    >
      {runs.length === 0 ? (
        <div className="h-full flex items-center justify-center text-tiny text-slate-500">Select runs to chart them</div>
      ) : (
        <div className="h-full relative" data-testid="workbench-equity" data-mode={mode} data-count={traces.length}>
          {missingExposure && (
            <div className="absolute right-3 top-1 z-10 text-mini text-slate-500">Loading exposure…</div>
          )}
          <Plot
            data={traces as PlotData[]}
            layout={layout}
            config={PLOT_CONFIG}
            style={{ width: "100%", height: "100%" }}
            onInitialized={(_figure, graphDiv) => { graphRef.current = graphDiv as GraphDiv; }}
            onUpdate={(_figure, graphDiv) => { graphRef.current = graphDiv as GraphDiv; }}
            onRelayout={(event) => {
              const range = extractRelayoutRange(event as Record<string, unknown>);
              if (range !== undefined) setViewRange(range);
            }}
          />
        </div>
      )}
    </Panel>
  );
}
