// The right-hand chart panel of the comparison workbench and the strategy
// drill-down. One component for runs and strategies, three chart types:
// - period returns: non-cumulative Month / Quarter / Year bars;
// - metric bars: one bar per row for any engine metric;
// - scatter: X, Y and point-size metrics from the engine registry;
// and for runs a table of how alike they are.
// Every item keeps its fixed colour; clicking a bar or point focuses that row.
// The panel can be closed (the equity chart then takes the full width).

import { useMemo, useRef, useState } from "react";
import { X } from "lucide-react";
import type { PlotData } from "plotly.js";
import { Plot, Plotly } from "@/plotly";
import { buildChartLayout } from "@/constants/tokens";
import { useThemeStore } from "@/stores/themeStore";
import { metricMeta, type MetricColumnMeta, type ResolvedRegistry } from "@/utils/metricRegistry";
import type { SidePanelKind, SidePanelState } from "@/stores/compareStore";
import type { PeriodFreq } from "@/types/compare";
import { wideTable, type ChartTable } from "@/utils/chartData";
import { correlationMatrix, type SharedReturns } from "@/utils/strategyStats";
import StrategyCorrelationMatrix from "@/components/results/StrategyCorrelationMatrix";
import ChartPanel from "@/components/common/ChartPanel";
import { Segmented, type ChartHandle } from "./WorkbenchCharts";

type GraphDiv = Parameters<typeof Plotly.downloadImage>[0];

/** One row of the table as the panel sees it (a run, run × year, or strategy). */
export interface AnalysisItem {
  key: string;
  label: string;
  /** The name in a saved file, where the screen says it differently. */
  fileLabel?: string;
  color: string;
  focused: boolean;
  metrics: Record<string, number | null>;
}

/** Non-cumulative period returns (percent) of one item. */
export interface PeriodSeries {
  key: string;
  label: string;
  color: string;
  focused: boolean;
  periods: string[];
  values: (number | null)[];
}

const KIND_LABEL: Record<SidePanelKind, string> = { periods: "Period returns", metric: "Metric bars", scatter: "Scatter", correlation: "Correlation" };
const FREQ_LABEL: Record<PeriodFreq, string> = { M: "Month", Q: "Quarter", Y: "Year" };
// Export goes through the panel's menu, so no Plotly modebar.
const PLOT_CONFIG = { responsive: true, displayModeBar: false };
const MIN_POINT = 9;
const MAX_POINT = 34;

/** Plotly axis formatting by stored unit: percent for returns and volatility, plain for ratios. */
export function axisFormat(meta: MetricColumnMeta): { tickformat?: string; ticksuffix?: string } {
  switch (meta.unit) {
    case "fraction":
      return { tickformat: ".1%" };
    case "pct":
      return { ticksuffix: "%", tickformat: ".2~f" };
    case "money":
      return { tickformat: ",.0f" };
    case "int":
      return { tickformat: ",d" };
    case "count":
      return { tickformat: ",.1f" };
    default:
      return { tickformat: ".2~f" };
  }
}

/** Finite value of a metric, or null (missing and ±∞ cannot be plotted). */
export function plotValue(item: AnalysisItem, key: string): number | null {
  const v = item.metrics[key];
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

/** Marker diameters by |value|, area-proportional, MIN..MAX px; missing gets MIN. */
export function pointSizes(values: (number | null)[]): number[] {
  const max = Math.max(0, ...values.map((v) => (v === null ? 0 : Math.abs(v))));
  return values.map((v) => {
    if (v === null || max === 0) return MIN_POINT;
    return MIN_POINT + (MAX_POINT - MIN_POINT) * Math.sqrt(Math.abs(v) / max);
  });
}

function MetricSelect({
  registry,
  availableKeys,
  value,
  onChange,
  ariaLabel,
}: {
  registry: ResolvedRegistry;
  availableKeys: string[];
  value: string;
  onChange: (key: string) => void;
  ariaLabel: string;
}) {
  const keys = useMemo(() => {
    const available = new Set(availableKeys);
    const ordered = registry.metrics.map((m) => m.key).filter((k) => available.has(k));
    return ordered.includes(value) ? ordered : [value, ...ordered];
  }, [registry, availableKeys, value]);
  return (
    <select
      aria-label={ariaLabel}
      value={value}
      onChange={(e) => onChange(e.target.value)}
      className="max-w-[120px] rounded border border-slate-700 bg-slate-900 px-1 py-0 text-mini text-slate-200 [color-scheme:dark]"
    >
      {keys.map((k) => (
        <option key={k} value={k}>{metricMeta(registry, k).label}</option>
      ))}
    </select>
  );
}

const GUIDE = "https://github.com/photon-research/photontest/blob/main/docs/guides/PORTFOLIO_BOOKS.md#how-much-of-each-finished-run";

/** How alike the runs are, on the days all of them trade, and the closest pair. */
function RunCorrelation({ days, returns }: SharedReturns) {
  const { names, matrix } = correlationMatrix(returns);
  const every = names.length === 2 ? "both runs" : `all ${names.length} runs`;
  if (names.length < 2 || days.length < 20) {
    return (
      <p className="h-full flex items-center justify-center px-6 text-center text-tiny text-slate-500">
        {names.length < 2 ? "Select a second run to see how alike they are." : `Too few days to compare: ${every} trade on ${days.length} of them in this period.`}
      </p>
    );
  }
  const closest = names.flatMap((a, i) => names.slice(i + 1).map((b, k) => ({ a, b, r: matrix[i][i + 1 + k] }))).sort((x, y) => y.r - x.r)[0];
  return (
    <div className="h-full overflow-auto p-3 text-tiny text-slate-400 space-y-2">
      <StrategyCorrelationMatrix returnsByName={returns} label="Run correlation matrix" />
      {closest.r > 0.7 && <p className="text-slate-200">{closest.a} and {closest.b} are nearly the same bet: {closest.r.toFixed(2)}.</p>}
      <p>Daily returns on the {days.length.toLocaleString("en-US")} days that {every} trade, {days[0]} to {days[days.length - 1]}. Near 1: the same bet twice.</p>
      <p><a href={GUIDE} target="_blank" rel="noopener noreferrer" className="text-indigo-300 underline">How much money to each run</a></p>
    </div>
  );
}

interface Props {
  state: SidePanelState;
  onChange: (patch: Partial<SidePanelState>) => void;
  registry: ResolvedRegistry;
  items: AnalysisItem[];
  periodSeries: PeriodSeries[];
  freq: PeriodFreq;
  onFreqChange: (freq: PeriodFreq) => void;
  onFocusItem: (key: string) => void;
  chartRef: React.MutableRefObject<ChartHandle | null>;
  /** "runs" or "strategies", for empty-state text. */
  noun: string;
  /** The runs' returns on the days they share; without it there is no Correlation to choose. */
  correlation?: SharedReturns;
}

/** "strategies" -> "strategy", "runs" -> "run". */
function singular(noun: string): string {
  return noun.endsWith("ies") ? `${noun.slice(0, -3)}y` : noun.replace(/s$/, "");
}

export default function AnalysisPanel({
  state: chosen,
  onChange,
  registry,
  items,
  periodSeries,
  freq,
  onFreqChange,
  onFocusItem,
  chartRef,
  noun,
  correlation,
}: Props) {
  // The choice is shared with the strategies' view, which has no Correlation.
  const state: SidePanelState = chosen.kind === "correlation" && !correlation ? { ...chosen, kind: "periods" } : chosen;
  const alike = state.kind === "correlation" ? correlation : undefined;
  const theme = useThemeStore((s) => s.theme);
  const [sortByValue, setSortByValue] = useState(false);
  const graphRef = useRef<GraphDiv | null>(null);
  chartRef.current = {
    downloadPng: (filename) => {
      if (graphRef.current) void Plotly.downloadImage(graphRef.current, { format: "png", filename, width: 1400, height: 600 });
    },
  };

  const availableKeys = useMemo(
    () => [...new Set(items.flatMap((item) => Object.keys(item.metrics)))],
    [items],
  );
  const anyFocused = items.some((i) => i.focused) || periodSeries.some((s) => s.focused);

  const { traces, layout, empty } = useMemo(() => {
    if (state.kind === "periods") {
      let cats = [...new Set(periodSeries.flatMap((s) => s.periods))].sort();
      const maps = periodSeries.map((s) => new Map(s.periods.map((p, i) => [p, s.values[i] ?? null])));
      if (sortByValue && periodSeries.length > 0) {
        const anchorIndex = Math.max(0, periodSeries.findIndex((s) => s.focused));
        const anchor = maps[anchorIndex];
        cats = [...cats].sort((a, b) => (anchor.get(b) ?? -Infinity) - (anchor.get(a) ?? -Infinity));
      }
      return {
        empty: periodSeries.length === 0,
        traces: periodSeries.map((s, i): Partial<PlotData> => ({
          type: "bar",
          name: s.label,
          x: cats,
          y: cats.map((c) => maps[i].get(c) ?? null),
          marker: { color: s.color, opacity: s.focused || !anyFocused ? 1 : 0.7 },
          customdata: cats.map(() => s.key) as unknown as PlotData["customdata"],
          hovertemplate: `${s.label} %{x}: %{y:.2f}%<extra></extra>`,
        })),
        layout: buildChartLayout(theme, {
          margin: { l: 50, r: 10, t: 10, b: 40 },
          barmode: "group",
          bargap: 0.25,
          showlegend: false,
          // A category axis draws every label unless told otherwise; cap them so
          // years, quarters and months never run into each other in the panel.
          xaxis: { type: "category", categoryorder: "array", categoryarray: cats, tickangle: 0, nticks: freq === "Y" ? 8 : 6 },
          yaxis: { ticksuffix: "%", zeroline: true },
        }),
      };
    }
    if (state.kind === "metric") {
      const meta = metricMeta(registry, state.metric);
      const shown = items.filter((i) => plotValue(i, state.metric) !== null);
      const ordered = sortByValue
        ? [...shown].sort((a, b) => (plotValue(b, state.metric) ?? 0) - (plotValue(a, state.metric) ?? 0))
        : shown;
      return {
        empty: ordered.length === 0,
        traces: [{
          type: "bar",
          x: ordered.map((i) => i.label),
          y: ordered.map((i) => plotValue(i, state.metric)),
          marker: { color: ordered.map((i) => i.color), opacity: ordered.map((i) => (i.focused || !anyFocused ? 1 : 0.7)) },
          customdata: ordered.map((i) => [i.key, meta.format(plotValue(i, state.metric) as number)]) as unknown as PlotData["customdata"],
          hovertemplate: `%{x}<br>${meta.label}: %{customdata[1]}<extra></extra>`,
        } as Partial<PlotData>],
        layout: buildChartLayout(theme, {
          margin: { l: 55, r: 10, t: 10, b: 60 },
          showlegend: false,
          xaxis: { type: "category", automargin: true, tickfont: { size: 10 } },
          yaxis: { ...axisFormat(meta), title: { text: meta.label, font: { size: 10 } }, zeroline: true },
        }),
      };
    }
    const mx = metricMeta(registry, state.x);
    const my = metricMeta(registry, state.y);
    const ms = metricMeta(registry, state.size);
    const shown = items.filter((i) => plotValue(i, state.x) !== null && plotValue(i, state.y) !== null);
    const sizes = pointSizes(shown.map((i) => plotValue(i, state.size)));
    const fmt = (meta: MetricColumnMeta, v: number | null) => (v === null ? "—" : meta.format(v));
    return {
      empty: shown.length === 0,
      // One trace per item, so the legend lists each run or strategy in its colour.
      traces: shown.map((item, i): Partial<PlotData> => {
        const size = plotValue(item, state.size);
        return {
          type: "scatter",
          mode: "markers",
          name: item.label,
          x: [plotValue(item, state.x)],
          y: [plotValue(item, state.y)],
          marker: {
            color: item.color,
            size: sizes[i],
            // Hollow marker: the size metric is negative.
            symbol: size !== null && size < 0 ? "circle-open" : "circle",
            line: { width: item.focused ? 3 : 1.5, color: item.focused ? "#f8fafc" : item.color },
            opacity: item.focused || !anyFocused ? 0.95 : 0.6,
          },
          customdata: [[item.key, fmt(mx, plotValue(item, state.x)), fmt(my, plotValue(item, state.y)), fmt(ms, size)]] as unknown as PlotData["customdata"],
          hovertemplate:
            `<b>${item.label}</b><br>${mx.label}: %{customdata[1]}<br>${my.label}: %{customdata[2]}` +
            `<br>${ms.label}: %{customdata[3]}<extra></extra>`,
        };
      }),
      layout: buildChartLayout(theme, {
        margin: { l: 60, r: 10, t: 10, b: 40 },
        showlegend: true,
        // The legend sits at the bottom of the figure, below the x-axis title
        // (a paper-relative y put it over the title on short panels).
        legend: { orientation: "h", x: 0, yref: "container", y: 0, yanchor: "bottom", itemsizing: "constant", font: { size: 10 } },
        hovermode: "closest",
        xaxis: { ...axisFormat(mx), title: { text: mx.label, font: { size: 10 } }, zeroline: true, automargin: true },
        yaxis: { ...axisFormat(my), title: { text: my.label, font: { size: 10 } }, zeroline: true },
      }),
    };
  }, [state, items, periodSeries, registry, theme, freq, sortByValue, anyFocused]);

  const tableData = (): ChartTable => {
    if (alike) {
      const { names, matrix } = correlationMatrix(alike.returns);
      return { headers: ["run", ...names], rows: names.map((name, i) => [name, ...matrix[i]]) };
    }
    if (state.kind === "periods") {
      return wideTable("period", periodSeries.map((s) => ({ name: s.label, x: s.periods, y: s.values })));
    }
    if (state.kind === "metric") {
      const shown = items.filter((i) => plotValue(i, state.metric) !== null);
      return { headers: ["item", metricMeta(registry, state.metric).fileLabel], rows: shown.map((i) => [i.fileLabel ?? i.label, plotValue(i, state.metric)]) };
    }
    const keys = [state.x, state.y, state.size];
    return {
      headers: ["item", ...keys.map((k) => metricMeta(registry, k).fileLabel)],
      rows: items
        .filter((i) => plotValue(i, state.x) !== null && plotValue(i, state.y) !== null)
        .map((i) => [i.fileLabel ?? i.label, ...keys.map((k) => plotValue(i, k))]),
    };
  };

  const tools = (
    <>
      <Segmented
        ariaLabel="Panel chart type"
        options={["periods", "metric", "scatter", ...(correlation ? ["correlation"] : [])] as SidePanelKind[]}
        value={state.kind}
        onChange={(kind) => onChange({ kind })}
        label={(k) => KIND_LABEL[k]}
      />
      <button
        type="button"
        aria-label="Close chart panel"
        title="Close the panel (the equity chart takes the full width)"
        onClick={() => onChange({ open: false })}
        className="rounded p-0.5 text-slate-500 hover:text-slate-200 hover:bg-slate-800 cursor-pointer"
      >
        <X size={13} />
      </button>
    </>
  );

  const subTools = (
    <div className="flex flex-wrap items-center gap-1.5 px-3 py-1 border-b border-slate-800 text-mini text-slate-400">
      {state.kind === "periods" && (
        <>
          <Segmented
            ariaLabel="Return period"
            options={["M", "Q", "Y"] as const}
            value={freq}
            onChange={onFreqChange}
            label={(f) => FREQ_LABEL[f]}
          />
          <label className="ml-auto flex items-center gap-1 cursor-pointer">
            <input type="checkbox" checked={sortByValue} onChange={(e) => setSortByValue(e.target.checked)} />
            Sort by value
          </label>
        </>
      )}
      {state.kind === "metric" && (
        <>
          <span>metric</span>
          <MetricSelect registry={registry} availableKeys={availableKeys} value={state.metric} onChange={(metric) => onChange({ metric })} ariaLabel="Bar metric" />
          <label className="ml-auto flex items-center gap-1 cursor-pointer">
            <input type="checkbox" checked={sortByValue} onChange={(e) => setSortByValue(e.target.checked)} />
            Sort by value
          </label>
        </>
      )}
      {state.kind === "scatter" && (
        <>
          <span>X</span>
          <MetricSelect registry={registry} availableKeys={availableKeys} value={state.x} onChange={(x) => onChange({ x })} ariaLabel="Scatter X metric" />
          <span>Y</span>
          <MetricSelect registry={registry} availableKeys={availableKeys} value={state.y} onChange={(y) => onChange({ y })} ariaLabel="Scatter Y metric" />
          <span>size</span>
          <MetricSelect registry={registry} availableKeys={availableKeys} value={state.size} onChange={(size) => onChange({ size })} ariaLabel="Scatter size metric" />
          <span className="ml-auto text-slate-500" title="Point area follows the size metric; a hollow point means a negative value.">○ = negative</span>
        </>
      )}
    </div>
  );

  return (
    <ChartPanel
      // Four buttons leave no room for a title that repeats the pressed one.
      title={correlation ? <span className="sr-only">{KIND_LABEL[state.kind]}</span> : KIND_LABEL[state.kind]}
      tools={tools}
      filename={state.kind === "periods" ? `period-returns-${freq}` : state.kind === "metric" ? `metric-${state.metric}` : state.kind}
      data={tableData}
      picture={!alike}
    >
      <div className="h-full flex flex-col min-h-0">
        {!alike && subTools}
        <div className="flex-1 min-h-0" data-testid="analysis-panel" data-kind={state.kind} data-freq={freq} data-count={traces.length}>
          {alike ? <RunCorrelation {...alike} /> : empty ? (
            <div className="h-full flex items-center justify-center text-tiny text-slate-500">
              {items.length === 0 && periodSeries.length === 0 ? `Select ${noun} to chart them` : state.kind === "periods" ? "Loading period returns…" : "No values for this metric"}
            </div>
          ) : (
            <Plot
              data={traces as PlotData[]}
              layout={layout}
              config={PLOT_CONFIG}
              style={{ width: "100%", height: "100%" }}
              onInitialized={(_figure, graphDiv) => { graphRef.current = graphDiv as GraphDiv; }}
              onUpdate={(_figure, graphDiv) => { graphRef.current = graphDiv as GraphDiv; }}
              onClick={(event) => {
                const point = event.points?.[0] as { customdata?: unknown } | undefined;
                const data = point?.customdata;
                const key = Array.isArray(data) ? data[0] : data;
                if (typeof key === "string") onFocusItem(key);
              }}
            />
          )}
        </div>
      </div>
      <p className="sr-only">
        {alike ? "" : state.kind === "periods"
          ? `Bars are non-cumulative period returns, one colour per ${singular(noun)}.`
          : state.kind === "metric" ? `One bar per ${singular(noun)}.` : "Click a point to focus its row."}
      </p>
    </ChartPanel>
  );
}

/** Reopens the closed right-hand chart panel. */
export function ShowPanelButton({ onClick }: { onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      title="Show the panel (period returns, metric bars, scatter and, for runs, correlation)"
      className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-mini text-slate-400 hover:text-slate-200 cursor-pointer"
    >
      Panel ▸
    </button>
  );
}
