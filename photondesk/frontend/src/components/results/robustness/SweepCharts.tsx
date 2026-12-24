// The Robustness charts of one script sweep. Every chart marks the script as
// written: a dashed line, a ring or a bright line.

import { useMemo } from "react";
import { Plot } from "@/plotly";
import { buildChartLayout, colorForIndex, tokensFor } from "@/constants/tokens";
import { useThemeStore } from "@/stores/themeStore";
import ChartPanel from "@/components/common/ChartPanel";
import { formatMetric, metricLabel, normalizeDisplayMetrics } from "@/utils/metricFormat";
import { axisPosition, numberLabel, pctFromWritten, percentile } from "@/utils/scriptSweepStats";
import type { ScriptJobRow, ScriptMetric, ScriptMetrics, ScriptSweepAnalysis } from "@/types/scriptSweep";

const config = { responsive: true, displayModeBar: false };
const plotStyle = { width: "100%", height: "100%" };
const margin = { l: 55, r: 15, t: 10, b: 40 };

/** A metric as the stat cards show it (legacy MAR rescaled); null when missing. */
export function shownMetric(metrics: ScriptMetrics | undefined, metric: ScriptMetric): number | null {
  const v = normalizeDisplayMetrics(metrics ?? null)[metric];
  return v === undefined ? null : v;
}

/** Axis tick format for a metric: percents for fractions, plain otherwise. */
function axisFormat(metric: ScriptMetric): Record<string, unknown> {
  return metric === "CAGR" ? { tickformat: ".1%" } : metric === "MaxDD" ? { ticksuffix: "%" } : {};
}

function useChartTheme() {
  const theme = useThemeStore((s) => s.theme);
  return { theme, tokens: tokensFor(theme) };
}

const vline = (x: number, color: string) => ({
  type: "line", xref: "x", yref: "paper", x0: x, x1: x, y0: 0, y1: 1, line: { color, width: 1.5, dash: "dash" },
});

/** One curve per swept number: the metric against the change from the written value, on one shared scale. */
export function NumberCurves({ analysis, written, metric }: { analysis: ScriptSweepAnalysis; written: Record<string, number>; metric: ScriptMetric }) {
  const { theme, tokens } = useChartTheme();
  const series = useMemo(() => Object.entries(analysis.number_curves).flatMap(([name, points]) => {
    const base = written[name];
    if (base === undefined || points.length < 2) return [];
    const sorted = [...points].sort((a, b) => a.value - b.value);
    return [{ name, x: sorted.map((p) => pctFromWritten(p.value, base)), y: sorted.map((p) => shownMetric(p.metrics, metric)), values: sorted.map((p) => p.value) }];
  }), [analysis, written, metric]);
  if (series.length === 0) return null;
  return (
    <ChartPanel title="One number at a time" filename={`sweep-curves-${metric}`} className="h-[240px]"
      data={() => ({ headers: ["number", "value", "change_pct", metric], rows: series.flatMap((s) => s.x.map((x, i) => [s.name, s.values[i], x, s.y[i]])) })}>
      <Plot
        data={series.map((s, i) => ({
          x: s.x, y: s.y, type: "scatter" as const, mode: "lines+markers" as const, name: numberLabel({ name: s.name, line: 0 }).label,
          line: { color: colorForIndex(i), width: 2 }, customdata: s.values,
          hovertemplate: `value %{customdata}<br>%{x:.1f}% from written<br>${metricLabel(metric)} %{y}<extra>%{fullData.name}</extra>`,
        }))}
        layout={buildChartLayout(theme, {
          margin, showlegend: true, legend: { orientation: "h", y: -0.25 },
          xaxis: { title: { text: "Change from the written value (%)" }, ticksuffix: "%" },
          yaxis: { title: { text: metricLabel(metric) }, ...axisFormat(metric) },
          shapes: [vline(0, tokens.text)],
        })}
        config={config} style={plotStyle}
      />
    </ChartPanel>
  );
}

/** Two numbers swept on a grid: the metric as colour, the written pair ringed. */
export function GridHeatmap({ analysis, names, written, metric }: { analysis: ScriptSweepAnalysis; names: [string, string]; written: Record<string, number>; metric: ScriptMetric }) {
  const { theme, tokens } = useChartTheme();
  const grid = useMemo(() => {
    const xs = [...new Set(analysis.grid.map((p) => p.x))].sort((a, b) => a - b);
    const ys = [...new Set(analysis.grid.map((p) => p.y))].sort((a, b) => a - b);
    const z = ys.map((y) => xs.map((x) => {
      const point = analysis.grid.find((p) => p.x === x && p.y === y);
      return point ? shownMetric(point.metrics, metric) : null;
    }));
    return { xs, ys, z };
  }, [analysis, metric]);
  if (grid.xs.length < 2 || grid.ys.length < 2) return null;
  const [xName, yName] = names;
  // Equal cells in number order; the axes count cells so the written pair can sit between two values tried.
  const axis = (name: string, values: number[]) => {
    const shown = values.map((_, i) => i).filter((i) => i % Math.ceil(values.length / 12) === 0);
    return { title: { text: numberLabel({ name, line: 0 }).label }, zeroline: false,
      tickvals: shown, ticktext: shown.map((i) => String(Number(values[i].toPrecision(6)))) };
  };
  return (
    <ChartPanel title="Two numbers together" filename={`sweep-heatmap-${metric}`} className="h-[260px]"
      data={() => ({ headers: [xName, yName, metric], rows: analysis.grid.map((p) => [p.x, p.y, shownMetric(p.metrics, metric)]) })}>
      <Plot
        data={[
          { z: grid.z, customdata: grid.ys.map((y) => grid.xs.map((x) => [x, y])) as never, type: "heatmap" as const,
            // Red is worse, green better (a deeper drawdown is worse).
            colorscale: [[0, tokens.negative], [0.5, tokens.surfaceAlt], [1, tokens.positive]], reversescale: metric === "MaxDD",
            colorbar: { thickness: 8, title: { text: metricLabel(metric) }, tickfont: { color: tokens.textMuted, size: 9 }, ...(metric === "CAGR" ? { tickformat: ".1%" } : {}) },
            hovertemplate: `${numberLabel({ name: xName, line: 0 }).label} %{customdata[0]}<br>${numberLabel({ name: yName, line: 0 }).label} %{customdata[1]}<br>${metricLabel(metric)} %{z}<extra></extra>` },
          ...(written[xName] !== undefined && written[yName] !== undefined ? [{
            x: [axisPosition(grid.xs, written[xName])], y: [axisPosition(grid.ys, written[yName])], type: "scatter" as const, mode: "markers" as const, name: "As written",
            marker: { symbol: "circle-open", size: 16, color: tokens.text, line: { width: 2 } }, hoverinfo: "name" as const,
          }] : []),
        ]}
        layout={buildChartLayout(theme, {
          margin: { ...margin, b: 50 }, showlegend: false,
          xaxis: axis(xName, grid.xs),
          yaxis: axis(yName, grid.ys),
        })}
        config={config} style={plotStyle}
      />
    </ChartPanel>
  );
}

/** How the chosen metric spreads over the variants, with the median and the written value marked. */
export function MetricDistribution({ rows, metric, writtenValue }: { rows: ScriptJobRow[]; metric: ScriptMetric; writtenValue: number | null }) {
  const { theme, tokens } = useChartTheme();
  const values = useMemo(() => rows.flatMap((r) => {
    const v = r.status === "completed" ? shownMetric(r.metrics, metric) : null;
    return v === null ? [] : [v];
  }), [rows, metric]);
  if (values.length === 0) return null;
  const median = percentile(values, 50)!;
  const histogram = { x: values, type: "histogram" as const, marker: { color: `${tokens.accent}aa` }, nbinsx: Math.min(40, Math.max(5, Math.ceil(values.length / 2))), name: "Variants" };
  return (
    <ChartPanel title={`Spread of ${metricLabel(metric)}`} filename={`sweep-distribution-${metric}`} className="h-[220px]"
      data={() => ({ headers: [metric], rows: values.map((v) => [v]) })}>
      <Plot
        data={[histogram]}
        layout={buildChartLayout(theme, {
          margin: { ...margin, t: 28 }, showlegend: false, bargap: 0.05,
          xaxis: { title: { text: metricLabel(metric) }, ...axisFormat(metric) },
          yaxis: { title: { text: "Variants" } },
          shapes: [vline(median, tokens.accent), ...(writtenValue !== null ? [vline(writtenValue, tokens.text)] : [])],
          annotations: [
            { x: median, y: 1, xref: "x", yref: "paper", text: `median ${formatMetric(metric, median)}`, showarrow: false, yanchor: "bottom", font: { size: 10, color: tokens.accent } },
            ...(writtenValue !== null ? [{ x: writtenValue, y: 0.9, xref: "x", yref: "paper", text: `as written ${formatMetric(metric, writtenValue)}`, showarrow: false, yanchor: "bottom", font: { size: 10, color: tokens.text } }] : []),
          ],
        })}
        config={config} style={plotStyle}
      />
    </ChartPanel>
  );
}

/** Return against drawdown, one dot per variant; the written script is the ringed dot. */
export function ReturnDrawdownScatter({ rows, written }: { rows: ScriptJobRow[]; written: ScriptJobRow | { metrics: ScriptMetrics } | null }) {
  const { theme, tokens } = useChartTheme();
  const points = useMemo(() => rows.flatMap((r) => {
    const cagr = r.status === "completed" ? shownMetric(r.metrics, "CAGR") : null;
    const dd = r.status === "completed" ? shownMetric(r.metrics, "MaxDD") : null;
    return cagr === null || dd === null ? [] : [{ id: r.variant_id, cagr, dd: Math.abs(dd) }];
  }), [rows]);
  if (points.length === 0) return null;
  const wc = written ? shownMetric(written.metrics, "CAGR") : null;
  const wd = written ? shownMetric(written.metrics, "MaxDD") : null;
  return (
    <ChartPanel title="Return and drawdown" filename="sweep-return-drawdown" className="h-[240px]"
      data={() => ({ headers: ["variant", "CAGR", "MaxDD"], rows: points.map((p) => [p.id, p.cagr, p.dd]) })}>
      <Plot
        data={[
          { x: points.map((p) => p.dd), y: points.map((p) => p.cagr), text: points.map((p) => `#${p.id}`), type: "scatter" as const, mode: "markers" as const, name: "Variants",
            marker: { color: tokens.accent, size: 7, opacity: 0.8 }, hovertemplate: "%{text}<br>Worst fall %{x:.1f}%<br>Per year %{y:.1%}<extra></extra>" },
          ...(wc !== null && wd !== null ? [{ x: [Math.abs(wd)], y: [wc], type: "scatter" as const, mode: "markers" as const, name: "As written",
            marker: { symbol: "circle-open", size: 14, color: tokens.text, line: { width: 2 } }, hovertemplate: "As written<br>Worst fall %{x:.1f}%<br>Per year %{y:.1%}<extra></extra>" }] : []),
        ]}
        layout={buildChartLayout(theme, {
          margin, showlegend: false,
          xaxis: { title: { text: "Max drawdown (%)" }, ticksuffix: "%" },
          yaxis: { title: { text: "Per year" }, tickformat: ".1%" },
        })}
        config={config} style={plotStyle}
      />
    </ChartPanel>
  );
}

/** The 5/25/50/75/95 % equity bands of a random sweep with the written script's equity on top. */
export function EquityFan({ fan, written }: { fan: ScriptSweepAnalysis["equity_fan"]; written: { dates: string[]; values: number[] } | null }) {
  const { theme, tokens } = useChartTheme();
  const p = fan.percentiles;
  if (!fan.dates.length || !p["5"] || !p["95"]) return null;
  const band = (lo: string, hi: string, alpha: string, name: string) => [
    { x: fan.dates, y: p[lo], type: "scatter" as const, mode: "lines" as const, line: { width: 0 }, hoverinfo: "skip" as const, showlegend: false },
    { x: fan.dates, y: p[hi], type: "scatter" as const, mode: "lines" as const, line: { width: 0 }, fill: "tonexty" as const, fillcolor: `${tokens.accent}${alpha}`, name, hoverinfo: "skip" as const },
  ];
  return (
    <ChartPanel title="Equity fan" filename="sweep-equity-fan" className="h-[280px]"
      data={() => ({ headers: ["date", "p5", "p25", "p50", "p75", "p95"], rows: fan.dates.map((d, i) => [d, p["5"][i], p["25"][i], p["50"][i], p["75"][i], p["95"][i]]) })}>
      <Plot
        data={[
          ...band("5", "95", "33", "5–95 %"),
          ...band("25", "75", "66", "25–75 %"),
          { x: fan.dates, y: p["50"], type: "scatter" as const, mode: "lines" as const, name: "Median", line: { color: tokens.accent, width: 2 } },
          ...(written ? [{ x: written.dates, y: written.values, type: "scatter" as const, mode: "lines" as const, name: "As written", line: { color: tokens.text, width: 1.5 } }] : []),
        ]}
        layout={buildChartLayout(theme, {
          margin, showlegend: true, legend: { orientation: "h", y: -0.15 },
          yaxis: { title: { text: "Equity" } },
          hovermode: "x unified",
        })}
        config={config} style={plotStyle}
      />
    </ChartPanel>
  );
}
