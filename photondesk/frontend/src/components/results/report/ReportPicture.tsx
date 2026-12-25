// The small picture of a report's answer, from its `numbers`. An answer without numbers this file knows has none: its
// table says everything. No colour here means good or bad.

import type { PlotData } from "plotly.js";
import { Plot } from "@/plotly";
import { buildChartLayout, colorForIndex, tokensFor } from "@/constants/tokens";
import { useSettingsStore } from "@/stores/settingsStore";
import { useThemeStore } from "@/stores/themeStore";
import type { ReportAnswer } from "@/api/scriptReports";

type Rec = Record<string, unknown>;
const rec = (value: unknown): Rec => (value && typeof value === "object" ? (value as Rec) : {});
const num = (value: unknown): number | null => (typeof value === "number" && Number.isFinite(value) ? value : null);
/** The signal report's numbers are shares; the pictures are in percent. */
const pct = (value: unknown): number | null => (num(value) === null ? null : (value as number) * 100);
const bars = (h: string) => `${h} ${h === "1" ? "bar" : "bars"}`;

interface Bars { labels: string[]; series: { name: string; values: (number | null)[] }[] }

/** What to draw as bars, in percent; null when this answer has no such numbers. */
export function reportBars({ id, numbers }: ReportAnswer): Bars | null {
  const n = rec(numbers);
  if (id === "costs" && Array.isArray(n.steps)) {
    const steps = (n.steps as Rec[]).filter((s) => num(s.annual_return_pct) !== null);
    return { labels: steps.map((s) => String(s.step)), series: [{ name: "a year", values: steps.map((s) => num(s.annual_return_pct)) }] };
  }
  if (id === "timing" && Array.isArray(n.later)) {
    const rows = n.later as Rec[];
    return { labels: rows.map((r) => (r.days ? `${r.days} later` : "as held")), series: [{ name: "a year", values: rows.map((r) => num(r.annual)) }] };
  }
  if (id === "day" && Array.isArray(n.days)) {
    const rows = (n.days as Rec[]).filter((r) => num(r.annual_return_pct) !== null);
    return { labels: rows.map((r) => String(r.day)), series: [{ name: "a year", values: rows.map((r) => num(r.annual_return_pct)) }] };
  }
  const byBars = Object.entries(rec(n.bars));
  if (id === "groups" && Array.isArray(n.groups)) {
    return { labels: n.groups.map(String), series: byBars.map(([h, v]) => ({ name: bars(h), values: ((rec(v).average ?? []) as unknown[]).map(pct) })) };
  }
  if (id === "path") {
    const steps = Object.entries(n).sort((a, b) => Number(a[0]) - Number(b[0]));
    return { labels: steps.map(([step]) => (step === "0" ? "day 0" : Number(step) < 0 ? `before ${-Number(step)}` : `after ${step}`)), series: [{ name: "difference", values: steps.map(([, v]) => pct(v)) }] };
  }
  if (id === "years") {
    const years = [...new Set(Object.values(n).flatMap((v) => Object.keys(rec(v))))].sort();
    return { labels: years, series: Object.entries(n).map(([h, v]) => ({ name: bars(h), values: years.map((y) => pct(rec(rec(v)[y]).value)) })) };
  }
  return null;
}

/** The nearby settings on one line, worst to best, with the script's own. */
export function settingsRange({ id, numbers }: ReportAnswer): { nearby: number[]; own: number } | null {
  const n = rec(numbers);
  const own = num(rec(n.own).annual_return_pct);
  const nearby = Array.isArray(n.annual_return_pct) ? n.annual_return_pct.filter((v): v is number => num(v) !== null) : [];
  return id === "settings" && own !== null && nearby.length > 0 ? { nearby, own } : null;
}

export default function ReportPicture({ answer }: { answer: ReportAnswer }) {
  const theme = useThemeStore((s) => s.theme);
  const colorBlindSafe = useSettingsStore((s) => s.colorBlindSafe);
  const drawn = reportBars(answer);
  const range = settingsRange(answer);
  if (!range && !drawn?.series.some((s) => s.values.some((v) => v !== null))) return null;
  const tokens = tokensFor(theme);
  const data = range
    ? [
        { x: range.nearby, y: range.nearby.map(() => "return"), text: ["worst nearby", "middle", "best nearby"], name: "nearby settings", mode: "lines+markers", marker: { size: 9, color: colorForIndex(0, colorBlindSafe) } },
        { x: [range.own], y: ["return"], text: ["this script"], name: "this script", mode: "markers", marker: { size: 13, symbol: "diamond", color: tokens.text } },
      ].map((t) => ({ ...t, type: "scatter" as const, hovertemplate: "%{text}: %{x:.2f}% a year<extra></extra>" }))
    : drawn!.series.map((s, i) => ({
        type: "bar" as const, x: drawn!.labels, y: s.values, name: s.name, marker: { color: colorForIndex(i, colorBlindSafe) },
        hovertemplate: `%{x}, ${s.name}: %{y:.2f}%<extra></extra>`,
      }));
  return (
    <div className={range ? "h-[110px]" : "h-[180px]"} role="img" aria-label={`${answer.title}, drawn; the table holds the numbers`} data-testid={`report-picture-${answer.id}`}>
      <Plot
        data={data as unknown as PlotData[]}
        layout={buildChartLayout(theme, {
          margin: { l: range ? 10 : 45, r: 10, t: 5, b: 25 }, showlegend: !!range || drawn!.series.length > 1, legend: { orientation: "h", y: 1.25 },
          xaxis: range ? { ticksuffix: "%" } : { type: "category" }, yaxis: range ? { visible: false } : { ticksuffix: "%", zeroline: true, zerolinecolor: tokens.axis },
        })}
        config={{ responsive: true, displayModeBar: false }}
        style={{ width: "100%", height: "100%" }}
      />
    </div>
  );
}
