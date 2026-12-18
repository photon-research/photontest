// view_run (plan 5.2): draw a run's equity and drawdown charts off screen with
// the app's own Plotly and theme, and return the PNG as base64. The browser
// draws, so the server needs no chart renderer.

import { Plotly } from "@/plotly";
import { buildChartLayout, tokensFor, type Theme } from "@/constants/tokens";
import { paletteFor } from "@/constants/seriesPalette";
import { computeDrawdownFromEquity } from "@/utils/normalize";
import { downsampleXY } from "@/utils/downsample";
import { primaryCurveKey } from "@/utils/resultPeriod";
import type { RunResult } from "@/types/run";

export const SNAPSHOT_WIDTH = 1200;
export const SNAPSHOT_HEIGHT = 800;
const MAX_STRATEGY_CURVES = 8;

/** Plotly traces and layout for a run's snapshot (pure, so it is tested directly). */
export function snapshotFigure(run: RunResult, theme: Theme, title: string) {
  const series = run.equity_series;
  const dates = series?.dates ?? [];
  const curves = series?.curves ?? {};
  const primary = primaryCurveKey(curves);
  const palette = paletteFor(false);
  const t = tokensFor(theme);
  const traces: Record<string, unknown>[] = [];
  const add = (name: string, values: number[], i: number, yaxis: "y" | "y2", width: number) => {
    const { x, y } = downsampleXY(dates, values);
    traces.push({
      type: "scatter", mode: "lines", name, x, y, yaxis, xaxis: "x",
      line: { width, color: palette[i % palette.length] }, showlegend: yaxis === "y",
    });
  };
  if (primary) add(primary, curves[primary], 0, "y", 2);
  Object.keys(curves)
    .filter((k) => k !== primary && /^strategy:/i.test(k))
    .slice(0, MAX_STRATEGY_CURVES)
    .forEach((k, i) => add(k.replace(/^Strategy:\s*/i, "").replace(/\s*\[[^\]]*\]\s*$/, ""), curves[k], i + 1, "y", 1));
  if (primary) {
    const dd = series?.drawdowns?.[primary] ?? computeDrawdownFromEquity(curves[primary]);
    const { x, y } = downsampleXY(dates, dd);
    traces.push({
      type: "scatter", mode: "lines", name: "Drawdown %", x, y, xaxis: "x", yaxis: "y2",
      fill: "tozeroy", line: { width: 1, color: "#ef4444" }, showlegend: false,
    });
  }
  const background = theme === "light" ? "#ffffff" : theme === "paper" ? "#F6F2E9" : "#020617";
  const layout = buildChartLayout(theme, {
    width: SNAPSHOT_WIDTH,
    height: SNAPSHOT_HEIGHT,
    paper_bgcolor: background,
    plot_bgcolor: background,
    title: { text: title, font: { size: 14, color: t.text }, x: 0.01 },
    margin: { l: 70, r: 20, t: 50, b: 40 },
    xaxis: { type: "date", anchor: "y2" },
    yaxis: { domain: [0.32, 1], title: { text: "Equity" } },
    yaxis2: { domain: [0, 0.26], title: { text: "Drawdown %" }, gridcolor: t.grid, tickfont: { color: t.textMuted } },
    legend: { orientation: "h", y: 1.0, x: 0.01, yanchor: "bottom" },
    showlegend: true,
  });
  return { traces, layout };
}

/** Render the snapshot in a hidden element and return the PNG as base64 (no data: prefix). */
export async function renderRunSnapshot(run: RunResult, theme: Theme, title: string): Promise<string> {
  const { traces, layout } = snapshotFigure(run, theme, title);
  const host = document.createElement("div");
  host.style.cssText = `position:fixed;left:-20000px;top:0;width:${SNAPSHOT_WIDTH}px;height:${SNAPSHOT_HEIGHT}px;`;
  host.setAttribute("aria-hidden", "true");
  document.body.appendChild(host);
  try {
    await Plotly.newPlot(host, traces as never, layout as never, { staticPlot: true, displayModeBar: false });
    const url = await Plotly.toImage(host, { format: "png", width: SNAPSHOT_WIDTH, height: SNAPSHOT_HEIGHT });
    return url.slice(url.indexOf(",") + 1);
  } finally {
    Plotly.purge(host);
    host.remove();
  }
}
