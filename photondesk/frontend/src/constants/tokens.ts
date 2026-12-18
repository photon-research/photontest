// frontend/src/constants/tokens.ts
//
// Single source of semantic color tokens for BOTH themes. Charts (Plotly +
// lightweight-charts) and any color-sensitive UI read their colors from here so
// that switching theme actually re-colors the canvas-rendered charts (which,
// being drawn to a <canvas>, cannot inherit the CSS variables that style the
// rest of the app).
//
// DARK tokens are deliberately set to the exact hex values the charts hardcoded
// before this module existed, so dark mode is visually unchanged. LIGHT tokens
// are tuned for proper contrast on a light surface (dark axes/text/grid).
//
// `SERIES_PALETTE` is re-exported here so chart components have one import for
// "all chart colors"; series line colors keep coming from the palette and are
// intentionally theme-independent (a strategy keeps its color in both themes).

import { SERIES_PALETTE, colorForIndex } from "./seriesPalette";

export { SERIES_PALETTE, colorForIndex };

export type Theme = "dark" | "light" | "paper";

export interface ThemeTokens {
  /** Primary surface / panel background. */
  surface: string;
  /** Secondary surface (slightly raised / inset panels, legend backgrounds). */
  surfaceAlt: string;
  /** Border / divider color. */
  border: string;
  /** Primary text color. */
  text: string;
  /** Muted / secondary text (axis tick labels, captions). */
  textMuted: string;
  /** Accent (brand) color — used for primary lines, focus ring, selection. */
  accent: string;
  /** Positive / profit color. */
  positive: string;
  /** Negative / loss color. */
  negative: string;
  /** Chart gridline color. */
  grid: string;
  /** Chart axis line / zeroline color. */
  axis: string;
  /** Chart paper/plot canvas background. */
  chartBg: string;
  /** Legend background. */
  legendBg: string;
  /** Legend border. */
  legendBorder: string;
  /** De-emphasized line color (benchmarks, full-sample reference). */
  benchmark: string;
  /** lightweight-charts candle up color. */
  candleUp: string;
  /** lightweight-charts candle down color. */
  candleDown: string;
  /** Trade entry marker color. */
  entry: string;
  /** Trade exit marker color. */
  exit: string;
}

const DARK: ThemeTokens = {
  surface: "#1a1a2e",
  surfaceAlt: "#2a2a3e",
  border: "rgba(51,65,85,0.5)",
  text: "#c0c0d0",
  textMuted: "#94a3b8",
  accent: "#6366f1",
  positive: "#10b981",
  negative: "#ef4444",
  grid: "rgba(51,65,85,0.4)",
  axis: "#64748b",
  chartBg: "transparent",
  legendBg: "rgba(15,23,42,0.7)",
  legendBorder: "rgba(51,65,85,0.5)",
  benchmark: "#94a3b8",
  candleUp: "#10b981",
  candleDown: "#ef4444",
  entry: "#6366f1",
  exit: "#f59e0b",
};

const LIGHT: ThemeTokens = {
  surface: "#ffffff",
  surfaceAlt: "#f1f3f5",
  border: "rgba(148,163,184,0.5)",
  text: "#1e293b",
  textMuted: "#475569",
  accent: "#4f46e5",
  positive: "#16a34a",
  negative: "#dc2626",
  grid: "rgba(148,163,184,0.35)",
  axis: "#64748b",
  chartBg: "#ffffff",
  legendBg: "rgba(255,255,255,0.85)",
  legendBorder: "rgba(148,163,184,0.45)",
  benchmark: "#64748b",
  candleUp: "#16a34a",
  candleDown: "#dc2626",
  entry: "#2563eb",
  exit: "#d97706",
};

// The photonresearch.dev look: cream paper, ink text, the site's red as accent.
const PAPER: ThemeTokens = {
  surface: "#FBF8F2",
  surfaceAlt: "#EFE9DC",
  border: "rgba(120,108,85,0.35)",
  text: "#1C1B19",
  textMuted: "#5F5A50",
  accent: "#B3361F",
  positive: "#2E7D4F",
  negative: "#B3361F",
  grid: "rgba(150,135,105,0.28)",
  axis: "#7A7366",
  chartBg: "#FBF8F2",
  legendBg: "rgba(251,248,242,0.9)",
  legendBorder: "rgba(120,108,85,0.35)",
  benchmark: "#9C927D",
  candleUp: "#2E7D4F",
  candleDown: "#B3361F",
  entry: "#1C1B19",
  exit: "#B3361F",
};

/** Semantic color tokens for the given theme. */
export function tokensFor(theme: Theme): ThemeTokens {
  return theme === "light" ? LIGHT : theme === "paper" ? PAPER : DARK;
}

/**
 * Build a theme-aware Plotly layout from semantic tokens.
 *
 * Returns the common chart chrome (paper/plot bg, font, axis grid/line/zeroline,
 * legend) colored for `theme`. Pass `overrides` to merge component-specific
 * layout (margins, titles, ranges, extra axis flags). Overrides are shallow-
 * merged at the top level and deep-merged for `xaxis`/`yaxis`/`font`/`legend`
 * so a component can tweak e.g. `xaxis.range` without losing themed grid colors.
 *
 * This is a PURE function (no React, no store) so it can be unit-tested directly.
 */
export function buildChartLayout(
  theme: Theme,
  overrides: Record<string, unknown> = {},
): Record<string, unknown> {
  const t = tokensFor(theme);
  const axis = {
    gridcolor: t.grid,
    linecolor: t.axis,
    zerolinecolor: t.axis,
    tickfont: { color: t.textMuted },
    title: { font: { color: t.textMuted } },
  };

  const base: Record<string, unknown> = {
    paper_bgcolor: t.chartBg,
    plot_bgcolor: t.chartBg,
    font: { color: t.textMuted, size: 11 },
    xaxis: { ...axis },
    yaxis: { ...axis },
    legend: {
      bgcolor: t.legendBg,
      bordercolor: t.legendBorder,
      font: { color: t.textMuted },
    },
  };

  return deepMergeLayout(base, overrides);
}

/** Shallow-merge top level; deep-merge known nested layout objects. */
function deepMergeLayout(
  base: Record<string, unknown>,
  overrides: Record<string, unknown>,
): Record<string, unknown> {
  const out: Record<string, unknown> = { ...base };
  for (const [key, value] of Object.entries(overrides)) {
    const baseVal = out[key];
    if (
      isPlainObject(baseVal) &&
      isPlainObject(value)
    ) {
      out[key] = deepMergeLayout(
        baseVal as Record<string, unknown>,
        value as Record<string, unknown>,
      );
    } else {
      out[key] = value;
    }
  }
  return out;
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}
