// frontend/src/constants/seriesPalette.ts
//
// Single ordered palette for multi-series charts. Using ONE source means a
// series at a given index gets the SAME color in the equity chart and the
// drawdown chart you read beside it (previously each chart kept its own,
// differently-ordered, copy so a strategy could flip color between panels).
//
// Use `colorForIndex(i)` for stable, modulo-wrapped lookups. Twelve hues, one
// per run the comparison workbench can show (MAX_COMPARE_RUNS). No two of the
// first ten look alike (CIEDE2000 21 or more, tested), on a dark or a light page.

export const SERIES_PALETTE: readonly string[] = [
  "#6366f1", // indigo
  "#f59e0b", // amber
  "#10b981", // emerald
  "#ef4444", // red
  "#38bdf8", // sky
  "#e879f9", // light pink
  "#a3e635", // lime
  "#a16207", // brown
  "#9f1239", // wine
  "#166534", // dark green
  "#fde047", // yellow
  "#f97316", // orange
];

// L12 — colorblind-safe palette option. Based on the Okabe–Ito qualitative
// palette (designed for deuteranopia/protanopia/tritanopia distinguishability),
// padded with extra CB-friendly hues so its length matches SERIES_PALETTE
// and wrap-around behaves consistently. When the user opts in, multi-series
// charts source colors from here instead of SERIES_PALETTE.
export const CB_SAFE_PALETTE: readonly string[] = [
  "#0072b2", // blue
  "#e69f00", // orange
  "#009e73", // bluish green
  "#cc79a7", // reddish purple
  "#56b4e9", // sky blue
  "#d55e00", // vermillion
  "#f0e442", // yellow
  "#999999", // grey
  "#8b5cf6", // violet (white and black each vanish on one theme)
  "#882255", // wine
  "#44aa99", // teal
  "#ddcc77", // sand
];

/** The active series palette for the given colorblind-safe preference. */
export function paletteFor(colorBlindSafe: boolean): readonly string[] {
  return colorBlindSafe ? CB_SAFE_PALETTE : SERIES_PALETTE;
}

/**
 * Color for series index `i`, wrapping modulo the active palette length.
 * Pass `colorBlindSafe = true` to source from the CB-safe palette (L12).
 */
export function colorForIndex(i: number, colorBlindSafe = false): string {
  const palette = paletteFor(colorBlindSafe);
  const n = palette.length;
  return palette[((i % n) + n) % n];
}
