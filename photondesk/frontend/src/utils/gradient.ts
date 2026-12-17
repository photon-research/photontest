// frontend/src/utils/gradient.ts
//
// L6 — Centralized gradient/heatmap cell background.
//
// Three table surfaces (DataTable, RecentRunsTab, StrategyCorrelationMatrix)
// independently hand-rolled the SAME `hsla(hue, 65%, 40%, alpha)` cell tint with
// per-surface alpha ramps. That made the heatmap hue/saturation impossible to
// tune in one place. These helpers are the one source of truth for the gradient
// hue + alpha. The two alpha ramps are preserved exactly (so the refactor is
// behavior-preserving) but now live behind named constants in a single module.

/** Shared gradient saturation/lightness for every gradient cell. */
const GRAD_SAT = 65;
const GRAD_LIGHT = 40;

/** Best→worst hue sweep: 0 (worst, red) … 145 (best, green). */
const HUE_RANGE = 145;

/** Sequential alpha ramp (per-column ranking heatmaps): 0.2 … 0.3. */
export function sequentialAlpha(norm: number): number {
  const n = Math.max(0, Math.min(1, norm));
  return 0.2 + n * 0.1;
}

/** Diverging alpha ramp (correlation matrix): 0.15 … 0.5, strongest at the
 * extremes. */
export function divergingAlpha(absValue: number): number {
  const a = Math.max(0, Math.min(1, absValue));
  return 0.15 + a * 0.35;
}

/**
 * Sequential gradient (worst→best) for a value already normalized to [0, 1].
 * Used by per-column ranking heatmaps (DataTable, RecentRunsTab).
 */
export function gradientBg(norm: number): string {
  const n = Math.max(0, Math.min(1, norm));
  const hue = n * HUE_RANGE;
  return `hsla(${hue}, ${GRAD_SAT}%, ${GRAD_LIGHT}%, ${sequentialAlpha(n)})`;
}

/**
 * Diverging gradient for a signed value in [-1, 1] (−1 red … 0 neutral … +1
 * green). Used by the correlation matrix. Intensity grows toward the extremes.
 */
export function divergingBg(value: number): string {
  const v = Math.max(-1, Math.min(1, value));
  const hue = ((v + 1) / 2) * HUE_RANGE;
  return `hsla(${hue}, ${GRAD_SAT}%, ${GRAD_LIGHT}%, ${divergingAlpha(Math.abs(v))})`;
}
