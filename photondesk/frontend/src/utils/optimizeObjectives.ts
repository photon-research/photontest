import type { OptimizeDirection } from "@/types/optimize";

// Objectives offered in the optimizer config rails (OptimizeTab + OptimizeCreator).
// Every entry must resolve to a REAL core MetricsCalculator key via the optimizer's
// OBJECTIVE_PRESETS (R1.7) — the prior `sharpe_is` / `cagr_oos` / `max_dd_oos` options
// resolved to a dead `None` (no such metric key), so a run under them produced no best
// trial. `direction` is the sense the optimizer should select under: "max" picks the
// highest objective, "min" the lowest (e.g. smaller max-drawdown magnitude is better).
export const OPTIMIZE_OBJECTIVES: { value: string; direction: OptimizeDirection }[] = [
  { value: "sharpe", direction: "max" }, // full-sample Sharpe for ordinary optimize
  { value: "car_mdd", direction: "max" }, // preset -> MAR (CAGR / |MaxDD|)
  { value: "cagr", direction: "max" }, // preset -> ROR/CAGR
  { value: "max_drawdown", direction: "min" }, // preset -> MaxDD (positive magnitude; lower is better)
];

const DIRECTION_BY_OBJECTIVE: Record<string, OptimizeDirection> = Object.fromEntries(
  OPTIMIZE_OBJECTIVES.map((o) => [o.value, o.direction]),
);

// Infer the optimization direction from the chosen objective. Unknown objectives
// (free-text expressions) default to "max" — the optimizer's own default.
export function objectiveDirection(objective: string): OptimizeDirection {
  return DIRECTION_BY_OBJECTIVE[objective] ?? "max";
}
