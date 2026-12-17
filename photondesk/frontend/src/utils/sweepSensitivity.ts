// frontend/src/utils/sweepSensitivity.ts
//
// Pure transform from a sweep's run results into sensitivity-viz data: how the
// chosen objective metric responds to the swept parameter(s).
//
//   1 param  -> a 1-D line   (x = param value, y = objective metric)
//   2 params -> a 2-D heatmap (x/y = param values, z = objective metric)
//   0 or 3+  -> "none" (no useful low-dimensional view)
//
// Kept React/Plotly-free so the axis/series construction is unit-testable in
// isolation; the component just maps the result onto Plotly traces.

import type { SweepRunResult } from "@/types/sweep";

type ParamValue = number | string;

export interface SensitivityNone {
  kind: "none";
}

export interface SensitivityLine {
  kind: "line";
  metric: string;
  paramPath: string;
  paramLabel: string;
  x: ParamValue[];
  y: number[];
}

export interface SensitivityHeatmap {
  kind: "heatmap";
  metric: string;
  xPath: string;
  yPath: string;
  xLabel: string;
  yLabel: string;
  x: ParamValue[];
  y: ParamValue[];
  /** Row-major: z[yIndex][xIndex]; missing cells are null. */
  z: (number | null)[][];
}

export type Sensitivity = SensitivityNone | SensitivityLine | SensitivityHeatmap;

/** Short, human-friendly label for a dot-path parameter (last segment). */
function shortLabel(path: string): string {
  return path.split(".").pop() ?? path;
}

/** A finite metric value, or undefined if missing / non-finite. */
function metricValue(run: SweepRunResult, metric: string): number | undefined {
  const v = run.metrics?.[metric];
  return typeof v === "number" && Number.isFinite(v) ? v : undefined;
}

/** Ascending sort: numbers numerically, anything else lexicographically. */
function sortValues(values: ParamValue[]): ParamValue[] {
  return [...values].sort((a, b) => {
    if (typeof a === "number" && typeof b === "number") return a - b;
    return String(a).localeCompare(String(b));
  });
}

/** Unique parameter values across runs, ascending. */
function uniqueSorted(runs: SweepRunResult[], path: string): ParamValue[] {
  const seen = new Map<string, ParamValue>();
  for (const r of runs) {
    const v = r.params[path];
    if (v !== undefined) seen.set(String(v), v);
  }
  return sortValues([...seen.values()]);
}

/**
 * Build sensitivity-viz data for the objective `metric` over the swept
 * parameters. `paramPaths` is the ORDER the params were declared in the sweep
 * spec (first -> x axis on the heatmap, second -> y axis).
 */
export function buildSensitivity(
  runs: SweepRunResult[],
  paramPaths: string[],
  metric: string,
): Sensitivity {
  if (paramPaths.length === 1) {
    const path = paramPaths[0];
    const points = runs
      .map((r) => ({ x: r.params[path], y: metricValue(r, metric) }))
      .filter((p): p is { x: ParamValue; y: number } => p.x !== undefined && p.y !== undefined);
    if (points.length === 0) return { kind: "none" };
    points.sort((a, b) => {
      if (typeof a.x === "number" && typeof b.x === "number") return a.x - b.x;
      return String(a.x).localeCompare(String(b.x));
    });
    return {
      kind: "line",
      metric,
      paramPath: path,
      paramLabel: shortLabel(path),
      x: points.map((p) => p.x),
      y: points.map((p) => p.y),
    };
  }

  if (paramPaths.length === 2) {
    const [xPath, yPath] = paramPaths;
    const xs = uniqueSorted(runs, xPath);
    const ys = uniqueSorted(runs, yPath);
    if (xs.length === 0 || ys.length === 0) return { kind: "none" };

    const xIndex = new Map(xs.map((v, i) => [String(v), i]));
    const yIndex = new Map(ys.map((v, i) => [String(v), i]));
    const z: (number | null)[][] = ys.map(() => xs.map(() => null as number | null));

    let any = false;
    for (const r of runs) {
      const v = metricValue(r, metric);
      if (v === undefined) continue;
      const xi = xIndex.get(String(r.params[xPath]));
      const yi = yIndex.get(String(r.params[yPath]));
      if (xi === undefined || yi === undefined) continue;
      z[yi][xi] = v;
      any = true;
    }
    if (!any) return { kind: "none" };

    return {
      kind: "heatmap",
      metric,
      xPath,
      yPath,
      xLabel: shortLabel(xPath),
      yLabel: shortLabel(yPath),
      x: xs,
      y: ys,
      z,
    };
  }

  return { kind: "none" };
}
