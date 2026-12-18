import { useMemo, useRef } from "react";
import type { PlotData } from "plotly.js";
import { useThemeStore } from "@/stores/themeStore";
import { buildChartLayout, tokensFor } from "@/constants/tokens";
import { buildSensitivity } from "@/utils/sweepSensitivity";
import type { SweepRunResult } from "@/types/sweep";
import type { OptimizeTrialSummary } from "@/types/optimize";
import { usePlotlyResize } from "@/hooks/usePlotlyResize";
import { Plot } from "@/plotly";
import ChartPanel from "@/components/common/ChartPanel";
import { gridTable, type ChartTable } from "@/utils/chartData";

interface Props {
  trials: OptimizeTrialSummary[];
  /** Objective label for axis/hover text (e.g. "sharpe_oos"). */
  objectiveLabel?: string;
  /** Trial id of the chosen (best) point, to mark on the surface. */
  bestTrialId?: number | null;
  /** Direction used to select the objective optimum. */
  direction?: "max" | "min";
}

// Adapt optimize trials into the SweepRunResult shape `buildSensitivity`
// expects: config -> params, and the trial OBJECTIVE -> a single synthetic
// metric ("__objective"). This reuses the unit-tested sensitivity transform
// instead of duplicating the 1-D / 2-D surface logic (§4.d).
const OBJ_KEY = "__objective";

function trialsToRuns(trials: OptimizeTrialSummary[]): SweepRunResult[] {
  return trials
    .filter((t) => t.objective !== null && t.objective !== undefined && Number.isFinite(t.objective))
    .map((t) => ({
      run_id: String(t.trial_id),
      params: { ...t.config },
      metrics: { [OBJ_KEY]: t.objective as number },
    })) as unknown as SweepRunResult[];
}

function paramPathsOf(trials: OptimizeTrialSummary[]): string[] {
  const seen = new Set<string>();
  for (const t of trials) {
    for (const k of Object.keys(t.config ?? {})) seen.add(k);
  }
  return [...seen];
}

// Plateau vs fragility (§4.d): a robust optimum sits on a plateau — the best
// objective is close to the neighbourhood mean (small relative drop). A sharp
// spike that collapses around it is fragile.
function robustnessBadge(values: number[], direction: "max" | "min"): { label: string; tone: string } | null {
  const finite = values.filter((v) => Number.isFinite(v));
  if (finite.length < 3) return null;
  const best = direction === "min" ? Math.min(...finite) : Math.max(...finite);
  const mean = finite.reduce((a, b) => a + b, 0) / finite.length;
  const denom = Math.abs(best) > 1e-9 ? Math.abs(best) : 1;
  const relGap = direction === "min" ? (mean - best) / denom : (best - mean) / denom;
  if (relGap <= 0.25) return { label: "plateau", tone: "bg-green-500/15 text-green-400 border-green-500/30" };
  if (relGap >= 0.6) return { label: "fragile", tone: "bg-red-500/15 text-red-400 border-red-500/30" };
  return { label: "moderate", tone: "bg-amber-500/15 text-amber-400 border-amber-500/30" };
}

/**
 * Sensitivity surface for an optimization (§4.d): objective-over-grid. One
 * param -> line; two -> heatmap; the chosen (best) point is marked, and a
 * plateau / fragility badge summarizes the optimum's robustness. 3+ params
 * has no low-dimensional view (the leaderboard still has every trial).
 */
export default function SensitivityHeatmap({ trials, objectiveLabel = "Objective", bestTrialId, direction = "max" }: Props) {
  const chartContainerRef = useRef<HTMLDivElement>(null);
  usePlotlyResize(chartContainerRef);
  const theme = useThemeStore((s) => s.theme);
  const tokens = tokensFor(theme);

  const paramPaths = useMemo(() => paramPathsOf(trials), [trials]);
  const runs = useMemo(() => trialsToRuns(trials), [trials]);
  const sens = useMemo(() => buildSensitivity(runs, paramPaths, OBJ_KEY), [runs, paramPaths]);

  const badge = useMemo(
    () => robustnessBadge(
      trials.map((t) => t.objective).filter((v): v is number => typeof v === "number"),
      direction,
    ),
    [trials, direction],
  );

  const best = useMemo(
    () => trials.find((t) => t.trial_id === bestTrialId) ?? null,
    [trials, bestTrialId],
  );

  if (sens.kind === "none") {
    return (
      <div className="px-3 py-2 text-mini text-slate-500" data-testid="sensitivity-none">
        Sensitivity surface is available for 1 or 2 parameters. See the leaderboard for all trials.
      </div>
    );
  }

  const bestX = best ? best.config[sens.kind === "line" ? sens.paramPath : sens.xPath] : undefined;
  const bestY = best && sens.kind === "heatmap" ? best.config[sens.yPath] : undefined;

  return (
    <div ref={chartContainerRef} className="px-1 py-1" data-testid="sensitivity-heatmap" data-enlarge-root>
      <div className="flex items-center justify-between mb-1 px-2">
        <span className="text-tiny text-slate-400 font-medium">{objectiveLabel} sensitivity</span>
        {badge && (
          <span className={`text-micro font-semibold px-2 py-0.5 rounded-full border ${badge.tone}`} data-testid="robustness-badge">
            {badge.label}
          </span>
        )}
      </div>
      <ChartPanel
        filename="optimize-sensitivity"
        className="h-[220px]"
        data={(): ChartTable => sens.kind === "line"
          ? { headers: [sens.paramLabel, objectiveLabel], rows: sens.x.map((x, i) => [x, sens.y[i]]) }
          : gridTable(`${sens.yLabel} \\ ${sens.xLabel}`, sens.x, sens.y, sens.z)}
      >
        {sens.kind === "line" ? (
          <Plot
            data={[
              {
                type: "scatter" as const,
                mode: "lines+markers" as const,
                x: sens.x,
                y: sens.y,
                line: { color: tokens.accent, width: 1.5 },
                marker: { color: tokens.accent, size: 6 },
                hovertemplate: `${sens.paramLabel}=%{x}<br>${objectiveLabel}=%{y:.4g}<extra></extra>`,
              } as unknown as PlotData,
              ...(bestX !== undefined
                ? [{
                    type: "scatter" as const,
                    mode: "markers" as const,
                    x: [bestX],
                    y: [best?.objective ?? null],
                    marker: { color: tokens.positive, size: 12, symbol: "star", line: { color: "#fff", width: 1 } },
                    hovertemplate: `chosen<br>${sens.paramLabel}=%{x}<extra></extra>`,
                    showlegend: false,
                  } as unknown as PlotData]
                : []),
            ]}
            layout={buildChartLayout(theme, {
              font: { color: tokens.textMuted, size: 10 },
              margin: { l: 45, r: 10, t: 5, b: 35 },
              showlegend: false,
              xaxis: { title: { text: sens.paramLabel }, type: "category" as const },
              yaxis: { title: { text: objectiveLabel } },
            })}
            config={{ responsive: true, displayModeBar: false }}
            style={{ width: "100%", height: "100%" }}
          />
        ) : (
          <Plot
            data={[
              {
                type: "heatmap" as const,
                x: sens.x,
                y: sens.y,
                z: sens.z,
                colorscale: [[0, tokens.negative], [0.5, tokens.surfaceAlt], [1, tokens.positive]],
                hovertemplate: `${sens.xLabel}=%{x}<br>${sens.yLabel}=%{y}<br>${objectiveLabel}=%{z:.4g}<extra></extra>`,
                colorbar: { thickness: 8, tickfont: { color: tokens.textMuted, size: 9 } },
              } as unknown as PlotData,
              ...(bestX !== undefined && bestY !== undefined
                ? [{
                    type: "scatter" as const,
                    mode: "markers" as const,
                    x: [bestX],
                    y: [bestY],
                    marker: { color: "#fff", size: 12, symbol: "star", line: { color: tokens.accent, width: 1 } },
                    hovertemplate: `chosen<extra></extra>`,
                    showlegend: false,
                  } as unknown as PlotData]
                : []),
            ]}
            layout={buildChartLayout(theme, {
              font: { color: tokens.textMuted, size: 10 },
              // Top margin keeps the colour bar clear of the corner export button.
              margin: { l: 50, r: 10, t: 22, b: 35 },
              xaxis: { title: { text: sens.xLabel }, type: "category" as const },
              yaxis: { title: { text: sens.yLabel }, type: "category" as const },
            })}
            config={{ responsive: true, displayModeBar: false }}
            style={{ width: "100%", height: "100%" }}
          />
        )}
      </ChartPanel>
    </div>
  );
}
