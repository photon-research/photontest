import { ArrowRight } from "lucide-react";
import type { RunDiff } from "@/api/runs";
import {
  formatMetric,
  metricLabel,
  metricDelta,
  normalizeDisplayMetrics,
} from "@/utils/metricFormat";

// X26 — iteration-feedback headline. Composes X9 (run-to-run metric deltas) on
// top of X16's diff data into the loop's signature feedback line:
//   "Sharpe  0.87 → 1.05  +0.18"
// for a curated set of headline metrics. Both sides go through the single F1b
// normalizeDisplayMetrics layer so Calmar/MAR show the unit-corrected value and
// the delta compares like-for-like with every other surface (KpiCards et al.).
const HEADLINE_KEYS = [
  "CAGR",
  "Sharpe",
  "MaxDD",
  "ProfitFactor",
  "Sortino",
  "Calmar",
] as const;

// Improvement-aware coloring (mirrors KpiCards.deltaColorClass): green = this
// rerun got better for the metric's polarity, regardless of the raw sign;
// neutral metrics get a muted delta.
function deltaColorClass(improved: boolean | null): string {
  if (improved === true) return "text-positive";
  if (improved === false) return "text-negative";
  return "text-slate-500";
}

interface Props {
  diff: RunDiff | null;
}

export default function KeyMetricDeltas({ diff }: Props) {
  if (!diff) return null;

  // Reconstruct each side's raw metric object from the diff, then normalize so
  // derived Calmar/MAR (CAGR*100/|MaxDD|) and units match the displayed values.
  const rawPrev: Record<string, number> = {};
  const rawCurr: Record<string, number> = {};
  for (const [key, { run_a, run_b }] of Object.entries(diff.metrics_diff)) {
    if (typeof run_a === "number") rawPrev[key] = run_a;
    if (typeof run_b === "number") rawCurr[key] = run_b;
  }
  const prev = normalizeDisplayMetrics(rawPrev);
  const curr = normalizeDisplayMetrics(rawCurr);

  const rows = HEADLINE_KEYS.map((key) => {
    const current = curr[key];
    const previous = prev[key];
    if (typeof current !== "number" || !Number.isFinite(current)) return null;
    // metricDelta returns null when there is no prior value or the change is
    // negligible — exactly the "don't flicker an identical rerun" behavior we
    // want for the headline.
    const delta = metricDelta(key, current, previous);
    if (!delta) return null;
    return { key, current, previous, delta };
  }).filter((r): r is NonNullable<typeof r> => r !== null);

  if (rows.length === 0) return null;

  return (
    <div data-testid="key-metric-deltas" className="px-3 py-2 flex flex-wrap gap-x-4 gap-y-1.5">
      {rows.map(({ key, current, previous, delta }) => (
        <div
          key={key}
          data-testid={`key-metric-${key}`}
          className="flex items-baseline gap-1.5 text-tiny"
        >
          <span className="text-slate-500 uppercase tracking-wider text-mini">
            {metricLabel(key)}
          </span>
          <span className="font-mono text-slate-500">{formatMetric(key, previous ?? 0)}</span>
          <ArrowRight size={10} className="text-slate-500 self-center" aria-hidden="true" />
          <span className="font-mono text-slate-200">{formatMetric(key, current)}</span>
          <span
            data-delta
            data-improved={delta.improved === null ? "neutral" : String(delta.improved)}
            className={`font-mono ${deltaColorClass(delta.improved)}`}
          >
            {delta.text}
          </span>
        </div>
      ))}
    </div>
  );
}
