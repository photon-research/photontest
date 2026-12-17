import { useMemo, useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import type { RunDiff } from "@/api/runs";
import { normalizeDisplayMetrics } from "@/utils/metricFormat";
import { metricMeta, useMetricRegistry, type MetricColumnMeta } from "@/utils/metricRegistry";

interface Props {
  diff: RunDiff | null;
  loading?: boolean;
}

function formatValue(v: unknown): string {
  if (v == null) return "—";
  if (typeof v === "string") return v;
  // Config values render as entered: MaxPositions 3 must not read "3.00".
  if (typeof v === "number" || typeof v === "boolean") return String(v);
  return JSON.stringify(v, null, 2);
}

function isSimple(v: unknown): boolean {
  return v == null || typeof v !== "object";
}

/** Per-side metric value in the registry's display units; missing renders "—". */
function formatMetricCell(meta: MetricColumnMeta, v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return "—";
  return meta.format(v);
}

// Improvement-aware delta coloring (mirrors KpiCards/KeyMetricDeltas
// deltaColorClass): green = this run got BETTER for the metric's polarity
// regardless of the raw sign (a shrinking drawdown is an improvement even though
// its raw delta is positive); neutral metrics get a muted delta. Themed tokens
// (`text-positive`/`text-negative`) so they re-color in light mode.
function deltaColorClass(improved: boolean | null): string {
  if (improved === true) return "text-positive";
  if (improved === false) return "text-negative";
  return "text-slate-500";
}

export default function RunDiffView({ diff, loading = false }: Props) {
  const [metricsExpanded, setMetricsExpanded] = useState(false);
  const registry = useMetricRegistry();

  // B14: rows follow the engine registry's order, labels and units (unknown
  // engine keys last); the improvement colour comes from its polarity.
  const metricRows = useMemo(() => {
    const metricsDiff = diff?.metrics_diff ?? {};
    const rawA: Record<string, number> = {};
    const rawB: Record<string, number> = {};
    for (const [key, { run_a, run_b }] of Object.entries(metricsDiff)) {
      if (typeof run_a === "number") rawA[key] = run_a;
      if (typeof run_b === "number") rawB[key] = run_b;
    }
    const a = normalizeDisplayMetrics(rawA);
    const b = normalizeDisplayMetrics(rawB);
    const order = new Map(registry.metrics.map((m, i) => [m.key, i]));
    const keys = Object.keys(metricsDiff).sort((x, y) => {
      const ox = order.get(x) ?? Number.MAX_SAFE_INTEGER;
      const oy = order.get(y) ?? Number.MAX_SAFE_INTEGER;
      return ox !== oy ? ox - oy : x.localeCompare(y);
    });

    return keys.map((key) => {
      const meta = metricMeta(registry, key);
      const valA = Number.isFinite(a[key]) ? a[key] : null;
      const valB = Number.isFinite(b[key]) ? b[key] : null;
      const diffValue = valA != null && valB != null ? valB - valA : null;
      const changed = diffValue !== null && Math.abs(diffValue) > 1e-9;
      let improved: boolean | null = null;
      if (changed && meta.polarity === "higher") improved = diffValue > 0;
      if (changed && meta.polarity === "lower") improved = diffValue < 0;
      return {
        key,
        meta,
        label: meta.label,
        valA,
        valB,
        deltaText: changed ? `${diffValue > 0 ? "+" : "-"}${meta.format(Math.abs(diffValue))}` : "—",
        improved,
      };
    });
  }, [diff, registry]);

  if (loading) {
    return (
      <div data-testid="run-diff-view" data-state="loading" className="px-3 py-2 text-tiny text-slate-500">
        Loading run differences...
      </div>
    );
  }

  if (!diff) {
    return (
      <div data-testid="run-diff-view" data-state="empty" className="px-3 py-2 text-tiny text-slate-500">
        Select two completed runs to compare differences.
      </div>
    );
  }

  const configDiff = Array.isArray(diff.config_diff) ? diff.config_diff : [];
  const hasMetrics = metricRows.length > 0;
  const hasConfig = configDiff.length > 0;

  if (!hasMetrics && !hasConfig) {
    return (
      <div data-testid="run-diff-view" data-state="identical" className="px-3 py-2 text-tiny text-slate-500">
        Runs are identical — no differences found.
      </div>
    );
  }

  return (
    <div data-testid="run-diff-view" data-state="ready" className="border-t border-slate-800">
      {/* Config changes — always visible */}
      {hasConfig && (
        <div className="px-3 py-2">
          <h3 className="text-tiny font-semibold text-slate-400 mb-1.5">Config Changes</h3>
          <div className="space-y-1">
            {configDiff.map((d, i) => {
              const simple = isSimple(d.run_a) && isSimple(d.run_b);
              return (
                <div key={i} className="bg-slate-900 rounded px-2 py-1.5 border border-slate-800">
                  <span className="text-mini text-slate-400 font-mono">{d.key}</span>
                  {simple ? (
                    <span className="ml-2">
                      <span className="text-tiny text-red-400 line-through font-mono">{formatValue(d.run_a)}</span>
                      <span className="text-tiny text-slate-500 mx-1">→</span>
                      <span className="text-tiny text-green-400 font-mono">{formatValue(d.run_b)}</span>
                    </span>
                  ) : (
                    <div className="mt-1 grid grid-cols-2 gap-2">
                      <pre className="text-mini text-red-400/80 bg-red-950/20 rounded px-1.5 py-1 overflow-x-auto whitespace-pre-wrap break-all">{formatValue(d.run_a)}</pre>
                      <pre className="text-mini text-green-400/80 bg-green-950/20 rounded px-1.5 py-1 overflow-x-auto whitespace-pre-wrap break-all">{formatValue(d.run_b)}</pre>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Full metrics diff — collapsible, collapsed by default */}
      {hasMetrics && (
        <div className="border-t border-slate-800">
          <button
            onClick={() => setMetricsExpanded((v) => !v)}
            className="w-full px-3 py-1.5 text-left text-tiny font-semibold text-slate-500 hover:text-slate-300 cursor-pointer flex items-center gap-1"
          >
            <span className="inline-flex" aria-hidden="true">
              {metricsExpanded ? <ChevronDown size={11} /> : <ChevronRight size={11} />}
            </span>
            All Metrics ({metricRows.length})
          </button>
          {metricsExpanded && (
            <div className="px-3 pb-2 max-h-[360px] overflow-y-auto">
              <table className="w-full text-tiny">
                <thead className="sticky top-0 bg-slate-950">
                  <tr className="border-b border-slate-700">
                    <th className="text-left py-1 text-slate-500 font-medium">Metric</th>
                    <th className="text-right py-1 text-slate-500 font-medium">#{diff.run_a_number}</th>
                    <th className="text-right py-1 text-slate-500 font-medium">#{diff.run_b_number}</th>
                    <th className="text-right py-1 text-slate-500 font-medium">Delta</th>
                  </tr>
                </thead>
                <tbody>
                  {metricRows.map(({ key, meta, label, valA, valB, deltaText, improved }) => (
                    <tr key={key} className="border-b border-slate-900">
                      <td className="py-0.5 text-slate-300" title={meta.description}>{label}</td>
                      <td className="py-0.5 text-right text-slate-400 font-mono">{formatMetricCell(meta, valA)}</td>
                      <td className="py-0.5 text-right text-slate-400 font-mono">{formatMetricCell(meta, valB)}</td>
                      <td
                        data-delta
                        data-improved={improved === null ? "neutral" : String(improved)}
                        className={`py-0.5 text-right font-mono font-medium ${deltaColorClass(improved)}`}
                      >
                        {deltaText}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
