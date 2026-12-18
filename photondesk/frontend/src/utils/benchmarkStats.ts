// Backend-owned benchmark comparison values. The frontend only selects and
// formats these canonical metrics; it does not annualize an equity curve.

import type { MetricPolarity } from "@/utils/metricFormat";
import type { BenchmarkMetricKey, BenchmarkMetrics } from "@/types/run";

export type CurveStats = Record<BenchmarkMetricKey, number | null>;

export const BENCHMARK_METRIC_KEYS: readonly BenchmarkMetricKey[] = [
  "NetProfit",
  "TotalReturnPct",
  "CAGR",
  "MaxDD",
  "Volatility",
  "Sharpe",
  "Sortino",
  "MAR",
];

export interface BenchmarkComparison {
  label: string;
  strategyStats: Partial<CurveStats>;
  stats: Partial<CurveStats>;
}

export function benchmarkComparison(
  metrics: BenchmarkMetrics | null | undefined,
): BenchmarkComparison | null {
  if (metrics?.status !== "available" || !metrics.benchmark) return null;
  return {
    label: metrics.benchmark_label,
    strategyStats: metrics.strategy ?? {},
    stats: metrics.benchmark,
  };
}

/** Whether a curve is a benchmark, by its name ("Benchmark: SPY"). */
export const isBenchmark = (name: string): boolean => name.toLowerCase().startsWith("benchmark");

/** "Benchmark: SPY" or "Benchmark (SPY)" as "SPY"; empty when the label names nothing. */
export function benchmarkName(label: string): string {
  return label.replace(/^benchmark\b[\s:(]*/i, "").replace(/\)$/, "").trim();
}

export function finiteOrNull(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export type BenchmarkVerdict = "better" | "worse" | "same";

export const VERDICT_CLASS: Record<BenchmarkVerdict, string> = {
  better: "text-positive",
  worse: "text-negative",
  same: "text-slate-500",
};

/**
 * How the run compares, sized so a reader can weigh it: the gap ("+2.14%"), or for the worst drop how many times
 * smaller or larger it is ("4.8x smaller"), with the verdict that colours it.
 */
export function benchmarkEdge(
  key: string,
  value: unknown,
  benchmark: unknown,
  meta: { polarity: MetricPolarity; format: (v: number) => string },
): { text: string; verdict: BenchmarkVerdict } | null {
  const verdict = benchmarkVerdict(value, benchmark, meta);
  if (verdict === null || verdict === "same") return verdict && { text: "same", verdict };
  const own = value as number;
  const other = benchmark as number;
  if (key === "MaxDD" && own !== 0 && other !== 0) {
    const times = Math.abs(other) / Math.abs(own);
    return { text: times >= 1 ? `${times.toFixed(1)}x smaller` : `${(1 / times).toFixed(1)}x larger`, verdict };
  }
  return { text: `${own > other ? "+" : "-"}${meta.format(Math.abs(own - other))}`, verdict };
}

/** The run's value against the benchmark's; "same" when both read the same on screen. */
export function benchmarkVerdict(
  value: unknown,
  benchmark: unknown,
  meta: { polarity: MetricPolarity; format: (v: number) => string },
): BenchmarkVerdict | null {
  const own = finiteOrNull(value);
  const other = finiteOrNull(benchmark);
  if (own === null || other === null || meta.polarity === "neutral") return null;
  if (meta.format(own) === meta.format(other)) return "same";
  return own > other === (meta.polarity === "higher") ? "better" : "worse";
}
