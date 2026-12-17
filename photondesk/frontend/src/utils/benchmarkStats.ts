// Backend-owned benchmark comparison values. The frontend only selects and
// formats these canonical metrics; it does not annualize an equity curve.

import type { BenchmarkMetrics } from "@/types/run";

export interface CurveStats {
  TotalReturnPct: number;
  CAGR: number;
  MaxDD: number;
  Volatility: number;
  Sharpe: number;
}

export const BENCHMARK_METRIC_KEYS: readonly (keyof CurveStats)[] = [
  "TotalReturnPct",
  "CAGR",
  "MaxDD",
  "Volatility",
  "Sharpe",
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
