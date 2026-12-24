// frontend/src/components/results/FullStatsTable.tsx
//
// Full per-run stats table: renders every registry metric present in a run's
// `metrics` dict, grouped and ordered like the engine metric registry
// (`useMetricRegistry`), which also supplies labels, descriptions and number
// formats. Metrics only the local fallback knows (recovery factor, streaks)
// follow in their fallback group.
//
// When the backend supplies canonical benchmark metrics, a comparison column
// shows those values through the same display formatters as strategy metrics,
// with a word saying whether the run did better or worse.

import { useMemo } from "react";
import MetricHelp from "@/components/common/MetricHelp";
import { normalizeDisplayMetrics, num2, type MetricPolarity } from "@/utils/metricFormat";
import { FALLBACK_REGISTRY, notRecorded, useMetricRegistry, type MetricColumnMeta } from "@/utils/metricRegistry";
import { benchmarkComparison, benchmarkVerdict, BENCHMARK_METRIC_KEYS, finiteOrNull, VERDICT_CLASS } from "@/utils/benchmarkStats";
import { KEY_NUMBERS } from "./StatCards";
import type { BenchmarkMetrics, MetricState, MetricStates } from "@/types/run";

interface Props {
  metrics: Record<string, number> | null;
  metricStates?: MetricStates | null;
  benchmarkMetrics?: BenchmarkMetrics | null;
}

interface GroupedRow {
  key: string;
  label: string;
  value: number | null;
  state?: MetricState;
  polarity: MetricPolarity;
  desc: string;
  format: (value: number) => string;
}

function valueColor(value: number, polarity: MetricPolarity): string {
  // Semantic color only where it is unambiguous: "higher-is-better" metrics go
  // green when positive, red when negative. "lower" (risk/cost) and "neutral"
  // metrics stay default — a raw risk value is not good/bad without comparison,
  // and coloring the whole risk column would just be noise.
  if (polarity === "higher") {
    if (value > 0) return "text-emerald-400";
    if (value < 0) return "text-red-400";
  }
  return "text-slate-200";
}

/** Shown once, in the strip above; a script's ROR is its yearly return again. */
const IN_STRIP = new Set<string>(KEY_NUMBERS);

// Keys (registry keys) the backend benchmark payload can supply.
const BENCH_KEYS = new Set<string>(BENCHMARK_METRIC_KEYS);

export default function FullStatsTable({ metrics, metricStates, benchmarkMetrics }: Props) {
  const registry = useMetricRegistry();
  const benchmark = useMemo(
    () => benchmarkComparison(benchmarkMetrics),
    [benchmarkMetrics],
  );

  const { groups, grouped } = useMemo(() => {
    const out = new Map<string, GroupedRow[]>();
    // Registry order first, then metrics only the local fallback knows.
    const metas: MetricColumnMeta[] = [
      ...registry.metrics,
      ...FALLBACK_REGISTRY.metrics.filter((m) => !registry.byKey.has(m.key)),
    ];
    const groupOrder = [...registry.groups];
    for (const m of metas) if (!groupOrder.includes(m.group)) groupOrder.push(m.group);
    if (!metrics && !metricStates) return { groups: groupOrder, grouped: out };
    // FF1: consume the single F1b derived-metric normalizer so Calmar/MAR show
    // the unit-corrected magnitude (CAGR*100 / |MaxDD|) instead of the raw
    // ~100×-too-small engine value — matching KpiCards in the same Overview
    // view. Idempotent: re-normalizing already-derived metrics is a no-op, so
    // it is safe even when OverviewTab passes the same object to KpiCards too.
    const display = normalizeDisplayMetrics(metrics);
    // Preserve registry order within each group; only include present metrics.
    for (const meta of metas) {
      const key = meta.key;
      if (IN_STRIP.has(key) || (key === "ROR" && display.ROR === display.CAGR)) continue;
      const value = display[key];
      const state = metricStates?.[key];
      if (((value === undefined || value === null || Number.isNaN(value)) && !state) || notRecorded(key, value)) continue;
      const list = out.get(meta.group) ?? [];
      list.push({
        key,
        label: meta.label,
        value: typeof value === "number" && Number.isFinite(value) ? value : null,
        state,
        polarity: meta.polarity,
        desc: meta.description,
        format: meta.format,
      });
      out.set(meta.group, list);
    }
    return { groups: groupOrder, grouped: out };
  }, [metrics, metricStates, registry]);

  const hasAny = useMemo(
    () => Array.from(grouped.values()).some((rows) => rows.length > 0),
    [grouped],
  );

  if (!hasAny) {
    return (
      <div className="flex items-center justify-center py-4 text-tiny text-slate-500">
        No metrics
      </div>
    );
  }

  const benchLabel = benchmark?.label ?? null;
  const correlation = benchmark ? finiteOrNull(benchmarkMetrics?.relative?.Correlation) : null;

  return (
    <div className="px-3 py-2" data-testid="full-stats-table">
      {benchmarkMetrics?.status === "unavailable" && (
        <div
          className="mb-2 text-mini text-slate-500"
          data-testid="benchmark-unavailable"
        >
          Benchmark comparison unavailable
          {benchmarkMetrics.diagnostic ? `: ${benchmarkMetrics.diagnostic}` : ""}
        </div>
      )}
      {correlation !== null && (
        <div className="mb-2 text-mini text-slate-400" data-testid="benchmark-correlation"
          title="How closely the run's daily returns move with the benchmark: 1 is together, 0 is no link, -1 is opposite.">
          Correlation with {benchLabel}: <span className="font-mono text-slate-200">{num2(correlation)}</span>
        </div>
      )}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
        {groups.map((group) => {
          const rows = grouped.get(group);
          if (!rows || rows.length === 0) return null;
          return (
            <section
              key={group}
              data-group={group}
              className="rounded-md border border-slate-800 bg-slate-900/40 overflow-hidden"
            >
              <div className="px-3 py-1.5 text-mini font-semibold uppercase tracking-wider text-slate-400 bg-slate-900/80 border-b border-slate-800 flex items-center justify-between gap-2">
                <span>{group}</span>
                {benchLabel && (
                  <span
                    className="font-medium normal-case tracking-normal text-slate-500 truncate max-w-[55%]"
                    title={`Comparison column: ${benchLabel}`}
                  >
                    {benchLabel}
                  </span>
                )}
              </div>
              <div className="overflow-x-auto">
              <table className="w-full text-tiny border-collapse">
                <tbody>
                  {rows.map((row) => {
                    const tip = row.desc ? `${row.label} — ${row.desc}` : row.label;
                    const alignedStrategyVal =
                      benchmark && BENCH_KEYS.has(row.key)
                        ? benchmark.strategyStats[
                            row.key as keyof typeof benchmark.strategyStats
                          ]
                        : undefined;
                    const strategyVal = finiteOrNull(alignedStrategyVal) ?? row.value;
                    const benchVal =
                      benchmark && BENCH_KEYS.has(row.key)
                        ? finiteOrNull(benchmark.stats[row.key as keyof typeof benchmark.stats])
                        : null;
                    const verdict = row.state === undefined ? benchmarkVerdict(strategyVal, benchVal, row) : null;
                    return (
                    <tr
                      key={row.key}
                      data-metric={row.key}
                      title={tip}
                      aria-label={tip}
                      className="border-b border-slate-800/60 last:border-b-0 hover:bg-slate-800/30"
                    >
                      <td className="px-3 py-1 text-slate-400 whitespace-nowrap">
                        <MetricHelp label={row.label} description={row.desc} />
                      </td>
                      <td
                        className={`px-3 py-1 text-right font-mono font-medium whitespace-nowrap ${
                          row.state?.status === "positive_infinity"
                            ? "text-emerald-400"
                            : strategyVal === null
                              ? "text-slate-500"
                              : valueColor(strategyVal, row.polarity)
                        }`}
                      >
                        {row.state?.status === "positive_infinity"
                          ? "∞"
                          : row.state?.status === "unavailable" || strategyVal === null
                            ? "—"
                            : row.format(strategyVal)}
                      </td>
                      {benchLabel && (
                        <td
                          data-testid="bench-cell"
                          className="px-3 py-1 text-right font-mono whitespace-nowrap text-slate-500"
                        >
                          {benchVal !== null ? row.format(benchVal) : "—"}
                        </td>
                      )}
                      {benchLabel && (
                        <td data-testid="bench-word" className={`py-1 pr-3 whitespace-nowrap ${verdict ? VERDICT_CLASS[verdict] : ""}`}>
                          {verdict}
                        </td>
                      )}
                    </tr>
                    );
                  })}
                </tbody>
              </table>
              </div>
            </section>
          );
        })}
      </div>
    </div>
  );
}
