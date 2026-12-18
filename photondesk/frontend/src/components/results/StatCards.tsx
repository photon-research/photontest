import MetricHelp from "@/components/common/MetricHelp";
import { BENCHMARK_METRIC_KEYS, benchmarkComparison, benchmarkEdge, benchmarkName, finiteOrNull, VERDICT_CLASS } from "@/utils/benchmarkStats";
import { metricDelta, normalizeDisplayMetrics, num2, type MetricPolarity } from "@/utils/metricFormat";
import { FALLBACK_REGISTRY, metricMeta, useMetricRegistry } from "@/utils/metricRegistry";
import type { BenchmarkMetrics, MetricState, MetricStates } from "@/types/run";

// The headline cards (G2), in this order, with short labels. Format, polarity
// and description come from the engine metric registry, so a value reads the
// same as in the full stats table. Funding is the RTS Test's Settings Funding
// total and shows only when the run charged funding.
const CARDS: { key: string; label: string }[] = [
  { key: "NetProfit", label: "Net" },
  { key: "Funding", label: "Funding" },
  { key: "CAGR", label: "CAGR" },
  { key: "MaxDD", label: "Max DD" },
  { key: "Sharpe", label: "Sharpe" },
  { key: "MAR", label: "MAR" },
  { key: "ProfitFactor", label: "PF" },
  { key: "PctWins", label: "Win" },
  { key: "Expectancy", label: "Expectancy" },
  { key: "Trades", label: "Trades" },
  { key: "AvgExposure", label: "Exposure" },
];

/** Funding in money with cents: totals are often small next to the account. */
export const fundingMoney = (v: number): string =>
  v.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });

const FUNDING_META = {
  format: fundingMoney,
  polarity: "higher" as MetricPolarity,
  description: "Funding paid (negative) or received (positive) over the run, from Settings Funding.",
};

// Magnitude bands for "lower-is-better" risk metrics stored as positive
// percents (Max DD): a mild drawdown stays neutral, only a deep one is red.
const RISK_WARN_PCT = 10;
const RISK_BAD_PCT = 25;

function colorClass(value: number, polarity: MetricPolarity): string {
  if (polarity === "higher") return value > 0 ? "text-positive" : value < 0 ? "text-negative" : "text-slate-200";
  if (polarity === "lower") {
    const mag = Math.abs(value);
    if (mag >= RISK_BAD_PCT) return "text-negative";
    if (mag >= RISK_WARN_PCT) return "text-warning";
  }
  return "text-slate-200";
}

// Green means "better than the baseline for this metric", whatever its sign.
function deltaColorClass(improved: boolean | null): string {
  if (improved === true) return "text-positive";
  if (improved === false) return "text-negative";
  return "text-slate-500";
}

export interface StatCardsBaseline {
  metrics: Record<string, number> | null;
  metricStates?: MetricStates | null;
  funding?: number | null;
  /** "vs 12h ago" or "vs <label>". */
  caption: string;
  /** Tooltip: which run, and why. */
  title?: string;
}

interface Props {
  metrics: Record<string, number> | null;
  metricStates?: MetricStates | null;
  /** RTS Test funding total; null or undefined when funding is off. */
  funding?: number | null;
  /** The run each card's change is measured against. */
  baseline?: StatCardsBaseline | null;
  /** The benchmark picked after the run, for the same period. */
  benchmarkMetrics?: BenchmarkMetrics | null;
}

const BENCH_KEYS = new Set<string>(BENCHMARK_METRIC_KEYS);

const CARD = "flex-shrink-0 rounded-md bg-slate-900 border border-slate-800 px-3 py-2 min-w-[92px]";
const CARD_LABEL = "text-mini text-slate-500 uppercase tracking-wider whitespace-nowrap";

type Cell = { value: number | undefined; state: MetricState | undefined };

function cell(
  key: string,
  display: Record<string, number>,
  states: MetricStates | null | undefined,
  funding: number | null | undefined,
): Cell {
  if (key === "Funding") return { value: funding ?? undefined, state: undefined };
  return { value: display[key], state: states?.[key] };
}

function shown(c: Cell, format: (v: number) => string): string {
  if (c.state?.status === "positive_infinity") return "∞";
  if (c.state?.status === "unavailable" || c.value === undefined) return "—";
  return format(c.value);
}

export default function StatCards({ metrics, metricStates, funding, baseline, benchmarkMetrics }: Props) {
  const registry = useMetricRegistry();
  if (!metrics) {
    return (
      <div className="flex items-center justify-center py-4 text-tiny text-slate-500">
        No results
      </div>
    );
  }

  // One normalization (legacy MAR rescale) for the run and its baseline, so a
  // change compares the values the cards show.
  const display = normalizeDisplayMetrics(metrics);
  const baseDisplay = baseline ? normalizeDisplayMetrics(baseline.metrics) : null;
  const benchmark = benchmarkComparison(benchmarkMetrics);
  const benchName = benchmark && (benchmarkName(benchmark.label) || "Benchmark");
  const correlation = benchmark ? finiteOrNull(benchmarkMetrics?.relative?.Correlation) : null;
  const correlationHelp = `How closely the run's daily returns move with ${benchName}: 1 is together, 0 is no link, -1 is opposite.`;
  const fundingOn = funding !== null && funding !== undefined;

  return (
    <div className="flex gap-2 px-3 py-2 overflow-x-auto" data-testid="stat-cards">
      {CARDS.filter(({ key }) =>
        key === "Funding" ? fundingOn : display[key] !== undefined || metricStates?.[key] !== undefined,
      ).map(({ key, label }) => {
        const meta = key === "Funding" ? FUNDING_META : registry.byKey.get(key) ?? metricMeta(FALLBACK_REGISTRY, key);
        const now = cell(key, display, metricStates, funding);
        const text = shown(now, meta.format);

        let delta: { text: string; className: string } | null = null;
        if (baseline && baseDisplay) {
          const was = cell(key, baseDisplay, baseline.metricStates, baseline.funding);
          const infinite = now.state?.status === "positive_infinity" || was.state?.status === "positive_infinity";
          if (infinite) {
            // No arithmetic with ∞: name the baseline's value instead.
            const wasText = shown(was, meta.format);
            if (wasText !== text) delta = { text: `was ${wasText}`, className: "text-slate-500" };
          } else if (now.state === undefined && was.state === undefined && now.value !== undefined) {
            const change = metricDelta(key, now.value, was.value);
            if (change) {
              const improved =
                meta.polarity === "higher" ? change.diff > 0 : meta.polarity === "lower" ? change.diff < 0 : null;
              delta = {
                text: `${change.diff > 0 ? "+" : "-"}${meta.format(Math.abs(change.diff))}`,
                className: deltaColorClass(improved),
              };
            }
          }
        }

        const valueClass =
          now.state?.status === "positive_infinity"
            ? "text-positive"
            : now.state !== undefined || now.value === undefined
              ? "text-slate-500"
              : colorClass(now.value, meta.polarity);
        const bench = benchmark && BENCH_KEYS.has(key)
          ? finiteOrNull(benchmark.stats[key as keyof typeof benchmark.stats])
          : undefined;
        const edge = now.state === undefined ? benchmarkEdge(key, now.value, bench, meta) : null;
        const tip = meta.description ? `${label}: ${meta.description}` : label;
        return (
          <div
            key={key}
            data-kpi={key}
            title={tip}
            aria-label={tip}
            className={CARD}
          >
            <div className="text-mini"><MetricHelp label={label} description={meta.description} className={CARD_LABEL} /></div>
            <div className="flex items-baseline gap-1.5 mt-0.5">
              <span className={`text-sm font-mono font-semibold ${valueClass}`}>{text}</span>
              {delta && (
                <span
                  data-kpi-delta
                  title={`Change ${baseline?.caption ?? ""}${baseline?.title ? `. ${baseline.title}` : ""}`}
                  className={`text-mini font-mono ${delta.className}`}
                >
                  {delta.text}
                </span>
              )}
            </div>
            {benchmark && bench !== undefined && (
              <div data-kpi-benchmark className="mt-0.5 text-mini text-slate-500 whitespace-nowrap">
                {benchName} <span className="font-mono">{bench === null ? "—" : meta.format(bench)}</span>
                {edge && <span data-kpi-edge className={`ml-1 font-mono font-semibold ${VERDICT_CLASS[edge.verdict]}`}>{edge.text}</span>}
              </div>
            )}
          </div>
        );
      })}
      {correlation !== null && (
        <div data-kpi="Correlation" title={`Correlation: ${correlationHelp}`} className={CARD}>
          <div className="text-mini"><MetricHelp label="Correlation" description={correlationHelp} className={CARD_LABEL} /></div>
          <div className="mt-0.5 text-sm font-mono font-semibold text-slate-200">{num2(correlation)}</div>
          <div className="mt-0.5 text-mini text-slate-500 whitespace-nowrap">with {benchName}</div>
        </div>
      )}
    </div>
  );
}
