// frontend/src/utils/metricFormat.ts
//
// Single source of truth for per-run metric formatting, labels, polarity, and
// grouping. Every surface that renders a value out of `RunResult.metrics`
// (KpiCards, the compare StatsTables, the HTML report, the full per-run stats
// table) goes through `formatMetric`/`METRIC_META` so units and styling stay
// consistent.
//
// ===========================================================================
// THE metric-units contract (F1b). Verified against real stored runs, not just
// the spec note. Three unit families, plus a DERIVED family:
//
//   DECIMAL fraction → display ×100 (`pctFromFraction` / `keyPctFromFraction`)
//     CAGR, ROR, PctWins
//
//   ALREADY a percent → display as-is, append "%" (`pctRaw` / `expectancy`)
//     MaxDD, Expectancy, AvgWin, AvgLoss, AvgExposure, MaxExposure,
//     Volatility, TotalReturnPct
//
//   RATIO / score → plain 2-decimal number (`num2`)
//     Sharpe, Sortino, ProfitFactor, TharpSQN (SQN), MAR, Calmar, …
//
//   Calmar, MAR — ratios from the engine (ROR / MaxDD-fraction). Only runs
//     saved before the 2026-08 engine fix are rescaled, see
//     `normalizeDisplayMetrics` below.
//
// (See trade_metrics.py / calculator.py in the engine — PctWins = wins/len,
//  Expectancy = mean(pnl/capital*100).)
//
// Every metric-rendering surface should consume `normalizeDisplayMetrics(...)`
// so the units fix lives in exactly ONE place.
// ===========================================================================

export type MetricPolarity = "higher" | "lower" | "neutral";
export type MetricGroup = "Return" | "Risk" | "Exposure" | "Trade";

export interface MetricMeta {
  label: string;
  format: (v: number) => string;
  polarity: MetricPolarity;
  group: MetricGroup;
  /**
   * Plain-English explanation of the metric, surfaced as a hover tooltip /
   * aria-label on every metric surface (KpiCards, FullStatsTable). Beginner
   * loop signal — what is this number and is higher/lower better.
   */
  desc?: string;
}

// ---- shared formatters ---------------------------------------------------
//
// These primitives are the ONLY place each unit family is rendered. Surfaces
// that build their own column sets out of trade-derived stats (e.g. the
// per-strategy breakdown in StrategiesTab, L11) compose these rather than
// re-rolling `toFixed`/`toLocaleString` so units stay consistent everywhere.

/** A number that rounds to nothing has no sign: "0.0", never "-0.0". */
const unsignedZero = (text: string): string => (/[1-9∞NI]/.test(text) ? text : text.replace(/^[-−]/, ""));
/** `toFixed` for a number on screen. */
export const fixed = (v: number, digits: number): string => unsignedZero(v.toFixed(digits));

/** Decimal fraction shown as a percent (×100). */
export const pctFromFraction = (v: number): string => `${fixed(v * 100, 2)}%`;
/** Value that is already a percent — append "%" only. */
export const pctRaw = (v: number): string => `${fixed(v, 2)}%`;
/** The key numbers (per year, worst fall, winners) read the same everywhere: one decimal. */
export const keyPctFromFraction = (v: number): string => `${fixed(v * 100, 1)}%`;
export const keyPctRaw = (v: number): string => `${fixed(v, 1)}%`;
/** Plain ratio / score with two decimals. */
export const num2 = (v: number): string => fixed(v, 2);
/** Plain count / value with one decimal (e.g. trades-per-year, bars held). */
export const num1 = (v: number): string => fixed(v, 1);
/** Whole-number count, with separators; `plainInt` is the same for a saved file. */
export const int = (v: number): string => unsignedZero(Math.round(v).toLocaleString());
export const plainInt = (v: number): string => String(Math.round(v));
/** Currency-ish value (equity, capital, net profit). */
export const money = (v: number): string =>
  unsignedZero(v.toLocaleString(undefined, { maximumFractionDigits: 0 }));

/** Money with cents: funding totals are often small next to the account, and parts must add up. */
export const moneyCents = (v: number): string =>
  unsignedZero(v.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 }));

/** Price display that keeps meaningful precision for FX and fractional assets. */
export const price = (v: number): string =>
  new Intl.NumberFormat(undefined, { useGrouping: false, maximumSignificantDigits: 8 }).format(v);

/**
 * THE canonical Expectancy format.
 * Expectancy is stored as an average per-trade return already expressed in
 * percent (e.g. 0.695 = 0.70% per trade), so we only append "%". Previously
 * KpiCards multiplied by 100 ("69.524%") and report.ts dropped the unit
 * entirely ("0.70") — both wrong/inconsistent. This is the one true form.
 */
const expectancy = (v: number): string => `${fixed(v, 2)}%`;

// ---- registry ------------------------------------------------------------

// Labels and groups mirror the backend registry
// (photondesk/backend/photondesk/services/metric_registry.py `_ENTRIES`), so the
// offline fallback shows the same RealTest-style names as the live registry.
export const METRIC_META: Record<string, MetricMeta> = {
  // ---------------- Return ----------------
  NetProfit: { label: "Net Profit", format: money, polarity: "higher", group: "Return", desc: "Total profit in account currency after all trades. Higher is better." },
  TotalReturnPct: { label: "Total Return", format: pctRaw, polarity: "higher", group: "Return", desc: "Cumulative return over the whole backtest, as a percent of starting capital. Higher is better." },
  CAGR: { label: "Per year", format: keyPctFromFraction, polarity: "higher", group: "Return", desc: "CAGR, compound annual growth rate — the equivalent yearly return that produces the final equity. Higher is better." },
  ROR: { label: "ROR", format: keyPctFromFraction, polarity: "higher", group: "Return", desc: "Annualized rate of return. Higher is better." },
  "Final Equity": { label: "Account", format: money, polarity: "higher", group: "Return", desc: "Account value at the end of the backtest. Higher is better." },
  "Initial Capital": { label: "Initial Capital", format: money, polarity: "neutral", group: "Return", desc: "Starting account value the backtest was sized against." },
  Interest: { label: "Interest", format: money, polarity: "neutral", group: "Return", desc: "Interest on cash no position used, part of the net profit. Only a run with IdleCash has it." },

  // ---------------- Risk ----------------
  MaxDD: { label: "Worst fall", format: keyPctRaw, polarity: "lower", group: "Risk", desc: "MaxDD, maximum drawdown — the largest peak-to-trough equity decline, as a percent. Lower (shallower) is better." },
  MAR: { label: "MAR", format: num2, polarity: "higher", group: "Risk", desc: "MAR ratio — annualized return divided by maximum drawdown. Higher means more return per unit of worst-case loss." },
  Calmar: { label: "Calmar", format: num2, polarity: "higher", group: "Risk", desc: "Calmar ratio — annualized return divided by maximum drawdown. Higher is better." },
  Volatility: { label: "Volatility", format: pctRaw, polarity: "lower", group: "Risk", desc: "Annualized standard deviation of returns — how much equity swings around. Lower is steadier." },
  Sharpe: { label: "Sharpe", format: num2, polarity: "higher", group: "Risk", desc: "Sharpe ratio — risk-adjusted return (excess return per unit of total volatility). Higher is better; above 1 is generally good." },
  SharpeAboveInterest: { label: "Sharpe above interest", format: num2, polarity: "higher", group: "Risk", desc: "Sharpe of the returns above the rate idle cash earned. Only a run with IdleCash has it. Higher is better." },
  Sortino: { label: "Sortino", format: num2, polarity: "higher", group: "Risk", desc: "Sortino ratio — like Sharpe but penalizes only downside volatility. Higher is better." },
  RecoveryFactor: { label: "Recovery Factor", format: num2, polarity: "higher", group: "Risk", desc: "Total return divided by maximum drawdown — how much profit was earned per unit of worst-case loss. Higher is better." },
  VaR99: { label: "VaR 99%", format: pctFromFraction, polarity: "lower", group: "Risk", desc: "Value at Risk (99%) — the loss the worst 1% of periods exceed. Lower magnitude is better." },
  Skew: { label: "Skew", format: num2, polarity: "higher", group: "Risk", desc: "Skewness of returns. Positive skew (a few large gains) is generally preferable to negative." },
  UlcerIndex: { label: "Ulcer Index", format: num2, polarity: "lower", group: "Risk", desc: "Depth and duration of drawdowns combined. Lower means less painful underwater stretches." },
  KRatio: { label: "K-Ratio", format: num2, polarity: "higher", group: "Risk", desc: "Consistency of the equity curve's upward slope. Higher means steadier growth." },
  InformationRatio: { label: "Information Ratio", format: num2, polarity: "higher", group: "Risk", desc: "Active return relative to a benchmark per unit of tracking error. Higher is better." },
  AvgExposure: { label: "AvgExp", format: pctRaw, polarity: "neutral", group: "Exposure", desc: "Average fraction of capital deployed in the market over the backtest." },
  MaxExposure: { label: "MaxExp", format: pctRaw, polarity: "neutral", group: "Exposure", desc: "Largest fraction of capital deployed at any one time." },

  // ---------------- Trade ----------------
  Trades: { label: "Trades", format: int, polarity: "neutral", group: "Trade", desc: "Total number of closed trades. Too few makes other stats unreliable." },
  Trades_per_year: { label: "Trades/Yr", format: num1, polarity: "neutral", group: "Trade", desc: "Average number of trades per year — a sense of how active the strategy is." },
  PctWins: { label: "Winners", format: keyPctFromFraction, polarity: "higher", group: "Trade", desc: "PctWins, the share of trades that were profitable. Higher is better, but a high win rate with tiny wins can still lose money." },
  Expectancy: { label: "Expectancy", format: expectancy, polarity: "higher", group: "Trade", desc: "Average profit per trade as a percent of capital risked. Positive and higher is better." },
  AvgWin: { label: "AvgWin", format: pctRaw, polarity: "higher", group: "Trade", desc: "Average return of winning trades, as a percent. Higher is better." },
  AvgLoss: { label: "AvgLoss", format: pctRaw, polarity: "lower", group: "Trade", desc: "Average return of losing trades, as a percent. Smaller magnitude is better." },
  WinLen: { label: "WinLen", format: num1, polarity: "neutral", group: "Trade", desc: "Average number of bars a winning trade is held." },
  LossLen: { label: "LossLen", format: num1, polarity: "neutral", group: "Trade", desc: "Average number of bars a losing trade is held." },
  ProfitFactor: { label: "Profit factor", format: num2, polarity: "higher", group: "Trade", desc: "Gross profit divided by gross loss. Above 1 is profitable; higher is better." },
  TharpSQN: { label: "SQN", format: num2, polarity: "higher", group: "Trade", desc: "System Quality Number (Van Tharp) — expectancy scaled by trade count and consistency. Higher is better." },
  MAE: { label: "Worst point of a trade", format: pctRaw, polarity: "lower", group: "Trade", desc: "MAE. The worst point of any single trade, percent of the starting money." },
  MFE: { label: "Best point of a trade", format: pctRaw, polarity: "higher", group: "Trade", desc: "MFE. The best point of any single trade, its exit included, percent of the starting money." },
  MaxConsecWins: { label: "Max Consec. Wins", format: int, polarity: "neutral", group: "Trade", desc: "Longest streak of consecutive winning trades. Context for streak risk — not good/bad on its own." },
  MaxConsecLosses: { label: "Max Consec. Losses", format: int, polarity: "lower", group: "Trade", desc: "Longest streak of consecutive losing trades — the worst losing run you would have had to sit through. Shorter is easier to stomach." },
  Periods: { label: "Bars", format: int, polarity: "neutral", group: "Trade", desc: "Number of bars/periods in the backtest." },
};

/** Ordered list of groups for rendering. */
export const METRIC_GROUPS: MetricGroup[] = ["Return", "Risk", "Exposure", "Trade"];

/**
 * Format a metric value using the registry. Unknown keys fall back to a plain
 * two-decimal number so new engine metrics still render sensibly.
 */
export function formatMetric(key: string, value: number): string {
  const meta = METRIC_META[key];
  if (meta) return meta.format(value);
  return num2(value);
}

/** Human label for a metric key (falls back to the raw key). */
export function metricLabel(key: string): string {
  return METRIC_META[key]?.label ?? key;
}

/** Polarity for a metric key (defaults to neutral for unknown keys). */
export function metricPolarity(key: string): MetricPolarity {
  return METRIC_META[key]?.polarity ?? "neutral";
}

// ---- run-to-run deltas (X9) ----------------------------------------------

export interface MetricDelta {
  /** Signed raw change (current − previous), in the metric's stored units. */
  diff: number;
  /** Signed change formatted in the metric's display units (e.g. "+0.18", "-3.00%"). */
  text: string;
  /**
   * Whether the change is an improvement for this metric's polarity:
   * true (better), false (worse), or null for neutral metrics where
   * "better/worse" is meaningless.
   */
  improved: boolean | null;
}

// Below this magnitude (in stored units) a change is treated as noise — no
// delta is shown, so identical reruns don't flicker a meaningless "+0.00".
const DELTA_EPSILON = 1e-9;

/**
 * Compute the run-to-run change of a metric against a previous run's value.
 * Returns `null` when there is no previous value or the change is negligible.
 *
 * The magnitude is formatted with the same per-metric formatter used
 * everywhere else (so a CAGR delta shows as a percent, a Sharpe delta as a
 * plain number), and `improved` is derived from the metric's polarity.
 */
export function metricDelta(
  key: string,
  current: number,
  previous: number | null | undefined,
): MetricDelta | null {
  if (previous === null || previous === undefined || !Number.isFinite(previous)) return null;
  if (!Number.isFinite(current)) return null;
  const diff = current - previous;
  if (Math.abs(diff) < DELTA_EPSILON) return null;

  const sign = diff > 0 ? "+" : "-";
  const text = `${sign}${formatMetric(key, Math.abs(diff))}`;

  const polarity = metricPolarity(key);
  let improved: boolean | null = null;
  if (polarity === "higher") improved = diff > 0;
  else if (polarity === "lower") improved = diff < 0;

  return { diff, text, improved };
}

// ---- derived-metric normalization (F1b) ----------------------------------

/** A finite number, or undefined if the value is missing / non-finite. */
const finite = (v: unknown): number | undefined =>
  typeof v === "number" && Number.isFinite(v) ? v : undefined;

/**
 * Return a display copy of a run's `metrics` (B6: the engine is the source of
 * truth).
 *
 * Current engines emit MAR = ROR / (MaxDD / 100) and Calmar = MAR, so those
 * values pass through untouched. Missing values stay missing (no silent 0).
 *
 * Runs saved before the 2026-08 engine fix stored MAR ~100x too small
 * (decimal ROR divided by percent MaxDD). That legacy value is recognised
 * exactly (MAR == ROR / |MaxDD|) and rescaled; Calmar then follows MAR, as it
 * does in current engines. Non-finite inputs are dropped, never rendered.
 *
 * Use this for every surface that shows STORED run metrics. The comparison
 * workbench and strategy table (`/api/stats`) recompute with the current engine,
 * so a legacy run's MAR there already equals this rescaled value
 * (backend `tests/test_compare_api.py::test_legacy_mar_run_shows_the_overview_value_in_compare`).
 */
export function normalizeDisplayMetrics(
  metrics: Record<string, number | null> | null | undefined,
): Record<string, number> {
  if (!metrics) return {};
  const out: Record<string, number> = {};
  for (const [key, value] of Object.entries(metrics)) {
    const v = finite(value);
    if (v !== undefined) out[key] = v;
  }
  const ror = out.ROR ?? out.CAGR;
  const maxDd = out.MaxDD;
  const mar = out.MAR;
  if (mar !== undefined && mar !== 0 && ror !== undefined && maxDd) {
    const legacy = ror / Math.abs(maxDd);
    if (Math.abs(mar - legacy) <= 1e-9 * Math.max(1, Math.abs(legacy))) {
      out.MAR = mar * 100;
      out.Calmar = out.MAR;
    }
  }
  return out;
}

// ---- orphaned extended metrics (X7) --------------------------------------

/**
 * The orphaned slice of the `/runs/{id}/extended-metrics` payload we surface.
 * Typed structurally (not as the full `ExtendedMetrics`) so this module stays
 * free of a `types/run` import cycle and accepts any object carrying these keys.
 */
interface ExtendedMetricsLike {
  recovery_factor?: number;
  max_consecutive_wins?: number;
  max_consecutive_losses?: number;
}

/**
 * Map the snake_case extended-metrics payload onto the canonical METRIC_META
 * keys so the previously orphaned metrics (recovery factor, win/loss streaks)
 * render in FullStatsTable/KpiCards like any other metric.
 *
 * Only the GENUINELY orphaned metrics are mapped. Sortino, Calmar, Expectancy,
 * AvgWin and AvgLoss are already emitted by the engine into a run's `metrics`
 * dict (and corrected by `normalizeDisplayMetrics`), so re-mapping the extended
 * copies would clobber those canonical values — they are deliberately skipped.
 *
 * Non-finite values are dropped so no surface ever renders `NaN`. The result is
 * a plain `{key: number}` slice meant to be MERGED into a run's display metrics.
 */
export function extendedMetricsToDisplay(
  ext: ExtendedMetricsLike | null | undefined,
): Record<string, number> {
  if (!ext) return {};
  const out: Record<string, number> = {};
  const put = (key: string, value: number | undefined): void => {
    const v = finite(value);
    if (v !== undefined) out[key] = v;
  };
  put("RecoveryFactor", ext.recovery_factor);
  put("MaxConsecWins", ext.max_consecutive_wins);
  put("MaxConsecLosses", ext.max_consecutive_losses);
  return out;
}

// ---- engine metric states (B5) -------------------------------------------

/**
 * The engine's per-metric exceptional states (`positive_infinity`,
 * `unavailable`) recorded in a run receipt, or an empty object.
 */
export function metricStatesFromReceipt(
  receipt: Record<string, unknown> | null | undefined,
): Record<string, { status: "positive_infinity" | "unavailable"; reason?: string }> {
  const result = receipt?.result;
  if (!result || typeof result !== "object" || Array.isArray(result)) return {};
  const states = (result as Record<string, unknown>).metric_states;
  if (!states || typeof states !== "object" || Array.isArray(states)) return {};
  return states as Record<string, { status: "positive_infinity" | "unavailable"; reason?: string }>;
}
