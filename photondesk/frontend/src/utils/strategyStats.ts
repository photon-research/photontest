import type { EquitySeries, TradeRecord } from "@/types/run";
import { day, primaryCurveKey } from "@/utils/resultPeriod";
import { earned, growth, steps } from "@/utils/returns";
import { dailyCloses } from "@/utils/rolling";

/** The account's idle cash, interest and costs that no strategy owns: money, not a strategy. */
export const LEFTOVER_CASH_LABEL = "Cash outside strategies";

/** What the strategies' percentages are of, as a sentence without its full stop. */
export function percentBaseLabel(series: EquitySeries | null | undefined): string {
  const saved = series?.strategy_percent;
  const strategies = Object.keys(series?.curves ?? {}).filter((key) => key.startsWith("Strategy: ")).length;
  if (!saved && strategies > 1) return "Older run: strategy percentages were measured the earlier way";
  const bases = new Set(Object.values(saved ?? {}).map((s) => s.percent_base));
  if (!bases.has("allocation")) return "Strategy percentages are of the account";
  return bases.has("account") ? "Strategy percentages are of the account, or of a strategy's own allocation" : "Strategy percentages are of the strategy's own allocation";
}

/** Whether a run needs that said: several strategies, or one that sizes from its own allocation. */
export function saysPercentBase(series: EquitySeries): boolean {
  return Object.keys(series.curves).filter((key) => key.startsWith("Strategy: ")).length > 1
    || Object.values(series.strategy_percent ?? {}).some((s) => s.percent_base === "allocation");
}

export interface StrategyStatsRow {
  name: string;
  trades: number;
  winRate: number;       // 0-100
  totalPnl: number;
  avgPnlPct: number;     // decimal e.g. 0.025
  profitFactor: number;
  avgBarsHeld: number;
}

/** Which trade field to bucket on. Defaults to the owning strategy; X13 also
 *  buckets by symbol to give a single-strategy run a per-symbol breakdown. */
export type StatsGroupKey = "strategy_name" | "symbol";

export function computeStrategyStats(
  trades: TradeRecord[],
  groupKey: StatsGroupKey = "strategy_name",
): StrategyStatsRow[] {
  if (trades.length === 0) return [];

  const groups = new Map<string, TradeRecord[]>();
  for (const t of trades) {
    const name =
      groupKey === "symbol" ? (t.symbol || "—") : (t.strategy_name || "Portfolio");
    if (!groups.has(name)) groups.set(name, []);
    groups.get(name)!.push(t);
  }

  const rows: StrategyStatsRow[] = [];
  for (const [name, stratTrades] of groups) {
    const wins = stratTrades.filter((t) => t.pnl > 0).length;
    const totalPnl = stratTrades.reduce((s, t) => s + t.pnl, 0);
    const avgPnlPct = stratTrades.reduce((s, t) => s + t.pnl_pct, 0) / stratTrades.length;
    const avgBarsHeld = stratTrades.reduce((s, t) => s + t.bars_held, 0) / stratTrades.length;

    const grossProfit = stratTrades.filter((t) => t.pnl > 0).reduce((s, t) => s + t.pnl, 0);
    const grossLoss = Math.abs(stratTrades.filter((t) => t.pnl < 0).reduce((s, t) => s + t.pnl, 0));
    const profitFactor = grossLoss === 0 ? (grossProfit > 0 ? Infinity : 0) : grossProfit / grossLoss;

    rows.push({
      name,
      trades: stratTrades.length,
      winRate: (wins / stratTrades.length) * 100,
      totalPnl,
      avgPnlPct,
      profitFactor,
      avgBarsHeld,
    });
  }

  return rows;
}

/** Pearson correlation of two equal-length return series. Guards zero-variance
 *  (constant series) by returning 0. */
function pearson(a: number[], b: number[]): number {
  const n = Math.min(a.length, b.length);
  if (n === 0) return 0;
  let sumA = 0;
  let sumB = 0;
  for (let i = 0; i < n; i++) {
    sumA += a[i];
    sumB += b[i];
  }
  const meanA = sumA / n;
  const meanB = sumB / n;
  let cov = 0;
  let varA = 0;
  let varB = 0;
  for (let i = 0; i < n; i++) {
    const da = a[i] - meanA;
    const db = b[i] - meanB;
    cov += da * db;
    varA += da * da;
    varB += db * db;
  }
  const denom = Math.sqrt(varA * varB);
  if (denom === 0) return 0;
  const r = cov / denom;
  return Number.isFinite(r) ? r : 0;
}

/** Pearson correlation matrix of aligned returns (a missing one counts as 0). Diagonal = 1, symmetric. */
export function correlationMatrix(
  returnsByName: Record<string, (number | null)[]>,
): { names: string[]; matrix: number[][] } {
  const names = Object.keys(returnsByName);
  const returns = names.map((n) => returnsByName[n].map((r) => r ?? 0));
  const matrix: number[][] = names.map((_, i) =>
    names.map((__, j) => {
      if (i === j) return 1;
      return pearson(returns[i], returns[j]);
    }),
  );
  return { names, matrix };
}

/** A run to compare with others, and the days its statistics are of. */
export interface ComparedRun {
  label: string;
  series: EquitySeries;
  start?: string | null;
  end?: string | null;
}

export interface SharedReturns {
  days: string[];
  returns: Record<string, (number | null)[]>;
}

/** What each run earned from one shared day to the next. Shared are the days that all runs have, once every run has traded:
 *  before its first trade a run moves with nothing. */
export function sharedReturns(runs: ComparedRun[]): SharedReturns {
  const daily = runs.map(({ label, series, start, end }) => {
    const key = primaryCurveKey(series.curves);
    const own = key ? earned(series, key) : { returns: [], added: false };
    const { days, values } = dailyCloses(series.dates, growth(own), series.session_labels);
    const traded = day(series.realtest_accounting?.realtest_first_entry_date ?? days[steps(values, own.added).findIndex((r) => !!r)] ?? "9999");
    const closes = new Map(days.map((d, i) => [d, values[i]] as const)
      .filter(([d, close]) => close !== null && d >= traded && d >= (start ?? "") && d <= (end ?? "9999")));
    return { label, added: own.added, closes };
  });
  const days = [...(daily[0]?.closes.keys() ?? [])].filter((d) => daily.every((run) => run.closes.has(d)));
  return {
    days: days.slice(1), // the first is where the money starts
    returns: Object.fromEntries(daily.map((run) => [run.label, steps(days.map((d) => run.closes.get(d)!), run.added).slice(1)])),
  };
}
