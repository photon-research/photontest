import type { TradeRecord } from "@/types/run";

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

/** Simple percentage change between consecutive points. Returns an array of
 *  length (curve.length - 1). A zero previous value yields 0 (avoid div-by-0). */
export function computeReturns(curve: number[]): number[] {
  const out: number[] = [];
  for (let i = 1; i < curve.length; i++) {
    const prev = curve[i - 1];
    out.push(prev === 0 ? 0 : (curve[i] - prev) / prev);
  }
  return out;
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

/** Pearson correlation matrix of the equity curves' returns. Diagonal = 1,
 *  symmetric. Curves are reduced to returns via computeReturns first. */
export function correlationMatrix(
  curvesByName: Record<string, number[]>,
): { names: string[]; matrix: number[][] } {
  const names = Object.keys(curvesByName);
  const returns = names.map((n) => computeReturns(curvesByName[n]));
  const matrix: number[][] = names.map((_, i) =>
    names.map((__, j) => {
      if (i === j) return 1;
      return pearson(returns[i], returns[j]);
    }),
  );
  return { names, matrix };
}
