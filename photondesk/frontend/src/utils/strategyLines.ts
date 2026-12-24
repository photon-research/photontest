import type { Earned } from "@/utils/returns";

/**
 * How the overview chart draws the strategies beside the account. Only the picture changes, never a result.
 * money: what each strategy really had; risk: every one from the account's own start, its returns
 * multiplied until it moves as much as the account, so a small strategy is no flat line.
 */
export const STRATEGY_LINES = ["money", "risk"] as const;
export type StrategyLines = (typeof STRATEGY_LINES)[number];

export const STRATEGY_LINES_LABEL: Record<StrategyLines, string> = {
  money: "As traded",
  risk: "Same risk",
};

/** A strategy that hardly moves (a cash reserve) is not blown up further than this. */
const MAX_SCALE = 10;

function volatility(returns: readonly (number | null)[]): number {
  const known = returns.filter((r): r is number => r !== null);
  if (known.length < 2) return 0;
  const mean = known.reduce((sum, r) => sum + r, 0) / known.length;
  return Math.sqrt(known.reduce((sum, r) => sum + (r - mean) ** 2, 0) / (known.length - 1));
}

/** What to multiply a strategy's returns by, so it moves as much as the account over the bars `[i0, i1]`. 1 when either never moved. */
export function riskScale(strategy: Earned, account: Earned, i0: number, i1: number): number {
  const own = volatility(strategy.returns.slice(i0, i1 + 1));
  const target = volatility(account.returns.slice(i0, i1 + 1));
  return own > 0 && target > 0 ? Math.min(MAX_SCALE, target / own) : 1;
}

/** The line with its returns multiplied; a compounding one cannot lose more than everything. */
export function scaled(line: Earned, by: number): Earned {
  if (by === 1) return line;
  return { ...line, returns: line.returns.map((r) => (r === null ? null : line.added ? r * by : Math.max(-1, r * by))) };
}
