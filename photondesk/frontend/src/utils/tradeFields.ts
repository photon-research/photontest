// Trade fields the engine keeps that the trade type does not name.

import type { TradeRecord } from "@/types/run";

const field = (t: TradeRecord, key: string): unknown => (t as unknown as Record<string, unknown>)[key];

/** What closed a trade, in the backend's words ("Not recorded" for runs without it). */
export function exitReason({ closed_by: words }: TradeRecord): string {
  return words ? words[0].toUpperCase() + words.slice(1) : "Not recorded";
}

/** Funding a trade paid (negative) or received over its life, when the run charged funding. */
export function tradeFunding(trade: TradeRecord): number | null {
  const v = field(trade, "funding_accrual");
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}
