// Trade fields the engine keeps that the trade type does not name.

import type { TradeRecord } from "@/types/run";

const field = (t: TradeRecord, key: string): unknown => (t as unknown as Record<string, unknown>)[key];

/** Plain names for the engine's exit order kinds. */
const EXIT_REASONS: Record<string, string> = {
  market: "Exit rule",
  stop: "Stop",
  limit: "Limit (target)",
  eod: "End of data",
  end_of_data: "End of data",
};

/** What closed a trade, in plain words ("Not recorded" for runs without it). */
export function exitReason(trade: TradeRecord): string {
  const kind = String(field(trade, "exit_kind") ?? "").trim().toLowerCase();
  if (!kind) return "Not recorded";
  return EXIT_REASONS[kind] ?? kind.replace(/_/g, " ");
}

/** Funding a trade paid (negative) or received over its life, when the run charged funding. */
export function tradeFunding(trade: TradeRecord): number | null {
  const v = field(trade, "funding_accrual");
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}
