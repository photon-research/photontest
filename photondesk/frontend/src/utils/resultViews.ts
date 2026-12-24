// The results page: six tabs, and the views some of them hold. A view keeps the name links have always used for it
// ("breakdown", "journal"), so an old link, an agent or a shared address still opens the same thing.

import type { RunResult } from "@/types/run";

export const RESULT_TABS = ["Overview", "Trades", "Strategies", "Periods", "Robustness", "Runs"] as const;
export type ResultTab = (typeof RESULT_TABS)[number];

interface ViewDef {
  tab: ResultTab;
  label: string;
  /** It follows the chosen period; the others show the whole run or are not about one run. */
  period?: true;
  /** Only for such a run: an RTS script, a book with target weights. */
  only?: "script" | "target";
}

export const RESULT_VIEWS = {
  overview: { tab: "Overview", label: "Overview", period: true },
  trades: { tab: "Trades", label: "Closed trades", period: true },
  refused: { tab: "Trades", label: "Refused entries", only: "script" },
  strategies: { tab: "Strategies", label: "All", period: true },
  symbols: { tab: "Strategies", label: "By symbol", period: true },
  breakdown: { tab: "Strategies", label: "Breakdown", period: true },
  correlation: { tab: "Strategies", label: "Correlation", period: true },
  rebalance: { tab: "Strategies", label: "Weights", only: "target" },
  alone: { tab: "Strategies", label: "Alone", only: "script" },
  periods: { tab: "Periods", label: "Years, months and falls", period: true },
  exposure: { tab: "Periods", label: "Exposure", period: true },
  robustness: { tab: "Robustness", label: "This result" },
  signal: { tab: "Robustness", label: "Signal", only: "script" },
  runs: { tab: "Runs", label: "Compare" },
  journal: { tab: "Runs", label: "Journal" },
} as const satisfies Record<string, ViewDef>;
export type ResultView = keyof typeof RESULT_VIEWS;

const ALIASES: Record<string, ResultView> = { monthly: "periods", rolling: "periods", charts: "periods", weights: "rebalance", sweep: "robustness", analysis: "robustness", walkforward: "robustness" };

export const viewDef = (view: ResultView): ViewDef => RESULT_VIEWS[view];

/** The view a link or an agent names, in any case; null for a name nobody ever used. */
export function viewFromLink(name: string | null): ResultView | null {
  const v = name?.toLowerCase() ?? "";
  return v in RESULT_VIEWS ? (v as ResultView) : ALIASES[v] ?? null;
}

/** The views this run has, in the order they stand. */
export function runViews(run: RunResult): ResultView[] {
  return (Object.keys(RESULT_VIEWS) as ResultView[]).filter((v) => {
    const { only } = viewDef(v);
    return !only || (only === "script" ? !!run.kind?.startsWith("rts_") : !!run.target);
  });
}

/** What a tab opens on: the weights of a weights book, the symbols of a run with one strategy, else its first view. */
export function firstView(tab: ResultTab, run: RunResult): ResultView {
  if (tab === "Strategies") {
    if (run.target) return "rebalance";
    const names = new Set((run.trades ?? []).map((t) => t.strategy_name));
    const curves = Object.keys(run.equity_series?.curves ?? {}).filter((key) => key.startsWith("Strategy: "));
    if (Math.max(names.size, curves.length) <= 1) return "symbols";
  }
  return runViews(run).find((v) => viewDef(v).tab === tab)!;
}
