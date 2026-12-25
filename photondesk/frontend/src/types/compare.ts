// Comparison workbench types (mirror photondesk/backend routes/compare.py).

export type MetricUnit = "money" | "pct" | "fraction" | "ratio" | "int" | "count";
export type GoodDirection = "higher" | "lower" | "neutral";

export interface RegistryMetric {
  key: string;
  label: string;
  group: string;
  unit: MetricUnit;
  good_direction: GoodDirection;
  description: string;
  order: number;
}

export interface MetricRegistry {
  groups: string[];
  metrics: RegistryMetric[];
}

export type StatsPeriod = "full" | "is" | "oos" | "custom" | "year";

export interface ConfigChange {
  key: string;
  from: unknown;
  to: unknown;
}

export interface StatsRow {
  run_id: string;
  session_id: string;
  /** "Full", "IS", "OOS", "Custom" or a year such as "2021". */
  period: string;
  start: string | null;
  end: string | null;
  bars: number;
  metrics: Record<string, number | null> | null;
  metric_states: Record<string, { status: string; reason?: string }>;
  changed: ConfigChange[];
  /** scope "strategies" only: the strategy name; null on the portfolio row and on
   *  the line for the account's money that no strategy owns. */
  strategy?: string | null;
  is_portfolio?: boolean;
  /** A strategy that trades beside the account, not in it. */
  is_tracker?: boolean;
  /** "engine": saved run-time values; "window": recomputed for the window. */
  source?: "engine" | "window" | "missing";
  /** Strategy NetProfit as a percent of the portfolio's; null for a tracker. */
  contribution?: number | null;
  /** Correlation of the strategy's bar returns with the portfolio's. */
  corr_to_book?: number | null;
}

export type StatsScope = "runs" | "strategies";

export interface StatsResponse {
  period: StatsPeriod;
  split_date: string | null;
  rows: StatsRow[];
  /** scope "strategies" only: false for runs saved before strategy stats were kept. */
  strategies_saved?: Record<string, boolean>;
}

export type PeriodFreq = "M" | "Q" | "Y";

export interface RunPeriods {
  run_id: string;
  freq: PeriodFreq;
  periods: string[];
  curves: Record<string, (number | null)[]>;
  primary: string | null;
}

export interface RunExposure {
  run_id: string;
  dates: string[];
  exposure: number[];
}

export interface StrategyExposure {
  run_id: string;
  dates: string[];
  /** Gross exposure per bar, percent of the money the strategy sizes from. */
  series: Record<string, number[]>;
}

/** The engine's P&L breakdown saved with a run (W4-A); arrays align with `dates`. */
export interface PnlAttribution {
  basis?: string;
  contribution_basis?: string;
  dates: string[];
  portfolio_pnl: number[];
  external_flows?: number[];
  by_strategy: Record<string, number[]>;
  by_side: Record<string, number[]>;
  by_stats_group: Record<string, number[]>;
  account_residual: number[];
  contribution_prior_equity?: number[];
  contributions?: {
    portfolio: number[];
    by_strategy: Record<string, number[]>;
    by_side: Record<string, number[]>;
    by_stats_group: Record<string, number[]>;
    account_residual: number[];
  };
}

/** One entry a limit turned away (engine option include_refused_entries). */
export interface RefusedEntry {
  date: string;
  strategy: string;
  symbol: string;
  reason_code: number;
  /** The limit, e.g. MaxPositions. */
  cap_name: string;
  cap_owner_type: "strategy" | "stats_group" | "account" | string;
  /** The strategy or StatsGroup whose limit it was. */
  cap_owner: string;
}

/** One page of a run's refused entries; total is null when the run did not record them. */
export interface RefusedEntriesPage {
  run_id: string;
  total: number | null;
  offset: number;
  rows: RefusedEntry[];
}

export interface RunPnlAttribution {
  run_id: string;
  /** Null when the run did not record it (engine option include_pnl_attribution). */
  pnl_attribution: PnlAttribution | null;
  /** Refused entries the run recorded, or null when it did not record them. */
  refused_entries: number | null;
}
