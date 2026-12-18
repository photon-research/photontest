export type RunStatus = "pending" | "queued" | "running" | "completed" | "failed" | "cancelled" | "orphaned";

export const TERMINAL_RUN_STATUSES: ReadonlySet<RunStatus> = new Set([
  "completed",
  "failed",
  "cancelled",
  "orphaned",
]);

export interface RunSummary {
  id: string;
  session_id: string;
  run_number: number;
  status: RunStatus;
  sharpe: number | null;
  /** Headline metrics for the run history list (null before completion). */
  cagr?: number | null;
  max_dd?: number | null;
  trades?: number | null;
  target_fill_count?: number | null;
  target_episode_count?: number | null;
  error_message: string | null;
  created_at: string;
  duration_ms: number | null;
  warning_count: number;
  // L14: promote/shortlist a RUN. Optional for back-compat with older fixtures /
  // payloads; the backend always sends them (defaulting to false / []).
  favorite?: boolean;
  tags?: string[];
  /** Short run label and notes (workbench). */
  label?: string | null;
  notes?: string;
  /** Set when the run belongs to a sweep or an optimization (listed behind it). */
  sweep_id?: string | null;
  optimization_id?: string | null;
  /** "agent" for a run an external agent submitted. */
  source_kind?: string | null;
}

export interface RunListItem {
  id: string;
  session_id: string;
  session_name: string | null;
  run_number: number;
  status: RunStatus;
  created_at: string;
  duration_ms: number | null;
  sharpe: number | null;
  cagr: number | null;
  max_dd: number | null;
  cagr_mdd: number | null;
  trades: number | null;
  target_fill_count?: number | null;
  target_episode_count?: number | null;
  win_rate: number | null;
  profit_factor: number | null;
  warning_count: number;
  // L14: promote/shortlist a RUN. Optional for back-compat; the backend always
  // sends them (defaulting to false / []).
  favorite?: boolean;
  tags?: string[];
  /** Short run label and notes (workbench). */
  label?: string | null;
  notes?: string;
  sweep_id?: string | null;
  optimization_id?: string | null;
  source_kind?: string | null;
}

/** Paginated envelope for GET /api/runs (X12): page items + full filtered total. */
export interface RunListPage {
  items: RunListItem[];
  total: number;
}

export interface EquitySeries {
  dates: string[];
  curves: Record<string, number[]>;
  drawdowns?: Record<string, number[]>;
  /** Exposure per bar as fractions of equity: "Combined" (gross), "Combined_net"
   *  (long - short) and "Strategy: X [alloc]" (gross); absent on older runs. */
  exposure?: Record<string, (number | null)[]> | null;
  /** Intraday runs: the session (trading day) of each bar, e.g. 20250104. */
  session_labels?: (number | string)[] | null;
  timeframe?: string;
  is_intraday?: boolean;
  bars_per_session?: number;
  trading_days_per_year?: number;
}

export interface TradeRecord {
  symbol: string;
  strategy_name?: string;
  /** Diagnostic tracker trade; excluded from account-level statistics. */
  is_tracker?: boolean;
  /** The same mark as some runs save it. */
  tracker?: boolean;
  /** Whether this trade participates in the real portfolio account. */
  account_participating?: boolean;
  side: string;
  // Real runs return integer bar indices here, not date strings; historical /
  // synthetic data may return 'YYYY-MM-DD' strings. Resolve via *_idx + the run's
  // equity_series.dates axis (see resolveTradeTime in TradeChart).
  entry_date: string | number;
  exit_date: string | number;
  entry_date_idx?: number;
  exit_date_idx?: number;
  /** Exact execution timestamp when the engine has one (for example, a clipped source bar). */
  entry_timestamp?: string | null;
  exit_timestamp?: string | null;
  /** Source timing basis for modeled/coarse fills; absent on legacy trades. */
  entry_timing_basis?: string | null;
  exit_timing_basis?: string | null;
  entry_price: number;
  exit_price: number;
  pnl: number;
  pnl_pct: number;
  bars_held: number;
  // L3 per-trade depth. Optional: present on real runs (the engine emits mae_pnl/
  // mfe_pnl as fractions of the entry value; run_manager turns them into dollars,
  // surfaces quantity + derives r_multiple), absent on older/synthetic runs: the
  // UI renders a dash when missing.
  /** Quantity held (= |shares|). */
  quantity?: number;
  /** Maximum Adverse Excursion in dollar PnL (deepest unrealized loss, ≤ 0). */
  mae_pnl?: number;
  /** Maximum Favorable Excursion in dollar PnL (best unrealized gain, ≥ 0). */
  mfe_pnl?: number;
  /** Reward-to-risk: realized pnl / |mae_pnl| (both dollars). null when there is no adverse MAE. */
  r_multiple?: number | null;
}

export interface OhlcBar {
  time: string; // ISO date string 'YYYY-MM-DD' (lightweight-charts v5 daily time)
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface RunBars {
  symbol: string;
  bars: OhlcBar[];
}

// X25: one-click signal probe (entry-signal match-rate before a full backtest).
export interface ProbeStrategy {
  name: string;
  entry_setup: string;
  total_bars: number;
  entry_matches: number;
  match_rate: number;
  symbols_with_matches: number;
  total_symbols: number;
  sampled: boolean;
  error: string | null;
}

export interface ProbeResult {
  data_source: string;
  max_dates: number;
  strategies: ProbeStrategy[];
  error: string | null;
}

// X-IDEA-01: why one entry did or did not happen, from the engine's allocator trace.
export interface TradeExplanation {
  strategy: string;
  symbol: string;
  date: string;
  decision: "filled" | "scheduled_not_filled" | "rejected" | "no_signal";
  reason: string | null;
  signal_date: string | null;
  allocation_date: string | null;
  score: number | null;
  /** Allocator decision order; null when the selector records no order. */
  rank: number | null;
  candidates_ranked: number;
  cutoff_score: number | null;
  setup_skip: Record<string, unknown> & { expression?: string | null };
  sizing: Record<string, unknown>;
  entry_stop: number | null;
  entry_limit: number | null;
  fill: { outcome: string; filled_shares?: number | null; exec_price?: number | null } | null;
  blockers: Record<string, unknown>;
  exit: { exit_rule: string | null; exit_stop: string | null; exit_limit: string | null; exit_price: number | null };
}

// L13: a runnable standalone Python script exported from a session/run.
export interface CodeExport {
  filename: string;
  code: string;
}

export interface ExecutionPreview {
  schema_version: string;
  stage: string;
  manifest_id?: string | null;
  manifest_sha256?: string | null;
  fields: Record<string, unknown>;
  semantic_field_provenance: Record<string, string>;
  data_trust: Record<string, unknown>;
  data_identity: Record<string, unknown>;
}

/** Executed source/test/strategy clock facts carried by newer run receipts. */
export interface TemporalContract {
  schema_version?: string;
  timeframe?: string;
  is_intraday?: boolean;
  bars_per_session?: number;
  trading_days_per_year?: number;
  bar_label?: string;
  session_policy?: Record<string, unknown> | null;
  phases?: Record<string, string>;
  source_clock?: Record<string, unknown>;
  test_clock?: Record<string, unknown>;
  strategy_clocks?: Record<string, Record<string, unknown>>;
  execution_sources?: Record<string, unknown>;
  [key: string]: unknown;
}
export interface ExtendedMetrics {
  recovery_factor: number;
  max_consecutive_wins: number;
  max_consecutive_losses: number;
}

export interface MetricState {
  status: "positive_infinity" | "unavailable";
  reason?: string;
}

export type MetricStates = Record<string, MetricState>;

export interface RunLogEntry {
  ts: number;
  type: "progress" | "log" | "error";
  level: "info" | "warning" | "error";
  message: string;
}

export interface RunResult {
  id: string;
  session_id: string;
  run_number: number;
  status: RunStatus;
  error_message: string | null;
  metrics: Record<string, number> | null;
  benchmark_metrics?: BenchmarkMetrics | null;
  equity_series: EquitySeries | null;
  trades: TradeRecord[] | null;
  entry_signal_matches?: number | null;
  target?: TargetResult | null;
  duration_ms: number | null;
  created_at: string;
  logs: RunLogEntry[] | null;
  optimization_id?: string | null;
  optimization_trial_id?: number | null;
  // L14: promote/shortlist a RUN. Optional for back-compat; the backend always
  // sends them (defaulting to false / []).
  favorite?: boolean;
  tags?: string[];
  label?: string | null;
  notes?: string;
  portfolio_config?: Record<string, unknown> | null;
  /** Immutable reproducibility identity published atomically with completion. */
  receipt?: Record<string, unknown> | null;
  started_at?: string | null;
  finished_at?: string | null;
  /** How the run's script was kept: the portfolio's own text, or written from its config. */
  source_kind?: "session" | "generated" | null;
  /** On a new run: the previous run's number when this run has the same config. */
  repeats_run_number?: number | null;
  /** True when a run request answered with this earlier run because nothing changed. */
  reused?: boolean;
  /** Null for an ordinary backtest. */
  kind?: RunKind | null;
  /** RTS runs: the run_rts tables, the files the script wrote, warnings. */
  rts?: RtsRunData | null;
}

/** An authored-RTS operation; a session's plain Run is a "backtest". */
export type RtsRunKind = "rts_test" | "rts_optimize" | "rts_scan" | "rts_orders";
export type RunKind = "backtest" | RtsRunKind;

export interface RtsTable {
  columns: string[];
  rows: (string | number | boolean | null)[][];
}

export interface RtsRunData {
  kind: RtsRunKind;
  tables: Record<string, RtsTable>;
  files: { name: string; size: number }[];
  warnings: string[];
  /** Paths the script wrote outside the run (listed, not stored). */
  external_paths?: string[];
  /** Orders: the native text order list. */
  orders_text?: string;
  /** The data the run read (run_rts data_used); origin "script" or "default (...)". */
  data_used?: RtsDataUsed | null;
  /** Test: total Settings Funding cash flow (negative = paid); null when funding is off. */
  funding?: number | null;
  /** Test: the engine's exceptional metric states (an RTS run has no receipt). */
  metric_states?: MetricStates;
  core_path?: string | null;
  core_fallback?: { requested?: string; reason?: string } | null;
}

export interface RtsDataUsed {
  source: string;
  origin: string;
  rows: number;
  symbols: number;
  first_bar: string | null;
  last_bar: string | null;
  size?: number;
  mtime?: string;
}

/** Statistics a benchmark curve can have, in the units of `run.metrics`. */
export type BenchmarkMetricKey =
  | "NetProfit" | "TotalReturnPct" | "CAGR" | "MaxDD" | "Volatility" | "Sharpe" | "Sortino" | "MAR";

/** A benchmark picked after the run (GET /api/runs/{id}/benchmark). */
export interface RunBenchmark {
  run_id: string;
  symbol: string;
  /** Where the prices came from, in plain words. */
  source: string | null;
  /** One value per bar of the run, null where there is no price; null for a window's answer. */
  equity: (number | null)[] | null;
  benchmark_metrics: BenchmarkMetrics;
}

export interface BenchmarkMetrics {
  status: "available" | "unavailable";
  diagnostic?: string | null;
  benchmark_id: string;
  benchmark_label: string;
  /** These three describe a benchmark saved with the run. */
  periods_per_year?: number;
  return_basis?: string;
  alignment_basis?: string;
  interval?: { start: string; end: string; observations: number };
  strategy?: Partial<Record<BenchmarkMetricKey, number | null>>;
  benchmark?: Partial<Record<BenchmarkMetricKey, number | null>>;
  relative?: Partial<{
    InformationRatio: number;
    Alpha: number;
    Beta: number;
    TreynorRatio: number;
    /** Of a picked benchmark; null when it cannot be worked out. */
    Correlation: number | null;
  }>;
  relative_status?: "available" | "unavailable";
  relative_diagnostic?: string | null;
}

export interface TargetResult {
  schema_version: string;
  decisions: Array<Record<string, unknown>>;
  adjustments: Array<Record<string, unknown>>;
  orders: Array<Record<string, unknown>>;
  fills: Array<Record<string, unknown>>;
  trade_episodes: Array<Record<string, unknown>>;
  metrics: Record<string, number | null>;
}
