export type MCMethod = "trade_shuffle" | "returns_bootstrap" | "block_bootstrap";

export interface MonteCarloRunConfig {
  method: MCMethod;
  nSimulations: number;
  seed: number;
  blockSize?: number;
}
/** "incomplete" is a finished walk-forward in which some windows failed. */
export type AnalysisJobStatus = "pending" | "running" | "completed" | "incomplete" | "failed";

export interface AnalysisJob {
  job_id: string;
  type: "monte_carlo" | "walk_forward";
  method?: MCMethod;
  status: AnalysisJobStatus;
  progress: number;
  created_at: string;
  duration_ms: number | null;
}

export interface PercentileCurves {
  p5: number[];
  p25: number[];
  p50: number[];
  p75: number[];
  p95: number[];
}

export interface MetricDistribution {
  mean: number;
  median: number;
  std: number;
  p5: number;
  p25: number;
  p75: number;
  p95: number;
}

export interface OriginalRank {
  value: number;
  percentile: number;
}

export interface MonteCarloResult {
  job_id: string;
  /** Run this result was computed against (X17 staleness marking). */
  run_id?: string;
  status: AnalysisJobStatus;
  method: MCMethod;
  n_simulations: number;
  duration_ms: number | null;
  progress: number;
  percentile_curves: PercentileCurves | null;
  original_curve: number[] | null;
  metric_distributions: Record<string, number[]> | null;
  summary_stats: Record<string, MetricDistribution> | null;
  original_rank: Record<string, OriginalRank> | null;
  /** Core-owned diagnostics, present for block-bootstrap jobs. */
  risk_of_ruin?: Record<string, number>;
  lag1_autocorr_mean?: number;
  core_method?: string;
  sample_kind?: "trade" | "return" | "residual" | "entry";
  transformation?: string;
  sample_descriptor?: Record<string, unknown>;
  [key: string]: unknown;
}

/**
 * Canonical window shape consumed by the shared `WFWindowsTable` / `WFEquityChart`.
 *
 * Matches the backend's legacy rolling-OOS serialization (`run_walk_forward`,
 * AnalysisTab) field-for-field. The true-WFO optimizer emits a DIFFERENT backend
 * shape (`WfoWindow` below: date ranges + a grouped IS/OOS `metrics` block); the
 * OptimizeTab normalizes that into this shape via `wfoWindowsToTable` so a single
 * table/chart renders both paths. The `is_*`, `oos_annualized_return`,
 * `paired_metrics`, and `best_config` extras carry paired metrics (§5.1) and the
 * per-window winner for true WFO; they are absent for the OOS-only legacy table,
 * whose `oos_return` remains cumulative.
 */
export interface WFWindow {
  window_number: number;
  is_start: string;
  is_end: string;
  oos_start: string;
  oos_end: string;
  oos_return: number | null;
  oos_sharpe: number | null;
  oos_max_dd: number | null;
  oos_trades: number | null;
  profitable: boolean | null;
  status?: "completed" | "error";
  error?: string;
  is_return?: number | null;
  oos_annualized_return?: number | null;
  paired_metrics?: boolean;
  is_sharpe?: number | null;
  is_max_dd?: number | null;
  best_config?: Record<string, number | string> | null;
}

/** Paired IS/OOS values for one metric (§5.1 grouping). */
export interface IsOosMetric {
  is: number | null;
  oos: number | null;
}

/**
 * One window of the backend true-WFO serialization (`_serialize_wfo`): the IS-chosen
 * winner re-optimized per window, IS/OOS date ranges, the grouped IS/OOS `metrics`
 * block, and the per-window walk-forward efficiency. Distinct from `WFWindow` (the
 * flat table shape) — normalize via `wfoWindowsToTable`.
 */
export interface WfoWindow {
  window_number: number;
  status: string;
  best_config: Record<string, number | string> | null;
  is_objective: number | null;
  is_date_range: [string, string] | string[];
  oos_date_range: [string, string] | string[];
  oos_return: number;
  metrics: Record<string, IsOosMetric>;
  wfe: number | null;
}

export interface WfoStability {
  parameter_drift: Record<string, Array<{ window_index: number; value: number | string | boolean | null }>>;
  winner_churn: { changes: number; comparisons: number; rate: number | null };
  wfe_distribution: {
    per_window: Array<{ window_index: number; wfe: number }>;
    median: number | null;
    q1: number | null;
    q3: number | null;
    iqr: number | null;
  };
  window_status_counts: Record<string, number>;
}

/** The walk-forward optimization payload carried on `OptimizationOut.wfo`. */
export interface WfoPayload {
  n_windows: number;
  anchored: boolean;
  windows: WfoWindow[];
  param_history: Record<string, number | string>[];
  oos_equity: { dates: string[]; values: number[] } | null;
  wfe_mean: number | null;
  interpretation?: "independent_window_diagnostic" | string;
  aggregate_status?: "hypothetical_independent_window_index" | "unavailable_overlapping_windows" | "unavailable_invalid_opening_equity" | string;
  aggregate_reason?: string | null;
  aggregate_opening_equity?: number | null;
  stability?: WfoStability | null;
}

export interface WalkForwardResult {
  job_id: string;
  /** Run this result was computed against (X17 staleness marking). */
  run_id?: string;
  status: AnalysisJobStatus;
  duration_ms: number | null;
  progress: number;
  n_windows: number;
  windows: WFWindow[] | null;
  oos_equity: { dates: string[]; values: number[] } | null;
  full_sample_equity: { dates: string[]; values: number[] } | null;
  wf_metrics: Record<string, number> | null;
  full_sample_metrics: Record<string, number> | null;
  efficiency_ratios: Record<string, number> | null;
  [key: string]: unknown;
}
