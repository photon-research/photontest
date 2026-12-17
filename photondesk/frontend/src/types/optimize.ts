import type { SweepParamRange } from "@/types/sweep";
import type { WfoPayload } from "@/types/analysis";

export type OptimizeStatus = "pending" | "running" | "interrupted" | "completed" | "failed" | "cancelled";

/** Search method for resolving the parameter space (§4.a). */
export type OptimizeMethod = "grid" | "random" | "genetic" | "bayesian";

export type OptimizeDirection = "max" | "min";

/** Target routing per spec §4.a: "engine.<opt>" | "strategy.<id>.<var>" | dot-path. */
export interface OptimizeParam {
  path: string;
  values?: (number | string)[];
  range?: SweepParamRange;
}

export interface OptimizeSpec {
  params: OptimizeParam[];
  /** Named preset OR safe expression. Default "sharpe" (full sample). */
  objective?: string;
  direction?: OptimizeDirection;
  method?: OptimizeMethod;
  n_iter?: number;
  seed?: number;
  n_workers?: number | null;
  overfit_gate?: boolean;
  max_trials?: number;
}

export interface WalkForwardOptimizeSpec {
  params: OptimizeParam[];
  objective: string;
  direction: OptimizeDirection;
  method: OptimizeMethod;
  n_windows: number;
  anchored: boolean;
  warmup_bars: number;
  n_iter?: number;
  seed?: number;
  capture_candidate_oos?: boolean;
}

/** Compact per-trial summary: §5.1 PAIRED IS/OOS metrics grouped by metric. */
export interface OptimizeTrialSummary {
  trial_id: number;
  config: Record<string, number | string>;
  objective: number | null;
  status: string;
  /** e.g. { Sharpe: { is: 1.2, oos: 0.9 } }. */
  metrics: Record<string, { full?: number | null; is?: number | null; oos?: number | null }>;
  error?: string;
}

/** Serialized overfitting-gate verdict (§4.e): DSR/PSR/PBO + verdict. */
export interface OverfitResult {
  dsr: number | null;
  psr: number | null;
  pbo: number | null;
  pbo_detail: Record<string, number | null>;
  reality_check_p: number | null;
  spa_p: number | null;
  n_trials: number;
  verdict: string;
  scope: string;
}

export interface OptimizationOut {
  id: string;
  session_id: string;
  spec: Record<string, unknown>;
  status: OptimizeStatus;
  total_trials: number;
  completed_trials: number;
  failed_trials: number;
  best_run_id: string | null;
  trial_summaries: OptimizeTrialSummary[];
  overfit: OverfitResult | null;
  /**
   * Walk-forward optimization payload (per-window winners + paired IS/OOS metrics +
   * WFE + stitched OOS curve) for `spec.method === "wfo"` rows; null otherwise. The
   * OptimizeTab renders the WFO panel from this (no separate fetch).
   */
  wfo?: WfoPayload | null;
  created_at: string;
  updated_at: string;
}

export interface OptimizeProgressEvent {
  type:
    | "optimization_started"
    | "trial_completed"
    | "trial_failed"
    | "optimization_completed"
    | "optimization_cancelled"
    | "optimization_failed"
    | "keepalive";
  optimization_id: string;
  run_id?: string;
  trial_id?: number;
  completed_trials?: number;
  total_trials?: number;
  failed_trials?: number;
  status?: string;
  best_run_id?: string;
  error?: string;
}

/** A ranked leaderboard row: §5.1 IS/OOS metric pairs plus DSR/PBO. */
export interface LeaderboardRow {
  run_id: string;
  dsr: number | null;
  pbo: number | null;
  n_trials: number | null;
  [key: string]: unknown;
}

/** Pairwise config + IS/OOS metric diff of two recorded experiments. */
export interface ExperimentDiff {
  a: string;
  b: string;
  config_diff: Record<string, unknown>;
  metric_diff: Record<string, unknown>;
  [key: string]: unknown;
}
