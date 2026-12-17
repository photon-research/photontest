export type SweepStatus = "pending" | "running" | "completed" | "partial" | "failed" | "cancelled" | "interrupted";

export interface SweepParamRange {
  min: number;
  max: number;
  step: number;
}

export interface SweepParam {
  path: string;
  values?: (number | string)[];
  range?: SweepParamRange;
}

/** Search strategy for resolving the parameter grid (L8). */
export type SweepSearch = "grid" | "random" | "coarse";

export interface SweepSpec {
  params: SweepParam[];
  sort_by?: string;
  sort_ascending?: boolean;
  /** "grid" (full Cartesian, default), "random" (seeded sample), or "coarse". */
  search?: SweepSearch;
  /** Run cap for random/coarse search. Ignored for grid. */
  max_runs?: number;
  /** Seed for reproducible random sampling. */
  seed?: number;
}

export interface SweepSummary {
  id: string;
  session_id: string;
  status: SweepStatus;
  total_runs: number;
  completed_runs: number;
  failed_runs: number;
  created_at: string;
  updated_at: string;
  /** "script" or "alone" for RTS script jobs; absent for parameter sweeps. */
  kind?: string | null;
}

export interface SweepOut extends SweepSummary {
  sweep_spec: Record<string, unknown>;
  best_run_id: string | null;
}

export interface SweepRunResult {
  run_id: string;
  run_number: number;
  status: string;
  params: Record<string, number | string>;
  metrics: Record<string, number> | null;
  duration_ms: number | null;
}

export interface SweepDetail {
  sweep: SweepOut;
  runs: SweepRunResult[];
}

export interface SweepProgressEvent {
  type: "sweep_started" | "run_started" | "run_completed" | "run_failed" | "sweep_completed" | "sweep_cancelled" | "keepalive";
  sweep_id: string;
  run_id?: string;
  run_index?: number;
  total_runs?: number;
  params?: Record<string, number | string>;
  metrics?: Record<string, number>;
  error?: string;
  status?: string;
  best_run_id?: string;
}
