// Script sweeps and alone runs of an RTS session (photontest/rts_variants.py,
// docs/guides/RTS_SCRIPT_ANALYSIS.md). Both are stored as sweeps whose
// sweep_spec.kind is "script" or "alone".

import type { SweepOut } from "./sweep";
import type { TradeRecord } from "./run";

/** One number written in the script, with its 1-based, end-exclusive position. */
export interface ScriptNumber {
  name: string;
  value: number;
  file: string;
  line: number;
  col: number;
  end_line: number;
  end_col: number;
}

export type ScriptSweepMode = "list" | "pct" | "random";

export interface ScriptSweepRequest {
  numbers?: string[];
  mode: ScriptSweepMode;
  values?: Record<string, number[]>;
  pct?: number;
  n?: number;
  seed?: number;
  workers?: number;
  engine_options?: Record<string, unknown>;
}

/** The metrics each variant gets from the engine's calculator. */
export const SCRIPT_METRICS = ["NetProfit", "CAGR", "MaxDD", "Sharpe", "MAR", "Trades"] as const;
export type ScriptMetric = (typeof SCRIPT_METRICS)[number];
export type ScriptMetrics = Partial<Record<ScriptMetric, number | null>>;

export interface AloneUnitRef {
  kind: "strategy" | "statsgroup" | "portfolio";
  name: string;
}

/** One run of a job: a sweep variant or an alone unit. */
export interface ScriptJobRow {
  variant_id: string;
  numbers: Record<string, number>;
  status: "completed" | "failed";
  metrics?: ScriptMetrics;
  equity?: { dates: string[]; values: number[] };
  /** Alone units: this part's closed trades inside the full book. */
  in_book?: { trades: number; net_profit: number };
  error?: string;
  run_id?: string;
  duration_ms?: number;
  unit?: AloneUnitRef;
}

export interface ScriptSweepAnalysis {
  variants: ScriptJobRow[];
  n_trials?: number;
  registry_key?: string;
  seed?: number;
  equity_fan: { dates: string[]; percentiles: Record<string, number[]> };
  number_curves: Record<string, { value: number; variant_id: string; metrics: ScriptMetrics }[]>;
  grid: { x: number; y: number; variant_id: string; metrics: ScriptMetrics }[];
  error?: string;
}

/** A trade a unit takes alone that the full book does not. */
export interface MissedTrade extends Partial<TradeRecord> {
  unit: AloneUnitRef;
  strategy?: string;
  reason: string;
  reason_code: number | string | null;
  cap_owner: string | null;
}

export interface AloneAnalysis {
  units: ScriptJobRow[];
  missed_trades: MissedTrade[];
  error?: string;
}

/** A script job's stored request (sweep_spec), plus the written values of the swept numbers. */
export interface ScriptJobSpec extends ScriptSweepRequest {
  kind: "script" | "alone";
  portfolio_run_id?: string | null;
  written?: Record<string, number>;
}

export interface ScriptJobDetail<A = ScriptSweepAnalysis | AloneAnalysis> {
  sweep: SweepOut & { sweep_spec: ScriptJobSpec };
  runs: { id: string; status: string }[];
  analysis: A | null;
}
