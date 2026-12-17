// Run history (v5): the script each run used, script diffs, saved comparisons.

import type { CompareRunRef } from "@/stores/compareStore";
import type { RowMode, ValueMode } from "@/stores/compareStore";
import type { StatsPeriod } from "@/types/compare";

export interface RunSource {
  run_id: string;
  session_id: string;
  run_number: number;
  label: string | null;
  source_text: string | null;
  source_format: string | null;
  /** "session"/"agent": the text the run used (from Desk or an agent); "generated": written from the run's config. */
  source_kind: "session" | "agent" | "generated";
  portfolio_config: Record<string, unknown> | null;
}

export interface SourceDiffLine {
  op: "same" | "del" | "add" | "gap";
  a?: number | null;
  b?: number | null;
  text?: string;
}

export interface RunSourceDiff {
  a: RunSource;
  b: RunSource;
  lines: SourceDiffLine[];
  added: number;
  removed: number;
  config_changes: { key: string; run_a: unknown; run_b: unknown }[];
}

/** A workbench selection and its view, as saved under a name. */
export interface ComparisonState {
  runs: CompareRunRef[];
  baselineRunId: string | null;
  hidden: string[];
  splitDate: string | null;
  customStart?: string | null;
  customEnd?: string | null;
  pinnedMetric?: string | null;
  columns?: string[];
  period?: StatsPeriod;
  valueMode?: ValueMode;
  rowMode?: RowMode;
}

export interface SavedComparison {
  id: string;
  name: string;
  session_id: string | null;
  state: ComparisonState;
  created_at: string;
  updated_at: string;
}
