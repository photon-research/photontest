// Script history of an .rts file (plan 5.1): every saved, agent-written or
// outside-edited text is a version in Desk's private git repository.

import type { DiffLine } from "@/components/common/LineDiffView";
import type { MetricStates } from "./run";

export type VersionEditor = "desk" | "agent" | "outside edit";

/** A version's newest Test (summary columns only). */
export interface VersionRun {
  id: string;
  session_id: string;
  run_number: number;
  finished_at: string | null;
  cagr: number | null;
  max_dd: number | null;
  sharpe: number | null;
}

export interface ScriptVersion {
  number: number;
  commit: string;
  created_at: string;
  editor: VersionEditor;
  /** E.g. "Restored version 2". */
  detail: string;
  tags: string[];
  note: string;
  /** Newest Test of exactly this text. */
  run?: VersionRun | null;
  /** Newest Test of an unsaved edit of this version. */
  edited_run?: VersionRun | null;
}

export interface ScriptHistory {
  path: string;
  versions: ScriptVersion[];
}

export interface VersionRunCards {
  id: string;
  session_id: string;
  run_number: number;
  metrics: Record<string, number> | null;
  metric_states?: MetricStates | null;
  funding?: number | null;
  finished_at: string | null;
}

export interface ChangedNumber {
  name: string;
  a: number | null;
  b: number | null;
  a_line: number | null;
  b_line: number | null;
}

export interface VersionCompare {
  a: ScriptVersion;
  b: ScriptVersion;
  lines: DiffLine[];
  added: number;
  removed: number;
  numbers: ChangedNumber[] | null;
  numbers_error: string | null;
  run_a: VersionRunCards | null;
  run_b: VersionRunCards | null;
}
