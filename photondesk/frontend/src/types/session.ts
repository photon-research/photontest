export type SessionSourceFormat = "pts" | "json" | "rts";
export type SessionSourceSyncStatus = "synced" | "invalid";
/** X1: how the session was authored — config-defined (guided by default) vs
 *  source-defined / PTS-imported (preserve the Source editor). */
export type SessionSourceOrigin = "config" | "source";

/** An .rts file as read: saving back keeps its encoding and line ending. */
export interface RtsFileStamp {
  encoding: "utf-8" | "cp1252";
  newline: string;
  mtime_ns: number;
  size: number;
  sha256: string;
}

export interface SessionDiagnostic {
  level: string;
  path?: string;
  message: string;
  source?: string;
}

/** B17: an engine option removed in 0.10 that the saved session still holds. */
export interface RemovedEngineOption {
  key: string;
  value: unknown;
  /** True when the saved value equals today's behaviour, so dropping it changes nothing. */
  result_equivalent: boolean;
  message: string;
}

export interface Session {
  id: string;
  name: string | null;
  workspace_id: number;
  portfolio_config: Record<string, unknown> | null;
  data_source: string | null;
  start_date: string | null;
  end_date: string | null;
  engine_options: Record<string, unknown> | null;
  tags: string[];
  favorite: boolean;
  created_at: string;
  updated_at: string;
  notes: string;
  run_count: number;
  source_text: string | null;
  source_format: SessionSourceFormat | null;
  source_sync_status: SessionSourceSyncStatus;
  source_diagnostics: SessionDiagnostic[];
  source_origin: SessionSourceOrigin;
  /** The .rts file an RTS session was opened from; its relative paths resolve here. */
  origin_path?: string | null;
  /** That file as it was read or last saved. */
  origin_file?: RtsFileStamp | null;
  /** Reported by GET /api/sessions/{id} only. */
  removed_engine_options?: RemovedEngineOption[];
}

export interface SessionSummary {
  id: string;
  name: string | null;
  workspace_id: number;
  run_count: number;
  notes: string;
  last_sharpe: number | null;
  tags: string[];
  favorite: boolean;
  /** The .rts file it was opened from. */
  origin_path?: string | null;
  created_at: string;
  updated_at: string;
}

export interface SessionCreate {
  name?: string | null;
  workspace_id?: number;
  portfolio_config?: Record<string, unknown> | null;
  data_source?: string | null;
  start_date?: string | null;
  end_date?: string | null;
  engine_options?: Record<string, unknown> | null;
  tags?: string[];
  notes?: string;
  source_text?: string | null;
  source_format?: SessionSourceFormat | null;
  source_sync_status?: SessionSourceSyncStatus | null;
  source_diagnostics?: SessionDiagnostic[];
  source_origin?: SessionSourceOrigin | null;
  origin_path?: string | null;
  origin_file?: RtsFileStamp | null;
}

export interface SessionUpdate {
  name?: string | null;
  workspace_id?: number | null;
  portfolio_config?: Record<string, unknown> | null;
  data_source?: string | null;
  start_date?: string | null;
  end_date?: string | null;
  engine_options?: Record<string, unknown> | null;
  tags?: string[];
  favorite?: boolean;
  notes?: string;
  source_text?: string | null;
  source_format?: SessionSourceFormat | null;
  source_sync_status?: SessionSourceSyncStatus | null;
  source_diagnostics?: SessionDiagnostic[];
}

export interface SessionSourceUpdate {
  source_text: string;
  source_format: SessionSourceFormat;
}
