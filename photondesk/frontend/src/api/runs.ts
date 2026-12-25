import { apiGet, apiPost, apiPatch, apiDelete } from "./client";
import type { RunSummary, RunResult, RunListPage, ExtendedMetrics, RunBars, ProbeResult, CodeExport, TradeExplanation, ExecutionPreview, RtsTable, RunKind } from "@/types/run";

export interface ListRecentRunsParams {
  limit?: number;
  offset?: number;
  sort?: string;
  order?: "asc" | "desc";
  status?: string;
  session_id?: string;
  q?: string;
  // L14: shortlist filter — only favorited (promoted) runs.
  favorite?: boolean;
  /** Leave out sweep and optimization runs. */
  standalone?: boolean;
}

// X12: /api/runs now returns an {items,total} envelope so the table can show an
// accurate total and paginate without fetching every row.
export async function listRecentRuns(
  params: ListRecentRunsParams = {},
): Promise<RunListPage> {
  const qs = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null && value !== "") {
      qs.set(key, String(value));
    }
  }
  const query = qs.toString();
  return apiGet<RunListPage>(`/runs${query ? `?${query}` : ""}`);
}

export interface RunDiff {
  run_a_id: string;
  run_b_id: string;
  run_a_number: number;
  run_b_number: number;
  metrics_diff: Record<string, { run_a: number | null; run_b: number | null; delta: number | null }>;
  config_diff: { key: string; run_a: unknown; run_b: unknown }[];
}

/** A whole table of a script run that the run itself leaves out. */
export async function getRunTable(sessionId: string, runId: string, name: string): Promise<RtsTable> {
  return apiGet<RtsTable>(`/sessions/${sessionId}/runs/${runId}/tables/${name}`);
}

/** What an RTS Test records beyond its usual results (each makes the run slower). */
export interface RunRecordOptions {
  include_pnl_attribution?: boolean;
  include_refused_entries?: boolean;
}

export interface RunStartOptions extends RunRecordOptions {
  engine_options?: Record<string, unknown>;
  /** Run even when nothing changed since the last run ("Run again anyway"). */
  rerun?: boolean;
  /** Show the days set aside, once, for this reason; `reopen` when they were opened before. */
  open_holdout?: string;
  reopen?: boolean;
  /** Run the frozen script of this follow, instead of the portfolio's text. */
  follow?: string;
}

/** Start a run. When nothing changed, the answer is the earlier run (`reused`). */
export async function startRun(sessionId: string, kind?: RunKind, options?: RunStartOptions): Promise<RunResult> {
  const body = { ...(kind ? { kind } : {}), ...(options ?? {}) };
  return Object.keys(body).length > 0
    ? apiPost<RunResult>(`/sessions/${sessionId}/run`, body)
    : apiPost<RunResult>(`/sessions/${sessionId}/run`);
}

/** Download link for a file an RTS run wrote (the capability cookie authorises it). */
export function runFileUrl(sessionId: string, runId: string, name: string): string {
  const path = name.split("/").map(encodeURIComponent).join("/");
  return `/api/sessions/${sessionId}/runs/${runId}/files/${path}`;
}

export async function listRuns(sessionId: string): Promise<RunSummary[]> {
  return apiGet<RunSummary[]>(`/sessions/${sessionId}/runs`);
}

// X25: one-click probe. `expression` (optional) overrides the first strategy's
// entry condition; otherwise every strategy is probed against its own entry.
export async function probeSession(
  sessionId: string,
  expression?: string,
): Promise<ProbeResult> {
  return apiPost<ProbeResult>(
    `/sessions/${sessionId}/probe`,
    expression ? { expression } : undefined,
  );
}

export async function getRun(
  sessionId: string,
  runId: string,
): Promise<RunResult> {
  const run = await apiGet<RunResult>(`/sessions/${sessionId}/runs/${runId}`);
  // An optimizer trial is saved with an empty equity object: it has no curve.
  return run.equity_series?.dates?.length ? run : { ...run, equity_series: null };
}

export async function getExecutionPreview(
  sessionId: string,
  runId: string,
): Promise<ExecutionPreview | null> {
  // null: the run sealed no preview (RTS script runs, older runs).
  return apiGet<ExecutionPreview | null>(
    `/sessions/${sessionId}/runs/${runId}/execution-preview`,
  );
}
export async function diffRuns(sessionId: string, runAId: string, runBId: string): Promise<RunDiff> {
  return apiGet<RunDiff>(`/sessions/${sessionId}/runs/${runAId}/diff/${runBId}`);
}

export async function deleteRun(sessionId: string, runId: string): Promise<void> {
  return apiDelete(`/sessions/${sessionId}/runs/${runId}`);
}

// L14: promote/shortlist a run — set its favorite flag and/or tags. Both fields
// are optional; the backend leaves an omitted field untouched.
export async function promoteRun(
  sessionId: string,
  runId: string,
  update: { favorite?: boolean; tags?: string[] },
): Promise<RunResult> {
  return apiPatch<RunResult>(
    `/sessions/${sessionId}/runs/${runId}/promote`,
    update,
  );
}

export async function cancelRun(sessionId: string, runId: string): Promise<RunResult> {
  return apiPost<RunResult>(`/sessions/${sessionId}/runs/${runId}/cancel`);
}

export async function getRunBars(
  sessionId: string,
  runId: string,
  symbol: string,
  start?: string,
  end?: string,
): Promise<RunBars> {
  const qs = new URLSearchParams({ symbol });
  if (start) qs.set("start", start);
  if (end) qs.set("end", end);
  return apiGet<RunBars>(
    `/sessions/${sessionId}/runs/${runId}/bars?${qs.toString()}`,
  );
}

// X-IDEA-01: rerun the run's frozen config with a one-date trace and explain one entry.
export async function explainTrade(
  sessionId: string,
  runId: string,
  body: { strategy: string; symbol: string; date: string; trade_index?: number },
): Promise<TradeExplanation> {
  return apiPost<TradeExplanation>(`/sessions/${sessionId}/runs/${runId}/explain`, body);
}

/** One order of a trade file (`_f`) beside the run's (`_r`): null where a side has none. */
export interface ComparedOrder {
  strategy: string;
  symbol: string;
  /** 1 buy, -1 sell. */
  side: number;
  day: string;
  day_f: string | null;
  shares_f: number | null;
  price_f: number | null;
  day_r: string | null;
  shares_r: number | null;
  price_r: number | null;
  /** Sessions the file's order lies after the run's. */
  late: number;
  differs: boolean;
}

/** What `pt.compare_trades` says: the sentence, what was left out, and every order; `first` is the first different one. */
export interface FileComparison {
  line: string;
  notes: string[];
  first: number | null;
  orders: ComparedOrder[];
}

/** Reads the run's prices again, so a large run takes a while. */
export const compareRunWithFile = (sessionId: string, runId: string, file: { name: string; text: string }) =>
  apiPost<FileComparison>(`/sessions/${sessionId}/runs/${runId}/compare-file`, file, { timeoutMs: 600_000 });

export async function getExtendedMetrics(
  sessionId: string,
  runId: string,
): Promise<ExtendedMetrics> {
  return apiGet<ExtendedMetrics>(`/sessions/${sessionId}/runs/${runId}/extended-metrics`);
}

// L13: export the session's EFFECTIVE config as a runnable standalone .py script.
export async function exportSessionCode(sessionId: string): Promise<CodeExport> {
  return apiPost<CodeExport>(`/sessions/${sessionId}/export-code`);
}

// L13: export a specific run's FROZEN config as a runnable standalone .py script
// (reproduces the historical run exactly, independent of later session edits).
export async function exportRunCode(
  sessionId: string,
  runId: string,
): Promise<CodeExport> {
  return apiPost<CodeExport>(`/sessions/${sessionId}/runs/${runId}/export-code`);
}
