import { ApiError, apiDelete, apiGet, apiPost, apiPut } from "./client";

export type ReportKind = "robust" | "signal";

/** One answer as the backend words it: everything but `numbers` is shown as it comes. */
export interface ReportAnswer {
  id: string;
  title: string;
  how: string;
  table: [string[], string[][]];
  notes: string[];
  look_closer: string | null;
  numbers: Record<string, unknown> | null;
}

/** The answer to one question in one line. */
export interface ReportLine {
  id: string;
  question: string;
  answer: "fine" | "look closer" | "no answer";
  line: string;
}

export interface ScriptReportJob {
  id: string;
  status: "pending" | "running" | "completed" | "failed" | "cancelled" | "interrupted";
  request: Record<string, unknown>;
  /** The time left, in words. */
  message: string | null;
  report: { answers: ReportAnswer[]; conclusion?: ReportLine[]; tries?: string | null; tries_note?: string | null; holdout_note?: string | null; item?: string; formula?: string; outcome?: string } | null;
  /** Sentences to show above the report. */
  differs: string[];
  error: string | null;
}

/** The days a script has set aside. */
export interface DaysAside {
  start: string | null;
  viewed: string | null;
  opened: string[];
  note: string | null;
}

const path = (sessionId: string, runId: string, kind: ReportKind) => `/sessions/${sessionId}/runs/${runId}/reports/${kind}`;

/** The run's last report of this kind; null when there is none yet. */
export async function getReport(sessionId: string, runId: string, kind: ReportKind): Promise<ScriptReportJob | null> {
  try {
    return await apiGet<ScriptReportJob>(path(sessionId, runId, kind));
  } catch (error) {
    if (error instanceof ApiError && error.status === 404) return null;
    throw error;
  }
}

export const startReport = (sessionId: string, runId: string, kind: ReportKind, body: { item?: string; again?: boolean }) =>
  apiPost<ScriptReportJob>(path(sessionId, runId, kind), body);

export const cancelReport = (sessionId: string, runId: string, kind: ReportKind) => apiDelete(path(sessionId, runId, kind));

/** The runs of a session that a later version corrected: by run id, the version that made it and what concerns it. */
export type Corrections = Record<string, { made_with: string | null; said: string[] }>;
export const getCorrections = (sessionId: string) => apiGet<Corrections>(`/sessions/${sessionId}/corrections`);

/** The newest follow of a script: its text, settings and data frozen on a day. */
export interface Follow {
  name: string;
  frozen: string;
  /** The unseen days in words. */
  unseen: string;
  /** The script is another one now. */
  changed: boolean;
}

export const getFollow = (sessionId: string) => apiGet<Follow | null>(`/sessions/${sessionId}/follow`);

export const startFollow = (sessionId: string, runId: string) => apiPost<Follow>(`/sessions/${sessionId}/runs/${runId}/follow`);

export const getDaysAside = (sessionId: string) => apiGet<DaysAside>(`/sessions/${sessionId}/holdout`);

export const setDaysAside = (sessionId: string, start: string) => apiPut<DaysAside>(`/sessions/${sessionId}/holdout`, { start });
