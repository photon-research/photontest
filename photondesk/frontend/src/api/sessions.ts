import { apiGet, apiPost, apiPut, apiDelete, type RequestOptions } from "./client";
import type { Session, SessionSummary, SessionCreate, SessionUpdate, SessionSourceUpdate } from "@/types/session";
import type { RtsFileSaveResult, RtsFileStatus, RtsLineDiff } from "@/types/rts";

export async function listSessions(params?: {
  workspace_id?: number;
  search?: string;
  tag?: string;
}): Promise<SessionSummary[]> {
  const query = new URLSearchParams();
  if (params?.workspace_id != null) query.set("workspace_id", String(params.workspace_id));
  if (params?.search) query.set("search", params.search);
  if (params?.tag) query.set("tag", params.tag);
  const qs = query.toString();
  return apiGet<SessionSummary[]>(`/sessions${qs ? `?${qs}` : ""}`);
}

export async function createSession(data: SessionCreate = {}): Promise<Session> {
  return apiPost<Session>("/sessions", data);
}

// The saves of each session on their way. Opened again meanwhile it waits for them, else it shows the text before the last edit.
const saving = new Map<string, Promise<unknown>>();

function save(id: string, request: Promise<Session>): Promise<Session> {
  const done = Promise.allSettled([saving.get(id), request]).then(() => {
    if (saving.get(id) === done) saving.delete(id);
  });
  saving.set(id, done);
  return request;
}

export async function getSession(id: string): Promise<Session> {
  await saving.get(id);
  return apiGet<Session>(`/sessions/${id}`);
}

export async function updateSession(id: string, data: SessionUpdate, options?: RequestOptions): Promise<Session> {
  return save(id, apiPut<Session>(`/sessions/${id}`, data, options));
}

export async function deleteSession(id: string): Promise<void> {
  return apiDelete(`/sessions/${id}`);
}

export async function cloneSession(id: string): Promise<Session> {
  return apiPost<Session>(`/sessions/${id}/clone`);
}

export async function updateSessionSource(id: string, data: SessionSourceUpdate, options?: RequestOptions): Promise<Session> {
  return save(id, apiPut<Session>(`/sessions/${id}/source`, data, options));
}

export async function regenerateSessionSource(id: string): Promise<Session> {
  return apiPost<Session>(`/sessions/${id}/regenerate-source`);
}

export interface ValidationResult {
  valid: boolean;
  errors: { message: string }[];
  warnings: { message: string }[];
}

export async function validateSession(sessionId: string): Promise<ValidationResult> {
  return apiPost<ValidationResult>(`/sessions/${sessionId}/validate`);
}

export async function bulkDeleteSessions(ids: string[]): Promise<{ deleted: number }> {
  return apiPost<{ deleted: number }>("/sessions/bulk-delete", { ids });
}

// --- An RTS session's .rts file on disk ---

export async function saveSessionFile(
  id: string,
  sourceText: string,
  options: { force?: boolean; convertToUtf8?: boolean; baseSha?: string | null } = {},
): Promise<RtsFileSaveResult> {
  return apiPost<RtsFileSaveResult>(`/sessions/${id}/file/save`, {
    source_text: sourceText,
    base_sha: options.baseSha ?? undefined,
    force: options.force ?? false,
    convert_to_utf8: options.convertToUtf8 ?? false,
  });
}

/** `baseSha`: the file this editor last loaded, saved or reloaded. */
export async function getSessionFile(id: string, baseSha?: string | null): Promise<RtsFileStatus> {
  const qs = baseSha ? `?base_sha=${encodeURIComponent(baseSha)}` : "";
  return apiGet<RtsFileStatus>(`/sessions/${id}/file${qs}`, { retries: 0 });
}

export async function reloadSessionFile(id: string): Promise<Session> {
  return apiPost<Session>(`/sessions/${id}/file/reload`);
}

export async function compareSessionFile(id: string, sourceText: string): Promise<RtsLineDiff> {
  return apiPost<RtsLineDiff>(`/sessions/${id}/file/compare`, { source_text: sourceText });
}
