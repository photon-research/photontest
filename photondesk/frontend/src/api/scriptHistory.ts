import { apiGet, apiPost, apiPut } from "./client";
import type { ScriptHistory, ScriptVersion, VersionCompare } from "@/types/scriptHistory";

const base = (sessionId: string) => `/script-history/${encodeURIComponent(sessionId)}`;

/** Every version of the session's .rts file, newest first. */
export function listVersions(sessionId: string): Promise<ScriptHistory> {
  return apiGet<ScriptHistory>(base(sessionId));
}

export function compareVersions(sessionId: string, a: string, b: string): Promise<VersionCompare> {
  return apiGet<VersionCompare>(`${base(sessionId)}/compare?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`);
}

/** Write an old version to the file as a new version. */
export function restoreVersion(sessionId: string, commit: string): Promise<ScriptVersion> {
  return apiPost<ScriptVersion>(`${base(sessionId)}/restore`, { commit });
}

export function setVersionMeta(sessionId: string, commit: string, tags: string[], note: string): Promise<ScriptVersion> {
  return apiPut<ScriptVersion>(`${base(sessionId)}/versions/${encodeURIComponent(commit)}/meta`, { tags, note });
}
