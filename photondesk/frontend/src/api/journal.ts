import { apiGet, apiPost, apiPut, apiDelete } from "./client";
import type { JournalEntry, JournalEntryCreate, JournalEntryUpdate } from "@/types/journal";

export async function listJournalEntries(
  sessionId: string,
  runId?: string,
): Promise<JournalEntry[]> {
  const params = runId ? `?run_id=${runId}` : "";
  return apiGet<JournalEntry[]>(`/sessions/${sessionId}/journal${params}`);
}

export async function createJournalEntry(
  sessionId: string,
  data: JournalEntryCreate,
): Promise<JournalEntry> {
  return apiPost<JournalEntry>(`/sessions/${sessionId}/journal`, data);
}

export async function updateJournalEntry(
  sessionId: string,
  entryId: string,
  data: JournalEntryUpdate,
): Promise<JournalEntry> {
  return apiPut<JournalEntry>(`/sessions/${sessionId}/journal/${entryId}`, data);
}

export async function deleteJournalEntry(
  sessionId: string,
  entryId: string,
): Promise<void> {
  return apiDelete(`/sessions/${sessionId}/journal/${entryId}`);
}
