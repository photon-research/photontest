// Script history of the open .rts scripts, per session: the version list, a
// two-version compare, restore, and a version's tags and note.

import { create } from "zustand";
import * as api from "@/api/scriptHistory";
import type { ScriptHistory, VersionCompare } from "@/types/scriptHistory";

interface ScriptHistoryState {
  bySession: Record<string, ScriptHistory | undefined>;
  loading: Record<string, boolean | undefined>;
  error: Record<string, string | null | undefined>;
  load: (sessionId: string) => Promise<void>;
  compare: (sessionId: string, a: string, b: string) => Promise<VersionCompare>;
  restore: (sessionId: string, commit: string) => Promise<void>;
  setMeta: (sessionId: string, commit: string, tags: string[], note: string) => Promise<void>;
}

const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

export const useScriptHistoryStore = create<ScriptHistoryState>((set, get) => ({
  bySession: {},
  loading: {},
  error: {},

  load: async (sessionId) => {
    set((s) => ({ loading: { ...s.loading, [sessionId]: true } }));
    try {
      const history = await api.listVersions(sessionId);
      set((s) => ({
        bySession: { ...s.bySession, [sessionId]: history },
        error: { ...s.error, [sessionId]: null },
      }));
    } catch (e) {
      set((s) => ({ error: { ...s.error, [sessionId]: message(e) } }));
    } finally {
      set((s) => ({ loading: { ...s.loading, [sessionId]: false } }));
    }
  },

  compare: (sessionId, a, b) => api.compareVersions(sessionId, a, b),

  restore: async (sessionId, commit) => {
    await api.restoreVersion(sessionId, commit);
    await get().load(sessionId);
  },

  setMeta: async (sessionId, commit, tags, note) => {
    const updated = await api.setVersionMeta(sessionId, commit, tags, note);
    set((s) => {
      const history = s.bySession[sessionId];
      if (!history) return {};
      const versions = history.versions.map((v) => (v.commit === commit ? { ...v, tags: updated.tags, note: updated.note } : v));
      return { bySession: { ...s.bySession, [sessionId]: { ...history, versions } } };
    });
  },
}));
