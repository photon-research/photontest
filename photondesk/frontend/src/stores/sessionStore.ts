// frontend/src/stores/sessionStore.ts

import { create } from "zustand";
import type { Session, SessionSummary, SessionCreate } from "@/types/session";
import * as api from "@/api/sessions";

interface SessionState {
  sessions: SessionSummary[];
  activeSessionId: string | null;
  loading: boolean;
  error: string | null;

  fetchSessions: (params?: { workspace_id?: number; search?: string; tag?: string }) => Promise<void>;
  createSession: (data?: SessionCreate) => Promise<Session>;
  renameSession: (id: string, name: string) => Promise<void>;
  deleteSession: (id: string) => Promise<void>;
  cloneSession: (id: string) => Promise<Session>;
  setActiveSession: (id: string | null) => void;
  toggleFavorite: (id: string) => Promise<void>;
  bulkDeleteSessions: (ids: string[]) => Promise<number>;
}

export const useSessionStore = create<SessionState>((set, get) => ({
  sessions: [],
  activeSessionId: null,
  loading: false,
  error: null,

  fetchSessions: async (params) => {
    set({ loading: true, error: null });
    try {
      const sessions = await api.listSessions(params);
      set({ sessions, loading: false });
    } catch (e) {
      set({ error: (e as Error).message, loading: false });
    }
  },

  createSession: async (data) => {
    const session = await api.createSession(data ?? {});
    set((state) => ({
      sessions: [
        {
          id: session.id,
          name: session.name,
          workspace_id: session.workspace_id,
          run_count: session.run_count,
          last_sharpe: null,
          tags: session.tags ?? [],
          favorite: false,
          notes: session.notes ?? "",
          origin_path: session.origin_path,
          created_at: session.created_at,
          updated_at: session.updated_at,
        },
        ...state.sessions,
      ],
      activeSessionId: session.id,
    }));
    return session;
  },

  renameSession: async (id, name) => {
    const updated = await api.updateSession(id, { name });
    set((state) => ({
      sessions: state.sessions.map((s) =>
        s.id === id ? { ...s, name: updated.name } : s,
      ),
    }));
  },

  deleteSession: async (id) => {
    await api.deleteSession(id);
    set((state) => ({
      sessions: state.sessions.filter((s) => s.id !== id),
      activeSessionId: state.activeSessionId === id ? null : state.activeSessionId,
    }));
  },

  cloneSession: async (id) => {
    const clone = await api.cloneSession(id);
    set((state) => ({
      sessions: [
        {
          id: clone.id,
          name: clone.name,
          workspace_id: clone.workspace_id,
          run_count: clone.run_count,
          last_sharpe: null,
          tags: clone.tags ?? [],
          favorite: false,
          notes: clone.notes ?? "",
          origin_path: clone.origin_path,
          created_at: clone.created_at,
          updated_at: clone.updated_at,
        },
        ...state.sessions,
      ],
    }));
    return clone;
  },

  setActiveSession: (id) =>
    set((state) => (state.activeSessionId === id ? state : { activeSessionId: id })),

  toggleFavorite: async (id) => {
    const session = get().sessions.find((s) => s.id === id);
    if (!session) return;
    const newFav = !session.favorite;
    await api.updateSession(id, { favorite: newFav });
    set((state) => ({
      sessions: state.sessions.map((s) =>
        s.id === id ? { ...s, favorite: newFav } : s,
      ),
    }));
    // Re-fetch to get server-sorted order (favorites first), in the same workspace.
    get().fetchSessions({ workspace_id: session.workspace_id });
  },

  bulkDeleteSessions: async (ids) => {
    const result = await api.bulkDeleteSessions(ids);
    set((state) => ({
      sessions: state.sessions.filter((s) => !ids.includes(s.id)),
      activeSessionId: ids.includes(state.activeSessionId ?? "") ? null : state.activeSessionId,
    }));
    return result.deleted;
  },
}));
