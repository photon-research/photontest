import { create } from "zustand";
import type { JournalEntry, JournalEntryCreate, JournalEntryUpdate } from "@/types/journal";
import * as api from "@/api/journal";

interface JournalState {
  entries: JournalEntry[];
  loading: boolean;

  fetchEntries: (sessionId: string, runId?: string) => Promise<void>;
  createEntry: (sessionId: string, data: JournalEntryCreate) => Promise<void>;
  updateEntry: (sessionId: string, entryId: string, data: JournalEntryUpdate) => Promise<void>;
  deleteEntry: (sessionId: string, entryId: string) => Promise<void>;
  clearEntries: () => void;
}

export const useJournalStore = create<JournalState>((set) => ({
  entries: [],
  loading: false,

  fetchEntries: async (sessionId, runId) => {
    set({ loading: true });
    try {
      const entries = await api.listJournalEntries(sessionId, runId);
      set({ entries, loading: false });
    } catch {
      set({ loading: false });
    }
  },

  createEntry: async (sessionId, data) => {
    const entry = await api.createJournalEntry(sessionId, data);
    set((state) => ({ entries: [entry, ...state.entries] }));
  },

  updateEntry: async (sessionId, entryId, data) => {
    const updated = await api.updateJournalEntry(sessionId, entryId, data);
    set((state) => ({
      entries: state.entries.map((e) => (e.id === entryId ? updated : e)),
    }));
  },

  deleteEntry: async (sessionId, entryId) => {
    await api.deleteJournalEntry(sessionId, entryId);
    set((state) => ({
      entries: state.entries.filter((e) => e.id !== entryId),
    }));
  },

  clearEntries: () => set({ entries: [] }),
}));
