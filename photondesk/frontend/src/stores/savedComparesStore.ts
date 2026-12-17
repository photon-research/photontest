// Named comparisons, saved in the PhotonDesk database (v5). A saved comparison
// keeps the workbench selection (runs, baseline, hidden, IS/OOS split) and the
// view (columns, period, values or deltas, rows). `session_id` is set when it
// was saved from a portfolio's Runs tab; the global Compare tab lists them all.

import { create } from "zustand";
import {
  createComparison,
  deleteComparison,
  listComparisons,
  updateComparison,
} from "@/api/runHistory";
import type { ComparisonState, SavedComparison } from "@/types/runHistory";

/** Where saved comparisons lived before v5 (browser storage, run lists only). */
export const LEGACY_STORAGE_KEY = "photondesk-saved-compares";

interface SavedComparesState {
  /** Saved comparisons, most recently changed first. */
  sets: SavedComparison[];
  loaded: boolean;
  /** Load from the backend once (moving any browser-stored sets there first). */
  load: () => Promise<void>;
  /** Save under a name; null when the name is blank or there are no runs. */
  saveSet: (name: string, state: ComparisonState, sessionId?: string | null) => Promise<SavedComparison | null>;
  /** Overwrite a saved comparison's state with the current one. */
  updateSet: (id: string, state: ComparisonState) => Promise<void>;
  removeSet: (id: string) => Promise<void>;
  renameSet: (id: string, name: string) => Promise<void>;
}

/** Sets saved in browser storage by the previous build, as comparison states. */
function legacySets(): { name: string; state: ComparisonState }[] {
  try {
    const raw = window.localStorage.getItem(LEGACY_STORAGE_KEY);
    if (!raw) return [];
    const sets = JSON.parse(raw)?.state?.sets;
    if (!Array.isArray(sets)) return [];
    return sets
      .filter((set) => typeof set?.name === "string" && Array.isArray(set?.runs) && set.runs.length > 0)
      .reverse() // stored newest first; import oldest first so the order is kept
      .map((set) => ({
        name: set.name,
        state: { runs: set.runs, baselineRunId: null, hidden: [], splitDate: null },
      }));
  } catch {
    return [];
  }
}

let loading: Promise<void> | null = null;

export const useSavedComparesStore = create<SavedComparesState>()((set, get) => ({
  sets: [],
  loaded: false,

  load: () => {
    if (get().loaded) return Promise.resolve();
    loading ??= (async () => {
      try {
        const legacy = legacySets();
        for (const entry of legacy) await createComparison({ name: entry.name, state: entry.state });
        if (legacy.length > 0) window.localStorage.removeItem(LEGACY_STORAGE_KEY);
        set({ sets: await listComparisons(), loaded: true });
      } finally {
        loading = null;
      }
    })();
    return loading;
  },

  saveSet: async (name, state, sessionId = null) => {
    const trimmed = name.trim();
    if (!trimmed || state.runs.length === 0) return null;
    const saved = await createComparison({ name: trimmed, session_id: sessionId, state });
    set((s) => ({ sets: [saved, ...s.sets] }));
    return saved;
  },

  updateSet: async (id, state) => {
    const saved = await updateComparison(id, { state });
    set((s) => ({ sets: [saved, ...s.sets.filter((c) => c.id !== id)] }));
  },

  removeSet: async (id) => {
    await deleteComparison(id);
    set((s) => ({ sets: s.sets.filter((c) => c.id !== id) }));
  },

  renameSet: async (id, name) => {
    const trimmed = name.trim();
    if (!trimmed) return;
    const saved = await updateComparison(id, { name: trimmed });
    set((s) => ({ sets: s.sets.map((c) => (c.id === id ? saved : c)) }));
  },
}));
