import { create } from "zustand";
import { apiGet } from "@/api/client";
import type { RunSummary } from "@/types/run";

interface RunQueueState {
  activeRuns: RunSummary[];
  polling: boolean;
  startPolling: () => void;
  stopPolling: () => void;
  fetchQueue: () => Promise<void>;
}

let pollInterval: ReturnType<typeof setInterval> | null = null;

export const useRunQueueStore = create<RunQueueState>()((set, get) => ({
  activeRuns: [],
  polling: false,

  fetchQueue: async () => {
    try {
      const runs = await apiGet<RunSummary[]>("/runs/queue");
      set({ activeRuns: runs });
    } catch {
      set({ activeRuns: [] });
    }
  },

  startPolling: () => {
    if (get().polling) return;
    set({ polling: true });
    get().fetchQueue();
    pollInterval = setInterval(() => get().fetchQueue(), 3000);
  },

  stopPolling: () => {
    set({ polling: false });
    if (pollInterval) {
      clearInterval(pollInterval);
      pollInterval = null;
    }
  },
}));
