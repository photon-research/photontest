import { create } from "zustand";
import type { SweepSpec, SweepSummary, SweepOut, SweepDetail, SweepProgressEvent } from "@/types/sweep";
import * as api from "@/api/sweeps";

interface SweepState {
  activeSweeps: Record<string, SweepSummary>;
  sweepDetails: Record<string, SweepDetail>;

  createSweep: (sessionId: string, spec: SweepSpec) => Promise<SweepOut>;
  fetchSweepDetail: (sessionId: string, sweepId: string) => Promise<void>;
  cancelSweep: (sessionId: string, sweepId: string) => Promise<void>;
  listSweeps: (sessionId: string) => Promise<SweepSummary[]>;
  /** Fold one progress event into the session's active sweep (counts and status). */
  applySweepEvent: (sessionId: string, event: SweepProgressEvent) => void;
  /** Re-read the session's active sweep from the backend. */
  refreshSweep: (sessionId: string, sweepId: string) => Promise<void>;
}

function eventUpdate(current: SweepSummary, event: SweepProgressEvent): Partial<SweepSummary> {
  switch (event.type) {
    case "sweep_started":
    case "run_started":
      return { status: "running", ...(event.total_runs !== undefined ? { total_runs: event.total_runs } : {}) };
    case "run_completed":
      return { completed_runs: current.completed_runs + 1 };
    case "run_failed":
      return { failed_runs: current.failed_runs + 1 };
    case "sweep_completed":
      return { status: (event.status as SweepSummary["status"] | undefined) ?? "completed" };
    case "sweep_cancelled":
      return { status: "cancelled" };
    default:
      return {};
  }
}

export const useSweepStore = create<SweepState>((set) => ({
  activeSweeps: {},
  sweepDetails: {},

  createSweep: async (sessionId, spec) => {
    const sweep = await api.createSweep(sessionId, spec);
    set((state) => ({
      activeSweeps: { ...state.activeSweeps, [sessionId]: sweep },
    }));
    return sweep;
  },

  fetchSweepDetail: async (sessionId, sweepId) => {
    const detail = await api.getSweepDetail(sessionId, sweepId);
    set((state) => ({
      sweepDetails: { ...state.sweepDetails, [sweepId]: detail },
    }));
  },

  cancelSweep: async (sessionId, sweepId) => {
    const result = await api.cancelSweep(sessionId, sweepId);
    set((state) => ({
      activeSweeps: { ...state.activeSweeps, [sessionId]: result },
    }));
  },

  listSweeps: async (sessionId) => {
    return api.listSweeps(sessionId);
  },

  applySweepEvent: (sessionId, event) => {
    set((state) => {
      const current = state.activeSweeps[sessionId];
      if (!current || current.id !== event.sweep_id) return state;
      return {
        activeSweeps: { ...state.activeSweeps, [sessionId]: { ...current, ...eventUpdate(current, event) } },
      };
    });
  },

  refreshSweep: async (sessionId, sweepId) => {
    const fresh = (await api.listSweeps(sessionId)).find((s) => s.id === sweepId);
    if (!fresh) return;
    set((state) => {
      const current = state.activeSweeps[sessionId];
      if (!current || current.id !== sweepId) return state;
      const terminal = ["completed", "partial", "failed", "cancelled", "interrupted"].includes(current.status);
      return {
        activeSweeps: {
          ...state.activeSweeps,
          [sessionId]: {
            ...current,
            ...fresh,
            status: terminal || (current.status === "running" && fresh.status === "pending")
              ? current.status
              : fresh.status,
            completed_runs: Math.max(current.completed_runs, fresh.completed_runs),
            failed_runs: Math.max(current.failed_runs, fresh.failed_runs),
          },
        },
      };
    });
  },
}));
