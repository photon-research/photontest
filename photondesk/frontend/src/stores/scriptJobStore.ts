// Script sweeps and alone runs of RTS sessions: the script's numbers, the
// session's earlier jobs, each job's detail, and live progress while one runs.

import { create } from "zustand";
import * as api from "@/api/scriptSweeps";
import { cancelSweep } from "@/api/sweeps";
import type { SweepProgressEvent, SweepSummary } from "@/types/sweep";
import type { ScriptJobDetail, ScriptNumber, ScriptSweepRequest } from "@/types/scriptSweep";

export const TERMINAL = new Set(["completed", "partial", "failed", "cancelled", "interrupted"]);

export interface JobProgress {
  total: number;
  done: number;
  failed: number;
}

interface ScriptJobState {
  numbers: Record<string, ScriptNumber[]>;
  numbersError: Record<string, string | null>;
  /** Script and alone jobs per session, newest first. */
  jobs: Record<string, SweepSummary[]>;
  details: Record<string, ScriptJobDetail>;
  progress: Record<string, JobProgress>;
  loadNumbers: (sessionId: string) => Promise<void>;
  loadJobs: (sessionId: string) => Promise<void>;
  loadDetail: (sessionId: string, sweepId: string) => Promise<ScriptJobDetail>;
  startSweep: (sessionId: string, request: ScriptSweepRequest) => Promise<string>;
  startAlone: (sessionId: string, portfolioRunId: string | null, engineOptions?: Record<string, unknown>) => Promise<string>;
  cancel: (sessionId: string, sweepId: string) => Promise<void>;
  applyEvent: (event: SweepProgressEvent) => void;
}

const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

export const useScriptJobStore = create<ScriptJobState>((set, get) => ({
  numbers: {},
  numbersError: {},
  jobs: {},
  details: {},
  progress: {},

  loadNumbers: async (sessionId) => {
    try {
      const numbers = await api.listScriptNumbers(sessionId);
      set((s) => ({ numbers: { ...s.numbers, [sessionId]: numbers }, numbersError: { ...s.numbersError, [sessionId]: null } }));
    } catch (err) {
      set((s) => ({ numbersError: { ...s.numbersError, [sessionId]: message(err) } }));
    }
  },

  loadJobs: async (sessionId) => {
    const all = await api.listSessionSweeps(sessionId);
    const jobs = all.filter((j) => j.kind === "script" || j.kind === "alone");
    set((s) => ({ jobs: { ...s.jobs, [sessionId]: jobs } }));
  },

  loadDetail: async (sessionId, sweepId) => {
    const detail = await api.getScriptJob(sessionId, sweepId);
    const { sweep } = detail;
    set((s) => ({
      details: { ...s.details, [sweepId]: detail },
      progress: { ...s.progress, [sweepId]: { total: sweep.total_runs, done: sweep.completed_runs, failed: sweep.failed_runs } },
      // Keep the job list's status in step with the detail.
      jobs: s.jobs[sessionId]
        ? { ...s.jobs, [sessionId]: s.jobs[sessionId].map((j) => (j.id === sweepId ? { ...j, ...sweep, kind: j.kind } : j)) }
        : s.jobs,
    }));
    return detail;
  },

  startSweep: async (sessionId, request) => {
    const sweep = await api.startScriptSweep(sessionId, request);
    await get().loadJobs(sessionId).catch(() => {});
    return sweep.id;
  },

  startAlone: async (sessionId, portfolioRunId, engineOptions) => {
    const sweep = await api.startAloneRuns(sessionId, portfolioRunId, engineOptions);
    await get().loadJobs(sessionId).catch(() => {});
    return sweep.id;
  },

  cancel: async (sessionId, sweepId) => {
    await cancelSweep(sessionId, sweepId);
    await get().loadDetail(sessionId, sweepId);
  },

  applyEvent: (event) => {
    set((s) => {
      const current = s.progress[event.sweep_id] ?? { total: event.total_runs ?? 0, done: 0, failed: 0 };
      const next = { ...current, ...(event.total_runs !== undefined ? { total: event.total_runs } : {}) };
      if (event.type === "run_completed") next.done += 1;
      else if (event.type === "run_failed") next.failed += 1;
      else if (event.type !== "sweep_started" && event.type !== "run_started") return s;
      return { progress: { ...s.progress, [event.sweep_id]: next } };
    });
  },
}));
