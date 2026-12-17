import { create } from "zustand";
import type { OptimizeSpec, OptimizationOut, WalkForwardOptimizeSpec } from "@/types/optimize";
import * as api from "@/api/optimize";

interface OptimizeState {
  active: Record<string, OptimizationOut>;
  details: Record<string, OptimizationOut>;

  createOptimization: (sessionId: string, spec: OptimizeSpec) => Promise<OptimizationOut>;
  createWalkForwardOptimization: (sessionId: string, spec: WalkForwardOptimizeSpec) => Promise<OptimizationOut>;
  fetchDetail: (sessionId: string, optId: string) => Promise<void>;
  cancel: (sessionId: string, optId: string) => Promise<void>;
  resume: (sessionId: string, optId: string) => Promise<void>;
  list: (sessionId: string) => Promise<OptimizationOut[]>;
  updateProgress: (sessionId: string, optId: string, update: Partial<OptimizationOut>) => void;
}

export const useOptimizeStore = create<OptimizeState>((set) => ({
  active: {},
  details: {},

  createOptimization: async (sessionId, spec) => {
    const opt = await api.createOptimization(sessionId, spec);
    set((state) => ({
      active: { ...state.active, [sessionId]: opt },
    }));
    return opt;
  },

  createWalkForwardOptimization: async (sessionId, spec) => {
    const opt = await api.createWalkForwardOptimization(sessionId, spec);
    set((state) => ({ active: { ...state.active, [sessionId]: opt } }));
    return opt;
  },

  fetchDetail: async (sessionId, optId) => {
    const detail = await api.getOptimization(sessionId, optId);
    set((state) => ({
      details: { ...state.details, [optId]: detail },
    }));
  },

  cancel: async (sessionId, optId) => {
    const result = await api.cancelOptimization(sessionId, optId);
    set((state) => ({
      active: { ...state.active, [sessionId]: result },
    }));
  },

  resume: async (sessionId, optId) => {
    const result = await api.resumeOptimization(sessionId, optId);
    set((state) => ({
      active: { ...state.active, [sessionId]: result },
      details: { ...state.details, [optId]: result },
    }));
  },

  list: async (sessionId) => {
    return api.listOptimizations(sessionId);
  },

  updateProgress: (sessionId, optId, update) => {
    set((state) => {
      const current = state.active[sessionId];
      const detail = state.details[optId];
      if ((!current || current.id !== optId) && !detail) return state;
      return {
        active:
          current?.id === optId
            ? { ...state.active, [sessionId]: { ...current, ...update } }
            : state.active,
        details: detail
          ? { ...state.details, [optId]: { ...detail, ...update } }
          : state.details,
      };
    });
  },
}));
