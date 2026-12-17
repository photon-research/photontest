import { create } from "zustand";
import type { TradeAnnotation, TradeAnnotationUpdate } from "@/types/annotation";
import * as api from "@/api/annotations";

interface AnnotationState {
  annotations: Map<number, TradeAnnotation>;
  loading: boolean;

  fetchAnnotations: (sessionId: string, runId: string) => Promise<void>;
  saveAnnotation: (sessionId: string, runId: string, tradeIndex: number, data: TradeAnnotationUpdate) => Promise<void>;
  deleteAnnotation: (sessionId: string, runId: string, tradeIndex: number) => Promise<void>;
  clearAnnotations: () => void;
}

export const useAnnotationStore = create<AnnotationState>((set) => ({
  annotations: new Map(),
  loading: false,

  fetchAnnotations: async (sessionId, runId) => {
    set({ loading: true });
    try {
      const list = await api.listAnnotations(sessionId, runId);
      const map = new Map<number, TradeAnnotation>();
      for (const ann of list) {
        map.set(ann.trade_index, ann);
      }
      set({ annotations: map, loading: false });
    } catch {
      set({ loading: false });
    }
  },

  saveAnnotation: async (sessionId, runId, tradeIndex, data) => {
    const saved = await api.upsertAnnotation(sessionId, runId, tradeIndex, data);
    set((state) => {
      const next = new Map(state.annotations);
      next.set(tradeIndex, saved);
      return { annotations: next };
    });
  },

  deleteAnnotation: async (sessionId, runId, tradeIndex) => {
    await api.deleteAnnotation(sessionId, runId, tradeIndex);
    set((state) => {
      const next = new Map(state.annotations);
      next.delete(tradeIndex);
      return { annotations: next };
    });
  },

  clearAnnotations: () => set({ annotations: new Map() }),
}));
