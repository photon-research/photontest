// frontend/src/stores/workspaceStore.ts

import { create } from "zustand";
import * as api from "@/api/workspaces";

const DEFAULT_NAMES = ["Workspace 1", "Workspace 2", "Workspace 3", "Workspace 4"];
const DEFAULT_LAYOUTS = [null, null, null, null] as (Record<string, unknown> | null)[];

interface WorkspaceState {
  names: string[];
  layouts: (Record<string, unknown> | null)[];
  activeIndex: number;
  loading: boolean;
  loaded: boolean;

  setActive: (index: number) => void;
  renameWorkspace: (index: number, name: string) => void;
  setWorkspaceLayout: (index: number, layout: Record<string, unknown> | null) => void;
  loadFromServer: () => Promise<void>;
  saveToServer: () => Promise<void>;
}

export const useWorkspaceStore = create<WorkspaceState>((set, get) => ({
  names: [...DEFAULT_NAMES],
  layouts: [...DEFAULT_LAYOUTS],
  activeIndex: 0,
  loading: false,
  loaded: false,

  setActive: (index) => set({ activeIndex: index }),

  renameWorkspace: (index, name) =>
    set((state) => {
      const names = [...state.names];
      names[index] = name;
      return { names };
    }),

  setWorkspaceLayout: (index, layout) =>
    set((state) => {
      const layouts = [...state.layouts];
      layouts[index] = layout;
      return { layouts };
    }),

  loadFromServer: async () => {
    set({ loading: true });
    try {
      const layouts = await api.getWorkspaces();
      const ordered = layouts
        .sort((a, b) => a.workspace_id - b.workspace_id)
      set({
        names: ordered.map((w) => w.name),
        layouts: ordered.map((w) => w.layout_json),
        loading: false,
        loaded: true,
      });
    } catch {
      set({ loading: false, loaded: true });
    }
  },

  saveToServer: async () => {
    const { names, layouts } = get();
    const payload = names.map((name, i) => ({
      workspace_id: i,
      name,
      layout_json: layouts[i] ?? null,
    }));
    await api.saveWorkspaces(payload);
  },
}));
