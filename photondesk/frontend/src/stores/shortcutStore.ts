// frontend/src/stores/shortcutStore.ts
import { create } from "zustand";
import { persist } from "zustand/middleware";

export interface ShortcutBinding {
  id: string;
  label: string;
  keys: string;
  category: string;
}

const DEFAULT_BINDINGS: ShortcutBinding[] = [
  { id: "workspace1", label: "Switch to Workspace 1", keys: "alt+1", category: "Navigation" },
  { id: "workspace2", label: "Switch to Workspace 2", keys: "alt+2", category: "Navigation" },
  { id: "workspace3", label: "Switch to Workspace 3", keys: "alt+3", category: "Navigation" },
  { id: "workspace4", label: "Switch to Workspace 4", keys: "alt+4", category: "Navigation" },
  { id: "palette", label: "Command Palette", keys: "ctrl+k", category: "Navigation" },
  { id: "agent", label: "Toggle Agent Panel", keys: "ctrl+j", category: "Navigation" },
  // Tab navigation. ctrl+tab / ctrl+shift+tab are RESERVED (browser), so we use
  // alt+]/alt+[ which are non-reserved and don't collide with workspace alt+1-4.
  { id: "nextTab", label: "Next Tab", keys: "alt+]", category: "Navigation" },
  { id: "prevTab", label: "Previous Tab", keys: "alt+[", category: "Navigation" },
  { id: "run", label: "Run Backtest", keys: "ctrl+shift+enter", category: "Actions" },
  // X1: flip the active session between Guided and Source editors.
  { id: "toggleEditorMode", label: "Toggle Editor Mode (Guided/Source)", keys: "ctrl+shift+e", category: "Actions" },
  // Phase 3: fold the editor away (results first) or bring it back.
  { id: "toggleEditor", label: "Fold or Show the Editor", keys: "ctrl+e", category: "Actions" },
  // Phase 4: from a portfolio's results to its run comparison, newest run focused.
  { id: "compare", label: "Jump to Compare (this portfolio's runs)", keys: "c", category: "Navigation" },
];

const RESERVED_COMBOS = new Set([
  "ctrl+t", "ctrl+w", "ctrl+n", "ctrl+shift+t", "ctrl+shift+n",
  "ctrl+tab", "ctrl+shift+tab", "ctrl+l", "ctrl+d",
]);

const KEY_DISPLAY_OVERRIDES: Record<string, string> = {
  ctrl: "Ctrl",
  alt: "Alt",
  shift: "Shift",
  meta: "Cmd",
  enter: "Enter",
  esc: "Esc",
  escape: "Esc",
  arrowup: "Up",
  arrowdown: "Down",
  arrowleft: "Left",
  arrowright: "Right",
};

/**
 * Format a stored key combo (e.g. "ctrl+shift+enter") for compact display
 * (e.g. "Ctrl+Shift+Enter"). Used for live shortcut hints in the palette so
 * the displayed hint always reflects the actual binding. Returns "" for an
 * empty combo (e.g. an unknown binding id).
 */
export function formatKeysForDisplay(keys: string): string {
  if (!keys) return "";
  return keys
    .split("+")
    .map((part) => {
      const p = part.trim().toLowerCase();
      if (!p) return "";
      if (KEY_DISPLAY_OVERRIDES[p]) return KEY_DISPLAY_OVERRIDES[p];
      if (p.length === 1) return p.toUpperCase();
      return p.charAt(0).toUpperCase() + p.slice(1);
    })
    .filter(Boolean)
    .join("+");
}

interface ShortcutState {
  bindings: ShortcutBinding[];
  getBinding: (id: string) => ShortcutBinding | undefined;
  getKeys: (id: string) => string;
  updateBinding: (id: string, keys: string) => void;
  resetAll: () => void;
  hasConflict: (keys: string, excludeId?: string) => string | null;
  isReserved: (keys: string) => boolean;
}

export const useShortcutStore = create<ShortcutState>()(
  persist(
    (set, get) => ({
      bindings: DEFAULT_BINDINGS,

      getBinding: (id) => get().bindings.find((b) => b.id === id),

      getKeys: (id) => get().bindings.find((b) => b.id === id)?.keys ?? "",

      updateBinding: (id, keys) =>
        set((state) => ({
          bindings: state.bindings.map((b) =>
            b.id === id ? { ...b, keys } : b
          ),
        })),

      resetAll: () => set({ bindings: [...DEFAULT_BINDINGS] }),

      hasConflict: (keys, excludeId) => {
        const existing = get().bindings.find(
          (b) => b.keys === keys && b.id !== excludeId
        );
        return existing ? existing.label : null;
      },

      isReserved: (keys) => RESERVED_COMBOS.has(keys),
    }),
    {
      name: "photondesk-shortcuts",
      // Saved bindings keep the user's keys; bindings added in a later version
      // are appended with their defaults.
      merge: (persisted, current) => {
        const saved = (persisted as Partial<ShortcutState> | undefined)?.bindings ?? [];
        const ids = new Set(saved.map((b) => b.id));
        return {
          ...current,
          bindings: saved.length
            ? [...saved, ...DEFAULT_BINDINGS.filter((b) => !ids.has(b.id))]
            : current.bindings,
        };
      },
    }
  )
);
