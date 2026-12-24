import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { StrategyLines } from "@/utils/strategyLines";

/** L6 — UI density. `comfortable` keeps the original type scale; `compact`
 * shrinks every label ~1px (via the `[data-density]` CSS scale in index.css). */
export type Density = "comfortable" | "compact";

/** Reflect the density choice on <html> so the CSS type scale re-resolves. */
function applyDensity(density: Density) {
  if (typeof document !== "undefined" && document.documentElement) {
    document.documentElement.setAttribute("data-density", density);
  }
}

interface SettingsState {
  /**
   * X1 pro escape hatch: when true, config-defined sessions (new/template)
   * open in the raw Source editor instead of the guided editor. PTS-imported
   * (source-defined) sessions always preserve Source regardless of this pref.
   */
  sourceFirst: boolean;
  setSourceFirst: (value: boolean) => void;
  /**
   * L12 accessibility: when true, multi-series charts use a colorblind-safe
   * (Okabe–Ito) palette instead of the default SERIES_PALETTE. Color-encoded
   * tables/matrices keep their non-color glyph encoding regardless of this flag.
   */
  colorBlindSafe: boolean;
  setColorBlindSafe: (value: boolean) => void;
  /**
   * L6 density: `compact` shrinks the global type scale for power users who
   * want more on screen. Applied to <html data-density> so the CSS scale (and
   * thus every label) re-sizes without touching markup.
   */
  density: Density;
  setDensity: (value: Density) => void;
  /**
   * Edit-run loop: after a run, the script's Runs tab shows the new run next
   * to this many previous versions (plus the baseline).
   */
  loopRuns: number;
  setLoopRuns: (value: number) => void;
  /** How the overview chart draws the strategies beside the account. */
  strategyLines: StrategyLines;
  setStrategyLines: (value: StrategyLines) => void;
}

export const LOOP_RUNS_MIN = 1;
export const LOOP_RUNS_MAX = 11;

export const useSettingsStore = create<SettingsState>()(
  persist(
    (set) => ({
      sourceFirst: false,
      setSourceFirst: (value) => set({ sourceFirst: value }),
      colorBlindSafe: false,
      setColorBlindSafe: (value) => set({ colorBlindSafe: value }),
      density: "comfortable",
      setDensity: (value) => {
        applyDensity(value);
        set({ density: value });
      },
      loopRuns: 3,
      setLoopRuns: (value) =>
        set({ loopRuns: Math.min(LOOP_RUNS_MAX, Math.max(LOOP_RUNS_MIN, Math.round(value) || 3)) }),
      strategyLines: "money",
      setStrategyLines: (value) => set({ strategyLines: value }),
    }),
    {
      name: "photondesk-settings",
      // Re-apply the persisted density on rehydrate so a reload keeps it even
      // if main.tsx's pre-paint read raced the store hydration.
      onRehydrateStorage: () => (state) => {
        if (state) applyDensity(state.density);
      },
    },
  ),
);
