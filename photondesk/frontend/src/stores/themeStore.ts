import { create } from "zustand";

export type Theme = "dark" | "light";

const STORAGE_KEY = "photondesk-theme";

/** Read the OS color-scheme preference, defaulting to dark when unknown. */
function osPrefersTheme(): Theme {
  try {
    if (typeof matchMedia === "function") {
      return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
    }
  } catch {
    // ignore — matchMedia not available (old test env / SSR)
  }
  return "dark";
}

/**
 * L6 — Resolve the initial theme: an explicit stored preference always wins;
 * otherwise honor the OS `prefers-color-scheme` so first-run users get the
 * theme their machine already asked for. Exported for `main.tsx` (pre-paint
 * apply) and for unit testing.
 */
export function resolveInitialTheme(): Theme {
  try {
    const stored = localStorage.getItem(STORAGE_KEY);
    if (stored === "light" || stored === "dark") return stored;
  } catch {
    // ignore
  }
  return osPrefersTheme();
}

/** L6 — Briefly add a class that enables a cross-fade transition, then remove
 * it so transitions don't add latency to ordinary interactions. No-op on the
 * server / when the document isn't available. */
function flashThemeTransition() {
  if (typeof document === "undefined" || !document.documentElement) return;
  const root = document.documentElement;
  root.classList.add("theme-transition");
  window.setTimeout(() => root.classList.remove("theme-transition"), 250);
}

function applyTheme(theme: Theme, animate = true) {
  if (typeof document !== "undefined" && document.documentElement) {
    if (animate) flashThemeTransition();
    document.documentElement.setAttribute("data-theme", theme);
  }
  try {
    localStorage.setItem(STORAGE_KEY, theme);
  } catch {
    // ignore
  }
}

interface ThemeState {
  theme: Theme;
  setTheme: (theme: Theme) => void;
  toggle: () => void;
}

export const useThemeStore = create<ThemeState>((set, get) => ({
  theme: resolveInitialTheme(),
  setTheme: (theme) => {
    applyTheme(theme);
    set({ theme });
  },
  toggle: () => {
    const next = get().theme === "dark" ? "light" : "dark";
    applyTheme(next);
    set({ theme: next });
  },
}));
