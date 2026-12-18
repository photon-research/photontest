import { describe, it, expect, beforeEach, vi, afterEach } from "vitest";
import { useThemeStore, resolveInitialTheme } from "../themeStore";

beforeEach(() => {
  localStorage.clear();
  useThemeStore.setState({ theme: "dark" });
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("themeStore", () => {
  it("defaults to dark theme", () => {
    expect(useThemeStore.getState().theme).toBe("dark");
  });

  it("toggles to light", () => {
    useThemeStore.getState().toggle();
    expect(useThemeStore.getState().theme).toBe("light");
  });

  it("steps dark, light, paper and back to dark", () => {
    useThemeStore.getState().toggle();
    useThemeStore.getState().toggle();
    expect(useThemeStore.getState().theme).toBe("paper");
    expect(document.documentElement.getAttribute("data-theme")).toBe("paper");
    useThemeStore.getState().toggle();
    expect(useThemeStore.getState().theme).toBe("dark");
  });

  it("keeps a stored paper choice", () => {
    localStorage.setItem("photondesk-theme", "paper");
    expect(resolveInitialTheme()).toBe("paper");
  });

  it("setTheme changes theme directly", () => {
    useThemeStore.getState().setTheme("light");
    expect(useThemeStore.getState().theme).toBe("light");
  });

  it("persists to localStorage on change", () => {
    useThemeStore.getState().setTheme("light");
    expect(localStorage.getItem("photondesk-theme")).toBe("light");
  });

  it("reflects the theme on the document element", () => {
    useThemeStore.getState().setTheme("light");
    expect(document.documentElement.getAttribute("data-theme")).toBe("light");
    useThemeStore.getState().setTheme("dark");
    expect(document.documentElement.getAttribute("data-theme")).toBe("dark");
  });

  it("L6: adds the theme-transition class while switching (cross-fade window)", () => {
    document.documentElement.classList.remove("theme-transition");
    useThemeStore.getState().toggle();
    expect(document.documentElement.classList.contains("theme-transition")).toBe(true);
  });
});

describe("resolveInitialTheme (OS default)", () => {
  it("uses a stored preference over the OS preference", () => {
    localStorage.setItem("photondesk-theme", "light");
    vi.stubGlobal("matchMedia", () => ({ matches: false })); // OS prefers light too here
    expect(resolveInitialTheme()).toBe("light");
  });

  it("falls back to the OS dark preference when nothing is stored", () => {
    localStorage.clear();
    vi.stubGlobal("matchMedia", (q: string) => ({
      matches: q.includes("dark"),
    }));
    expect(resolveInitialTheme()).toBe("dark");
  });

  it("falls back to the OS light preference when nothing is stored", () => {
    localStorage.clear();
    vi.stubGlobal("matchMedia", (q: string) => ({
      matches: q.includes("light") && !q.includes("dark"),
    }));
    // prefers-color-scheme: dark query does not match -> light.
    expect(resolveInitialTheme()).toBe("light");
  });

  it("defaults to dark when matchMedia is unavailable", () => {
    localStorage.clear();
    vi.stubGlobal("matchMedia", undefined);
    expect(resolveInitialTheme()).toBe("dark");
  });
});
