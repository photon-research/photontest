// frontend/src/stores/__tests__/shortcutStore.test.ts
import { describe, it, expect, beforeEach } from "vitest";
import { useShortcutStore, formatKeysForDisplay } from "../shortcutStore";

beforeEach(() => {
  useShortcutStore.getState().resetAll();
});

describe("useShortcutStore", () => {
  it("initializes with 12 default bindings", () => {
    const { bindings } = useShortcutStore.getState();
    expect(bindings).toHaveLength(12);
    expect(bindings[0].id).toBe("workspace1");
    expect(bindings[0].keys).toBe("alt+1");
  });

  it("adds bindings introduced later to saved bindings, keeping the user's keys", async () => {
    localStorage.setItem("photondesk-shortcuts", JSON.stringify({
      state: { bindings: [{ id: "run", label: "Run Backtest", keys: "ctrl+r", category: "Actions" }] },
      version: 0,
    }));
    await useShortcutStore.persist.rehydrate();
    const { getKeys } = useShortcutStore.getState();
    expect(getKeys("run")).toBe("ctrl+r");
    expect(getKeys("toggleEditor")).toBe("ctrl+e");
    localStorage.removeItem("photondesk-shortcuts");
  });

  it("includes a non-reserved editor mode toggle binding (X1)", () => {
    const { getKeys, isReserved } = useShortcutStore.getState();
    expect(getKeys("toggleEditorMode")).toBe("ctrl+shift+e");
    expect(isReserved("ctrl+shift+e")).toBe(false);
  });

  it("includes non-reserved tab navigation bindings", () => {
    const { getKeys, isReserved } = useShortcutStore.getState();
    expect(getKeys("nextTab")).toBe("alt+]");
    expect(getKeys("prevTab")).toBe("alt+[");
    expect(isReserved("alt+]")).toBe(false);
    expect(isReserved("alt+[")).toBe(false);
  });

  it("getKeys returns keys for a binding id", () => {
    expect(useShortcutStore.getState().getKeys("palette")).toBe("ctrl+k");
  });

  it("getKeys returns empty string for unknown id", () => {
    expect(useShortcutStore.getState().getKeys("nonexistent")).toBe("");
  });

  it("updateBinding changes the keys for a binding", () => {
    useShortcutStore.getState().updateBinding("palette", "ctrl+p");
    expect(useShortcutStore.getState().getKeys("palette")).toBe("ctrl+p");
  });

  it("resetAll restores defaults", () => {
    useShortcutStore.getState().updateBinding("palette", "ctrl+p");
    useShortcutStore.getState().resetAll();
    expect(useShortcutStore.getState().getKeys("palette")).toBe("ctrl+k");
  });

  it("hasConflict returns label when keys already used", () => {
    const conflict = useShortcutStore.getState().hasConflict("ctrl+k");
    expect(conflict).toBe("Command Palette");
  });

  it("hasConflict excludes the specified id", () => {
    const conflict = useShortcutStore.getState().hasConflict("ctrl+k", "palette");
    expect(conflict).toBeNull();
  });

  it("hasConflict returns null for unused keys", () => {
    expect(useShortcutStore.getState().hasConflict("ctrl+m")).toBeNull();
  });

  it("isReserved returns true for browser combos", () => {
    expect(useShortcutStore.getState().isReserved("ctrl+t")).toBe(true);
    expect(useShortcutStore.getState().isReserved("ctrl+w")).toBe(true);
  });

  it("isReserved returns false for non-reserved combos", () => {
    expect(useShortcutStore.getState().isReserved("ctrl+m")).toBe(false);
  });
});

describe("formatKeysForDisplay", () => {
  it("formats a multi-modifier combo", () => {
    expect(formatKeysForDisplay("ctrl+shift+enter")).toBe("Ctrl+Shift+Enter");
  });

  it("uppercases single-character keys", () => {
    expect(formatKeysForDisplay("ctrl+k")).toBe("Ctrl+K");
    expect(formatKeysForDisplay("alt+1")).toBe("Alt+1");
  });

  it("keeps symbol keys intact", () => {
    expect(formatKeysForDisplay("alt+]")).toBe("Alt+]");
  });

  it("returns an empty string for an empty combo", () => {
    expect(formatKeysForDisplay("")).toBe("");
  });
});
