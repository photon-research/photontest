// frontend/src/stores/__tests__/settingsStore.test.ts
import { describe, it, expect, beforeEach } from "vitest";
import { useSettingsStore } from "../settingsStore";

beforeEach(() => {
  // Reset the persisted source-first preference to the default.
  useSettingsStore.getState().setSourceFirst(false);
});

describe("useSettingsStore — source-first preference (X1)", () => {
  it("defaults sourceFirst to false (new sessions open guided)", () => {
    expect(useSettingsStore.getState().sourceFirst).toBe(false);
  });

  it("setSourceFirst toggles the persisted preference", () => {
    useSettingsStore.getState().setSourceFirst(true);
    expect(useSettingsStore.getState().sourceFirst).toBe(true);
    useSettingsStore.getState().setSourceFirst(false);
    expect(useSettingsStore.getState().sourceFirst).toBe(false);
  });

  it("no longer carries the unused engine defaults (B10)", () => {
    expect("engineDefaults" in useSettingsStore.getState()).toBe(false);
  });
});

describe("useSettingsStore — density toggle (L6)", () => {
  beforeEach(() => {
    useSettingsStore.getState().setDensity("comfortable");
  });

  it("defaults density to comfortable", () => {
    expect(useSettingsStore.getState().density).toBe("comfortable");
  });

  it("setDensity persists the preference", () => {
    useSettingsStore.getState().setDensity("compact");
    expect(useSettingsStore.getState().density).toBe("compact");
  });

  it("setDensity reflects the choice on the document element", () => {
    useSettingsStore.getState().setDensity("compact");
    expect(document.documentElement.getAttribute("data-density")).toBe("compact");
    useSettingsStore.getState().setDensity("comfortable");
    expect(document.documentElement.getAttribute("data-density")).toBe("comfortable");
  });
});

describe("useSettingsStore — colorblind-safe palette (L12)", () => {
  beforeEach(() => {
    useSettingsStore.getState().setColorBlindSafe(false);
  });

  it("defaults colorBlindSafe to false", () => {
    expect(useSettingsStore.getState().colorBlindSafe).toBe(false);
  });

  it("setColorBlindSafe toggles the persisted preference", () => {
    useSettingsStore.getState().setColorBlindSafe(true);
    expect(useSettingsStore.getState().colorBlindSafe).toBe(true);
    useSettingsStore.getState().setColorBlindSafe(false);
    expect(useSettingsStore.getState().colorBlindSafe).toBe(false);
  });
});
