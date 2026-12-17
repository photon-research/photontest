import { describe, it, expect, beforeEach, vi } from "vitest";

const api = vi.hoisted(() => ({
  listComparisons: vi.fn(),
  createComparison: vi.fn(),
  updateComparison: vi.fn(),
  deleteComparison: vi.fn(),
}));
vi.mock("@/api/runHistory", () => api);

import { LEGACY_STORAGE_KEY, useSavedComparesStore } from "../savedComparesStore";
import type { ComparisonState, SavedComparison } from "@/types/runHistory";

const STATE: ComparisonState = {
  runs: [{ sessionId: "s1", runId: "r1" }, { sessionId: "s2", runId: "r2" }],
  baselineRunId: "r1",
  hidden: [],
  splitDate: null,
  period: "oos",
};

const saved = (id: string, name: string, state = STATE, session_id: string | null = null): SavedComparison => ({
  id, name, session_id, state, created_at: "t", updated_at: "t",
});

beforeEach(() => {
  localStorage.clear();
  Object.values(api).forEach((fn) => fn.mockReset());
  useSavedComparesStore.setState({ sets: [], loaded: false });
});

describe("savedComparesStore (backend)", () => {
  it("loads the saved comparisons once", async () => {
    api.listComparisons.mockResolvedValue([saved("c1", "A")]);
    await useSavedComparesStore.getState().load();
    await useSavedComparesStore.getState().load();
    expect(api.listComparisons).toHaveBeenCalledTimes(1);
    expect(useSavedComparesStore.getState().sets.map((s) => s.name)).toEqual(["A"]);
  });

  it("moves sets saved in browser storage by the previous build to the backend", async () => {
    localStorage.setItem(LEGACY_STORAGE_KEY, JSON.stringify({
      state: { sets: [
        { id: "x2", name: "Newer", runs: [{ sessionId: "s", runId: "b" }], createdAt: "2" },
        { id: "x1", name: "Older", runs: [{ sessionId: "s", runId: "a" }], createdAt: "1" },
        { id: "x0", name: "Empty", runs: [], createdAt: "0" },
      ] },
      version: 0,
    }));
    api.createComparison.mockImplementation(async (body) => saved("n", body.name, body.state));
    api.listComparisons.mockResolvedValue([]);
    await useSavedComparesStore.getState().load();
    expect(api.createComparison.mock.calls.map((c) => c[0].name)).toEqual(["Older", "Newer"]);
    expect(api.createComparison.mock.calls[0][0].state).toEqual({
      runs: [{ sessionId: "s", runId: "a" }], baselineRunId: null, hidden: [], splitDate: null,
    });
    expect(localStorage.getItem(LEGACY_STORAGE_KEY)).toBeNull();
  });

  it("saveSet trims the name, skips blanks and empty selections, and lists the new one first", async () => {
    api.createComparison.mockImplementation(async (body) => saved("c2", body.name, body.state, body.session_id));
    useSavedComparesStore.setState({ sets: [saved("c1", "Old")] });
    expect(await useSavedComparesStore.getState().saveSet("   ", STATE)).toBeNull();
    expect(await useSavedComparesStore.getState().saveSet("x", { ...STATE, runs: [] })).toBeNull();
    const result = await useSavedComparesStore.getState().saveSet("  Mine  ", STATE, "s1");
    expect(api.createComparison).toHaveBeenCalledWith({ name: "Mine", session_id: "s1", state: STATE });
    expect(result?.id).toBe("c2");
    expect(useSavedComparesStore.getState().sets.map((s) => s.id)).toEqual(["c2", "c1"]);
  });

  it("removeSet and renameSet go through the backend", async () => {
    useSavedComparesStore.setState({ sets: [saved("c1", "A"), saved("c2", "B")] });
    api.deleteComparison.mockResolvedValue(undefined);
    api.updateComparison.mockResolvedValue(saved("c2", "Renamed"));
    await useSavedComparesStore.getState().removeSet("c1");
    await useSavedComparesStore.getState().renameSet("c2", " Renamed ");
    expect(api.deleteComparison).toHaveBeenCalledWith("c1");
    expect(api.updateComparison).toHaveBeenCalledWith("c2", { name: "Renamed" });
    expect(useSavedComparesStore.getState().sets.map((s) => s.name)).toEqual(["Renamed"]);
  });
});
