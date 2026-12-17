import { describe, it, expect, vi, beforeEach } from "vitest";

const promoteRun = vi.fn();
const listRuns = vi.fn();
vi.mock("@/api/runs", () => ({
  promoteRun: (...args: unknown[]) => promoteRun(...args),
  listRuns: (...args: unknown[]) => listRuns(...args),
}));

import { baselineRunId, isBaselineRun, useResultsViewStore } from "../resultsViewStore";
import { getScope, sessionScope, useCompareStore } from "../compareStore";

const RUNS = [
  { id: "a", status: "completed", tags: ["baseline", "keep"] },
  { id: "b", status: "completed", tags: [] },
  { id: "c", status: "failed", tags: [] },
];

describe("resultsViewStore", () => {
  beforeEach(() => {
    promoteRun.mockReset();
    promoteRun.mockResolvedValue({});
    listRuns.mockReset();
    listRuns.mockResolvedValue(RUNS);
    useCompareStore.setState({ scopes: {} });
    useResultsViewStore.setState({ pinned: {}, linked: {}, pending: null });
  });

  it("reads the baseline from the run tag, a pin made here, or a link (in that order of strength)", () => {
    const state = () => useResultsViewStore.getState();
    expect(baselineRunId(state(), "s", RUNS)).toBe("a");
    useResultsViewStore.setState({ pinned: { s: "b" } });
    expect(baselineRunId(state(), "s", RUNS)).toBe("b");
    useResultsViewStore.setState({ pinned: { s: null } });
    expect(baselineRunId(state(), "s", RUNS)).toBeNull();
    useResultsViewStore.setState({ linked: { s: "a" } });
    expect(baselineRunId(state(), "s", RUNS)).toBe("a");
    expect(isBaselineRun(state(), "s", "a", [])).toBe(true);
    // Only a completed run of the list counts.
    useResultsViewStore.setState({ linked: { s: "c" } });
    expect(baselineRunId(state(), "s", RUNS)).toBeNull();
  });

  it("pins by moving the tag from the portfolio's current tags, keeping other tags, and marks the workbench", async () => {
    await useResultsViewStore.getState().setBaseline("s", "b");
    expect(listRuns).toHaveBeenCalledWith("s");
    expect(promoteRun).toHaveBeenCalledWith("s", "a", { tags: ["keep"] });
    expect(promoteRun).toHaveBeenCalledWith("s", "b", { tags: ["baseline"] });
    expect(promoteRun).toHaveBeenCalledTimes(2);
    expect(useResultsViewStore.getState().pinned.s).toBe("b");
    expect(getScope(useCompareStore.getState(), sessionScope("s")).baselineRunId).toBe("b");
  });

  it("unpin clears the tag, the results view and the workbench together", async () => {
    await useResultsViewStore.getState().setBaseline("s", "a");
    promoteRun.mockClear();
    listRuns.mockResolvedValue([{ ...RUNS[0] }, RUNS[1]]);
    await useResultsViewStore.getState().setBaseline("s", null);
    expect(promoteRun.mock.calls).toEqual([["s", "a", { tags: ["keep"] }]]);
    expect(useResultsViewStore.getState().pinned.s).toBeNull();
    expect(baselineRunId(useResultsViewStore.getState(), "s", RUNS)).toBeNull();
    expect(getScope(useCompareStore.getState(), sessionScope("s")).baselineRunId).toBeNull();
  });

  it("restores the previous pin and workbench baseline when saving fails", async () => {
    promoteRun.mockRejectedValue(new Error("offline"));
    await expect(useResultsViewStore.getState().setBaseline("s", "b")).rejects.toThrow("offline");
    expect("s" in useResultsViewStore.getState().pinned).toBe(false);
    expect(getScope(useCompareStore.getState(), sessionScope("s")).baselineRunId).toBeNull();
  });

  it("hands a linked run to its portfolio and its tab and period once to that run", () => {
    useResultsViewStore.setState({ pending: { sessionId: "s", runId: "b", tab: "trades", period: "1y" } });
    const store = useResultsViewStore.getState();
    expect(store.takePendingRun("other")).toBeNull();
    expect(store.takePendingRun("s")).toBe("b");
    expect(store.takePendingView("a")).toBeNull();
    expect(store.takePendingView("b")).toEqual({ tab: "trades", period: "1y", view: null });
    expect(useResultsViewStore.getState().pending).toBeNull();
  });
});
