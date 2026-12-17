import { describe, it, expect, beforeEach } from "vitest";
import { distinctRunColors, getScope, MAX_COMPARE_RUNS, NEAR_COLOR_DELTA, runColor, useCompareStore } from "../compareStore";
import { deltaE } from "@/utils/colorDistance";
import { CB_SAFE_PALETTE, SERIES_PALETTE } from "@/constants/seriesPalette";

const ref = (runId: string, sessionId = "s1") => ({ sessionId, runId });

describe("compareStore (workbench)", () => {
  beforeEach(() => {
    useCompareStore.setState({ scopes: {}, runColors: {} });
  });

  it("keeps a selection per scope, de-duplicated and capped", () => {
    const s = useCompareStore.getState();
    const many = Array.from({ length: MAX_COMPARE_RUNS + 3 }, (_, i) => ref(`r${i}`));
    s.setRuns("global", [...many, ref("r0")]);
    expect(getScope(useCompareStore.getState(), "global").runs).toHaveLength(MAX_COMPARE_RUNS);
    expect(getScope(useCompareStore.getState(), "session:x").runs).toEqual([]);
  });

  it("toggleRun refuses an add beyond the limit", () => {
    const s = useCompareStore.getState();
    s.setRuns("g", Array.from({ length: MAX_COMPARE_RUNS }, (_, i) => ref(`r${i}`)));
    expect(s.toggleRun("g", ref("extra"))).toBe(false);
    expect(s.toggleRun("g", ref("r0"))).toBe(true);
    expect(getScope(useCompareStore.getState(), "g").runs.some((r) => r.runId === "r0")).toBe(false);
  });

  it("gives each run a fixed colour that survives other selection changes", () => {
    const s = useCompareStore.getState();
    s.setRuns("g", [ref("a"), ref("b"), ref("c")]);
    const before = useCompareStore.getState().runColors;
    const colorC = runColor(before, "c", SERIES_PALETTE);
    s.removeRun("g", "a");
    s.toggleRun("g", ref("d"));
    const after = useCompareStore.getState().runColors;
    expect(runColor(after, "c", SERIES_PALETTE)).toBe(colorC);
    // the new run takes the freed slot rather than colliding
    expect(after.d).toBe(before.a);
  });

  it("gives runs from different scopes distinct colours when they meet in one view", () => {
    const s = useCompareStore.getState();
    // Each portfolio's Runs tab gives its first run slot 0.
    s.setRuns("session:a", [ref("a1", "a")]);
    s.setRuns("session:b", [ref("b1", "b")]);
    const slots = useCompareStore.getState().runColors;
    expect(slots.a1).toBe(slots.b1);
    s.setRuns("global", [ref("a1", "a"), ref("b1", "b")]);
    const colors = distinctRunColors(useCompareStore.getState().runColors, ["a1", "b1"], SERIES_PALETTE);
    expect(colors.get("a1")).toBe(SERIES_PALETTE[slots.a1]);
    expect(colors.get("b1")).not.toBe(colors.get("a1"));
  });

  it("has one distinct colour for every run the table can hold", () => {
    expect(new Set(SERIES_PALETTE).size).toBe(SERIES_PALETTE.length);
    expect(SERIES_PALETTE.length).toBeGreaterThanOrEqual(MAX_COMPARE_RUNS);
    const ids = Array.from({ length: MAX_COMPARE_RUNS }, (_, i) => `r${i}`);
    const colors = distinctRunColors({}, ids, SERIES_PALETTE);
    expect(new Set(colors.values()).size).toBe(MAX_COMPARE_RUNS);
  });

  it("baseline toggles and is cleared when its run leaves", () => {
    const s = useCompareStore.getState();
    s.setRuns("g", [ref("a"), ref("b")]);
    s.setBaseline("g", "a");
    expect(getScope(useCompareStore.getState(), "g").baselineRunId).toBe("a");
    s.setBaseline("g", "a");
    expect(getScope(useCompareStore.getState(), "g").baselineRunId).toBe(null);
    s.setBaseline("g", "b");
    s.removeRun("g", "b");
    expect(getScope(useCompareStore.getState(), "g").baselineRunId).toBe(null);
  });

  it("landRun shows the latest versions and makes the previous run the baseline", () => {
    const s = useCompareStore.getState();
    s.setRuns("p", [ref("old1"), ref("old2")]);
    s.landRun("p", [ref("r9"), ref("r8"), ref("r7"), ref("r6")]);
    const scope = getScope(useCompareStore.getState(), "p");
    expect(scope.runs.map((r) => r.runId)).toEqual(["r9", "r8", "r7", "r6"]);
    expect(scope.baselineRunId).toBe("r8");
  });

  it("landRun keeps an older baseline in the table", () => {
    const s = useCompareStore.getState();
    s.setRuns("p", [ref("r2"), ref("r5")]);
    s.setBaseline("p", "r2");
    s.landRun("p", [ref("r9"), ref("r8"), ref("r7")]);
    const scope = getScope(useCompareStore.getState(), "p");
    expect(scope.runs.map((r) => r.runId)).toEqual(["r9", "r8", "r7", "r2"]);
    expect(scope.baselineRunId).toBe("r2");
  });

  it("landRun with a single run has no baseline", () => {
    useCompareStore.getState().landRun("p", [ref("r1")]);
    const scope = getScope(useCompareStore.getState(), "p");
    expect(scope.runs.map((r) => r.runId)).toEqual(["r1"]);
    expect(scope.baselineRunId).toBe(null);
  });

  it("captureComparison and applyComparison round-trip the selection and the view", () => {
    const s = useCompareStore.getState();
    s.setRuns("p", [ref("a"), ref("b"), ref("c")]);
    s.setBaseline("p", "b");
    s.toggleHidden("p", "c");
    s.setSplitDate("p", "2023-01-01");
    s.setPeriod("oos");
    s.setValueMode("delta");
    s.setColumns(["Sharpe", "MaxDD"]);
    const saved = useCompareStore.getState().captureComparison("p");

    useCompareStore.setState({ scopes: {}, period: "full", valueMode: "values", columns: ["NetProfit"] });
    useCompareStore.getState().applyComparison("q", saved);

    const after = useCompareStore.getState();
    const scope = getScope(after, "q");
    expect(scope.runs.map((r) => r.runId)).toEqual(["a", "b", "c"]);
    expect(scope.baselineRunId).toBe("b");
    expect(scope.hidden).toEqual(["c"]);
    expect(scope.splitDate).toBe("2023-01-01");
    expect(after.period).toBe("oos");
    expect(after.valueMode).toBe("delta");
    expect(after.columns).toEqual(["Sharpe", "MaxDD"]);
  });

  it("applyComparison drops a baseline whose run is not in the saved list", () => {
    useCompareStore.getState().applyComparison("q", {
      runs: [ref("a")], baselineRunId: "gone", hidden: ["gone"], splitDate: null,
    });
    const scope = getScope(useCompareStore.getState(), "q");
    expect(scope.baselineRunId).toBe(null);
    expect(scope.hidden).toEqual([]);
  });
});

describe("distinctRunColors avoids near-identical hues", () => {
  it("never gives three runs two oranges (slots amber, orange, brown)", () => {
    const amber = SERIES_PALETTE.indexOf("#f59e0b");
    const orange = SERIES_PALETTE.indexOf("#f97316");
    const brown = SERIES_PALETTE.indexOf("#b45309");
    expect(deltaE("#f59e0b", "#f97316")).toBeLessThan(NEAR_COLOR_DELTA);
    const colors = [...distinctRunColors({ a: amber, b: orange, c: brown }, ["a", "b", "c"], SERIES_PALETTE).values()];
    expect(colors[0]).toBe("#f59e0b");
    for (let i = 0; i < colors.length; i++) {
      for (let j = i + 1; j < colors.length; j++) {
        expect(deltaE(colors[i], colors[j])).toBeGreaterThanOrEqual(NEAR_COLOR_DELTA);
      }
    }
  });

  it.each([["series", SERIES_PALETTE], ["colour-blind", CB_SAFE_PALETTE]] as const)(
    "keeps four runs apart in the %s palette, whatever their slots",
    (_name, palette) => {
      for (let start = 0; start < palette.length; start++) {
        const slots = Object.fromEntries([0, 1, 2, 3].map((k) => [`r${k}`, (start + 5 * k) % palette.length]));
        const colors = [...distinctRunColors(slots, Object.keys(slots), palette).values()];
        const min = Math.min(...colors.flatMap((c, i) => colors.slice(i + 1).map((d) => deltaE(c, d))));
        expect(min).toBeGreaterThanOrEqual(NEAR_COLOR_DELTA);
      }
    },
  );

  it("gives any three runs three clearly different colours, whatever their slots", () => {
    for (const palette of [SERIES_PALETTE, CB_SAFE_PALETTE]) {
      const n = palette.length;
      for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) for (let c = 0; c < n; c++) {
        const colors = [...distinctRunColors({ x: a, y: b, z: c }, ["x", "y", "z"], palette).values()];
        expect(deltaE(colors[0], colors[1])).toBeGreaterThanOrEqual(NEAR_COLOR_DELTA);
        expect(deltaE(colors[0], colors[2])).toBeGreaterThanOrEqual(NEAR_COLOR_DELTA);
        expect(deltaE(colors[1], colors[2])).toBeGreaterThanOrEqual(NEAR_COLOR_DELTA);
      }
    }
  });

  it("leaves runs whose colours are already apart on their own slots", () => {
    const colors = distinctRunColors({ a: 0, b: 1, c: 2 }, ["a", "b", "c"], SERIES_PALETTE);
    expect([...colors.values()]).toEqual(SERIES_PALETTE.slice(0, 3));
  });
});
