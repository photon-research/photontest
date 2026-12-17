import { describe, it, expect, vi, beforeEach } from "vitest";
vi.mock("@/api/optimize");
import * as api from "@/api/optimize";
import { useOptimizeStore } from "@/stores/optimizeStore";

describe("optimizeStore", () => {
  beforeEach(() => useOptimizeStore.setState({ active: {}, details: {} }));
  it("createOptimization stores the returned optimization", async () => {
    (api.createOptimization as any).mockResolvedValue({ id: "o1", status: "running" });
    const o = await useOptimizeStore.getState().createOptimization("s1", { params: [], objective: "sharpe" });
    expect(o.id).toBe("o1");
    expect(useOptimizeStore.getState().active["s1"].id).toBe("o1");
  });

  it("createWalkForwardOptimization stores the returned optimization", async () => {
    (api.createWalkForwardOptimization as any).mockResolvedValue({ id: "w1", status: "pending" });
    const out = await useOptimizeStore.getState().createWalkForwardOptimization("s1", {
      params: [], objective: "sharpe", direction: "max", method: "grid",
      n_windows: 3, anchored: true, warmup_bars: 60,
    });
    expect(out.id).toBe("w1");
    expect(useOptimizeStore.getState().active.s1.id).toBe("w1");
  });
  it("updateProgress merges trial progress for the active optimization", () => {
    useOptimizeStore.setState({ active: { s1: { id: "o1", status: "running", completed_trials: 0 } as any }, details: {} });
    useOptimizeStore.getState().updateProgress("s1", "o1", { completed_trials: 3 });
    expect(useOptimizeStore.getState().active["s1"].completed_trials).toBe(3);
  });

  it("resume stores the returned pending optimization", async () => {
    (api.resumeOptimization as any).mockResolvedValue({ id: "o1", status: "pending" });
    await useOptimizeStore.getState().resume("s1", "o1");
    expect(useOptimizeStore.getState().active.s1.status).toBe("pending");
    expect(useOptimizeStore.getState().details.o1.status).toBe("pending");
  });
});
