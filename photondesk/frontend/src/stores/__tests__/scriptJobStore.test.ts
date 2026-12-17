import { describe, it, expect, vi, beforeEach } from "vitest";

const api = vi.hoisted(() => ({
  listScriptNumbers: vi.fn(),
  listSessionSweeps: vi.fn(),
  getScriptJob: vi.fn(),
  startScriptSweep: vi.fn(),
  startAloneRuns: vi.fn(),
}));
vi.mock("@/api/scriptSweeps", () => api);

import { useScriptJobStore } from "../scriptJobStore";

beforeEach(() => {
  useScriptJobStore.setState({ numbers: {}, numbersError: {}, jobs: {}, details: {}, progress: {} });
});

describe("scriptJobStore", () => {
  it("keeps only script and alone jobs of a session", async () => {
    api.listSessionSweeps.mockResolvedValue([{ id: "a", kind: "script" }, { id: "b", kind: null }, { id: "c", kind: "alone" }]);
    await useScriptJobStore.getState().loadJobs("s1");
    expect(useScriptJobStore.getState().jobs.s1.map((j) => j.id)).toEqual(["a", "c"]);
  });

  it("counts progress events per job and ignores others", () => {
    const { applyEvent } = useScriptJobStore.getState();
    applyEvent({ type: "sweep_started", sweep_id: "x", total_runs: 3 });
    applyEvent({ type: "run_completed", sweep_id: "x" });
    applyEvent({ type: "run_failed", sweep_id: "x" });
    applyEvent({ type: "keepalive", sweep_id: "x" });
    expect(useScriptJobStore.getState().progress.x).toEqual({ total: 3, done: 1, failed: 1 });
  });

  it("records a numbers error instead of throwing", async () => {
    api.listScriptNumbers.mockRejectedValue(new Error("400: bad script"));
    await useScriptJobStore.getState().loadNumbers("s1");
    expect(useScriptJobStore.getState().numbersError.s1).toBe("400: bad script");
  });

  it("forwards engine options when starting an Alone job", async () => {
    api.startAloneRuns.mockResolvedValue({ id: "a1" });
    api.listSessionSweeps.mockResolvedValue([]);
    await useScriptJobStore.getState().startAlone("s1", "r1", { core: "rust" });
    expect(api.startAloneRuns).toHaveBeenCalledWith("s1", "r1", { core: "rust" });
  });
});
