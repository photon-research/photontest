import { describe, it, expect, beforeEach, vi } from "vitest";
import { useSweepStore } from "../sweepStore";
import { listSweeps } from "@/api/sweeps";

vi.mock("@/api/sweeps", () => ({
  createSweep: vi.fn().mockResolvedValue({
    id: "sw1", session_id: "s1", status: "pending",
    sweep_spec: {}, total_runs: 6, completed_runs: 0, failed_runs: 0,
    best_run_id: null, created_at: "", updated_at: "",
  }),
  getSweepDetail: vi.fn().mockResolvedValue({
    sweep: {
      id: "sw1", session_id: "s1", status: "completed",
      sweep_spec: {}, total_runs: 6, completed_runs: 6, failed_runs: 0,
      best_run_id: "r1", created_at: "", updated_at: "",
    },
    runs: [
      { run_id: "r1", run_number: 1, status: "completed", params: { x: 1 }, metrics: { Sharpe: 1.5 }, duration_ms: 100 },
    ],
  }),
  cancelSweep: vi.fn().mockResolvedValue({
    id: "sw1", session_id: "s1", status: "cancelled",
    sweep_spec: {}, total_runs: 6, completed_runs: 3, failed_runs: 0,
    best_run_id: null, created_at: "", updated_at: "",
  }),
  listSweeps: vi.fn().mockResolvedValue([
    { id: "sw1", session_id: "s1", status: "completed", total_runs: 6, completed_runs: 6, failed_runs: 0, created_at: "", updated_at: "" },
  ]),
}));

beforeEach(() => {
  useSweepStore.setState({ activeSweeps: {}, sweepDetails: {} });
});

describe("useSweepStore", () => {
  it("createSweep stores result in activeSweeps", async () => {
    await useSweepStore.getState().createSweep("s1", { params: [{ path: "x", values: [1, 2, 3] }] });
    const active = useSweepStore.getState().activeSweeps["s1"];
    expect(active).toBeDefined();
    expect(active.id).toBe("sw1");
    expect(active.status).toBe("pending");
  });

  it("fetchSweepDetail stores result in sweepDetails", async () => {
    await useSweepStore.getState().fetchSweepDetail("s1", "sw1");
    const detail = useSweepStore.getState().sweepDetails["sw1"];
    expect(detail).toBeDefined();
    expect(detail.sweep.status).toBe("completed");
    expect(detail.runs).toHaveLength(1);
  });

  it("cancelSweep updates activeSweep status", async () => {
    useSweepStore.setState({
      activeSweeps: { s1: { id: "sw1", session_id: "s1", status: "running", total_runs: 6, completed_runs: 3, failed_runs: 0, created_at: "", updated_at: "" } },
    });
    await useSweepStore.getState().cancelSweep("s1", "sw1");
    const active = useSweepStore.getState().activeSweeps["s1"];
    expect(active.status).toBe("cancelled");
  });

  it("applySweepEvent counts runs and sets the terminal status", () => {
    useSweepStore.setState({
      activeSweeps: { s1: { id: "sw1", session_id: "s1", status: "pending", total_runs: 6, completed_runs: 0, failed_runs: 0, created_at: "", updated_at: "" } },
    });
    const apply = useSweepStore.getState().applySweepEvent;
    apply("s1", { type: "sweep_started", sweep_id: "sw1", total_runs: 3 });
    apply("s1", { type: "run_completed", sweep_id: "sw1" });
    apply("s1", { type: "run_completed", sweep_id: "sw1" });
    apply("s1", { type: "run_failed", sweep_id: "sw1" });
    apply("s1", { type: "run_completed", sweep_id: "other" });
    let active = useSweepStore.getState().activeSweeps["s1"];
    expect(active).toMatchObject({ status: "running", total_runs: 3, completed_runs: 2, failed_runs: 1 });
    apply("s1", { type: "sweep_completed", sweep_id: "sw1", status: "partial" });
    active = useSweepStore.getState().activeSweeps["s1"];
    expect(active.status).toBe("partial");
  });

  it("refreshSweep re-reads the active sweep", async () => {
    useSweepStore.setState({
      activeSweeps: { s1: { id: "sw1", session_id: "s1", status: "running", total_runs: 6, completed_runs: 2, failed_runs: 0, created_at: "", updated_at: "" } },
    });
    await useSweepStore.getState().refreshSweep("s1", "sw1");
    expect(useSweepStore.getState().activeSweeps["s1"]).toMatchObject({ status: "completed", completed_runs: 6 });
  });

  it("does not let a delayed refresh regress a terminal event or run counts", async () => {
    let resolveSnapshot!: (sweeps: Awaited<ReturnType<typeof listSweeps>>) => void;
    vi.mocked(listSweeps).mockImplementationOnce(() => new Promise((resolve) => { resolveSnapshot = resolve; }));
    useSweepStore.setState({
      activeSweeps: { s1: { id: "sw1", session_id: "s1", status: "running", total_runs: 3, completed_runs: 0, failed_runs: 0, created_at: "", updated_at: "" } },
    });

    const refresh = useSweepStore.getState().refreshSweep("s1", "sw1");
    useSweepStore.getState().applySweepEvent("s1", { type: "run_completed", sweep_id: "sw1" });
    useSweepStore.getState().applySweepEvent("s1", { type: "run_failed", sweep_id: "sw1" });
    useSweepStore.getState().applySweepEvent("s1", { type: "sweep_completed", sweep_id: "sw1", status: "partial" });
    resolveSnapshot([{ id: "sw1", session_id: "s1", status: "running", total_runs: 3, completed_runs: 0, failed_runs: 0, created_at: "", updated_at: "" }]);
    await refresh;

    expect(useSweepStore.getState().activeSweeps["s1"]).toMatchObject({
      status: "partial", completed_runs: 1, failed_runs: 1,
    });
  });

  it("does not let a delayed pending snapshot hide a running sweep", async () => {
    let resolveSnapshot!: (sweeps: Awaited<ReturnType<typeof listSweeps>>) => void;
    vi.mocked(listSweeps).mockImplementationOnce(() => new Promise((resolve) => { resolveSnapshot = resolve; }));
    useSweepStore.setState({
      activeSweeps: { s1: { id: "sw1", session_id: "s1", status: "pending", total_runs: 3, completed_runs: 0, failed_runs: 0, created_at: "", updated_at: "" } },
    });

    const refresh = useSweepStore.getState().refreshSweep("s1", "sw1");
    useSweepStore.getState().applySweepEvent("s1", { type: "sweep_started", sweep_id: "sw1" });
    resolveSnapshot([{ id: "sw1", session_id: "s1", status: "pending", total_runs: 3, completed_runs: 0, failed_runs: 0, created_at: "", updated_at: "" }]);
    await refresh;

    expect(useSweepStore.getState().activeSweeps["s1"].status).toBe("running");
  });
});
