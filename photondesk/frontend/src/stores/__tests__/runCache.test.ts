import { describe, it, expect, vi, beforeEach } from "vitest";

// Mock the network getRun the cache wraps.
const getRun = vi.fn();
vi.mock("@/api/runs", () => ({
  getRun: (...args: unknown[]) => getRun(...(args as [])),
}));

const patchRunLabel = vi.fn();
vi.mock("@/api/compare", () => ({ patchRunLabel: (...args: unknown[]) => patchRunLabel(...args) }));

import {
  getRunCached,
  invalidateRun,
  invalidateSessionRunCache,
  saveRunNotes,
  _clearRunCache,
} from "../runCache";
import type { RunResult } from "@/types/run";

function completedRun(id: string): RunResult {
  return {
    id,
    session_id: "s1",
    run_number: 1,
    status: "completed",
    error_message: null,
    metrics: { Sharpe: 1 },
    equity_series: { dates: [], curves: {}, drawdowns: {} },
    trades: [],
    logs: [],
    duration_ms: 10,
    created_at: "2020-01-01T00:00:00Z",
  } as unknown as RunResult;
}

describe("runCache", () => {
  beforeEach(() => {
    _clearRunCache();
    getRun.mockReset();
  });

  it("calls the network getRun once for the same runId, serving the second read from cache", async () => {
    getRun.mockResolvedValue(completedRun("r1"));

    const first = await getRunCached("s1", "r1");
    const second = await getRunCached("s1", "r1");

    expect(getRun).toHaveBeenCalledTimes(1);
    expect(first.id).toBe("r1");
    expect(second).toBe(first); // same memoized object
  });

  it("dedupes concurrent in-flight reads of the same runId into one fetch", async () => {
    getRun.mockResolvedValue(completedRun("r1"));

    const [a, b] = await Promise.all([
      getRunCached("s1", "r1"),
      getRunCached("s1", "r1"),
    ]);

    expect(getRun).toHaveBeenCalledTimes(1);
    expect(a).toBe(b);
  });

  it("fetches separate runIds independently", async () => {
    getRun.mockImplementation((_s: string, id: string) =>
      Promise.resolve(completedRun(id)),
    );

    await getRunCached("s1", "r1");
    await getRunCached("s1", "r2");
    await getRunCached("s1", "r1"); // cached

    expect(getRun).toHaveBeenCalledTimes(2);
  });

  it("does NOT cache non-terminal (pending/running) results — refetches next time", async () => {
    const pending = { ...completedRun("r1"), status: "running" } as RunResult;
    getRun.mockResolvedValueOnce(pending).mockResolvedValueOnce(completedRun("r1"));

    const first = await getRunCached("s1", "r1");
    expect(first.status).toBe("running");
    const second = await getRunCached("s1", "r1");

    // Not cached while running, so a second fetch happens and returns the final.
    expect(getRun).toHaveBeenCalledTimes(2);
    expect(second.status).toBe("completed");
  });

  // L10: a run is never `partial` (that's a SWEEP status); the genuine terminal
  // run statuses are completed / failed / cancelled / orphaned. All terminal
  // results are immutable, so they must be cached (served once, never refetched).
  it("caches failed, cancelled, and orphaned terminal runs", async () => {
    const status: Record<string, RunResult["status"]> = {
      rf: "failed",
      rc: "cancelled",
      ro: "orphaned",
    };
    getRun.mockImplementation((_s: string, id: string) =>
      Promise.resolve({ ...completedRun(id), status: status[id] } as RunResult),
    );

    await getRunCached("s1", "rf");
    await getRunCached("s1", "rf"); // cached
    await getRunCached("s1", "rc");
    await getRunCached("s1", "rc"); // cached
    await getRunCached("s1", "ro");
    await getRunCached("s1", "ro"); // cached

    expect(getRun).toHaveBeenCalledTimes(3);
  });

  it("invalidateRun forces a refetch for that runId only", async () => {
    getRun.mockImplementation((_s: string, id: string) =>
      Promise.resolve(completedRun(id)),
    );

    await getRunCached("s1", "r1");
    await getRunCached("s1", "r2");
    invalidateRun("r1");

    await getRunCached("s1", "r1"); // refetch (invalidated)
    await getRunCached("s1", "r2"); // still cached

    expect(getRun).toHaveBeenCalledTimes(3); // r1 x2, r2 x1
  });

  it("does not let an in-flight result repopulate the cache after invalidation", async () => {
    let resolveOld!: (value: RunResult) => void;
    const oldRequest = new Promise<RunResult>((resolve) => {
      resolveOld = resolve;
    });
    const fresh = { ...completedRun("r1"), run_number: 2 } as RunResult;
    getRun.mockReturnValueOnce(oldRequest).mockResolvedValueOnce(fresh);

    const stalePromise = getRunCached("s1", "r1");
    invalidateRun("r1");
    const freshResult = await getRunCached("s1", "r1");
    resolveOld(completedRun("r1"));
    await stalePromise;

    expect(await getRunCached("s1", "r1")).toBe(freshResult);
    expect(freshResult.run_number).toBe(2);
  });

  it("ignores a stale in-flight result after session invalidation", async () => {
    let resolveOld!: (value: RunResult) => void;
    const oldRequest = new Promise<RunResult>((resolve) => { resolveOld = resolve; });
    const fresh = { ...completedRun("r1"), run_number: 3 } as RunResult;
    getRun.mockReturnValueOnce(oldRequest).mockResolvedValueOnce(fresh);

    const stalePromise = getRunCached("s1", "r1");
    invalidateSessionRunCache("s1");
    const freshResult = await getRunCached("s1", "r1");
    resolveOld(completedRun("r1"));
    await stalePromise;

    expect(await getRunCached("s1", "r1")).toBe(freshResult);
    expect(freshResult.run_number).toBe(3);
  });

  it("invalidateSessionRunCache drops all of a session's cached runs", async () => {
    getRun.mockImplementation((_s: string, id: string) =>
      Promise.resolve(completedRun(id)),
    );

    await getRunCached("s1", "r1");
    await getRunCached("s1", "r2");
    invalidateSessionRunCache("s1");

    await getRunCached("s1", "r1"); // refetch
    await getRunCached("s1", "r2"); // refetch

    expect(getRun).toHaveBeenCalledTimes(4);
  });

  it("a saved note shows in the cached run, its label kept; a failed save changes nothing", async () => {
    getRun.mockResolvedValue({ ...completedRun("r1"), label: "before stops", notes: "old" });
    await getRunCached("s1", "r1");

    patchRunLabel.mockRejectedValueOnce(new Error("offline"));
    await expect(saveRunNotes("r1", "new")).rejects.toThrow("offline");
    expect((await getRunCached("s1", "r1")).notes).toBe("old");

    patchRunLabel.mockResolvedValueOnce({ id: "r1", label: "before stops", notes: "new" });
    await saveRunNotes("r1", "new");
    expect(await getRunCached("s1", "r1")).toMatchObject({ notes: "new", label: "before stops" });
    expect(getRun).toHaveBeenCalledTimes(1);
  });
});
