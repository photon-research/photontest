import { beforeEach, describe, expect, it, vi } from "vitest";
import { act, renderHook, waitFor } from "@testing-library/react";
import type { RunBenchmark } from "@/types/run";

const getRunBenchmark = vi.fn();
vi.mock("@/api/compare", () => ({ getRunBenchmark: (...args: unknown[]) => getRunBenchmark(...args) }));

import { clearBenchmarks, useBenchmarkStore, useRunBenchmark } from "../benchmarkStore";

const answer = (symbol: string, status: "available" | "unavailable" = "available"): RunBenchmark => ({
  run_id: "r1", symbol, source: null, equity: null,
  benchmark_metrics: { status, benchmark_id: symbol, benchmark_label: `Benchmark: ${symbol}` },
});

beforeEach(() => {
  clearBenchmarks();
  getRunBenchmark.mockReset();
});

describe("benchmark choice", () => {
  it("is kept in the browser, and none is not the same as not chosen", () => {
    expect(useBenchmarkStore.getState().choices.s1).toBeUndefined();
    const stored = () => JSON.parse(localStorage.getItem("photondesk-benchmark")!).state;
    useBenchmarkStore.getState().setSymbol("s1", "SPY");
    expect(stored()).toEqual({ choices: { s1: "SPY" } });
    useBenchmarkStore.getState().setSymbol("s1", null);
    useBenchmarkStore.getState().setSymbol("s2", "QQQ");
    expect(stored()).toEqual({ choices: { s1: null, s2: "QQQ" } });
    useBenchmarkStore.getState().setSymbol("s1", undefined);
    expect(stored()).toEqual({ choices: { s2: "QQQ" } });
  });
});

describe("useRunBenchmark", () => {
  const WINDOW = { start: "2024-01-01", end: "2024-12-31" };

  it("asks for nothing without a symbol", () => {
    const { result } = renderHook(() => useRunBenchmark("r1", null, null));
    expect(result.current).toEqual({ answer: null, loading: false, error: null });
    expect(getRunBenchmark).not.toHaveBeenCalled();
  });

  it("fetches each run, symbol and window once", async () => {
    getRunBenchmark.mockImplementation(async (_r: string, s: string) => answer(s));
    const first = renderHook(() => useRunBenchmark("r1", "SPY", null));
    expect(first.result.current.loading).toBe(true);
    await waitFor(() => expect(first.result.current.answer?.symbol).toBe("SPY"));
    const again = renderHook(() => useRunBenchmark("r1", "SPY", null));
    await waitFor(() => expect(again.result.current.answer?.symbol).toBe("SPY"));
    expect(getRunBenchmark).toHaveBeenCalledTimes(1);
    const part = renderHook(() => useRunBenchmark("r1", "SPY", WINDOW));
    await waitFor(() => expect(part.result.current.answer).not.toBeNull());
    expect(getRunBenchmark).toHaveBeenLastCalledWith("r1", "SPY", WINDOW, false);
  });

  it("never shows a late answer for an older choice", async () => {
    const done: Record<string, (a: RunBenchmark) => void> = {};
    getRunBenchmark.mockImplementation((_r: string, s: string) => new Promise((resolve) => { done[s] = resolve; }));
    const seen: (string | undefined)[] = [];
    const { result, rerender } = renderHook(({ s }) => {
      const r = useRunBenchmark("r1", s, null);
      seen.push(r.answer?.symbol);
      return r;
    }, { initialProps: { s: "SPY" } });
    rerender({ s: "QQQ" });
    done.SPY(answer("SPY"));
    await Promise.resolve();
    expect(result.current.loading).toBe(true);
    done.QQQ(answer("QQQ"));
    await waitFor(() => expect(result.current.answer?.symbol).toBe("QQQ"));
    expect(seen).not.toContain("SPY");
  });

  it("keeps each run's own answer", async () => {
    const done: Record<string, (a: RunBenchmark) => void> = {};
    getRunBenchmark.mockImplementation((run: string) => new Promise((resolve) => { done[run] = resolve; }));
    const { result, rerender } = renderHook(({ run }) => useRunBenchmark(run, "SPY", null), { initialProps: { run: "r1" } });
    rerender({ run: "r2" });
    done.r2({ ...answer("SPY"), run_id: "r2" });
    await waitFor(() => expect(result.current.answer?.run_id).toBe("r2"));
    await act(async () => { done.r1(answer("SPY")); });
    expect(result.current.answer?.run_id).toBe("r2");
    rerender({ run: "r1" });
    await waitFor(() => expect(result.current.answer?.run_id).toBe("r1"));
  });

  it("asks again after an error or an answer without numbers", async () => {
    getRunBenchmark.mockRejectedValueOnce(new Error("offline"));
    const a = renderHook(() => useRunBenchmark("r1", "SPY", null));
    await waitFor(() => expect(a.result.current).toEqual({ answer: null, loading: false, error: "offline" }));
    getRunBenchmark.mockResolvedValueOnce(answer("SPY", "unavailable"));
    const b = renderHook(() => useRunBenchmark("r1", "SPY", null));
    await waitFor(() => expect(b.result.current.answer?.benchmark_metrics.status).toBe("unavailable"));
    getRunBenchmark.mockResolvedValueOnce(answer("SPY"));
    const c = renderHook(() => useRunBenchmark("r1", "SPY", null));
    await waitFor(() => expect(c.result.current.answer?.benchmark_metrics.status).toBe("available"));
    expect(getRunBenchmark).toHaveBeenCalledTimes(3);
  });
});
