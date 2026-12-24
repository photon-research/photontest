// The benchmark picked after a run: the choice (kept in the browser, one for each
// script) and the backend's answers, fetched once per run, symbol and window.

import { useEffect, useState } from "react";
import { create } from "zustand";
import { persist } from "zustand/middleware";
import { getRunBenchmark } from "@/api/compare";
import type { RunBenchmark } from "@/types/run";

interface BenchmarkState {
  /** By portfolio. Missing: not chosen (see useShownRun for what shows then); null: none; else a symbol. */
  choices: Record<string, string | null | undefined>;
  setSymbol: (sessionId: string, symbol: string | null | undefined) => void;
}

export const useBenchmarkStore = create<BenchmarkState>()(
  persist(
    (set) => ({
      choices: {},
      setSymbol: (sessionId, symbol) => set((s) => ({ choices: { ...s.choices, [sessionId]: symbol } })),
    }),
    { name: "photondesk-benchmark" },
  ),
);

const cache = new Map<string, Promise<RunBenchmark>>();

function fetchBenchmark(key: string, runId: string, symbol: string, request: { start: string; end: string } | null, ownData: boolean) {
  let p = cache.get(key);
  if (!p) {
    p = getRunBenchmark(runId, symbol, request, ownData);
    cache.set(key, p);
    // Prices may be added later: only answers with numbers are kept.
    p.then(
      (answer) => { if (answer.benchmark_metrics.status !== "available") cache.delete(key); },
      () => cache.delete(key),
    );
  }
  return p;
}

/** Test hook: forget every answer. */
export function clearBenchmarks(): void {
  cache.clear();
}

export interface BenchmarkAnswer {
  answer: RunBenchmark | null;
  loading: boolean;
  error: string | null;
}

const IDLE: BenchmarkAnswer = { answer: null, loading: false, error: null };
const LOADING: BenchmarkAnswer = { answer: null, loading: true, error: null };

/** `symbol` over the run (request null) or a window of it; nothing without a run and a symbol. */
export function useRunBenchmark(
  runId: string | null | undefined,
  symbol: string | null | undefined,
  request: { start: string; end: string } | null,
  ownData = false,
): BenchmarkAnswer {
  const key = runId && symbol ? [runId, symbol, ownData, request?.start, request?.end].join("|") : null;
  const [state, setState] = useState<{ key: string | null; value: BenchmarkAnswer }>({ key: null, value: IDLE });
  useEffect(() => {
    if (!key || !runId || !symbol) return;
    let cancelled = false;
    setState({ key, value: LOADING });
    fetchBenchmark(key, runId, symbol, request, ownData).then(
      (answer) => { if (!cancelled) setState({ key, value: { answer, loading: false, error: null } }); },
      (e: unknown) => {
        if (!cancelled) setState({ key, value: { answer: null, loading: false, error: e instanceof Error ? e.message : String(e) } });
      },
    );
    return () => { cancelled = true; };
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!key) return IDLE;
  return state.key === key ? state.value : LOADING;
}
