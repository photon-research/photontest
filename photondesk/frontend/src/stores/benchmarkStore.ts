// The benchmark picked after a run: the choice (kept in the browser, one for all
// runs) and the backend's answers, fetched once per run, symbol and window.

import { useEffect, useState } from "react";
import { create } from "zustand";
import { persist } from "zustand/middleware";
import { getRunBenchmark } from "@/api/compare";
import type { RunBenchmark } from "@/types/run";

interface BenchmarkState {
  /** undefined: not chosen (the run's saved benchmark shows); null: none; else a symbol. */
  symbol: string | null | undefined;
  setSymbol: (symbol: string | null | undefined) => void;
}

export const useBenchmarkStore = create<BenchmarkState>()(
  persist(
    (set) => ({
      symbol: undefined,
      setSymbol: (symbol) => set({ symbol }),
    }),
    { name: "photondesk-benchmark" },
  ),
);

const cache = new Map<string, Promise<RunBenchmark>>();

function fetchBenchmark(key: string, runId: string, symbol: string, request: { start: string; end: string } | null) {
  let p = cache.get(key);
  if (!p) {
    p = getRunBenchmark(runId, symbol, request);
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
): BenchmarkAnswer {
  const key = runId && symbol ? [runId, symbol, request?.start, request?.end].join("|") : null;
  const [state, setState] = useState<{ key: string | null; value: BenchmarkAnswer }>({ key: null, value: IDLE });
  useEffect(() => {
    if (!key || !runId || !symbol) return;
    let cancelled = false;
    setState({ key, value: LOADING });
    fetchBenchmark(key, runId, symbol, request).then(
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
