import { describe, expect, it } from "vitest";
import { savedBenchmark, shownRun } from "../shownRun";
import type { RunBenchmark, RunResult } from "@/types/run";

const RUN = {
  id: "r1", session_id: "s1", run_number: 1, status: "completed", error_message: null,
  metrics: { CAGR: 0.1, InformationRatio: 0.4, Alpha: 0.02, Beta: 0.8, TreynorRatio: 0.3 },
  benchmark_metrics: { status: "available", benchmark_id: "x", benchmark_label: "Benchmark: QQQ", benchmark: { CAGR: 0.2 } },
  equity_series: {
    dates: ["2024-01-02", "2024-01-03"],
    curves: { Combined: [100, 110], "Benchmark: QQQ": [100, 120], BENCHMARK_old: [100, 90] },
    drawdowns: { Combined: [0, 0], "benchmark: qqq": [0, 0] },
  },
  trades: [], duration_ms: 1, created_at: "", logs: [],
  receipt: { id: "keep" },
  rts: { kind: "rts_test", tables: {}, files: [], warnings: [], metric_states: { Alpha: { status: "unavailable" }, ProfitFactor: { status: "positive_infinity" } } },
} as unknown as RunResult;

const PICKED: RunBenchmark = {
  run_id: "r1", symbol: "SPY", source: "the run's data file", equity: [null, 105],
  benchmark_metrics: { status: "available", benchmark_id: "SPY", benchmark_label: "Benchmark: SPY", benchmark: {} },
};

describe("shownRun", () => {
  it("is the very same run when nothing was chosen", () => {
    expect(shownRun(RUN, undefined, PICKED)).toBe(RUN);
  });

  it("replaces every saved benchmark and leaves out what was measured against it", () => {
    const before = JSON.stringify(RUN);
    const shown = shownRun(RUN, "SPY", PICKED);
    expect(shown.equity_series?.curves).toEqual({ Combined: [100, 110], "Benchmark: SPY": [null, 105] });
    expect(shown.equity_series?.drawdowns).toEqual({ Combined: [0, 0] });
    expect(shown.metrics).toEqual({ CAGR: 0.1 });
    expect(shown.rts?.metric_states).toEqual({ ProfitFactor: { status: "positive_infinity" } });
    expect(shown.benchmark_metrics).toBeNull();
    expect(shown.receipt).toBe(RUN.receipt);
    expect(JSON.stringify(RUN)).toBe(before);
  });

  it("shows no benchmark for None, while one loads, and when it has no curve", () => {
    for (const shown of [shownRun(RUN, null, PICKED), shownRun(RUN, "SPY", null), shownRun(RUN, "SPY", { ...PICKED, equity: null })]) {
      expect(Object.keys(shown.equity_series!.curves)).toEqual(["Combined"]);
    }
  });

  it("keeps a run without a benchmark as it is until there is a curve", () => {
    const plain = { ...RUN, benchmark_metrics: null, equity_series: { dates: ["2024-01-02"], curves: { Combined: [100] } } } as RunResult;
    expect(savedBenchmark(plain)).toBeNull();
    expect(shownRun(plain, null, null)).toBe(plain);
    expect(shownRun(plain, "SPY", null)).toBe(plain);
    expect(Object.keys(shownRun(plain, "SPY", PICKED).equity_series!.curves)).toEqual(["Combined", "Benchmark: SPY"]);
  });

  it("names the saved benchmark", () => {
    expect(savedBenchmark(RUN)).toBe("QQQ");
    expect(savedBenchmark({ ...RUN, equity_series: { dates: [], curves: { Combined: [], Benchmark: [] } } })).toBe("");
  });
});
