import { describe, it, expect } from "vitest";
import type { RunSummary, RunResult } from "../run";

describe("run types", () => {
  it("RunSummary has required fields", () => {
    const summary: RunSummary = {
      id: "r001",
      session_id: "s001",
      run_number: 1,
      status: "completed",
      sharpe: 1.42,
      error_message: null,
      created_at: "2026-01-01T00:00:00Z",
      duration_ms: 1500,
      warning_count: 0,
    };
    expect(summary.run_number).toBe(1);
    expect(summary.sharpe).toBe(1.42);
  });

  it("RunResult has metrics and equity data", () => {
    const result: RunResult = {
      id: "r001",
      session_id: "s001",
      run_number: 1,
      status: "completed",
      error_message: null,
      metrics: { Sharpe: 1.42, CAGR: 0.12, MaxDD: -0.08 },
      equity_series: {
        dates: ["2020-01-01"],
        curves: { Combined: [100000] },
        drawdowns: { Combined: [0] },
      },
      trades: [],
      duration_ms: 1500,
      created_at: "2026-01-01T00:00:00Z",
      logs: [],
    };
    expect(result.metrics?.Sharpe).toBe(1.42);
    expect(result.equity_series?.dates).toHaveLength(1);
  });

  it("RunResult allows null optional fields", () => {
    const result: RunResult = {
      id: "r001",
      session_id: "s001",
      run_number: 1,
      status: "pending",
      error_message: null,
      metrics: null,
      equity_series: null,
      trades: null,
      duration_ms: null,
      created_at: "2026-01-01T00:00:00Z",
      logs: null,
    };
    expect(result.metrics).toBeNull();
    expect(result.trades).toBeNull();
  });
});
