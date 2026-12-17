import { describe, it, expect } from "vitest";
import { computeStrategyStats, type StrategyStatsRow } from "../strategyStats";
import type { TradeRecord } from "@/types/run";

const TRADES: TradeRecord[] = [
  { symbol: "SPY", strategy_name: "Alpha", side: "long", entry_date: "2020-01-02", exit_date: "2020-01-10", entry_price: 100, exit_price: 110, pnl: 1000, pnl_pct: 0.10, bars_held: 6 },
  { symbol: "QQQ", strategy_name: "Alpha", side: "long", entry_date: "2020-01-05", exit_date: "2020-01-15", entry_price: 200, exit_price: 190, pnl: -500, pnl_pct: -0.05, bars_held: 8 },
  { symbol: "IWM", strategy_name: "Beta", side: "short", entry_date: "2020-01-03", exit_date: "2020-01-12", entry_price: 150, exit_price: 140, pnl: 750, pnl_pct: 0.067, bars_held: 7 },
];

describe("computeStrategyStats", () => {
  it("groups trades by strategy and computes stats", () => {
    const result = computeStrategyStats(TRADES);
    expect(result).toHaveLength(2);

    const alpha = result.find((r) => r.name === "Alpha")!;
    expect(alpha.trades).toBe(2);
    expect(alpha.winRate).toBeCloseTo(50, 0);
    expect(alpha.totalPnl).toBeCloseTo(500, 0);
    expect(alpha.avgPnlPct).toBeCloseTo(0.025, 4);
    expect(alpha.avgBarsHeld).toBeCloseTo(7, 0);

    const beta = result.find((r) => r.name === "Beta")!;
    expect(beta.trades).toBe(1);
    expect(beta.winRate).toBeCloseTo(100, 0);
  });

  it("returns empty array for no trades", () => {
    expect(computeStrategyStats([])).toEqual([]);
  });

  it("handles trades without strategy_name", () => {
    const trades: TradeRecord[] = [
      { symbol: "SPY", side: "long", entry_date: "2020-01-02", exit_date: "2020-01-10", entry_price: 100, exit_price: 110, pnl: 1000, pnl_pct: 0.10, bars_held: 6 },
    ];
    const result = computeStrategyStats(trades);
    expect(result).toHaveLength(1);
    expect(result[0].name).toBe("Portfolio");
  });

  it("computes profit factor correctly", () => {
    const result = computeStrategyStats(TRADES);
    const alpha = result.find((r) => r.name === "Alpha")!;
    // Gross profit = 1000, gross loss = 500
    expect(alpha.profitFactor).toBeCloseTo(2.0, 2);
  });

  // X13: the same aggregation, but grouped by symbol — used to give a
  // single-strategy run a useful per-symbol breakdown instead of a dead-end.
  it("groups by symbol when given the 'symbol' key", () => {
    const result = computeStrategyStats(TRADES, "symbol");
    const names = result.map((r) => r.name).sort();
    expect(names).toEqual(["IWM", "QQQ", "SPY"]);

    const spy = result.find((r) => r.name === "SPY")!;
    expect(spy.trades).toBe(1);
    expect(spy.totalPnl).toBeCloseTo(1000, 0);
  });

  it("defaults the group key to strategy_name", () => {
    // Same as the default-call result.
    expect(computeStrategyStats(TRADES, "strategy_name")).toEqual(
      computeStrategyStats(TRADES),
    );
  });

  // Regression (P0-4): real multi-strategy runs are produced by the photontest
  // adapter, which tags each trade's owning strategy under `strategy` (NOT
  // `strategy_name`). The PhotonDesk backend normalizes `strategy` -> `strategy_name`
  // before storing, so the typed TradeRecord.strategy_name the frontend reads is
  // populated. This test feeds the REAL trade shape (only `strategy`) through the
  // same normalization the backend applies, then asserts the breakdown groups into
  // N>1 strategies instead of collapsing to a single "Portfolio".
  it("groups real engine trades (strategy, no strategy_name) into N>1 strategies after normalization", () => {
    // Raw engine trade shape: `strategy` set, `strategy_name` absent.
    const rawEngineTrades = [
      { symbol: "AAA", strategy: "AlphaCross", side: "long", entry_date: 5, exit_date: 12, entry_price: 100, exit_price: 110, pnl: 1000, pnl_pct: 0.10, bars_held: 7 },
      { symbol: "BBB", strategy: "BetaCross", side: "long", entry_date: 8, exit_date: 20, entry_price: 50, exit_price: 47, pnl: -300, pnl_pct: -0.06, bars_held: 12 },
    ];

    // Mirror the backend's single source of truth: strategy_name = strategy_name ?? strategy.
    const normalized: TradeRecord[] = rawEngineTrades.map((t) => ({
      ...t,
      strategy_name: t.strategy,
    }));

    const result = computeStrategyStats(normalized);

    const names = result.map((r) => r.name).sort();
    expect(names).toEqual(["AlphaCross", "BetaCross"]);
    // Must NOT collapse to the single-strategy "Portfolio" bucket.
    expect(names).not.toContain("Portfolio");
  });
});
