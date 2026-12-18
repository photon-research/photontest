import { describe, it, expect } from "vitest";
import { accountTrades, isAccountTrade, symbolExtremes, tradeReturns } from "../tradeCharts";
import { resolveWindow } from "../resultPeriod";
import type { StrategyStatsRow } from "../strategyStats";
import type { TradeRecord } from "@/types/run";

const trade = (pnlPct: number | null, extra: Partial<TradeRecord> = {}) => ({
  symbol: "SPY", side: "long", entry_date: 0, exit_date: 1, entry_date_idx: 0, exit_date_idx: 1,
  entry_price: 10, exit_price: 11, pnl: 1, pnl_pct: pnlPct, bars_held: 1, ...extra,
}) as TradeRecord;
const row = (name: string, totalPnl: number) => ({ name, totalPnl, trades: 1 }) as StrategyStatsRow;
const DATES = Array.from({ length: 10 }, (_, i) => `2024-01-${String(i + 1).padStart(2, "0")}`);

describe("accountTrades", () => {
  it("leaves out trades that are not in the account, by each of the three flags", () => {
    expect(isAccountTrade(trade(0.1))).toBe(true);
    expect(isAccountTrade(trade(0.1, { is_tracker: false, tracker: false, account_participating: true }))).toBe(true);
    expect(isAccountTrade(trade(0.1, { is_tracker: true }))).toBe(false);
    expect(isAccountTrade(trade(0.1, { tracker: true }))).toBe(false);
    expect(isAccountTrade(trade(0.1, { account_participating: false }))).toBe(false);
  });

  it("keeps each partial exit by its own exit day", () => {
    const win = resolveWindow({ kind: "custom", start: "2024-01-03", end: "2024-01-06" }, { dates: DATES, curves: { Combined: Array(10).fill(1) } })!;
    const first = trade(0.1, { exit_date: 5, exit_date_idx: 5 }); // Jan 6, the last day of the period
    const second = trade(0.2, { exit_date: 6, exit_date_idx: 6 }); // Jan 7
    const tracker = trade(0.3, { exit_date: 4, exit_date_idx: 4, is_tracker: true });
    expect(accountTrades([first, second, tracker], win)).toEqual([first]);
    expect(accountTrades([first, second, tracker], null)).toEqual([first, second]);
    expect(accountTrades(null, win)).toEqual([]);
  });
});

describe("symbolExtremes", () => {
  it("ranks every symbol, best first, up to 20", () => {
    const rows = [row("B", -5), row("A", 7), ...Array.from({ length: 18 }, (_, i) => row(`S${i}`, 0))];
    const { ranked, shown } = symbolExtremes(rows);
    expect(shown).toHaveLength(20);
    expect(shown[0].name).toBe("A");
    expect(shown[19].name).toBe("B");
    expect(ranked).toEqual(shown);
  });

  it("shows the 10 best and 10 worst of more than 20, and no symbol twice on equal P&L", () => {
    const flat = Array.from({ length: 21 }, (_, i) => row(`S${i}`, 100));
    const names = symbolExtremes(flat).shown.map((r) => r.name);
    expect(new Set(names).size).toBe(20);
    const many = Array.from({ length: 23 }, (_, i) => row(`S${i}`, i)); // S22 best, S0 worst
    const { ranked, shown } = symbolExtremes(many);
    expect(ranked).toHaveLength(23);
    expect(shown.map((r) => r.totalPnl)).toEqual([22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0]);
  });
});

describe("tradeReturns", () => {
  it("summarizes the saved returns and counts trades without one as left out", () => {
    // -10% to 4% in 40 bars is 0.35 percentage points a bar.
    const r = tradeReturns([0.04, -0.1, null, 0, 0.03, -0.02].map((v) => trade(v)));
    expect(r.count).toBe(5);
    expect(r.leftOut).toBe(1);
    expect(r.average).toBeCloseTo(-0.01, 12); // (4 - 10 + 0 + 3 - 2) / 5
    expect(r.median).toBe(0);
    expect(r.best).toBe(0.04);
    expect(r.worst).toBe(-0.1);
    const filled = r.bins.filter((b) => b.count > 0);
    expect(filled.map((b) => [b.count, b.side])).toEqual([[1, "loss"], [1, "loss"], [1, "mixed"], [1, "win"], [1, "win"]]);
    // Centers are percent, converted once: the lowest bar is -10% to -9.65%.
    expect(r.bins[0].center).toBeCloseTo(-9.825, 9);
    expect(r.bins[0].width).toBeCloseTo(0.35, 9);
  });

  it("takes the middle of the two middle trades as the median of an even count", () => {
    expect(tradeReturns([0.01, 0.05, 0.02, 0.1].map((v) => trade(v))).median).toBeCloseTo(0.035, 12);
  });

  it("keeps the bar across zero neutral even when its trades are winners", () => {
    const r = tradeReturns([-0.1, 0.001, 0.04].map((v) => trade(v)));
    expect(r.bins.find((b) => b.count > 0 && b.center > -1 && b.center < 1)!.side).toBe("mixed");
  });

  it("does not paint a bar green that also counts a far loser", () => {
    // 199 winners from 2.00% to 3.98%, one trade at -50% and one at +300%.
    const r = tradeReturns([-0.5, 3, ...Array.from({ length: 199 }, (_, i) => 0.02 + i * 0.0001)].map((v) => trade(v)));
    const last = r.bins[r.bins.length - 1];
    expect(r.bins.reduce((s, b) => s + b.count, 0)).toBe(201);
    expect(r.bins[0].center).toBeGreaterThan(2);
    expect(r.bins[0].side).toBe("mixed");
    expect(r.bins[0].label).toMatch(/^-50\.000% to 2\.0/);
    expect(last.side).toBe("win");
    expect(last.label).toMatch(/ to 300\.000%$/);
  });

  it("keeps the ends of a label in order when an end bar also counts a near outlier", () => {
    const r = tradeReturns([0.00068, ...Array(100).fill(0.00069), ...Array(100).fill(0.00089)].map((v) => trade(v)));
    const [from, to] = r.bins[0].label.split(" to ").map(parseFloat);
    expect(from).toBeCloseTo(0.068, 4);
    expect(from).toBeLessThan(to);
  });

  it("puts trades that all took the same exit in one bar, rounding noise or not", () => {
    const exit = (entry: number) => (entry * 1.05 - entry) / entry;
    expect(exit(10)).not.toBe(exit(7));
    const r = tradeReturns([exit(10), exit(7), exit(3)].map((v) => trade(v)));
    expect(r.bins.filter((b) => b.count > 0).map((b) => [b.count, b.side])).toEqual([[3, "win"]]);
    expect(new Set(r.bins.map((b) => b.label)).size).toBe(40);
  });

  it("shows flat trades as neither won nor lost, and no bars without a return", () => {
    const flat = tradeReturns([0, 0, 0].map((v) => trade(v)));
    expect(flat.bins.filter((b) => b.count > 0).map((b) => [b.count, b.side])).toEqual([[3, "mixed"]]);
    const none = tradeReturns([trade(null), trade(NaN)]);
    expect([none.count, none.leftOut, none.bins.length]).toEqual([0, 2, 0]);
  });
});
