import { describe, it, expect } from "vitest";
import { dailyCloses, rollingCorrelation, rollingEquityStats, rollingTradeStats, shiftMonths, tradePct, windowAnchors } from "../rolling";
import { steps } from "../returns";
import type { TradeRecord } from "@/types/run";

const days = (start: string, n: number) =>
  Array.from({ length: n }, (_, i) => new Date(Date.parse(start) + i * 86_400_000).toISOString().slice(0, 10));

describe("rolling", () => {
  it("keeps the last bar of each day", () => {
    expect(dailyCloses(["2024-01-01T10:00", "2024-01-01T11:00", "2024-01-02T10:00"], [1, 2, 3])).toEqual({
      days: ["2024-01-01", "2024-01-02"], values: [2, 3],
    });
  });

  it("groups intraday bars by the saved session labels, not the calendar date", () => {
    // An evening session: its first bar is dated the day before its session.
    const dates = ["2024-01-01T18:00", "2024-01-02T09:00", "2024-01-02T18:00", "2024-01-03T09:00"];
    expect(dailyCloses(dates, [1, 2, 3, 4], [20240102, 20240102, 20240103, 20240103])).toEqual({
      days: ["2024-01-02", "2024-01-03"], values: [2, 4],
    });
    // Labels of another length are ignored.
    expect(dailyCloses(dates, [1, 2, 3, 4], [20240102]).days).toEqual(["2024-01-01", "2024-01-02", "2024-01-03"]);
  });

  it("anchors each window on the last day on or before t minus N months", () => {
    expect(shiftMonths("2024-03-31", -1)).toBe("2024-02-29");
    const d = days("2024-01-01", 70);
    const a = windowAnchors(d, 1);
    expect(a[30]).toBe(-1); // 2024-01-31: no full month before it
    expect(d[a[31]]).toBe("2024-01-01"); // 2024-02-01
    expect(d[a[60]]).toBe("2024-02-01"); // 2024-03-01
  });

  it("matches a direct computation of Sharpe, CAGR and max drawdown", () => {
    const d = days("2023-01-01", 200);
    const v = d.map((_, i) => 100 * (1 + 0.001 * i + 0.01 * Math.sin(i)));
    const r = rollingEquityStats({ days: d, values: v }, 3, 252);
    const t = 150;
    const a = windowAnchors(d, 3)[t];
    const rets = v.slice(a + 1, t + 1).map((x, k) => x / v[a + k] - 1);
    const mean = rets.reduce((s, x) => s + x, 0) / rets.length;
    const sd = Math.sqrt(rets.reduce((s, x) => s + (x - mean) ** 2, 0) / (rets.length - 1));
    expect(r.sharpe[t]).toBeCloseTo((mean / sd) * Math.sqrt(252), 9);
    const span = (Date.parse(d[t]) - Date.parse(d[a])) / 86_400_000;
    expect(r.cagr[t]).toBeCloseTo((Math.pow(v[t] / v[a], 365.25 / span) - 1) * 100, 9);
    let peak = v[a];
    let worst = 0;
    for (let i = a + 1; i <= t; i++) {
      peak = Math.max(peak, v[i]);
      worst = Math.min(worst, (v[i] / peak - 1) * 100);
    }
    expect(r.maxDD[t]).toBeCloseTo(worst, 9);
    expect(r.sharpe[10]).toBeNull();
  });

  it("adds up for a run that does not compound", () => {
    const d = days("2023-01-01", 200);
    const r = rollingEquityStats({ days: d, values: d.map((_, i) => 300 + (i % 2 ? 10 : 0) + i) }, 3, 252, true);
    expect(r.maxDD[150]).toBeCloseTo(-9, 9);
    const span = 150 - windowAnchors(d, 3)[150];
    expect(r.cagr[150]).toBeCloseTo((span * 365.25) / span, 0);
  });

  it("gives correlation 1 for the same series and -1 for its mirror", () => {
    const d = days("2023-01-01", 200);
    const a = steps(d.map((_, i) => 100 + Math.sin(i) + i * 0.1));
    expect(rollingCorrelation(d, a, a, 3)[150]).toBeCloseTo(1, 9);
    expect(rollingCorrelation(d, a, a.map((x) => -x!), 3)[150]).toBeCloseTo(-1, 9);
  });

  it("rolls trade expectancy, profit factor and win rate over the last N trades", () => {
    const t = (pnl: number): TradeRecord => ({ pnl, quantity: 10, entry_price: 100 } as TradeRecord);
    const trades = [t(10), t(-20), t(30), t(-5)];
    const r = rollingTradeStats(trades, ["a", "b", "c", "d"], 3);
    expect(r.x).toEqual(["c", "d"]);
    expect(r.expectancy[0]).toBeCloseTo(((10 - 20 + 30) / 3 / 1000) * 100, 12);
    expect(r.profitFactor).toEqual([40 / 20, 30 / 25]);
    expect(r.winRate[0]).toBeCloseTo(200 / 3, 12);
    expect(rollingTradeStats([t(1), t(2)], ["a", "b"], 2).profitFactor).toEqual([Infinity]);
    expect(tradePct({ pnl: 5, entry_price: 50, shares: -2, point_value: 2 } as unknown as TradeRecord)).toBe(2.5);
    // converted from another currency: against what it cost in the account's money
    expect(tradePct({ pnl: 5, entry_price: 50, shares: -2, entry_value: 50 } as unknown as TradeRecord)).toBe(10);
  });
});
