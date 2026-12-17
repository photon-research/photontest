import { describe, it, expect } from "vitest";
import { integerChoices, numberLabel, pctFromWritten, percentile, reasonCounts, sweepTiles, tradeStats, writtenVariant } from "../scriptSweepStats";
import type { ScriptJobRow } from "@/types/scriptSweep";

const row = (id: string, numbers: Record<string, number>, metrics: ScriptJobRow["metrics"], status: ScriptJobRow["status"] = "completed"): ScriptJobRow =>
  ({ variant_id: id, numbers, metrics, status });

describe("scriptSweepStats", () => {
  it("percentile interpolates like numpy and ignores non-finite values", () => {
    expect(percentile([1, 2, 3, 4], 50)).toBe(2.5);
    expect(percentile([10, 0, 20], 5)).toBeCloseTo(1);
    expect(percentile([NaN, 5], 95)).toBe(5);
    expect(percentile([], 50)).toBeNull();
  });

  it("tiles count variants, money makers, CAGR median and worst 5 %, and the deepest drawdown", () => {
    const rows = [
      row("1", { a: 1 }, { NetProfit: 100, CAGR: 0.1, MaxDD: 12 }),
      row("2", { a: 2 }, { NetProfit: -50, CAGR: -0.02, MaxDD: 30 }),
      row("3", { a: 3 }, { NetProfit: 10, CAGR: 0.04, MaxDD: 8 }),
      row("4", { a: 4 }, undefined, "failed"),
    ];
    const t = sweepTiles(rows);
    expect(t).toMatchObject({ variants: 4, completed: 3, failed: 1, worstMaxDD: 30 });
    expect(t.profitable).toBeCloseTo(2 / 3);
    expect(t.cagrMedian).toBeCloseTo(0.04);
    expect(t.cagrWorst5).toBeCloseTo(-0.02 + 0.1 * 0.06);
  });

  it("finds the variant run with the written numbers", () => {
    const rows = [row("1", { a: 9, b: 40 }, {}), row("2", { a: 10, b: 40 }, {})];
    expect(writtenVariant(rows, { a: 10, b: 40 })?.variant_id).toBe("2");
    expect(writtenVariant(rows, { a: 11, b: 40 })).toBeNull();
    expect(writtenVariant(rows, undefined)).toBeNull();
  });

  it("keeps whole numbers whole within the range, and gives up on huge ranges or fractions", () => {
    expect(integerChoices(10, 20)).toEqual([8, 9, 10, 11, 12]);
    expect(integerChoices(2, 10)).toEqual([2]);
    expect(integerChoices(100000, 10)).toBeNull();
    expect(integerChoices(1.5, 10)).toBeNull();
  });

  it("labels, percent changes, trade stats and reason counts", () => {
    expect(numberLabel({ name: "trendlong.quantity@17:15", line: 17 })).toEqual({ label: "trendlong · quantity", where: "line 17" });
    expect(pctFromWritten(12, 10)).toBeCloseTo(20);
    expect(pctFromWritten(-12, -10)).toBeCloseTo(-20);
    expect(tradeStats([{ pnl: 5 }, { pnl: -2 }])).toEqual({ trades: 2, netProfit: 3, winRate: 0.5 });
    expect(reasonCounts([{ reason: "b" }, { reason: "a" }, { reason: "b" }])).toEqual([{ reason: "b", count: 2 }, { reason: "a", count: 1 }]);
  });
});
