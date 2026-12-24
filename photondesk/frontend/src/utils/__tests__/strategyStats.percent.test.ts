import { describe, expect, it } from "vitest";
import { percentBaseLabel, saysPercentBase } from "../strategyStats";
import type { EquitySeries } from "@/types/run";

const A = "Strategy: A [alloc]";
const B = "Strategy: B [alloc]";
const older: EquitySeries = { dates: ["2024-01-02", "2024-01-03"], curves: { Combined: [100, 90], [A]: [50, 40], [B]: [50, 50] } };
const series = (a: "account" | "allocation", b: "account" | "allocation"): EquitySeries => ({
  ...older,
  strategy_percent: { [A]: { percent_base: a }, [B]: { percent_base: b } },
});

describe("the money a strategy's percentages are of", () => {
  it("says what it is, and marks an older run", () => {
    expect(percentBaseLabel(series("account", "account"))).toBe("Strategy percentages are of the account");
    expect(percentBaseLabel(series("allocation", "allocation"))).toBe("Strategy percentages are of the strategy's own allocation");
    expect(percentBaseLabel(series("account", "allocation"))).toContain("or of a strategy's own allocation");
    expect(percentBaseLabel(older)).toBe("Older run: strategy percentages were measured the earlier way");
    expect(percentBaseLabel({ ...older, curves: { Combined: [100, 90], [A]: [100, 90] } })).toBe("Strategy percentages are of the account");
  });

  it("is said for one strategy only when that sizes from its own allocation", () => {
    const one = (base: "account" | "allocation"): EquitySeries => ({
      dates: older.dates, curves: { Combined: [100, 90], [A]: [100, 90] }, strategy_percent: { [A]: { percent_base: base } } });
    expect([saysPercentBase(one("account")), saysPercentBase(one("allocation")), saysPercentBase(older)]).toEqual([false, true, true]);
  });
});
