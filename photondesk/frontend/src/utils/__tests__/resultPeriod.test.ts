import { describe, it, expect } from "vitest";
import {
  curveOpening,
  periodFromUrl,
  periodToUrl,
  presetAvailable,
  presetStart,
  resolveWindow,
  shiftDay,
  tradeInWindow,
  windowDrawdown,
  windowIndices,
  windowValues,
} from "../resultPeriod";
import type { EquitySeries, TradeRecord } from "@/types/run";

const days = (start: string, n: number) =>
  Array.from({ length: n }, (_, i) => new Date(Date.parse(start) + i * 86_400_000).toISOString().slice(0, 10));

describe("resultPeriod", () => {
  it("starts presets the day after the same date 1 or 3 years before the last bar", () => {
    expect(presetStart("1y", "2024-06-30")).toBe("2023-07-01");
    expect(presetStart("3y", "2024-06-30")).toBe("2021-07-01");
    expect(presetStart("ytd", "2024-06-30")).toBe("2024-01-01");
    expect(shiftDay("2024-02-29", -1)).toBe("2023-02-28");
  });

  it("offers a preset only when it starts after the first bar", () => {
    const dates = days("2023-01-01", 600);
    expect(presetAvailable("1y", dates)).toBe(true);
    expect(presetAvailable("3y", dates)).toBe(false);
    expect(presetAvailable("all", [])).toBe(true);
  });

  it("selects bars by their date part, inclusive, like the backend", () => {
    const dates = ["2024-01-02T00:00:00+00:00", "2024-01-02T01:00:00+00:00", "2024-01-03T00:00:00+00:00"];
    expect(windowIndices(dates, "2024-01-02", "2024-01-02")).toEqual([0, 1]);
    expect(windowIndices(dates, "2024-01-04", null)).toBeNull();
  });

  it("opens a window at the previous bar's equity, or the initial capital at bar 0", () => {
    const series: EquitySeries = { dates: ["2024-01-01", "2024-01-02", "2024-01-03"], curves: { Combined: [101, 99, 105] } };
    const part = resolveWindow({ kind: "custom", start: "2024-01-02", end: "2024-01-03" }, series, 100)!;
    expect([part.i0, part.i1, part.opening, part.full]).toEqual([1, 2, 101, false]);
    expect(part.request).toEqual({ start: "2024-01-02", end: "2024-01-03" });
    const all = resolveWindow({ kind: "all" }, series, 100)!;
    expect([all.i0, all.i1, all.opening, all.full, all.request]).toEqual([0, 2, 100, true, null]);
    // A range outside the run shows the whole run.
    expect(resolveWindow({ kind: "custom", start: "2030-01-01", end: "2030-02-01" }, series)!.period).toEqual({ kind: "all" });
    // The drawdown peak starts at the opening value.
    expect(windowDrawdown(series.curves.Combined, part, part.opening)).toEqual([((99 - 101) / 101) * 100, 0]);
  });

  it("keeps a missing value missing, never 0", () => {
    const series: EquitySeries = { dates: days("2024-01-01", 5), curves: { Combined: [1, 1, 1, 1, 1] } };
    const win = resolveWindow({ kind: "custom", start: "2024-01-02", end: "2024-01-05" }, series)!;
    const bench = [null, null, 50, null, 40];
    expect(curveOpening(bench, win, false)).toBeNull();
    expect(windowValues(bench, win, 25)).toEqual([null, 200, null, 160]);
    expect(windowDrawdown(bench, win, null)).toEqual([null, 0, null, -20]);
    expect(windowDrawdown(bench, win, 100)).toEqual([null, -50, null, -60]);
  });

  it("keeps a trade in the window when it exits inside it", () => {
    const series: EquitySeries = { dates: days("2024-01-01", 10), curves: { Combined: Array(10).fill(1) } };
    const win = resolveWindow({ kind: "custom", start: "2024-01-03", end: "2024-01-05" }, series)!;
    const t = (exit: number) => ({ exit_date_idx: exit, exit_date: exit }) as unknown as TradeRecord;
    expect([1, 2, 4, 5].map((i) => tradeInWindow(t(i), win))).toEqual([false, true, true, false]);
    expect(tradeInWindow({ exit_date: "2024-01-09" } as TradeRecord, win)).toBe(true);
  });

  it("writes and reads the period in a link", () => {
    expect(periodToUrl({ kind: "all" })).toBeNull();
    expect(periodToUrl({ kind: "1y" })).toBe("1y");
    expect(periodToUrl({ kind: "custom", start: "2021-01-04", end: "2022-06-30" })).toBe("2021-01-04..2022-06-30");
    expect(periodFromUrl("YTD")).toEqual({ kind: "ytd" });
    expect(periodFromUrl("2021-01-04..2022-06-30")).toEqual({ kind: "custom", start: "2021-01-04", end: "2022-06-30" });
    expect(periodFromUrl("2022-01-01..2021-01-01")).toEqual({ kind: "all" });
    expect(periodFromUrl("nonsense")).toEqual({ kind: "all" });
  });
});
