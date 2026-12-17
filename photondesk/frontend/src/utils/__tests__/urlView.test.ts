import { describe, it, expect } from "vitest";
import { readUrlView, writeUrlView } from "../urlView";

describe("urlView", () => {
  it("reads the five keys, missing ones as null", () => {
    expect(readUrlView("?session=s1&run=r2&tab=trades")).toEqual({ session: "s1", run: "r2", tab: "trades", baseline: null, period: null, view: null });
    expect(readUrlView("?session=s1&run=r2&period=2021-01-04..2022-06-30").period).toBe("2021-01-04..2022-06-30");
  });

  it("writes them in place of the old query without adding history", () => {
    window.history.replaceState(null, "", "/?view=live&deployment=x&tab=account");
    const before = window.history.length;
    writeUrlView({ session: "s1", run: "r2", tab: "overview", baseline: "r1" });
    expect(window.location.search).toBe("?session=s1&run=r2&tab=overview&baseline=r1");
    writeUrlView({ session: "s1", run: "r3", tab: "trades", baseline: null });
    expect(window.location.search).toBe("?session=s1&run=r3&tab=trades");
    writeUrlView({ session: "s1", run: "r3", tab: "trades", baseline: null, period: "1y" });
    expect(window.location.search).toBe("?session=s1&run=r3&tab=trades&period=1y");
    writeUrlView({ session: "s1", run: "r3", tab: "breakdown", baseline: null, view: "strategy:Trend" });
    expect(window.location.search).toBe("?session=s1&run=r3&tab=breakdown&view=strategy%3ATrend");
    expect(window.history.length).toBe(before);
  });
});
