import { describe, it, expect } from "vitest";
import { parseLiveLink } from "../liveLink";


describe("parseLiveLink (daily digest GUI link)", () => {
  it("ignores queries that do not ask for the live view", () => {
    expect(parseLiveLink("")).toBeNull();
    expect(parseLiveLink("?view=research&deployment=dep1")).toBeNull();
  });

  it("reads deployment, tab and date", () => {
    expect(parseLiveLink("?view=live&deployment=dep-demo&tab=account&date=2026-10-06")).toEqual({
      deploymentId: "dep-demo", tab: "Positions", date: "2026-10-06",
    });
    expect(parseLiveLink("?view=live&deployment=dep1&tab=today&date=2026-12-14")).toEqual({ deploymentId: "dep1", tab: "Today", date: "2026-12-14" });
    // Links of older messages open the tab that shows the same now.
    for (const [old, tab] of Object.entries({
      today: "Today", reconciliation: "Today", "paper-results": "Today", sleeves: "Today", account: "Positions",
      status: "Problems", faults: "Problems", "audit-log": "Log", positions: "Positions", problems: "Problems", log: "Log",
    })) expect(parseLiveLink(`?view=live&deployment=dep1&tab=${old}`)).toEqual({ deploymentId: "dep1", tab, date: null });
    // A dated link without a tab opens Positions.
    expect(parseLiveLink("?view=live&deployment=dep1&date=2026-10-06")).toEqual({ deploymentId: "dep1", tab: "Positions", date: "2026-10-06" });
    expect(parseLiveLink("?view=live&deployment=dep1")).toEqual({ deploymentId: "dep1", tab: null, date: null });
  });

  it("rejects a bad link visibly instead of choosing another account or day", () => {
    expect(parseLiveLink("?view=live")).toEqual({ error: "The link does not name a valid deployment." });
    expect(parseLiveLink("?view=live&deployment=../x")).toHaveProperty("error");
    expect(parseLiveLink("?view=live&deployment=dep1&date=2026-02-30")).toHaveProperty("error");
    expect(parseLiveLink("?view=live&deployment=dep1&date=yesterday")).toHaveProperty("error");
    expect(parseLiveLink("?view=live&deployment=dep1&tab=settings")).toHaveProperty("error");
  });
});
