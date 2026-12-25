import { describe, it, expect, beforeEach, vi } from "vitest";
import { parseLiveLink } from "../liveLink";
import { useLiveStore } from "@/stores/liveStore";
import type { LiveOverview } from "@/types/live";

vi.mock("@/api/live", () => ({
  setLiveDaemon: vi.fn(), listDaemons: vi.fn(), getLiveOverview: vi.fn(),
  getLiveStatus: vi.fn(async () => null), listDeployments: vi.fn(async () => []),
}));
import * as api from "@/api/live";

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

describe("liveStore link selection", () => {
  beforeEach(() => {
    useLiveStore.setState({ selectedDeploymentId: null, accountStateDate: null, requestedTab: null, linkError: "old",
      daemons: [], selectedDaemon: null, view: null, overview: null });
    vi.mocked(api.listDaemons).mockResolvedValue([{ name: "default", url: "x", photonoms: false }]);
  });

  it("selects the deployment, view and day; picking another deployment returns to latest", async () => {
    await useLiveStore.getState().openLink({ deploymentId: "dep1", tab: "Positions", date: "2026-10-06" });
    const state = useLiveStore.getState();
    expect([state.selectedDeploymentId, state.accountStateDate, state.requestedTab, state.linkError]).toEqual(["dep1", "2026-10-06", "Positions", null]);
    useLiveStore.getState().clearRequestedTab();
    expect(useLiveStore.getState().requestedTab).toBeNull();
    await useLiveStore.getState().openLink({ deploymentId: "dep1", tab: "Positions", date: "2026-10-06" });
    useLiveStore.getState().selectDeployment("dep2");
    expect(useLiveStore.getState().accountStateDate).toBeNull();
    expect(useLiveStore.getState().requestedTab).toBeNull();
  });

  it("with several daemons, opens the link on the daemon that has the deployment", async () => {
    vi.mocked(api.listDaemons).mockResolvedValue([
      { name: "crypto", url: "a", photonoms: false }, { name: "dip", url: "b", photonoms: true }]);
    const deployment = { deployment_id: "dep1", name: "dip", mode: "paper", state: "active", broker_ref: "oms",
      level: null, last_run_at: null, last_run_status: null, next_cycle_due_at: null,
      pnl: { available: false, reason: "x", source: null } };
    const overview: LiveOverview = { daemons: [
      { name: "crypto", url: "a", available: true, error: null, kill_switch_active: false, deployments: [] },
      { name: "dip", url: "b", available: true, error: null, kill_switch_active: false, deployments: [deployment] }] };
    vi.mocked(api.getLiveOverview).mockResolvedValue(overview);
    await useLiveStore.getState().openLink({ deploymentId: "dep1", tab: "Positions", date: null });
    const state = useLiveStore.getState();
    expect([state.selectedDaemon, state.selectedDeploymentId, state.requestedTab, state.view]).toEqual(["dip", "dep1", "Positions", "daemon"]);
    await useLiveStore.getState().openLink({ deploymentId: "gone", tab: null, date: null });
    expect(useLiveStore.getState().linkError).toContain("none of the configured live daemons");
  });
});
