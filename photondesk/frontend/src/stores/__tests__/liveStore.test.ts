import { beforeEach, describe, expect, it, vi } from "vitest";
import type { LiveScript, OverviewDaemon } from "@/types/live";

vi.mock("@/api/live", () => ({ setLiveDaemon: vi.fn(), getLiveOverview: vi.fn(), toggleKillSwitch: vi.fn() }));
import * as api from "@/api/live";
import { lostSince, useLiveStore } from "../liveStore";

const script = (id: string, over: Partial<LiveScript> = {}) => ({ id, name: id, account: "paper", state: "running", ...over }) as LiveScript;
const daemon = (name: string, over: Partial<OverviewDaemon> = {}): OverviewDaemon =>
  ({ name, url: name, available: true, error: null, kill_switch_active: false, accounts: [], scripts: [], deployments: [], ...over });
const answers = (...daemons: OverviewDaemon[]) => vi.mocked(api.getLiveOverview).mockResolvedValue({ daemons });
const store = () => useLiveStore.getState();

beforeEach(() => {
  vi.clearAllMocks();
  useLiveStore.setState(useLiveStore.getInitialState());
});

describe("useLiveStore", () => {
  it("keeps the last rows of a PhotonLive that does not answer, and says since when", async () => {
    answers(daemon("one", { scripts: [script("a")] }));
    await store().fetchOverview();
    expect(lostSince(store())).toBeNull();
    const at = store().overview?.daemons[0].answeredAt;
    answers(daemon("one", { available: false, error: "refused" }));
    await store().fetchOverview();
    expect(store().overview?.daemons[0].scripts).toHaveLength(1);
    expect(lostSince(store())).toBe(at);
    answers(daemon("one", { available: false, busy: true })); // busy is not gone
    await store().fetchOverview();
    expect(lostSince(store())).toBeNull();
  });

  it("opens a link on the PhotonLive that has it, and never another one's script", async () => {
    answers(daemon("one"), daemon("two", { scripts: [script("a")] }));
    await store().openLink({ deploymentId: "a", tab: "Positions", date: "2026-10-06" });
    expect([store().selectedDaemon, store().selectedDeploymentId, store().requestedTab, store().accountStateDate]).toEqual(["two", "a", "Positions", "2026-10-06"]);
    expect(api.setLiveDaemon).toHaveBeenLastCalledWith("two");
    await store().openLink({ deploymentId: "gone", tab: null, date: null });
    expect([store().selectedDeploymentId, store().linkError]).toEqual([null, "gone is on none of your PhotonLive computers."]);
    answers(daemon("one", { available: false }));
    await store().openLink({ deploymentId: "a", tab: null, date: null });
    expect(store().selectedDeploymentId).toBe("a"); // the only one: it is there, also while it does not answer
  });

  it("says what Pause all could not pause, and gives a refusal to its window", async () => {
    answers(daemon("one"));
    vi.mocked(api.toggleKillSwitch).mockResolvedValueOnce({ active: true, disabled_deployments: 0, errors: ["x: did not stop"] });
    await store().pauseAll("one", true);
    expect(api.toggleKillSwitch).toHaveBeenCalledWith(true, "one");
    expect(store().notice).toContain("x: did not stop");
    vi.mocked(api.toggleKillSwitch).mockRejectedValueOnce(new Error("refused"));
    await expect(store().pauseAll("one", false)).rejects.toThrow("refused");
    expect(api.getLiveOverview).toHaveBeenCalledTimes(2);
  });
});
