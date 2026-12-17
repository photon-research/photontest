import { describe, it, expect, vi } from "vitest";

vi.mock("../client", () => ({
  apiGet: vi.fn(async () => ({})), apiPost: vi.fn(async () => ({})),
  apiPut: vi.fn(async () => ({})), apiDelete: vi.fn(async () => undefined),
}));
import * as client from "../client";
import * as api from "../live";

describe("live API daemon selection", () => {
  it("adds the selected daemon to deployment calls, never to the daemon list or overview", async () => {
    api.setLiveDaemon(null);
    await api.listDeploymentRuns("d1", 5);
    expect(vi.mocked(client.apiGet)).toHaveBeenLastCalledWith("/live/deployments/d1/runs?limit=5");
    api.setLiveDaemon("dip ibkr");
    await api.listDeploymentRuns("d1", 5);
    expect(vi.mocked(client.apiGet)).toHaveBeenLastCalledWith("/live/deployments/d1/runs?limit=5&daemon=dip%20ibkr");
    await api.getSleevePnl("d1");
    expect(vi.mocked(client.apiGet)).toHaveBeenLastCalledWith("/live/deployments/d1/sleeves?daemon=dip%20ibkr");
    await api.enableDeployment("d1", "why");
    expect(vi.mocked(client.apiPost).mock.calls.at(-1)?.[0]).toBe("/live/deployments/d1/enable?daemon=dip%20ibkr");
    await api.getLiveOverview();
    expect(vi.mocked(client.apiGet)).toHaveBeenLastCalledWith("/live/overview");
    api.setLiveDaemon(null);
  });
});
