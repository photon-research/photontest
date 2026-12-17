// frontend/src/stores/__tests__/liveStore.test.ts
import { describe, it, expect, beforeEach, vi } from "vitest";
import { useLiveStore } from "../liveStore";

vi.mock("@/api/live", () => ({
  getLiveStatus: vi.fn(),
  listDeployments: vi.fn(),
  listDeploymentRuns: vi.fn(),
  getDeploymentLedger: vi.fn(),
  getDeploymentEquity: vi.fn(),
  toggleKillSwitch: vi.fn(),
  listAlerts: vi.fn(),
  acknowledgeAlert: vi.fn(),
}));

import * as api from "@/api/live";

const mockStatus = vi.mocked(api.getLiveStatus);
const mockListDeploys = vi.mocked(api.listDeployments);
const mockToggleKill = vi.mocked(api.toggleKillSwitch);

beforeEach(() => {
  useLiveStore.setState({
    status: null,
    deployments: [],
    selectedDeploymentId: null,
    loading: false,
    error: null,
  });
  vi.clearAllMocks();
});

describe("useLiveStore", () => {
  it("initializes with empty state", () => {
    const s = useLiveStore.getState();
    expect(s.deployments).toEqual([]);
    expect(s.status).toBeNull();
  });

  it("fetchStatus updates status", async () => {
    mockStatus.mockResolvedValue({
      available: true,
      kill_switch_active: false,
      deployment_count: 2,
      active_deployment_count: 1,
      alert_count: 0,
      daemon_url: "http://127.0.0.1:8000",
    });
    await useLiveStore.getState().fetchStatus();
    expect(useLiveStore.getState().status?.available).toBe(true);
  });

  it("fetchDeployments populates list", async () => {
    mockListDeploys.mockResolvedValue([
      {
        deployment_id: "d1",
        name: "Test",
        portfolio_ref: "p",
        broker_ref: "b",
        mode: "paper",
        state: "active",
        schedule_rule: "crypto_daily",
        tags: [],
        last_run_at: null,
        last_run_status: null,
        created_at: "2026-01-01T00:00:00",
        updated_at: "2026-01-01T00:00:00",
      },
    ]);
    await useLiveStore.getState().fetchDeployments();
    expect(useLiveStore.getState().deployments).toHaveLength(1);
  });

  it("toggleKillSwitch calls API", async () => {
    mockToggleKill.mockResolvedValue({ active: true, disabled_deployments: 0, errors: [] });
    mockStatus.mockResolvedValue({
      available: true,
      kill_switch_active: true,
      deployment_count: 0,
      active_deployment_count: 0,
      alert_count: 0,
      daemon_url: "http://127.0.0.1:8000",
    });
    await useLiveStore.getState().toggleKillSwitch(true);
    expect(mockToggleKill).toHaveBeenCalledWith(true);
  });

  it("toggleKillSwitch warns about deployments activation could not disable", async () => {
    useLiveStore.setState({ killSwitchWarning: null });
    mockToggleKill.mockResolvedValue({
      active: true, disabled_deployments: 0, errors: ["dep1:RuntimeError:scheduled disable failed:"],
    });
    mockStatus.mockResolvedValue({
      available: true, kill_switch_active: true, deployment_count: 1,
      active_deployment_count: 1, alert_count: 0, daemon_url: "http://127.0.0.1:8000",
    });
    await useLiveStore.getState().toggleKillSwitch(true);
    expect(useLiveStore.getState().killSwitchWarning).toContain(
      "dep1:RuntimeError:scheduled disable failed:"
    );
  });

  it("toggleKillSwitch shows a refused deactivation and refreshes status", async () => {
    useLiveStore.setState({ killSwitchWarning: null });
    mockToggleKill.mockRejectedValue(
      new Error('409: {"detail":"kill switch stays on: deployments still active: dep1"}')
    );
    mockStatus.mockResolvedValue({
      available: true, kill_switch_active: true, deployment_count: 1,
      active_deployment_count: 1, alert_count: 0, daemon_url: "http://127.0.0.1:8000",
    });
    await useLiveStore.getState().toggleKillSwitch(false);
    expect(useLiveStore.getState().killSwitchWarning).toContain("deployments still active: dep1");
    expect(mockStatus).toHaveBeenCalled();
  });
});
