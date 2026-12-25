// frontend/src/components/live/__tests__/LiveDashboard.test.tsx
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, act } from "@testing-library/react";
import { useLiveStore } from "@/stores/liveStore";

vi.mock("@/api/live", () => ({
  getLiveStatus: vi.fn().mockResolvedValue({ available: false, kill_switch_active: false, deployment_count: 0, active_deployment_count: 0, alert_count: 0, daemon_url: "http://127.0.0.1:8000" }),
  listDeployments: vi.fn().mockResolvedValue([]),
  toggleKillSwitch: vi.fn(),
  listAlerts: vi.fn().mockResolvedValue([]),
}));

// Must mock Plotly before importing components that use it
vi.mock("react-plotly.js/factory", () => ({
  default: () => function MockPlot() { return <div data-testid="plotly-chart" />; },
}));
vi.mock("plotly.js-basic-dist-min", () => ({ default: {} }));

vi.mock("../DeploymentDetail", async () => {
  const { useState } = await import("react");
  return { default: ({ deploymentId }: { deploymentId: string }) => {
    const [confirmationTarget, setConfirmationTarget] = useState<string | null>(null);
    return <div>
      <button onClick={() => setConfirmationTarget(deploymentId)}>Open confirmation</button>
      {confirmationTarget && <div role="dialog">Confirm {confirmationTarget}</div>}
    </div>;
  } };
});

import LiveDashboard from "../LiveDashboard";
import * as api from "@/api/live";

beforeEach(() => {
  useLiveStore.setState({
    status: null, answeredAt: null, deployments: [], selectedDeploymentId: null, loading: false, error: null, linkError: null, killSwitchWarning: null,
  });
  vi.clearAllMocks();
  (api.getLiveStatus as ReturnType<typeof vi.fn>).mockResolvedValue({ available: false, kill_switch_active: false, deployment_count: 0, active_deployment_count: 0, alert_count: 0, daemon_url: "http://127.0.0.1:8000" });
  (api.listDeployments as ReturnType<typeof vi.fn>).mockResolvedValue([]);
});

afterEach(() => {
  vi.useRealTimers();
});

describe("LiveDashboard", () => {
  it("discards an open deployment confirmation when selection changes", () => {
    useLiveStore.setState({
      status: { available: true, kill_switch_active: false, deployment_count: 2, active_deployment_count: 0, alert_count: 0, daemon_url: "http://daemon" },
      selectedDeploymentId: "paper-a",
    });
    render(<LiveDashboard />);
    act(() => { screen.getByText("Open confirmation").click(); });
    expect(screen.getByRole("dialog").textContent).toBe("Confirm paper-a");
    act(() => { useLiveStore.setState({ selectedDeploymentId: "live-b" }); });
    expect(screen.queryByRole("dialog")).toBeNull();
    act(() => { screen.getByText("Open confirmation").click(); });
    expect(screen.getByRole("dialog").textContent).toBe("Confirm live-b");
  });
  it("shows unavailable message when status.available is false", async () => {
    useLiveStore.setState({ status: { available: false, kill_switch_active: false, deployment_count: 0, active_deployment_count: 0, alert_count: 0, daemon_url: "http://127.0.0.1:8000" } });
    render(<LiveDashboard />);
    expect(screen.getByText("Live Trading Not Available")).toBeTruthy();
  });

  it("shows a digest link that could not be followed", () => {
    useLiveStore.setState({
      status: { available: true, kill_switch_active: false, deployment_count: 1, active_deployment_count: 1, alert_count: 0, daemon_url: "http://127.0.0.1:8000" },
      deployments: [], linkError: "The link's date \"2026-02-30\" is not a calendar day (YYYY-MM-DD).",
    });
    render(<LiveDashboard />);
    expect(screen.getByRole("alert").textContent).toContain("Could not open the link: The link's date \"2026-02-30\"");
    expect(screen.getByText("Select a deployment")).toBeTruthy();
    expect(screen.getByText("1 deployment · 0 alerts")).toBeTruthy();
    act(() => { screen.getByText("Dismiss").click(); });
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("shows a kill switch warning until dismissed", () => {
    useLiveStore.setState({
      status: { available: true, kill_switch_active: true, deployment_count: 1, active_deployment_count: 1, alert_count: 0, daemon_url: "http://127.0.0.1:8000" },
      deployments: [], killSwitchWarning: "Kill switch is on, but these deployments could not be disabled: dep1:RuntimeError:x",
    });
    render(<LiveDashboard />);
    expect(screen.getByRole("alert").textContent).toContain("dep1:RuntimeError:x");
    act(() => { screen.getByText("Dismiss").click(); });
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("keeps the kill switch warning when the daemon becomes unavailable", () => {
    useLiveStore.setState({
      status: { available: false, kill_switch_active: true, deployment_count: 0, active_deployment_count: 0, alert_count: 0, daemon_url: "http://127.0.0.1:8000" },
      killSwitchWarning: "Kill switch activation failed: 504: daemon did not answer",
    });
    render(<LiveDashboard />);
    expect(screen.getByText("Live Trading Not Available")).toBeTruthy();
    expect(screen.getByRole("alert").textContent).toContain("Kill switch activation failed: 504");
  });

  it("shows dashboard when available", () => {
    useLiveStore.setState({
      status: { available: true, kill_switch_active: false, deployment_count: 1, active_deployment_count: 1, alert_count: 0, daemon_url: "http://127.0.0.1:8000" },
      deployments: [],
    });
    render(<LiveDashboard />);
    expect(screen.getByText("Live Trading")).toBeTruthy();
    expect(screen.getByText("Select a deployment")).toBeTruthy();
    expect(screen.getByText("1 deployment · 0 alerts")).toBeTruthy();
  });

  it("shows no standing notice above the books", () => {
    useLiveStore.setState({
      status: { available: true, kill_switch_active: false, deployment_count: 1, active_deployment_count: 1, alert_count: 0, daemon_url: "http://127.0.0.1:8000" },
      deployments: [],
    });
    render(<LiveDashboard />);
    expect(screen.queryByText(/sole writer|Dedicated-account/)).toBeNull();
  });

  it("polls fetchStatus and fetchDeployments at the interval", async () => {
    vi.useFakeTimers();
    const fetchStatus = vi.fn();
    const fetchDeployments = vi.fn();
    useLiveStore.setState({
      status: { available: true, kill_switch_active: false, deployment_count: 0, active_deployment_count: 0, alert_count: 0, daemon_url: "http://127.0.0.1:8000" },
      fetchStatus,
      fetchDeployments,
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    } as any);

    render(<LiveDashboard />);
    // Called once on mount
    expect(fetchStatus).toHaveBeenCalledTimes(1);
    expect(fetchDeployments).toHaveBeenCalledTimes(1);

    // Advance by 30 seconds (the dashboard's poll interval)
    await act(async () => {
      vi.advanceTimersByTime(30_000);
    });
    expect(fetchStatus).toHaveBeenCalledTimes(2);
    expect(fetchDeployments).toHaveBeenCalledTimes(2);
  });

  it("keeps the last data when the connection closes, and says since when it does not know", async () => {
    const answers = api.getLiveStatus as ReturnType<typeof vi.fn>;
    const up = { available: true, kill_switch_active: false, deployment_count: 1, active_deployment_count: 1, alert_count: 0, daemon_url: "http://d" };
    answers.mockResolvedValue(up);
    useLiveStore.setState({ ...useLiveStore.getInitialState(), selectedDeploymentId: "paper-a" });
    render(<LiveDashboard />);
    await act(async () => {});
    expect(screen.queryByText(/No answer from PhotonLive/)).toBeNull();
    useLiveStore.setState({ answeredAt: new Date(2026, 11, 23, 14, 32).getTime() });
    answers.mockResolvedValue({ ...up, available: false, kill_switch_active: true, deployment_count: 0 });
    await act(async () => { await useLiveStore.getState().fetchStatus(); });
    expect(screen.getByText("No answer from PhotonLive since 14:32. A book that runs goes on. You cannot stop it from here: use the server.")).toBeTruthy();
    expect(screen.getByText("Open confirmation")).toBeTruthy(); // the page is still there
    expect(useLiveStore.getState().status?.kill_switch_active).toBe(false); // the last one known
    answers.mockResolvedValue({ ...up, active_deployment_count: 0 }); // it answers, and no book runs: that is known
    await act(async () => { await useLiveStore.getState().fetchStatus(); });
    expect(screen.queryByText(/No answer from PhotonLive/)).toBeNull();
  });
});
