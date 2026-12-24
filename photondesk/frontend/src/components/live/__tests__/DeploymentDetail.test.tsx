// frontend/src/components/live/__tests__/DeploymentDetail.test.tsx

import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, act, fireEvent } from "@testing-library/react";
import DeploymentDetail from "../DeploymentDetail";

// Mock all child components that make their own API calls or use Plotly
vi.mock("../AlertsPanel", () => ({
  default: (props: { deploymentId?: string }) => (
    <div data-testid="alerts-panel">AlertsPanel:{props.deploymentId}</div>
  ),
}));

vi.mock("../PositionTable", () => ({
  default: (props: { deploymentId: string }) => (
    <div data-testid="position-table">PositionTable:{props.deploymentId}</div>
  ),
}));

vi.mock("../EquityChart", () => ({
  default: (props: { deploymentId: string }) => (
    <div data-testid="equity-chart">EquityChart:{props.deploymentId}</div>
  ),
}));

vi.mock("../LiveStatusPanel", () => ({
  default: (props: { state: { state: string } }) => <div data-testid="live-status">LiveStatus:{props.state.state}</div>,
}));
vi.mock("../FaultTablePanel", () => ({
  default: (props: { activeFaults: string[] }) => <div data-testid="fault-table">Faults:{props.activeFaults.join(",")}</div>,
}));
vi.mock("../ReconciliationPanel", () => ({ default: () => <div data-testid="recon" /> }));
vi.mock("../TodayPanel", () => ({
  default: (props: { active: boolean; linkedDay: string | null }) => <div data-testid="today">{String(props.active)}:{props.linkedDay ?? "newest"}</div>,
}));
vi.mock("../AuditLogPanel", () => ({ default: () => <div data-testid="audit" /> }));
vi.mock("../AccountStatePanel", () => ({
  default: (props: { deploymentId: string; date: string | null }) => (
    <div data-testid="account-state">AccountState:{props.deploymentId}:{props.date ?? "latest"}</div>
  ),
}));

vi.mock("../HeldOrdersPanel", () => ({ default: () => <div data-testid="held-orders" /> }));

vi.mock("../DeploymentFormDialog", () => ({
  default: () => <div data-testid="deployment-form-dialog" />,
}));

vi.mock("../../common/ConfirmDialog", () => ({
  default: (props: {
    open: boolean;
    title: string;
    message: string;
    onConfirm: () => void;
  }) => props.open ? (
    <div data-testid="confirm-dialog">
      <div>{props.title}</div>
      <div>{props.message}</div>
      <button onClick={props.onConfirm}>Confirm action</button>
    </div>
  ) : null,
}));

vi.mock("@/api/live", () => ({
  getDeploymentSnapshot: vi.fn(),
  listDeploymentRuns: vi.fn(),
  getOperatorWorkspace: vi.fn(),
  getLiveState: vi.fn(),
}));

const mockEnableDeployment = vi.fn();
const mockDisableDeployment = vi.fn();
const mockDeleteDeployment = vi.fn();
const mockHaltDeployment = vi.fn();
const storeState: Record<string, unknown> = {};
const mockClearRequestedTab = vi.fn();

vi.mock("@/stores/liveStore", () => ({
  useLiveStore: (selector: (s: Record<string, unknown>) => unknown) => {
    const state = {
      enableDeployment: mockEnableDeployment,
      disableDeployment: mockDisableDeployment,
      deleteDeployment: mockDeleteDeployment,
      haltDeployment: mockHaltDeployment,
      accountStateDate: null,
      setAccountStateDate: vi.fn(),
      requestedTab: null,
      clearRequestedTab: mockClearRequestedTab,
      ...storeState,
    };
    return selector(state);
  },
}));

import * as api from "@/api/live";

const MOCK_DETAIL = {
  deployment_id: "dep1",
  name: "Test Deploy",
  portfolio_ref: "test:portfolio",
  broker_ref: "stub",
  mode: "paper",
  state: "active",
  schedule_rule: "daily",
  tags: [],
  execution_policy: {},
  risk_policy: {},
  portfolio_options: {},
  notes: "test notes",
  account_ref: "paper-main",
  created_at: "2026-01-01T00:00:00",
  updated_at: "2026-01-01T00:00:00",
  last_run_at: null,
  last_run_status: null,
};

const MOCK_SNAPSHOT = {
  deployment: MOCK_DETAIL,
  positions: [],
};

const MOCK_OPERATOR = {
  schema_version: "photontest.live-operator-workspace.v1",
  deployment: MOCK_DETAIL,
  execution_state: { state: "active" },
  account: {
    expected_account_ref: "paper-main",
    account: { account_id: "paper-main", equity: 100_000 },
    positions: [],
    orders: [],
  },
  latest_run: null,
  incidents: [],
};

const MOCK_LIVE_STATE = {
  deployment_id: "dep1", state: "active", reason: "", level: "warning",
  faults: ["symbol_data_stale:SOLUSDT"], last_cycle_completed_at: null, next_cycle_due_at: null,
  kill_switch_active: false, identity: null, identity_count: 0,
  loss_limit: {}, protection: { authority: "full", event_id: null, symbols: [] },
};

async function openAccountTab() {
  fireEvent.click(await screen.findByRole("tab", { name: "Account" }));
}

describe("DeploymentDetail", () => {
  beforeEach(() => {
    (api.getLiveState as ReturnType<typeof vi.fn>).mockResolvedValue(MOCK_LIVE_STATE);
    vi.clearAllMocks();
    for (const key of Object.keys(storeState)) delete storeState[key];
    (api.getDeploymentSnapshot as ReturnType<typeof vi.fn>).mockResolvedValue(MOCK_SNAPSHOT);
    (api.listDeploymentRuns as ReturnType<typeof vi.fn>).mockResolvedValue([]);
    (api.getOperatorWorkspace as ReturnType<typeof vi.fn>).mockResolvedValue(MOCK_OPERATOR);
  });

  it("renders deployment name and state", async () => {
    render(<DeploymentDetail deploymentId="dep1" />);
    expect(await screen.findByText("Test Deploy")).toBeTruthy();
    expect(screen.getByText("ACTIVE")).toBeTruthy();
  });

  it("shows mode badge", async () => {
    render(<DeploymentDetail deploymentId="dep1" />);
    expect(await screen.findByText("paper")).toBeTruthy();
  });

  it("shows portfolio, broker, and dedicated account", async () => {
    render(<DeploymentDetail deploymentId="dep1" />);
    expect(await screen.findByText("test:portfolio · stub · paper-main")).toBeTruthy();
  });

  it("shows Disable button when active", async () => {
    render(<DeploymentDetail deploymentId="dep1" />);
    expect(await screen.findByText("Disable")).toBeTruthy();
  });

  it("shows Enable button when disabled", async () => {
    (api.getDeploymentSnapshot as ReturnType<typeof vi.fn>).mockResolvedValue({
      ...MOCK_SNAPSHOT,
      deployment: { ...MOCK_DETAIL, state: "disabled" },
    });
    render(<DeploymentDetail deploymentId="dep1" />);
    expect(await screen.findByText("Enable")).toBeTruthy();
  });

  it("a server that is busy starting a book is a state, not an error, on the first read and on a later one", async () => {
    const { ApiError } = await import("@/api/client");
    const slow = new ApiError(504, '{"detail":"PhotonLive is busy, for example starting a book. This can take a minute."}');
    const read = api.getDeploymentSnapshot as ReturnType<typeof vi.fn>;
    read.mockRejectedValueOnce(slow).mockResolvedValueOnce(MOCK_SNAPSHOT).mockRejectedValue(slow);
    (api.getOperatorWorkspace as ReturnType<typeof vi.fn>).mockRejectedValue(slow);
    render(<DeploymentDetail deploymentId="dep1" pollIntervalMs={60} />);
    expect(await screen.findByText(/^PhotonLive is busy.*a minute\.$/)).toBeTruthy();
    expect(await screen.findByText(/a minute\. You see the last data\.$/)).toBeTruthy();
    expect(screen.getByText(MOCK_DETAIL.name)).toBeTruthy();
    expect(screen.queryByText(/failed|unavailable:/i)).toBeNull();
  });

  it("shows a real-money badge and confirms acknowledged live enable", async () => {
    (api.getDeploymentSnapshot as ReturnType<typeof vi.fn>).mockResolvedValue({
      ...MOCK_SNAPSHOT,
      deployment: {
        ...MOCK_DETAIL,
        mode: "live",
        state: "disabled",
        portfolio_options: {
          live_trading_acknowledgment: {
            acknowledged: true,
            understand_real_orders: true,
            broker: "bybit",
            account_label: "bybit-real-main",
          },
        },
      },
    });
    render(<DeploymentDetail deploymentId="dep1" />);

    expect(await screen.findByText("LIVE — REAL MONEY")).toBeTruthy();
    fireEvent.click(screen.getByText("Enable"));
    expect(await screen.findByText("Enable LIVE deployment")).toBeTruthy();
    expect(screen.getByText(/stub \/ paper-main.*REAL orders on the dedicated account/i)).toBeTruthy();
    expect(mockEnableDeployment).not.toHaveBeenCalled();

    fireEvent.click(screen.getByText("Confirm action"));
    await vi.waitFor(() => expect(mockEnableDeployment).toHaveBeenCalledWith("dep1", undefined, undefined));
  });

  it("offers enable (resume) and disable when halted, but no second halt", async () => {
    (api.getDeploymentSnapshot as ReturnType<typeof vi.fn>).mockResolvedValue({
      ...MOCK_SNAPSHOT,
      deployment: { ...MOCK_DETAIL, state: "halted" },
    });
    render(<DeploymentDetail deploymentId="dep1" />);
    expect(await screen.findByText("HALTED")).toBeTruthy();
    expect(screen.getByText("Enable")).toBeTruthy();
    expect(screen.getByText("Disable")).toBeTruthy();
    expect(screen.queryByText("Halt")).toBeNull();
  });

  it("halts only after confirmation and refreshes", async () => {
    mockHaltDeployment.mockResolvedValue(undefined);
    render(<DeploymentDetail deploymentId="dep1" />);
    fireEvent.click(await screen.findByText("Halt"));
    expect(await screen.findByText("Halt deployment")).toBeTruthy();
    expect(mockHaltDeployment).not.toHaveBeenCalled();
    const before = (api.getLiveState as ReturnType<typeof vi.fn>).mock.calls.length;
    fireEvent.click(screen.getByText("Confirm action"));
    await vi.waitFor(() => expect(mockHaltDeployment).toHaveBeenCalledWith("dep1", undefined));
    await vi.waitFor(() =>
      expect((api.getLiveState as ReturnType<typeof vi.fn>).mock.calls.length).toBeGreaterThan(before),
    );
  });

  it("opens on Today, the first tab, with the fault level badge, and passes active faults on", async () => {
    render(<DeploymentDetail deploymentId="dep1" />);
    expect((await screen.findByTestId("today")).textContent).toBe("true:newest");
    expect(screen.getAllByRole("tab").map((tab) => tab.textContent)).toEqual(["Today", "Status", "Faults", "Reconciliation", "Account", "Audit log"]);
    expect(await screen.findByText("warning")).toBeTruthy();
    fireEvent.click(screen.getByRole("tab", { name: "Status" }));
    expect(screen.getByTestId("live-status")).toBeTruthy();
    fireEvent.click(screen.getByRole("tab", { name: "Faults" }));
    expect(screen.getByTestId("fault-table").textContent).toBe("Faults:symbol_data_stale:SOLUSDT");
  });

  it("shows a visible error when the live state cannot be read", async () => {
    (api.getLiveState as ReturnType<typeof vi.fn>).mockRejectedValue(new Error("daemon 503"));
    render(<DeploymentDetail deploymentId="dep1" />);
    fireEvent.click(await screen.findByRole("tab", { name: "Status" }));
    expect(await screen.findByText(/Live state unavailable: daemon 503/)).toBeTruthy();
  });

  it("shows the account-state snapshot as the Account tab's main content", async () => {
    render(<DeploymentDetail deploymentId="dep1" />);
    await openAccountTab();
    expect((await screen.findByTestId("account-state")).textContent).toBe("AccountState:dep1:latest");
    // Positions and orders come from the snapshot only, not from separate reads.
    expect(screen.queryByText("No open positions")).toBeNull();
    expect(screen.queryByText("No open orders")).toBeNull();
  });

  it("opens the tab and digest day a link asked for", async () => {
    Object.assign(storeState, { requestedTab: "Account", accountStateDate: "2026-10-06" });
    render(<DeploymentDetail deploymentId="dep1" />);
    expect((await screen.findByTestId("account-state")).textContent).toBe("AccountState:dep1:2026-10-06");
    expect(screen.getByRole("tab", { name: "Account" }).getAttribute("aria-selected")).toBe("true");
    // Picking another view ends the link's request.
    fireEvent.click(screen.getByRole("tab", { name: "Status" }));
    expect(mockClearRequestedTab).toHaveBeenCalled();
    expect(await screen.findByTestId("live-status")).toBeTruthy();
  });

  it("opens Today on the day a link names", async () => {
    Object.assign(storeState, { requestedTab: "Today", accountStateDate: "2026-12-14" });
    render(<DeploymentDetail deploymentId="dep1" />);
    expect((await screen.findByTestId("today")).textContent).toBe("true:2026-12-14");
  });

  it("shows empty runs state", async () => {
    render(<DeploymentDetail deploymentId="dep1" />);
    await openAccountTab();
    expect(await screen.findByText("No runs yet")).toBeTruthy();
  });

  it("renders Edit and Delete buttons", async () => {
    render(<DeploymentDetail deploymentId="dep1" />);
    expect(await screen.findByText("Edit")).toBeTruthy();
    expect(screen.getByText("Delete")).toBeTruthy();
  });

  it("shows the sole-writer account contract near controls", async () => {
    render(<DeploymentDetail deploymentId="dep1" />);
    expect(await screen.findByText("Dedicated account")).toBeTruthy();
    expect(screen.getByText(/sole writer for the entire broker account/)).toBeTruthy();
  });

  it("shows loading state before data arrives", () => {
    // Make the API never resolve
    (api.getDeploymentSnapshot as ReturnType<typeof vi.fn>).mockReturnValue(
      new Promise(() => {}),
    );
    render(<DeploymentDetail deploymentId="dep1" />);
    expect(screen.getByText("Loading...")).toBeTruthy();
  });

  it("renders child components with correct deploymentId", async () => {
    render(<DeploymentDetail deploymentId="dep1" />);
    await openAccountTab();
    // Wait for detail to load
    await screen.findByText("Test Deploy");
    expect(screen.getByTestId("account-state")).toBeTruthy();
    expect(screen.getByTestId("equity-chart")).toBeTruthy();
    expect(screen.getByTestId("position-table")).toBeTruthy();
    expect(screen.getByTestId("alerts-panel")).toBeTruthy();
  });

  it("fetches snapshot with correct deploymentId on mount", () => {
    render(<DeploymentDetail deploymentId="dep1" />);
    expect(api.getDeploymentSnapshot).toHaveBeenCalledWith("dep1");
    expect(api.listDeploymentRuns).toHaveBeenCalledWith("dep1", 10);
    expect(api.getOperatorWorkspace).toHaveBeenCalledWith("dep1");
  });

  it("renders broker-truth operator evidence", async () => {
    render(<DeploymentDetail deploymentId="dep1" />);
    await openAccountTab();
    expect(await screen.findByText("Operator Evidence")).toBeTruthy();
    expect(screen.getByText(/Fresh broker read through the daemon at .*not part of the account-state snapshot/)).toBeTruthy();
    expect(screen.getByText("Execution: active")).toBeTruthy();
    expect(screen.getByText("Account: paper-main")).toBeTruthy();
    expect(screen.getByText(/Expected account: paper-main/)).toBeTruthy();
    expect(screen.getByText(/Broker positions: 0/)).toBeTruthy();
    expect(screen.getByText(/Open orders: 0/)).toBeTruthy();
  });

  it("surfaces operator projection failures instead of hiding them", async () => {
    (api.getOperatorWorkspace as ReturnType<typeof vi.fn>).mockRejectedValue(new Error("registry unavailable"));
    render(<DeploymentDetail deploymentId="dep1" />);
    await openAccountTab();
    expect(await screen.findByText(/Operator evidence unavailable: registry unavailable/)).toBeTruthy();
  });

  it("shows error message when snapshot fetch fails", async () => {
    (api.getDeploymentSnapshot as ReturnType<typeof vi.fn>).mockRejectedValue(
      new Error("Network error"),
    );
    render(<DeploymentDetail deploymentId="dep1" />);
    expect(await screen.findByText(/Failed to load deployment: Network error/)).toBeTruthy();
  });

  it("shows retry button on error", async () => {
    (api.getDeploymentSnapshot as ReturnType<typeof vi.fn>).mockRejectedValue(
      new Error("Network error"),
    );
    render(<DeploymentDetail deploymentId="dep1" />);
    expect(await screen.findByText("Retry")).toBeTruthy();
  });

  it("keeps the last good deployment view and dialogs visible when a poll fails", async () => {
    (api.getDeploymentSnapshot as ReturnType<typeof vi.fn>)
      .mockResolvedValueOnce(MOCK_SNAPSHOT)
      .mockRejectedValueOnce(new Error("400: {\"detail\":\"temporary poll failure\"}"));
    render(<DeploymentDetail deploymentId="dep1" pollIntervalMs={20} />);
    await screen.findByText("Test Deploy");
    fireEvent.click(screen.getByText("Edit"));
    expect(screen.getByTestId("deployment-form-dialog")).toBeTruthy();
    expect(await screen.findByText(/temporary poll failure/)).toBeTruthy();

    expect(screen.getByText("Test Deploy")).toBeTruthy();
    expect(screen.getByTestId("deployment-form-dialog")).toBeTruthy();
  });

  it("shows a readable delete failure and keeps the confirmation open", async () => {
    mockDeleteDeployment.mockRejectedValueOnce(new Error('400: {"detail":"delete refused"}'));
    render(<DeploymentDetail deploymentId="dep1" />);
    await screen.findByText("Test Deploy");
    fireEvent.click(screen.getByText("Delete"));
    fireEvent.click(screen.getByText("Confirm action"));
    expect(await screen.findByText("delete refused")).toBeTruthy();
    expect(screen.getByText("Delete Deployment")).toBeTruthy();
  });

  it("polls for updates at the given interval", async () => {
    vi.useFakeTimers();
    render(<DeploymentDetail deploymentId="dep1" pollIntervalMs={5000} />);
    // Initial fetch on mount
    expect(api.getDeploymentSnapshot).toHaveBeenCalledTimes(1);
    // Advance by one interval
    await act(async () => {
      vi.advanceTimersByTime(5000);
    });
    expect(api.getDeploymentSnapshot).toHaveBeenCalledTimes(2);
    // Advance by another interval
    await act(async () => {
      vi.advanceTimersByTime(5000);
    });
    expect(api.getDeploymentSnapshot).toHaveBeenCalledTimes(3);
    vi.useRealTimers();
  });
});
