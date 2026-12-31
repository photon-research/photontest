// frontend/src/components/live/__tests__/DeploymentDetail.test.tsx

import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, act, fireEvent, within } from "@testing-library/react";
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
  default: (props: { activeFaults: string[] | null }) => <div data-testid="fault-table">Faults:{(props.activeFaults ?? []).join(",")}</div>,
}));
vi.mock("../ReconciliationPanel", () => ({ default: () => <div data-testid="recon" /> }));
vi.mock("../NextOrdersPanel", () => ({ default: (props: { deploymentId: string }) => <div data-testid="next">{props.deploymentId}</div> }));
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
  getFaultTable: async () => (await import("../../../../../backend/tests/fixtures/live_fault_table.json")).default,
  validateDeployment: () => new Promise(() => {}),
  getLiveTrades: vi.fn(),
}));
const csv = vi.hoisted(() => ({ downloadCsv: vi.fn() }));
vi.mock("@/utils/csv", () => csv);

const mockEnableDeployment = vi.fn();
const mockDisableDeployment = vi.fn();
const mockDeleteDeployment = vi.fn();
const storeState: Record<string, unknown> = {};
const mockClearRequestedTab = vi.fn();

vi.mock("@/stores/liveStore", () => ({
  lostSince: (s: Record<string, unknown>) => s.lost ?? null,
  useLiveStore: (selector: (s: Record<string, unknown>) => unknown) => {
    const state = {
      enableDeployment: mockEnableDeployment,
      disableDeployment: mockDisableDeployment,
      deleteDeployment: mockDeleteDeployment,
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

async function openTab(name: string) {
  fireEvent.click(await screen.findByRole("tab", { name: new RegExp(`^${name}`) }));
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

  it("saves the trades as a file and says what is not known", async () => {
    (api.getLiveTrades as ReturnType<typeof vi.fn>).mockResolvedValue({
      columns: ["symbol", "exit_time", "fees"], notes: ["The broker has reported no fee for AAA (1 trade)."],
      rows: [{ symbol: "AAA", exit_time: "2026-12-08 09:30:00", fees: null }, { symbol: "BBB", exit_time: null, fees: 1.5 }],
    });
    render(<DeploymentDetail deploymentId="dep1" />);
    fireEvent.click(await screen.findByText("Strategy trades (CSV)"));
    expect(await screen.findByText("Closed: 1. Still open: 1. The broker has reported no fee for AAA (1 trade).")).toBeTruthy();
    expect(csv.downloadCsv).toHaveBeenCalledWith("trades-Test Deploy.csv", ["symbol", "exit_time", "fees"], [["AAA", "2026-12-08 09:30:00", ""], ["BBB", "", "1.5"]]);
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

  it.each(["active", "disabled", "halted"])("with no answer a book is never called stopped: last known %s", async (state) => {
    (api.getDeploymentSnapshot as ReturnType<typeof vi.fn>).mockResolvedValue({ ...MOCK_SNAPSHOT, deployment: { ...MOCK_DETAIL, state } });
    const { rerender } = render(<DeploymentDetail deploymentId="dep1" />);
    expect(await screen.findByText(state.toUpperCase())).toBeTruthy(); // PhotonLive answered: this is what the book does
    storeState.lost = 1;
    rerender(<DeploymentDetail deploymentId="dep1" pollIntervalMs={60_000} />);
    expect(await screen.findByText(`LAST KNOWN: ${state.toUpperCase()}`)).toBeTruthy();
    expect(screen.queryByText(state.toUpperCase())).toBeNull();
    expect(screen.queryByText(/switched off/)).toBeNull();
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

    expect(await screen.findByText("REAL MONEY")).toBeTruthy();
    fireEvent.click(screen.getByText("Enable"));
    expect(await screen.findByText("Enable LIVE deployment")).toBeTruthy();
    expect(screen.getByText(/stub \/ paper-main.*REAL orders on the dedicated account/i)).toBeTruthy();
    expect(mockEnableDeployment).not.toHaveBeenCalled();

    fireEvent.click(screen.getByText("Confirm action"));
    await vi.waitFor(() => expect(mockEnableDeployment).toHaveBeenCalledWith("dep1", undefined, undefined));
  });

  it("offers enable (resume) and disable when halted", async () => {
    (api.getDeploymentSnapshot as ReturnType<typeof vi.fn>).mockResolvedValue({
      ...MOCK_SNAPSHOT,
      deployment: { ...MOCK_DETAIL, state: "halted" },
    });
    render(<DeploymentDetail deploymentId="dep1" />);
    expect(await screen.findByText("HALTED")).toBeTruthy();
    expect(screen.getByText("Enable")).toBeTruthy();
    expect(screen.getByText("Disable")).toBeTruthy();
  });

  it("disables only after confirmation and refreshes", async () => {
    mockDisableDeployment.mockResolvedValue(undefined);
    render(<DeploymentDetail deploymentId="dep1" />);
    fireEvent.click(await screen.findByText("Disable"));
    expect(await screen.findByText("Disable deployment")).toBeTruthy();
    expect(mockDisableDeployment).not.toHaveBeenCalled();
    const before = (api.getLiveState as ReturnType<typeof vi.fn>).mock.calls.length;
    fireEvent.click(screen.getByText("Confirm action"));
    await vi.waitFor(() => expect(mockDisableDeployment).toHaveBeenCalledWith("dep1", undefined));
    await vi.waitFor(() =>
      expect((api.getLiveState as ReturnType<typeof vi.fn>).mock.calls.length).toBeGreaterThan(before),
    );
  });

  it("on a phone keeps the day, what is wrong, and Disable", async () => {
    render(<DeploymentDetail deploymentId="dep1" phone />);
    expect(await screen.findByText("Disable")).toBeTruthy();
    expect(screen.getAllByRole("tab")).toHaveLength(2);
    expect(screen.queryByText(/Delete|Enable|CSV/)).toBeNull();
    await openTab("Problems");
    expect(screen.queryByTestId("live-status")).toBeNull(); // the technical panels are for a wide screen
  });

  it("opens on Today, the first tab, with the fault level badge, and passes active faults on", async () => {
    render(<DeploymentDetail deploymentId="dep1" />);
    expect((await screen.findByTestId("today")).textContent).toBe("true:newest");
    expect(screen.getByTestId("next").textContent).toBe("dep1");
    expect(screen.getAllByRole("tab").map((tab) => tab.textContent)).toEqual(["Today", "Positions", "Problems 1", "Log"]);
    expect(await screen.findByText("warning")).toBeTruthy();
    await openTab("Problems");
    expect(screen.getByTestId("live-status")).toBeTruthy();
    expect(screen.getByTestId("alerts-panel").textContent).toBe("AlertsPanel:dep1");
    expect(screen.getByTestId("fault-table").textContent).toBe("Faults:symbol_data_stale:SOLUSDT");
  });

  it.each<[string, object, string, RegExp | null, boolean]>([
    ["nothing", { faults: [] }, "Problems", /^Now: no problem\.$/, false],
    ["a report only", { faults: ["cycle_slow"], level: "info" }, "Problems", /^Now: no problem\.$/, false],
    ["a warning", {}, "Problems 1", /^Now: symbol data stale \(SOLUSDT\)\. See Problems$/, false],
    ["a missing stop too", { protection: { authority: "full", symbols: [{ symbol: "ETHUSDT", status: "missing" }] } }, "Problems 2",
      /^Now: no stop at the broker for ETHUSDT, and 1 more\. See Problems$/, true],
    ["a run that decided nothing", { faults: ["engine_cycle_failed"], undecided: "2026-10-06T14:15:00+00:00", level: "degraded" }, "Problems 2",
      /^Now: the run of 2026-10-06 14:15 UTC decided nothing, and 1 more\. See Problems$/, false],
    ["a close whose prices were missing", { faults: ["market_data_incomplete"], undecided: "2026-10-06T19:45:00+00:00", undecided_todo: null, level: "degraded" }, "Problems 2",
      /^Now: the run of 2026-10-06 19:45 UTC decided nothing, and 1 more\. See Problems$/, false],
    ["a dead close run", { faults: ["close_run_lost"], undecided: "2026-10-06T19:45:00+00:00", undecided_todo: "Its planned sales may not have been sent. Look at the open orders first.", level: "degraded" }, "Problems 1",
      /^Now: the run of 2026-10-06 19:45 UTC did not finish\. Its planned sales may not have been sent\. Look at the open orders first\. See Problems$/, false],
    ["a dead close run of a live book", { faults: ["close_run_lost"], undecided: "2026-10-06T19:45:00+00:00", undecided_todo: "Its planned sales may not have been sent.", level: "critical" }, "Problems 1",
      /^Now: the run of 2026-10-06 19:45 UTC did not finish\. Its planned sales/, true],
    ["a critical fault", { faults: ["protection_owner_mismatch:SPY"], level: "critical" }, "Problems 1", /^Now: protection owner mismatch \(SPY\)\./, true],
    ["a halt", { faults: ["operator_halt"], state: "halted", reason: "operator_halt", level: "halt" }, "Problems 1", /^Now: operator halt\./, true],
    ["the kill switch", { faults: [], kill_switch_active: true }, "Problems 1", /^Now: the kill switch is on\./, true],
    ["the kill switch, also as a fault", { faults: ["kill_switch_active"], kill_switch_active: true, state: "halted", reason: "kill_switch_active", level: "halt" }, "Problems 1",
      /^Now: the kill switch is on\./, true],
    ["a book that is off", { faults: [], state: "disabled" }, "Problems", null, false],
  ])("Today and the tab say what is wrong now: %s", async (_, change, tab, line, red) => {
    (api.getLiveState as ReturnType<typeof vi.fn>).mockResolvedValue({ ...MOCK_LIVE_STATE, ...change });
    render(<DeploymentDetail deploymentId="dep1" />);
    await screen.findByTestId("today");
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 30)); });
    const label = screen.getByRole("tab", { name: /^Problems/ });
    expect(label.textContent).toBe(tab);
    expect(label.innerHTML.includes("text-red-400")).toBe(red);
    const now = screen.queryByText(/^Now:/);
    if (line) expect(now?.textContent).toMatch(line); else expect(now).toBeNull();
    if (tab === "Problems") return;
    fireEvent.click(screen.getByRole("button", { name: "See Problems" }));
    await vi.waitFor(() => { // the sentences come with the fault table, read beside the state
      const items = within(screen.getByRole("list", { name: "Problems now" })).getAllByRole("listitem");
      expect(items).toHaveLength(Number(tab.slice(9)));
      for (const item of items) expect(item.textContent).toMatch(/PhotonLive: .+You: (Check|Turn|Look at|Nothing to do|Review|Its planned sales)/);
    });
  });

  it.each<[string, object, RegExp]>([
    ["with the difference", { differences: [{ symbol: "SPY", say: ["They differ by 2 SPY. First look.", "Then this."] }] },
      /You: They differ by 2 SPY\. First look\. Then this\.$/],
    ["from an older server", {}, /You: Look at the book and the broker now\./],
  ])("a symbol held for a difference says what to do: %s", async (_, change, todo) => {
    (api.getLiveState as ReturnType<typeof vi.fn>).mockResolvedValue({ ...MOCK_LIVE_STATE, faults: ["model_broker_drift:SPY"], level: "critical", ...change });
    render(<DeploymentDetail deploymentId="dep1" />);
    fireEvent.click(await screen.findByRole("button", { name: "See Problems" }));
    await vi.waitFor(() => expect(within(screen.getByRole("list", { name: "Problems now" })).getByRole("listitem").textContent).toMatch(todo));
  });

  it("says nothing about now from an old answer", async () => {
    const read = api.getLiveState as ReturnType<typeof vi.fn>;
    read.mockResolvedValueOnce(MOCK_LIVE_STATE).mockRejectedValue(new Error("no answer"));
    render(<DeploymentDetail deploymentId="dep1" pollIntervalMs={300} />);
    expect(await screen.findByText(/^Now: symbol data stale/)).toBeTruthy();
    expect(await screen.findByText("Now: not known, PhotonLive gave no answer.")).toBeTruthy();
    expect(screen.getByRole("tab", { name: "Problems" })).toBeTruthy(); // no number from before
  });

  it("shows a visible error when the live state cannot be read", async () => {
    (api.getLiveState as ReturnType<typeof vi.fn>).mockRejectedValue(new Error("daemon 503"));
    render(<DeploymentDetail deploymentId="dep1" />);
    await openTab("Problems");
    expect(await screen.findByText(/What is wrong now is not known: daemon 503/)).toBeTruthy();
  });

  it("shows the account-state snapshot first in Positions", async () => {
    render(<DeploymentDetail deploymentId="dep1" />);
    await openTab("Positions");
    expect((await screen.findByTestId("account-state")).textContent).toBe("AccountState:dep1:latest");
    // Positions and orders come from the snapshot only, not from separate reads.
    expect(screen.queryByText("No open positions")).toBeNull();
    expect(screen.queryByText("No open orders")).toBeNull();
  });

  it("opens the tab and digest day a link asked for", async () => {
    Object.assign(storeState, { requestedTab: "Positions", accountStateDate: "2026-10-06" });
    render(<DeploymentDetail deploymentId="dep1" />);
    expect((await screen.findByTestId("account-state")).textContent).toBe("AccountState:dep1:2026-10-06");
    expect(screen.getByRole("tab", { name: "Positions" }).getAttribute("aria-selected")).toBe("true");
    // Picking another view ends the link's request.
    await openTab("Problems");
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
    await openTab("Log");
    expect(await screen.findByText("No runs yet")).toBeTruthy();
    expect(screen.getByTestId("audit")).toBeTruthy();
  });

  it("renders the Delete button", async () => {
    render(<DeploymentDetail deploymentId="dep1" />);
    expect(await screen.findByText("Delete")).toBeTruthy();
  });

  it("says that the book trades the account alone at its start, not above every page", async () => {
    (api.getDeploymentSnapshot as ReturnType<typeof vi.fn>).mockResolvedValue({
      ...MOCK_SNAPSHOT, deployment: { ...MOCK_DETAIL, state: "disabled", portfolio_ref: "/srv/kept/0c1d/dip.rts" } });
    render(<DeploymentDetail deploymentId="dep1" />);
    expect(await screen.findByText("dip.rts · stub · paper-main")).toBeTruthy(); // where the server keeps it is in the title
    expect(screen.queryByText(/trades this account alone/)).toBeNull();
    fireEvent.click(screen.getByText("Enable"));
    expect(screen.getByText(/This book trades this account alone\./)).toBeTruthy();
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
    await openTab("Positions");
    // Wait for detail to load
    await screen.findByText("Test Deploy");
    expect(screen.getByTestId("account-state")).toBeTruthy();
    expect(screen.getByTestId("equity-chart")).toBeTruthy();
    expect(screen.getByTestId("position-table")).toBeTruthy();
  });

  it("fetches snapshot with correct deploymentId on mount", () => {
    render(<DeploymentDetail deploymentId="dep1" />);
    expect(api.getDeploymentSnapshot).toHaveBeenCalledWith("dep1");
    expect(api.listDeploymentRuns).toHaveBeenCalledWith("dep1", 10);
    expect(api.getOperatorWorkspace).toHaveBeenCalledWith("dep1");
  });

  it("renders broker-truth operator evidence", async () => {
    render(<DeploymentDetail deploymentId="dep1" />);
    await openTab("Positions");
    expect(await screen.findByText("What the broker says right now")).toBeTruthy();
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
    await openTab("Positions");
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
    fireEvent.click(screen.getByText("Delete"));
    expect(screen.getByTestId("confirm-dialog")).toBeTruthy();
    expect(await screen.findByText(/temporary poll failure/)).toBeTruthy();

    expect(screen.getByText("Test Deploy")).toBeTruthy();
    expect(screen.getByTestId("confirm-dialog")).toBeTruthy();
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
