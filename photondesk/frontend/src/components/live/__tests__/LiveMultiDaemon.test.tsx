// Several named daemons (T7), the overview across them, disabled hidden by
// default, per-sleeve P&L (T4) and the daemon parameter on API calls.
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, fireEvent, within } from "@testing-library/react";
import { useLiveStore } from "@/stores/liveStore";
import type { LiveOverview, SleevePnl, DeploymentSummary } from "@/types/live";

vi.mock("@/api/live", () => ({
  setLiveDaemon: vi.fn(),
  listDaemons: vi.fn(),
  getLiveOverview: vi.fn(),
  getLiveStatus: vi.fn(),
  listDeployments: vi.fn(),
  getSleevePnl: vi.fn(),
}));
import * as api from "@/api/live";
import LiveOverviewView from "../LiveOverview";
import DeploymentList from "../DeploymentList";
import SleevePnlPanel from "../SleevePnlPanel";

const unproven = { available: false, reason: "broker alpaca is not PhotonOMS", source: null };
const OVERVIEW: LiveOverview = {
  daemons: [
    { name: "crypto", url: "http://127.0.0.1:18765", available: true, error: null, kill_switch_active: false, deployments: [
      { deployment_id: "h1", name: "crypto", mode: "paper", state: "active", broker_ref: "alpaca", level: "ok",
        last_run_at: "2026-11-16T14:15:00Z", last_run_status: "completed", next_cycle_due_at: "2026-11-16T20:45:00Z", pnl: unproven },
    ] },
    { name: "dip", url: "http://127.0.0.1:18766", available: true, error: null, kill_switch_active: false, deployments: [
      { deployment_id: "d1", name: "dip", mode: "paper", state: "active", broker_ref: "oms_dip", level: "warning",
        last_run_at: null, last_run_status: null, next_cycle_due_at: null,
        pnl: { available: true, reason: null, source: "photonoms", currency: "USD",
               day: { value: -28.64, pct: -0.000208 }, since_start: { value: -28.64, pct: -0.000208 } } },
      { deployment_id: "old", name: "dip_exh", mode: "paper", state: "disabled", broker_ref: "oms_dip_exh", level: "ok",
        last_run_at: null, last_run_status: null, next_cycle_due_at: null, pnl: { available: false, reason: "deployment disabled", source: null } },
    ] },
    { name: "ibkr", url: "http://127.0.0.1:18767", available: false, error: "live daemon unavailable: refused", kill_switch_active: null, deployments: [] },
  ],
};

beforeEach(() => {
  vi.clearAllMocks();
  useLiveStore.setState({
    daemons: [], selectedDaemon: null, view: null, overview: null, overviewError: null, showDisabled: false,
    status: null, deployments: [], selectedDeploymentId: null, loading: false, error: null,
  });
  vi.mocked(api.getLiveStatus).mockResolvedValue({ available: true, kill_switch_active: false, deployment_count: 1,
    active_deployment_count: 1, alert_count: 0, daemon_url: "x" });
  vi.mocked(api.listDeployments).mockResolvedValue([]);
});
afterEach(() => vi.useRealTimers());

describe("live daemons", () => {
  it("several daemons open on the overview; one daemon keeps the daemon view", async () => {
    vi.mocked(api.listDaemons).mockResolvedValue([
      { name: "crypto", url: "a", photonoms: false }, { name: "dip", url: "b", photonoms: true }]);
    await useLiveStore.getState().fetchDaemons();
    expect(useLiveStore.getState().view).toBe("overview");
    expect(useLiveStore.getState().selectedDaemon).toBe("crypto");
    expect(api.setLiveDaemon).toHaveBeenCalledWith("crypto");

    useLiveStore.setState({ view: null, selectedDaemon: null });
    vi.mocked(api.listDaemons).mockResolvedValue([{ name: "default", url: "a", photonoms: false }]);
    await useLiveStore.getState().fetchDaemons();
    expect(useLiveStore.getState().view).toBe("daemon");
  });

  it("selecting a daemon points every call at it and resets the selection", () => {
    useLiveStore.setState({ selectedDaemon: "crypto", selectedDeploymentId: "h1", deployments: [] });
    useLiveStore.getState().openDeployment("dip", "d1");
    const s = useLiveStore.getState();
    expect(api.setLiveDaemon).toHaveBeenCalledWith("dip");
    expect(s.selectedDaemon).toBe("dip");
    expect(s.selectedDeploymentId).toBe("d1");
    expect(s.view).toBe("daemon");
    expect(api.listDeployments).toHaveBeenCalled();
  });

  it("overview lists every daemon's deployments with day P&L, hides disabled and opens a row", () => {
    useLiveStore.setState({ overview: OVERVIEW, view: "overview" });
    render(<LiveOverviewView />);
    const table = screen.getByRole("grid", { name: "Deployments across daemons" });
    expect(within(table).getAllByText("crypto").length).toBe(2); // daemon and deployment name
    expect(within(table).queryByText("dip_exh")).toBeNull();
    expect(table.textContent).toContain("-28.64 USD");
    expect(table.textContent).toContain("(-0.021%)");
    expect(within(table).getAllByText("unavailable")[0].getAttribute("title")).toBe("broker alpaca is not PhotonOMS");
    expect(screen.getByRole("alert").textContent).toContain("Daemon ibkr");
    fireEvent.click(screen.getByLabelText(/Show disabled \(1 hidden\)/));
    expect(within(table).getByText("dip_exh")).toBeTruthy();
    fireEvent.click(within(table).getAllByText("-28.64 USD")[0]);
    expect(useLiveStore.getState().selectedDaemon).toBe("dip");
    expect(useLiveStore.getState().selectedDeploymentId).toBe("d1");
  });

  it("deployment list hides disabled deployments unless asked", () => {
    const base = { portfolio_ref: "p", broker_ref: "oms", mode: "paper", schedule_rule: "x", tags: [],
      last_run_at: null, last_run_status: null, created_at: "", updated_at: "" };
    useLiveStore.setState({ deployments: [
      { ...base, deployment_id: "d1", name: "dip", state: "active" },
      { ...base, deployment_id: "o1", name: "dip_exh", state: "disabled" },
    ] as DeploymentSummary[] });
    render(<DeploymentList />);
    expect(screen.getByText("dip")).toBeTruthy();
    expect(screen.queryByText("dip_exh")).toBeNull();
    fireEvent.click(screen.getByLabelText("Show disabled (1)"));
    expect(screen.getByText("dip_exh")).toBeTruthy();
  });
});

describe("SleevePnlPanel", () => {
  it("shows each sleeve's positions, today, since start and trades, labelled as computed", async () => {
    const data: SleevePnl = {
      deployment_id: "d1", currency: "USD", basis: "computed here from fill allocations", day_start: "2026-11-16T00:00:00Z",
      marks_observed_at: "2026-11-16T15:00:00Z", model_observed_at: "2026-11-16T14:15:00Z", capital: 1000,
      skipped_fills: 0, fill_count: 3, other_fee_currencies: [], book: unproven,
      check: { sleeves_since_start: 169.5, book_since_start: 30, residual: -139.5, basis: "book minus sleeves" },
      sleeves: [
        { sleeve: "SleeveA", positions: 1, gross_value: 720, today: null, today_pct: null,
          today_reasons: ["carried from before today: prior close unavailable"], since_start: 160, since_start_pct: 0.16,
          realized: 40, unrealized: 120, fees: 0, trades: 2, trades_today: 1, symbols: [
            { symbol: "AAA", quantity: 6, model_quantity: 6, avg_cost: 100, mark: 120, unrealized: 120, realized: 40, fees: 0,
              today: null, today_basis: "carried from before today: prior close unavailable", since_start: 160, fills: 2, fills_today: 1 }] },
        { sleeve: "SleeveB", positions: 1, gross_value: 260, today: 9.5, today_pct: 0.0095, today_reasons: [],
          since_start: 9.5, since_start_pct: 0.0095, realized: 0, unrealized: 10, fees: 0.5, trades: 1, trades_today: 1, symbols: [] },
      ],
    };
    vi.mocked(api.getSleevePnl).mockResolvedValue(data);
    render(<SleevePnlPanel deploymentId="d1" />);
    const table = await screen.findByRole("grid", { name: "By strategy since the start" });
    expect(screen.getByText(/Computed by PhotonDesk/)).toBeTruthy();
    expect(table.textContent).toContain("+160.00");
    expect(table.textContent).toContain("(+16.00%)");
    expect(table.textContent).toContain("+9.50");
    expect(table.textContent).toContain("2 (1)");
    expect(within(table).getAllByText("unavailable")[0].getAttribute("title")).toContain("prior close unavailable");
    expect(screen.getByTestId("sleeve-check").textContent).toContain("-139.50");
    fireEvent.click(within(table).getByText("SleeveA"));
    expect(await screen.findByRole("grid", { name: "SleeveA symbols" })).toBeTruthy();
  });
});
