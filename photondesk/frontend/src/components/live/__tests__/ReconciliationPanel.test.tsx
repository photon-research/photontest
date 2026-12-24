import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, within, act } from "@testing-library/react";
import ReconciliationPanel from "../ReconciliationPanel";
import PaperResultsPanel from "../PaperResultsPanel";
// Produced by daily_report/write_tables and checked against the actual backend API.
import day3 from "../../../../../backend/tests/fixtures/live_reports/2026-10-03.api.json";
import day4 from "../../../../../backend/tests/fixtures/live_reports/2026-10-04.api.json";
import day5 from "../../../../../backend/tests/fixtures/live_reports/2026-10-05.api.json";
import paper from "../../../../../backend/tests/fixtures/live_reports/paper-results.api.json";

vi.mock("../LiveVsBacktestChart", () => ({
  default: (props: { title: string; points: unknown[] }) => <div data-testid="chart" data-points={JSON.stringify(props.points)}>{props.title}:{props.points.length}</div>,
}));
vi.mock("@/api/live", () => ({ listDailyReports: vi.fn(), getDailyReport: vi.fn(), getPaperResults: vi.fn() }));
import * as api from "@/api/live";
const REPORTS = [day3, day4, day5];
const LISTING = {
  configured: true, directory: "/data/reports", schema: "photontest.live-daily-report.v1",
  reports: REPORTS.map((r) => ({ date: r.date, summary: r.summary, coverage: r.tables.coverage[0].status, error: null })),
};

describe("ReconciliationPanel", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    (api.listDailyReports as ReturnType<typeof vi.fn>).mockResolvedValue(LISTING);
    (api.getDailyReport as ReturnType<typeof vi.fn>).mockImplementation(async (_id: string, date: string) => REPORTS.find((r) => r.date === date));
  });
  it("renders producer evidence with owner estimates, ordered sensitivities and currency-separated costs", async () => {
    render(<ReconciliationPanel deploymentId="dep-demo" />);
    expect(await screen.findByText(day5.summary)).toBeTruthy();
    expect(api.getDailyReport).toHaveBeenCalledWith("dep-demo", "2026-10-05");
    expect(screen.getByTestId("chart").textContent).toBe("Cycle equity: live observation vs model:2");
    expect(JSON.parse(screen.getByTestId("chart").getAttribute("data-points")!)).toEqual([
      { ts: "2026-10-05T00:00:00+00:00", live: 1010, backtest: 1010 },
      { ts: "2026-10-05T12:00:00+00:00", live: 1010, backtest: 1010 },
    ]);
    const equity = screen.getByRole("grid", { name: "Equity evidence" });
    expect(within(equity).getAllByRole("row")).toHaveLength(5);
    expect(within(equity).getAllByText("1010")).toHaveLength(4);
    expect(within(equity).getAllByText("810")).toHaveLength(4);
    expect(within(equity).getAllByText("model terminal free cash; snapshot cash at observation, no FX conversion")).toHaveLength(2);
    const positions = screen.getByRole("grid", { name: "Position drift" });
    expect(within(positions).getAllByRole("row")).toHaveLength(day5.tables.positions.length + 1);
    expect(within(positions).getByText("Owner estimate qty")).toBeTruthy();
    expect(within(positions).queryByText("Broker qty")).toBeNull();
    expect(within(positions).getAllByText("recorded owner estimate")).toHaveLength(2);
    expect(screen.getByText(/Physical broker quantity and value drift are unavailable/)).toBeTruthy();
    const drift = screen.getByRole("grid", { name: "Ordered sensitivities" });
    expect(within(drift).getAllByRole("row")).toHaveLength(day5.tables.drift.length + 1);
    expect(within(drift).getAllByText("NOT_PROVEN")).toHaveLength(2);
    expect(within(drift).queryByText("Equity effect")).toBeNull();
    expect(screen.getByText(/do not establish unique causal attribution or dollar effects/)).toBeTruthy();
    expect(screen.getByText(/Coverage: NOT_PROVEN/)).toBeTruthy();
    const fills = screen.getByRole("grid", { name: "Fills and slippage" });
    expect(within(fills).getAllByRole("row")).toHaveLength(day5.tables.fills.length + 1);
    expect(within(fills).getByText("200")).toBeTruthy();
    expect(screen.getByRole("grid", { name: "Missed or partial fill groups" })).toBeTruthy();
    const fees = screen.getByRole("grid", { name: "Fees by currency" });
    expect(within(fees).getByText("EUR")).toBeTruthy();
    expect(within(fees).getByText("USD")).toBeTruthy();
    expect(screen.getByText(/Daily returns unavailable: no day-start equity/)).toBeTruthy();
  });
  it("clears the previous report and ignores a superseded day's response", async () => {
    render(<ReconciliationPanel deploymentId="dep-demo" />);
    await screen.findByText(day5.summary);
    let finishOld!: (value: Awaited<ReturnType<typeof api.getDailyReport>>) => void;
    let finishNew!: (value: Awaited<ReturnType<typeof api.getDailyReport>>) => void;
    vi.mocked(api.getDailyReport)
      .mockImplementationOnce(() => new Promise((resolve) => { finishOld = resolve; }))
      .mockImplementationOnce(() => new Promise((resolve) => { finishNew = resolve; }));
    fireEvent.change(screen.getByLabelText("Day"), { target: { value: day3.date } });
    expect(screen.queryByText(day5.summary)).toBeNull();
    fireEvent.change(screen.getByLabelText("Day"), { target: { value: day4.date } });
    await act(async () => { finishNew(day4); });
    expect(screen.getByText(day4.summary)).toBeTruthy();
    await act(async () => { finishOld(day3); });
    expect(screen.queryByText(day3.summary)).toBeNull();
    expect(screen.getByText(day4.summary)).toBeTruthy();
  });
  it("ignores a superseded deployment's report listing", async () => {
    let finishOld!: (value: Awaited<ReturnType<typeof api.listDailyReports>>) => void;
    vi.mocked(api.listDailyReports)
      .mockImplementationOnce(() => new Promise((resolve) => { finishOld = resolve; }))
      .mockResolvedValueOnce({ ...LISTING, reports: [] });
    const view = render(<ReconciliationPanel deploymentId="old" />);
    view.rerender(<ReconciliationPanel deploymentId="new" />);
    await screen.findByText("No daily report for this deployment yet.");
    await act(async () => { finishOld(LISTING); });
    expect(api.getDailyReport).not.toHaveBeenCalled();
    expect(screen.getByText("No daily report for this deployment yet.")).toBeTruthy();
  });
  it("switches day and exposes observation timing uncertainty", async () => {
    render(<ReconciliationPanel deploymentId="dep-demo" />);
    await screen.findByText(day5.summary);
    fireEvent.change(screen.getByLabelText("Day"), { target: { value: "2026-10-04" } });
    expect(await screen.findByText(day4.summary)).toBeTruthy();
    const equity = screen.getByRole("grid", { name: "Equity evidence" });
    expect(within(equity).getAllByText("NOT_PROVEN")).toHaveLength(4);
    expect(screen.getByText(/observations can precede model bar closes/)).toBeTruthy();
  });
  it("explains how to configure report storage", async () => {
    (api.listDailyReports as ReturnType<typeof vi.fn>).mockResolvedValue({ ...LISTING, configured: false, directory: null, reports: [] });
    render(<ReconciliationPanel deploymentId="dep-demo" />);
    expect(await screen.findByText("PHOTONDESK_LIVE_REPORTS_DIR")).toBeTruthy();
  });

  it("keeps the day selector available when a selected daily report fails", async () => {
    (api.getDailyReport as ReturnType<typeof vi.fn>).mockRejectedValueOnce(new Error("report unavailable"));
    render(<ReconciliationPanel deploymentId="dep-demo" />);
    expect(await screen.findByLabelText("Day")).toBeTruthy();
    expect(await screen.findByText(/Reconciliation report unavailable: report unavailable/)).toBeTruthy();
    expect(screen.getByLabelText("Day")).toBeTruthy();
  });
});

describe("PaperResultsPanel", () => {
  it("renders served producer-derived totals without fabricated returns or cross-currency sums", async () => {
    (api.getPaperResults as ReturnType<typeof vi.fn>).mockResolvedValue(paper);
    render(<PaperResultsPanel deploymentId="dep-demo" />);
    expect(await screen.findByText("66.67 bps")).toBeTruthy();
    expect(screen.getByTestId("paper-trust").textContent).toBe(
      "3 report days: 0 agree with the backtest, 2 differ, 1 not proven · 3 replayed exactly · 2 with other positions · 0 waiting for data · missed runs not known · 0 unreadable reports · 0 halt days");
    expect(screen.getByText("0.6 EUR; 0.3 USD")).toBeTruthy();
    expect(screen.getByText("-1 USD; -0.5 USDT")).toBeTruthy();
    expect(screen.queryByTestId("chart")).toBeNull();
    expect(screen.getAllByText("Unavailable").length).toBeGreaterThan(2);
    const table = screen.getByRole("grid", { name: "Daily reports" });
    expect(within(table).getAllByRole("row")).toHaveLength(4);
    expect(within(table).getAllByText("Not proven")).toHaveLength(4);
    expect(within(table).getAllByText("0.2 EUR; 0.1 USD")).toHaveLength(3);
  });

  it("shows a day without its data as waiting, not as a missed run", async () => {
    const waiting = { ...paper.days[0], date: "2026-10-06", status: "Waiting for data", coverage: null,
      fill_groups: null, missed_partial_groups: null, mean_slippage_bps: null, fees: [], funding: [] };
    (api.getPaperResults as ReturnType<typeof vi.fn>).mockResolvedValue({ ...paper, days: [...paper.days, waiting],
      trust: { ...paper.trust, waiting_days: 1, missed_runs: 0 } });
    render(<PaperResultsPanel deploymentId="dep-demo" />);
    const row = (await screen.findByText("Waiting for data")).closest("tr") as HTMLElement;
    expect(within(row).getByText("2026-10-06")).toBeTruthy();
    expect(within(row).queryByText("0")).toBeNull();
    expect(screen.getByTestId("paper-trust").textContent).toContain("1 waiting for data · 0 missed runs");
  });

  it("shows the missed runs and the waiting day before the first report", async () => {
    (api.getPaperResults as ReturnType<typeof vi.fn>).mockResolvedValue({ ...paper, days: [],
      totals: { ...paper.totals, report_days: 0 }, trust: { ...paper.trust, report_days: 0, waiting_days: 1, missed_runs: 3 } });
    render(<PaperResultsPanel deploymentId="dep-demo" />);
    expect(await screen.findByText(/No daily reports yet/)).toBeTruthy();
    expect(screen.getByTestId("paper-trust").textContent).toContain("1 waiting for data · 3 missed runs");
  });
});
