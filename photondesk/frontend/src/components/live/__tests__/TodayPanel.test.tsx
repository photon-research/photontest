import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, within } from "@testing-library/react";
import TodayPanel from "../TodayPanel";
import { ApiError } from "@/api/client";
import type { DayReport, LiveDays, LiveState } from "@/types/live";
// Day files the server's report wrote; tests/test_live_day_files.py checks that it still writes these.
import saved from "../../../../../backend/tests/fixtures/live_days.json";

vi.mock("../LiveVsBacktestChart", () => ({
  default: (props: { points: { ts: string; compared: boolean }[]; selected: string; onPick: (ts: string) => void }) => (
    <button data-testid="chart" data-skipped={props.points.filter((p) => !p.compared).map((p) => p.ts).join()}
      onClick={() => props.onPick("2026-12-09")}>{props.points.length} days, {props.selected}</button>
  ),
}));
vi.mock("../PaperResultsPanel", () => ({ default: () => <div data-testid="reports" /> }));
vi.mock("../SleevePnlPanel", () => ({ default: () => <div data-testid="by-strategy" /> }));
vi.mock("../ReconciliationPanel", () => ({ default: () => <div data-testid="full-report" /> }));
vi.mock("@/api/live", () => ({ getDays: vi.fn(), getDay: vi.fn() }));
import * as api from "@/api/live";

const LIST = saved.index as LiveDays;
const DAYS = saved.days as unknown as Record<string, DayReport>;
const RAN = { last_cycle_completed_at: "2026-12-07T14:15:00+00:00", next_cycle_due_at: "2026-12-08T14:15:00+00:00" } as LiveState;
const show = (props: Partial<Parameters<typeof TodayPanel>[0]> = {}) =>
  render(<TodayPanel deploymentId="dep-demo" active liveState={null} {...props} />);
/** The sentence without its day, which stands in the badge with the word. */
const said = (sentence: string) => sentence.replace(/^\w{3} \d+ \w{3}\. /, "");
const open = async (day: string) => {
  fireEvent.change(await screen.findByLabelText("Day"), { target: { value: day } });
  await screen.findByText(said(DAYS[day].sentence));
};
const amounts = () => within(screen.getByLabelText("What made the gap")).getAllByRole("definition").map((cell) => cell.textContent);

beforeEach(() => {
  vi.clearAllMocks();
  vi.mocked(api.getDays).mockResolvedValue(LIST);
  vi.mocked(api.getDay).mockImplementation(async (_id, day) => {
    if (!DAYS[day]) throw new ApiError(404, JSON.stringify({ detail: "No result for this day yet." }));
    return DAYS[day];
  });
});

describe("TodayPanel", () => {
  it("opens the newest day with its sentence, word and the parts of the gap", async () => {
    show();
    expect(await screen.findByText(said(DAYS["2026-12-16"].sentence))).toBeTruthy();
    expect(screen.getByText(/^\w{3} \d+ \w{3}: OK$/).className).toContain("green");
    expect((screen.getByLabelText("Day") as HTMLSelectElement).value).toBe("2026-12-16");
    expect(amounts()).toEqual(["0.00", "+0.22", "0.00", "0.00", "+1.00", "0.00"]);
    expect(screen.queryByLabelText("Reasons and notes")).toBeNull();
    expect(await screen.findByText(/Amounts in USD. Dividends and funding are not counted/)).toBeTruthy();
  });

  it("shows a Look day with its reason and the owner's note, and an Act day in red", async () => {
    show();
    await open("2026-12-09");
    expect(screen.getByText(/^\w{3} \d+ \w{3}: Look$/).className).toContain("amber");
    expect(await screen.findByText("Note: you traded DDD outside this book")).toBeTruthy();
    expect(screen.getByText(/0\.44% of the account/)).toBeTruthy();
    await open("2026-12-14");
    expect(screen.getByText(/^\w{3} \d+ \w{3}: Act$/).className).toContain("red");
    expect(screen.getByText("AAA: the account holds 223 shares and live wanted 0")).toBeTruthy();
  });

  it("opens a strategy into its positions and trades, and closes it again", async () => {
    show();
    await open("2026-12-14");
    const strategies = await screen.findByRole("grid", { name: "Strategies" });
    expect(within(strategies).getAllByRole("row").slice(1).map((row) => row.textContent)).toEqual([
      "▸ first-392.48+126.08-518.56", "▸ second+1,036.00+1,036.000.00"]);
    fireEvent.click(within(strategies).getByText(/first/));
    const positions = screen.getByRole("grid", { name: "Positions of first" });
    expect(within(positions).getAllByRole("row")[1].textContent).toBe("AAA223223 → 0-392.48-67.90-324.58");
    // Nothing was filled, so there is no live price; that is not the same as an unknown one.
    expect(within(screen.getByRole("grid", { name: "Trades of first" })).getAllByRole("row")[1].textContent).toBe("AAAsell2230—22395.39");
    fireEvent.click(within(strategies).getByText(/first/));
    expect(screen.queryByRole("grid", { name: "Positions of first" })).toBeNull();
  });

  it("says not known where a number is missing, never zero", async () => {
    show();
    await open("2026-12-15");
    expect(amounts()).toEqual(Array(6).fill("not known"));
    const strategies = await screen.findByRole("grid", { name: "Strategies" });
    expect(within(strategies).getAllByRole("row")[1].textContent).toBe("▸ firstnot known+68.54not known");
    fireEvent.click(within(strategies).getByText(/first/));
    expect(screen.getByText("Trades in a stock whose result is not known are not listed.")).toBeTruthy();
  });

  it("does not show a backtest of 0 shares for a book that is not compared yet", async () => {
    const day = DAYS["2026-12-14"];
    const live = <T extends object>(row: T) => ({ ...row, backtest: null, gap: null, model_open: 0, model_end: 0 });
    vi.mocked(api.getDays).mockResolvedValue({ days: [live(LIST.days[5])], since_start: [{ ...LIST.since_start[5], live: 0, backtest: 0, compared: false }] });
    vi.mocked(api.getDay).mockResolvedValue({ ...live(day), mark: "compared again from the live positions here", strategies: day.strategies.map(live), positions: day.positions.map(live), trades: [] });
    show();
    fireEvent.click(within(await screen.findByRole("grid", { name: "Strategies" })).getByText(/first/));
    expect(within(screen.getByRole("grid", { name: "Positions of first" })).getAllByRole("row")[1].textContent)
      .toBe("AAA223not known-392.48not knownnot known");
    expect(screen.getByText("compared again from the live positions here")).toBeTruthy();
    expect(screen.queryByTestId("chart")).toBeNull(); // two lines at zero would be numbers nobody knows
    expect(screen.getByText(/The chart starts with the first day that has both/)).toBeTruthy();
  });

  it("marks the days without a comparison in the chart and opens the day clicked there", async () => {
    show();
    const chart = await screen.findByTestId("chart");
    expect(chart.dataset.skipped).toBe("2026-12-15");
    expect(chart.textContent).toBe("8 days, 2026-12-16");
    fireEvent.click(chart);
    expect(await screen.findByText(said(DAYS["2026-12-09"].sentence))).toBeTruthy();
  });

  it("opens the day a link names, and shows the server's own sentence for a day without a result", async () => {
    show({ linkedDay: "2026-12-13" });
    expect(await screen.findByText("No result for this day yet.")).toBeTruthy();
    expect((screen.getByLabelText("Day") as HTMLSelectElement).value).toBe("2026-12-13");
    await open("2026-12-14");
    expect(screen.queryByText("No result for this day yet.")).toBeNull();
  });

  it.each([
    [{}, /The first one comes with the daily report after this book's first run\.$/],
    [{ liveState: { ...RAN, last_cycle_completed_at: null } }, /first run, which is due 2026-12-08 14:15 UTC\.$/],
    [{ liveState: RAN }, /The first one comes with the next daily report\. If none comes within a day, check/],
    [{ active: false }, /This book is switched off, so no day is coming until you enable it\.$/],
  ])("before the first day says when it comes and why there is none (%#)", async (props, text) => {
    vi.mocked(api.getDays).mockResolvedValue({ days: [], since_start: [] });
    show(props);
    expect((await screen.findByText(/^No result yet\. A day shows here once/)).textContent).toMatch(text);
    expect(screen.queryByLabelText("Day")).toBeNull();
    expect(api.getDay).not.toHaveBeenCalled();
  });

  it.each([
    [new ApiError(404, '{"detail":"Not Found"}'), "Update PhotonLive on the server to see days in money."],
    [new ApiError(404, '{"detail":"Deployment not found"}'), "The days could not be read: Deployment not found"],
    [new ApiError(503, '{"detail":"live daemon unavailable"}'), "Not connected to PhotonLive on the server. The days show here again once it answers."],
    [new TypeError("Failed to fetch"), "Not connected to PhotonLive on the server. The days show here again once it answers."],
  ])("says one plain line when the days cannot be read, and keeps the details (%#)", async (problem, line) => {
    vi.mocked(api.getDays).mockRejectedValue(problem);
    show();
    expect(await screen.findByText(line)).toBeTruthy();
    expect(screen.getByText("Details")).toBeTruthy();
  });

  it("reads the evidence tables only when Details is opened", async () => {
    show();
    await screen.findByTestId("chart");
    expect(screen.queryByTestId("reports")).toBeNull();
    const details = screen.getByText("Details").closest("details") as HTMLDetailsElement;
    details.open = true;
    fireEvent(details, new Event("toggle"));
    expect(screen.getByTestId("reports")).toBeTruthy();
    expect(screen.getByTestId("by-strategy")).toBeTruthy();
    expect(screen.getByTestId("full-report")).toBeTruthy();
  });
});
