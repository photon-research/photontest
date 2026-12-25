import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, fireEvent, within, act } from "@testing-library/react";
import AccountStatePanel from "../AccountStatePanel";
import type { AccountState } from "@/types/live";
// The stub daemon's AccountState fixtures (schema 1); the backend test checks the
// proxy passes them through unchanged.
import latestFixture from "../../../../../backend/tests/fixtures/account_state/latest.json";
import dailyFixture from "../../../../../backend/tests/fixtures/account_state/daily-2026-10-06.json";

vi.mock("@/api/live", () => ({ getAccountState: vi.fn(), listAccountStateDays: vi.fn(), getBookPnl: vi.fn() }));
import * as api from "@/api/live";

const latest = latestFixture as unknown as AccountState;
const daily = dailyFixture as unknown as AccountState;
const getAccountState = api.getAccountState as ReturnType<typeof vi.fn>;
const listDays = api.listAccountStateDays as ReturnType<typeof vi.fn>;
const getBookPnl = api.getBookPnl as ReturnType<typeof vi.fn>;
const BROKER_UNPROVEN = { available: false, reason: "broker alpaca is not PhotonOMS", source: null };

/** No account observation at all: every account-derived value is unavailable. */
function unavailableSnapshot(): AccountState {
  const s = structuredClone(latest);
  s.time.account_observed_at = null;
  Object.assign(s.capital, { equity: null, available_margin: null, initial_margin_used: null, cash_by_currency: {} });
  Object.assign(s.exposure, {
    gross_notional: null, net_notional: null, gross_to_equity: null, net_to_equity: null,
    known_gross_by_currency: {}, known_net_by_currency: {}, coverage: "NOT_PROVEN",
    missing_reasons: ["physical positions observation unavailable"],
  });
  s.physical_positions = [];
  s.standing_orders = [];
  s.strategy_positions = [];
  s.position_drift = [];
  s.protection.symbols = [];
  s.pnl.broker_unrealized.value = null;
  s.pnl.equity_change = { ...s.pnl.equity_change, value: null, coverage: "NOT_PROVEN", missing_reasons: ["compatible equity anchors unavailable"] };
  s.freshness.account = { observed_at: null, status: "unavailable", missing_reasons: ["account observation time unavailable"] };
  s.freshness.model = { observed_at: null, status: "unavailable", missing_reasons: ["model observation time unavailable"] };
  s.freshness.protection = { observed_at: null, status: "unavailable", missing_reasons: ["protection observation time unavailable"] };
  return s;
}

function renderPanel(date: string | null = null, onDateChange = vi.fn(), pollIntervalMs = 30_000) {
  render(<AccountStatePanel deploymentId="dep-demo" date={date} onDateChange={onDateChange} pollIntervalMs={pollIntervalMs} />);
  return onDateChange;
}

const card = (title: string) => screen.getByRole("heading", { name: title }).closest("section") as HTMLElement;

describe("AccountStatePanel", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    getAccountState.mockImplementation(async (_id: string, date?: string | null) => (date ? daily : latest));
    listDays.mockResolvedValue({ configured: true, days: ["2026-10-06", "2026-10-05"] });
    getBookPnl.mockResolvedValue(BROKER_UNPROVEN);
  });
  afterEach(() => vi.useRealTimers());

  it("shows the latest snapshot's values as sent, with PnL totals not proven", async () => {
    renderPanel();
    expect(await screen.findByText(/^As last stored, /)).toBeTruthy();
    expect(getAccountState).toHaveBeenCalledWith("dep-demo", null);
    const capital = card("Capital");
    expect(within(capital).getByText("10,500 USDT")).toBeTruthy();
    expect(within(capital).getByText("8,000 USDT")).toBeTruthy();
    // Binance has no buying power figure: unavailable, not zero.
    expect(within(capital).getByText("Buying power").nextElementSibling?.textContent).toBe("unavailable");
    expect(within(capital).getByTitle("observed native wallet balances")).toBeTruthy();
    expect(within(capital).getByText("0.05 BNB")).toBeTruthy();

    const exposure = card("Exposure");
    expect(within(exposure).getByText("All positions together").nextElementSibling?.textContent).toBe("6,698 USDT");
    expect(within(exposure).getByText("63.79%")).toBeTruthy();

    const pnl = card("Profit");
    expect(within(pnl).getAllByText("Not known")).toHaveLength(2);
    expect(within(pnl).getAllByText("non-trade cash flows unavailable")).toHaveLength(2);
    expect(within(pnl).getByText("191 USDT")).toBeTruthy();
    expect(within(pnl).getByText("500 USDT")).toBeTruthy();
    expect(within(pnl).getByTitle(/observation-to-observation equity change; not net PnL/)).toBeTruthy();
    expect(within(pnl).getByText("Closed profit (broker)").nextElementSibling?.textContent).toMatch(/^unavailable/);

    const physical = screen.getByRole("grid", { name: "Physical positions" });
    expect(within(physical).getAllByRole("row")).toHaveLength(latest.physical_positions.length + 1);
    expect(within(physical).getByRole("row", { name: /XRPUSDT.*short.*-1200/ })).toBeTruthy();
    expect(screen.getByText(/By the book's own count/)).toBeTruthy();
    expect(within(screen.getByRole("grid", { name: "Strategy positions" })).getAllByRole("row")).toHaveLength(latest.strategy_positions.length + 1);
    // One time per row, and no machine words: they are in the tooltips for support.
    const counted = within(screen.getByRole("grid", { name: "Strategy positions" })).getAllByRole("row")[1];
    expect(counted.textContent).toMatch(/\d{4}-\d\d-\d\d \d\d:\d\d UTC$/);
    expect(within(counted).getByTitle(/cycle_model_estimate · run/)).toBeTruthy();
    expect(document.body.textContent).not.toMatch(/cycle_model_estimate|residual|notional|committed owner/i);
    expect(within(screen.getByRole("grid", { name: "Model vs physical positions" })).getByRole("row", { name: /DOGEUSDT.*18000/ })).toBeTruthy();
    expect(within(screen.getByRole("grid", { name: "Standing orders" })).getAllByRole("row")).toHaveLength(latest.standing_orders.length + 1);
    expect(within(screen.getByRole("grid", { name: "Account protection" })).getByRole("row", { name: /SOLUSDT.*Set again after the fill/ })).toBeTruthy();
    expect(screen.getByTitle(/stored protection pass; not a fresh broker verification/)).toBeTruthy();

    // No fills recorded today, and the collection does not prove a zero-activity day.
    expect(screen.getByText(/No fills stored\. Whether there were any is not known\./)).toBeTruthy();

    const freshness = screen.getByRole("table", { name: "Freshness" });
    expect(within(freshness).getByRole("row", { name: /Funding collection.*failed.*funding income request timed out/ })).toBeTruthy();
    expect(within(screen.getByRole("grid", { name: "Faults (last stored result)" })).getByRole("row", { name: /symbol_data_stale:SOLUSDT/ })).toBeTruthy();
    const emailDelivery = within(screen.getByRole("table", { name: "Delivery health" })).getByRole("row", { name: /email/ });
    expect(emailDelivery.textContent).toMatch(/retry 1.*dead 1/);
    expect(emailDelivery.textContent).not.toContain("last_attempt_id");
    expect(screen.getByText(/dep-demo 2026-10-06 NOT_PROVEN/)).toBeTruthy();
  });

  it("shows a dated digest snapshot as sent, with its day and observation time, and does not poll it", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    renderPanel("2026-10-06", vi.fn(), 1000);
    expect(await screen.findByText(/The report of 2026-10-06, as it was sent/)).toBeTruthy();
    expect(getAccountState).toHaveBeenCalledWith("dep-demo", "2026-10-06");
    expect(within(card("Time")).getByText("Reporting day (UTC)")).toBeTruthy();
    expect(within(card("Time")).getByText("Account observed").nextElementSibling?.textContent).toBe("2026-10-06 01:10 UTC · 2026-10-06T01:10:00Z");
    expect(within(card("Capital")).getByText("10,300 USDT")).toBeTruthy();
    expect(within(screen.getByRole("grid", { name: "Fills" })).getAllByRole("row")).toHaveLength(daily.activity.fills.length + 1);
    expect(screen.getByRole("grid", { name: "Requests after the observation" })).toBeTruthy();
    expect(screen.getByText(/the broker has not listed them yet/)).toBeTruthy();
    expect(screen.getByText(/Something was filled after the broker was read/)).toBeTruthy();
    const calls = getAccountState.mock.calls.length;
    await act(async () => { vi.advanceTimersByTime(5000); });
    expect(getAccountState.mock.calls.length).toBe(calls);
  });

  it("polls the latest snapshot", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    renderPanel(null, vi.fn(), 1000);
    await screen.findByText(/^As last stored, /);
    const calls = getAccountState.mock.calls.length;
    await act(async () => { vi.advanceTimersByTime(3000); });
    expect(getAccountState.mock.calls.length).toBeGreaterThanOrEqual(calls + 3);
  });

  it("never shows missing account data as zero, empty or healthy", async () => {
    getAccountState.mockResolvedValue(unavailableSnapshot());
    renderPanel();
    await screen.findByText(/^As last stored, /);
    expect(screen.queryByText("No open positions.")).toBeNull();
    expect(screen.queryByText("No open orders.")).toBeNull();
    expect(screen.queryByText("No position needs a stop.")).toBeNull();
    expect(screen.queryByText("No strategy holds anything.")).toBeNull();
    expect(screen.getByText("Positions at the broker:", { exact: false, selector: "div" }).textContent).toMatch(/^Positions at the broker: not known/);
    expect(screen.getByText("Open orders:", { exact: false, selector: "div" }).textContent).toMatch(/^Open orders: not known/);
    expect(screen.getByText("Stops:", { exact: false, selector: "div" }).textContent).toMatch(/^Stops: not known/);
    expect(screen.getByText("Positions of each strategy:", { exact: false, selector: "div" }).textContent).toMatch(/^Positions of each strategy: not known/);
    const capital = card("Capital");
    expect(within(capital).getByText("Equity").nextElementSibling?.textContent).toBe("unavailable");
    expect(within(capital).queryByText(/^0(\.0+)? USDT$/)).toBeNull();
    expect(within(card("Exposure")).getByText("Together / equity").nextElementSibling?.textContent).toBe("unavailable");
    expect(within(card("Profit")).getByText("Equity change").nextElementSibling?.textContent).toMatch(/^unavailable/);
  });

  it("shows a missing digest day as an error, not the latest account", async () => {
    getAccountState.mockImplementation(async (_id: string, date?: string | null) => {
      if (date) throw new Error('404: {"detail":"No saved account state for 2026-01-01"}');
      return latest;
    });
    renderPanel("2026-01-01");
    expect(await screen.findByText(/Daily digest snapshot for 2026-01-01 unavailable: No saved account state for 2026-01-01/)).toBeTruthy();
    expect(screen.queryByRole("heading", { name: "Capital" })).toBeNull();
    expect(getAccountState).not.toHaveBeenCalledWith("dep-demo", null);
  });

  it("refuses to show a snapshot for another day or deployment than asked", async () => {
    getAccountState.mockResolvedValue(latest);
    renderPanel("2026-10-06");
    expect(await screen.findByText(/Snapshot not shown: asked for the 2026-10-06 digest/)).toBeTruthy();
    expect(screen.queryByRole("heading", { name: "Capital" })).toBeNull();
  });

  it("offers latest and the saved digest days, including a linked day not in the listing", async () => {
    const onDateChange = renderPanel("2026-09-30");
    const select = await screen.findByRole("combobox", { name: "Account state snapshot" });
    await screen.findByRole("option", { name: "Report of 2026-10-05" });
    expect(within(select).getAllByRole("option").map((o) => o.textContent)).toEqual([
      "Latest", "Report of 2026-09-30", "Report of 2026-10-06", "Report of 2026-10-05",
    ]);
    fireEvent.change(select, { target: { value: "2026-10-05" } });
    expect(onDateChange).toHaveBeenCalledWith("2026-10-05");
    fireEvent.change(select, { target: { value: "" } });
    expect(onDateChange).toHaveBeenCalledWith(null);
  });

  it("warns when the daemon sends another schema version", async () => {
    getAccountState.mockResolvedValue({ ...latest, schema_version: 2 });
    renderPanel();
    expect(await screen.findByText(/built for account-state schema 1; the daemon sent 2/)).toBeTruthy();
  });

  it("shows day and since-start $ and % from the PhotonOMS book in latest mode", async () => {
    getBookPnl.mockResolvedValue({
      available: true, reason: null, source: "photonoms", book: "dip", currency: "USD",
      session: "2026-11-16", live: true, equity: 1030, capital: 1000,
      day: { value: 20, pct: 20 / 1010 }, day_net: { value: 20.5, pct: 20.5 / 1010 }, fees_day: 0,
      since_start: { value: 30, pct: 0.03 }, unmarked: [], basis: "PhotonOMS book", history: [],
    });
    renderPanel();
    const rows = await screen.findByTestId("book-pnl");
    expect(rows.textContent).toContain("+20.00 USD");
    expect(rows.textContent).toContain("(+1.98%)");
    expect(rows.textContent).toContain("+30.00 USD");
    expect(rows.textContent).toContain("(+3.00%)");
    expect(within(card("Profit")).queryByText("Not known")).toBeNull();
  });

  it("keeps PnL not proven with the broker's reason", async () => {
    renderPanel();
    expect(await screen.findByText(/Broker P&L unavailable: broker alpaca is not PhotonOMS/)).toBeTruthy();
    expect(within(card("Profit")).getAllByText("Not known").length).toBe(2);
  });

  it("never asks the broker for a dated digest snapshot", async () => {
    renderPanel("2026-10-06");
    await screen.findByText(/as it was sent/);
    expect(getBookPnl).not.toHaveBeenCalled();
  });
});
