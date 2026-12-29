import { describe, it, expect, vi, beforeEach, beforeAll, afterAll } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import TradesTab, { fmtQty, proportionalPadDays } from "../TradesTab";
import type { TradeRecord } from "@/types/run";

// happy-dom reports every element's layout box as 0x0, which would make
// @tanstack/react-virtual render an empty window. Stub offsetHeight so the
// virtualizer has a real viewport (500px scroll container, 25px rows) — this is
// the standard way to test react-virtual. Rows (<tr>) measure as 25px; the
// scroll container (and everything else) reports 500px.
let _restoreOffsetHeight: (() => void) | undefined;
beforeAll(() => {
  const desc = Object.getOwnPropertyDescriptor(HTMLElement.prototype, "offsetHeight");
  Object.defineProperty(HTMLElement.prototype, "offsetHeight", {
    configurable: true,
    get(this: HTMLElement) {
      return this.tagName === "TR" ? 25 : 500;
    },
  });
  _restoreOffsetHeight = () => {
    if (desc) Object.defineProperty(HTMLElement.prototype, "offsetHeight", desc);
    else delete (HTMLElement.prototype as unknown as Record<string, unknown>).offsetHeight;
  };
});
afterAll(() => {
  _restoreOffsetHeight?.();
});

/** Count rendered DATA rows (exclude the virtualizer's aria-hidden spacers). */
function dataRowCount(container: HTMLElement): number {
  return container.querySelectorAll('tbody tr:not([aria-hidden="true"])').length;
}

vi.mock("@/utils/csv", () => ({
  downloadCsv: vi.fn(),
}));

vi.mock("@/stores/annotationStore", () => ({
  useAnnotationStore: () => ({
    annotations: new Map(),
    fetchAnnotations: vi.fn(),
  }),
}));

const getRunBars = vi.fn(() =>
  Promise.resolve({
    symbol: "X",
    bars: [{ time: "2020-01-02", open: 1, high: 2, low: 1, close: 2, volume: 1 }],
  }),
);
const explainTrade = vi.fn(() =>
  Promise.resolve({
    strategy: "Alpha", symbol: "SPY", date: "2020-01-02", decision: "filled", reason: null,
    signal_date: "2020-01-01", allocation_date: "2020-01-02", score: 300, rank: 1, candidates_ranked: 3,
    cutoff_score: 300, setup_skip: { expression: null }, sizing: { sizing_final_shares: 16 },
    entry_stop: null, entry_limit: null, fill: { outcome: "filled", filled_shares: 16, exec_price: 100 },
    blockers: {}, exit: { exit_rule: "bars_held >= 2", exit_stop: "fill_price * 0.9", exit_limit: null, exit_price: 110 },
  }),
);
vi.mock("@/api/runs", () => ({
  getRunBars: (...args: unknown[]) => getRunBars(...(args as [])),
  explainTrade: (...args: unknown[]) => explainTrade(...(args as [])),
}));

// Stub the TradeChart default export so happy-dom never touches the canvas; surface
// the symbol + equityDates it got. resolveTradeTime is re-exported from the REAL
// module via importActual so TradesTab's date resolution uses production logic.
vi.mock("../TradeChart", async () => {
  const actual = await vi.importActual<typeof import("../TradeChart")>("../TradeChart");
  return {
    ...actual,
    default: ({ trade, equityDates }: { trade: { symbol: string } | null; equityDates?: string[] }) => (
      <div data-testid="trade-chart-stub" data-equity-len={equityDates?.length ?? 0}>
        {trade?.symbol}
      </div>
    ),
  };
});

const TRADES: TradeRecord[] = [
  { symbol: "SPY", strategy_name: "Alpha", side: "long", entry_date: "2020-01-02", exit_date: "2020-01-10", entry_price: 100, exit_price: 110, pnl: 1000, pnl_pct: 0.10, bars_held: 6 },
  { symbol: "QQQ", strategy_name: "Alpha", side: "long", entry_date: "2020-01-05", exit_date: "2020-01-15", entry_price: 200, exit_price: 190, pnl: -500, pnl_pct: -0.05, bars_held: 8 },
  { symbol: "IWM", strategy_name: "Beta", side: "short", entry_date: "2020-01-03", exit_date: "2020-01-12", entry_price: 150, exit_price: 140, pnl: 750, pnl_pct: 0.067, bars_held: 7 },
];

// Full ordered date axis (equity_series.dates). Integer indices point into it.
const EQUITY_DATES: string[] = Array.from({ length: 30 }, (_, i) =>
  new Date(Date.UTC(2020, 0, 1 + i)).toISOString().slice(0, 10),
);

// REALISTIC real-backtest shape: integer bar indices + *_idx mirrors.
const REAL_TRADES: TradeRecord[] = [
  {
    symbol: "QQQ", strategy_name: "Alpha", side: "long",
    entry_date: 20, exit_date: 22, entry_date_idx: 20, exit_date_idx: 22,
    entry_price: 200, exit_price: 210, pnl: 1000, pnl_pct: 0.05, bars_held: 2,
  },
];

// X14: the chart window pad scales with the trade's duration (bars_held) so a
// 2-bar scalp and a 200-bar trend trade both get a sensibly proportioned window,
// instead of a fixed 20-day pad that swallows short trades and barely shows long
// ones. Bounded to a min/max so degenerate values stay sane.
describe("proportionalPadDays (X14)", () => {
  it("scales with bars_held (longer trade -> wider pad)", () => {
    expect(proportionalPadDays(100)).toBeGreaterThan(proportionalPadDays(4));
  });

  it("never falls below a minimum pad for tiny/zero/negative trades", () => {
    expect(proportionalPadDays(0)).toBeGreaterThanOrEqual(5);
    expect(proportionalPadDays(1)).toBeGreaterThanOrEqual(5);
    expect(proportionalPadDays(-3)).toBeGreaterThanOrEqual(5);
  });

  it("caps the pad for very long trades", () => {
    expect(proportionalPadDays(100000)).toBeLessThanOrEqual(120);
  });

  it("returns the minimum for a non-finite bars_held (NaN guard)", () => {
    expect(proportionalPadDays(NaN)).toBeGreaterThanOrEqual(5);
  });
});

describe("TradesTab", () => {
  it("marks the trades that were entered on simulated history", () => {
    render(<TradesTab trades={[{ ...TRADES[0], simulated: true }, TRADES[1]]} sessionId="s1" runId="r1" />);
    expect(screen.getAllByTitle("Entered on a simulated price").map((mark) => mark.closest("td")!.textContent)).toEqual(["SPYsimulated"]);
  });

  it("renders table with all trades", () => {
    render(<TradesTab trades={TRADES} sessionId="s1" runId="r1" />);
    expect(screen.getByText("SPY")).toBeTruthy();
    expect(screen.getByText("QQQ")).toBeTruthy();
    expect(screen.getByText("IWM")).toBeTruthy();
  });

  it("shows column headers", () => {
    render(<TradesTab trades={TRADES} sessionId="s1" runId="r1" />);
    expect(screen.getByText("Symbol")).toBeTruthy();
    expect(screen.getByText("Side")).toBeTruthy();
    expect(screen.getByText("Entry")).toBeTruthy();
    expect(screen.getByText("Exit")).toBeTruthy();
    expect(screen.getByText("P&L %")).toBeTruthy();
    expect(screen.getByText("P&L $")).toBeTruthy();
    expect(screen.getByText("Bars")).toBeTruthy();
  });

  it("shows exact timestamps and readable timing bases for modeled daily fills", () => {
    const modeled: TradeRecord[] = [{
      symbol: "COARSE",
      strategy_name: "Daily",
      side: "long",
      entry_date: 4,
      exit_date: 6,
      entry_timestamp: "2025-01-07T08:00:00Z",
      exit_timestamp: "2025-01-08T08:00:00Z",
      entry_timing_basis: "known_daily_open",
      exit_timing_basis: "modeled_daily_range_first_fine_event",
      entry_price: 101,
      exit_price: 103,
      pnl: 2,
      pnl_pct: 0.02,
      bars_held: 2,
    }];
    const { container } = render(<TradesTab trades={modeled} sessionId="s1" runId="r1" />);
    const row = container.querySelector('tbody tr:not([aria-hidden="true"])');
    expect(row?.textContent).toContain("2025-01-07T08:00:00Z");
    expect(row?.textContent).toContain("Known Daily open");
    expect(row?.textContent).toContain("2025-01-08T08:00:00Z");
    expect(row?.textContent).toContain("Modeled Daily range (first fine event)");
  });

  it("shows the trading session's date for intraday trades, with the bar time under it", () => {
    // CME hourly: the Sunday 17:00 bar belongs to Monday's session.
    const dates = ["2025-01-03 15:00:00", "2025-01-05 17:00:00", "2025-01-06 09:00:00"];
    const labels = [20250103, 20250106, 20250106];
    const intraday: TradeRecord[] = [{
      symbol: "ES", strategy_name: "Night", side: "long",
      entry_date: 1, exit_date: 2, entry_date_idx: 1, exit_date_idx: 2,
      entry_price: 100, exit_price: 101, pnl: 50, pnl_pct: 0.01, bars_held: 16,
    }];
    const { container } = render(
      <TradesTab trades={intraday} sessionId="s1" runId="r1" equityDates={dates} sessionLabels={labels} />,
    );
    const cells = container.querySelectorAll('tbody tr:not([aria-hidden="true"]) td');
    const entry = Array.from(cells).find((c) => c.textContent?.includes("17:00"));
    expect(entry?.textContent).toBe("2025-01-062025-01-05 17:00");
    expect(container.textContent).not.toContain("2025-01-05 17:00:00");
  });

  it("keeps civil dates on daily runs", () => {
    const { container } = render(
      <TradesTab trades={REAL_TRADES} sessionId="s1" runId="r1" equityDates={EQUITY_DATES} />,
    );
    const row = container.querySelector('tbody tr:not([aria-hidden="true"])');
    expect(row?.textContent).toContain("2020-01-21");
  });

  it("filters by symbol search", () => {
    render(<TradesTab trades={TRADES} sessionId="s1" runId="r1" />);
    const input = screen.getByPlaceholderText("Filter symbol...");
    fireEvent.change(input, { target: { value: "SPY" } });
    expect(screen.getByText("SPY")).toBeTruthy();
    expect(screen.queryByText("QQQ")).toBeNull();
  });

  it("filters by strategy", () => {
    render(<TradesTab trades={TRADES} sessionId="s1" runId="r1" />);
    const select = screen.getByDisplayValue("All strategies");
    fireEvent.change(select, { target: { value: "Beta" } });
    expect(screen.getByText("IWM")).toBeTruthy();
    expect(screen.queryByText("SPY")).toBeNull();
  });

  it("toggles winners only", () => {
    render(<TradesTab trades={TRADES} sessionId="s1" runId="r1" />);
    fireEvent.click(screen.getByText("Winners"));
    expect(screen.getByText("SPY")).toBeTruthy();
    expect(screen.getByText("IWM")).toBeTruthy();
    expect(screen.queryByText("QQQ")).toBeNull();
  });

  it("toggles losers only", () => {
    render(<TradesTab trades={TRADES} sessionId="s1" runId="r1" />);
    fireEvent.click(screen.getByText("Losers"));
    expect(screen.getByText("QQQ")).toBeTruthy();
    expect(screen.queryByText("SPY")).toBeNull();
  });

  it("names the account's currency in the heads, and no dollar", () => {
    render(<TradesTab trades={TRADES} sessionId="s1" runId="r1" currency="EUR" />);
    for (const head of ["Entry price", "Exit price", "P&L EUR"]) expect(screen.getByText(head)).toBeTruthy();
    expect(screen.queryByText(/\$/)).toBeNull();
  });

  it("sorts by column on header click", () => {
    const { container } = render(<TradesTab trades={TRADES} sessionId="s1" runId="r1" />);
    // Click P&L $ header to sort
    fireEvent.click(screen.getByText("P&L $"));
    const rows = container.querySelectorAll('tbody tr:not([aria-hidden="true"])');
    // After ascending sort: -500, 750, 1000
    const firstPnl = rows[0]?.textContent;
    expect(firstPnl).toContain("QQQ"); // -500 first (ascending)
  });

  it("pre-filters by the strategyFilter prop", () => {
    render(<TradesTab trades={TRADES} sessionId="s1" runId="r1" strategyFilter="Beta" />);
    // Only Beta's trade (IWM) is shown; Alpha's (SPY/QQQ) are filtered out.
    expect(screen.getByText("IWM")).toBeTruthy();
    expect(screen.queryByText("SPY")).toBeNull();
    expect(screen.queryByText("QQQ")).toBeNull();
    // The select reflects the prop.
    expect(screen.getByDisplayValue("Beta")).toBeTruthy();
  });

  // X13: a per-symbol row click in a single-strategy StrategiesTab pre-fills
  // the symbol filter via this prop.
  it("pre-filters by the symbolFilter prop", () => {
    render(<TradesTab trades={TRADES} sessionId="s1" runId="r1" symbolFilter="QQQ" />);
    expect(screen.getByText("QQQ")).toBeTruthy();
    expect(screen.queryByText("SPY")).toBeNull();
    expect(screen.queryByText("IWM")).toBeNull();
    // The symbol input reflects the prop.
    expect((screen.getByPlaceholderText("Filter symbol...") as HTMLInputElement).value).toBe("QQQ");
  });

  it("shows one symbol only when the filter is exactly a symbol of the run", () => {
    const trades = ["A", "AAPL", "MAR"].map((symbol) => ({ ...TRADES[0], symbol }));
    const { rerender } = render(<TradesTab trades={trades} sessionId="s1" runId="r1" symbolFilter="A" />);
    expect(screen.getByText("A")).toBeTruthy();
    expect(screen.queryByText("AAPL")).toBeNull();
    const input = screen.getByPlaceholderText("Filter symbol...");
    // Any other text still searches inside the names.
    fireEvent.change(input, { target: { value: "aa" } });
    expect(screen.getByText("AAPL")).toBeTruthy();
    fireEvent.change(input, { target: { value: "a" } });
    expect(screen.queryByText("AAPL")).toBeNull();
    rerender(<TradesTab trades={trades.slice(1)} sessionId="s1" runId="r1" symbolFilter="A" />);
    expect(screen.getByText("AAPL")).toBeTruthy();
    expect(screen.getByText("MAR")).toBeTruthy();
  });

  it("lists the trades a clicked symbol counted, without its tracker trades, until the text is edited", async () => {
    const trades = [
      { ...TRADES[0], symbol: "BTC", is_tracker: true, entry_price: 111 },
      { ...TRADES[0], symbol: "BTC", entry_price: 222 },
    ];
    const { container } = render(<TradesTab trades={trades} sessionId="s1" runId="r1" symbolFilter="BTC" />);
    expect(dataRowCount(container)).toBe(1);
    expect(container.querySelector("tbody")!.textContent).toContain("222");
    fireEvent.change(screen.getByPlaceholderText("Filter symbol..."), { target: { value: "btc" } });
    expect(dataRowCount(container)).toBe(2);
  });

  it("renders empty state for null trades", () => {
    render(<TradesTab trades={null} sessionId="s1" runId="r1" />);
    expect(screen.getByText(/No trades/)).toBeTruthy();
  });

  it("has CSV export button", () => {
    render(<TradesTab trades={TRADES} sessionId="s1" runId="r1" />);
    expect(screen.getByTitle("Export to CSV")).toBeTruthy();
  });

  it("shows FX prices at significant precision and exports raw prices", async () => {
    const fxTrade: TradeRecord = { ...TRADES[0], symbol: "EURUSD", entry_price: 1.08345, exit_price: 1.08456 };
    render(<TradesTab trades={[fxTrade]} sessionId="s1" runId="r1" />);
    expect(screen.getByText("1.08345")).toBeTruthy();
    fireEvent.click(screen.getByTitle("Export to CSV"));
    const { downloadCsv } = await import("@/utils/csv");
    const rows = vi.mocked(downloadCsv).mock.calls.at(-1)?.[2] as string[][];
    expect(rows[0][5]).toBe("1.08345");
    expect(rows[0][6]).toBe("1.08456");
  });

  it("exports trade numeric values without display rounding", async () => {
    const precise: TradeRecord = {
      ...TRADES[0], quantity: 0.1234567, pnl: 0.24, pnl_pct: 0.0123456789,
      worst_point: -0.23456, best_point: 0.56789, r_multiple: 0.1234567,
    };
    render(<TradesTab trades={[precise]} sessionId="s1" runId="r1" />);
    fireEvent.click(screen.getByTitle("Export to CSV"));
    const { downloadCsv } = await import("@/utils/csv");
    const [filename, headers, rows] = vi.mocked(downloadCsv).mock.calls.at(-1)!;
    expect(filename).toBe("trades.csv");
    expect(headers[8]).toBe("Return (fraction)");
    expect(rows[0].slice(7, 15)).toEqual([
      "0.1234567", "0.0123456789", "0.24", "-0.23456", "0.56789", "0.1234567", "Not recorded", "6",
    ]);
  });

  // G4: funding a trade paid, what closed it, and the period filter.
  it("shows Funding (when the run charged it) and Reason, sorts and exports them", async () => {
    const trades = [
      { ...TRADES[0], symbol: "BTC", funding_accrual: -1.25, closed_by: "stop" },
      { ...TRADES[0], symbol: "ETH", funding_accrual: 0.5, closed_by: "exit rule" },
    ] as unknown as TradeRecord[];
    render(<TradesTab trades={trades} sessionId="s1" runId="r1" />);
    const headers = screen.getAllByRole("columnheader").map((h) => h.textContent);
    expect(headers.slice(-3)).toEqual(["Funding", "Reason", "Bars"]);
    expect(screen.getByText("-1.25")).toBeTruthy();
    expect(screen.getByText("Stop")).toBeTruthy();
    expect(screen.getByText("Exit rule")).toBeTruthy();
    fireEvent.click(screen.getByText("Funding"));
    expect(screen.getAllByRole("row").slice(1).map((r) => r.textContent?.includes("BTC"))).toEqual([true, false]);
    fireEvent.click(screen.getByTitle("Export to CSV"));
    const { downloadCsv } = await import("@/utils/csv");
    const [, header, rows] = vi.mocked(downloadCsv).mock.calls.at(-1)!;
    expect(header.slice(-3)).toEqual(["Funding", "Reason", "Bars"]);
    expect(rows[0].slice(-3, -1)).toEqual(["-1.25", "Stop"]);
  });

  it("hides the Funding column for runs without funding", () => {
    render(<TradesTab trades={TRADES} sessionId="s1" runId="r1" />);
    expect(screen.queryByText("Funding")).toBeNull();
    expect(screen.getByText("Reason")).toBeTruthy();
  });

  it("lists only the trades that exit in the results period", async () => {
    const { resolveWindow } = await import("@/utils/resultPeriod");
    const dates = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"];
    const at = (exit: number, symbol: string) => ({ ...TRADES[0], symbol, entry_date: 0, exit_date: exit, entry_date_idx: 0, exit_date_idx: exit }) as TradeRecord;
    const win = resolveWindow({ kind: "custom", start: "2024-01-03", end: "2024-01-04" }, { dates, curves: { Combined: [1, 1, 1, 1] } });
    render(<TradesTab trades={[at(1, "OLD"), at(2, "NEW"), at(3, "LAST")]} sessionId="s1" runId="r1" equityDates={dates} window={win} />);
    expect(screen.queryByText("OLD")).toBeNull();
    expect(screen.getByText("NEW")).toBeTruthy();
    expect(screen.getByTestId("trades-count").textContent).toBe("2 / 2");
  });

  it("has Annotated filter button", () => {
    render(<TradesTab trades={TRADES} sessionId="s1" runId="r1" />);
    expect(screen.getByText("Annotated")).toBeTruthy();
  });
});

describe("TradesTab trade chart drill-down", () => {
  beforeEach(() => {
    getRunBars.mockClear();
  });

  it("opens the chart for a symbol on double-click and fetches its bars", async () => {
    render(<TradesTab trades={TRADES} sessionId="s1" runId="r1" />);
    // Default sort entry_date asc -> SPY (01-02) is the first row.
    fireEvent.doubleClick(screen.getByText("SPY"));
    const panel = await screen.findByTestId("trade-chart-panel");
    expect(panel).toBeTruthy();
    await waitFor(() => expect(getRunBars).toHaveBeenCalled());
    const call = getRunBars.mock.calls[0] as unknown as [string, string, string];
    expect(call[0]).toBe("s1");
    expect(call[1]).toBe("r1");
    expect(call[2]).toBe("SPY");
  });

  it("ArrowDown advances selection within the current sorted order and re-fetches", async () => {
    render(<TradesTab trades={TRADES} sessionId="s1" runId="r1" />);
    const grid = screen.getByRole("grid");
    // First ArrowDown selects index 0 (SPY)
    fireEvent.keyDown(grid, { key: "ArrowDown" });
    await waitFor(() =>
      expect(screen.getByTestId("trade-row-selected")).toBeTruthy(),
    );
    await waitFor(() => expect(getRunBars).toHaveBeenLastCalledWith("s1", "r1", "SPY", expect.anything(), expect.anything()));
    // Second ArrowDown moves to index 1 (IWM, entry 01-03 in asc order)
    fireEvent.keyDown(grid, { key: "ArrowDown" });
    await waitFor(() =>
      expect(getRunBars).toHaveBeenLastCalledWith("s1", "r1", "IWM", expect.anything(), expect.anything()),
    );
  });

  it("keeps the chart on the trade its bars belong to while the next trade loads", async () => {
    render(<TradesTab trades={TRADES} sessionId="s1" runId="r1" />);
    const grid = screen.getByRole("grid");
    fireEvent.keyDown(grid, { key: "ArrowDown" });
    await waitFor(() => expect(screen.getByTestId("trade-chart-stub").textContent).toBe("SPY"));
    let arrive: (value: unknown) => void = () => {};
    getRunBars.mockImplementationOnce((() => new Promise((resolve) => { arrive = resolve; })) as never);
    fireEvent.keyDown(grid, { key: "ArrowDown" });
    await screen.findByText("Loading bars…");
    expect(screen.getByTestId("trade-chart-stub").textContent).toBe("SPY");
    arrive({ symbol: "IWM", bars: [{ time: "2020-01-03", open: 1, high: 1, low: 1, close: 1, volume: 1 }] });
    await waitFor(() => expect(screen.getByTestId("trade-chart-stub").textContent).toBe("IWM"));
  });

  it("keeps the chart on the dates of its own run while another run's bars load", async () => {
    const tab = (runId: string, dates: string[]) => <TradesTab trades={[...REAL_TRADES]} sessionId="s1" runId={runId} equityDates={dates} />;
    const { rerender } = render(tab("r1", EQUITY_DATES));
    fireEvent.keyDown(screen.getByRole("grid"), { key: "ArrowDown" });
    const dates = () => screen.getByTestId("trade-chart-stub").getAttribute("data-equity-len");
    await waitFor(() => expect(dates()).toBe("30"));
    let arrive: (value: unknown) => void = () => {};
    getRunBars.mockImplementationOnce((() => new Promise((resolve) => { arrive = resolve; })) as never);
    rerender(tab("r2", [...EQUITY_DATES, "2020-02-01"]));
    await screen.findByText("Loading bars…");
    expect(dates()).toBe("30");
    arrive({ symbol: "QQQ", bars: [{ time: "2020-01-21", open: 1, high: 1, low: 1, close: 1, volume: 1 }] });
    await waitFor(() => expect(dates()).toBe("31"));
  });

  it("shows the note that comes with the bars above the chart", async () => {
    getRunBars.mockResolvedValueOnce({
      symbol: "SPY", note: "The price file changed after this run.",
      bars: [{ time: "2020-01-02", open: 1, high: 2, low: 1, close: 2, volume: 3 }],
    } as never);
    render(<TradesTab trades={TRADES} sessionId="s1" runId="r1" />);
    fireEvent.doubleClick(screen.getByText("SPY"));
    expect((await screen.findByRole("note")).textContent).toBe("The price file changed after this run.");
  });

  it("Why? on a script run shows what was recorded, without empty lines", async () => {
    explainTrade.mockResolvedValueOnce({
      strategy: "Alpha", symbol: "SPY", date: "2020-01-02", decision: "already_held", reason: null,
      note: "Held from 2020-01-01 to 2020-01-10.", signal_date: null, allocation_date: null, score: null, rank: null,
      candidates_ranked: 0, cutoff_score: null, setup_skip: {}, sizing: {}, entry_stop: null, entry_limit: null,
      fill: null, blockers: {}, exit: { exit_rule: null, exit_stop: null, exit_limit: null, exit_price: null },
    } as never);
    render(<TradesTab trades={TRADES} sessionId="s1" runId="r1" />);
    fireEvent.doubleClick(screen.getByText("SPY"));
    fireEvent.click(await screen.findByRole("button", { name: "Why?" }));
    const view = await screen.findByTestId("trade-explanation");
    expect(view.textContent).toBe("DecisionAlready heldNoteHeld from 2020-01-01 to 2020-01-10.");
  });

  it("Why? explains the selected trade's entry decision", async () => {
    render(<TradesTab trades={TRADES} sessionId="s1" runId="r1" />);
    fireEvent.doubleClick(screen.getByText("SPY"));
    fireEvent.click(await screen.findByRole("button", { name: "Why?" }));
    await waitFor(() => expect(explainTrade).toHaveBeenCalledWith("s1", "r1", { strategy: "Alpha", symbol: "SPY", date: "2020-01-02", trade_index: TRADES.findIndex((t) => t.symbol === "SPY") }));
    const view = await screen.findByTestId("trade-explanation");
    expect(view.textContent).toContain("Filled");
    expect(view.textContent).toContain("1 of 3");
    expect(view.textContent).toContain("fill_price * 0.9");
  });

  it("Escape closes the chart panel", async () => {
    render(<TradesTab trades={TRADES} sessionId="s1" runId="r1" />);
    fireEvent.doubleClick(screen.getByText("SPY"));
    expect(await screen.findByTestId("trade-chart-panel")).toBeTruthy();
    const grid = screen.getByRole("grid");
    fireEvent.keyDown(grid, { key: "Escape" });
    await waitFor(() =>
      expect(screen.queryByTestId("trade-chart-panel")).toBeNull(),
    );
  });

  // X14: click-to-open from the Overview equity curve threads an ORIGINAL trade
  // index in via openTradeIndex; TradesTab opens that exact trade regardless of
  // any active filters.
  it("opens the trade addressed by openTradeIndex (original index) and fetches its bars", async () => {
    // openTradeIndex=1 is QQQ (the 2nd trade in the TRADES array).
    render(<TradesTab trades={TRADES} sessionId="s1" runId="r1" openTradeIndex={1} />);
    expect(await screen.findByTestId("trade-chart-panel")).toBeTruthy();
    await waitFor(() => expect(getRunBars).toHaveBeenLastCalledWith(
      "s1", "r1", "QQQ", expect.anything(), expect.anything(),
    ));
  });

  it("opens the openTradeIndex trade even when a non-matching symbol filter is set", async () => {
    // The trade at original index 0 is SPY; an unrelated symbol filter must not
    // hide it when explicitly opened from the equity curve.
    render(
      <TradesTab trades={TRADES} sessionId="s1" runId="r1" symbolFilter="QQQ" openTradeIndex={0} />,
    );
    expect(await screen.findByTestId("trade-chart-panel")).toBeTruthy();
    await waitFor(() => expect(getRunBars).toHaveBeenLastCalledWith(
      "s1", "r1", "SPY", expect.anything(), expect.anything(),
    ));
  });
});

describe("TradesTab integer bar-index trades (real-data shape)", () => {
  beforeEach(() => {
    getRunBars.mockClear();
  });

  it("renders resolved Entry/Exit dates instead of raw integer indices", () => {
    const { container } = render(
      <TradesTab trades={REAL_TRADES} sessionId="s1" runId="r1" equityDates={EQUITY_DATES} />,
    );
    const row = container.querySelector('tbody tr:not([aria-hidden="true"])')!;
    const text = row.textContent ?? "";
    // Cells show the resolved dates, not "20" / "22".
    expect(text).toContain(EQUITY_DATES[20]);
    expect(text).toContain(EQUITY_DATES[22]);
    // Raw integer indices must NOT appear as standalone Entry/Exit values.
    const cells = Array.from(row.querySelectorAll("td")).map((c) => c.textContent);
    expect(cells).not.toContain("20");
    expect(cells).not.toContain("22");
  });

  it("opens the chart with the symbol + a sane resolved date window", async () => {
    render(
      <TradesTab trades={REAL_TRADES} sessionId="s1" runId="r1" equityDates={EQUITY_DATES} />,
    );
    fireEvent.doubleClick(screen.getByText("QQQ"));
    const stub = await screen.findByTestId("trade-chart-stub");
    expect(stub.textContent).toBe("QQQ");
    // equityDates threaded into TradeChart.
    expect(stub.getAttribute("data-equity-len")).toBe(String(EQUITY_DATES.length));
    await waitFor(() => expect(getRunBars).toHaveBeenCalled());
    const call = getRunBars.mock.calls[0] as unknown as [string, string, string, string, string];
    expect(call[2]).toBe("QQQ");
    // start/end must be real ISO dates (resolved from the index), padded around
    // the trade — NOT NaN/empty from new Date(20).
    const [, , , start, end] = call;
    expect(start).toMatch(/^\d{4}-\d{2}-\d{2}$/);
    expect(end).toMatch(/^\d{4}-\d{2}-\d{2}$/);
    // Window should bracket the trade dates (entry=EQUITY_DATES[20], exit=[22]).
    expect(start < EQUITY_DATES[20]).toBe(true);
    expect(end > EQUITY_DATES[22]).toBe(true);
  });
});

// L3: per-trade depth — quantity, MAE/MFE (dollar excursion), R-multiple. Real
// runs carry these (engine emits worst_point/best_point/shares; backend surfaces
// quantity + derives r_multiple); older/synthetic runs omit them and must render
// a dash, not "NaN"/"undefined".
const DEPTH_TRADES: TradeRecord[] = [
  {
    symbol: "SPY", strategy_name: "Alpha", side: "long",
    entry_date: "2020-01-02", exit_date: "2020-01-10",
    entry_price: 100, exit_price: 110, pnl: 1000, pnl_pct: 0.1, bars_held: 6,
    quantity: 50, worst_point: -250, best_point: 1200, r_multiple: 4,
  },
  {
    // No depth fields — the older/synthetic shape.
    symbol: "QQQ", strategy_name: "Alpha", side: "long",
    entry_date: "2020-01-05", exit_date: "2020-01-15",
    entry_price: 200, exit_price: 190, pnl: -500, pnl_pct: -0.05, bars_held: 8,
  },
];

describe("TradesTab per-trade depth (L3)", () => {
  it("shows Qty / MAE / MFE / R column headers", () => {
    render(<TradesTab trades={DEPTH_TRADES} sessionId="s1" runId="r1" />);
    expect(screen.getByText("Qty")).toBeTruthy();
    expect(screen.getByText("Worst point $")).toBeTruthy();
    expect(screen.getByText("Best point $")).toBeTruthy();
    expect(screen.getByText("Profit / worst point")).toBeTruthy();
  });

  it("renders the depth values for a trade that has them", () => {
    const { container } = render(<TradesTab trades={DEPTH_TRADES} sessionId="s1" runId="r1" />);
    const rows = container.querySelectorAll('tbody tr:not([aria-hidden="true"])');
    const spyRow = Array.from(rows).find((r) => r.textContent?.includes("SPY"))!;
    const text = spyRow.textContent ?? "";
    expect(text).toContain("50"); // quantity
    expect(text).toContain("-250"); // MAE $
    expect(text).toContain("1,200"); // MFE $ (or +1200)
    expect(text).toContain("4.00x"); // R-multiple
  });

  it("renders a dash for depth fields a trade lacks (no NaN/undefined)", () => {
    const { container } = render(<TradesTab trades={DEPTH_TRADES} sessionId="s1" runId="r1" />);
    const rows = container.querySelectorAll('tbody tr:not([aria-hidden="true"])');
    const qqqRow = Array.from(rows).find((r) => r.textContent?.includes("QQQ"))!;
    const text = qqqRow.textContent ?? "";
    expect(text).not.toContain("NaN");
    expect(text).not.toContain("undefined");
    expect(text).toContain("—"); // em-dash placeholder for missing depth
  });

  it("renders a dash for a null r_multiple (undefined MAE basis)", () => {
    const trades: TradeRecord[] = [
      {
        symbol: "IWM", strategy_name: "Beta", side: "long",
        entry_date: "2020-01-03", exit_date: "2020-01-12",
        entry_price: 150, exit_price: 160, pnl: 500, pnl_pct: 0.067, bars_held: 7,
        quantity: 10, worst_point: 0, best_point: 600, r_multiple: null,
      },
      DEPTH_TRADES[0],
    ];
    const { container } = render(<TradesTab trades={trades} sessionId="s1" runId="r1" />);
    const row = [...container.querySelectorAll('tbody tr:not([aria-hidden="true"])')].find((r) => r.textContent?.includes("IWM"))!;
    expect(row.textContent ?? "").not.toContain("NaN");
    expect(row.textContent ?? "").toContain("—");
  });

  it("leaves out the best and worst point columns when the run did not record them", async () => {
    const { downloadCsv } = await import("@/utils/csv");
    const { container } = render(<TradesTab trades={[{ ...DEPTH_TRADES[1], r_multiple: null }]} sessionId="s1" runId="r1" />);
    for (const label of ["Worst point $", "Best point $", "Profit / worst point", "Commission", "Slippage", "Funding"]) expect(screen.queryByText(label)).toBeNull();
    const cells = container.querySelectorAll('tbody tr:not([aria-hidden="true"]) td').length;
    expect(cells).toBe(container.querySelectorAll("thead th").length);
    fireEvent.click(screen.getByTitle("Export to CSV"));
    const [, headers, rows] = (downloadCsv as unknown as { mock: { calls: string[][][] } }).mock.calls.at(-1)!;
    expect(headers).not.toContain("Worst point $");
    expect(rows[0].length).toBe(headers.length);
  });

  it("sorts by R-multiple on header click", () => {
    const trades: TradeRecord[] = [
      { symbol: "AAA", side: "long", entry_date: "2020-01-01", exit_date: "2020-01-02", entry_price: 1, exit_price: 2, pnl: 1, pnl_pct: 1, bars_held: 1, r_multiple: 3 },
      { symbol: "BBB", side: "long", entry_date: "2020-01-03", exit_date: "2020-01-04", entry_price: 1, exit_price: 2, pnl: 1, pnl_pct: 1, bars_held: 1, r_multiple: -1 },
    ];
    const { container } = render(<TradesTab trades={trades} sessionId="s1" runId="r1" />);
    fireEvent.click(screen.getByText("Profit / worst point"));
    const rows = container.querySelectorAll('tbody tr:not([aria-hidden="true"])');
    // Ascending: -1R (BBB) first.
    expect(rows[0]?.textContent).toContain("BBB");
  });

  it("includes the depth columns in the CSV export", async () => {
    const { downloadCsv } = await import("@/utils/csv");
    render(<TradesTab trades={DEPTH_TRADES} sessionId="s1" runId="r1" />);
    fireEvent.click(screen.getByTitle("Export to CSV"));
    const [, headers] = (downloadCsv as unknown as { mock: { calls: unknown[][] } }).mock.calls.at(-1)!;
    expect(headers).toEqual(expect.arrayContaining(["Qty", "Worst point $", "Best point $", "Profit / worst point"]));
  });
});

// FF5 (bug #5): the dense trades surface must use the SAME semantic status
// classes KpiCards uses (`text-positive`/`text-negative`) for sign-colored cells
// — P&L %, MAE $, MFE $, R-multiple — instead of the literal
// `text-emerald-400`/`text-red-400`. The literals are hardcoded dark-theme hues
// that fail WCAG-AA on white and DON'T re-color in light mode; the semantic
// classes resolve to themed CSS vars per `[data-theme]`.
describe("TradesTab semantic sign coloring (FF5)", () => {
  function dataRows(container: HTMLElement): HTMLElement[] {
    return Array.from(
      container.querySelectorAll<HTMLElement>('tbody tr:not([aria-hidden="true"])'),
    );
  }
  function rowFor(container: HTMLElement, symbol: string): HTMLElement {
    const row = dataRows(container).find((r) => r.textContent?.includes(symbol));
    if (!row) throw new Error(`no row for ${symbol}`);
    return row;
  }
  // pnl_pct +0.1 / r_multiple 4 are positive; MFE is always best-case (positive).
  const WINNER: TradeRecord = {
    symbol: "WIN", strategy_name: "Alpha", side: "long",
    entry_date: "2020-01-02", exit_date: "2020-01-10",
    entry_price: 100, exit_price: 110, pnl: 1000, pnl_pct: 0.1, bars_held: 6,
    quantity: 50, worst_point: -250, best_point: 1200, r_multiple: 4,
  };
  // pnl_pct -0.05 / r_multiple -2 are negative; MAE is always worst-case (negative).
  const LOSER: TradeRecord = {
    symbol: "LOSS", strategy_name: "Alpha", side: "long",
    entry_date: "2020-01-05", exit_date: "2020-01-15",
    entry_price: 200, exit_price: 190, pnl: -500, pnl_pct: -0.05, bars_held: 8,
    quantity: 20, worst_point: -800, best_point: 300, r_multiple: -2,
  };
  const TRADES_FF5 = [WINNER, LOSER];

  function pnlPctCell(row: HTMLElement): HTMLElement {
    const cell = Array.from(row.querySelectorAll<HTMLElement>("td")).find((c) =>
      c.textContent?.includes("%"),
    );
    if (!cell) throw new Error("no P&L % cell");
    return cell;
  }
  function cellWith(row: HTMLElement, text: string): HTMLElement {
    const cell = Array.from(row.querySelectorAll<HTMLElement>("td")).find((c) =>
      c.textContent?.includes(text),
    );
    if (!cell) throw new Error(`no cell containing "${text}"`);
    return cell;
  }

  it("colors a positive P&L % cell with text-positive (not the literal emerald)", () => {
    const { container } = render(<TradesTab trades={TRADES_FF5} sessionId="s1" runId="r1" />);
    const cell = pnlPctCell(rowFor(container, "WIN"));
    expect(cell.className).toContain("text-positive");
    expect(cell.className).not.toContain("text-emerald-400");
  });

  it("colors a negative P&L % cell with text-negative (not the literal red)", () => {
    const { container } = render(<TradesTab trades={TRADES_FF5} sessionId="s1" runId="r1" />);
    const cell = pnlPctCell(rowFor(container, "LOSS"));
    expect(cell.className).toContain("text-negative");
    expect(cell.className).not.toContain("text-red-400");
  });

  it("colors the MAE $ cell text-negative (worst-case is always a loss)", () => {
    const { container } = render(<TradesTab trades={TRADES_FF5} sessionId="s1" runId="r1" />);
    const cell = cellWith(rowFor(container, "WIN"), "-250");
    expect(cell.className).toContain("text-negative");
    expect(cell.className).not.toContain("text-red-400");
  });

  it("colors the MFE $ cell text-positive (best-case is always a gain)", () => {
    const { container } = render(<TradesTab trades={TRADES_FF5} sessionId="s1" runId="r1" />);
    const cell = cellWith(rowFor(container, "WIN"), "1,200");
    expect(cell.className).toContain("text-positive");
    expect(cell.className).not.toContain("text-emerald-400");
  });

  it("colors a positive R-multiple cell text-positive and a negative one text-negative", () => {
    const { container } = render(<TradesTab trades={TRADES_FF5} sessionId="s1" runId="r1" />);
    const win = cellWith(rowFor(container, "WIN"), "4.00x");
    expect(win.className).toContain("text-positive");
    expect(win.className).not.toContain("text-emerald-400");
    const loss = cellWith(rowFor(container, "LOSS"), "-2.00x");
    expect(loss.className).toContain("text-negative");
    expect(loss.className).not.toContain("text-red-400");
  });

  it("never emits the literal emerald/red hues on any sign-colored cell (re-colors per theme)", () => {
    const { container } = render(<TradesTab trades={TRADES_FF5} sessionId="s1" runId="r1" />);
    expect(container.querySelector(".text-emerald-400")).toBeNull();
    expect(container.querySelector(".text-red-400")).toBeNull();
  });

  // Light-mode render assertion: with [data-theme="light"] the sign-colored cells
  // still carry the semantic classes (which resolve to the WCAG-AA light hues via
  // CSS vars), so the trades surface re-colors with the theme instead of staying
  // locked to the dark emerald/red literals.
  it("renders sign-colored cells with semantic classes in light mode", () => {
    const prev = document.documentElement.getAttribute("data-theme");
    document.documentElement.setAttribute("data-theme", "light");
    try {
      const { container } = render(<TradesTab trades={TRADES_FF5} sessionId="s1" runId="r1" />);
      // No dark-theme literals anywhere on the sign-colored cells.
      expect(container.querySelector(".text-emerald-400")).toBeNull();
      expect(container.querySelector(".text-red-400")).toBeNull();
      // Semantic classes are present and will resolve to the light-theme vars.
      expect(pnlPctCell(rowFor(container, "WIN")).className).toContain("text-positive");
      expect(pnlPctCell(rowFor(container, "LOSS")).className).toContain("text-negative");
    } finally {
      if (prev === null) document.documentElement.removeAttribute("data-theme");
      else document.documentElement.setAttribute("data-theme", prev);
    }
  });
});

describe("TradesTab virtualization (large datasets)", () => {
  function makeTrades(n: number): TradeRecord[] {
    return Array.from({ length: n }, (_, i) => ({
      symbol: `SYM${i}`,
      strategy_name: i % 2 === 0 ? "Alpha" : "Beta",
      side: "long",
      entry_date: `2020-${String((i % 12) + 1).padStart(2, "0")}-01`,
      exit_date: `2020-${String((i % 12) + 1).padStart(2, "0")}-05`,
      entry_price: 100 + i,
      exit_price: 110 + i,
      pnl: i % 3 === 0 ? -100 : 100,
      pnl_pct: i % 3 === 0 ? -0.01 : 0.01,
      bars_held: 4,
    }));
  }

  it("renders only a bounded window of rows for a 10,000-trade dataset (< 200 DOM rows)", () => {
    const trades = makeTrades(10_000);
    const { container } = render(<TradesTab trades={trades} sessionId="s1" runId="r1" />);
    const rendered = dataRowCount(container);
    // Virtualized: nowhere near 10k rows hit the DOM.
    expect(rendered).toBeGreaterThan(0);
    expect(rendered).toBeLessThan(200);
  });

  it("preserves filtering with a large dataset (filtered count reflected, window still bounded)", () => {
    const trades = makeTrades(10_000);
    const { container } = render(<TradesTab trades={trades} sessionId="s1" runId="r1" />);
    // Filter to a single symbol -> exactly one match.
    const input = screen.getByPlaceholderText("Filter symbol...");
    fireEvent.change(input, { target: { value: "SYM4242" } });
    // The footer "x / total" shows the filtered count (1 / 10000).
    expect(screen.getByText("1 / 10,000")).toBeTruthy();
    expect(dataRowCount(container)).toBeLessThan(200);
  });

  it("preserves strategy filtering with a large dataset", () => {
    const trades = makeTrades(10_000);
    const { container } = render(<TradesTab trades={trades} sessionId="s1" runId="r1" />);
    const select = screen.getByDisplayValue("All strategies");
    fireEvent.change(select, { target: { value: "Beta" } });
    // Half match Beta (5000) — footer reflects it; DOM window stays bounded.
    expect(screen.getByText("5,000 / 10,000")).toBeTruthy();
    expect(dataRowCount(container)).toBeLessThan(200);
  });

  it("exports every filtered row even though only a bounded window is rendered", async () => {
    const { downloadCsv } = await import("@/utils/csv");
    vi.mocked(downloadCsv).mockClear();
    const trades = makeTrades(10_000);
    render(<TradesTab trades={trades} sessionId="s1" runId="r1" />);

    fireEvent.change(screen.getByPlaceholderText("Filter symbol..."), {
      target: { value: "YM42" }, // part of a name: a whole symbol would show that one only
    });
    fireEvent.click(screen.getByTitle("Export to CSV"));

    const [, , rows] = vi.mocked(downloadCsv).mock.calls.at(-1)!;
    const expected = trades.filter((trade) => trade.symbol.includes("YM42"));
    expect(rows).toHaveLength(expected.length);
    expect(new Set(rows.map((row) => row[0]))).toEqual(
      new Set(expected.map((trade) => trade.symbol)),
    );
  });

  it("arrow cycling selects within the FULL filtered order (past the rendered window)", async () => {
    getRunBars.mockClear();
    // Sorted asc by entry_date (default). Build trades whose default-sort order is
    // a simple, predictable sequence so we can assert which one gets selected.
    // The preceding tests retain the 10,000-row scale proof. This interaction
    // case only needs enough rows to move beyond the rendered window; keeping it
    // smaller makes its 60 real keyboard events a stable unit test on constrained
    // hosts without weakening the full-order assertion.
    const trades: TradeRecord[] = Array.from({ length: 500 }, (_, i) => ({
      symbol: `SYM${String(i).padStart(5, "0")}`,
      strategy_name: "Alpha",
      side: "long",
      // Strictly increasing entry dates keep the default asc sort == array order.
      entry_date: new Date(Date.UTC(2000, 0, 1 + i)).toISOString().slice(0, 10),
      exit_date: new Date(Date.UTC(2000, 0, 5 + i)).toISOString().slice(0, 10),
      entry_price: 100,
      exit_price: 110,
      pnl: 10,
      pnl_pct: 0.1,
      bars_held: 4,
    }));
    render(<TradesTab trades={trades} sessionId="s1" runId="r1" />);
    const grid = screen.getByRole("grid");
    // 60 ArrowDowns -> selection at filtered index 59, well past the initial
    // virtual window. Selection advances within the FULL filtered order, and the
    // selected trade's bars are fetched (proving index 59 == SYM00059).
    for (let i = 0; i < 60; i++) {
      fireEvent.keyDown(grid, { key: "ArrowDown" });
    }
    await waitFor(() =>
      expect(getRunBars).toHaveBeenLastCalledWith(
        "s1", "r1", "SYM00059", expect.anything(), expect.anything(),
      ),
    );
  }, 15_000);
});

describe("fmtQty (B12)", () => {
  it("formats fractional and whole quantities", () => {
    expect(fmtQty(205.02142313698795)).toBe("205.0214");
    expect(fmtQty(1200)).toBe("1,200");
  });
});
