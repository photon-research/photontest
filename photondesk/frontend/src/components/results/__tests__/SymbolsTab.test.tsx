import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent, within } from "@testing-library/react";
import * as strategyStats from "@/utils/strategyStats";
import SymbolsTab from "../SymbolsTab";
import { resolveWindow } from "@/utils/resultPeriod";
import type { TradeRecord } from "@/types/run";

const t = (symbol: string, exit: number, pnl: number, funding?: number) => ({
  symbol, side: "long", entry_date: exit - 1, exit_date: exit, entry_date_idx: exit - 1, exit_date_idx: exit,
  entry_price: 10, exit_price: 11, pnl, pnl_pct: pnl / 100, bars_held: 1, ...(funding !== undefined ? { funding_accrual: funding } : {}),
}) as TradeRecord;
const TRADES = [t("BTC", 2, 50, -1.5), t("ETH", 3, -20, -0.5), t("BTC", 8, 30, -2)];
const SERIES = { dates: Array.from({ length: 10 }, (_, i) => `2024-01-${String(i + 1).padStart(2, "0")}`), curves: { Combined: Array(10).fill(1) } };

describe("SymbolsTab", () => {
  it("groups the period's trades by symbol, with funding and a total row", () => {
    const onSelectSymbol = vi.fn();
    render(<SymbolsTab trades={TRADES} onSelectSymbol={onSelectSymbol} />);
    const grid = screen.getByRole("grid", { name: "Statistics by symbol" });
    expect(within(grid).getAllByRole("columnheader").map((h) => h.textContent)).toEqual([
      "Symbol", "Trades", "Win %", "Total P&L", "Avg P&L %", "PF", "Avg Bars", "Funding",
    ]);
    const btc = within(grid).getByText("BTC").closest("tr")!;
    expect(btc.textContent).toContain("-3.50");
    const total = within(grid).getByText("All symbols").closest("tr")!;
    expect(total.textContent).toContain("3"); // trades
    fireEvent.click(btc);
    expect(onSelectSymbol).toHaveBeenCalledWith("BTC");
  });

  it("leaves out trades that close outside the period", () => {
    const win = resolveWindow({ kind: "custom", start: "2024-01-01", end: "2024-01-05" }, SERIES)!;
    render(<SymbolsTab trades={TRADES} window={win} />);
    const btc = within(screen.getByRole("grid", { name: "Statistics by symbol" })).getByText("BTC").closest("tr")!;
    expect(btc.textContent).toContain("-1.50");
    const empty = resolveWindow({ kind: "custom", start: "2024-01-10", end: "2024-01-10" }, SERIES)!;
    render(<SymbolsTab trades={TRADES} window={empty} />);
    expect(screen.getByText("No trades closed in this period")).toBeTruthy();
  });

  it("leaves trades outside the account out of the rows, the funding, the total and the bars", () => {
    const outside = [{ is_tracker: true }, { tracker: true }, { account_participating: false }]
      .map((flag, i) => ({ ...t(`OUT${i}`, 4, 1000, -9), ...flag }));
    render(<SymbolsTab trades={[...TRADES, ...outside]} />);
    const grid = screen.getByRole("grid", { name: "Statistics by symbol" });
    expect(within(grid).queryByText(/OUT/)).toBeNull();
    const total = within(grid).getByText("All symbols").closest("tr")!;
    // 3 trades, 2 won, 50 - 20 + 30 = 60, won 80 against lost 20, funding -1.5 - 0.5 - 2 = -4.
    expect([...total.querySelectorAll("td")].map((c) => c.textContent)).toEqual(
      ["All symbols", "3", "66.7%", "$60", "20.00%", "4.00", "1.0", "-4.00"]);
    const bars = JSON.parse(screen.getByTestId("plotly-chart").getAttribute("data-traces")!)[0];
    expect(bars.y).toEqual(["BTC", "ETH"]);
    expect(bars.x).toEqual([80, -20]);
  });

  it("works out the symbol rows once for the bars and the table", () => {
    const spy = vi.spyOn(strategyStats, "computeStrategyStats");
    render(<SymbolsTab trades={TRADES} />);
    expect(spy).toHaveBeenCalledTimes(2); // the symbols, and the total row
    spy.mockRestore();
  });

  it("counts in the account's currency", () => {
    render(<SymbolsTab trades={TRADES} currency="EUR" />);
    const total = within(screen.getByRole("grid", { name: "Statistics by symbol" })).getByText("All symbols").closest("tr")!;
    expect(total.textContent).toContain("EUR 60");
    expect(screen.getByTestId("symbols-tab").innerHTML).not.toContain("$");
  });
});
