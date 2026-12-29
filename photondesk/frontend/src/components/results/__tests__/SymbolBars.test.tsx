import { describe, it, expect, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";

interface MockTrace { y: string[]; x: number[]; marker: { color: string[] } }
vi.mock("@/utils/csv", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/utils/csv")>()),
  downloadCsv: vi.fn(),
}));

import { downloadCsv } from "@/utils/csv";
import { tokensFor } from "@/constants/tokens";
import { useThemeStore } from "@/stores/themeStore";
import { resolveWindow } from "@/utils/resultPeriod";
import SymbolBars from "../SymbolBars";
import type { TradeRecord } from "@/types/run";

const t = (symbol: string, exit: number, pnl: number, extra: Partial<TradeRecord> = {}) => ({
  symbol, side: "long", entry_date: exit - 1, exit_date: exit, entry_date_idx: exit - 1, exit_date_idx: exit,
  entry_price: 10, exit_price: 11, pnl, pnl_pct: pnl / 100, bars_held: 1, ...extra,
}) as TradeRecord;
const SERIES = { dates: Array.from({ length: 10 }, (_, i) => `2024-01-${String(i + 1).padStart(2, "0")}`), curves: { Combined: Array(10).fill(1) } };
const trace = () => JSON.parse(screen.getByTestId("plotly-chart").getAttribute("data-traces")!)[0] as MockTrace;

describe("SymbolBars", () => {
  it("adds each symbol's account trades across strategies, best on top, green and red", () => {
    render(<SymbolBars window={null} trades={[
      t("ETH", 3, -20), t("600519", 2, 50, { strategy_name: "A" }), t("600519", 8, 30, { strategy_name: "B" }), t("600519", 8, 1000, { tracker: true }),
    ]} />);
    expect(trace().y).toEqual(["600519", "ETH"]);
    expect(trace().x).toEqual([80, -20]);
    const { positive, negative } = tokensFor(useThemeStore.getState().theme);
    expect(trace().marker.color).toEqual([positive, negative]);
    // A symbol made of digits stays a name, and the first one is on top.
    expect(JSON.parse(screen.getByTestId("plotly-chart").getAttribute("data-layout")!).yaxis).toMatchObject({ type: "category", autorange: "reversed" });
    expect(screen.getByText("Closed-trade P&L by symbol")).toBeTruthy();
    expect(screen.getByText("Before funding. Open positions are not included.")).toBeTruthy();
  });

  it("opens the symbol of the bar that is clicked", () => {
    const onSelectSymbol = vi.fn();
    render(<SymbolBars window={null} trades={[t("ETH", 3, -20), t("BTC", 2, 50)]} onSelectSymbol={onSelectSymbol} />);
    const plot = screen.getByTestId("plotly-chart");
    plot.setAttribute("data-click-event", JSON.stringify({ points: [{ customdata: "ETH" }] }));
    fireEvent.click(plot);
    expect(onSelectSymbol).toHaveBeenCalledWith("ETH");
  });

  it("says what it leaves out over 20 symbols, and saves all of them", () => {
    render(<SymbolBars window={null} trades={Array.from({ length: 23 }, (_, i) => t(`S${i}`, 2, i - 5))} />);
    expect(trace().y).toHaveLength(20);
    expect(screen.getByText(/10 best and 10 worst of 23 symbols/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Export chart" }));
    fireEvent.click(screen.getByRole("menuitem", { name: "Save data CSV" }));
    const [, headers, rows] = vi.mocked(downloadCsv).mock.calls[0];
    expect(headers).toEqual(["symbol", "trades", "win_rate_pct", "pnl"]);
    expect(rows).toHaveLength(23);
  });

  it("shows nothing when no account trade closed in the period", () => {
    const win = resolveWindow({ kind: "custom", start: "2024-01-05", end: "2024-01-07" }, SERIES)!;
    const { container } = render(<SymbolBars window={win} trades={[t("ETH", 1, 5), t("BTC", 5, 5, { is_tracker: true })]} />);
    expect(container.innerHTML).toBe("");
  });

  it("marks its section and its chart box for enlarging", () => {
    render(<SymbolBars window={null} trades={[t("ETH", 1, 5)]} />);
    const section = screen.getByTestId("symbol-bars");
    expect(section.hasAttribute("data-enlarge-root")).toBe(true);
    expect((section.querySelector("[data-chart-box]") as HTMLElement).style.height).toMatch(/px$/);
  });

  it("writes the account's currency, and a dollar sign when the run names none", () => {
    const words = () => (JSON.parse(screen.getByTestId("plotly-chart").getAttribute("data-traces")!)[0] as { text: string[] }).text[0];
    const { rerender } = render(<SymbolBars window={null} trades={[t("ETH", 1, 5)]} currency="EUR" />);
    expect(words()).toBe("EUR 5 · 1 trade · win 100%");
    rerender(<SymbolBars window={null} trades={[t("ETH", 1, 5)]} />);
    expect(words()).toBe("$5 · 1 trade · win 100%");
  });
});
