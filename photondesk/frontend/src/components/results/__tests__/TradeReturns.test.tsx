import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import { tokensFor } from "@/constants/tokens";
import { useThemeStore } from "@/stores/themeStore";
import TradeReturns from "../TradeReturns";
import type { TradeRecord } from "@/types/run";

const t = (pnlPct: number | null, extra: Partial<TradeRecord> = {}) => ({
  symbol: "SPY", side: "long", entry_date: 0, exit_date: 1, entry_date_idx: 0, exit_date_idx: 1,
  entry_price: 10, exit_price: 11, pnl: 1, pnl_pct: pnlPct, bars_held: 1, ...extra,
}) as TradeRecord;

describe("TradeReturns", () => {
  it("shows the spread of the account's trade returns with its summary line", () => {
    render(<TradeReturns window={null} trades={[t(0.04), t(-0.1), t(null), t(0), t(0.03), t(-0.02), t(5, { is_tracker: true })]} />);
    expect(screen.getByText("Closed-trade returns")).toBeTruthy();
    expect(screen.getByText(/^Saved trade return in percent\. Extreme returns are counted in the end bars\. A partial exit counts as a trade\./)).toBeTruthy();
    expect(screen.getByTestId("trade-returns-summary").textContent)
      .toBe("5 trades · average -1.00% · median 0.00% · best 4.00% · worst -10.00% · 1 left out, no return saved");
    const trace = JSON.parse(screen.getByTestId("plotly-chart").getAttribute("data-traces")!)[0] as { y: number[]; marker: { color: string[] } };
    expect(trace.y.reduce((a, b) => a + b, 0)).toBe(5);
    const { positive, negative, benchmark } = tokensFor(useThemeStore.getState().theme);
    expect(trace.marker.color.filter((_, i) => trace.y[i] > 0)).toEqual([negative, negative, benchmark, positive, positive]);
    const section = screen.getByTestId("trade-returns");
    expect(section.hasAttribute("data-enlarge-root")).toBe(true);
    expect(section.querySelector("[data-chart-box]")).toBeTruthy();
  });

  it("says so when no trade has a saved return, and shows nothing without trades", () => {
    const { container, rerender } = render(<TradeReturns window={null} trades={[t(null), t(null)]} />);
    expect(screen.getByTestId("trade-returns-summary").textContent).toBe("0 trades · 2 left out, no return saved");
    expect(screen.queryByTestId("plotly-chart")).toBeNull();
    rerender(<TradeReturns window={null} trades={[t(0.1, { account_participating: false })]} />);
    expect(container.innerHTML).toBe("");
  });
});
