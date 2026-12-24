import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import RebalanceTab from "../RebalanceTab";

describe("RebalanceTab", () => {
  it("shows a clear empty state for ordinary runs", () => {
    render(<RebalanceTab target={null} />);
    expect(screen.getByText(/No target-position activity/)).toBeTruthy();
  });

  it("renders compact adjustments and fill details", () => {
    render(
      <RebalanceTab
        target={{
          schema_version: "photontest.target-result.v1",
          decisions: [{ decision_id: "bar:3:next_open", event: "open", decision_bar: "2024-01-02T00:00:00" }],
          adjustments: [{
            adjustment_id: "a1",
            decision_id: "bar:3:next_open",
            strategy_name: "allocator",
            symbol: "SPY",
            target_quantity: 10,
            approved_delta: 4,
            reason: "constrained",
          }],
          orders: [{ metadata: { target_adjustment_id: "a1" } }],
          fills: [{ adjustment_id: "a1", signed_quantity: 4 }],
          trade_episodes: [],
          metrics: {
            requested_notional: 8774412.0012,
            filled_notional: 400,
            turnover: 62.2008,
            tracking_error_notional: 541111,
          },
        }}
      />,
    );

    expect(screen.getByRole("grid", { name: "Target adjustments" }).querySelector('tr[data-row-key="a1"]')).toBeTruthy();
    expect(screen.getByText("SPY")).toBeTruthy();
    expect(screen.getByText("1 order / 1 fill")).toBeTruthy();
    expect(screen.getByText("open")).toBeTruthy();
    expect(screen.getByText("2024-01-02")).toBeTruthy();
    expect(screen.getByText("Asked for, all orders").nextSibling?.textContent).toBe("8,774,412");
    expect(screen.getByText("Traded, times the starting account").nextSibling?.textContent).toBe("62.2");
    expect(screen.queryByText("Tracking error")).toBeNull();
    expect(screen.getByText("constrained").title).toContain("not exactly what the target asked for");
  });

  it("says when no target changes were required", () => {
    render(
      <RebalanceTab
        target={{
          schema_version: "photontest.target-result.v1",
          decisions: [], adjustments: [], orders: [], fills: [], trade_episodes: [], metrics: {},
        }}
      />,
    );
    expect(screen.getByText("No target changes were required.")).toBeTruthy();
  });
});
