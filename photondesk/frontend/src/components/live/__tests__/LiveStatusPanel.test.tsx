import { describe, it, expect } from "vitest";
import { render, screen, within } from "@testing-library/react";
import LiveStatusPanel from "../LiveStatusPanel";
import type { LiveState } from "@/types/live";

const STATE: LiveState = {
  deployment_id: "dep1", state: "halted", reason: "portfolio_loss_limit", level: "halt",
  faults: ["portfolio_loss_limit"], last_cycle_completed_at: "2026-10-06T09:00:41+00:00",
  next_cycle_due_at: "2026-10-07T00:05:00+00:00", kill_switch_active: false,
  identity: { engine_release: "0.10.0:demo-build", portfolio_version: "demo-portfolio-v1", options_digest: "c0ffee" },
  identity_count: 1,
  loss_limit: {
    limit_fraction: 0.25, peak_equity: 10000, last_equity: 7400, last_equity_at: "2026-10-06T09:00:30+00:00",
    threshold_equity: 7500, drawdown_fraction: 0.26, distance_to_limit_fraction: -0.01,
    acknowledged_equity: null, halted: true,
  },
  protection: {
    authority: "reduce_only", event_id: "ev-1",
    symbols: [
      { symbol: "BTCUSDT", owner_quantity: 0.5, owners: [{ strategy_id: "A", quantity: 0.5, stop_price: 57000, target_price: null }],
        broker_quantity: 0.5, drift: null, stop_required: true, status: "working", order_mode: "reduce_only",
        children: [{ client_order_id: "s1", kind: "stop", plain: false, side: "sell", quantity: 0.5, price: 57000 }] },
      { symbol: "ETHUSDT", owner_quantity: 2, owners: [{ strategy_id: "B", quantity: 2, stop_price: 2800, target_price: null }],
        broker_quantity: null, drift: null, stop_required: true, status: "missing", order_mode: null, children: [] },
    ],
  },
};

describe("LiveStatusPanel", () => {
  it("shows the identity pin", () => {
    render(<LiveStatusPanel state={STATE} />);
    expect(screen.getByText("0.10.0:demo-build")).toBeTruthy();
    expect(screen.getByText("demo-portfolio-v1")).toBeTruthy();
    expect(screen.getByText("c0ffee")).toBeTruthy();
  });

  it("shows the peak-loss limit: peak, last, threshold, distance and the halt", () => {
    render(<LiveStatusPanel state={STATE} />);
    expect(screen.getByText("Peak-loss limit (25.00% below peak)")).toBeTruthy();
    expect(screen.getByText("Halts at").nextSibling?.textContent).toMatch(/7,?500/);
    expect(screen.getByText("Distance to limit").nextSibling?.textContent).toBe("-1.00% of peak");
    expect(screen.getByText(/Halted by the loss limit/)).toBeTruthy();
  });

  it("shows protection per symbol, flags a missing stop and the reduce-only authority", () => {
    render(<LiveStatusPanel state={STATE} />);
    const table = screen.getByRole("grid", { name: "Protection per symbol" });
    const btc = within(table).getByText("BTCUSDT").closest("tr")!;
    expect(within(btc).getByText("Stop working")).toBeTruthy();
    expect(within(btc).getByText("Reduce-only")).toBeTruthy();
    const eth = within(table).getByText("ETHUSDT").closest("tr")!;
    expect(within(eth).getByText("Stop missing")).toBeTruthy();
    expect(screen.getByText("1 required stop missing")).toBeTruthy();
    expect(screen.getByText(/Reduce-only protection only/)).toBeTruthy();
  });

  it("says when nothing is recorded yet", () => {
    render(<LiveStatusPanel state={{
      ...STATE, identity: null,
      loss_limit: { ...STATE.loss_limit, peak_equity: null, halted: false },
      protection: { authority: "keep", event_id: null, symbols: [] },
    }} />);
    expect(screen.getByText(/Not pinned yet/)).toBeTruthy();
    expect(screen.getByText(/No peak recorded yet/)).toBeTruthy();
    expect(screen.getByText("No engine-path positions recorded")).toBeTruthy();
  });
});
