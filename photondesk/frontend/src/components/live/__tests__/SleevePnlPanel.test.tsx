import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent, within } from "@testing-library/react";
import type { SleevePnl } from "@/types/live";

vi.mock("@/api/live", () => ({ getSleevePnl: vi.fn() }));
import * as api from "@/api/live";
import SleevePnlPanel from "../SleevePnlPanel";

const unproven = { available: false, reason: "broker alpaca is not PhotonOMS", source: null };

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
