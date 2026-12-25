import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, within } from "@testing-library/react";
import FaultTablePanel from "../FaultTablePanel";
// The daemon's real table (kept equal to fault_policy.fault_table() by a backend test).
import faultTable from "../../../../../backend/tests/fixtures/live_fault_table.json";

vi.mock("@/api/live", () => ({ getFaultTable: vi.fn() }));
import * as api from "@/api/live";

describe("FaultTablePanel", () => {
  beforeEach(() => {
    (api.getFaultTable as ReturnType<typeof vi.fn>).mockResolvedValue(faultTable);
  });

  it("renders every fault-table row with its level, response and clear rule", async () => {
    render(<FaultTablePanel deploymentId="d1" activeFaults={[]} />);
    const table = await screen.findByRole("grid", { name: "Fault table" });
    const rows = within(table).getAllByRole("row").slice(1);
    expect(faultTable.length).toBeGreaterThanOrEqual(30);
    expect(rows).toHaveLength(faultTable.length);
    for (const fault of faultTable) {
      const row = rows.find((r) => within(r).queryByText(fault.code));
      expect(row, fault.code).toBeTruthy();
      expect(within(row!).getByText(fault.clear_rule)).toBeTruthy();
      expect(within(row!).getByText(fault.response)).toBeTruthy();
      expect(within(row!).getByText(fault.level)).toBeTruthy();
    }
  });

  it("marks active codes and sorts them first", async () => {
    render(<FaultTablePanel deploymentId="d1" activeFaults={["symbol_data_stale:SOLUSDT", "operator_halt"]} />);
    const table = await screen.findByRole("grid", { name: "Fault table" });
    const rows = within(table).getAllByRole("row").slice(1);
    expect(within(rows[0]).getByText("operator_halt")).toBeTruthy();
    expect(within(rows[1]).getByText("symbol_data_stale")).toBeTruthy();
    expect(within(table).getAllByText("active")).toHaveLength(2);
  });

  it("shows the error when the daemon cannot be read", async () => {
    (api.getFaultTable as ReturnType<typeof vi.fn>).mockRejectedValue(new Error("live daemon unavailable"));
    render(<FaultTablePanel deploymentId="d1" activeFaults={[]} />);
    expect(await screen.findByText(/Fault table unavailable: live daemon unavailable/)).toBeTruthy();
  });
});
