import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";

const getRefusedEntries = vi.hoisted(() => vi.fn());
vi.mock("@/api/compare", () => ({ getRefusedEntries }));

import { RecordContext } from "../../RecordBox";
import RefusedEntries, { REFUSED_PAGE_SIZE } from "../RefusedEntries";

const entry = (i: number) => ({
  date: `2024-01-${String((i % 28) + 1).padStart(2, "0")}`, strategy: "Trend", symbol: `S${i}`, reason_code: 3,
  cap_name: "max_positions", cap_owner_type: i % 2 ? "stats_group" : "strategy", cap_owner: i % 2 ? "Book" : "Trend",
});

describe("RefusedEntries", () => {
  it("pages through the entries a run recorded", async () => {
    const total = REFUSED_PAGE_SIZE + 5;
    getRefusedEntries.mockImplementation(async (runId: string, offset: number, limit: number) => ({
      run_id: runId, total, offset,
      rows: Array.from({ length: Math.min(limit, total - offset) }, (_, i) => entry(offset + i)),
    }));
    render(<RefusedEntries runId="paged" />);
    await waitFor(() => expect(screen.getByTestId("refused-entries-range").textContent).toBe(`1–${REFUSED_PAGE_SIZE} of ${total}`));
    expect(screen.getByText("Refused entries: 105", { exact: false })).toBeTruthy();
    expect(screen.getByText("S0")).toBeTruthy();
    expect(screen.getAllByText("StatsGroup Book").length).toBeGreaterThan(0);
    expect(screen.getAllByText("MaxPositions").length).toBeGreaterThan(0);
    expect(screen.getByRole("button", { name: "Previous" }).hasAttribute("disabled")).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    await waitFor(() => expect(screen.getByTestId("refused-entries-range").textContent).toBe(`101–${total} of ${total}`));
    expect(getRefusedEntries).toHaveBeenLastCalledWith("paged", REFUSED_PAGE_SIZE, REFUSED_PAGE_SIZE);
    expect(screen.getByText(`S${REFUSED_PAGE_SIZE}`)).toBeTruthy();
    expect(screen.queryByText("S0")).toBeNull();
    expect(screen.getByRole("button", { name: "Next" }).hasAttribute("disabled")).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "Previous" }));
    await waitFor(() => expect(screen.getByText("S0")).toBeTruthy());
  });

  it("says how to record them when the run did not", async () => {
    getRefusedEntries.mockResolvedValue({ run_id: "off", total: null, offset: 0, rows: [] });
    const set = vi.fn();
    render(<RecordContext.Provider value={{ on: {}, set }}><RefusedEntries runId="off" /></RecordContext.Provider>);
    await waitFor(() => expect(screen.getByTestId("refused-entries-off").textContent).toMatch(/Tick the box and press Test/));
    fireEvent.click(screen.getByLabelText("Refused entries on the next Test"));
    expect(set).toHaveBeenCalledWith("include_refused_entries", true);
  });
});
