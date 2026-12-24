import { beforeEach, describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen } from "@testing-library/react";

const api = vi.hoisted(() => ({ getDaysAside: vi.fn(), setDaysAside: vi.fn() }));
vi.mock("@/api/scriptReports", () => ({ getDaysAside: api.getDaysAside, setDaysAside: api.setDaysAside }));

import HonestyLine, { yearBefore } from "../HonestyLine";
import { RecordContext } from "../RecordBox";
import type { RunResult } from "@/types/run";

const RUN = {
  id: "r1", session_id: "s1", kind: "rts_test", trades: [], trade_facts: { best_five_share: 0.95, costs_paid: 21 },
  rts: { kind: "rts_test", tables: {}, files: [], warnings: [], tries: { text: "tries of this script: 3" }, data_used: { last_bar: "2026-12-21" } },
} as unknown as RunResult;
const NONE = { start: null, viewed: null, opened: [], note: null };
const text = () => screen.getByTestId("honesty-line").textContent;
const show = async (run = RUN, context: object = {}) => {
  render(<RecordContext.Provider value={{ on: {}, set: () => {}, ...context }}><HonestyLine run={run} /></RecordContext.Provider>);
  await act(async () => {});
};

describe("HonestyLine", () => {
  beforeEach(() => {
    api.getDaysAside.mockReset().mockResolvedValue(NONE);
    api.setDaysAside.mockReset();
  });

  it("says the four facts, with the backend's own sentence about the tries", async () => {
    await show();
    expect(text()).toContain("tries of this script: 3");
    expect(text()).toContain("days set aside: none");
    expect(text()).toContain("best five trades: 95% of all winning trades' profit");
    expect(text()).toContain("costs paid: 21");
  });

  it("asks once before it sets days aside, and shows a refusal", async () => {
    const refresh = vi.fn();
    await show(RUN, { refresh });
    fireEvent.click(screen.getByRole("button", { name: "Set aside the last 12 months" }));
    expect(screen.getByRole("dialog").textContent).toContain("they count as already viewed");
    expect(api.setDaysAside).not.toHaveBeenCalled();
    api.setDaysAside.mockRejectedValueOnce(new Error('409: {"detail":"The date is set"}'));
    fireEvent.click(screen.getByRole("button", { name: "Set aside from 2025-12-22" }));
    await act(async () => {});
    expect(screen.getByRole("alert").textContent).toBe("The date is set");
    api.setDaysAside.mockResolvedValueOnce({ ...NONE, start: "2025-12-22" });
    fireEvent.click(screen.getByRole("button", { name: "Set aside from 2025-12-22" }));
    await act(async () => {});
    expect(api.setDaysAside).toHaveBeenLastCalledWith("s1", "2025-12-22");
    expect(text()).toContain("from 2025-12-22 · Already viewed");
    expect(refresh).toHaveBeenCalled();
  });

  it("opens the days with a reason, and says when they were opened before", async () => {
    api.getDaysAside.mockResolvedValue({ ...NONE, start: "2026-12-22", opened: ["2026-12-01 (final check)"] });
    const openDays = vi.fn();
    await show(RUN, { openDays });
    expect(text()).not.toContain("Already viewed");
    fireEvent.click(screen.getByRole("button", { name: "Open them" }));
    expect(screen.getByRole("dialog").textContent).toContain("Opened before: 2026-12-01 (final check)");
    const confirm = screen.getByRole("button", { name: "Open and Test" }) as HTMLButtonElement;
    expect(confirm.disabled).toBe(true);
    fireEvent.change(screen.getByLabelText("Why open them now?"), { target: { value: " done " } });
    fireEvent.click(confirm);
    expect(openDays).toHaveBeenCalledWith("done", true);
  });

  it("says so when the run came from a version that did not count, and when the script writes no costs", async () => {
    await show({ ...RUN, shows_days_set_aside: true, rts: { ...RUN.rts!, tries: null, has_costs: false } });
    expect(text()).toContain("not counted in this run");
    expect(text()).toContain("costs paid: none in the script");
  });

  it("starts the last twelve months a day after", () => {
    expect(yearBefore("2024-02-29T00:00:00")).toBe("2023-03-02");
  });
});
