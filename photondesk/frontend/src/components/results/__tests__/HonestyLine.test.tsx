import { beforeEach, describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen } from "@testing-library/react";

const api = vi.hoisted(() => ({ getDaysAside: vi.fn(), setDaysAside: vi.fn(), getFollow: vi.fn(), startFollow: vi.fn() }));
vi.mock("@/api/scriptReports", () => api);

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
    api.getFollow.mockReset().mockResolvedValue(null);
    api.startFollow.mockReset();
  });

  it("says the four facts, with the backend's own sentence about the tries", async () => {
    await show();
    expect(text()).toContain("tries of this script: 3");
    expect(text()).toContain("days set aside: none");
    expect(text()).toContain("best five trades: 95% of all winning trades' profit");
    expect(text()).toContain("costs paid: 21");
  });

  it("says what is simulated history, and the numbers on real prices beside it", async () => {
    const simulated = { until: "2010-02-10", note: "Simulated history, not real prices: TQQQ",
      real: { first_day: "2010-02-11", annual_return_pct: 26.01, max_drawdown_pct: 59.74, sharpe: 0.725 } };
    await show({ ...RUN, rts: { ...RUN.rts!, data_used: { ...RUN.rts!.data_used!, simulated } } });
    expect(text()).toContain("simulated history through 2010-02-10; on real prices alone, from 2010-02-11: 26.01% a year, max drawdown 59.74%, Sharpe 0.72");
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

  it("freezes this run's script once, shows a refusal, and then shows the follow", async () => {
    const showFollow = vi.fn();
    await show(RUN, { showFollow });
    fireEvent.click(screen.getByRole("button", { name: "Freeze and follow" }));
    const confirm = screen.getAllByRole("button", { name: "Freeze and follow" }).at(-1)!;
    api.startFollow.mockRejectedValueOnce(new Error('400: {"detail":"Set EndDate: Latest."}'));
    fireEvent.click(confirm);
    await act(async () => {});
    expect(screen.getByRole("alert").textContent).toBe("Set EndDate: Latest.");
    api.startFollow.mockResolvedValueOnce({ name: "dip_2026-12-23", frozen: "2026-12-23", unseen: "14 unseen days, +1.2%", changed: false });
    fireEvent.click(confirm);
    await act(async () => {});
    expect(api.startFollow).toHaveBeenLastCalledWith("s1", "r1");
    expect(text()).toContain("followed since 2026-12-23: 14 unseen days, +1.2%");
    expect(screen.queryByRole("button", { name: /follow/i })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Show" }));
    expect(showFollow).toHaveBeenCalledWith("dip_2026-12-23");
  });

  it("offers a second follow when the script is another one now, but not on the frozen script's own run", async () => {
    api.getFollow.mockResolvedValue({ name: "dip_2026-12-23", frozen: "2026-12-23", unseen: "3 unseen days", changed: true });
    await show(RUN, { showFollow: vi.fn() });
    expect(screen.getByRole("button", { name: "Follow this version too" })).toBeTruthy();
    document.body.innerHTML = "";
    await show({ ...RUN, rts: { ...RUN.rts!, follow: { unseen: "2026-12-24", lines: [] } } }, { showFollow: vi.fn() });
    expect(screen.queryByRole("button", { name: "Follow this version too" })).toBeNull();
  });

  it("starts the last twelve months a day after", () => {
    expect(yearBefore("2024-02-29T00:00:00")).toBe("2023-03-02");
  });
});
