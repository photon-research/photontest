import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import faultTable from "../../../../../backend/tests/fixtures/live_fault_table.json";
import saved from "../../../../../backend/tests/fixtures/live_days.json";

vi.mock("@/api/live", () => ({
  setLiveDaemon: vi.fn(), listDaemons: vi.fn(), getLiveOverview: vi.fn(), getLiveStatus: vi.fn(async () => ({ available: true })),
  listDeployments: vi.fn(async () => []), getLiveState: vi.fn(), getFaultTable: vi.fn(), getNextOrders: vi.fn(async () => ({ when: null, due: null, can_ask: false, say: "No next event: this book is off.", answer: null })), getDays: vi.fn(), getDay: vi.fn(), haltDeployment: vi.fn(async () => {}),
}));
import * as api from "@/api/live";
import { useLiveStore } from "@/stores/liveStore";
import PhoneLive from "../PhoneLive";

const book = (deployment_id: string, state = "active", level = "ok") => ({ deployment_id, name: `Book ${deployment_id}`, mode: "paper", state, level, broker_ref: "alpaca" });
const daemon = (name: string, deployments: object[], available = true) => ({ name, url: "http://d", available, error: available ? null : "refused", kill_switch_active: false, deployments });
const STATE = {
  deployment_id: "a", state: "active", reason: "", level: "warning", faults: ["symbol_data_stale:SOLUSDT"], kill_switch_active: false,
  last_cycle_completed_at: null, next_cycle_due_at: null, protection: { authority: "full", symbols: [{ symbol: "ETHUSDT", status: "missing" }] },
};
const mock = (name: keyof typeof api) => api[name] as unknown as ReturnType<typeof vi.fn>;

describe("PhoneLive", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    useLiveStore.setState(useLiveStore.getInitialState());
    mock("listDaemons").mockResolvedValue([{ name: "one" }, { name: "two" }]);
    mock("getLiveOverview").mockResolvedValue({ daemons: [daemon("one", [book("off", "disabled"), book("a", "active", "warning")]), daemon("two", [book("b")])] });
    mock("getLiveState").mockResolvedValue(STATE);
    mock("getFaultTable").mockResolvedValue(faultTable);
    mock("getDays").mockResolvedValue(saved.index);
    mock("getDay").mockImplementation(async (_id: string, day: string) => (saved.days as Record<string, object>)[day]);
  });

  it("lists the books of every server, a book that is off last, and opens one on what is wrong now", async () => {
    render(<PhoneLive />);
    const rows = within(await screen.findByRole("list", { name: "Books" })).getAllByRole("button");
    expect(rows.map((row) => row.textContent)).toEqual(["Book awarningactive", "Book bokactive", "Book offdisabled"]);
    fireEvent.click(rows[0]);
    expect(await screen.findByText(/^Now: no stop at the broker for ETHUSDT, and 1 more\./)).toBeTruthy();
    expect(await screen.findByText("Wed 16 Dec: OK")).toBeTruthy();
    expect(screen.getByRole("region", { name: "Next orders" }).textContent).toContain("No next event");
    expect(await screen.findByRole("grid", { name: "Strategies" })).toBeTruthy();
    expect(screen.queryByText("Details")).toBeNull();
    fireEvent.click(screen.getByRole("tab", { name: "Problems 2" }));
    const problems = within(screen.getByRole("list", { name: "Problems now" })).getAllByRole("listitem");
    expect(problems[0].textContent).toBe("no stop at the broker for ETHUSDTPhotonLive: At its next check it sets the stop again. If the broker does not "
      + "take it, it closes the position.You: Check the position at the broker.");
    fireEvent.click(screen.getByRole("button", { name: "‹ All books" }));
    expect(screen.getByRole("list", { name: "Books" })).toBeTruthy();
  });

  it("offers Halt with its confirmation, and no other action", async () => {
    render(<PhoneLive />);
    fireEvent.click(await screen.findByText("Book a"));
    fireEvent.click(await screen.findByRole("button", { name: "Halt" }));
    expect(api.haltDeployment).not.toHaveBeenCalled();
    const dialog = screen.getByRole("dialog", { name: "Halt deployment" });
    fireEvent.click(within(dialog).getByRole("button", { name: "Halt" }));
    await waitFor(() => expect(api.haltDeployment).toHaveBeenCalledWith("a", undefined));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(screen.queryByRole("button", { name: /Enable|Disable|Edit|Delete|Kill|New/ })).toBeNull();
  });

  it("opens the book of a message on the tab it names", async () => {
    await useLiveStore.getState().openLink({ deploymentId: "b", tab: "Problems", date: null });
    render(<PhoneLive />);
    expect(await screen.findByRole("list", { name: "Problems now" })).toBeTruthy();
    expect(screen.getByText("Book b")).toBeTruthy();
    expect(useLiveStore.getState().selectedDaemon).toBe("two");
  });

  it("without an answer says so, and never what is wrong or right now", async () => {
    mock("listDaemons").mockResolvedValue([{ name: "one" }]);
    mock("getLiveOverview").mockResolvedValue({ daemons: [daemon("one", [], false)] });
    mock("getLiveState").mockRejectedValue(new Error("no answer"));
    await useLiveStore.getState().openLink({ deploymentId: "a", tab: null, date: null });
    render(<PhoneLive />);
    expect(await screen.findByText("No answer from PhotonLive. A book that runs goes on.")).toBeTruthy();
    expect(await screen.findByText("Now: not known, PhotonLive gave no answer.")).toBeTruthy();
    expect(screen.queryByText(/no problem/)).toBeNull();
    expect(screen.getByRole("tab", { name: "Problems" })).toBeTruthy();
  });
});
