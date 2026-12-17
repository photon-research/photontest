import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import HeldOrdersPanel from "../HeldOrdersPanel";
import type { HeldOrderList } from "@/types/live";

const HELD: HeldOrderList = {
  event_id: "ev-1", status: "held", approvable: true, deadline: "2026-12-16T14:30:00+00:00", digest: "ab".repeat(32),
  items: [
    { id: "r1", kind: "reduce", symbol: "BBB", side: "sell", quantity: 2, order_type: "market", editable: false },
    { id: "o1", kind: "order", symbol: "AAA", side: "buy", quantity: 5, order_type: "market", limit_price: null,
      stop_price: null, editable: true },
  ],
};

const getHeldOrders = vi.fn();
const approveHeldOrders = vi.fn();
const rejectHeldOrders = vi.fn();

vi.mock("@/api/live", () => ({
  getHeldOrders: (...args: unknown[]) => getHeldOrders(...args),
  approveHeldOrders: (...args: unknown[]) => approveHeldOrders(...args),
  rejectHeldOrders: (...args: unknown[]) => rejectHeldOrders(...args),
}));

beforeEach(() => {
  getHeldOrders.mockReset().mockResolvedValue([HELD]);
  approveHeldOrders.mockReset().mockResolvedValue({ outcome: "submitted", submitted_orders: 2, closed_positions: 1,
    reasons: [] });
  rejectHeldOrders.mockReset().mockResolvedValue({ ...HELD, status: "rejected", approvable: false });
});

describe("HeldOrdersPanel", () => {
  it("shows nothing when no list waits", async () => {
    getHeldOrders.mockResolvedValue([{ ...HELD, approvable: false, status: "expired" }]);
    const { container } = render(<HeldOrdersPanel deploymentId="dep" />);
    await waitFor(() => expect(getHeldOrders).toHaveBeenCalled());
    expect(container.textContent).toBe("");
  });

  it("lets an entry be lowered but not an exit, and sends the list's digest with the edits", async () => {
    render(<HeldOrdersPanel deploymentId="dep" />);
    const input = await screen.findByLabelText("Quantity for o1");
    expect(screen.queryByLabelText("Quantity for r1")).toBeNull();
    expect(screen.getByText("exit: approve or reject with the list")).toBeTruthy();
    fireEvent.change(input, { target: { value: "3" } });
    fireEvent.click(screen.getByText("Approve and send"));
    expect(screen.getByText(/with o1 to 3/)).toBeTruthy();
    fireEvent.click(screen.getByText("Send"));
    await waitFor(() => expect(approveHeldOrders).toHaveBeenCalledWith("dep", "ev-1", HELD.digest, { o1: 3 }));
  });

  it("refuses a raised quantity before asking", async () => {
    render(<HeldOrdersPanel deploymentId="dep" />);
    fireEvent.change(await screen.findByLabelText("Quantity for o1"), { target: { value: "9" } });
    expect(screen.getByText("A quantity may only go down, to 0 at least.")).toBeTruthy();
    expect((screen.getByText("Approve and send") as HTMLButtonElement).disabled).toBe(true);
  });

  it("rejects the list", async () => {
    render(<HeldOrdersPanel deploymentId="dep" />);
    fireEvent.click(await screen.findByText("Reject"));
    fireEvent.click(screen.getAllByText("Reject").at(-1)!);
    await waitFor(() => expect(rejectHeldOrders).toHaveBeenCalledWith("dep", "ev-1"));
  });

  it("sends the list the dialog was opened on, even when a newer list arrives meanwhile", async () => {
    render(<HeldOrdersPanel deploymentId="dep" pollIntervalMs={20} />);
    fireEvent.change(await screen.findByLabelText("Quantity for o1"), { target: { value: "2" } });
    fireEvent.click(screen.getByText("Approve and send"));
    getHeldOrders.mockResolvedValue([{ ...HELD, event_id: "ev-2", digest: "cd".repeat(32) }]);
    await new Promise((resolve) => setTimeout(resolve, 120));
    fireEvent.click(screen.getByText("Send"));
    await waitFor(() => expect(approveHeldOrders).toHaveBeenCalledWith("dep", "ev-1", HELD.digest, { o1: 2 }));
  });

  it("keeps the open dialog's list when a refresh fails meanwhile", async () => {
    render(<HeldOrdersPanel deploymentId="dep" pollIntervalMs={20} />);
    fireEvent.click(await screen.findByText("Approve and send"));
    getHeldOrders.mockRejectedValue(new Error("daemon down"));
    await new Promise((resolve) => setTimeout(resolve, 120));
    fireEvent.click(screen.getByText("Send"));
    await waitFor(() => expect(approveHeldOrders).toHaveBeenCalledWith("dep", "ev-1", HELD.digest, {}));
  });

  it("says when an approved list was out of date", async () => {
    approveHeldOrders.mockResolvedValue({ outcome: "skipped", submitted_orders: 0, closed_positions: 0,
      reasons: ["held_orders_stale"] });
    render(<HeldOrdersPanel deploymentId="dep" />);
    fireEvent.click(await screen.findByText("Approve and send"));
    fireEvent.click(screen.getByText("Send"));
    expect(await screen.findByText(/Stopped: the account changed/)).toBeTruthy();
  });

  it("shows a daemon refusal", async () => {
    approveHeldOrders.mockRejectedValue(new Error("this list is expired: nothing sent"));
    render(<HeldOrdersPanel deploymentId="dep" />);
    fireEvent.click(await screen.findByText("Approve and send"));
    fireEvent.click(screen.getByText("Send"));
    expect(await screen.findByRole("alert")).toBeTruthy();
  });
});
