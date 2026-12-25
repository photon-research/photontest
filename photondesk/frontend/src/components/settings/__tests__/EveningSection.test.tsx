import { beforeEach, describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen } from "@testing-library/react";

const api = vi.hoisted(() => ({ getEvening: vi.fn(), setEvening: vi.fn() }));
vi.mock("@/api/settings", () => api);

import EveningPage from "../EveningPage";
import EveningSection from "../EveningSection";

const OFF = { on: false, next: null, host: null, unsent: false, ready: true, page: "ORDERS READY for the open of 12/24/26\n\n    sell 100 SPY" };
const show = async (state: object) => {
  api.getEvening.mockResolvedValue({ ...OFF, ...state });
  render(<EveningSection />);
  await act(async () => {});
};

describe("EveningSection", () => {
  beforeEach(() => { api.getEvening.mockReset(); api.setEvening.mockReset(); });

  it("starts it with an address, shows a refusal, and then when it starts next", async () => {
    await show({});
    expect(screen.getByTestId("evening-section").textContent).toContain("The last page: ORDERS READY for the open of 12/24/26 · Open");
    fireEvent.change(screen.getByLabelText("Address for messages"), { target: { value: " https://ntfy.sh/x1 " } });
    api.setEvening.mockRejectedValueOnce(new Error('422: {"detail":"ntfy.sh did not take a message"}'));
    fireEvent.click(screen.getByRole("button", { name: "Start every evening" }));
    await act(async () => {});
    expect(screen.getByRole("alert").textContent).toBe("ntfy.sh did not take a message");
    api.setEvening.mockResolvedValueOnce({ ...OFF, on: true, next: "on 12/24 at 22:15", host: "ntfy.sh" });
    fireEvent.click(screen.getByRole("button", { name: "Start every evening" }));
    await act(async () => {});
    expect(api.setEvening).toHaveBeenLastCalledWith(true, "https://ntfy.sh/x1");
    expect(screen.getByText("On. It starts next on 12/24 at 22:15. Messages go to ntfy.sh.")).toBeTruthy();
    api.setEvening.mockResolvedValueOnce(OFF);
    fireEvent.click(screen.getByRole("button", { name: "Stop" }));
    await act(async () => {});
    expect(api.setEvening).toHaveBeenLastCalledWith(false, undefined);
  });

  it("says how to give it a script, and offers no switch before that", async () => {
    await show({ ready: false, page: null });
    expect(screen.getByText(/photontest evening dip\.rts/)).toBeTruthy();
    expect(screen.queryByRole("button")).toBeNull();
  });

  it("opens the page as a tab, and the tab reads a newer page when it is opened again", async () => {
    const open = vi.fn();
    window.addEventListener("photondesk:open-evening", open);
    await show({});
    render(<EveningPage />);
    await act(async () => {});
    expect(screen.getByLabelText("Order list").textContent).toBe(OFF.page);
    api.getEvening.mockResolvedValue({ ...OFF, page: "NOTHING DUE" });
    fireEvent.click(screen.getByRole("button", { name: "Open" }));
    await act(async () => {});
    expect(open).toHaveBeenCalledOnce();
    expect(screen.getByLabelText("Order list").textContent).toBe("NOTHING DUE");
    window.removeEventListener("photondesk:open-evening", open);
  });
});
