import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import WelcomeTab from "../WelcomeTab";

describe("WelcomeTab", () => {
  it("renders the orientation copy", () => {
    render(<WelcomeTab />);
    expect(screen.getByText("PhotonDesk")).toBeTruthy();
  });

  // X30: demo-data clarity — the first-run dataset is labeled as synthetic.
  it("names the quickstart book and labels the fallback dataset as synthetic", () => {
    render(<WelcomeTab />);
    expect(screen.getAllByText(/synthetic/i).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/Classic ETF Portfolio/).length).toBeGreaterThan(0);
  });

  it("New script opens the new RTS script dialog; Add scripts folder opens the Library", () => {
    const seen: string[] = [];
    const record = (e: Event) => seen.push(e.type + ((e as CustomEvent).detail?.mode ? `:${(e as CustomEvent).detail.mode}` : ""));
    window.addEventListener("photondesk:new-rts-script", record);
    window.addEventListener("photondesk:switch-sidebar", record);
    render(<WelcomeTab />);
    fireEvent.click(screen.getByRole("button", { name: "New script" }));
    fireEvent.click(screen.getByRole("button", { name: "Add scripts folder" }));
    expect(seen).toEqual(["photondesk:new-rts-script", "photondesk:switch-sidebar:library"]);
    window.removeEventListener("photondesk:new-rts-script", record);
    window.removeEventListener("photondesk:switch-sidebar", record);
  });

  it("the Browse Recent Runs CTA dispatches photondesk:open-recent-runs", () => {
    const dispatchSpy = vi.spyOn(window, "dispatchEvent");
    render(<WelcomeTab />);

    fireEvent.click(screen.getByRole("button", { name: /browse recent runs/i }));

    const event = dispatchSpy.mock.calls
      .map((c) => c[0])
      .find(
        (e) => e instanceof CustomEvent && e.type === "photondesk:open-recent-runs",
      );
    expect(event).toBeTruthy();
  });
});
