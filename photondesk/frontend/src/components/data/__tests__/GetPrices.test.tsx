import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import GetPrices from "../GetPrices";
import { getYahooPrices } from "@/api/data";
import { setDefaultData } from "@/api/settings";
import { NEW_RTS_EVENT, rtsTemplateForYahoo } from "@/templates/rtsTemplate";

vi.mock("@/api/data", () => ({ getYahooPrices: vi.fn() }));
vi.mock("@/api/settings", () => ({ setDefaultData: vi.fn().mockResolvedValue({}) }));

const get = (symbols: string) => {
  render(<GetPrices />);
  fireEvent.change(screen.getByLabelText("Get prices", { selector: "input" }), { target: { value: symbols } });
  fireEvent.click(screen.getByRole("button", { name: "Get" }));
};

describe("GetPrices", () => {
  beforeEach(() => { vi.clearAllMocks(); });

  it("gets the typed symbols and offers them to a script", async () => {
    vi.mocked(getYahooPrices).mockResolvedValue({ symbols: ["SPY", "QQQ"], start: "1993-01-29", end: "2026-12-21", folder: "/me/yahoo", behind: {} });
    get("spy, qqq");
    await screen.findByText(/Saved SPY, QQQ: 1993-01-29 to 2026-12-21/);
    expect(getYahooPrices).toHaveBeenCalledWith(["spy", "qqq"]);
    expect(screen.getByText(/DataSource: Yahoo/).textContent).toBe("Import:\n    DataSource: Yahoo\n    IncludeList: SPY, QQQ\n");

    const asked = vi.fn();
    window.addEventListener(NEW_RTS_EVENT, asked);
    fireEvent.click(screen.getByText("New script with these prices"));
    window.removeEventListener(NEW_RTS_EVENT, asked);
    expect((asked.mock.calls[0][0] as CustomEvent).detail).toEqual({ symbols: ["SPY", "QQQ"] });
    expect(rtsTemplateForYahoo(["SPY", "QQQ"])).toContain("    IncludeList: SPY, QQQ\n\nSettings:\n    AccountSize");

    fireEvent.click(screen.getByText("Set as default data"));
    await waitFor(() => expect(setDefaultData).toHaveBeenCalledWith("yahoo:SPY,QQQ"));
  });

  it("names the symbols that are behind instead of one last day for all", async () => {
    vi.mocked(getYahooPrices).mockResolvedValue({ symbols: ["SPY", "QQQ"], start: "1993-01-29", end: "2026-12-21", folder: "/me/yahoo", behind: { QQQ: "2026-12-18" } });
    get("SPY QQQ");
    const said = (await screen.findByRole("status")).textContent;
    expect(said).toContain("Saved SPY, QQQ: from 1993-01-29, the newest to 2026-12-21. Behind: QQQ (last day 2026-12-18).");
  });

  it("shows the server's words for a symbol Yahoo does not have", async () => {
    vi.mocked(getYahooPrices).mockRejectedValue(new Error('422: {"detail":"Yahoo Finance has no prices for NOPE."}'));
    get("NOPE");
    expect((await screen.findByRole("alert")).textContent).toBe("Yahoo Finance has no prices for NOPE.");
  });
});
