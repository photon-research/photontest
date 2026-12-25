import { describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import NewRtsScriptDialog from "../NewRtsScriptDialog";
import { useRtsScriptStore } from "@/stores/rtsScriptStore";
import { getDefaultData } from "@/api/settings";
import { NEW_RTS_EVENT, RTS_TEMPLATE, rtsTemplateFor, rtsTemplateForYahoo } from "@/templates/rtsTemplate";

vi.mock("@/api/settings", () => ({
  getDefaultData: vi.fn().mockResolvedValue({ default_data: null, effective: { kind: "csv", path: "/data/mine.csv" }, error: null }),
}));

const ROOTS = [
  { id: "builtin", label: "Built-in Examples", path: "/x", builtin: true, accessible: true },
  { id: "r1", label: "Scripts", path: "/home/me/scripts", builtin: false, accessible: true },
];

describe("NewRtsScriptDialog", () => {
  it("creates the file from the template in a library folder and opens it", async () => {
    const createScriptSession = vi.fn().mockResolvedValue({ id: "s9", name: "momentum" });
    useRtsScriptStore.setState({ libraryRoots: vi.fn().mockResolvedValue(ROOTS), createScriptSession });
    const opened = vi.fn();
    window.addEventListener("photondesk:open-session", opened);
    render(<NewRtsScriptDialog />);
    act(() => { window.dispatchEvent(new CustomEvent(NEW_RTS_EVENT)); });
    const select = await screen.findByRole("combobox");
    // Only your own folders: the built-in examples are not a place for new files.
    expect(select.textContent).toContain("Scripts");
    expect(select.textContent).not.toContain("Built-in");
    const name = screen.getByDisplayValue("new_strategy.rts");
    fireEvent.change(name, { target: { value: "momentum.rts" } });
    fireEvent.click(screen.getByRole("button", { name: "Create" }));
    await waitFor(() => expect(createScriptSession).toHaveBeenCalledWith("r1", "momentum.rts", RTS_TEMPLATE, expect.any(Number)));
    await waitFor(() => expect(opened).toHaveBeenCalled());
    expect((opened.mock.calls[0][0] as CustomEvent).detail).toEqual({ sessionId: "s9", name: "momentum" });
    expect(screen.queryByTestId("new-rts-dialog")).toBeNull();
    window.removeEventListener("photondesk:open-session", opened);
  });

  it("offers the ready default scripts folder when there is none, made on create", async () => {
    const createDefaultRoot = vi.fn().mockResolvedValue({ ...ROOTS[1], id: "d1" });
    const createScriptSession = vi.fn().mockResolvedValue({ id: "s9", name: "new_strategy" });
    useRtsScriptStore.setState({
      libraryRoots: vi.fn().mockResolvedValue([ROOTS[0]]),
      defaultRoot: vi.fn().mockResolvedValue({ path: "/home/me/PhotonTest/scripts", root: null }),
      createDefaultRoot,
      createScriptSession,
    });
    render(<NewRtsScriptDialog />);
    act(() => { window.dispatchEvent(new CustomEvent(NEW_RTS_EVENT)); });
    expect((await screen.findByTestId("new-rts-default-folder")).textContent).toContain("/home/me/PhotonTest/scripts");
    fireEvent.click(screen.getByRole("button", { name: "Create" }));
    await waitFor(() => expect(createScriptSession).toHaveBeenCalledWith("d1", "new_strategy.rts", RTS_TEMPLATE, expect.any(Number)));
    expect(createDefaultRoot).toHaveBeenCalledTimes(1);
  });

  it("starts on Yahoo prices of SPY when no default data is set, so that it can run", async () => {
    vi.mocked(getDefaultData).mockResolvedValueOnce({ default_data: null, effective: null, error: null });
    const createScriptSession = vi.fn().mockResolvedValue({ id: "s9", name: "new_strategy" });
    useRtsScriptStore.setState({ libraryRoots: vi.fn().mockResolvedValue(ROOTS), createScriptSession });
    render(<NewRtsScriptDialog />);
    act(() => { window.dispatchEvent(new CustomEvent(NEW_RTS_EVENT)); });
    expect((await screen.findByTestId("new-rts-data-file")).textContent).toContain("Yahoo daily prices of SPY");
    fireEvent.click(await screen.findByRole("button", { name: "Create" }));
    await waitFor(() => expect(createScriptSession).toHaveBeenCalledWith("r1", "new_strategy.rts", rtsTemplateForYahoo(["SPY"]), expect.any(Number)));
  });

  it("starts from a ready script as it is", async () => {
    const createScriptSession = vi.fn().mockResolvedValue({ id: "s9", name: "buy_the_dip" });
    useRtsScriptStore.setState({ libraryRoots: vi.fn().mockResolvedValue(ROOTS), createScriptSession });
    render(<NewRtsScriptDialog />);
    act(() => { window.dispatchEvent(new CustomEvent(NEW_RTS_EVENT)); });
    fireEvent.click(await screen.findByRole("radio", { name: /^Buy the dip: buy SPY or QQQ/ }));
    fireEvent.click(await screen.findByRole("button", { name: "Create" }));
    await waitFor(() => expect(createScriptSession).toHaveBeenCalledWith(
      "r1", "buy_the_dip.rts", expect.stringContaining("Strategy: Dip"), expect.any(Number)));
  });

  it("a new script can go live: cash, and the New York calendar for US stocks", () => {
    expect(rtsTemplateForYahoo(["SPY"])).toContain("    AccountType: Cash\n    Calendar: NYSE\n");
    expect(rtsTemplateForYahoo(["SPY", "BTC-USD"])).not.toContain("Calendar");
  });

  it("starts the script on a chosen data file (Data page: Use in new)", async () => {
    const createScriptSession = vi.fn().mockResolvedValue({ id: "s9", name: "spy_daily" });
    useRtsScriptStore.setState({ libraryRoots: vi.fn().mockResolvedValue(ROOTS), createScriptSession });
    render(<NewRtsScriptDialog />);
    act(() => {
      window.dispatchEvent(new CustomEvent(NEW_RTS_EVENT, { detail: { dataFile: "/data/spy daily.csv", name: "spy daily.csv" } }));
    });
    expect((await screen.findByTestId("new-rts-data-file")).textContent).toContain("/data/spy daily.csv");
    expect(screen.getByDisplayValue("spy_daily.rts")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Create" }));
    await waitFor(() => expect(createScriptSession).toHaveBeenCalledWith("r1", "spy_daily.rts", rtsTemplateFor("/data/spy daily.csv"), expect.any(Number)));
    expect(rtsTemplateFor("/data/spy daily.csv")).toContain("Settings:\n    DataFile: /data/spy daily.csv\n");
  });

  it("can still add another folder when there is none", async () => {
    const addLibraryRoot = vi.fn().mockResolvedValue(ROOTS[1]);
    const libraryRoots = vi.fn().mockResolvedValueOnce([ROOTS[0]]).mockResolvedValue(ROOTS);
    useRtsScriptStore.setState({
      libraryRoots, addLibraryRoot,
      defaultRoot: vi.fn().mockResolvedValue({ path: "/home/me/PhotonTest/scripts", root: null }),
    });
    render(<NewRtsScriptDialog />);
    act(() => { window.dispatchEvent(new CustomEvent(NEW_RTS_EVENT)); });
    const path = await screen.findByLabelText("Folder path");
    fireEvent.change(path, { target: { value: "/home/me/scripts" } });
    fireEvent.click(screen.getByRole("button", { name: "Add" }));
    await waitFor(() => expect(addLibraryRoot).toHaveBeenCalledWith("/home/me/scripts"));
    expect(await screen.findByRole("combobox")).toBeTruthy();
  });
});
