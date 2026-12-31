import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { TradeAnswer } from "@/types/live";

const { checkHealth, tradeScript, checkForLive, listAccounts } = vi.hoisted(() => ({
  checkHealth: vi.fn(), tradeScript: vi.fn(), checkForLive: vi.fn(), listAccounts: vi.fn() }));
vi.mock("@/api/client", async (original) => ({ ...(await original<typeof import("@/api/client")>()), checkHealth }));
vi.mock("@/api/live", () => ({ tradeScript, checkForLive, listAccounts }));
import { ApiError } from "@/api/client";
import TradeDialog from "../TradeDialog";

const FINE: TradeAnswer = {
  problems: [], name: "book", account: "paper", new: true, changes: [], trades: { Dip: ["SPY", "QQQ"] }, id: null,
  summary: [["May buy", "SPY, QQQ"], ["First orders", "today at 15:47"]], notes: ["It never borrows."], details: ["Prices from Yahoo."], money: 8200, free: 8200, digest: "d1", started: false,
};
const account = (kind: string, number: string) => ({ ref: kind, kind, broker: "Alpaca", number, connected: true, ready: true, say: "", value: 1, free: 1 });
const onClose = vi.fn();
const onFix = vi.fn();
const onTest = vi.fn();
const events: CustomEvent[] = [];
const keep = (e: Event) => { events.push(e as CustomEvent); };
const EVENTS = ["photondesk:rts-jump", "photondesk:open-live"];
const open = async () => { render(<TradeDialog sessionId="s1" path="/books/book.rts" onClose={onClose} onFix={onFix} onTest={onTest} />); await act(async () => {}); };
const button = (name: string) => screen.getByRole("button", { name });
const amount = (value: string) => fireEvent.change(screen.getByRole("textbox"), { target: { value } });

describe("TradeDialog", () => {
  beforeEach(() => {
    vi.resetAllMocks();
    events.length = 0;
    checkHealth.mockResolvedValue({ live_routes: true });
    listAccounts.mockResolvedValue([account("paper", "PA0001")]);
    tradeScript.mockResolvedValue(FINE);
    EVENTS.forEach((name) => window.addEventListener(name, keep));
  });
  afterEach(() => { cleanup(); EVENTS.forEach((name) => window.removeEventListener(name, keep)); });

  it("shows money, symbols and first orders, the rest behind Details, and one yes starts exactly that", async () => {
    await open();
    expect(screen.getByRole("dialog", { name: "Trade book" })).toBeTruthy();
    expect(screen.getByRole("textbox")).toHaveProperty("value", "8,200");
    expect(screen.getByText("of $8,200 free")).toBeTruthy();
    expect(screen.getByText("SPY, QQQ")).toBeTruthy();
    expect(screen.getByText("today at 15:47")).toBeTruthy();
    expect(screen.getByText("It never borrows.").closest("details")).toBeNull();
    expect(screen.getByText("Prices from Yahoo.").closest("details")?.open).toBe(false);
    expect(tradeScript.mock.calls).toEqual([["s1", {}]]);
    tradeScript.mockResolvedValueOnce({ ...FINE, id: "new-1", started: true });
    fireEvent.click(button("Start on paper"));
    await waitFor(() => expect(onClose).toHaveBeenCalled());
    // the untouched amount is "all that is free": the very request the digest answers
    expect(tradeScript).toHaveBeenLastCalledWith("s1", { digest: "d1" });
    expect(events.map((e) => [e.type, e.detail])).toEqual([["photondesk:open-live", "new-1"]]);
  });

  it("another amount gets its own answer first, and starts by itself only when nothing else differs", async () => {
    await open();
    amount("9,000");
    expect(button("Start on paper")).toHaveProperty("disabled", true); // more than is free
    amount("5,000");
    tradeScript.mockResolvedValueOnce({ ...FINE, money: 5000, digest: "d2", notes: ["It can buy one share only."] });
    fireEvent.click(button("Start on paper"));
    expect(await screen.findByText("Something is different now. Please read it again.")).toBeTruthy();
    expect(tradeScript).toHaveBeenLastCalledWith("s1", { account: "paper", money: 5000 });
    expect(onClose).not.toHaveBeenCalled();
    amount("4000");
    tradeScript.mockResolvedValueOnce({ ...FINE, money: 4000, digest: "d3", notes: ["It can buy one share only."] }).mockResolvedValueOnce({ ...FINE, started: true });
    fireEvent.click(button("Start on paper"));
    await waitFor(() => expect(onClose).toHaveBeenCalled());
    expect(tradeScript).toHaveBeenLastCalledWith("s1", { account: "paper", money: 4000, digest: "d3" });
  });

  it("real money: the person types the amount, in a red window", async () => {
    listAccounts.mockResolvedValue([account("paper", "PA0001"), account("real", "004711")]);
    await open();
    const REAL = { ...FINE, account: "real", free: 25000, money: null, digest: "" }; // no digest before there is an amount
    tradeScript.mockResolvedValue(REAL);
    fireEvent.click(screen.getByRole("radio", { name: /REAL MONEY Alpaca …4711/ }));
    await waitFor(() => expect(tradeScript).toHaveBeenLastCalledWith("s1", { account: "real" }));
    const start = await screen.findByRole("button", { name: "Start with real money" });
    expect(screen.getByRole("textbox")).toHaveProperty("value", "");
    expect(start).toHaveProperty("disabled", true);
    expect(screen.getByRole("dialog").className).toContain("border-red-500");
    amount("30,000");
    expect(start).toHaveProperty("disabled", true);
    amount("20,000");
    expect(start).toHaveProperty("disabled", false);
    tradeScript.mockResolvedValueOnce({ ...REAL, money: 20000, digest: "r1" }).mockResolvedValueOnce({ ...REAL, id: "r", started: true });
    fireEvent.click(start);
    await waitFor(() => expect(onClose).toHaveBeenCalled());
    expect(tradeScript).toHaveBeenLastCalledWith("s1", { account: "real", money: 20000, digest: "r1" });
  });

  it("real money the first time: nothing starts before the box with the terms is checked, and the yes goes with the start only", async () => {
    listAccounts.mockResolvedValue([account("paper", "PA0001"), account("real", "004711")]);
    await open();
    expect(screen.queryByRole("checkbox")).toBeNull(); // paper needs none
    const REAL = { ...FINE, account: "real", money: null, digest: "", terms: { accepted: false, say: "Every order is yours.", link: "https://terms" } };
    tradeScript.mockResolvedValue(REAL);
    fireEvent.click(screen.getByRole("radio", { name: /REAL MONEY/ }));
    const start = await screen.findByRole("button", { name: "Start with real money" });
    amount("5,000");
    expect(start).toHaveProperty("disabled", true);
    expect(screen.getByRole("link", { name: "Read the terms" })).toHaveProperty("href", "https://terms/");
    fireEvent.click(screen.getByRole("checkbox", { name: /^Every order is yours\. I accept/ }));
    expect(start).toHaveProperty("disabled", false);
    tradeScript.mockResolvedValueOnce({ ...REAL, money: 5000, digest: "r1" }).mockResolvedValueOnce({ ...REAL, started: true });
    fireEvent.click(start);
    await waitFor(() => expect(onClose).toHaveBeenCalled());
    expect(tradeScript.mock.calls.slice(-2)).toEqual([["s1", { account: "real", money: 5000 }], ["s1", { account: "real", money: 5000, digest: "r1", accept_terms: true }]]);
  });

  it("what its test holds is bought only when the box is checked, with an answer of its own", async () => {
    const note = (text: string) => ["It never borrows.", `Its test holds 11 SPY, 4 QQQ now. ${text}`];
    const holds = { ...FINE, test_holds: [{ symbol: "SPY", shares: 11 }, { symbol: "QQQ", shares: 4 }], notes: note("The script starts empty.") };
    tradeScript.mockResolvedValue(holds);
    await open();
    const box = screen.getByRole("checkbox", { name: "Its test holds 11 SPY, 4 QQQ today. Buy them at the next open too." });
    expect(box).toHaveProperty("checked", false);
    expect(screen.queryByText(/The script starts empty/)).toBeNull(); // the box says it
    fireEvent.click(box);
    tradeScript.mockResolvedValueOnce({ ...holds, digest: "t1", notes: note("It buys them.") }).mockResolvedValueOnce({ ...holds, started: true });
    fireEvent.click(button("Start on paper"));
    await waitFor(() => expect(onClose).toHaveBeenCalled());
    expect(tradeScript.mock.calls.slice(-2)).toEqual([["s1", { account: "paper", as_the_test: true }], ["s1", { account: "paper", as_the_test: true, digest: "t1" }]]);
  });

  it("holdings that show only once there is an amount are read before the yes", async () => {
    await open();
    expect(screen.queryByRole("checkbox")).toBeNull();
    amount("5000");
    tradeScript.mockResolvedValueOnce({ ...FINE, money: 5000, digest: "d2", test_holds: [{ symbol: "SPY", shares: 7 }] });
    fireEvent.click(button("Start on paper"));
    expect(await screen.findByRole("checkbox", { name: "Its test holds 7 SPY today. Buy it at the next open too." })).toBeTruthy();
    expect(onClose).not.toHaveBeenCalled();
  });

  it("a changed script shows what changes and takes no money", async () => {
    tradeScript.mockResolvedValue({ ...FINE, new: false, changes: ["Quantity: 98 became 90"], digest: "c1" });
    await open();
    expect(screen.getByRole("dialog", { name: "Use the new version of book?" })).toBeTruthy();
    expect(screen.getByRole("list", { name: "What changes" }).textContent).toBe("Quantity: 98 became 90");
    expect(screen.queryByRole("textbox")).toBeNull();
    tradeScript.mockResolvedValueOnce({ ...FINE, started: true });
    fireEvent.click(button("Use the new version"));
    await waitFor(() => expect(tradeScript).toHaveBeenLastCalledWith("s1", { digest: "c1" }));
  });

  it("the yes to a changed script with real money names its amount", async () => {
    listAccounts.mockResolvedValue([account("paper", "PA0001"), account("real", "004711")]);
    tradeScript.mockResolvedValue({ ...FINE, account: "real", new: false, money: 5000, changes: ["Quantity: 98 became 90"], digest: "c1" });
    await open();
    expect(await screen.findByText("$5,000")).toBeTruthy();
    fireEvent.click(button("Use the new version"));
    await waitFor(() => expect(tradeScript).toHaveBeenLastCalledWith("s1", { money: 5000, digest: "c1" }));
  });

  it("the version that trades already offers no start", async () => {
    tradeScript.mockResolvedValue({ ...FINE, new: false, digest: undefined });
    await open();
    expect(screen.getByText("This version trades already. Nothing changes.")).toBeTruthy();
    expect(screen.queryByRole("button", { name: /Start|Use/ })).toBeNull();
  });

  it("a start refused because something changed asks again and does not repeat the old yes", async () => {
    await open();
    tradeScript.mockRejectedValueOnce(new ApiError(409, '{"detail":"What you saw is no longer what would start. Nothing was started."}'));
    fireEvent.click(button("Start on paper"));
    expect(await screen.findByText(/^What you saw is no longer/)).toBeTruthy();
    fireEvent.click(button("Try again"));
    await waitFor(() => expect(button("Start on paper")).toHaveProperty("disabled", false));
    expect(tradeScript).toHaveBeenLastCalledWith("s1", { account: "paper" });
  });

  it("without an account leads to the Live page", async () => {
    tradeScript.mockResolvedValue({ ...FINE, account: "", problems: [{ where: "account", problem: "There is no paper account here yet.", fix: "Connect one." }] });
    await open();
    expect(button("Open Live")).toBeTruthy();
  });

  it("a script changed since its test is tested again with one press", async () => {
    tradeScript.mockResolvedValue({ ...FINE, problems: [{ where: "the test", problem: "You changed the script after this test.", fix: "Test it again." }] });
    await open();
    expect(screen.queryByRole("button", { name: "Try again" })).toBeNull();
    fireEvent.click(button("Test again"));
    expect(onTest).toHaveBeenCalledOnce();
    expect(onClose).toHaveBeenCalled();
    expect(tradeScript).toHaveBeenCalledTimes(1);
  });

  it("a start under way is not cancelled by closing the window, and the window says so", async () => {
    await open();
    tradeScript.mockReturnValueOnce(new Promise(() => {}));
    fireEvent.click(button("Start on paper"));
    expect(await screen.findByText(/^Starting\. .*it goes on if you close this window\.$/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Cancel" })).toBeNull();
    expect(button("Close")).toBeTruthy();
  });

  it("a refusal opens its line in the script", async () => {
    tradeScript.mockResolvedValue({ ...FINE, problems: [{ where: "book.rts:12", problem: "No.", fix: "Do this." }] });
    await open();
    expect(button("Try again")).toBeTruthy();
    fireEvent.click(button("book.rts:12"));
    expect(events[0].detail).toEqual({ sessionId: "s1", line: 12, col: 1, end_line: 12, end_col: 1 });
    expect(onClose).toHaveBeenCalled();
  });

  it("a price file: one press uses Yahoo's prices and tests again, and starts nothing", async () => {
    const file = { where: "book.rts:2", problem: "Live scripts read Yahoo's daily prices.", fix: "Write DataSource: Yahoo." };
    tradeScript.mockResolvedValue({ ...FINE, problems: [file] });
    await open();
    expect(screen.queryByRole("button", { name: /Yahoo/ })).toBeNull(); // no ready cure for this one
    cleanup();
    tradeScript.mockResolvedValue({ ...FINE, problems: [{ ...file, fix_text: "Import: ..." }] });
    await open();
    fireEvent.click(button("Use Yahoo's prices and test again"));
    expect(onFix.mock.calls).toEqual([["Import: ..."]]);
    expect(onClose).toHaveBeenCalled();
    expect(tradeScript.mock.calls).toEqual([["s1", {}], ["s1", {}]]);
  });

  it("without PhotonLive running leads to Live, without Pro gives the free answer", async () => {
    tradeScript.mockRejectedValueOnce(new ApiError(503, '{"detail":"live daemon unavailable"}'));
    await open();
    expect(screen.getByText("PhotonLive does not answer.")).toBeTruthy();
    fireEvent.click(button("Open Live"));
    expect(events.map((e) => [e.type, e.detail])).toEqual([["photondesk:open-live", null]]);
    cleanup();
    tradeScript.mockClear();
    checkHealth.mockResolvedValue({ live_routes: false });
    checkForLive.mockResolvedValue({ problems: [], script: { fingerprint: "f", trades: { Dip: ["SPY"] }, notes: [] } });
    await open();
    expect(screen.getByText(/Trading needs PhotonLive Pro/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: /Start|Try again/ })).toBeNull();
    expect(tradeScript).not.toHaveBeenCalled();
  });
});
