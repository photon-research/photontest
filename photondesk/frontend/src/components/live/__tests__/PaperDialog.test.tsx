import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";

const { checkHealth, preparePaper, checkForLive } = vi.hoisted(() => ({ checkHealth: vi.fn(), preparePaper: vi.fn(), checkForLive: vi.fn() }));
vi.mock("@/api/client", async (original) => ({ ...(await original<typeof import("@/api/client")>()), checkHealth }));
vi.mock("@/api/live", () => ({ preparePaper, checkForLive }));

import { ApiError } from "@/api/client";
import PaperDialog from "../PaperDialog";

const FINE = {
  problems: [], warnings: [], deployment_id: null, account: { account_id: "paper-1" },
  script: { fingerprint: "f", trades: { Dip: ["SPY"] }, notes: ["The account is worth 100,000 now."] },
};
const refused = (where: string, problem: string, fix: string) => ({ ...FINE, script: null, problems: [{ where, problem, fix }] });
const onClose = vi.fn();
const open = () => render(<PaperDialog sessionId="s1" path="/books/book.rts" onClose={onClose} />);
const events: CustomEvent[] = [];
const keep = (e: Event) => { events.push(e as CustomEvent); };

describe("PaperDialog", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    events.length = 0;
    checkHealth.mockResolvedValue({ live_routes: true });
    ["photondesk:rts-jump", "photondesk:open-deployment"].forEach((name) => window.addEventListener(name, keep));
  });
  afterEach(() => {
    cleanup();
    ["photondesk:rts-jump", "photondesk:open-deployment"].forEach((name) => window.removeEventListener(name, keep));
  });

  const PRO = "Paper trading needs PhotonLive Pro, a separate product. It runs on Linux.";
  const alone = () => {
    expect(screen.getByText(PRO)).toBeTruthy();
    expect(screen.getByRole("link", { name: "photonresearch.dev" })).toBeTruthy();
    expect(screen.getByText(/use Orders/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: /Try again|Create it/ })).toBeNull();
    expect(preparePaper).not.toHaveBeenCalled();
  };

  it("without the live part: answers for the script, then says what paper trading needs", async () => {
    checkHealth.mockResolvedValue({ live_routes: false });
    checkForLive.mockResolvedValue({ problems: [], script: { trades: { Dip: ["SPY"] }, notes: [] } });
    open();
    expect(await screen.findByText(/^Live can read this script\./)).toBeTruthy();
    expect(screen.getByTestId("script-trades").textContent).toContain("Dip may buy: SPY");
    alone();
  });

  it("without the live part, a script live cannot run: what to change, with its line", async () => {
    checkHealth.mockResolvedValue({ live_routes: false });
    checkForLive.mockResolvedValue({ script: null, problems: [{ where: "book.rts:12", problem: "Live scripts cannot use ExitStop yet.", fix: "Join it." }] });
    open();
    expect(await screen.findByText("Not yet. Fix these first:")).toBeTruthy();
    alone();
    fireEvent.click(screen.getByRole("button", { name: "book.rts:12" }));
    expect(events.map((e) => [e.type, e.detail.line])).toEqual([["photondesk:rts-jump", 12]]);
  });

  it("without the live part, a script that does not read: the reason, and still what paper trading needs", async () => {
    checkHealth.mockResolvedValue({ live_routes: false });
    checkForLive.mockRejectedValue(new ApiError(409, '{"detail":"The script does not read any more: gone"}'));
    open();
    expect(await screen.findByText(/does not read any more/)).toBeTruthy();
    alone();
  });

  it("with the server down: shows the command, and Try again asks again", async () => {
    preparePaper.mockRejectedValueOnce(new ApiError(503, '{"detail":"live daemon unavailable"}')).mockResolvedValue(FINE);
    open();
    expect(await screen.findByText("PhotonLive does not answer. Start it, or open the connection to its server, then try again:")).toBeTruthy();
    expect(screen.getByText(/^photontest-live setup .*photontest-live start$/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByRole("button", { name: "Create it, not started" })).toBeTruthy();
  });

  it("before anything is set up: answers for the script, says how to start, and creates nothing", async () => {
    preparePaper.mockResolvedValue({ ...FINE, account: null, alone: true });
    open();
    expect(await screen.findByText(/^Live can read this script\. PhotonLive does not answer yet/)).toBeTruthy();
    expect(screen.getByText(/^photontest-live setup .*photontest-live start$/)).toBeTruthy();
    expect(screen.getByTestId("script-trades").textContent).toContain("Dip may buy: SPY");
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    await waitFor(() => expect(preparePaper).toHaveBeenCalledTimes(2));
    expect(preparePaper.mock.calls[1]).toEqual(["s1", false, undefined]);
  });

  it.each([
    ["no paper account", refused("broker_ref", "No Alpaca paper account is connected.", "Put the paper keys in the file.")],
    ["an account in use", refused("account_ref", "The account has positions or orders in GLD.", "Close them first.")],
  ])("%s: the daemon's own words, and nothing to create", async (_, answer) => {
    preparePaper.mockResolvedValue(answer);
    open();
    expect(await screen.findByText(answer.problems[0].problem)).toBeTruthy();
    expect(screen.getByText(answer.problems[0].fix)).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Create it, not started" })).toBeNull();
    expect(screen.queryByRole("button", { name: answer.problems[0].where })).toBeNull();
  });

  it("a refused script: a click goes to the line, but not for an Include", async () => {
    preparePaper.mockResolvedValue({ ...FINE, script: null, problems: [
      { where: "book.rts:12", problem: "Live scripts can only buy (Side: Long).", fix: "Change it." },
      { where: "rules.rts:3", problem: "Live scripts cannot use Column( yet.", fix: "Take it out." }] });
    open();
    fireEvent.click(await screen.findByRole("button", { name: "book.rts:12" }));
    expect(events.map((e) => [e.type, e.detail.sessionId, e.detail.line])).toEqual([["photondesk:rts-jump", "s1", 12]]);
    expect(onClose).toHaveBeenCalled();
    expect(screen.queryByRole("button", { name: "rules.rts:3" })).toBeNull();
  });

  it("all fine: shows what it buys, creates only on the second press, and opens the deployment", async () => {
    preparePaper.mockResolvedValueOnce(FINE).mockResolvedValueOnce({ ...FINE, deployment_id: "d1" });
    open();
    expect((await screen.findByTestId("script-trades")).textContent).toContain("Dip may buy: SPY");
    expect(screen.getByText(/on the paper account paper-1/)).toBeTruthy();
    expect(preparePaper.mock.calls).toEqual([["s1", false, undefined]]);
    fireEvent.click(screen.getByRole("button", { name: "Create it, not started" }));
    await waitFor(() => expect(onClose).toHaveBeenCalled());
    expect(preparePaper.mock.calls[1]).toEqual(["s1", true, undefined]);
    expect(events.map((e) => [e.type, e.detail])).toEqual([["photondesk:open-deployment", "d1"]]);
  });

  it("a changed script that runs already: shows the change, and sends it only with the digest of that list", async () => {
    const change = { ...FINE, digest: "d-1", script: { ...FINE.script, changes: ["Hold 5 became 3", "Dip: MaxPositions 2 is new"] } };
    preparePaper.mockResolvedValueOnce(change).mockResolvedValueOnce({ ...change, deployment_id: "d1" });
    open();
    expect(await screen.findByText("Send the new version of this script?")).toBeTruthy();
    expect(screen.getByTestId("script-trades").textContent).toContain("Hold 5 became 3\nDip: MaxPositions 2 is new");
    expect(onClose).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Approve and send it" }));
    await waitFor(() => expect(onClose).toHaveBeenCalled());
    expect(preparePaper.mock.calls[1]).toEqual(["s1", true, "d-1"]);
    expect(events.map((e) => [e.type, e.detail])).toEqual([["photondesk:open-deployment", "d1"]]);
  });

  it("a changed script that waits: shows the change, and sending it starts nothing", async () => {
    preparePaper.mockResolvedValue({ ...FINE, script: { ...FINE.script, changes: ["Hold 5 became 3"] } });
    open();
    expect(await screen.findByText(/It waits, not started/)).toBeTruthy();
    expect(screen.getByTestId("script-trades").textContent).toContain("Hold 5 became 3");
    fireEvent.click(screen.getByRole("button", { name: "Send it, not started" }));
    await waitFor(() => expect(preparePaper.mock.calls[1]).toEqual(["s1", true, undefined]));
  });

  it("Try again never approves a change nobody read", async () => {
    preparePaper.mockResolvedValue({ ...refused("the test", "You changed the script after this test.", "Test it again."), digest: "d-1" });
    open();
    fireEvent.click(await screen.findByRole("button", { name: "Try again" }));
    await waitFor(() => expect(preparePaper).toHaveBeenCalledTimes(2));
    expect(preparePaper.mock.calls[1]).toEqual(["s1", false, undefined]);
  });
});
