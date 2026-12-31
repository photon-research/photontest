import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import type { LiveAccount, LiveScript, OverviewDaemon, OverviewDeployment } from "@/types/live";

vi.mock("@/api/live", () => ({
  setLiveDaemon: vi.fn(), getLiveOverview: vi.fn(), toggleKillSwitch: vi.fn(), scriptAction: vi.fn(), getSetup: vi.fn(), setupStep: vi.fn(), buyMissing: vi.fn(),
}));
vi.mock("../DeploymentDetail", () => ({ default: (p: { deploymentId: string; phone?: boolean }) => <div>Book page {p.deploymentId}{p.phone && " phone"}</div> }));
vi.mock("../NextOrdersPanel", () => ({ default: () => <div>Next orders panel</div> }));
vi.mock("../TodayPanel", () => ({ default: (p: { active: boolean }) => <div>Day {String(p.active)}</div> }));
vi.mock("../EquityChart", () => ({ default: () => null }));
vi.mock("../PositionTable", () => ({ default: () => <div>Trades table</div> }));
import * as api from "@/api/live";
import { useLiveStore } from "@/stores/liveStore";
import LiveDashboard from "../LiveDashboard";

const PAPER: LiveAccount = { ref: "paper", kind: "paper", broker: "Alpaca", number: "PA1", connected: true, ready: true, say: "", value: 103410, free: 8200 };
const script = (over: Partial<LiveScript> = {}): LiveScript => ({
  id: "s1", name: "my_trend", account: "paper", kind: "paper", state: "running", headline: "Running. Holds 42 SPY.", detail: "", todo: "",
  next_at: null, next_say: "today 15:47 New York.", money: 60000, value: 61240, day_change: 310,
  holds: [{ symbol: "SPY", shares: 42, value: 41240 }], can: ["pause", "stop", "money", "orders"], ...over,
});
const book = (deployment_id: string, state: string, level = "ok"): OverviewDeployment => ({
  deployment_id, name: `Book ${deployment_id}`, mode: "paper", state, broker_ref: "x", level, last_run_at: null, last_run_status: null,
  next_cycle_due_at: null, pnl: { available: false, reason: "", source: null },
});
const daemon = (over: Partial<OverviewDaemon> = {}): OverviewDaemon =>
  ({ name: "default", url: "u", available: true, error: null, kill_switch_active: false, accounts: [PAPER], scripts: [script()], deployments: [], ...over });
const shows = async (daemons: OverviewDaemon[], phone = false) => {
  vi.mocked(api.getLiveOverview).mockResolvedValue({ daemons });
  render(<LiveDashboard phone={phone} />);
  await act(async () => {});
};
const card = (name: string) => within(screen.getByRole("article", { name }));
const click = (name: string | RegExp, where: Pick<typeof screen, "getByRole"> = screen) => fireEvent.click(where.getByRole("button", { name }));

beforeEach(() => {
  vi.resetAllMocks();
  vi.mocked(api.getSetup).mockResolvedValue({ here: false, elsewhere: "Your PhotonLive runs on another computer.", accounts: [], phone: "", watch: "" });
  vi.mocked(api.buyMissing).mockResolvedValue({ problems: [], trades: {}, notes: [], test_holds: [] });
  useLiveStore.setState(useLiveStore.getInitialState());
});
afterEach(cleanup);

describe("the list", () => {
  it("shows the account, each script in the server's words, and only the actions it allows", async () => {
    await shows([daemon({ scripts: [script(), script({ id: "s2", name: "dip", state: "needs_you", headline: "The buy was refused.", todo: "Give it more money.", can: ["pause"] }),
      script({ id: "s3", name: "big", kind: "real", state: "paused", can: ["resume", "stop"] })] })]);
    expect(screen.getByText("Paper account at Alpaca, $103,410.").parentElement?.textContent).toBe("Paper account at Alpaca, $103,410. Free: $8,200.");
    const first = card("my_trend");
    expect(first.getByText("Running. Holds 42 SPY.")).toBeTruthy();
    expect(first.getByText("+$310 today").parentElement?.textContent).toContain("$61,240");
    expect(first.getByText("Decides next: today 15:47 New York.")).toBeTruthy();
    expect(card("dip").getByText("Give it more money.")).toBeTruthy();
    expect(card("dip").getAllByRole("button").map((b) => b.textContent)).toEqual(["dip", "Pause"]);
    expect(card("big").getByText("REAL MONEY")).toBeTruthy();
    expect(document.body.textContent).not.toMatch(/deployment|daemon|kill switch|halt|broker_ref|fault/i);
  });

  it("puts stopped scripts and books that are off in one fold, and a config file's book beside the scripts", async () => {
    await shows([daemon({ scripts: [script({ id: "s9", name: "old", state: "stopped", can: [] })], deployments: [book("on", "active", "warning"), book("off", "disabled")] })]);
    const fold = screen.getByText("Stopped (2)").closest("details")!;
    expect(fold.open).toBe(false);
    expect(within(fold).getAllByRole("article", { hidden: true }).map((a) => a.getAttribute("aria-label"))).toEqual(["old", "Book off"]);
    expect(card("Book on").getByText("Running, with something to look at. Open it to see what.")).toBeTruthy();
    click("Book on");
    expect(screen.getByText("Book page on")).toBeTruthy();
    click("‹ All scripts");
    expect(screen.getByRole("article", { name: "Book on" })).toBeTruthy();
  });

  it("opens what a config file runs on its own page, and folds it away when it is off and empty", async () => {
    await shows([daemon({ scripts: [script({ id: "b1", name: "book", book: true, can: ["pause", "stop", "orders"] }),
      script({ id: "b2", name: "off, holds", book: true, state: "paused" }), script({ id: "b3", name: "off, empty", book: true, state: "paused", holds: [] })] })]);
    const fold = within(screen.getByText("Stopped (1)").closest("details")!);
    expect(fold.getByRole("article", { name: "off, empty", hidden: true })).toBeTruthy();
    click("book", card("book"));
    expect(screen.getByText("Book page b1")).toBeTruthy();
  });

  it("names each PhotonLive when there are several, and keeps the rows of one that is gone", async () => {
    vi.mocked(api.getSetup).mockResolvedValue({ here: false, elsewhere: "Your PhotonLive runs on another computer.", accounts: [], phone: "", watch: "" });
    await shows([daemon({ name: "home" }), daemon({ name: "server", scripts: [script({ id: "s2", name: "far" })] })]);
    vi.mocked(api.getLiveOverview).mockResolvedValue({ daemons: [daemon({ name: "home" }), daemon({ name: "server", available: false, scripts: [], accounts: [] })] });
    await act(async () => { await useLiveStore.getState().fetchOverview(); });
    const server = within(screen.getByRole("region", { name: "server" }));
    expect(server.getByRole("status").textContent).toMatch(/^No answer from PhotonLive since \d\d:\d\d\. A script that runs goes on\./);
    expect(server.getByRole("button", { name: "Pause" })).toHaveProperty("disabled", true);
    expect(server.queryByRole("button", { name: "Start PhotonLive" })).toBeNull(); // not this computer's
    expect(server.queryByRole("button", { name: "Pause all" })).toBeNull();
  });
});

describe("the actions", () => {
  it("pauses at once when nothing is sold, and asks first when something may be", async () => {
    await shows([daemon()]);
    vi.mocked(api.scriptAction).mockResolvedValue({ say: "", sells: [] });
    click("Pause");
    await waitFor(() => expect(vi.mocked(api.scriptAction).mock.calls).toEqual([
      ["s1", "pause", { confirm: false }, "default"], ["s1", "pause", { confirm: true }, "default"]]));
    expect(screen.queryByRole("dialog")).toBeNull();
    vi.mocked(api.scriptAction).mockClear();
    vi.mocked(api.scriptAction).mockResolvedValue({ say: "42 SPY may be sold: the broker takes no stop for it.", sells: [{ symbol: "SPY", shares: 42 }] });
    click("Pause");
    const dialog = within(await screen.findByRole("dialog", { name: "Pause my_trend?" }));
    expect(dialog.getByText(/42 SPY may be sold/)).toBeTruthy();
    expect(api.scriptAction).toHaveBeenCalledTimes(1);
    click("Pause", dialog);
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(api.scriptAction).toHaveBeenLastCalledWith("s1", "pause", { confirm: true }, "default");
  });

  it("stops only after it said what is sold and when", async () => {
    await shows([daemon()]);
    let tell = (_: { say: string }) => {};
    vi.mocked(api.scriptAction).mockReturnValueOnce(new Promise((resolve) => { tell = resolve; }));
    click("Stop and sell");
    const dialog = within(screen.getByRole("dialog", { name: "Stop my_trend and sell?" }));
    expect(dialog.getByRole("button", { name: "Stop and sell" })).toHaveProperty("disabled", true);
    await act(async () => tell({ say: "Sells 42 SPY at the next open." }));
    expect(dialog.getByText("Sells 42 SPY at the next open.")).toBeTruthy();
    vi.mocked(api.scriptAction).mockRejectedValueOnce(new Error('409: {"detail":"The broker does not answer."}'));
    click("Stop and sell", dialog);
    expect((await dialog.findByRole("alert")).textContent).toBe("The broker does not answer.");
    vi.mocked(api.scriptAction).mockResolvedValueOnce({ say: "" });
    click("Stop and sell", dialog);
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(api.scriptAction).toHaveBeenLastCalledWith("s1", "stop", { confirm: true }, "default");
  });

  it("a window closed while it still read what is held stays closed", async () => {
    await shows([daemon()]);
    let tell = (_: { say: string }) => {};
    vi.mocked(api.scriptAction).mockReturnValueOnce(new Promise((resolve) => { tell = resolve; }));
    click("Stop and sell");
    click("Cancel");
    await act(async () => tell({ say: "Sells 42 SPY at the next open." }));
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("says how much money can move now", async () => {
    await shows([daemon()]);
    click("Money");
    const dialog = within(screen.getByRole("dialog", { name: "Money of my_trend" }));
    // 61,240 worth, 41,240 of it in shares: 20,000 can go out, and the 8,200 nobody has can come in
    expect(dialog.getByText(/From \$40,000 to \$68,200 now\. The rest is in shares/)).toBeTruthy();
    expect(dialog.getByRole("button", { name: "Change" })).toHaveProperty("disabled", true);
    vi.mocked(api.scriptAction).mockResolvedValue({ say: "" });
    fireEvent.change(dialog.getByRole("textbox"), { target: { value: "65,000" } });
    click("Change", dialog);
    await waitFor(() => expect(api.scriptAction).toHaveBeenCalledWith("s1", "money", { money: 65000 }, "default"));
  });

  it("pauses all with one yes, then says so and offers the way back", async () => {
    await shows([daemon()]);
    click("Pause all");
    vi.mocked(api.toggleKillSwitch).mockResolvedValue({ active: true, disabled_deployments: 1, errors: [] });
    vi.mocked(api.getLiveOverview).mockResolvedValue({ daemons: [daemon({ kill_switch_active: true, scripts: [script({ state: "paused", can: ["resume"] })] })] });
    click("Pause all", within(screen.getByRole("dialog", { name: "Pause everything?" })));
    expect(await screen.findByText(/^Everything is paused\. Nothing sends new orders\. To go on: Allow orders again/)).toBeTruthy();
    expect(api.toggleKillSwitch).toHaveBeenCalledWith(true, "default");
    expect(screen.getByRole("button", { name: "Allow orders again" })).toBeTruthy();
  });
});

describe("one script, and the phone", () => {
  it("has its day, its account and its trades, and the technical view in a fold", async () => {
    await shows([daemon()]);
    click("Next orders");
    expect(screen.getByText("Next orders panel")).toBeTruthy();
    fireEvent.click(screen.getByRole("tab", { name: "Account" }));
    expect(screen.getByRole("table", { name: "Holds" }).textContent).toContain("SPY42$41,240");
    fireEvent.click(screen.getByRole("tab", { name: "Trades" }));
    expect(screen.getByRole("button", { name: "Strategy trades (CSV)" })).toBeTruthy();
    expect(screen.getByText("For tax use your broker's statement.")).toBeTruthy();
    expect(screen.getByText("Expert").closest("details")?.open).toBe(false);
  });

  it("on a phone the same cards with Pause and Stop only", async () => {
    await shows([daemon({ scripts: [script(), script({ id: "s3", name: "off", state: "paused", can: ["resume", "stop"] })], deployments: [book("on", "active")] })], true);
    expect(card("my_trend").getAllByRole("button").map((b) => b.textContent)).toEqual(["my_trend", "Pause", "Stop and sell"]);
    expect(card("off").getAllByRole("button").map((b) => b.textContent)).toEqual(["off", "Stop and sell"]);
    click("my_trend");
    expect(screen.queryByText("Expert")).toBeNull();
    click("‹ All scripts");
    click("Book on");
    expect(screen.getByText("Book page on phone")).toBeTruthy();
  });
});

describe("what is set up later", () => {
  const type = (label: RegExp, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } });
  const here = (over = {}) => vi.mocked(api.getSetup).mockResolvedValue({ here: true, elsewhere: "", accounts: ["paper"], phone: "ntfy.sh", watch: "", ...over });

  it("adds a real account in a red frame, and one at Interactive Brokers by its number", async () => {
    here();
    vi.mocked(api.setupStep).mockImplementation(async (step) => ({ say: `${step} done.` }));
    await shows([daemon()]);
    click("Add an account");
    const form = screen.getByRole("form", { name: "Add an account" });
    expect(form.className).toContain("border-red-500");
    expect(within(form).getByText("REAL MONEY")).toBeTruthy();
    expect(within(form).getByText("Nothing trades there until you start a script with real money.")).toBeTruthy();
    type(/^Real-money key/, "k");
    expect(screen.getByRole("button", { name: "Add" })).toHaveProperty("disabled", true);
    type(/^Real-money secret/, "s");
    fireEvent.click(screen.getByRole("radio", { name: "Interactive Brokers, paper" }));
    expect(form.className).not.toContain("border-red-500");
    expect(within(form).getByText(/^TWS or IB Gateway must run on this computer/)).toBeTruthy();
    expect(screen.getByLabelText(/^Account number/)).toHaveProperty("value", ""); // a key never goes along to another broker
    fireEvent.click(screen.getByRole("radio", { name: "Alpaca, real money" }));
    type(/^Real-money key/, "k");
    type(/^Real-money secret/, "s");
    click("Add");
    expect((await screen.findByText(/account done\./)).textContent).toBe("account done.\nstart done.");
    expect(screen.queryByRole("form")).toBeNull();
    click("Add an account");
    fireEvent.click(screen.getByRole("radio", { name: "Interactive Brokers, real money" }));
    type(/^Account number/, "U1234567");
    click("Add");
    await waitFor(() => expect(vi.mocked(api.setupStep).mock.calls).toEqual([["account", { kind: "real", key: "k", secret: "s" }], ["start"],
      ["account", { kind: "ibkr_real", key: "U1234567", secret: "" }], ["start"]]));
  });

  it("a refused account stays in the form and restarts nothing, and a connected one is not replaced unsaid", async () => {
    here();
    vi.mocked(api.setupStep).mockRejectedValue(new Error('409: {"detail":"Nothing was written."}'));
    await shows([daemon()]);
    click("Add an account");
    fireEvent.click(screen.getByRole("radio", { name: "Alpaca, paper (connected)" }));
    expect(screen.getByText(/^This replaces the one that is connected\./)).toBeTruthy();
    type(/^Paper key/, "k");
    type(/^Paper secret/, "s");
    click("Add");
    expect((await screen.findByRole("alert")).textContent).toBe("Nothing was written.");
    expect(screen.getByLabelText(/^Paper key/)).toHaveProperty("value", "k");
    expect(api.setupStep).toHaveBeenCalledTimes(1);
  });

  it("changes only the address that was typed, and ends the messages to a saved one", async () => {
    here();
    vi.mocked(api.setupStep).mockResolvedValue({ say: "" });
    await shows([daemon()]);
    click("Messages");
    expect(screen.getByText(/^Now: ntfy\.sh\. It rings/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Stop the watch" })).toBeNull();
    expect(screen.getByRole("button", { name: "Save" })).toHaveProperty("disabled", true);
    type(/^Watch address/, "https://hc.example/2");
    click("Save");
    await waitFor(() => expect(screen.queryByRole("form")).toBeNull());
    click("Messages");
    click("Stop ringing my phone");
    await waitFor(() => expect(vi.mocked(api.setupStep).mock.calls).toEqual([["watch", { address: "https://hc.example/2" }], ["start"],
      ["alert", { address: "" }], ["start"]]));
  });

  it("is offered only for the PhotonLive of this computer that the set-up made", async () => {
    await shows([daemon()]); // elsewhere
    expect(screen.queryByRole("button", { name: "Add an account" })).toBeNull();
    cleanup();
    here({ accounts: [] }); // a config file's own
    await shows([daemon()]);
    expect(screen.queryByRole("button", { name: "Add an account" })).toBeNull();
  });

  it("before the first account offers Interactive Brokers, and real money only after paper", async () => {
    here({ accounts: [], phone: "" });
    await shows([daemon({ available: false, accounts: [], scripts: [] })]);
    fireEvent.click(await screen.findByRole("button", { name: "Add an account" }));
    expect(screen.getByRole("radio", { name: "Interactive Brokers, paper" })).toHaveProperty("checked", true);
    for (const name of ["Alpaca, real money", "Interactive Brokers, real money"]) expect(screen.getByRole("radio", { name })).toHaveProperty("disabled", true);
    expect(screen.getByText("Real money comes after a paper account, because a script starts there.")).toBeTruthy();
  });
});

describe("the first visit", () => {
  const nothing = daemon({ available: false, accounts: [], scripts: [] });
  const type = (label: RegExp, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } });

  it("asks for the paper keys, the phone and the watch address, then starts PhotonLive", async () => {
    vi.mocked(api.getSetup).mockResolvedValue({ here: true, elsewhere: "", accounts: [], phone: "", watch: "" });
    await shows([nothing]);
    type(/^Paper key/, "k");
    type(/^Paper secret/, "s");
    expect(screen.getByLabelText(/^Paper secret/).getAttribute("type")).toBe("password");
    click("Make me an address");
    type(/^Watch address/, "https://hc.example/1");
    vi.mocked(api.setupStep).mockRejectedValueOnce(new Error('409: {"detail":"Alpaca refuses these keys."}'));
    click("Connect");
    expect((await screen.findByRole("alert")).textContent).toBe("Alpaca refuses these keys.");
    expect(api.setupStep).toHaveBeenCalledTimes(1);
    vi.mocked(api.setupStep).mockClear();
    vi.mocked(api.setupStep).mockImplementation(async (step) => ({ say: `${step} done.` }));
    vi.mocked(api.getLiveOverview).mockResolvedValue({ daemons: [daemon({ scripts: [] })] });
    click("Connect");
    expect(await screen.findByText("No script trades now. Open a script, press Test, then Trade.")).toBeTruthy();
    expect(screen.getByRole("status").textContent).toContain("account done.\nalert done.\nwatch done.\nstart done.");
    expect(vi.mocked(api.setupStep).mock.calls).toEqual([["account", { kind: "paper", key: "k", secret: "s" }],
      ["alert", { address: expect.stringMatching(/^https:\/\/ntfy\.sh\/photontest-[0-9a-f]{12}$/) }], ["watch", { address: "https://hc.example/1" }], ["start"]]);
  });

  it("with PhotonLive elsewhere takes no key and says what to do there", async () => {
    vi.mocked(api.getSetup).mockResolvedValue({ here: false, elsewhere: "Your PhotonLive runs on another computer.", accounts: [], phone: "", watch: "" });
    await shows([daemon({ accounts: [], scripts: [] })]);
    expect(await screen.findByText("photontest-live setup")).toBeTruthy();
    expect(screen.queryByRole("textbox")).toBeNull();
  });

  it("a PhotonLive of this computer that stopped is started from the list, and says that nothing is decided", async () => {
    vi.mocked(api.getSetup).mockResolvedValue({ here: true, elsewhere: "", accounts: ["paper"], phone: "", watch: "" });
    vi.mocked(api.setupStep).mockResolvedValue({ say: "It runs." });
    await shows([daemon({ scripts: [script()] })]);
    expect(screen.queryByRole("button", { name: "Start PhotonLive" })).toBeNull();
    vi.mocked(api.getLiveOverview).mockResolvedValue({ daemons: [daemon({ available: false })] });
    await act(async () => { await useLiveStore.getState().fetchOverview(); });
    expect(await screen.findByText(/so no script decides anything\. Shares and stops stay at the broker\./)).toBeTruthy();
    expect(card("my_trend").getByText("Last known: Running. Holds 42 SPY.")).toBeTruthy(); // the last list stays, and is not called running
    expect(card("my_trend").getByRole("img", { name: "Not known now" })).toBeTruthy();
    expect(card("my_trend").queryByText(/^Decides next/)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Start PhotonLive" }));
    await waitFor(() => expect(api.setupStep).toHaveBeenCalledWith("start"));
  });

  it("a PhotonLive that runs and fails is not called off", async () => {
    await shows([daemon({ available: false, faulty: true, error: "Internal Server Error", accounts: [], scripts: [] })]);
    expect(screen.getByText(/^PhotonLive runs, and it could not say how your scripts are\./)).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Start PhotonLive" })).toBeNull();
  });

  it("what its test holds and a script lacks is offered on its page, on the list only when it needs you, and bought after one yes", async () => {
    const lacks = { problems: [], trades: {}, notes: [], digest: "b1", money: 5000, changes: ["It buys 12 SPY."], test_holds: [{ symbol: "SPY", shares: 12 }], started: false };
    vi.mocked(api.buyMissing).mockResolvedValue(lacks);
    const can: LiveScript["can"] = ["trade", "pause", "stop"];
    await shows([daemon({ scripts: [script({ can }), script({ id: "s2", name: "late", state: "needs_you", can })] })]);
    expect(card("my_trend").queryByRole("button", { name: "Buy what is missing" })).toBeNull();
    expect(card("late").getByRole("button", { name: "Buy what is missing" })).toBeTruthy();
    expect(api.buyMissing).toHaveBeenCalledTimes(1); // a list asks nothing for the scripts that are fine
    click("my_trend", card("my_trend"));
    fireEvent.click(await screen.findByRole("button", { name: "Buy what is missing" }));
    expect(screen.getByText("It buys 12 SPY.")).toBeTruthy();
    vi.mocked(api.buyMissing).mockResolvedValue({ ...lacks, started: true });
    click("Buy at the next open");
    expect(await screen.findByText("It buys at the next open what its test holds.")).toBeTruthy();
    expect(api.buyMissing).toHaveBeenLastCalledWith({ name: "my_trend", account: "paper" }, "default", { digest: "b1", money: 5000 });
  });

  it("a purchase that is planned already is said and not offered again", async () => {
    vi.mocked(api.buyMissing).mockResolvedValue({ problems: [], trades: {}, notes: [], digest: "b1", test_holds: [{ symbol: "SPY", shares: 12 }], started: true });
    await shows([daemon({ scripts: [script({ can: ["trade", "pause"] })] })]);
    click("my_trend", card("my_trend"));
    expect(await screen.findByText("It buys at the next open what its test holds.")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Buy what is missing" })).toBeNull();
  });

  it("nothing is resumed alone while everything is paused, and real money is named in its windows", async () => {
    await shows([daemon({ kill_switch_active: true, scripts: [script({ kind: "real", state: "paused", can: ["resume", "stop"] })] })]);
    expect(card("my_trend").getByRole("button", { name: "Resume" })).toHaveProperty("disabled", true);
    vi.mocked(api.scriptAction).mockResolvedValue({ say: "This ends it.", sells: [] } as never);
    fireEvent.click(card("my_trend").getByRole("button", { name: "Stop and sell" }));
    expect(within(await screen.findByRole("dialog")).getByText("REAL MONEY")).toBeTruthy();
  });

  it("with saved keys offers to start what does not run", async () => {
    vi.mocked(api.getSetup).mockResolvedValue({ here: true, elsewhere: "", accounts: ["paper"], phone: "", watch: "" });
    vi.mocked(api.setupStep).mockResolvedValue({ say: "Keep this terminal open." });
    await shows([nothing]);
    fireEvent.click(await screen.findByRole("button", { name: "Start PhotonLive" }));
    await waitFor(() => expect(api.setupStep).toHaveBeenCalledWith("start"));
    expect(await screen.findByText("Keep this terminal open.")).toBeTruthy(); // where nothing can start it by itself
  });
});
