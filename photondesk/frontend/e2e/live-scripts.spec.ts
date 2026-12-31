// The simple way to live, clicked through: PhotonDesk's own backend, and behind it a stub PhotonLive with made-up scripts
// (backend/tests/live_stub_daemon.py). No broker, no key. e2e/live-walk.sh starts the three programs and runs this file; without the
// stub it skips. LIVE_WALK_SHOTS names a folder for pictures of every step.

import path from "node:path";
import type { Page } from "@playwright/test";
import { test, expect as quick } from "./fixtures";

const expect = quick.configure({ timeout: 30_000 }); // three programs on a busy computer

const SHOTS = process.env.LIVE_WALK_SHOTS;
const shot = async (page: Page, name: string) => {
  if (SHOTS) await page.screenshot({ path: path.join(SHOTS, `desk_${name}.png`) });
};
test.use({ colorScheme: "dark" });

/** The Live page, once the app has opened its first script: before that the script's tab would come in front. */
const openLive = async (page: Page) => {
  await expect(page.getByText("first_strategy").first()).toBeVisible({ timeout: 60_000 });
  await page.getByTitle("Live Trading").click();
};

test.beforeEach(async ({ page }) => {
  const live = await page.request.get("/api/live/overview");
  const scripts = live.ok() ? (await live.json()).daemons[0]?.scripts ?? [] : [];
  test.skip(!scripts.some((s: { id: string }) => s.id === "s-etf"), "no stub PhotonLive: run e2e/live-walk.sh");
});

test("the list, a pause, a stop, money, and one script's page", async ({ page }) => {
  test.setTimeout(180_000);
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto("/", { waitUntil: "domcontentloaded" });
  await openLive(page);
  const card = (name: string) => page.getByRole("article", { name });
  await expect(card("classic_etf_portfolio")).toContainText("Running. Holds 42 SPY, 30 QQQ, 55 GLD.");
  await expect(page.getByText("Stopped (1)")).toBeVisible();
  await shot(page, "list");

  await card("classic_etf_portfolio").getByRole("button", { name: "Stop and sell" }).click();
  const stop = page.getByRole("dialog", { name: "Stop classic_etf_portfolio and sell?" });
  await expect(stop.getByText(/^Sells 42 SPY, 30 QQQ, 55 GLD at the next open/)).toBeVisible();
  await shot(page, "stop");
  await stop.getByRole("button", { name: "Cancel" }).click();

  await card("classic_etf_portfolio").getByRole("button", { name: "Money" }).click();
  await expect(page.getByText(/^From .* to \$68,200 now/)).toBeVisible();
  await shot(page, "money");
  await page.getByRole("dialog").getByRole("button", { name: "Cancel" }).click();

  await card("trend_200_days").getByRole("button", { name: "Pause", exact: true }).click();
  await expect(card("trend_200_days")).toContainText("Paused: it decides nothing new and keeps its shares.");
  await card("trend_200_days").getByRole("button", { name: "Resume" }).click();
  await expect(card("trend_200_days")).toContainText("Running.");

  await card("classic_etf_portfolio").getByRole("button", { name: "classic_etf_portfolio" }).click();
  await page.getByRole("button", { name: "Show the next orders" }).click();
  await expect(page.getByText("Buys 12 SPY")).toBeVisible();
  await shot(page, "script_today");
  await page.getByRole("tab", { name: "Account" }).click();
  await expect(page.getByRole("table", { name: "Holds" })).toContainText("$28,800");
  await shot(page, "script_account");
  await page.getByRole("tab", { name: "Trades" }).click();
  await expect(page.getByRole("button", { name: "Strategy trades (CSV)" })).toBeVisible();
  await page.getByRole("button", { name: "‹ All scripts" }).click();
  await card("trend_200_days").getByRole("button", { name: "trend_200_days" }).click();
  await page.getByRole("button", { name: "Buy what is missing" }).click();
  await expect(page.getByRole("dialog")).toContainText("Now that is 12 SPY.");
  await shot(page, "missing");
  await page.getByRole("button", { name: "Buy at the next open" }).click();
  await expect(page.getByText("It buys at the next open what its test holds.")).toBeVisible();
  await page.getByRole("button", { name: "‹ All scripts" }).click();
  await card("Crypto daily (Binance Demo)").getByRole("button").click();
  await expect(page.getByRole("button", { name: "Disable" })).toBeVisible();
});

test("from a test to trading, then a new version, then a refusal", async ({ page }) => {
  test.setTimeout(420_000);
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto("/", { waitUntil: "domcontentloaded" });
  await page.getByText("first_strategy").first().click(); // the sample the app opens with, already tested
  await expect(page.getByTestId("rts-trade")).toBeEnabled({ timeout: 180_000 }); // its first test also compiles

  await page.getByTestId("rts-trade").click();
  const trade = page.getByRole("dialog", { name: "Trade first_strategy" });
  await expect(trade.getByRole("button", { name: "Start on paper" })).toBeEnabled();
  await expect(trade.getByRole("checkbox", { name: /^Its test holds \d+ SPY today\. Buy it at the next open too\.$/ })).not.toBeChecked();
  await shot(page, "trade");
  await trade.getByRole("radio", { name: /REAL MONEY/ }).check();
  const real = trade.getByRole("button", { name: "Start with real money" });
  await expect(real).toBeDisabled();
  await trade.getByRole("textbox").fill("20,000");
  await expect(real).toBeEnabled();
  await shot(page, "trade_real");
  await trade.getByRole("radio", { name: /Paper/ }).check();
  await expect(trade.getByRole("button", { name: "Start on paper" })).toBeEnabled();
  await trade.getByRole("textbox").fill("5,000");
  await trade.getByRole("button", { name: "Start on paper" }).click();
  const started = page.getByRole("article", { name: "first_strategy" });
  await expect(started).toContainText("Running. It holds nothing yet.");
  await expect(started).toContainText("$5,000");
  await shot(page, "started");

  await page.getByText("first_strategy").first().click();
  await page.getByTestId("rts-trade").click();
  const change = page.getByRole("dialog", { name: "Use the new version of first_strategy?" });
  await expect(change.getByText("Quantity: 98 became 90")).toBeVisible();
  await shot(page, "change");
  await change.getByRole("button", { name: "Cancel" }).click();
  await page.route("**/api/live/scripts/trade*", (route) => route.fulfill({ json: { trades: {}, notes: [], name: "first_strategy", account: "paper", new: true,
    problems: [{ where: "first_strategy.rts:11", problem: "Live reads no price file of your own.", fix: "Use DataSource: Yahoo with an IncludeList, then test it again." }] } }));
  await page.getByTestId("rts-trade").click();
  await expect(trade.getByRole("button", { name: "first_strategy.rts:11" })).toBeVisible();
  await shot(page, "refused");
  await trade.getByRole("button", { name: "Cancel" }).click();
  await page.unroute("**/api/live/scripts/trade*");

  await page.getByTestId("rts-trade").click();
  await page.getByRole("radio", { name: /REAL MONEY/ }).check();
  await trade.getByRole("textbox").fill("20,000");
  await trade.getByRole("button", { name: "Start with real money" }).click();
  // Only with an amount can it say what its test holds: that is read before the yes.
  await expect(trade.getByText("Something is different now. Please read it again.")).toBeVisible();
  await expect(trade.getByRole("checkbox")).not.toBeChecked();
  await trade.getByRole("button", { name: "Start with real money" }).click();
  await expect(started.getByText("REAL MONEY")).toBeVisible();
  await expect(started).toContainText("$20,000");
});

test("a phone, and the first visit", async ({ page }) => {
  test.setTimeout(180_000);
  const fits = async () => expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/", { waitUntil: "domcontentloaded" });
  await page.getByTestId("phone-tab-live").click();
  const card = page.getByRole("article", { name: "classic_etf_portfolio" });
  await expect(card.getByRole("button")).toHaveText(["classic_etf_portfolio", "Pause", "Stop and sell"]);
  await fits();
  await shot(page, "phone_list");
  await card.getByRole("button", { name: "Stop and sell" }).click();
  await expect(page.getByText(/^Sells 42 SPY/)).toBeVisible();
  await shot(page, "phone_stop");
  await page.getByRole("dialog").getByRole("button", { name: "Cancel" }).click();
  await card.getByRole("button", { name: "classic_etf_portfolio" }).click();
  await expect(page.getByRole("tab", { name: "Account" })).toBeVisible();
  await expect(page.getByText(/^\w{3} \d+ Dec: OK$/)).toBeVisible({ timeout: 20_000 });
  await fits();
  await shot(page, "phone_script");

  await page.route("**/api/live/overview", (route) => route.fulfill({ json: { daemons: [
    { name: "default", url: "u", available: false, error: "refused", busy: false, kill_switch_active: null, accounts: [], scripts: [], deployments: [] }] } }));
  await page.route("**/api/live/setup", (route) => route.fulfill({ json: { here: true, elsewhere: "", accounts: [] } }));
  await page.reload({ waitUntil: "domcontentloaded" });
  await page.getByTestId("phone-tab-live").click();
  await page.getByRole("button", { name: "Make me an address" }).click();
  await expect(page.getByRole("button", { name: "Connect" })).toBeDisabled();
  await fits();
  await shot(page, "phone_connect");
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.reload({ waitUntil: "domcontentloaded" });
  await openLive(page);
  await expect(page.getByRole("heading", { name: "Connect your broker" })).toBeVisible();
  await shot(page, "connect");
});

test("another account, on a wide screen and on a phone", async ({ page }) => {
  test.setTimeout(180_000);
  await page.route("**/api/live/setup", (route) => route.fulfill({ json: { here: true, elsewhere: "", accounts: ["paper"], phone: "ntfy.sh", watch: "" } }));
  for (const [width, height, name] of [[1280, 900, ""], [390, 844, "_phone"]] as const) {
    await page.setViewportSize({ width, height });
    await page.goto("/", { waitUntil: "domcontentloaded" });
    if (name) await page.getByTestId("phone-tab-live").click();
    else await openLive(page);
    await page.getByRole("button", { name: "Add an account" }).click();
    await expect(page.getByText("Nothing trades there until you start a script with real money.")).toBeVisible();
    await shot(page, `add_account${name}`);
    await page.getByRole("radio", { name: "Interactive Brokers, paper" }).check();
    await expect(page.getByText(/^TWS or IB Gateway must run/)).toBeVisible();
    await shot(page, `add_account_ibkr${name}`);
    await page.getByRole("button", { name: "Cancel" }).click();
    await page.getByRole("button", { name: "Messages", exact: true }).click();
    await expect(page.getByText(/^Now: ntfy\.sh\./)).toBeVisible();
    await shot(page, `add_account_messages${name}`);
    if (name) expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
  }
});
