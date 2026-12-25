// Phase 6 live operator screens. The live daemon is stubbed at the browser's
// /api/live boundary (stateful: halt and enable change the state and append to
// the audit log), so this spec needs no daemon and no broker. The backend
// round trip through PhotonDesk's bridge to a stub daemon is covered by
// photondesk/backend/tests/test_live_operator_screens.py.
//
// Live screens are enabled when VITE_PHOTONDESK_LIVE is unset or "on". An
// explicit off/other value hides the entry, which this spec handles below.

import fs from "node:fs";
import path from "node:path";
import type { Page, Route } from "@playwright/test";
import { test, expect } from "./fixtures";

const FIXTURES = path.resolve("../backend/tests/fixtures");
const FAULTS = JSON.parse(fs.readFileSync(path.join(FIXTURES, "live_fault_table.json"), "utf8"));
const REPORT_DIR = path.join(FIXTURES, "live_reports");
const REPORTS = fs.readdirSync(REPORT_DIR).filter((name) => /^\d{4}-\d{2}-\d{2}\.api\.json$/.test(name)).sort()
  .map((name) => JSON.parse(fs.readFileSync(path.join(REPORT_DIR, name), "utf8")));
const DAYS = JSON.parse(fs.readFileSync(path.join(FIXTURES, "live_days.json"), "utf8"));
const PAPER = JSON.parse(fs.readFileSync(path.join(REPORT_DIR, "paper-results.api.json"), "utf8"));
const DEP = "dep-demo";
// AccountState fixtures (schema 1) the backend proxy test passes through unchanged.
const ACCOUNT_DIR = path.join(FIXTURES, "account_state");
const ACCOUNT_LATEST = JSON.parse(fs.readFileSync(path.join(ACCOUNT_DIR, "latest.json"), "utf8"));
const ACCOUNT_DAILY = JSON.parse(fs.readFileSync(path.join(ACCOUNT_DIR, "daily-2026-10-06.json"), "utf8"));

async function stubDaemon(page: Page) {
  const state = { state: "active", reason: "", audit: [] as Record<string, unknown>[], posts: [] as string[], accountReads: [] as string[] };
  const deployment = () => ({
    deployment_id: DEP, name: "Crypto daily (Binance Demo)", portfolio_ref: "/srv/live/portfolio.json",
    broker_ref: "binance_demo", account_ref: "DEMO-USDM", mode: "paper", state: state.state,
    schedule_rule: "crypto_daily", tags: [], execution_policy: {}, risk_policy: {}, portfolio_options: {},
    notes: "", created_at: "2026-10-02T08:00:00+00:00", updated_at: "2026-10-02T08:00:00+00:00",
    last_run_at: "2026-10-06T00:05:41+00:00", last_run_status: "submitted", execution_path: "engine",
    level: state.state === "halted" ? "halt" : "warning", next_cycle_due_at: "2026-10-07T00:05:00+00:00",
  });
  const liveState = () => ({
    deployment_id: DEP, state: state.state, reason: state.reason,
    level: state.state === "halted" ? "halt" : "warning",
    faults: ["symbol_data_stale:SOLUSDT", ...(state.reason ? [state.reason] : [])],
    last_cycle_completed_at: "2026-10-06T00:05:41+00:00", next_cycle_due_at: "2026-10-07T00:05:00+00:00",
    kill_switch_active: false,
    identity: { engine_release: "0.10.0:demo-build", portfolio_version: "demo-portfolio-v1", options_digest: "c0ffee5e7d1a" },
    identity_count: 1,
    loss_limit: {
      limit_fraction: 0.25, peak_equity: 10600, last_equity: 10300, last_equity_at: "2026-10-06T09:00:30+00:00",
      threshold_equity: 7950, drawdown_fraction: 0.0283, distance_to_limit_fraction: 0.2217,
      acknowledged_equity: null, halted: false,
    },
    protection: {
      authority: state.state === "halted" ? "keep" : "full", event_id: "ev-1",
      symbols: [
        { symbol: "BTCUSDT", owner_quantity: 0.02, owners: [{ strategy_id: "crypto_trend", quantity: 0.02, stop_price: 48500, target_price: null }],
          broker_quantity: 0.02, drift: null, stop_required: true, status: "working", order_mode: "plain",
          children: [{ client_order_id: "s1", kind: "stop", plain: true, side: "sell", quantity: 0.02, price: 48500 }] },
        { symbol: "ETHUSDT", owner_quantity: 1.25, owners: [{ strategy_id: "crypto_trend", quantity: 1.25, stop_price: 1450, target_price: null }],
          broker_quantity: 1.25, drift: null, stop_required: true, status: "missing", order_mode: null, children: [] },
      ],
    },
  });
  const json = (route: Route, body: unknown, status = 200) =>
    route.fulfill({ status, contentType: "application/json", body: JSON.stringify(body) });

  await page.route("**/api/live/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const p = url.pathname.replace(/^\/api\/live/, "");
    if (request.method() === "POST") {
      const reason = (request.postDataJSON() as { reason?: string } | null)?.reason ?? "not_provided";
      state.posts.push(`${p} ${reason}`);
      const action = p.split("/").pop();
      if (action === "halt") Object.assign(state, { state: "halted", reason: "operator_halt" });
      if (action === "enable") Object.assign(state, { state: "active", reason: "" });
      state.audit.unshift({
        event_id: state.audit.length + 1, timestamp: new Date().toISOString(), actor: "photondesk",
        action: action === "halt" ? "deployment_halted" : `deployment_${action}_requested`,
        entity_type: "deployment", entity_id: DEP, details: { reason },
      });
      return json(route, { ok: true });
    }
    if (p === "/daemons") return json(route, [{ name: "stub", url: "stub", photonoms: false }]);
    if (p === "/overview") return json(route, { daemons: [{ name: "stub", url: "stub", available: true, error: null, kill_switch_active: false, deployments: [{ ...deployment(), level: liveState().level }] }] });
    if (p === "/status") return json(route, { available: true, kill_switch_active: false, deployment_count: 1, active_deployment_count: 1, alert_count: 0, daemon_url: "stub" });
    if (p === "/deployments") return json(route, [deployment()]);
    if (p === `/deployments/${DEP}/snapshot`) return json(route, { deployment: deployment(), positions: [] });
    if (p === `/deployments/${DEP}/live-state`) return json(route, liveState());
    if (p === `/deployments/${DEP}/operator-workspace`) {
      return json(route, { schema_version: "v1", deployment: deployment(), execution_state: { state: state.state },
        account: { expected_account_ref: "DEMO-USDM", account: { account_id: "DEMO-USDM" }, positions: [], orders: [] },
        latest_run: null, incidents: [] });
    }
    if (p === "/faults") return json(route, FAULTS);
    if (p === "/audit") return json(route, state.audit);
    if (p === `/deployments/${DEP}/reports`) {
      return json(route, { configured: true, directory: "fixtures", schema: "photontest.live-daily-report.v1",
        reports: REPORTS.map((r) => ({ date: r.date, summary: r.summary, coverage: r.tables.coverage[0].status, error: null })) });
    }
    const day = /^\/deployments\/[^/]+\/reports\/(.+)$/.exec(p);
    if (day) return json(route, REPORTS.find((r) => r.date === day[1]) ?? { detail: "Report not found" }, REPORTS.some((r) => r.date === day[1]) ? 200 : 404);
    if (p === `/deployments/${DEP}/account-state`) {
      const date = url.searchParams.get("date");
      state.accountReads.push(date ?? "latest");
      if (date === null) return json(route, { ...ACCOUNT_LATEST, execution: { ...ACCOUNT_LATEST.execution, state: state.state, reason: state.reason } });
      if (date === ACCOUNT_DAILY.time.reporting_day) return json(route, ACCOUNT_DAILY);
      return json(route, { detail: `No saved account state for ${date}` }, 404);
    }
    if (p === `/deployments/${DEP}/account-state-days`) return json(route, { configured: true, days: [ACCOUNT_DAILY.time.reporting_day] });
    if (p === `/deployments/${DEP}/paper-results`) {
      return json(route, PAPER);
    }
    if (p === `/deployments/${DEP}/days`) return json(route, DAYS.index);
    const one = /^\/deployments\/[^/]+\/days\/(.+)$/.exec(p);
    if (one) return json(route, DAYS.days[one[1]] ?? { detail: "No result for this day yet." }, DAYS.days[one[1]] ? 200 : 404);
    if (p === `/deployments/${DEP}/sleeves`) return json(route, { detail: "No fills yet." }, 404);
    if (p.startsWith("/deployments/") || p === "/alerts") return json(route, []);
    return json(route, { detail: `unstubbed ${p}` }, 404);
  });
  return state;
}

test.describe("Live operator screens", () => {
  test("fault table, status, reconciliation and a halt/enable round trip with audit", async ({ page }) => {
    const daemon = await stubDaemon(page);
    await page.goto("/", { waitUntil: "domcontentloaded" });
    await expect(page.getByRole("button", { name: "Scripts", exact: true })).toBeVisible();
    const liveEntry = page.getByTitle("Live Trading");
    if (await liveEntry.count() === 0) {
      // Explicitly disabled bundle: the live entry is intentionally absent.
      await expect(liveEntry).toHaveCount(0);
      test.info().annotations.push({ type: "skip-reason", description: "bundle built with VITE_PHOTONDESK_LIVE disabled" });
      return;
    }
    await liveEntry.click();
    await page.getByText("Crypto daily (Binance Demo)").first().click();

    // What is wrong now stands on every tab, also above a finished day that was OK.
    await expect(page.getByRole("alert").filter({ hasText: "Now: no stop at the broker for ETHUSDT, and 1 more." })).toBeVisible();
    await expect(page.getByRole("tab", { name: "Problems 2" })).toBeVisible();

    // Today: the newest day, then one that asks for action, with the trade behind it.
    const today = page.getByRole("region", { name: "Today" });
    await expect(today.getByText(DAYS.days["2026-12-16"].sentence.slice("Wed 16 Dec. ".length))).toBeVisible();
    await today.getByLabel("Day").selectOption("2026-12-14");
    await expect(today.getByText("Mon 14 Dec: Act")).toBeVisible();
    await today.getByRole("grid", { name: "Strategies" }).getByText(/first/).click();
    await expect(today.getByRole("grid", { name: "Trades of first" }).getByRole("row", { name: /AAA/ })).toBeVisible();
    await today.getByText("Details", { exact: true }).click();
    await expect(today.getByText("0.6 EUR; 0.3 USD")).toBeVisible();
    await expect(today.getByRole("grid", { name: "Daily reports" }).getByRole("row")).toHaveCount(PAPER.days.length + 1);

    // In the same Details: the daily report in full, from the fixture (newest day).
    const newest = REPORTS[REPORTS.length - 1];
    await expect(page.getByText(newest.summary)).toBeVisible();
    const drift = page.getByRole("grid", { name: "Position drift" });
    await expect(drift.getByText("Owner estimate qty")).toBeVisible();
    await expect(drift.getByRole("row")).toHaveCount(newest.tables.positions.length + 1);
    await expect(page.getByText(/Physical broker quantity and value drift are unavailable/)).toBeVisible();
    await expect(page.getByRole("grid", { name: "Ordered sensitivities" })).toBeVisible();
    await expect(page.getByText(/Coverage: NOT_PROVEN/)).toBeVisible();
    await expect(page.getByText(/Daily returns unavailable: no day-start equity/)).toBeVisible();

    // Problems: identity pin, peak-loss limit, protection per symbol.
    await page.getByRole("tab", { name: "Problems" }).click();
    await expect(page.getByText("0.10.0:demo-build")).toBeVisible();
    await expect(page.getByText("Peak-loss limit (25.00% below peak)")).toBeVisible();
    const protection = page.getByRole("grid", { name: "Protection per symbol" });
    await expect(protection.getByRole("row", { name: /BTCUSDT.*Stop working.*Plain/ })).toBeVisible();
    await expect(protection.getByRole("row", { name: /ETHUSDT.*Stop missing/ })).toBeVisible();

    // Every row of the table with its clear rule.
    await page.getByText("Every problem PhotonLive can report").click();
    const faults = page.getByRole("grid", { name: "Fault table" });
    await expect(faults.getByRole("row")).toHaveCount(FAULTS.length + 1);
    for (const fault of FAULTS) {
      const row = faults.getByRole("row").filter({ hasText: fault.code }).first();
      await expect(row).toContainText(fault.clear_rule);
    }

    // Halt: confirmation with reason, then state and audit log follow.
    await page.getByRole("button", { name: "Halt", exact: true }).click();
    const dialog = page.getByRole("dialog", { name: "Halt deployment" });
    await dialog.getByLabel(/Reason/).fill("e2e drift check");
    expect(daemon.posts).toEqual([]);
    await dialog.getByRole("button", { name: "Halt" }).click();
    await expect(dialog).toBeHidden();
    expect(daemon.posts).toEqual([`/deployments/${DEP}/halt e2e drift check`]);
    await page.getByRole("tab", { name: "Problems" }).click();
    await expect(page.getByText("HALTED · operator_halt")).toBeVisible();

    await page.getByRole("button", { name: "Enable", exact: true }).click();
    const enable = page.getByRole("dialog", { name: "Enable deployment" });
    await enable.getByLabel(/Reason/).fill("e2e resolved");
    await enable.getByRole("button", { name: "Enable" }).click();
    await expect(enable).toBeHidden();
    await expect(page.getByRole("button", { name: "Halt", exact: true })).toBeVisible();

    await page.getByRole("tab", { name: "Log" }).click();
    const audit = page.getByRole("grid", { name: "Operator audit log" });
    await expect(audit.getByRole("row", { name: /deployment_enable_requested.*e2e resolved/ })).toBeVisible();
    await expect(audit.getByRole("row", { name: /deployment_halted.*e2e drift check/ })).toBeVisible();
  });

  test("account state: a digest link opens the frozen snapshot as sent, then latest", async ({ page }) => {
    const daemon = await stubDaemon(page);
    await page.goto("/", { waitUntil: "domcontentloaded" });
    await expect(page.getByRole("button", { name: "Scripts", exact: true })).toBeVisible();
    if (await page.getByTitle("Live Trading").count() === 0) {
      test.info().annotations.push({ type: "skip-reason", description: "bundle built with VITE_PHOTONDESK_LIVE disabled" });
      return;
    }
    await page.goto(`/?view=live&deployment=${DEP}&tab=account&date=2026-10-06`, { waitUntil: "domcontentloaded" });

    const panel = page.getByRole("region", { name: "Account state" });
    await expect(panel.getByText("The report of 2026-10-06, as it was sent", { exact: false })).toBeVisible({ timeout: 60000 });
    await expect(page.getByRole("tab", { name: "Positions" })).toHaveAttribute("aria-selected", "true");
    expect(daemon.accountReads).toContain("2026-10-06");
    expect(daemon.accountReads).not.toContain("latest");
    // Same numbers as the saved digest payload; totals not proven; positions and model estimates apart.
    await expect(panel.getByText("10,300 USDT").first()).toBeVisible();
    await expect(panel.getByText("Not known", { exact: true })).toHaveCount(2);
    await expect(panel.getByRole("grid", { name: "Physical positions", exact: true }).getByRole("row")).toHaveCount(ACCOUNT_DAILY.physical_positions.length + 1);
    await expect(panel.getByText(/By the book's own count/)).toBeVisible();
    await expect(panel.getByRole("grid", { name: "Fills", exact: true }).getByRole("row")).toHaveCount(ACCOUNT_DAILY.activity.fills.length + 1);
    await expect(panel.getByRole("grid", { name: "Requests after the observation" })).toBeVisible();
    // Operator controls stay available beside the snapshot.
    await expect(page.getByRole("button", { name: "Halt", exact: true })).toBeVisible();
    await page.getByText("What the broker says right now").click();
    await expect(page.getByText(/not part of the account-state snapshot above/)).toBeVisible();

    await panel.getByRole("combobox", { name: "Account state snapshot" }).selectOption("");
    await expect(panel.getByText(/^As last stored, /)).toBeVisible();
    await expect(panel.getByText("10,500 USDT").first()).toBeVisible();
    await expect(panel.getByText(/No fills stored\. Whether there were any is not known/)).toBeVisible();
  });

  test("account state: a link to an unsaved day or a malformed link shows an error", async ({ page }) => {
    await stubDaemon(page);
    await page.goto("/", { waitUntil: "domcontentloaded" });
    await expect(page.getByRole("button", { name: "Scripts", exact: true })).toBeVisible();
    if (await page.getByTitle("Live Trading").count() === 0) return;
    await page.goto(`/?view=live&deployment=${DEP}&tab=account&date=2026-01-01`, { waitUntil: "domcontentloaded" });
    await expect(page.getByText(/Daily digest snapshot for 2026-01-01 unavailable: No saved account state for 2026-01-01/)).toBeVisible({ timeout: 60000 });
    await expect(page.getByRole("heading", { name: "Capital" })).toHaveCount(0);

    await page.goto(`/?view=live&deployment=${DEP}&date=2026-02-30`, { waitUntil: "domcontentloaded" });
    await expect(page.getByRole("alert").filter({ hasText: "Could not open the link" })).toBeVisible({ timeout: 60000 });
    await expect(page.getByText("Select a deployment")).toBeVisible();
  });

  test("on a phone: a message's link opens the book, what is wrong now, and Halt with its confirmation", async ({ page }) => {
    const daemon = await stubDaemon(page);
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(`/?view=live&deployment=${DEP}&tab=problems`, { waitUntil: "domcontentloaded" });
    const live = page.getByRole("navigation", { name: "Phone sections" }).getByRole("button", { name: "Live" });
    if (!(await page.request.get("/api/health").then((r) => r.json())).live_routes) return; // a copy without the live part
    await expect(live).toHaveAttribute("aria-current", "page");
    const problems = page.getByRole("list", { name: "Problems now" });
    await expect(page.getByText(/No answer from PhotonLive/)).toHaveCount(0);
    await expect(problems.getByRole("listitem")).toHaveCount(2);
    await expect(problems.getByText(/no stop at the broker for ETHUSDT/)).toBeVisible();
    await expect(problems.getByText(/You: Nothing to do\. Clears by itself/)).toBeVisible();
    await page.getByRole("tab", { name: "Today" }).click();
    await expect(page.getByText("Wed 16 Dec: OK")).toBeVisible();
    await expect(page.getByText(/^Now: no stop at the broker for ETHUSDT, and 1 more/)).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390); // one column, nothing beside it
    await page.getByRole("button", { name: "Halt" }).click();
    const dialog = page.getByRole("dialog", { name: "Halt deployment" });
    expect(daemon.posts).toEqual([]);
    await dialog.getByRole("button", { name: "Halt" }).click();
    await expect(dialog).toBeHidden();
    expect(daemon.posts).toEqual([`/deployments/${DEP}/halt not_provided`]);
    await expect(page.getByText(/^Now: no stop at the broker for ETHUSDT, and 2 more/)).toBeVisible();
    await page.getByRole("button", { name: "‹ All books" }).click();
    await page.getByRole("list", { name: "Books" }).getByRole("button", { name: /Crypto daily/ }).click();
    await expect(page.getByTestId("phone-book")).toBeVisible();
  });
});
