import path from "node:path";
import { test, expect, ApiHelper } from "./fixtures";

// run-e2e starts Playwright with the frontend directory as its working
// directory. The backend worker has a different working directory, so pass
// the shared fixture as an absolute path rather than relying on either CWD.
const MIXED_TRACKER_DATA_SOURCE = path.resolve(
  "e2e/fixtures/data/mixed_tracker.csv",
);

// Keep the metadata in the session-level engine-options channel. The guided
// session source bridge can serialize the timing options below, while the
// structured metadata is still merged into the effective run config.
const MIXED_TRACKER_ENGINE_OPTIONS = {
  timeframe: "1h",
  flexdata_timeframe: "1h",
  bar_label: "end",
  bars_per_session: 2,
  time_index_guard: "off",
  liquidate_on_end: true,
  instrument_metadata_by_symbol: {
    SYNTH: { price_currency: "USD", point_value: 1 },
  },
};

// This mirrors tests/test_mixed_tracker_managed.py: the real hourly strategy and
// the daily tracker share the same six end-labeled hourly bars.  The engine
// timing options are part of the saved portfolio config, so this exercises the
// same managed configuration path as PhotonTest's offline acceptance test.
const MIXED_TRACKER_CONFIG = {
  name: "MixedTrackers",
  account_model: "usd_cash_equities",
  initial_capital: 100000,
  data_source: MIXED_TRACKER_DATA_SOURCE,
  start_date: "2025-01-06",
  end_date: "2025-01-08",
  engine_options: {
    timeframe: "1h",
    flexdata_timeframe: "1h",
    bar_label: "end",
    bars_per_session: 2,
    time_index_guard: "off",
    liquidate_on_end: true,
  },
  strategies: [
    {
      name: "Hourly",
      side: "long",
      decision_timeframe: "1h",
      entry_setup: "C > 0",
      exit_rule: "BarsHeld >= 1",
      qty_type: "shares",
      quantity: 1,
    },
    {
      name: "DailyTracker",
      side: "long",
      decision_timeframe: "1d",
      entry_setup: "C > 0",
      exit_rule: "False",
      is_tracker: true,
      qty_type: "shares",
      quantity: 1,
    },
  ],
};

test.describe("Mixed tracker workflow", () => {
  let engineAvailable = false;

  test.beforeAll(async ({ request }) => {
    const api = new ApiHelper(request);
    engineAvailable = await api.isEngineAvailable();
  });

  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  test("renders identifiable real and tracker trades without changing account count", async ({
    api,
    desk,
    page,
  }) => {
    test.skip(!engineAvailable, "photontest engine not available");

    const session = await api.createSession({
      name: "Mixed Tracker E2E",
      workspace_id: 0,
    });
    await api.updateSession(session.id, {
      portfolio_config: MIXED_TRACKER_CONFIG,
      data_source: MIXED_TRACKER_DATA_SOURCE,
      start_date: "2025-01-06",
      end_date: "2025-01-08",
      engine_options: MIXED_TRACKER_ENGINE_OPTIONS,
    });

    await desk.goto();
    await desk.openSessionFromSidebar(session.id);
    await page.waitForTimeout(500);
    await page.getByTestId("run-backtest").click();

    // A completed result has mounted when the KPI strip renders.  Capture the
    // account-level trade count before changing to the Trades result tab.
    const tradesKpi = page.locator('[data-kpi="Trades"]');
    await expect(tradesKpi).toBeVisible({ timeout: 60000 });
    const accountTradeCount = Number.parseInt(
      ((await tradesKpi.locator("span").first().textContent()) ?? "").trim(),
      10,
    );
    expect(Number.isFinite(accountTradeCount)).toBeTruthy();

    const hideLogs = page.getByRole("button", { name: "Hide Logs" });
    if (await hideLogs.isVisible().catch(() => false)) {
      await hideLogs.click();
      await page.waitForTimeout(150);
    }

    await page.getByRole("tab", { name: "Trades", exact: true }).click();
    const tradeRows = page.locator('[data-testid="trade-row"]');
    await expect(tradeRows.first()).toBeAttached({ timeout: 10000 });

    // Both names come from the backend's normalized strategy_name field.  This
    // proves the tracker result remains visible for analysis alongside the real
    // account trade.
    const realTradeRows = tradeRows.filter({ hasText: "Hourly" });
    const trackerTradeRows = tradeRows.filter({ hasText: "DailyTracker" });
    await expect(realTradeRows.first()).toBeAttached({ timeout: 10000 });
    await expect(trackerTradeRows.first()).toBeAttached({ timeout: 10000 });

    // The account KPI counts only real strategy trades; tracker trades are
    // diagnostic and therefore must not increase it.
    expect(await realTradeRows.count()).toBe(accountTradeCount);
  });
});
