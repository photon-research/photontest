import { test, expect, ApiHelper, SIMPLE_MOMENTUM } from "./fixtures";

const GUARANTEED_TRADES = {
  name: "Always In",
  strategies: [
    {
      name: "always_in",
      entry_setup: "True",
      exit_rule: "bars_held > 5",
      side: "long",
      max_positions: 1,
      qty_type: "percent",
      quantity: 1,
      indicators: [],
    },
  ],
  initial_capital: 100000,
};

test.describe("Run Execution", () => {
  let engineAvailable = false;

  test.beforeAll(async ({ request }) => {
    const api = new ApiHelper(request);
    engineAvailable = await api.isEngineAvailable();
  });

  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  test("run a backtest end-to-end", async ({ desk, api, page }) => {
    test.skip(!engineAvailable, "photontest engine not available");

    // Seed a session with valid config via API
    const session = await api.createSession({ name: "E2E Run Test" });
    await api.updateSession(session.id, {
      portfolio_config: SIMPLE_MOMENTUM,
      data_source: "demo_etf",
      start_date: "2020-01-01",
      end_date: "2020-12-31",
    });

    await desk.goto();

    // Open the session tab
    await expect(page.locator(`[data-session-id="${session.id}"]`)).toBeVisible({ timeout: 15000 });
    await page.locator(`[data-session-id="${session.id}"]`).click();
    await expect(page.locator("text=Loading session...")).toHaveCount(0, { timeout: 15000 });
    const runButton = page.getByTestId("run-backtest");
    await expect(runButton).toBeVisible({ timeout: 15000 });
    await expect(page.locator("text=Validation errors")).toHaveCount(0);

    // Click the Run button
    await runButton.click();

    // Wait for run to complete — the "Running..." text should appear then disappear
    await expect(
      page.locator("text=Running...")
    ).toBeVisible({ timeout: 5000 }).catch(() => {
      // Run may complete very quickly; this is acceptable
    });

    // Wait for results to appear (KPI cards or error)
    await expect(
      page.locator("[data-kpi]").first().or(page.locator("text=failed"))
    ).toBeVisible({ timeout: 60000 });
  });

  test("verify KPI cards appear after run", async ({ desk, api, page }) => {
    test.skip(!engineAvailable, "photontest engine not available");

    const session = await api.createSession({ name: "KPI Test" });
    await api.updateSession(session.id, {
      portfolio_config: SIMPLE_MOMENTUM,
      data_source: "demo_etf",
      start_date: "2020-01-01",
      end_date: "2020-12-31",
    });

    await desk.goto();
    await expect(page.locator(`[data-session-id="${session.id}"]`)).toBeVisible({ timeout: 15000 });
    await page.locator(`[data-session-id="${session.id}"]`).click();
    await expect(page.locator("text=Loading session...")).toHaveCount(0, { timeout: 15000 });

    // Trigger backtest
    await page.getByTestId("run-backtest").click();

    // Wait for KPI cards
    await expect(page.locator("[data-kpi]").first()).toBeVisible({ timeout: 60000 });

    // Verify multiple KPI cards rendered (CAGR, Sharpe, MaxDD at minimum)
    const kpiCount = await page.locator("[data-kpi]").count();
    expect(kpiCount).toBeGreaterThanOrEqual(3);

    // Check specific KPIs exist
    await expect(page.locator('[data-kpi="CAGR"]')).toBeVisible();
    await expect(page.locator('[data-kpi="Sharpe"]')).toBeVisible();
    await expect(page.locator('[data-kpi="MaxDD"]')).toBeVisible();
  });

  test("verify equity curve chart renders", async ({ desk, api, page }) => {
    test.skip(!engineAvailable, "photontest engine not available");

    const session = await api.createSession({ name: "Equity Curve Test" });
    await api.updateSession(session.id, {
      portfolio_config: SIMPLE_MOMENTUM,
      data_source: "demo_etf",
      start_date: "2020-01-01",
      end_date: "2020-12-31",
    });

    await desk.goto();
    await expect(page.locator(`[data-session-id="${session.id}"]`)).toBeVisible({ timeout: 15000 });
    await page.locator(`[data-session-id="${session.id}"]`).click();
    await expect(page.locator("text=Loading session...")).toHaveCount(0, { timeout: 15000 });

    await page.getByTestId("run-backtest").click();

    // Wait for KPI cards (indicates run completed)
    await expect(page.locator("[data-kpi]").first()).toBeVisible({ timeout: 60000 });

    // Verify Plotly chart rendered (equity curve in the Overview tab)
    await expect(page.locator(".js-plotly-plot").first()).toBeVisible();
  });

  test("verify trades table has entries", async ({ desk, api, page }) => {
    test.skip(!engineAvailable, "photontest engine not available");

    const session = await api.createSession({ name: "Trades Table Test" });
    await api.updateSession(session.id, {
      portfolio_config: GUARANTEED_TRADES,
      data_source: "demo_etf",
      start_date: "2020-01-01",
      end_date: "2020-12-31",
    });

    await desk.goto();
    await expect(page.locator(`[data-session-id="${session.id}"]`)).toBeVisible({ timeout: 15000 });
    await page.locator(`[data-session-id="${session.id}"]`).click();
    await expect(page.locator("text=Loading session...")).toHaveCount(0, { timeout: 15000 });

    await page.getByTestId("run-backtest").click();

    // Wait for results
    await expect(page.locator("[data-kpi]").first()).toBeVisible({ timeout: 60000 });

    // Switch to Trades tab
    const hideLogs = page.getByRole("button", { name: "Hide Logs" });
    if (await hideLogs.isVisible().catch(() => false)) {
      await hideLogs.click();
    }
    await page.getByRole("tab", { name: "Trades", exact: true }).click();

    // Verify a non-zero trade count indicator is shown (e.g. "41 / 41"). The
    // table body is virtualized and may mount zero <tr> elements at small
    // headless viewport heights even when entries are present.
    await expect(page.locator("text=/[1-9]\\d* \\/ [1-9]\\d*/").first()).toBeVisible({ timeout: 15000 });
  });

  test("run failure shows error message", async ({ desk, api, page }) => {
    test.skip(!engineAvailable, "photontest engine not available");

    // Create a session with invalid config to trigger a failure
    const session = await api.createSession({ name: "Fail Test" });
    await api.updateSession(session.id, {
      portfolio_config: {
        name: "bad",
        strategies: [
          {
            name: "broken",
            entry_setup: "INVALID_EXPRESSION_THAT_WILL_FAIL()",
            exit_rule: "bars_held > 1",
            side: "long",
            max_positions: 1,
            qty_type: "percent",
            quantity: 100,
            indicators: [],
          },
        ],
        initial_capital: 100000,
      },
      data_source: "demo_etf",
      start_date: "2020-01-01",
      end_date: "2020-06-01",
    });

    await desk.goto();
    await expect(page.locator(`[data-session-id="${session.id}"]`)).toBeVisible({ timeout: 15000 });
    await page.locator(`[data-session-id="${session.id}"]`).click();
    await expect(page.locator("text=Loading session...")).toHaveCount(0, { timeout: 15000 });

    await page.getByTestId("run-backtest").click();

    // Either a validation error banner or a run failure should appear
    await expect(
      page.locator("text=Validation errors").or(page.locator("text=failed"))
    ).toBeVisible({ timeout: 30000 });
  });

  test("multiple runs appear in history strip", async ({ desk, api, page }) => {
    test.skip(!engineAvailable, "photontest engine not available");

    const session = await api.createSession({ name: "Multi-Run Test" });
    await api.updateSession(session.id, {
      portfolio_config: SIMPLE_MOMENTUM,
      data_source: "demo_etf",
      start_date: "2020-01-01",
      end_date: "2020-06-01",
    });

    await desk.goto();
    await expect(page.locator(`[data-session-id="${session.id}"]`)).toBeVisible({ timeout: 15000 });
    await page.locator(`[data-session-id="${session.id}"]`).click();
    await expect(page.locator("text=Loading session...")).toHaveCount(0, { timeout: 15000 });

    // First run
    const runButton = page.getByTestId("run-backtest");
    await runButton.click();
    await expect(page.locator("[data-kpi]").first()).toBeVisible({ timeout: 60000 });

    // Nothing changed, so Run shows run 1 again; "Run again" makes the second.
    await runButton.click();
    await page.getByTestId("run-reused").getByRole("button", { name: "Run again" }).click();
    await desk.openRunDetails();
    const runStrip = page.getByTestId("run-history-strip");
    await expect(runStrip.locator("[data-run-id]").nth(1)).toBeVisible({ timeout: 60000 });

    // Verify the run history strip shows at least 2 runs
    const runButtons = runStrip.locator("[data-run-id]");
    const runCount = await runButtons.count();
    expect(runCount).toBeGreaterThanOrEqual(2);

    // Verify run numbers are displayed
    await expect(runStrip.locator("text=#1")).toBeVisible();
    await expect(runStrip.locator("text=#2")).toBeVisible();
  });
});
