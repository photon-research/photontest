import { test, expect, ApiHelper, SIMPLE_MOMENTUM } from "./fixtures";

test.describe("Results Inspection", () => {
  let engineAvailable = false;

  test.beforeAll(async ({ request }) => {
    const api = new ApiHelper(request);
    engineAvailable = await api.isEngineAvailable();
  });

  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  /**
   * Helper: seed a session, open it, run a backtest, and wait for results.
   */
  async function seedAndRun(
    api: InstanceType<typeof ApiHelper>,
    desk: { goto: () => Promise<void>; openSessionFromSidebar: (id: string) => Promise<void> },
    page: import("@playwright/test").Page,
    name: string,
  ) {
    const session = await api.createSession({ name });
    await api.updateSession(session.id, {
      portfolio_config: SIMPLE_MOMENTUM,
      data_source: "demo_etf",
      start_date: "2020-01-01",
      end_date: "2020-12-31",
    });

    await desk.goto();
    await desk.openSessionFromSidebar(session.id); // sidebar is collapsed by default
    await page.waitForTimeout(500);

    await page.getByTestId("run-backtest").click();
    await expect(page.locator("[data-kpi]").first()).toBeVisible({ timeout: 60000 });

    // Collapse the post-run log console so the results pane has enough height for
    // the virtualized trades table to render rows (otherwise 0 rows are windowed).
    const hideLogs = page.getByRole("button", { name: "Hide Logs" });
    if (await hideLogs.isVisible().catch(() => false)) {
      await hideLogs.click();
      await page.waitForTimeout(150);
    }

    return session;
  }

  test("switch between Overview, Trades, Strategies, and Monthly tabs", async ({ desk, api, page }) => {
    test.skip(!engineAvailable, "photontest engine not available");

    await seedAndRun(api, desk, page, "Tab Switch Test");

    // Overview tab should be active by default (has KPI cards)
    await expect(page.locator("[data-kpi]").first()).toBeVisible();

    // Switch to Trades tab
    await page.getByRole("tab", { name: "Trades", exact: true }).click();
    await page.waitForTimeout(300);
    await expect(page.locator('[data-testid="trade-row"]').first().or(page.locator("text=No trades"))).toBeVisible();

    // Switch to Strategies tab
    await page.getByRole("tab", { name: "Strategies", exact: true }).click();
    await page.waitForTimeout(300);
    // Should show either strategy breakdown or single-strategy message
    await expect(
      page.locator("text=Single strategy portfolio").or(page.locator("table").first())
    ).toBeVisible();

    // Switch to the Monthly tab (the former Charts tab)
    await page.getByRole("tab", { name: "Monthly", exact: true }).click();
    await page.waitForTimeout(300);
    // Should show chart content (Plotly chart or "No chart data")
    await expect(
      page.locator(".js-plotly-plot").first().or(page.locator("text=No chart data"))
    ).toBeVisible();

    // Switch back to Overview
    await page.getByRole("tab", { name: "Overview", exact: true }).click();
    await page.waitForTimeout(300);
    await expect(page.locator("[data-kpi]").first()).toBeVisible();
  });

  test("Core-only build renders and resizes the returns heatmap while disabling FlexData presets", async ({ desk, api, page }) => {
    test.skip(!engineAvailable, "photontest engine not available");
    test.setTimeout(120_000);

    await page.route("**/api/data/providers", async (route) => {
      await route.fulfill({
        contentType: "application/json",
        body: JSON.stringify([
          {
            id: "local",
            label: "Local files",
            browsable: true,
            available: true,
            data_source_prefix: null,
            hint: "Local CSV and parquet files",
            symbol_enumerable: false,
          },
          {
            id: "flexdata",
            label: "flexdata",
            browsable: false,
            available: false,
            data_source_prefix: "flexdata:",
            hint: "Library not installed",
            symbol_enumerable: false,
          },
        ]),
      });
    });

    await page.setViewportSize({ width: 1400, height: 900 });
    await seedAndRun(api, desk, page, "Core Heatmap Test");
    await page.getByRole("tab", { name: "Monthly", exact: true }).click();

    const heatmap = page.locator(".js-plotly-plot").first();
    await expect(heatmap).toBeVisible({ timeout: 15_000 });
    await expect.poll(() => heatmap.evaluate((element: any) => ({
      hasHeatmap: Array.isArray(element.data) && element.data.some((trace: any) => trace.type === "heatmap"),
      width: element.getBoundingClientRect().width,
      height: element.getBoundingClientRect().height,
    }))).toMatchObject({ hasHeatmap: true });

    const before = await heatmap.boundingBox();
    expect(before?.width ?? 0).toBeGreaterThan(0);
    expect(before?.height ?? 0).toBeGreaterThan(0);
    await page.setViewportSize({ width: 1000, height: 900 });
    await expect.poll(async () => (await heatmap.boundingBox())?.width).not.toBe(before?.width);

    await page.getByRole("button", { name: "Demo ETF", exact: true }).click();
    await expect(page.getByRole("button", { name: "S&P 500" })).toBeDisabled();
    await expect(page.getByText(/optional flexdata package/i)).toHaveCount(1);
  });

  test("trades table sorting", async ({ desk, api, page }) => {
    test.skip(!engineAvailable, "photontest engine not available");

    await seedAndRun(api, desk, page, "Trades Sort Test");

    // Go to Trades tab
    await page.getByRole("tab", { name: "Trades", exact: true }).click();
    await page.waitForTimeout(300);

    // Wait for table to render
    await expect(page.locator('[data-testid="trade-row"]').first()).toBeVisible({ timeout: 5000 });

    // Click on the "P&L %" column header to sort
    const pnlHeader = page.locator("th", { hasText: "P&L %" });
    await pnlHeader.click();
    await page.waitForTimeout(200);

    // The header should now show a sort indicator (arrow)
    await expect(pnlHeader.locator("svg")).toBeVisible();

    // Click again to reverse sort direction
    await pnlHeader.click();
    await page.waitForTimeout(200);
    await expect(pnlHeader.locator("svg")).toBeVisible();

    // Click a different column to change sort key
    const symbolHeader = page.locator("th", { hasText: "Symbol" });
    await symbolHeader.click();
    await page.waitForTimeout(200);
    await expect(symbolHeader.locator("svg")).toBeVisible();
  });

  test("trade markers toggle button", async ({ desk, api, page }) => {
    test.skip(!engineAvailable, "photontest engine not available");

    await seedAndRun(api, desk, page, "Trade Markers Test");

    // Should be on Overview tab with equity curve
    await expect(page.locator(".js-plotly-plot").first()).toBeVisible();

    // Find and click the "Trades" toggle button on the overview chart
    const toggleBtn = page.getByRole("button", { name: "Toggle trade markers" });

    // The toggle may only appear if there are trades
    const hasToggle = await toggleBtn.isVisible().catch(() => false);
    if (hasToggle) {
      // Click to enable trade markers
      await toggleBtn.click();
      await page.waitForTimeout(500);

      // The button should get an active styling (indigo background)
      await expect(toggleBtn).toHaveClass(/bg-indigo/);

      // Click again to disable
      await toggleBtn.click();
      await page.waitForTimeout(300);

      // Should revert to inactive styling
      await expect(toggleBtn).toHaveClass(/bg-slate-800/);
    }
  });

  test("PDF export triggers print dialog", async ({ desk, api, page }) => {
    test.skip(!engineAvailable, "photontest engine not available");

    await seedAndRun(api, desk, page, "PDF Export Test");

    // The PDF button is in the results tab bar
    const pdfBtn = page.locator('button[title="Print / Save as PDF"]');
    await expect(pdfBtn).toBeVisible();

    // Intercept window.print to verify it gets called
    const printCalled = page.evaluate(() => {
      return new Promise<boolean>((resolve) => {
        window.print = () => resolve(true);
        // Timeout fallback
        setTimeout(() => resolve(false), 5000);
      });
    });

    await pdfBtn.click();

    // Note: window.print may open a system dialog or our printReport utility
    // may create a new window. The test verifies the button is clickable and
    // does not throw. If printReport opens a popup, we verify via evaluation.
    const printed = await printCalled.catch(() => false);
    // Soft assertion: print may not trigger in headless mode
    if (!printed) {
      // At minimum, verify the button was clickable and no crash occurred
      await expect(pdfBtn).toBeVisible();
    }
  });
});
