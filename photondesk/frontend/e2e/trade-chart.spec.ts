import { test, expect, ApiHelper, DeskPage, SIMPLE_MOMENTUM } from "./fixtures";

test.describe("Trade -> price chart drill-down (P0-3)", () => {
  let engineAvailable = false;

  test.beforeAll(async ({ request }) => {
    const api = new ApiHelper(request);
    engineAvailable = await api.isEngineAvailable();
  });

  async function seedAndRun(
    api: InstanceType<typeof ApiHelper>,
    desk: DeskPage,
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
    await desk.openSessionFromSidebar(session.id);
    await page.getByTestId("run-backtest").click();
    await expect(page.locator("[data-kpi]").first()).toBeVisible({ timeout: 60000 });
    return session;
  }

  test("activating a trade mounts the chart; ArrowDown advances selection", async ({
    desk,
    api,
    page,
  }) => {
    test.skip(!engineAvailable, "photontest engine not available");

    await seedAndRun(api, desk, page, "Trade Chart Test");

    // The session view splits the editor (top) and results (bottom); the run-log
    // console, expanded after a run, squeezes the results pane so short that the
    // trades table scrolls under its own sticky filter bar — a dblclick on a row
    // then loops on actionability ("intercepts pointer events"). Collapse the logs
    // first to give the results pane room. The control is "Hide Logs" when shown.
    const hideLogs = page.getByRole("button", { name: "Hide Logs" });
    if (await hideLogs.isVisible().catch(() => false)) {
      await hideLogs.click();
      await page.waitForTimeout(150);
    }

    // Go to Trades tab. Use an exact-name role match: a bare hasText:"Trades"
    // also matches the Overview chart's "Trades ▲▼" markers-toggle button (strict
    // mode violation), so anchor on the results tab-bar button exactly.
    await page.getByRole("tab", { name: "Trades", exact: true }).click();
    await page.waitForTimeout(300);

    // Target a real data row by testid — the virtualized table prepends an
    // aria-hidden spacer <tr>, so "table tbody tr" first() is not a data row.
    const firstRow = page.locator('[data-testid="trade-row"]').first();
    await expect(firstRow).toBeVisible({ timeout: 5000 });

    // Open the first trade's price chart. Prefer the row's explicit "Open price
    // chart" button (a small, precise target wired to the same openTrade handler as
    // double-click) over dblclick: in the short results pane, a dblclick retries
    // forever because the sticky filter bar overlays the row after scroll-into-view.
    await firstRow.getByRole("button", { name: "Open price chart" }).click();

    // Chart side panel + chart container should mount
    await expect(page.getByTestId("trade-chart-panel")).toBeVisible({ timeout: 10000 });
    await expect(page.getByTestId("trade-chart")).toBeVisible({ timeout: 10000 });

    // A row should be selected
    await expect(page.getByTestId("trade-row-selected")).toHaveCount(1);
    const firstSelectedText = await page.getByTestId("trade-row-selected").textContent();

    // Press ArrowDown (scoped to the trades grid) -> selection advances
    const grid = page.getByRole("grid", { name: "Trades" });
    await grid.focus();
    await page.keyboard.press("ArrowDown");
    await page.waitForTimeout(300);

    await expect(page.getByTestId("trade-row-selected")).toHaveCount(1);
    const secondSelectedText = await page.getByTestId("trade-row-selected").textContent();
    expect(secondSelectedText).not.toBe(firstSelectedText);

    // Escape closes the chart panel
    await page.keyboard.press("Escape");
    await page.waitForTimeout(200);
    await expect(page.getByTestId("trade-chart-panel")).toHaveCount(0);
  });
});
