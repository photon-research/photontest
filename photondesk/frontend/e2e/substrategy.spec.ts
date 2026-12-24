import { test, expect, ApiHelper, MULTI_STRATEGY } from "./fixtures";

// Phase 2 strategy drill-down on a completed multi-strategy run: the table shows
// the engine's own per-strategy numbers, a row click shows that strategy's
// stats and trades, a double-click opens the Trades tab filtered to it, and the
// right-hand chart panel switches to a scatter, focuses a row and closes.

const backendPort =
  process.env.PHOTONDESK_PLAYWRIGHT_BACKEND_PORT ?? process.env.PHOTONDESK_BACKEND_PORT ?? "3210";
const STATS = { name: "Strategy statistics" } as const;

test.describe("Strategy drill-down (Phase 2)", () => {
  let engineAvailable = false;

  test.beforeAll(async ({ request }) => {
    const api = new ApiHelper(request);
    engineAvailable = await api.isEngineAvailable();
  });

  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  async function openStrategies(api: ApiHelper, desk: { goto(): Promise<void>; openSessionFromSidebar(id: string): Promise<void> }, page: import("@playwright/test").Page) {
    const session = await api.createSession({ name: "Substrategy Test", workspace_id: 0 });
    await api.updateSession(session.id, {
      portfolio_config: MULTI_STRATEGY,
      data_source: "demo_etf",
      start_date: "2020-01-01",
      end_date: "2020-12-31",
    });
    const run = await api.startRun(session.id);
    expect(run.status).toBe("completed");

    await desk.goto();
    await desk.openSessionFromSidebar(session.id);
    await expect(page.locator("[data-kpi]").first()).toBeVisible({ timeout: 60000 });
    // Give the results the screen so the drill-down is in the viewport.
    const maximize = page.getByRole("button", { name: /Hide editor/ });
    if (await maximize.isVisible().catch(() => false)) await maximize.click();
    await page.getByRole("tab", { name: "Strategies", exact: true }).click();
    await page.getByRole("tab", { name: "All", exact: true }).click();
    return run;
  }

  test("shows the engine's per-strategy numbers; a row opens its stats and trades", async ({ desk, api, page, request }) => {
    test.skip(!engineAvailable, "photontest engine not available");
    const run = await openStrategies(api, desk, page);

    // The engine's own per-strategy output, as the backend serves it.
    const resp = await request.post(`http://127.0.0.1:${backendPort}/api/stats`, {
      data: { run_ids: [run.id], period: "full", scope: "strategies" },
    });
    expect(resp.ok()).toBeTruthy();
    const engine = await resp.json();
    expect(engine.strategies_saved[run.id]).toBe(true);
    const engineRows = engine.rows.filter((r: { is_portfolio: boolean }) => !r.is_portfolio);
    expect(engineRows.map((r: { strategy: string }) => r.strategy)).toEqual(["Fast", "Slow"]);

    const stats = page.getByRole("grid", STATS);
    await expect(stats.locator("tbody tr")).toHaveCount(3, { timeout: 20000 });
    await expect(stats.locator("tr[data-footer-row]")).toContainText("Account");
    for (const row of engineRows) {
      const tr = stats.locator("tbody tr", { hasText: row.strategy });
      // Same values as the engine, only formatted (no browser re-derivation).
      await expect(tr).toContainText(
        Number(row.metrics.NetProfit).toLocaleString(undefined, { maximumFractionDigits: 0 }),
      );
      await expect(tr.locator("td").nth(6)).toHaveText(String(row.metrics.Trades));
    }

    // Row click: the strategy's own stats, then its trades.
    await stats.locator("tbody tr", { hasText: "Fast" }).click();
    const detail = page.getByTestId("strategy-detail");
    await expect(detail).toHaveAttribute("data-strategy", "Fast");
    await expect(detail.getByTestId("strategy-detail-stats")).toContainText("Net Profit");
    await detail.getByRole("radio", { name: "Trades" }).click();
    const tradeFilter = detail
      .locator("select")
      .filter({ has: page.locator("option", { hasText: "All strategies" }) });
    await expect(tradeFilter).toHaveValue("Fast");

    // Double-click: the Trades tab, filtered to that strategy.
    await stats.locator("tbody tr", { hasText: "Slow" }).dblclick();
    const tradesTabFilter = page
      .locator("select")
      .filter({ has: page.locator("option", { hasText: "All strategies" }) })
      .first();
    await expect(tradesTabFilter).toHaveValue("Slow", { timeout: 10000 });
  });

  test("chart panel: scatter by default metrics, click focuses a row, close and reopen", async ({ desk, api, page }) => {
    test.skip(!engineAvailable, "photontest engine not available");
    await openStrategies(api, desk, page);
    const stats = page.getByRole("grid", STATS);
    await expect(stats.locator("tbody tr")).toHaveCount(3, { timeout: 20000 });

    await page.getByRole("radiogroup", { name: "Panel chart type" }).getByRole("radio", { name: "Scatter" }).click();
    const panel = page.getByTestId("analysis-panel");
    await expect(panel).toHaveAttribute("data-kind", "scatter");
    await expect(panel).toHaveAttribute("data-count", "3"); // Fast, Slow, Portfolio
    await expect(page.getByLabel("Scatter X metric")).toHaveValue("Volatility");
    await expect(page.getByLabel("Scatter Y metric")).toHaveValue("CAGR");
    await expect(page.getByLabel("Scatter size metric")).toHaveValue("Expectancy");

    // Clicking a point focuses that strategy's row.
    const point = panel.locator(".scatterlayer .trace").first().locator("path.point").first();
    await point.click({ force: true });
    await expect(stats.locator("tbody tr[aria-selected=true]")).toHaveCount(1);

    await page.getByRole("button", { name: "Close chart panel" }).click();
    await expect(panel).toHaveCount(0);
    await page.getByRole("button", { name: "Panel ▸" }).click();
    await expect(page.getByTestId("analysis-panel")).toHaveAttribute("data-kind", "scatter");
  });
});
