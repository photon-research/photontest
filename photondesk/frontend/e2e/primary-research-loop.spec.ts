import { test, expect, ApiHelper, SIMPLE_MOMENTUM } from "./fixtures";

test.describe("Primary research loop smoke", () => {
  let engineAvailable = false;

  test.beforeAll(async ({ request }) => {
    const api = new ApiHelper(request);
    engineAvailable = await api.isEngineAvailable();
  });

  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  test("run, inspect, reach optimize launcher, and compare runs", async ({ desk, api, page }) => {
    test.skip(!engineAvailable, "photontest engine not available");

    const sessionName = "Primary Loop Smoke";
    const session = await api.createSession({ name: sessionName, workspace_id: 0 });
    await api.updateSession(session.id, {
      portfolio_config: { ...SIMPLE_MOMENTUM, name: sessionName },
      data_source: "demo_etf",
      start_date: "2020-01-01",
      end_date: "2020-06-01",
    });

    await desk.goto();
    await desk.openSessionFromSidebar(session.id);
    await expect(page.getByText("Validation errors")).toHaveCount(0);

    const runButton = page.getByTestId("run-backtest");
    await expect(runButton).toBeVisible({ timeout: 15000 });

    await runButton.click();
    await expect(page.locator("[data-kpi]").first()).toBeVisible({ timeout: 60000 });
    await expect(page.locator('[data-kpi="Sharpe"]')).toBeVisible();
    await expect(page.locator(".js-plotly-plot").first()).toBeVisible();

    // Nothing changed: the page shows run 1 again and offers a new run. That one lands in Runs.
    await runButton.click();
    await page.getByTestId("run-reused").getByRole("button", { name: "Run again" }).click();
    await desk.openRunDetails();
    const runStrip = page.getByTestId("run-history-strip");
    await expect(runStrip.locator("[data-run-id]")).toHaveCount(2, { timeout: 60000 });

    await page.getByRole("button", { name: "Optimize", exact: true }).click();
    await expect(page.getByTestId("optimize-creator")).toBeVisible();
    await expect(page.getByRole("textbox", { name: "Parameter path" })).toBeVisible();

    await runStrip.getByRole("button", { name: "All", exact: true }).click();
    const compareButton = runStrip.getByRole("button", { name: /^Compare \(\d+\)$/ });
    await expect(compareButton).toBeEnabled();
    await compareButton.click();

    await expect(
      page.getByRole("grid", { name: "Run comparison statistics" }).locator("tbody tr"),
    ).toHaveCount(2, { timeout: 20000 });
  });
});
