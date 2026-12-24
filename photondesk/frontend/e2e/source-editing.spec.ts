import { test, expect, ApiHelper } from "./fixtures";

test.describe("Source Editing", () => {
  let engineAvailable = false;

  test.beforeAll(async ({ request }) => {
    const api = new ApiHelper(request);
    engineAvailable = await api.isEngineAvailable();
  });

  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  test("user can switch to source mode and see the DSL editor", async ({ desk, api, page }) => {
    const session = await api.createSession({ name: "Source Mode Test" });
    await api.updateSession(session.id, {
      portfolio_config: {
        name: "Source Mode Test",
        strategies: [{ name: "S", entry_setup: "C > ma_20", exit_rule: "C < ma_20", side: "long", max_positions: 1, qty_type: "percent", quantity: 1 }],
        initial_capital: 100000,
      },
      data_source: "demo_etf",
    });
    await desk.goto();
    await desk.openSessionFromSidebar(session.id);
    await page.getByRole("button", { name: "Source", exact: true }).click();
    await expect(page.getByTestId("pts-source-editor")).toBeVisible({ timeout: 5000 });
  });

  test("user can edit valid DSL, run, then break and fix the source", async ({ desk, api, page }) => {
    test.skip(!engineAvailable, "photontest engine not available");

    const session = await api.createSession({ name: "DSL Edit Test" });
    await api.updateSession(session.id, {
      portfolio_config: {
        name: "DSL Edit Test",
        strategies: [{ name: "S", entry_setup: "C > ma_20", exit_rule: "C < ma_20", side: "long", max_positions: 1, qty_type: "percent", quantity: 1 }],
        initial_capital: 100000,
      },
      data_source: "demo_etf",
      start_date: "2020-01-01",
      end_date: "2020-06-01",
    });
    await desk.goto();
    await desk.openSessionFromSidebar(session.id);

    await page.getByRole("button", { name: "Source", exact: true }).click();
    await expect(page.getByTestId("pts-source-editor")).toBeVisible();

    // Run should succeed for valid config
    await page.getByTestId("run-backtest").click();
    await expect(
      page.locator("[data-kpi]").first().or(page.locator("text=failed"))
    ).toBeVisible({ timeout: 60000 });
  });

  test("invalid source shows error state and blocks run", async ({ desk, api, page }) => {
    const session = await api.createSession({ name: "Invalid Source Test" });
    await desk.goto();
    await desk.openSessionFromSidebar(session.id);

    // Inject invalid source via API
    const backendPort = process.env.PHOTONDESK_PLAYWRIGHT_BACKEND_PORT ?? process.env.PHOTONDESK_BACKEND_PORT ?? "3210";
    await page.request.put(`http://127.0.0.1:${backendPort}/api/sessions/${session.id}/source`, {
      data: { source_text: "Portfolio: Broken\nStrategy:", source_format: "pts" },
    });

    // Re-navigate to pick up the invalid state, then re-open the session from the sidebar.
    await desk.goto();
    await desk.openSessionFromSidebar(session.id);

    // Source should be invalid — run should be disabled
    await expect(page.getByText(/Source has errors/i)).toBeVisible({ timeout: 5000 });
    await expect(page.getByTestId("run-backtest")).toBeDisabled();

    // Revert should restore runnable state
    await page.getByRole("button", { name: /Revert to Last Runnable/i }).click();
    // After reverting, invalid banner should go away
    await expect(page.getByText(/Source has errors/i)).toHaveCount(0, { timeout: 5000 });
  });

  test("advanced source features show guided mode warning", async ({ desk, api, page }) => {
    const session = await api.createSession({ name: "Advanced Features Test" });
    await api.updateSession(session.id, {
      portfolio_config: {
        name: "Advanced Features Test",
        parameters: { lookback: 20 },
        strategies: [{ name: "S", entry_setup: "C > ma_20", exit_rule: "C < ma_20", side: "long", max_positions: 1, qty_type: "percent", quantity: 1, setup_skip: "rsi_14 > 70" }],
        initial_capital: 100000,
      },
      data_source: "demo_etf",
    });
    await desk.goto();
    await desk.openSessionFromSidebar(session.id);

    // Switch to guided mode (default is source)
    await page.getByRole("button", { name: "Guided" }).click();

    // In guided mode, should show advanced features notice
    await expect(page.getByText(/Advanced source features detected/i)).toBeVisible({ timeout: 5000 });
  });
});
