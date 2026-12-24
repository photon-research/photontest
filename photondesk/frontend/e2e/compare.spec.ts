import { test, expect, ApiHelper, SIMPLE_MOMENTUM } from "./fixtures";

// Phase 1 comparison workbench: one table and one set of charts for the run
// strip, the session context menu and the global Compare tab.

const STATS = { name: "Run comparison statistics" } as const;

test.describe("Comparison workbench", () => {
  let engineAvailable = false;

  test.beforeAll(async ({ request }) => {
    const api = new ApiHelper(request);
    engineAvailable = await api.isEngineAvailable();
  });

  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  async function seedSession(api: ApiHelper, name: string, runs: number): Promise<string> {
    const session = await api.createSession({ name, workspace_id: 0 });
    await api.updateSession(session.id, {
      portfolio_config: { ...SIMPLE_MOMENTUM, name },
      data_source: "demo_etf",
      start_date: "2020-01-01",
      end_date: "2020-06-01",
    });
    for (let i = 0; i < runs; i += 1) await api.startRun(session.id);
    return session.id;
  }

  test("compares the runs selected in the run strip", async ({ desk, api, page }) => {
    test.skip(!engineAvailable, "photontest engine not available");
    const sessionId = await seedSession(api, "Compare Source", 3);

    await desk.goto();
    await desk.openSessionFromSidebar(sessionId);
    await desk.openRunDetails();
    const runHistory = page.getByTestId("run-history-strip");
    await expect(runHistory.locator("[data-run-id]")).toHaveCount(3, { timeout: 60000 });
    await runHistory.getByRole("button", { name: "All", exact: true }).click();
    const compareButton = runHistory.getByRole("button", { name: /^Compare \(\d+\)$/ });
    await expect(compareButton).toHaveText("Compare (3)");
    await compareButton.click();

    const stats = page.getByRole("grid", STATS);
    await expect(stats.locator("tbody tr")).toHaveCount(3, { timeout: 20000 });
    await expect(page.getByTestId("workbench-equity")).toHaveAttribute("data-count", "3", { timeout: 20000 });
  });

  test("selects runs across portfolios, sets a baseline and switches periods", async ({ desk, api, page }) => {
    test.skip(!engineAvailable, "photontest engine not available");
    await seedSession(api, "Alpha Book", 2);
    await seedSession(api, "Beta Book", 2);

    await desk.goto();
    await page.click('button[title="Compare runs"]');
    const browser = page.getByRole("complementary", { name: "Run browser" });
    for (const label of ["Alpha Book run 1", "Alpha Book run 2", "Beta Book run 1", "Beta Book run 2"]) {
      await browser.getByRole("checkbox", { name: `Compare ${label}` }).check();
    }

    const stats = page.getByRole("grid", STATS);
    await expect(stats.locator("tbody tr")).toHaveCount(4, { timeout: 20000 });

    // B on the focused row makes it the baseline; the other rows show what changed.
    await stats.locator("tbody tr").first().click();
    await page.keyboard.press("b");
    await expect(stats.locator("td").filter({ hasText: /^baseline$/ })).toHaveCount(1, { timeout: 10000 });

    await page.getByRole("radio", { name: "Years" }).click();
    await expect(stats.getByRole("columnheader", { name: "Year" })).toBeVisible({ timeout: 20000 });
    await page.getByRole("radio", { name: "OOS" }).click();
    await expect(page.getByLabel("IS/OOS split date")).toBeVisible();
    await expect(stats.locator("tbody tr")).toHaveCount(4, { timeout: 20000 });

    await page.getByRole("radio", { name: "Month" }).click();
    await expect(page.getByTestId("analysis-panel")).toHaveAttribute("data-freq", "M", { timeout: 20000 });
    await page.getByRole("radio", { name: "Drawdown" }).click();
    await expect(page.getByTestId("workbench-equity")).toHaveAttribute("data-mode", "drawdown");
  });

  test("the session context menu opens Compare with the latest runs", async ({ desk, api, page }) => {
    test.skip(!engineAvailable, "photontest engine not available");
    await seedSession(api, "Latest Compare", 3);

    await desk.goto();
    const sessionItem = page.locator("[data-session-id]", { hasText: "Latest Compare" }).first();
    await expect(sessionItem).toBeVisible({ timeout: 15000 });
    await sessionItem.click({ button: "right" });
    await page.getByTestId("context-menu").getByRole("button", { name: "Compare", exact: true }).click();

    await expect(page.getByRole("grid", STATS).locator("tbody tr")).toHaveCount(3, { timeout: 20000 });
  });
});
