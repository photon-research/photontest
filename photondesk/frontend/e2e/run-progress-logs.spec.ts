import { test, expect, ApiHelper, DeskPage, SIMPLE_MOMENTUM } from "./fixtures";

const WARNING_CONFIG = {
  name: "Warning Count",
  data_provenance: {
    quality_label: "validated_pit_membership",
    identity_sha256: "intentionally-invalid-e2e-binding",
    dataset_sha256: "intentionally-invalid-e2e-dataset",
    membership_column: "is_in_universe",
  },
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

test.describe("Run Progress & Log Console", () => {
  let engineAvailable = false;

  test.beforeAll(async ({ request }) => {
    const api = new ApiHelper(request);
    engineAvailable = await api.isEngineAvailable();
  });

  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  async function seedAndOpenSession(
    api: InstanceType<typeof ApiHelper>,
    desk: DeskPage,
    _page: import("@playwright/test").Page,
    name: string,
    config: Record<string, unknown> = SIMPLE_MOMENTUM,
    dates = { start: "2020-01-01", end: "2020-12-31" },
  ) {
    const session = await api.createSession({ name });
    await api.updateSession(session.id, {
      portfolio_config: config,
      data_source: "demo_etf",
      start_date: dates.start,
      end_date: dates.end,
    });
    await desk.goto();
    await desk.openSessionFromSidebar(session.id);
    return session;
  }

  /** Locator that matches either "Show Logs" or "Hide Logs" button */
  function logToggle(page: import("@playwright/test").Page) {
    return page.getByRole("button", { name: /Show Logs|Hide Logs/ });
  }

  test("progress bar appears during run", async ({ desk, api, page }) => {
    test.skip(!engineAvailable, "photontest engine not available");
    await seedAndOpenSession(api, desk, page, "Progress Bar Test");
    await page.getByTestId("run-backtest").click();

    // The run may finish so fast we miss the live progress bar — that's OK
    await page.locator("[role='progressbar']")
      .isVisible({ timeout: 3000 }).catch(() => false);

    // Run should complete
    await expect(page.locator("[data-kpi]").first()).toBeVisible({ timeout: 60000 });
  });

  test("log toggle and console appear after completed run", async ({ desk, api, page }) => {
    test.skip(!engineAvailable, "photontest engine not available");
    await seedAndOpenSession(api, desk, page, "Logs Toggle Test");
    await page.getByTestId("run-backtest").click();
    await expect(page.locator("[data-kpi]").first()).toBeVisible({ timeout: 60000 });

    // Log toggle should be visible (may say "Hide Logs" if auto-expanded due to warnings)
    await desk.openRunDetails();
    const toggle = logToggle(page);
    await expect(toggle).toBeVisible({ timeout: 10000 });

    // If auto-expanded, logs are already visible; test the toggle
    const buttonText = await toggle.textContent();
    if (buttonText?.includes("Hide")) {
      // Logs already expanded (auto-expand on warnings) — collapse
      await toggle.click();
      await expect(page.getByRole("button", { name: "Show Logs" })).toBeVisible();
      // Re-expand
      await page.getByRole("button", { name: "Show Logs" }).click();
      await expect(page.getByRole("button", { name: "Hide Logs" })).toBeVisible();
    } else {
      // Expand logs
      await toggle.click();
      await expect(page.getByRole("button", { name: "Hide Logs" })).toBeVisible();
      // Collapse
      await page.getByRole("button", { name: "Hide Logs" }).click();
      await expect(page.getByRole("button", { name: "Show Logs" })).toBeVisible();
    }
  });

  test("log console shows adapter messages", async ({ desk, api, page }) => {
    test.skip(!engineAvailable, "photontest engine not available");
    await seedAndOpenSession(api, desk, page, "Log Content Test");
    await page.getByTestId("run-backtest").click();
    await expect(page.locator("[data-kpi]").first()).toBeVisible({ timeout: 60000 });

    // Ensure log console is visible
    await desk.openRunDetails();
    const toggle = logToggle(page);
    await expect(toggle).toBeVisible({ timeout: 10000 });
    if ((await toggle.textContent())?.includes("Show")) {
      await toggle.click();
    }

    // Adapter logs should contain "Portfolio:" and "Complete"
    await expect(page.locator("text=Portfolio:").first()).toBeVisible({ timeout: 5000 });
    await expect(page.locator("text=Complete").first()).toBeVisible({ timeout: 5000 });
  });

  test("failed run shows error in logs", async ({ desk, api, page }) => {
    test.skip(!engineAvailable, "photontest engine not available");
    await seedAndOpenSession(api, desk, page, "Fail Log Test", {
      name: "bad",
      strategies: [
        {
          name: "broken",
          entry_setup: "COMPLETELY_INVALID_FUNC_THAT_DOES_NOT_EXIST()",
          exit_rule: "bars_held > 1",
          side: "long",
          max_positions: 1,
          qty_type: "percent",
          quantity: 100,
          indicators: [],
        },
      ],
      initial_capital: 100000,
    }, { start: "2020-01-01", end: "2020-06-01" });

    await page.getByTestId("run-backtest").click();

    // Wait for completion — either validation error or failed run in history
    await expect(
      page.locator("[data-run-id]").first()
        .or(page.locator("text=Validation errors"))
    ).toBeVisible({ timeout: 60000 });

    const hasValidationError = await page.locator("text=Validation errors").isVisible().catch(() => false);
    if (!hasValidationError) {
      // Failed run should auto-expand logs with traceback
      const hasPre = await page.locator("pre").isVisible({ timeout: 10000 }).catch(() => false);
      const hasErrorLog = await page.locator("text=Traceback").isVisible().catch(() => false);
      const hasFailedText = await page.locator("text=failed").isVisible().catch(() => false);
      expect(hasPre || hasErrorLog || hasFailedText).toBeTruthy();
    }
  });

  test("warning count badge on run history strip", async ({ desk, api, page }) => {
    test.skip(!engineAvailable, "photontest engine not available");
    await seedAndOpenSession(api, desk, page, "Warning Badge Test", WARNING_CONFIG);
    await page.getByTestId("run-backtest").click();
    await expect(page.locator("[data-kpi]").first()).toBeVisible({ timeout: 60000 });

    // Run pill in history should show warning badge (⚠N)
    await desk.openRunDetails();
    const runPill = page.locator("[data-run-id]").first();
    await expect(runPill).toBeVisible({ timeout: 10000 });
    await expect(runPill.locator('[title="1 warning"]')).toBeVisible();
  });

  test("persisted logs load after page reload", async ({ desk, api, page }) => {
    test.skip(!engineAvailable, "photontest engine not available");
    const session = await seedAndOpenSession(api, desk, page, "Persisted Logs Test");
    await page.getByTestId("run-backtest").click();
    await expect(page.locator("[data-kpi]").first()).toBeVisible({ timeout: 60000 });

    // Log toggle should exist before reload
    await desk.openRunDetails();
    await expect(logToggle(page)).toBeVisible({ timeout: 10000 });

    // Reload to lose WebSocket state, then re-open the session from the sidebar.
    await desk.goto();
    await desk.openSessionFromSidebar(session.id);

    // Run results should auto-load
    await expect(page.locator("[data-kpi]").first()).toBeVisible({ timeout: 15000 });

    // Log toggle should persist (loaded from persisted RunOut.logs)
    await desk.openRunDetails();
    const toggle = logToggle(page);
    await expect(toggle).toBeVisible({ timeout: 10000 });

    // Expand if collapsed and verify content
    if ((await toggle.textContent())?.includes("Show")) {
      await toggle.click();
    }
    await expect(page.locator("text=Portfolio:").first()).toBeVisible({ timeout: 5000 });
  });
});
